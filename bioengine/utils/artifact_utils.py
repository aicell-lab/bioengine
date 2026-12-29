from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import re
import subprocess
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, Union

import httpx
import yaml
from packaging.version import InvalidVersion, Version

if TYPE_CHECKING:
    from hypha_rpc.rpc import ObjectProxy

from .logger import create_logger


# A collision here is either your own artifact or a stranger's, and this
# function cannot tell which — so the message names both courses. Following
# "bump the version" onto someone else's lineage publishes an unrelated bundle
# as its newest version, and a committed version is never withdrawn.
_COLLISION_ADVICE = (
    "If this artifact is yours, bump the version in manifest.yaml. If that "
    "version history is not yours, the id collided with someone else's "
    "artifact, so choose a different id instead, because bumping would publish "
    "your bundle as the newest version of a lineage you do not own, and a "
    "committed version is never withdrawn."
)

# The artifact ``type`` every BioEngine application carries. Set on create (see
# ``stage_artifact``), and the only value for which replacing an artifact that sits
# outside the applications collection is a migration rather than destruction.
#
# NOTE: this is the *artifact* type, not the manifest's. A manifest declares
# ``type: ray-serve`` (``validate_manifest``) while the artifact wrapping it is typed
# ``application`` — read live from two published apps to confirm, because mistaking one
# for the other here would refuse every legitimate migration instead of allowing it.
_APPLICATION_ARTIFACT_TYPE = "application"


def _enforce_version_increases(
    new_version: Optional[str],
    existing_versions: List[str],
    artifact_id: str,
) -> None:
    """Reject uploads that would overwrite or downgrade an existing version.

    The manifest version must be strictly greater than every existing tag on
    the artifact, using PEP 440 ordering (``packaging.version.Version``). If
    either side is not PEP-440-parseable, fall back to rejecting any exact
    match by string.
    """
    if not new_version:
        raise ValueError(
            f"Cannot upload '{artifact_id}': manifest is missing a 'version' "
            f"field. Add a semver-style version (e.g. '1.2.3') to manifest.yaml."
        )
    if not existing_versions:
        return

    try:
        new_parsed = Version(str(new_version))
        existing_parsed = [(v, Version(str(v))) for v in existing_versions]
    except InvalidVersion:
        if str(new_version) in {str(v) for v in existing_versions}:
            raise ValueError(
                f"Cannot upload '{artifact_id}' at version '{new_version}': "
                f"that version already exists (existing: {existing_versions}). "
                f"{_COLLISION_ADVICE}"
            )
        return

    highest_str, highest_parsed = max(existing_parsed, key=lambda x: x[1])
    if new_parsed <= highest_parsed:
        raise ValueError(
            f"Cannot upload '{artifact_id}' at version '{new_version}': "
            f"must be strictly greater than the highest existing version "
            f"'{highest_str}' (existing: {existing_versions}). "
            f"{_COLLISION_ADVICE}"
        )


def _describe_collection(parent_id: Optional[str]) -> str:
    """Render a parent collection for a message, without printing a bare ``None``.

    A root-level artifact has ``parent_id`` None, and interpolating it produced "in
    collection None", which reads as a defect in the message rather than as a fact about
    the artifact -- and root level is exactly where a strayed application is found, so it
    is the common case here, not the edge one.
    """
    return f"'{parent_id}'" if parent_id else "no collection (root level)"


def _enforce_replaceable_artifact(
    artifact_id: str,
    artifact_type: Optional[str],
    current_parent_id: Optional[str],
    collection_id: str,
) -> None:
    """Refuse to touch an artifact that is not a BioEngine application.

    ``stage_artifact`` resolves the manifest's ``id`` to ``<workspace>/<alias>`` across
    the WHOLE workspace, but applications live in ``<workspace>/applications``. So an
    upload can find an artifact at that alias which is not an application at all -- a
    dataset, a model, a collection. Moving it into the applications collection is only
    sensible when it IS an application that has strayed; for anything else the move
    would file someone's unrelated work under this worker's applications and then
    subject it to the version-monotonicity guard, which is not a thing to do to a
    dataset.

    Raises:
        ValueError: If the existing artifact is not an application artifact. An absent
            or unrecognised type also raises: this fails CLOSED, because the cost of
            refusing a migration is a message, and the cost of allowing one wrongly is
            someone else's data.
    """
    if artifact_type == _APPLICATION_ARTIFACT_TYPE:
        return

    raise ValueError(
        f"Cannot upload to '{artifact_id}': an artifact already exists at that id and "
        f"it is not a BioEngine application (artifact type: {artifact_type!r}). It is "
        f"in {_describe_collection(current_parent_id)} rather than '{collection_id}', "
        f"so uploading here would MOVE it into this worker's applications collection. "
        f"The manifest's 'id' is resolved against the "
        f"whole workspace, not only the applications collection, so an id that no "
        f"application uses can still be taken. Choose a different 'id' in "
        f"manifest.yaml. If that artifact really is obsolete, delete it deliberately "
        f"first -- this upload will not do it for you."
    )


def latest_committed_version(artifact: Dict[str, Any]) -> Optional[str]:
    """The most recently committed version of ``artifact``, or None if it has none.

    Ranks by ``created_at``, which is what "latest" means to a deploy: it is the
    version the artifact manager serves when none is requested. Note that
    ``_enforce_version_increases`` above ranks by PEP 440 instead, so the two
    disagree for an artifact whose newest entry is not its highest version —
    reachable by deleting a version and re-adding a lower one.
    """
    versions = artifact.get("versions") or []
    if not versions:
        return None
    return max(versions, key=lambda v: v["created_at"])["version"]


def _git_ignored(directory_path: Path, relative_paths: List[Path]) -> Dict[Path, str]:
    """``relative_paths`` git would ignore, mapped to the rule that matched; empty if it cannot say.

    The rule is git's own ``<source>:<line>:<pattern>`` from ``check-ignore -v``, so a caller can
    quote the exact line responsible instead of saying only that something was ignored. That is
    the difference between "a file was dropped" and "``.gitignore:12:*.pt`` dropped it".

    An app directory is not always a checkout — this also runs inside a Ray actor
    against a runtime_env staging directory — so "not a work tree" is a normal
    answer and yields no filtering rather than an error.
    """
    if not relative_paths:
        return {}
    try:
        proc = subprocess.run(
            # `-z` is load-bearing twice over, and it governs the INPUT as well as the output.
            #
            # Without it git C-QUOTES any path holding a tab or a non-ASCII byte -- `core.quotePath`
            # defaults to true -- so a git-ignored `sécret.env` comes back as
            # `"s\303\251cret.env"`. That never equals the path `rglob` produced, the file is not
            # recognised as ignored, and it is PACKED: the credential guard misses it entirely.
            # Measured before this flag, on both this code and its predecessor.
            #
            # `-z` also splits the record into four NUL-separated fields -- source, line, pattern,
            # path -- so the PATTERN is readable on its own. That matters because `-v` reports
            # paths matched by a NEGATION rule (`!keep.pt`) as well, which plain `check-ignore`
            # does not. Those are NOT ignored; treating them as such drops a file the author
            # explicitly un-ignored. Reading the pattern as a field beats parsing it out of
            # `source:line:pattern`, where a pattern may itself contain a colon.
            ["git", "-C", str(directory_path), "check-ignore", "-v", "-z", "--stdin"],
            input="\0".join(str(p) for p in relative_paths) + "\0",
            capture_output=True,
            text=True,
        )
    except OSError:
        return {}
    # 0 = some path is ignored, 1 = none are. Anything else (128 for "not a git
    # repository") means git did not answer the question that was asked.
    if proc.returncode not in (0, 1):
        return {}
    fields = proc.stdout.split("\0")
    ignored: Dict[Path, str] = {}
    # Four fields per record; a trailing empty element from the final NUL is expected.
    for i in range(0, len(fields) - 3, 4):
        source, line, pattern, name = fields[i : i + 4]
        if not name:
            continue
        if pattern.startswith("!"):
            # A negation says the path is NOT ignored. Recording it would drop a file the
            # author deliberately un-ignored, and report a false reason for doing so.
            continue
        ignored[Path(name)] = f"{source}:{line}:{pattern}"
    return ignored


def create_file_list_from_directory(
    directory_path: Union[str, Path],
    _artifact_id_suffix: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Convert a local directory to a list of file dictionaries for artifact creation.

    This utility function reads all files from a directory and converts them to the
    format expected by create_application_from_files. It automatically handles text
    and binary files, and can modify the manifest ID with a suffix for testing.

    ``__pycache__``, ``.git``, any ``.env``-shaped file and any ``.pyc`` are
    always skipped, and so is anything git would ignore when the directory is
    inside a work tree — a committed version is immutable, so a local leftover
    swept in here is permanent and absent from git.

    WHY THE FIRST FOUR DO NOT RELY ON GIT. ``git check-ignore`` needs a work
    tree, and two callers have none: a Ray actor packing a directory it was
    handed, and any caller packing a directory outside a repository. On that
    path the git filter answers nothing at all, so anything excluded ONLY by
    ``.gitignore`` ships. ``.env`` used to be in exactly that position — it is
    git-ignored in this repository, which made it look covered, and it was
    covered only where git could answer. It is a credential file, so it is now
    unconditional like ``.git``.

    Args:
        directory_path: Path to the directory containing application files
        _artifact_id_suffix: Optional suffix to append to the manifest ID
                           (useful for creating unique test artifacts)

    Returns:
        List of file dictionaries with keys:
        - 'name': relative file path (str)
        - 'content': file content (str for text, base64 string for binary)
        - 'type': 'text' for text files, 'base64' for binary files

    Raises:
        ValueError: If directory doesn't exist or is not a directory
        RuntimeError: If file reading fails

    Example:
        files = create_file_list_from_directory(
            directory_path="/path/to/my-app",
            _artifact_id_suffix="test-123"
        )
        # Returns list of file dictionaries
        # The manifest.yaml ID will be modified if suffix is provided
    """
    directory_path = Path(directory_path)
    if not directory_path.exists():
        raise ValueError(f"Directory does not exist: {directory_path}")
    if not directory_path.is_dir():
        raise ValueError(f"Path is not a directory: {directory_path}")

    files = []

    candidates = sorted(p for p in directory_path.rglob("*") if p.is_file())
    relatives = [p.relative_to(directory_path) for p in candidates]
    ignored = _git_ignored(directory_path, relatives)
    skipped_by_git: List[Tuple[Path, str]] = []

    for file_path, relative_path in zip(candidates, relatives):
        # A committed artifact version is immutable, so a local leftover swept in
        # here can never be removed and does not appear in git.
        #
        # These four are skipped UNCONDITIONALLY, because the git filter below
        # cannot be relied on to catch them: the Ray-actor caller has no work tree
        # for git to answer from, and `git check-ignore` never reports `.git` as
        # ignored even where there IS one. So uploading a directory that is itself
        # a repository root would otherwise publish `.git/config` and any token in
        # a remote URL, and a `.env` next to the manifest would ship wherever git
        # is silent.
        #
        # `.env` is matched by PREFIX, so `.env.local`, `.env.production` and
        # `.env.bak` are covered too; a file honestly named `environment.py` or
        # `env_utils.py` is not, because the test is on the whole component. There
        # is no legitimate reason to publish a dotenv into an immutable artifact.
        if (
            "__pycache__" in relative_path.parts
            or ".git" in relative_path.parts
            or any(part.startswith(".env") for part in relative_path.parts)
            or relative_path.suffix == ".pyc"
        ):
            # Unconditional and FIRST. These are excluded whatever git thinks, so they must not
            # be reported as git-ignored drops: `__pycache__/` is in this repo's own .gitignore
            # and in most global excludes, and checking git first turned every .pyc into a
            # WARNING -- measured 169 warnings across this repo's 13 app directories, 162 of them
            # __pycache__, with model-finetune alone emitting 102 of which 5 were real. A dropped
            # weights file would have been one line among a hundred identical ones, which is not
            # a caller learning what was skipped. Ordering it first also stops a
            # __pycache__-only directory raising "git ignores every file in it".
            continue
        if relative_path in ignored:
            # Recorded, not silently dropped. A single ignored asset is the dangerous case:
            # the upload SUCCEEDS, the version commits immutably, and the app then fails at
            # import against something nobody can amend. One WARNING per path, naming git's
            # own rule, is what lets a caller see it while the upload can still be stopped.
            skipped_by_git.append((relative_path, ignored[relative_path]))
            continue
        # Read file content
        try:
            # Try to read as text first
            content = file_path.read_text(encoding="utf-8")
            file_type = "text"
        except UnicodeDecodeError:
            # If it fails, read as binary and encode as base64
            content = base64.b64encode(file_path.read_bytes()).decode("ascii")
            file_type = "base64"
        except Exception as e:
            raise RuntimeError(f"Failed to read file {relative_path}: {e}")

        # Update manifest files with suffix if specified
        if str(relative_path) == "manifest.yaml" and _artifact_id_suffix:
            try:
                manifest = yaml.safe_load(content)
                if not isinstance(manifest, dict):
                    raise ValueError(
                        f"Invalid manifest structure: expected dict, got {type(manifest)}"
                    )
                if "id" not in manifest:
                    raise ValueError("Manifest missing required 'id' field")

                # Append suffix to ID
                hyphen_suffix = _artifact_id_suffix.replace("_", "-")
                original_id = manifest["id"]
                manifest["id"] = f"{original_id}-{hyphen_suffix}"
                content = yaml.dump(manifest)
            except yaml.YAMLError as e:
                raise ValueError(f"Failed to parse manifest YAML: {e}")
            except Exception as e:
                raise ValueError(f"Failed to update manifest: {e}")

        files.append(
            {"name": str(relative_path), "content": content, "type": file_type}
        )

    if skipped_by_git:
        # One line per path, so a reader sees WHICH files and WHICH rule, not a count.
        logger = create_logger("ArtifactUtils")
        for relative_path, rule in skipped_by_git:
            logger.warning(
                f"Not packing '{relative_path}': git ignores it ({rule}). A committed "
                f"artifact version is immutable, so anything git hides is left out. Run "
                f"`git check-ignore -v {relative_path}` in {directory_path} to confirm."
            )

    if not files and skipped_by_git:
        # Refuse ONLY here. Without this the caller gets [] and the first failure is
        # `No manifest file found in files list` further down, which names neither git nor
        # the empty list -- so a present, correctly named manifest reads as missing.
        # A partially ignored directory is NOT refused: measured against this repo's own
        # apps, that would block three working uploads whose only ignored files are tool
        # droppings (.pytest_cache, .svamp).
        detail = "; ".join(f"'{rp}' ({rule})" for rp, rule in skipped_by_git)
        raise ValueError(
            f"No files to upload from {directory_path}: git ignores every file in it. "
            f"Ignored: {detail}. A committed artifact version is immutable, so git-ignored "
            f"files are never packed. Move the app outside the ignored path, or narrow the "
            f"rule; `git check-ignore -v <path>` names the line responsible."
        )

    return files


async def ensure_applications_collection(
    artifact_manager: ObjectProxy,
    workspace: str,
    logger: Optional[logging.Logger] = None,
) -> str:
    """
    Ensure the 'applications' collection exists in the Hypha artifact manager.

    Creates the applications collection if it doesn't exist, providing organized
    storage for BioEngine application artifacts. Ensures public read access.

    Args:
        artifact_manager: Hypha artifact manager service instance
        workspace: Hypha workspace identifier
        logger: Optional logger instance for debugging

    Returns:
        The collection ID in format 'workspace/applications'
    """
    if logger is None:
        logger = create_logger("ArtifactUtils")

    collection_id = f"{workspace}/applications"

    try:
        collection = await artifact_manager.read(collection_id)
        logger.info(f"Collection '{collection_id}' already exists")

        # Check and fix permissions if needed
        # We want permissions to be public read: {"*": "r"}
        collection_config = collection.config or {}
        permissions = collection_config.get("permissions", {})
        if permissions.get("*") != "r":
            logger.info("Updating collection permissions for public access")
            permissions["*"] = "r"
            collection_config["permissions"] = permissions
            await artifact_manager.edit(
                artifact_id=collection_id, config=collection_config
            )

    except Exception as collection_error:
        expected_error = (
            f"KeyError: \"Artifact with ID '{collection_id}' does not exist."
        )
        if expected_error in str(collection_error).strip():
            collection_manifest = {
                "name": "Applications",
                "description": f"A collection of applications for workspace {workspace}",
            }

            try:
                collection = await artifact_manager.create(
                    type="collection",
                    alias="applications",
                    manifest=collection_manifest,
                    config={
                        "permissions": {"*": "r"}
                    },  # Set public permission on create
                )
                logger.info(f"Applications collection created with ID: {collection.id}")
            except Exception as e:
                raise RuntimeError(f"Failed to create applications collection: {e}")
        else:
            raise RuntimeError(
                f"Failed to check applications collection '{collection_id}': {collection_error}"
            )

    return collection_id


async def load_manifest_from_files(
    files: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Extract and parse the manifest from a list of files.

    This function only loads and parses the manifest YAML file from the files list.
    It does NOT perform validation - use validate_manifest() for that.

    Args:
        files: List of file dictionaries

    Returns:
        Parsed manifest dictionary

    Raises:
        ValueError: If manifest file is missing or YAML is invalid
    """
    # Find manifest file
    manifest_file = None
    for file in files:
        if file["name"].lower() == "manifest.yaml":
            manifest_file = file
            break

    if not manifest_file:
        raise ValueError(
            "No manifest file found in files list. Expected 'manifest.yaml'"
        )

    # Load the manifest content
    manifest_content = manifest_file["content"]
    if manifest_file["type"] == "base64":
        # Remove `data:...` prefix if present and decode base64
        if manifest_content.startswith("data:"):
            manifest_content = manifest_content.split(",")[1]
        manifest_content = base64.b64decode(manifest_content).decode("utf-8")

    try:
        manifest = yaml.safe_load(manifest_content)
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML in manifest file: {e}")

    return manifest


#: Manifest schema version this code supports. Bumped together with the
#: bootstrap spec format in :mod:`bioengine._app.bootstrap`.
SUPPORTED_FORMAT_VERSION = "0.6.0"


_MIGRATION_MSG = (
    "BioEngine v0.11 made a hard break in the app format. Your manifest "
    "uses the legacy v0.5 layout ({reason}).\n\n"
    "Migration guide: docs/migration/v0.11.md\n\n"
    "Briefly:\n"
    "  1. Move the .py files into a Python package directory (with __init__.py).\n"
    "  2. Replace @serve.deployment(...) with @bioengine.app(num_cpus=..., pip=[...]).\n"
    "  3. In manifest.yaml: remove `deployments:`, add `format_version: 0.6.0` "
    "and `entry: my_package.module:MyClass`."
)


_ENTRY_RE = re.compile(r"^[a-z_][\w]*(\.[a-z_][\w]*)*:[A-Z]\w*$")


def validate_manifest(manifest: Dict[str, Any]) -> None:
    """Validate a v0.6.0 BioEngine app manifest.

    The new format:

    .. code-block:: yaml

        name: My App
        id: my-app
        id_emoji: '🔬'
        description: ...
        type: ray-serve
        format_version: 0.6.0
        version: 1.0.0
        entry: my_app.deployment:MyApp

    Args:
        manifest: The parsed manifest dict.

    Raises:
        ValueError: Missing required fields, wrong format_version, the
            legacy ``deployments:`` field is present, or ``entry:`` does
            not match ``package.module:ClassName``.
    """
    fmt = manifest.get("format_version")
    if fmt is None:
        raise ValueError(_MIGRATION_MSG.format(reason="missing `format_version`"))
    if str(fmt) != SUPPORTED_FORMAT_VERSION:
        if str(fmt).startswith(("0.4.", "0.5.")):
            raise ValueError(
                _MIGRATION_MSG.format(
                    reason=f"format_version {fmt!r} is no longer supported"
                )
            )
        raise ValueError(
            f"Unsupported format_version: {fmt!r}. "
            f"Expected {SUPPORTED_FORMAT_VERSION!r}."
        )

    if "deployments" in manifest:
        raise ValueError(
            _MIGRATION_MSG.format(reason="found legacy `deployments` field")
        )

    required_fields = [
        "name",
        "id",
        "id_emoji",
        "description",
        "type",
        "entry",
    ]
    for field in required_fields:
        if field not in manifest:
            raise ValueError(f"Manifest is missing required field: '{field}'")

    if manifest["type"] != "ray-serve":
        raise ValueError(
            f"Invalid manifest type: '{manifest['type']}'. Expected 'ray-serve'."
        )

    entry = manifest["entry"]
    if not isinstance(entry, str) or not _ENTRY_RE.match(entry):
        raise ValueError(
            f"Invalid 'entry' value: {entry!r}. "
            f"Expected 'package.module:ClassName' (e.g. 'demo_app.deployment:DemoApp')."
        )


def validate_artifact_id(
    manifest: Dict[str, Any],
    workspace: str,
    artifact_id: Optional[str] = None,
) -> str:
    """
    Validate and normalize the artifact ID.

    Args:
        deployment_manifest: The deployment manifest
        workspace: Hypha workspace identifier
        artifact_id: Optional artifact ID for updates

    Returns:
        Full normalized artifact ID

    Raises:
        ValueError: If artifact ID format is incorrect
    """
    if artifact_id is None:
        if "id" not in manifest:
            raise ValueError(
                "No 'artifact_id' provided and no 'id' field found in manifest"
            )
        alias = manifest["id"]

        # Validate alias format
        invalid = any(
            [
                not alias.islower(),
                "_" in alias,
                "/" in alias,
                not alias.replace("-", "_").isidentifier(),
            ]
        )
        if invalid:
            raise ValueError(
                f"Invalid artifact alias: '{alias}'. Please use lowercase letters, numbers, and hyphens only."
            )

        full_artifact_id = f"{workspace}/{alias}"
    else:
        # Use provided artifact_id, ensure it's fully qualified
        if "/" not in artifact_id:
            full_artifact_id = f"{workspace}/{artifact_id}"
        else:
            full_artifact_id = artifact_id

        # Ensure artifact belongs to workspace
        if not full_artifact_id.startswith(f"{workspace}/"):
            raise ValueError(
                f"Artifact ID '{full_artifact_id}' does not belong to workspace '{workspace}'"
            )

    return full_artifact_id


async def stage_artifact(
    artifact_manager: ObjectProxy,
    workspace: str,
    manifest: Dict[str, Any],
    logger: Optional[logging.Logger] = None,
    permissions: Optional[Dict[str, Any]] = None,
) -> Tuple["ObjectProxy", Optional[Set[str]]]:
    """
    Put an artifact into stage mode. Creates a new artifact if it doesn't exist.

    Always branches a fresh version snapshot (``edit(version='new')``); the
    caller commits with the manifest version as the tag. The manifest version
    must be strictly greater than every existing tag on the artifact — same
    or lower versions are rejected to prevent silent overwrites of published
    releases.

    Args:
        artifact_manager: Hypha artifact manager service instance
        workspace: Hypha workspace identifier
        manifest: The updated artifact manifest
        logger: Optional logger instance for debugging
        permissions: Optional permissions to set on the artifact

    Returns:
        A tuple of (staged artifact handle, the artifact's committed version tags as they
        were BEFORE the stage). The second element is captured before ``edit()`` because
        that is the only moment it can be read: once staging has begun, a later read cannot
        distinguish versions that were already published from one this call created. It is
        ``None`` when that reading could not be taken at all — ``None`` and the empty set
        are deliberately different, since a caller comparing two readings must not confuse
        "there were no versions" with "could not tell".

    Raises:
        ValueError: If the manifest is missing a version or the version is not
            strictly greater than every existing version of the artifact.
        RuntimeError: If artifact creation fails.
    """
    if logger is None:
        logger = create_logger("ArtifactUtils")

    # Get full artifact ID
    artifact_id = validate_artifact_id(manifest, workspace)

    # Define collection_id early so it's available for artifact creation
    collection_id = f"{workspace}/applications"

    # Build view_config from frontend_entry if present
    view_config = None
    frontend_entry = manifest.get("frontend_entry")
    if frontend_entry:
        entry_path = PurePosixPath(frontend_entry)
        parent = str(entry_path.parent)
        view_config = {
            "branch": "main",
            "root_directory": "" if parent == "." else parent,
            "headers": {},
            "index": entry_path.name,
        }

    # Check if artifact exists and handle collection placement
    artifact = None
    manifest_version = manifest.get("version")

    # The versions present BEFORE this function stages anything. Returned to the caller so a
    # failure message can tell "was already published" from "appeared while we were uploading",
    # and taken HERE rather than after `edit()`: the gap between the edit and a later read is a
    # window in which a concurrent uploader's commit lands INSIDE the baseline, which makes it
    # invisible as a change. That window produced a message whose two halves gave opposite
    # instructions. `None` means it could not be established and must not read as "nothing".
    versions_before: Optional[Set[str]] = None

    try:
        # Check if artifact already exists
        existing_artifact = await artifact_manager.read(artifact_id)

        # Check if artifact is in the correct collection
        current_parent_id = getattr(existing_artifact, "parent_id", None)
        if current_parent_id != collection_id:
            # Only an application artifact may be moved here. Anything else at this
            # alias belongs to someone's other work and is refused outright.
            _enforce_replaceable_artifact(
                artifact_id=artifact_id,
                artifact_type=getattr(existing_artifact, "type", None),
                current_parent_id=current_parent_id,
                collection_id=collection_id,
            )
            # REFUSE BEFORE TOUCHING IT. The version gate runs here, on the versions from
            # the read above, and NOT after the move.
            #
            # Running it after would mean an upload that is REFUSED for a non-increasing
            # version has ALREADY relocated someone's artifact: the caller gets a
            # ValueError and the artifact has silently changed collection. That is exactly
            # the harm this function refuses to do to a dataset, done to an application
            # instead, so the ordering is the whole point rather than a detail.
            #
            # Checking first costs nothing: ``set_parent`` preserves committed versions
            # (measured in a throwaway workspace -- two versions and their payloads
            # byte-identical afterwards), so the pre-move versions ARE the post-move
            # versions.
            _enforce_version_increases(
                new_version=manifest_version,
                existing_versions=[
                    v["version"]
                    for v in (getattr(existing_artifact, "versions", None) or [])
                ],
                artifact_id=artifact_id,
            )
            logger.info(
                f"Application '{artifact_id}' sits outside the applications collection "
                f"(current: {_describe_collection(current_parent_id)}, expected: "
                f"'{collection_id}'). Moving it in; its committed versions and their "
                "files are preserved."
            )
            # A TRUE MOVE, not a rebuild. The delete-and-recreate this replaces destroyed
            # the version history AND skipped the version-increase check, because that
            # check runs only in the ``if existing_artifact:`` branch below, which a
            # recreated artifact never reached.
            #
            # ``set_parent`` takes the parent POSITIONALLY -- ``parent_id=`` raises
            # TypeError.
            await artifact_manager.set_parent(artifact_id, collection_id)
            # NO re-read. An earlier revision re-read the artifact here and claimed the
            # re-read was load-bearing. It is not: removing it leaves every arm green,
            # which review demonstrated by mutation, so the claim was untested. The
            # handle from the read above is the one the edit below needs -- `edit` is
            # keyed by artifact_id, not by the handle, and `set_parent` preserves both
            # `config` and the committed versions. Using the PRE-move config is also the
            # more faithful thing, since the point of reading it is to preserve what was
            # there. One fewer RPC, and one fewer sentence that no test could falsify.

        if existing_artifact:
            # Edit existing artifact — preserve existing config, then apply overrides
            artifact_config = dict(existing_artifact.config or {})
            if permissions:
                artifact_config["permissions"] = permissions
            if view_config is not None:
                artifact_config["view_config"] = view_config

            # Enforce strict version monotonicity — uploading the same or a
            # lower version than the highest existing tag would overwrite a
            # published release. Force the author to bump manifest.yaml.
            existing_versions = [
                v["version"] for v in (existing_artifact.versions or [])
            ]
            # Same read, no extra RPC: this is the pre-edit truth.
            versions_before = {str(v) for v in existing_versions}
            _enforce_version_increases(
                new_version=manifest_version,
                existing_versions=existing_versions,
                artifact_id=artifact_id,
            )

            edit_kwargs = {
                "artifact_id": artifact_id,
                "manifest": manifest,
                "type": "application",
                "stage": True,
                "version": "new",
            }
            if artifact_config:
                edit_kwargs["config"] = artifact_config

            artifact = await artifact_manager.edit(**edit_kwargs)
            logger.info(
                f"Editing existing artifact '{artifact_id}' "
                f"(new version: {manifest_version})"
            )

    except Exception as e:
        expected_error = f"KeyError: \"Artifact with ID '{artifact_id}' does not exist."
        if expected_error not in str(e).strip():
            raise e

    # Create new artifact if it doesn't exist or was deleted
    if artifact is None:
        try:
            initial_config = {}
            if permissions:
                initial_config["permissions"] = permissions
            if view_config is not None:
                initial_config["view_config"] = view_config

            create_kwargs = {
                "parent_id": collection_id,
                "type": "application",
                "alias": artifact_id.split("/")[1],
                "manifest": manifest,
                "stage": True,
            }
            if initial_config:
                create_kwargs["config"] = initial_config

            artifact = await artifact_manager.create(**create_kwargs)
            versions_before = (
                set()
            )  # brand new: no published version, and that is KNOWN
            logger.info(f"Created new artifact '{artifact.id}'")
        except Exception as e:
            raise RuntimeError(f"Failed to create artifact '{artifact_id}': {e}")

    return artifact, versions_before


# Files whose upload URLs are asked for in one call, and the most bytes that are sent
# before the next ones are asked for. A URL is valid for an hour.
_URLS_PER_CALL = 100
_BYTES_PER_PART = 500 * 1000 * 1000


async def get_upload_urls(
    artifact_manager: ObjectProxy,
    artifact_id: str,
    file_names: List[str],
    logger: logging.Logger,
) -> Dict[str, str]:
    """
    Ask for the upload URLs of many files in one call.

    Each call costs the Hypha server about a second of CPU, however many files it names.
    Returns ``{file_name: url}``, and nothing for a file that got no URL. The caller asks
    for that one alone, so that an error names the file it belongs to.
    """
    try:
        urls = await artifact_manager.put_file(artifact_id, file_path=file_names)
    except Exception as e:
        logger.warning(
            f"Hypha gave no upload URLs for {len(file_names)} files in one call, so "
            f"they are asked for one by one: {_error_text(e)}"
        )
        return {}
    if not isinstance(urls, dict):
        return {}
    return {name: urls[name] for name in file_names if name in urls}


async def _announced_files(artifact_manager: ObjectProxy, artifact_id: str) -> Set[str]:
    """
    The files that the open stage expects, also those that were never sent.

    Hypha notes a file when it gives the upload URL, and refuses to commit while one of
    them is missing. An upload that was killed leaves such names behind.
    """
    info = await artifact_manager.read(artifact_id, version="stage", silent=True)
    return {
        entry["path"]
        for entry in getattr(info, "staging", None) or []
        if "path" in entry and not entry.get("_remove")
    }


async def _why_not_ours_any_more(
    artifact_manager: ObjectProxy,
    artifact_id: str,
    versions_at_stage: Optional[Set[str]],
) -> Optional[str]:
    """
    Why nothing may be sent to the stage any more, None if it is still open.

    An upload URL points into the version that is being made. It goes on working after
    somebody else has committed that version, and would then change a published file.
    """
    # Without the version Hypha answers as if nothing were staged.
    info = await artifact_manager.read(artifact_id, version="stage", silent=True)
    versions = {str(v["version"]) for v in getattr(info, "versions", None) or []}
    if not getattr(info, "staging", None) or (
        versions_at_stage is not None and versions - versions_at_stage
    ):
        return f"not sent, because the artifact {_NO_LONGER_STAGED}"
    return None


def _in_parts(files: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Split an upload, so that no URL ends before its file has been sent."""
    parts: List[List[Dict[str, Any]]] = [[]]
    size = 0
    for file in files:
        size += len(file["content"])
        if parts[-1] and (len(parts[-1]) >= _URLS_PER_CALL or size > _BYTES_PER_PART):
            parts.append([])
            size = len(file["content"])
        parts[-1].append(file)
    return parts


async def upload_file_to_artifact(
    artifact_manager: ObjectProxy,
    artifact_id: str,
    file_name: str,
    file_content: Union[str, bytes],
    file_type: str = None,
    logger: Optional[logging.Logger] = None,
    upload_url: Optional[str] = None,
) -> None:
    """
    Upload a file to an artifact.

    Args:
        artifact_manager: Hypha artifact manager service instance
        artifact_id: The artifact ID
        file_name: The file name/path
        file_content: The file content (str for text, str for base64, or raw bytes)
        file_type: The file type ('text', 'base64', or None for raw binary)
        logger: Optional logger instance for debugging
        upload_url: Where to send it, if the caller has asked for that already

    Raises:
        ValueError: If file type is unsupported
        RuntimeError: If file upload fails
    """
    if logger is None:
        logger = create_logger("ArtifactUtils")

    logger.info(f"Uploading file '{file_name}' to artifact...")

    if upload_url is None:
        try:
            upload_url = await artifact_manager.put_file(
                artifact_id, file_path=file_name
            )
        except Exception as e:
            raise RuntimeError(f"Failed to get upload URL for '{file_name}': {e}")

    # Prepare content for upload
    if isinstance(file_content, bytes):
        # Direct binary content
        upload_data = file_content
        content_type = "binary"
    elif file_type == "text" or (file_type is None and isinstance(file_content, str)):
        # Text content
        upload_data = file_content
        content_type = "text"
    elif file_type == "base64":
        # Decode base64 content for binary files
        if isinstance(file_content, str):
            if file_content.startswith("data:"):
                file_content = file_content.split(",")[1]
            upload_data = base64.b64decode(file_content)
            content_type = "binary"
        else:
            raise ValueError("Base64 content must be a string")
    else:
        raise ValueError(
            f"Unsupported file type '{file_type}'. Expected 'text', 'base64', or None for raw binary"
        )

    # Upload the file with timeout
    upload_timeout = httpx.Timeout(30.0)
    try:
        async with httpx.AsyncClient(timeout=upload_timeout) as client:
            if content_type == "text":
                response = await client.put(upload_url, data=upload_data)
            else:
                response = await client.put(upload_url, content=upload_data)
            response.raise_for_status()
    except Exception as e:
        raise RuntimeError(f"Failed to upload file '{file_name}': {e}")


async def remove_file_from_artifact(
    artifact_manager: ObjectProxy,
    artifact_id: str,
    file_name: str,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    Remove a file from an artifact.

    Args:
        artifact_manager: Hypha artifact manager service instance
        artifact_id: The artifact ID
        file_name: The file name/path to remove
        logger: Optional logger instance for debugging

    Raises:
        RuntimeError: If file removal fails
    """
    if logger is None:
        logger = create_logger("ArtifactUtils")

    logger.info(f"Removing file '{file_name}' from artifact...")

    try:
        await artifact_manager.remove_file(artifact_id, file_path=file_name)
    except Exception as e:
        raise RuntimeError(f"Failed to remove file '{file_name}': {e}")


async def commit_artifact(
    artifact_manager: ObjectProxy,
    artifact_id: str,
    version: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    Commit an artifact.

    Args:
        artifact_manager: Hypha artifact manager service instance
        artifact_id: The artifact ID
        version: Optional version tag (e.g. "1.0.0"). If None, Hypha assigns "v0" for the first commit, then increments (v1, v2, …) for subsequent unversioned commits.
        logger: Optional logger instance for debugging

    Raises:
        RuntimeError: If artifact commit fails
    """
    if logger is None:
        logger = create_logger("ArtifactUtils")

    try:
        kwargs = {"artifact_id": artifact_id}
        if version is not None:
            kwargs["version"] = version
        await artifact_manager.commit(**kwargs)
    except Exception as e:
        raise RuntimeError(f"Failed to commit artifact '{artifact_id}': {e}")

    logger.info(
        f"Successfully committed artifact '{artifact_id}' (version={version or 'latest'})"
    )


def get_static_site_url(artifact_id: str, server_url: str) -> str:
    """
    Return the static site URL for a BioEngine artifact.

    The URL follows the Hypha convention::

        {server_url}/{workspace}/view/{alias}/

    Args:
        artifact_id: Fully-qualified artifact ID (``workspace/alias``).
        server_url: Public base URL of the Hypha server.

    Returns:
        The public static site URL.
    """
    workspace, alias = artifact_id.split("/", 1)
    return f"{server_url}/{workspace}/view/{alias}/"


_STAGING_ASSERTION = "must be in staging mode"

# The same, found by this side.
_NO_LONGER_STAGED = f"is no longer open for this upload ({_STAGING_ASSERTION})"


def _collision_hint(upload_errors) -> str:
    """Name the ID COLLISION when the server's own error is the staging assertion.

    `AssertionError: Artifact must be in staging mode` is the error a put_file gets after
    SOMETHING ELSE committed the id mid-upload. It reads like a staging mistake on this side and
    it is not one — that misreading is precisely what the field report flagged: "the server-side
    error named staging rather than the collision".

    Note the direction: this error means the artifact is NOT staged. An earlier comment here had
    it backwards.
    """
    if any(_STAGING_ASSERTION in str(err) for _, err in upload_errors):
        return (
            " At least one upload was refused with 'must be in staging mode', which means this "
            "artifact id was COMMITTED BY SOMETHING ELSE while this upload was in progress — a "
            "concurrent upload of the same id, not a staging mistake on this side. Pick a "
            "different id and inspect what the artifact now contains; re-running under the same "
            "id will meet the strictly-greater-version refusal."
        )
    return ""


async def describe_artifact_state(
    artifact_manager: ObjectProxy,
    artifact_id: str,
    versions_at_stage: Optional[Set[str]] = None,
    logger: Optional[logging.Logger] = None,
) -> str:
    """Re-READ the artifact and describe what is actually there, for a failure message.

    The point is to assert nothing that was not read. A failed upload can leave the artifact
    staged (recoverable, nothing published changed) or committed by a concurrent uploader
    (published, not recoverable under the same id), and those want opposite actions from the
    caller. Guessing produced a message that was false in every part for the case that was
    actually reported.

    A read that itself fails is reported as UNKNOWN rather than as either outcome.
    """
    if logger is None:
        logger = create_logger("ArtifactUtils")
    # The open stage is not a harmless leftover, and this is the one place the caller will
    # read about it. While a stage is open on an artifact, Hypha's `read()` answers with the
    # PUBLISHED state without consulting the version index — so a later `deploy_app(version=X)`
    # against this id serves the published version while still reporting `version_source:
    # requested`. The deploy looks pinned and is not. Saying only "staged" leaves the caller to
    # discover that themselves.
    open_stage_warning = (
        " NOTE: the stage is left OPEN, not discarded. While it is open, a version-pinned "
        "deploy of this artifact resolves to the PUBLISHED version while still reporting the "
        "version you asked for, so resolve or supersede this upload before deploying it."
    )
    try:
        info = await artifact_manager.read(artifact_id)
    except Exception as exc:
        return (
            f"The artifact's state could NOT be re-read ({exc}), so whether anything was "
            f"published under '{artifact_id}' is UNKNOWN from here — inspect it before retrying."
        )
    try:
        versions = {str(v["version"]) for v in (getattr(info, "versions", None) or [])}
    except Exception:
        versions = set()

    # COMPARED AGAINST THE BASELINE, not against "are there any versions at all".
    #
    # Prior versions are the normal case: an app being re-uploaded has a release history, and
    # stale files to remove exist ONLY on a re-upload. Reading "some version exists" as "this
    # attempt published something" is therefore false almost every time on the removal path.
    # It also repeats the defect this helper was added to fix — stating a state that was never
    # established — one level further in.
    appeared = versions - (versions_at_stage or set())
    if appeared and versions_at_stage is not None:
        return (
            f"Re-read of '{artifact_id}': version(s) {', '.join(sorted(appeared))} appeared "
            f"while this upload was running and were not there when it staged, so SOMETHING "
            f"ELSE committed this id. A committed version is immutable, so this is not "
            f"recoverable under the same id — inspect what the artifact now contains."
        )
    if versions_at_stage is None:
        return (
            f"Re-read of '{artifact_id}': it currently has version(s) "
            f"{', '.join(sorted(versions)) if versions else 'none'}, but the versions present "
            f"when this upload staged could not be read, so whether anything was published by "
            f"this attempt is UNKNOWN from here — inspect it before retrying."
        )
    if versions:
        return (
            f"Re-read of '{artifact_id}': its published version(s) are unchanged "
            f"({', '.join(sorted(versions))}) and this attempt committed nothing. Re-run the "
            f"upload with the complete file set." + open_stage_warning
        )
    return (
        f"Re-read of '{artifact_id}': no committed version, so nothing is published from this "
        f"attempt. Re-run the upload with the complete file set." + open_stage_warning
    )


# Files of a version downloaded at once to hash them, and attempts per file.
_SNAPSHOT_CONCURRENCY = 16
_SNAPSHOT_ATTEMPTS = 3

# Entries asked for per listing. The server cuts a listing at its ``limit`` (1000 by
# default) without saying so, so a full page means there may be another.
_LIST_PAGE_SIZE = 1000


def _error_text(error: Exception) -> str:
    """
    The text of ``error``, or its type when it has none (``TimeoutError()``).

    Only the status of an HTTP error: its own text quotes the URL, and a download
    URL carries a signature that grants access to the file.
    """
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTP {error.response.status_code}"
    return str(error).strip() or repr(error)


async def list_version_files(
    artifact_manager: ObjectProxy, artifact_id: str, version: str
) -> Dict[str, Optional[int]]:
    """
    List every file of ONE version of an artifact, as ``{path: size}``.

    ``version`` is required on purpose. Without it Hypha answers for the newest
    COMMITTED version even while a new one is staged, and acting on that answer
    is how an upload came to delete files from a published version. Use
    ``version="stage"`` for the open stage.

    Hypha lists a single directory level, in pages, so this walks into
    subdirectories and reads every page.

    Args:
        artifact_manager: Hypha artifact manager service instance
        artifact_id: The artifact ID
        version: The version to list, or ``"stage"``
    """
    files: Dict[str, Optional[int]] = {}
    pending = [""]
    while pending:
        directory = pending.pop()
        kwargs = {"dir_path": directory} if directory else {}
        entries = []
        while True:
            page = await artifact_manager.list_files(
                artifact_id,
                version=version,
                limit=_LIST_PAGE_SIZE,
                offset=len(entries),
                **kwargs,
            )
            entries.extend(page)
            if len(page) < _LIST_PAGE_SIZE:
                break
        for entry in entries:
            path = f"{directory}/{entry['name']}" if directory else entry["name"]
            if entry.get("type") == "directory":
                pending.append(path)
            else:
                files[path] = entry.get("size")
    return files


async def snapshot_version(
    artifact_manager: ObjectProxy,
    artifact_id: str,
    version: str,
    errors: Optional[Dict[str, str]] = None,
) -> Dict[str, Optional[str]]:
    """
    Read one committed version back as ``{path: sha256}``.

    A file that is listed but still cannot be fetched after a few attempts maps
    to ``None``. That is not raised, because a version that was already damaged
    must not block the upload that supersedes it. Why it failed is added to
    ``errors``, if given.
    """
    paths = list(await list_version_files(artifact_manager, artifact_id, version))
    if not paths:
        return {}
    # A list of paths is answered in one call, which is most of the time saved here.
    urls = await artifact_manager.get_file(
        artifact_id, file_path=paths, version=version
    )
    limit = asyncio.Semaphore(_SNAPSHOT_CONCURRENCY)

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(60.0),
        follow_redirects=True,
        # httpx offers gzip by itself. The server would then compress each file on its way
        # out, which costs it more than sending it.
        headers={"Accept-Encoding": "identity"},
    ) as client:

        async def fetch(path: str) -> str:
            sha256 = hashlib.sha256()
            async with client.stream("GET", urls[path]) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    sha256.update(chunk)
            return sha256.hexdigest()

        async def digest(path: str) -> Tuple[str, Optional[str]]:
            async with limit:
                for attempt in range(_SNAPSHOT_ATTEMPTS):
                    try:
                        return path, await fetch(path)
                    except Exception as e:
                        if errors is not None:
                            errors[path] = _error_text(e)
                        await asyncio.sleep(attempt)
                return path, None

        return dict(await asyncio.gather(*(digest(path) for path in paths)))


def describe_snapshot_change(
    before: Dict[str, Optional[str]], after: Dict[str, Optional[str]]
) -> str:
    """
    Name what differs between two snapshots of one version; empty if nothing does.

    A file without a hash in either snapshot could not be read, which does not show
    that it changed, so only its disappearance counts.
    """
    common = set(before) & set(after)
    changes = {
        "missing": set(before) - set(after),
        "added": set(after) - set(before),
        "with different content": {
            path
            for path in common
            if None not in (before[path], after[path]) and before[path] != after[path]
        },
    }
    return "; ".join(
        f"{len(paths)} {kind} ({', '.join(sorted(paths))})"
        for kind, paths in changes.items()
        if paths
    )


async def create_application_from_files(
    artifact_manager: ObjectProxy,
    files: List[Dict[str, Any]],
    workspace: str,
    user_id: str,
    logger: Optional[logging.Logger] = None,
    permissions: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Create or update a Hypha artifact from a list of files.

    This utility function handles the common pattern of creating artifacts in Hypha
    from a list of files, including manifest validation, collection management,
    file uploads, and artifact commitment.

    When updating an existing artifact, this function will:
    1. Validate the manifest (must have type='ray-serve')
    2. Add 'created_by' field to the manifest with the provided user_id
    3. Upload all files from the provided files list into a new, staged version
    4. Only if all uploads succeed, remove files an earlier FAILED upload left in
       that stage, then commit
    5. Read the previously newest version back and raise if the upload changed it

    A new version starts empty, so it holds exactly the files in the files list.
    Files of earlier versions are never touched: committed versions are immutable.

    Args:
        artifact_manager: Hypha artifact manager service instance
        files: List of file dictionaries with keys:
               - 'name': relative file path (str)
               - 'content': file content (str or bytes)
               - 'type': 'text' for text files, 'base64' for binary files
        workspace: Hypha workspace identifier
        user_id: User ID to set as the 'created_by' field in the manifest
        logger: Optional logger instance for debugging
        permissions: Optional permissions to set on the artifact

    Returns:
        The artifact ID of the created or updated artifact

    Raises:
        ValueError: If manifest is missing, invalid, type is not 'ray-serve',
                   or artifact ID format is incorrect
        RuntimeError: If artifact creation, file upload, or commit fails, or if the
                   previously newest version is not intact after the commit

    Example:
        files = [
            {'name': 'manifest.yaml', 'content': manifest_yaml, 'type': 'text'},
            {'name': 'app.py', 'content': app_code, 'type': 'text'},
            {'name': 'data.bin', 'content': base64_data, 'type': 'base64'}
        ]
        artifact_id = await create_application_from_files(
            artifact_manager=am,
            files=files,
            workspace="my-workspace",
            user_id="user@example.com",
        )
    """
    if logger is None:
        logger = create_logger("ArtifactUtils")

    # Ensure applications collection exists
    await ensure_applications_collection(
        artifact_manager=artifact_manager,
        workspace=workspace,
        logger=logger,
    )

    # Extract and validate manifest
    application_manifest = await load_manifest_from_files(files)
    validate_manifest(application_manifest)

    # Add created_by field to the manifest
    application_manifest["created_by"] = user_id

    # Edit or create artifact, put in stage mode. Strict version monotonicity
    # is enforced inside stage_artifact, so the staged snapshot always gets a
    # fresh manifest-version tag on commit.
    artifact, versions_at_stage = await stage_artifact(
        artifact_manager=artifact_manager,
        workspace=workspace,
        manifest=application_manifest,
        logger=logger,
        permissions=permissions,
    )

    # Files already in the STAGE, which only a failed earlier upload leaves behind:
    # `edit(version="new")` starts empty on a clean artifact, but keeps what an open
    # stage already holds, and those files would be committed with this upload.
    #
    # The version must be named. Without it Hypha lists the newest COMMITTED version,
    # and `remove_file` on a name that is not staged deletes it from that version.
    # A failure here stops the upload: an unknown leftover would be published in an
    # immutable version, and an unread previous version could not be checked below.
    previous_version = None
    previous_files = {}
    reading = "the files already staged"
    try:
        leftover_files = set(
            await list_version_files(artifact_manager, artifact.id, "stage")
        ) | await _announced_files(artifact_manager, artifact.id)
        # What the newest published version holds, to prove below that it was not
        # touched.
        if versions_at_stage:
            reading = "the newest published version"
            published = await artifact_manager.read(artifact.id)
            previous_version = latest_committed_version(
                {"versions": published.versions}
            )
        if previous_version is not None:
            previous_files = await snapshot_version(
                artifact_manager, artifact.id, previous_version
            )
    except Exception as e:
        state = await describe_artifact_state(
            artifact_manager=artifact_manager,
            artifact_id=artifact.id,
            versions_at_stage=versions_at_stage,
            logger=logger,
        )
        raise RuntimeError(
            f"Upload of '{artifact.id}' stopped before any file was uploaded, because "
            f"{reading} could not be read: {_error_text(e)}. It had opened a stage for "
            f"this version, and neither committed nor discarded it. {state}"
        )
    if leftover_files:
        logger.info(
            f"The stage of '{artifact.id}' already holds {len(leftover_files)} file(s) "
            f"from an earlier upload that did not complete"
        )

    unreadable = sorted(path for path, sha in previous_files.items() if sha is None)
    if unreadable:
        logger.warning(
            f"{len(unreadable)} file(s) of '{artifact.id}' version "
            f"'{previous_version}' could not be read BEFORE this upload: "
            f"{', '.join(unreadable)}"
        )

    # Upload all files - track success
    new_files = set()
    upload_errors = []

    for part in _in_parts(files):
        urls = await get_upload_urls(
            artifact_manager, artifact.id, [file["name"] for file in part], logger
        )
        for file in part:
            file_name = file["name"]
            try:
                # Asking for a URL is such a check too, so this is as often as before.
                if file_name in urls:
                    refusal = await _why_not_ours_any_more(
                        artifact_manager, artifact.id, versions_at_stage
                    )
                    if refusal:
                        raise RuntimeError(refusal)
                await upload_file_to_artifact(
                    artifact_manager=artifact_manager,
                    artifact_id=artifact.id,
                    file_name=file_name,
                    file_content=file["content"],
                    file_type=file["type"],
                    logger=logger,
                    upload_url=urls.get(file_name),
                )
                new_files.add(file_name)
            except Exception as e:
                upload_errors.append((file_name, str(e)))
                logger.error(f"Failed to upload file '{file_name}': {e}")

    # If any uploads failed, raise an error before removing old files.
    #
    # The state is RE-READ, never assumed. An earlier version of this message asserted "left
    # STAGED and UNCOMMITTED, so no published version was changed" on every failure path, and
    # in the case actually reported from the field all three parts of that were false: the id
    # had been committed by a CONCURRENT uploader, a published version had changed, and the
    # suggested re-run met the strictly-greater-version refusal. A message that states a state
    # it never checked is worse than one that says less.
    if upload_errors:
        error_details = "; ".join([f"{name}: {err}" for name, err in upload_errors])
        state = await describe_artifact_state(
            artifact_manager=artifact_manager,
            artifact_id=artifact.id,
            versions_at_stage=versions_at_stage,
            logger=logger,
        )
        raise RuntimeError(
            f"Failed to upload {len(upload_errors)} file(s) to '{artifact.id}': "
            f"{error_details}. {len(new_files)} file(s) did upload. {state}"
            f"{_collision_hint(upload_errors)}"
        )

    # Only names listed in the stage: removing any other name would reach through to
    # the newest committed version.
    files_to_remove = leftover_files - new_files
    removal_errors = []
    if files_to_remove:
        logger.info(
            f"Removing {len(files_to_remove)} staged file(s) that are not in this upload"
        )
        for file_name in files_to_remove:
            try:
                await remove_file_from_artifact(
                    artifact_manager=artifact_manager,
                    artifact_id=artifact.id,
                    file_name=file_name,
                    logger=logger,
                )
            except Exception as e:
                removal_errors.append((file_name, str(e)))
                logger.error(f"Failed to remove old file '{file_name}': {e}")

    # A FAILED REMOVAL MUST NOT BE COMMITTED.
    #
    # This used to log "Continuing anyway..." at WARNING and commit regardless. A committed
    # artifact version is IMMUTABLE and is exactly what a deploy runs, so that published a
    # version holding a mix of this upload's files and leftovers from an earlier one —
    # permanently, under a version string that will never again mean anything else. A warning
    # is not a remedy for a thing that cannot be undone.
    #
    # Measured in the field: an upload that failed this way left "a committed, mixed
    # artifact", and the next attempt met "must be in staging mode" — the staged-mode error
    # being the first thing the user actually saw, two steps from the cause.
    #
    # Raising instead leaves the artifact STAGED and uncommitted. That is recoverable: no
    # published version changed, and the next upload re-stages from the full file set. The
    # message says so, because a caller who is not told the state cannot act on it.
    if removal_errors:
        details = "; ".join(f"{name}: {err}" for name, err in removal_errors)
        state = await describe_artifact_state(
            artifact_manager=artifact_manager,
            artifact_id=artifact.id,
            versions_at_stage=versions_at_stage,
            logger=logger,
        )
        raise RuntimeError(
            f"Upload of '{artifact.id}' did NOT complete: {len(removal_errors)} stale "
            f"file(s) could not be removed ({details}). Committing would have published a "
            f"version mixing the {len(new_files)} file(s) just uploaded with the stale one(s) "
            f"above, and a committed version cannot be corrected afterwards, so this upload "
            f"does not commit. {state}"
        )

    # Commit the artifact under the manifest version tag (always a new tag —
    # stage_artifact rejects same-or-lower versions before we reach this point).
    try:
        await commit_artifact(
            artifact_manager=artifact_manager,
            artifact_id=artifact.id,
            version=application_manifest.get("version"),
            logger=logger,
        )
    except RuntimeError as e:
        hint = _collision_hint([("", e)])
        if not hint:
            raise
        state = await describe_artifact_state(
            artifact_manager=artifact_manager,
            artifact_id=artifact.id,
            versions_at_stage=versions_at_stage,
            logger=logger,
        )
        raise RuntimeError(f"{e}. {state}{hint}")

    # A committed version is what a pinned deploy runs, so an upload that altered one
    # must not report success. The new version is already published at this point, and
    # the message says so.
    if previous_version is not None:
        published_note = (
            f"'{artifact.id}' version '{application_manifest.get('version')}' was "
            f"published, but the previously newest version '{previous_version}'"
        )
        files_now = None
        error = None
        read_errors: Dict[str, str] = {}
        try:
            files_now = await snapshot_version(
                artifact_manager, artifact.id, previous_version, errors=read_errors
            )
        except Exception as e:
            error = _error_text(e)
        # Nothing was read, so nothing can be said to have changed.
        change = (
            ""
            if files_now is None
            else describe_snapshot_change(previous_files, files_now)
        )
        # Readable before the upload and not now: an outage looks exactly like this, so
        # it is not reported as a change.
        lost = sorted(
            path
            for path, sha in previous_files.items()
            if sha is not None and files_now and files_now.get(path, "") is None
        )
        if lost:
            error = (
                f"{len(lost)} file(s) could not be read back: {', '.join(lost)} "
                f"({lost[0]}: {read_errors.get(lost[0])})"
            )
        if change:
            raise RuntimeError(
                f"{published_note} is not what it was before this upload: {change}. "
                f"Do not deploy '{previous_version}' until those files are restored."
                + (f" Besides, {error}." if error else "")
            )
        if error:
            raise RuntimeError(
                f"{published_note} could not be read back completely, so whether it is "
                f"intact is UNKNOWN: {error}. Nothing was seen to have changed. Check "
                f"its files again later; do not repeat this upload."
            )

    return artifact.id
