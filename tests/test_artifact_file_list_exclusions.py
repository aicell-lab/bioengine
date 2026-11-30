"""Tests for what ``create_file_list_from_directory`` refuses to ship.

A committed artifact version is immutable and is exactly what a deploy runs, so a
git-ignored local leftover swept into the file list is permanent and does not
appear in git. ``bioimage-io/model-finetune`` 0.27.3 shipped four
``.pytest_cache/`` files that way while 0.27.1 was clean.

Most of these exercise the pure helper against real temporary directories, so
they need no Hypha server. The last one is live-gated and goes the whole way to
a committed version, because the helper excluding a path and the *artifact* not
carrying it are two different claims. It creates its scratch artifact in the
test user's own workspace rather than in ``bioimage-io``, and deletes it again.

Run the live one with:
    source .env && pytest tests/test_artifact_file_list_exclusions.py --live
"""

import logging
import subprocess

import pytest

from bioengine.utils.logger import create_logger
from bioengine.utils.artifact_utils import (
    create_application_from_files,
    create_file_list_from_directory,
)


def _names(directory):
    return {f["name"] for f in create_file_list_from_directory(directory)}


def _git_init(directory, gitignore=None):
    """A real work tree, since the helper shells out to ``git check-ignore``."""
    subprocess.run(["git", "init", "-q"], cwd=directory, check=True)
    if gitignore is not None:
        (directory / ".gitignore").write_text(gitignore)


def _app(parent):
    app = parent / "my-app"
    app.mkdir(parents=True)
    (app / "manifest.yaml").write_text("id: my-app\nversion: 1.0.0\n")
    (app / "entry.py").write_text("class EntryApp: ...\n")
    return app


@pytest.fixture
def loose_app(tmp_path):
    """An app directory with no work tree above it — the Ray-actor staging case."""
    return _app(tmp_path / "staging")


@pytest.fixture
def repo_app(tmp_path):
    """``apps/my-app`` inside a checkout, which is how this repo is laid out: the
    ``.git`` directory and ``.gitignore`` sit above the uploaded directory."""

    def _make(gitignore):
        _git_init(tmp_path, gitignore)
        return _app(tmp_path / "apps")

    return _make


def test_tracked_files_are_included(repo_app):
    app = repo_app(".pytest_cache/\n")
    assert _names(app) == {"entry.py", "manifest.yaml"}


def test_gitignored_directory_is_excluded(repo_app):
    """The 0.27.3 case: pytest leaves a cache dir behind and the upload ships it."""
    app = repo_app(".pytest_cache/\n")
    cache = app / ".pytest_cache" / "v" / "cache"
    cache.mkdir(parents=True)
    (cache / "nodeids").write_text("[]")
    (app / ".pytest_cache" / "CACHEDIR.TAG").write_text("Signature: 8a477f597d28d172")

    names = _names(app)
    assert not [n for n in names if n.startswith(".pytest_cache")]
    assert "entry.py" in names, "the fix must not drop real app content"


def test_gitignored_env_file_is_excluded(repo_app):
    """`.env` is git-ignored in this repo, so the leak path is the same mechanism."""
    app = repo_app(".env\n")
    (app / ".env").write_text("HYPHA_TOKEN=not-a-real-token\n")
    assert ".env" not in _names(app)


def test_nested_gitignored_file_is_excluded(repo_app):
    """Exclusion is by path, so a rule matching deeper than the top level counts."""
    app = repo_app("*.pt\n")
    weights = app / "model_cache"
    weights.mkdir()
    (weights / "keep.json").write_text("{}")
    (weights / "local.pt").write_bytes(b"\x80\x02")

    names = _names(app)
    assert "model_cache/keep.json" in names
    assert "model_cache/local.pt" not in names


def test_dot_git_is_excluded_when_the_directory_is_a_repository_root(tmp_path):
    """``git check-ignore`` never reports ``.git`` as ignored, so the git filter alone
    would publish ``.git/config`` — and a remote URL there can carry a token."""
    app = _app(tmp_path)
    _git_init(app)
    (app / ".git" / "config").write_text('[remote "origin"]\n')

    names = _names(app)
    assert not [n for n in names if n.startswith(".git/")]
    assert names == {"entry.py", "manifest.yaml"}


def test_pycache_excluded_without_a_work_tree(loose_app):
    """No work tree: the Ray-actor caller runs against a runtime_env staging dir,
    where git cannot answer. ``__pycache__`` must still be dropped on that path."""
    pycache = loose_app / "__pycache__"
    pycache.mkdir()
    (pycache / "entry.cpython-310.pyc").write_bytes(b"\x00\x01\x02")

    names = _names(loose_app)
    assert not [n for n in names if "__pycache__" in n]
    assert names == {"entry.py", "manifest.yaml"}


def test_without_a_work_tree_ordinary_files_still_ship(loose_app):
    """The discrimination control for the test above: absent a work tree the helper
    must fall back to shipping everything except ``__pycache__``, NOT to shipping
    nothing. A filter that silently emptied the bundle would pass the assertions
    above for the wrong reason."""
    (loose_app / "scratch.txt").write_text("not ignored by anything")
    assert _names(loose_app) == {"entry.py", "manifest.yaml", "scratch.txt"}


@pytest.mark.asyncio
async def test_a_committed_version_does_not_carry_a_gitignored_file(
    tmp_path, hypha_client, artifact_manager
):
    """The clause the unit tests above cannot settle: that the *artifact* is clean.

    The scratch artifact is created in the connected user's own workspace, not in
    ``bioimage-io``, and is deleted on the way out. The staged file is asserted to
    be git-ignored before the upload, so a silent no-op in the staging step cannot
    make the absence assertion pass for the wrong reason.
    """
    _git_init(tmp_path, ".pytest_cache/\n")
    alias = "gitignore-exclusion-test-pytest"
    app = _app(tmp_path / "apps")
    (app / "manifest.yaml").write_text(
        "name: Gitignore Exclusion Test\n"
        f"id: {alias}\n"
        'id_emoji: "🧪"\n'
        'description: "Temporary app used to test gitignored-file exclusion"\n'
        "type: ray-serve\n"
        "format_version: 0.6.0\n"
        "version: 1.0.0\n"
        "entry: entry:EntryApp\n"
        "authors:\n"
        '  - {name: "Test"}\n'
        "license: MIT\n"
        "authorized_users:\n"
        '  - "*"\n'
    )
    (app / "entry.py").write_text(
        "import bioengine\n\n\n"
        '@bioengine.app(ray_actor_options={"num_cpus": 0, "num_gpus": 0})\n'
        "class EntryApp:\n    pass\n"
    )
    cache = app / ".pytest_cache"
    cache.mkdir()
    (cache / "CACHEDIR.TAG").write_text("Signature: 8a477f597d28d172")

    staged = subprocess.run(
        ["git", "-C", str(app), "check-ignore", ".pytest_cache/CACHEDIR.TAG"],
        capture_output=True,
        text=True,
    )
    assert (
        staged.returncode == 0
    ), "the staging step did nothing: git does not ignore it"

    files = create_file_list_from_directory(app)
    workspace = hypha_client.config.workspace
    artifact_id = f"{workspace}/{alias}"

    try:
        await artifact_manager.delete(artifact_id)
    except Exception:
        pass

    try:
        saved_id = await create_application_from_files(
            artifact_manager=artifact_manager,
            files=files,
            workspace=workspace,
            user_id=hypha_client.config.user["id"],
        )
        committed = await artifact_manager.list_files(
            artifact_id=saved_id, version="1.0.0"
        )
        names = {f["name"] for f in committed}
        assert ".pytest_cache" not in names
        assert {"manifest.yaml", "entry.py"} <= names
    finally:
        try:
            await artifact_manager.delete(artifact_id)
        except Exception:
            pass


# ── the drop must be AUDIBLE, and an all-ignored directory must refuse ─────────────────
#
# The skipping itself is deliberate and tested above. What these pin is that it is no longer
# SILENT. Two failure shapes, and they differ in how loud they already were:
#
#   * every file ignored -> the packer returned [] and the first error was
#     "No manifest file found in files list", which names neither git nor the empty list, so a
#     present and correctly named manifest reads as missing.
#   * one asset ignored  -> no error at all. The upload SUCCEEDS, the version commits
#     IMMUTABLY, and the app fails later at import against something nobody can amend.
#
# A partially ignored directory is deliberately NOT refused: measured against this repo's own
# apps, refusing on any ignored path would block three working uploads whose only ignored files
# are tool droppings (.pytest_cache/, .svamp/).


def test_an_all_ignored_app_directory_refuses_and_names_the_rule(tmp_path):
    _git_init(tmp_path, "scratch/\n")
    app = tmp_path / "scratch" / "my-app"
    app.mkdir(parents=True)
    (app / "manifest.yaml").write_text("id: demo\n")
    (app / "my_deployment.py").write_text("x = 1\n")

    with pytest.raises(ValueError) as excinfo:
        create_file_list_from_directory(app)

    message = str(excinfo.value)
    # It must blame git, not the manifest: the manifest is present and correctly named.
    assert "git ignores every file" in message, message
    assert "No manifest file found" not in message, message
    # and it must name a path AND the rule line responsible
    assert "manifest.yaml" in message, message
    assert "scratch/" in message, message
    assert "check-ignore" in message, message


class _Capture(logging.Handler):
    """Collects records from the module's OWN logger.

    ``caplog`` cannot see these. ``create_logger`` sets ``propagate = False`` deliberately --
    the logger module documents the handler-duplication bug that motivated it -- so records go
    to that logger's StreamHandler and never reach the root handler pytest installs. Measured:
    the warning appeared in captured stderr while ``caplog.records`` was empty, which would read
    as "no warning emitted" and is the opposite of the truth.

    A consumer who wants these elsewhere must attach a handler to ``ArtifactUtils`` as well; that
    is the module-wide convention here, not something this change introduces.
    """

    def __init__(self):
        super().__init__(logging.WARNING)
        self.records = []

    def emit(self, record):
        self.records.append(record)


def test_a_partially_ignored_directory_still_packs_and_warns_per_path(tmp_path):
    _git_init(tmp_path, "*.pt\n")
    app = _app(tmp_path)
    (app / "assets").mkdir()
    (app / "assets" / "weights.pt").write_bytes(b"\x00weights")

    cap = _Capture()
    logger = create_logger("ArtifactUtils")
    logger.addHandler(cap)
    try:
        names = {f["name"] for f in create_file_list_from_directory(app)}
    finally:
        logger.removeHandler(cap)

    # The list is unchanged from today's behaviour: the asset is still dropped.
    assert "assets/weights.pt" not in names
    assert {"manifest.yaml"} <= names

    # ONE warning for the one dropped path, naming the file and the rule.
    warnings = [r.getMessage() for r in cap.records]
    dropped = [w for w in warnings if "assets/weights.pt" in w]
    assert len(dropped) == 1, warnings
    assert "*.pt" in dropped[0], dropped[0]
    assert "immutable" in dropped[0], dropped[0]


def test_an_empty_directory_in_a_work_tree_does_not_blame_git(tmp_path):
    """The control: nothing ignored, nothing packed. The refusal is about GIT, not emptiness.

    Without this, `if not files` alone would raise here too and the message would blame
    git-ignore for a directory that simply has no files in it.
    """
    _git_init(tmp_path, "*.pt\n")
    app = tmp_path / "empty-app"
    app.mkdir()

    assert create_file_list_from_directory(app) == []


def test_pycache_only_directory_does_not_blame_git(tmp_path):
    """__pycache__ is excluded unconditionally, with no .gitignore involved.

    So a directory holding only __pycache__ packs to [] with nothing git-ignored, and must not
    raise a git-ignore error. This separates the unconditional exclusion from the git one.
    """
    # The .gitignore MATTERS here. With `_git_init(tmp_path, None)` this passed for the wrong
    # reason: nothing was git-ignored, so no ordering bug could show. `__pycache__/` is in this
    # repository's own .gitignore and in most global excludes, and with the git check running
    # first this directory RAISED "git ignores every file in it" -- the exact misblame this
    # control claims to prevent.
    _git_init(tmp_path, "__pycache__/\n")
    app = tmp_path / "pyc-app"
    (app / "__pycache__").mkdir(parents=True)
    (app / "__pycache__" / "x.pyc").write_bytes(b"\x00pyc")

    assert create_file_list_from_directory(app) == []


@pytest.mark.parametrize(
    "filename",
    [
        "modèle.secret",  # a byte above 0x80: octal-escaped unless core.quotePath is off
        "od\td.secret",  # a tab: quoted REGARDLESS of core.quotePath
        'a"b.secret',  # a double quote: likewise
        "a\\b.secret",  # a backslash: likewise
        "a\nb.secret",  # a newline: likewise, and the one case -z covers that no flag can
    ],
)
def test_an_ignored_file_with_an_awkward_name_is_still_excluded(tmp_path, filename):
    """git QUOTES such paths, and a quoted name matches nothing, so the file was packed.

    ``check-ignore`` C-quotes any path holding a byte above 0x80, a tab, a newline, a ``"`` or a
    ``\\``. The quoted string never equals the path ``rglob`` produced, so the file is not
    recognised as ignored and is PACKED -- the opposite of the protection, and on a path the
    docstring calls a credential path.

    Measured across three versions of this helper, with ``*.secret`` ignored:

        filename          before        core.quotePath=false     -z
        plain.secret      excluded      excluded                 excluded
        modèle.secret     PACKED        excluded                 excluded
        od<TAB>d.secret   PACKED        PACKED                   excluded
        a"b.secret        PACKED        PACKED                   excluded
        a\\b.secret        PACKED        PACKED                   excluded

    So ``core.quotePath=false`` fixed only the high-byte column. An earlier commit message of
    mine claimed it fixed the tab case; that was wrong, and this parametrisation is what would
    have caught it. ``-z`` covers every byte because it stops quoting altogether.
    """
    _git_init(tmp_path, "*.secret\n")
    app = _app(tmp_path)
    (app / filename).write_text("ignored, and its name needs quoting")

    names = {f["name"] for f in create_file_list_from_directory(app)}

    assert filename not in names, f"a git-ignored file was packed: {sorted(names)}"
    assert "manifest.yaml" in names


def test_a_negated_rule_does_not_count_as_ignored(tmp_path):
    """`!keep.pt` means NOT ignored, and must not be dropped or reported.

    ``check-ignore -v`` prints paths matched by a negation rule as well, which plain
    ``check-ignore`` does not. Taking every printed line as ignored therefore dropped a file the
    author had explicitly un-ignored, and told the caller a false reason for it. Measured before
    the fix: with ``*.pt`` plus ``!keep.pt``, ``keep.pt`` went from packed to dropped with a
    WARNING naming ``.gitignore:2:!keep.pt``; and with ``*.yaml`` plus ``!manifest.yaml`` the
    packer RAISED "git ignores every file in it" over a directory whose manifest was fine.
    """
    _git_init(tmp_path, "*.pt\n!keep.pt\n")
    app = _app(tmp_path)
    (app / "keep.pt").write_bytes(b"\x00kept")
    (app / "drop.pt").write_bytes(b"\x00dropped")

    cap = _Capture()
    logger = create_logger("ArtifactUtils")
    logger.addHandler(cap)
    try:
        names = {f["name"] for f in create_file_list_from_directory(app)}
    finally:
        logger.removeHandler(cap)

    assert "keep.pt" in names, f"an explicitly un-ignored file was dropped: {names}"
    assert "drop.pt" not in names
    assert not [
        w for w in (r.getMessage() for r in cap.records) if "keep.pt" in w
    ], "a negated path was reported as git-ignored"


def test_a_git_ignored_pycache_produces_no_warning(tmp_path):
    """__pycache__ is excluded unconditionally, so it must never be REPORTED as a git drop.

    Checking git before the unconditional skip turned every .pyc into a WARNING. Measured on this
    repository's 13 app directories: 169 warnings, 162 of them __pycache__; model-finetune alone
    emitted 102 of which 5 were real. A dropped weights file would be one line among a hundred
    identical ones, which is not a caller learning what was skipped.
    """
    _git_init(tmp_path, "__pycache__/\n")
    app = _app(tmp_path)
    (app / "__pycache__").mkdir()
    (app / "__pycache__" / "x.pyc").write_bytes(b"\x00pyc")

    cap = _Capture()
    logger = create_logger("ArtifactUtils")
    logger.addHandler(cap)
    try:
        names = {f["name"] for f in create_file_list_from_directory(app)}
    finally:
        logger.removeHandler(cap)

    assert "__pycache__/x.pyc" not in names
    assert "manifest.yaml" in names
    assert cap.records == [], [r.getMessage() for r in cap.records]
