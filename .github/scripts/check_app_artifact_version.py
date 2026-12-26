#!/usr/bin/env python3
"""Gate PRs that touch an app under ``apps/`` on its manifest version.

For each app the PR touches, require:

1. ``version`` in ``apps/<app>/manifest.yaml`` is strictly greater (PEP 440) than the same field
   on the base branch; and
2. unless the app is listed in ``UNPUBLISHED_REFERENCE_APPS``, that exact version already exists
   in the published Hypha artifact's version list.

Leg 2 is a *membership* test, not "greater than published", and that is the reverse of the GHCR
rule in ``version-check.yml``. The app workflow uploads the new version while the PR is a draft
and marks it ready afterwards, so by gate time the manifest version equals the newest published
one; a "strictly greater" rule here would reject every correctly prepared PR.

**Both legs apply to every app**, and the apps are discovered from the manifests on BOTH refs.

Two deliberate choices, each with a defect behind it:

* Not a hardcoded list. PR #466 changed ``apps/omezarr-view/deployment.py`` with no bump, the app
  was not in the list, the gate skipped it, the artifact never received the change, and the live
  app answered 404 for twenty minutes weeks later while reporting itself healthy.
* Not the head ref alone. A PR that DELETES a manifest would otherwise make its app invisible
  here, and the gate would pass -- green, while removing a published app -- with a message
  contradicting the changed-files list printed above it.

A PR that removes an app's WHOLE directory is skipped for that app, with a line in the log saying
so; a PR that deletes only the manifest and leaves other files behind is refused.
An app that is absent on the base because an earlier commit removed it is NOT new: leg 1 compares
against the version it had before that removal, so removing an app and re-adding it with changed
code at the same, already published, version is refused.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.error
import urllib.request

import yaml
from packaging.version import InvalidVersion, Version

# Apps deliberately exempt from the membership leg because they are REFERENCE material that is
# not published at all. Named explicitly, one per line, so exempting an app is a visible edit
# rather than a silent consequence of it happening to 404 today -- "it is not published" must not
# be its own excuse for not checking that it is published.
UNPUBLISHED_REFERENCE_APPS = {
    "demo-app",
    "composition-demo",
}

# Artifact id overrides for apps whose published id is not `bioimage-io/<dir>`.
ARTIFACT_ID_OVERRIDES = {
    "composition-demo": "bioimage-io/bioengine-composition-demo",
    "fibsem-mito-analysis": "bioimage-io/em-mito-analyzer",
}


def artifact_id_for(app: str) -> str | None:
    """The published artifact this app's version must exist in, or None if it is exempt."""
    if app in UNPUBLISHED_REFERENCE_APPS:
        return None
    return ARTIFACT_ID_OVERRIDES.get(app, f"bioimage-io/{app}")


# Not read from HYPHA_SERVER_URL: that variable is set to a different server on
# developer machines, and an ambient value silently pointing the gate at a host
# that does not hold these artifacts is how a required check stops checking.
DEFAULT_SERVER_URL = "https://hypha.aicell.io"
HTTP_TIMEOUT = 30


class GateError(Exception):
    """A condition the gate must never resolve as pass."""


def discover_apps(*refs: str) -> list[str]:
    """Every app directory that has a manifest at ANY of ``refs``.

    The union, not the head alone. A PR that deletes ``apps/<x>/manifest.yaml`` would otherwise
    remove that app from this list entirely, and the gate would print "No app changed" and exit 0
    while the diff it had just printed removed a published app.

    Read from the tree rather than hardcoded, so an app added later is gated the day it lands
    without anyone remembering this file.
    """
    out: set[str] = set()
    for ref in refs:
        for line in git("ls-tree", "--name-only", "-d", ref, "apps/").splitlines():
            # NOT str.removeprefix: that is Python 3.9+, and this script is also run by hand on
            # machines whose system python is older. CI pins 3.11, so the failure would only ever
            # appear locally -- which is where someone checks a gate before trusting it.
            entry = line.strip().rstrip("/")
            app = entry[len("apps/") :] if entry.startswith("apps/") else entry
            if app and manifest_version(ref, app) is not None:
                out.add(app)
    return sorted(out)


def git(*args: str) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise GateError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def files_under(ref: str, prefix: str) -> list[str]:
    """Every file path under ``prefix`` at ``ref`` (empty when the directory is gone)."""
    return [
        line
        for line in git("ls-tree", "-r", "--name-only", ref, prefix).splitlines()
        if line
    ]


def manifest_version(ref: str, app: str) -> str | None:
    """``version`` from the app's manifest at ``ref``, or None if absent there."""
    path = f"apps/{app}/manifest.yaml"
    exists = subprocess.run(
        ["git", "cat-file", "-e", f"{ref}:{path}"], capture_output=True
    )
    if exists.returncode != 0:
        return None
    manifest = yaml.safe_load(git("show", f"{ref}:{path}"))
    version = (manifest or {}).get("version")
    if not version:
        raise GateError(f"no 'version' field in {path} at {ref}")
    return str(version)


def version_before_removal(ref: str, app: str) -> tuple[str, str] | None:
    """``(version, commit)`` for an app whose manifest was deleted somewhere in ``ref``'s history.

    ``version`` is what the manifest said just before the most recent commit that deleted it, and
    ``commit`` is that deleting commit. None when ``ref``'s history never deleted the manifest,
    i.e. the app is genuinely new.

    This closes a two-PR hole. Removing a whole app is skipped (see ``check_app``), so without
    this an app could be removed in one PR and re-added in the next with changed code at its
    already-published version: the second PR would find no manifest on the base, call the app
    new, skip the increase check, and pass the membership leg because that version IS published
    -- the code and the published artifact would differ and nothing would force a bump.
    """
    path = f"apps/{app}/manifest.yaml"
    # Absence of a deleting commit means "never removed" only when the history is complete. In a
    # shallow clone the deletion can sit below the cut, and the app would read as new -- the
    # hole this function exists to close. Refuse rather than guess.
    if git("rev-parse", "--is-shallow-repository").strip() == "true":
        raise GateError(
            f"apps/{app}/manifest.yaml is absent at {ref} and this clone is shallow, so it "
            f"cannot tell a new app from a removed one. Fetch full history (fetch-depth: 0)."
        )
    commit = git(
        "log", "-1", "--no-renames", "--diff-filter=D", "--format=%H", ref, "--", path
    ).strip()
    if not commit:
        return None
    version = manifest_version(f"{commit}^", app)
    if version is None:
        raise GateError(
            f"git reports {commit} deleted {path}, but the manifest is not at its parent"
        )
    return version, commit


def published_versions(artifact_id: str, server_url: str) -> list[str] | None:
    """Versions published for ``artifact_id``, or None if it does not exist.

    Anything other than a 200 or a 404 is an error, never an empty list: a
    timeout or 5xx read as "version absent" would fail the gate toward green
    on the next run, and read as "present" would skip the check entirely.
    """
    server_url = server_url.rstrip("/")
    workspace, alias = artifact_id.split("/", 1)
    url = f"{server_url}/{workspace}/artifacts/{alias}"
    try:
        with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT) as response:
            status = response.status
            body = response.read()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise GateError(f"GET {url} returned HTTP {error.code}") from error
    except (urllib.error.URLError, OSError) as error:
        raise GateError(f"GET {url} failed: {error}") from error

    if status != 200:
        raise GateError(f"GET {url} returned HTTP {status}")
    try:
        payload = json.loads(body)
        versions = [entry["version"] for entry in payload["versions"]]
    except (ValueError, KeyError, TypeError) as error:
        raise GateError(f"GET {url} returned an unreadable payload: {error}") from error
    return versions


def is_published(version: str, published: list[str]) -> bool:
    """Membership, comparing normalised PEP 440 versions where parseable."""
    try:
        wanted = Version(version)
    except InvalidVersion:
        return version in published
    for candidate in published:
        if candidate == version:
            return True
        try:
            if Version(candidate) == wanted:
                return True
        except InvalidVersion:
            continue
    return False


def newest(published: list[str]) -> str:
    """Newest PEP 440 version in the list, for the failure message only."""
    parseable = []
    for candidate in published:
        try:
            parseable.append(Version(candidate))
        except InvalidVersion:
            continue
    return str(max(parseable)) if parseable else "none"


def check_app(
    app: str,
    artifact_id: str | None,
    main_ref: str,
    head_ref: str,
    server_url: str,
) -> list[str]:
    """Run the applicable legs for one app; return failure messages (empty = pass).

    Leg 1 (the manifest version increased) runs for EVERY app. Leg 2 (that version is already
    published) runs only when ``artifact_id`` is given — i.e. when ``artifact_id_for(app)``
    returned one, which it does for every app except ``UNPUBLISHED_REFERENCE_APPS``.
    """
    new_version = manifest_version(head_ref, app)
    old_version = manifest_version(main_ref, app)

    if new_version is None:
        # The manifest is gone at the head. Because apps are discovered from BOTH refs, this is
        # reachable, and it is a REMOVAL rather than a mystery: the app existed on the base.
        if old_version is not None:
            # A WHOLE-APP removal -- nothing left under apps/<app>/ at the head -- has no version
            # to compare and nothing to publish, so it is SKIPPED, and the log says so. It is not
            # a pass of either leg. Refusing it instead made every removal PR red by design, and
            # a required check that is expected to fail is one people learn to override.
            if not files_under(head_ref, f"apps/{app}/"):
                print(
                    f"ℹ️  apps/{app}: REMOVED at {head_ref} (it is {old_version} on {main_ref}); "
                    f"no files remain, so neither leg applies. SKIPPED, not passed."
                )
                return []
            # The manifest alone is gone and code remains: that app would still ship, ungated.
            return [
                f"apps/{app}/manifest.yaml was REMOVED (it is {old_version} on {main_ref}) "
                f"but other files under apps/{app}/ remain. Remove the whole app directory, "
                f"or restore its manifest."
            ]
        raise GateError(
            f"apps/{app}/manifest.yaml is missing at {head_ref} and {main_ref}"
        )

    if old_version is None:
        removed = version_before_removal(main_ref, app)
        if removed is not None:
            old_version, removed_in = removed
            print(
                f"ℹ️  apps/{app} is absent on {main_ref} but was removed in {removed_in[:12]} at "
                f"{old_version}; a re-added app must be bumped past that version"
            )

    failures = []
    if old_version is None:
        print(f"ℹ️  apps/{app} is new on {main_ref}; skipping the increase check")
    else:
        try:
            increased = Version(new_version) > Version(old_version)
        except InvalidVersion as error:
            raise GateError(f"apps/{app}/manifest.yaml: {error}") from error
        if increased:
            print(f"✅ apps/{app}: version increased {old_version} -> {new_version}")
        else:
            failures.append(
                f"apps/{app}/manifest.yaml version ({new_version}) is not greater "
                f"than {main_ref}'s ({old_version}). Bump it."
            )

    if artifact_id is None:
        # Leg 1 only. Said out loud so a reader of the log can tell "this app is not
        # membership-gated" from "leg 2 ran and passed" -- silence between those two is how a
        # check stops checking without anyone noticing.
        print(
            f"ℹ️  apps/{app}: bump leg only — listed in UNPUBLISHED_REFERENCE_APPS, "
            f"so its version is not required to be published"
        )
        return failures

    published = published_versions(artifact_id, server_url)
    if published is None:
        failures.append(
            f"artifact {artifact_id} does not exist, so apps/{app} version "
            f"{new_version} cannot be published"
        )
    elif is_published(new_version, published):
        print(f"✅ apps/{app}: version {new_version} is published to {artifact_id}")
    else:
        failures.append(
            f"apps/{app} version {new_version} is not published to {artifact_id} "
            f"(newest published: {newest(published)}). Upload it before marking "
            f"this PR ready."
        )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-ref", required=True, help="PR base, for the file diff")
    parser.add_argument("--head-ref", required=True, help="PR head")
    parser.add_argument(
        "--main-ref",
        default="origin/main",
        help="ref the manifest version must exceed (default: origin/main)",
    )
    parser.add_argument(
        "--server-url",
        default=DEFAULT_SERVER_URL,
        help=f"Hypha server holding the artifacts (default: {DEFAULT_SERVER_URL})",
    )
    args = parser.parse_args()

    try:
        print(f"Comparing {args.base_ref}...{args.head_ref}")
        changed = git("diff", "--name-only", args.base_ref, args.head_ref).splitlines()
        print("Changed files:")
        for path in changed:
            print(f" - {path}")

        # EVERY app with a manifest, not just the two that are membership-gated. PR #466
        # changed apps/omezarr-view/deployment.py with no bump, nothing stopped it, and the
        # published artifact never received the change -- which surfaced weeks later as a
        # twenty-minute public outage.
        gated = {
            app: artifact_id_for(app)
            for app in discover_apps(args.main_ref, args.head_ref)
            if any(path.startswith(f"apps/{app}/") for path in changed)
        }
        if not gated:
            print("✅ No app changed. Skipping app version check.")
            return 0

        failures = []
        for app, artifact_id in sorted(gated.items()):
            print(f"\n--- apps/{app} ({artifact_id}) ---")
            failures += check_app(
                app, artifact_id, args.main_ref, args.head_ref, args.server_url
            )
    except GateError as error:
        print(f"❌ {error}")
        return 1

    if failures:
        print()
        for failure in failures:
            print(f"❌ {failure}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
