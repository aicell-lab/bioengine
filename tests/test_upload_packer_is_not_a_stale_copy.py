"""The packer's exclusions must not depend on git, or on which copy got imported.

TWO INDEPENDENT HOLES, and this file covers both. They are independent in the
sense that fixing either one alone still leaves a credential path open:

  A. The exclusion of `.env` used to come only from `git check-ignore`. That needs
     a WORK TREE, and two real callers have none -- a Ray actor packing a
     directory it was handed, and anyone packing a directory outside a
     repository. On that path a `.env` next to the manifest shipped.
  B. `scripts/upload_app.py` appends the checkout to `sys.path`, so an OLDER
     `bioengine` installed in the environment wins. That older copy's packer has
     no exclusions at all, so the rules in this repository are present in the
     source and absent at run time, with nothing in the output saying which copy
     packed the upload.

WHY THESE ARMS WOULD GO RED AGAINST THE OLD BEHAVIOUR, which is the property
asked for rather than merely "they pass now":

  * `test_a_dotenv_is_excluded_with_no_work_tree` and
    `test_loose_bytecode_is_excluded_with_no_work_tree` construct a directory
    with NO repository anywhere above it, so the git filter contributes nothing.
    Against a packer that leaves `.env`/`*.pyc` to git they fail, because git is
    not there to answer. `test_the_git_filter_is_really_silent_here` is the
    control that proves the premise -- without it, these two could be passing
    because git quietly caught the files after all, which would make them a test
    of something else entirely.
  * `test_the_guard_refuses_a_packer_from_outside_the_checkout` drives the real
    guard with `bioengine.__file__` pointed at a site-packages-shaped path, which
    is exactly case B. Against the unguarded script it does not raise.

A committed artifact version is immutable and must never be deleted, so each of
these is a permanent-consequence path, not a tidiness one.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from bioengine.utils import create_file_list_from_directory

REPO_ROOT = Path(__file__).resolve().parent.parent


def _names(directory):
    return [f["name"] for f in create_file_list_from_directory(directory)]


@pytest.fixture
def app_outside_any_repo(tmp_path):
    """An app directory with NO work tree above it.

    `tmp_path` is under /tmp, which is not inside a repository -- but that is an
    assumption about the machine, so `test_the_git_filter_is_really_silent_here`
    asserts it rather than trusting it.
    """
    app = tmp_path / "app"
    app.mkdir()
    (app / "manifest.yaml").write_text("id: test-app\nversion: 0.0.1\n")
    (app / "entry.py").write_text("x = 1\n")
    return app


def test_the_git_filter_is_really_silent_here(app_outside_any_repo):
    """THE PREMISE OF THIS FILE, asserted instead of assumed.

    If `tmp_path` happened to sit inside a work tree, the two arms below would be
    testing git's `.gitignore` handling rather than the unconditional exclusions,
    and they would pass for the wrong reason. `git rev-parse` must fail here.
    """
    proc = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=app_outside_any_repo,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0 or proc.stdout.strip() != "true", (
        "this directory IS inside a work tree, so the git filter is live and the "
        f"arms in this file do not measure what they claim. stdout={proc.stdout!r}"
    )


def test_a_dotenv_is_excluded_with_no_work_tree(app_outside_any_repo):
    """The credential case. `.env` must be dropped where git cannot answer."""
    (app_outside_any_repo / ".env").write_text("HYPHA_TOKEN=not-a-real-token\n")
    names = _names(app_outside_any_repo)
    assert ".env" not in names, (
        "a .env was packed into an upload. A committed version is immutable, so "
        f"this credential could never be removed. packed={names!r}"
    )
    # ...and the real files still ship: an exclusion that drops everything would
    # also satisfy the assertion above.
    assert "manifest.yaml" in names and "entry.py" in names


@pytest.mark.parametrize("fname", [".env.local", ".env.production", ".env.bak"])
def test_dotenv_variants_are_excluded_too(app_outside_any_repo, fname):
    """`.env.local` is as much a credential file as `.env`."""
    (app_outside_any_repo / fname).write_text("TOKEN=not-a-real-token\n")
    assert fname not in _names(app_outside_any_repo)


@pytest.mark.parametrize("fname", ["environment.py", "env_utils.py", "envoy.yaml"])
def test_files_that_merely_start_with_env_still_ship(app_outside_any_repo, fname):
    """THE NEGATIVE SIDE of the prefix rule.

    Matching `.env` as a prefix must not swallow honest files. Without this arm a
    packer that dropped everything containing "env" would pass every assertion
    above while silently breaking apps.
    """
    (app_outside_any_repo / fname).write_text("# real source\n")
    assert fname in _names(app_outside_any_repo)


def test_loose_bytecode_is_excluded_with_no_work_tree(app_outside_any_repo):
    """A `.pyc` NOT inside `__pycache__`. The `__pycache__` rule alone misses it."""
    (app_outside_any_repo / "stale.pyc").write_bytes(b"\x00\x01\x02")
    names = _names(app_outside_any_repo)
    assert "stale.pyc" not in names, f"loose bytecode was packed: {names!r}"
    assert "manifest.yaml" in names


def test_a_dotenv_in_a_subdirectory_is_excluded(app_outside_any_repo):
    """Nested, because a root-only check is the easy wrong implementation."""
    sub = app_outside_any_repo / "config"
    sub.mkdir()
    (sub / ".env").write_text("SECRET=not-a-real-token\n")
    (sub / "settings.py").write_text("x = 2\n")
    names = _names(app_outside_any_repo)
    assert not [n for n in names if n.endswith(".env")], f"packed={names!r}"
    assert "config/settings.py" in names


# --------------------------------------------------------------------------
# Hole B: which copy of bioengine does the packing
# --------------------------------------------------------------------------


def _load_upload_script():
    """Import scripts/upload_app.py as a module, by path.

    Loaded by path rather than by package name because it is a script, not a
    module in the package, and because importing it is the only way to drive the
    guard that is actually shipped instead of a copy of its logic.
    """
    path = REPO_ROOT / "scripts" / "upload_app.py"
    spec = importlib.util.spec_from_file_location("_upload_app_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_guard_accepts_this_checkouts_packer():
    """The no-op side. Run from the checkout, the guard must not refuse."""
    mod = _load_upload_script()
    mod.assert_packer_is_this_checkout()  # must not raise


def test_the_guard_refuses_a_packer_from_outside_the_checkout(monkeypatch):
    """HOLE B. An older installed copy packing the upload must be refused.

    The path used is site-packages-shaped because that is where the stale copy
    actually lived. The guard's decision is "is this file inside the checkout",
    so any outside path exercises the same branch.
    """
    mod = _load_upload_script()
    monkeypatch.setattr(
        mod.bioengine,
        "__file__",
        "/somewhere/envs/bioengine/lib/python3.11/site-packages/bioengine/__init__.py",
        raising=False,
    )
    with pytest.raises(SystemExit) as exc:
        mod.assert_packer_is_this_checkout()
    msg = str(exc.value)
    # The message has to be ACTIONABLE, not merely a refusal: the person hitting
    # this needs to know which copy was imported and what to run instead.
    assert "site-packages" in msg, msg
    assert "PYTHONPATH" in msg, msg
    assert "immutable" in msg, msg


def test_the_packer_is_named_on_every_run():
    """Clause: the output says which bioengine assembled the file list.

    A silent wrong-copy run is the part that made this defect invisible, so the
    line is required whether the guard refuses or passes.
    """
    mod = _load_upload_script()
    line = mod.describe_packer()
    assert "bioengine" in line
    assert (
        str(REPO_ROOT) in line
    ), f"the packer line does not name the copy that was imported: {line!r}"
