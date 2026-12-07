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


# --------------------------------------------------------------------------
# Hole B, continued: the two ways the first version of this guard failed open.
# Both were found in review, and both are measured defects rather than
# hypotheticals -- see the arms' own docstrings for what was observed.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "inside_the_checkout",
    [
        ".venv/lib/python3.11/site-packages/bioengine/__init__.py",
        ".dev/worktree/another-checkout/bioengine/__init__.py",
        "build/lib/bioengine/__init__.py",
    ],
)
def test_the_guard_refuses_a_stale_copy_installed_INSIDE_the_checkout(
    monkeypatch, inside_the_checkout
):
    """A copy under the repository root is still a FOREIGN copy.

    The first version of this guard asked `packer.relative_to(_REPO_ROOT)` --
    "is this file anywhere under the checkout" -- and a stale `bioengine`
    installed into `.venv/` is. MEASURED in review: 0.16.1 unpacked into
    `<checkout>/.venv/lib/.../site-packages/bioengine/` passed that guard and
    the script went on to connect. `.venv` in the project root is uv's default
    and is git-ignored here, so this is the ordinary layout, not a contrived
    one; a second checkout nested under `.dev/worktree/` and a `build/lib`
    staging copy are accepted for exactly the same reason.

    The guard now compares the resolved file against ONE expected path, so
    "under the root" is no longer enough.
    """
    mod = _load_upload_script()
    monkeypatch.setattr(
        mod.bioengine,
        "__file__",
        str(REPO_ROOT / inside_the_checkout),
        raising=False,
    )
    with pytest.raises(SystemExit) as exc:
        mod.assert_packer_is_this_checkout()
    msg = str(exc.value)
    assert "NOT this checkout's" in msg, msg
    # The message has to say where it DID expect the packer, or the reader of a
    # refusal naming two paths under the same root cannot tell them apart.
    assert "expected the packer at" in msg, msg


def test_the_guard_refuses_a_module_with_no_file_at_all(monkeypatch):
    """The fail-OPEN branch, which could not fire.

    `Path("") .resolve()` is the current directory and every `Path` is truthy,
    so a check spelled `if not Path(getattr(bioengine, "__file__", "") or "")`
    never fires. With no `__file__` the guard then compared the CWD against the
    checkout -- which, run from inside the checkout, PASSES. So the one branch
    whose whole job is to refuse when the packer cannot be identified was
    unreachable, and silently approved instead.

    The raw string is now tested before `Path` is constructed.
    """
    mod = _load_upload_script()
    monkeypatch.setattr(mod.bioengine, "__file__", None, raising=False)
    with pytest.raises(SystemExit) as exc:
        mod.assert_packer_is_this_checkout()
    assert "cannot tell which" in str(exc.value), str(exc.value)


def test_the_falsy_path_check_that_used_to_be_dead_is_really_dead(tmp_path):
    """Pins the PLATFORM FACT the arm above depends on, so it cannot rot.

    If `Path("")` were ever falsy, or `Path("").resolve()` stopped being the
    working directory, the previous arm would still pass while no longer
    describing a real hazard. Asserting the fact keeps the reason legible.
    """
    assert bool(Path("")) is True
    import os

    cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        assert Path("").resolve() == Path(tmp_path).resolve()
    finally:
        os.chdir(cwd)


def _stub_bioengine(root: Path, version: str = "0.0.1-stale") -> Path:
    """A package that satisfies the script's imports and excludes nothing.

    It must provide every name `scripts/upload_app.py` imports at module level,
    or the subprocess would die on ImportError and the arm would pass for a
    reason that has nothing to do with the guard.
    """
    pkg = root / "bioengine"
    (pkg / "utils").mkdir(parents=True)
    (pkg / "__init__.py").write_text(f'__version__ = "{version}"\n')
    (pkg / "utils" / "__init__.py").write_text(
        "def create_file_list_from_directory(*a, **k):\n"
        "    raise AssertionError('the stale packer must never be reached')\n"
        "async def create_application_from_files(*a, **k):\n"
        "    raise AssertionError('the stale packer must never be reached')\n"
        "def create_logger(*a, **k):\n"
        "    import logging\n"
        "    return logging.getLogger('stub')\n"
    )
    return pkg


def _run_script_as_main(env_extra, directory):
    """Run `scripts/upload_app.py` as `__main__`, the way a user runs it."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(env_extra)
    # An unroutable server, so that if the guard did NOT stop the run, the
    # failure is a connection attempt rather than a real upload.
    return subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "upload_app.py"),
            "-d",
            str(directory),
            "--server-url",
            "http://127.0.0.1:1",
            "--token",
            "not-a-real-token",
        ],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
        cwd=str(REPO_ROOT),
    )


REFUSAL = "Refusing to upload"


def test_the_main_block_actually_calls_the_guard(tmp_path):
    """THE PATH USERS RUN, which no other arm in this file exercises.

    Every other guard arm calls `assert_packer_is_this_checkout()` itself. That
    tests the function and says nothing about whether the code that runs ever
    calls it. MEASURED in review: deleting the single `assert_packer_is_this_checkout()`
    line from the `__main__` block left ALL arms in this file green -- the exact
    shape the issue's clause 3 forbids, a test of a guard the shipped path does
    not invoke.

    So this runs the script as a subprocess with a stale stub first on
    `PYTHONPATH` and requires the REFUSAL TEXT. Exit status alone would not do:
    with the call deleted the script also exits non-zero, just later and from a
    connection failure instead.
    """
    stub_root = tmp_path / "sp"
    _stub_bioengine(stub_root)
    app = tmp_path / "app"
    app.mkdir()
    (app / "manifest.yaml").write_text("id: x\n")

    r = _run_script_as_main({"PYTHONPATH": str(stub_root)}, app)
    out = r.stdout + r.stderr
    assert r.returncode != 0, out
    assert REFUSAL in out, f"the __main__ block did not refuse:\n{out}"
    assert "NOT this checkout's" in out, out
    # ...and it refused BEFORE doing any work: the stub's packer raises if it is
    # ever called, and the connection was never attempted.
    assert "the stale packer must never be reached" not in out, out
    assert "ConnectionError" not in out and "Connect call failed" not in out, out


def test_the_main_block_does_NOT_refuse_the_documented_invocation(tmp_path):
    """THE NEGATIVE CONTROL for the arm above, and it is what makes it mean something.

    Without this, the previous arm would pass for a script that refused every
    single run -- including the legitimate one -- which is a different defect
    with the same green.

    ⚠ IT PASSES `PYTHONPATH=<checkout>`, DELIBERATELY, and the first draft of
    this arm passed nothing and FAILED. The reason is worth keeping, because it
    is this issue's own defect showing up in the test environment: the image
    these tests run in has `bioengine` installed in `site-packages`, and
    `scripts/upload_app.py` APPENDS the checkout to `sys.path`, so the installed
    copy wins and the guard correctly refuses. Measured here: `packer: bioengine
    0.16.159 from /usr/.../site-packages/bioengine/__init__.py`, then the
    refusal.

    So "run it with no environment set up" is NOT the legitimate invocation
    wherever a `bioengine` is installed -- which is every worker image and most
    developer machines. The legitimate invocation is the one the refusal itself
    prints, and that is what this control asserts is accepted. Asserting the
    bare run were accepted would have required weakening the guard to let a
    stale installed copy through, i.e. deleting the fix.
    """
    app = tmp_path / "app"
    app.mkdir()
    (app / "manifest.yaml").write_text("id: x\n")

    r = _run_script_as_main({"PYTHONPATH": str(REPO_ROOT)}, app)
    out = r.stdout + r.stderr
    assert REFUSAL not in out, (
        "the guard refused the invocation its own refusal message recommends, "
        f"so following the instructions gets you nowhere:\n{out}"
    )
    # It did get as far as naming the packer, which is the proof the script ran
    # rather than dying earlier for an unrelated reason...
    assert "packer: bioengine" in out, out
    # ...and the packer it named is THIS checkout's, not merely some bioengine.
    assert str(REPO_ROOT) in out, out


def test_the_packer_line_names_the_IMPORTED_copys_version_not_the_installed_one():
    """Clause 2's version must belong to the module that will pack, not to a dist.

    `importlib.metadata.version("bioengine")` answers for whichever `bioengine`
    DISTRIBUTION is installed, which is not necessarily the module that got
    imported. MEASURED on a sibling implementation of this fix: with the
    checkout first on `PYTHONPATH`, `bioengine.__version__` was `0.16.171` while
    the line printed `(version 0.16.133)` -- the root checkout's editable
    install. The log then pairs one copy's PATH with another copy's VERSION,
    which is precisely the confusion clause 2 exists to remove, and it is worse
    than printing nothing because it looks like corroboration.

    `bioengine/_version.py` exists for this reason: Ray Serve ships module
    source without `.dist-info`, so dist metadata is not a reliable answer to
    "what is this module". So this asserts IDENTITY with the module attribute,
    not merely that some version string is present -- a non-empty check is what
    let the wrong number through.
    """
    mod = _load_upload_script()
    line = mod.describe_packer()
    expected = getattr(mod.bioengine, "__version__", None)
    assert expected, "bioengine has no __version__ to compare against"
    assert f"bioengine {expected}" in line, (
        "the packer line does not name the IMPORTED module's own __version__ "
        f"({expected!r}); it says {line!r}"
    )
    # ...and the path it names belongs to that same module, so the pair is
    # self-consistent rather than two facts about two different copies.
    assert (
        str(Path(mod.bioengine.__file__).resolve()) in line
        or str(mod.bioengine.__file__) in line
    ), line
