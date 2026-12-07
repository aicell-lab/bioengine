"""``scripts/upload_app.py`` refuses to pack with a ``bioengine`` that is not its own.

## The failure this prevents

The script appends the checkout root to ``sys.path`` rather than inserting it,
so an installed ``bioengine`` wins. That is a deliberate, separately tested
decision — a ``pip install "bioengine[cli]"`` user should get the package they
installed — and this module does NOT change it.

What was never priced is that the code deciding which files leave the machine
lives in that package. An older installed copy therefore silently un-applies
every exclusion added since it was built. Measured on a development machine
2026-12-07: a system-wide ``bioengine 0.16.1`` won over the checkout, its
packer had no exclusions of any kind, and an upload published a directory of
stale bytecode into an artifact version that can never be edited or removed.
Nothing in the output named the copy that did it.

So the mismatch is refused instead of reordered. Reordering would fix this
case by breaking the installed-CLI one; refusing fixes both, because an
installed-CLI user has no checkout beside the script and so never reaches the
branch at all.

## Why these are unit tests and not an end-to-end run

The guard fires inside ``upload_app()`` before anything is connected or read,
which is the right place — a wrong packer then costs nothing and cannot
half-upload — but it also means driving it end to end needs a live server.
These call the guard directly with the module location substituted, which is
the only input it reads.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "upload_app.py"


@pytest.fixture(scope="module")
def script_module():
    """`scripts/upload_app.py` imported as a module.

    Skipped rather than failed if its own imports are unavailable, so this file
    reports "not exercised" instead of a red that has nothing to do with the
    guard.
    """
    if not SCRIPT.exists():
        pytest.skip(f"{SCRIPT} is missing")
    spec = importlib.util.spec_from_file_location("_upload_app_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # pragma: no cover - environment, not the guard
        pytest.skip(f"cannot import {SCRIPT.name}: {type(exc).__name__}: {exc}")
    return module


def test_the_guard_accepts_this_checkout(script_module):
    """The control. Without it, a guard that refused everything would pass below."""
    described = script_module._assert_packer_is_this_checkout()
    assert str(REPO_ROOT) in described, described
    assert "bioengine" in described, described


def test_the_description_names_a_version_for_the_run_log(script_module):
    """Clause 2: a future reader must be able to tell the two cases apart.

    Asserted as "a version is named", not as a literal string, because the
    number legitimately changes every release.
    """
    described = script_module._assert_packer_is_this_checkout()
    assert "version" in described, described
    # Something that is not the empty string sits after the word.
    tail = described.split("version", 1)[1].strip(" )")
    assert tail, described


@pytest.mark.parametrize(
    "foreign",
    [
        "/usr/lib/python3.11/site-packages/bioengine/__init__.py",
        "/opt/conda/envs/x/lib/python3.11/site-packages/bioengine/__init__.py",
        "/tmp/some-other-checkout/bioengine/__init__.py",
    ],
)
def test_an_installed_or_foreign_copy_is_refused(script_module, monkeypatch, foreign):
    monkeypatch.setattr(script_module.bioengine, "__file__", foreign)
    with pytest.raises(SystemExit) as excinfo:
        script_module._assert_packer_is_this_checkout()

    message = str(excinfo.value)
    # Both paths, so the reader does not have to guess which one was wrong.
    assert foreign in message, message
    assert str(REPO_ROOT) in message, message
    # And a way out, or the refusal just blocks the user.
    assert "PYTHONPATH" in message, message
    assert "pip install -e" in message, message


def test_it_fails_closed_when_the_location_is_unknown(script_module, monkeypatch):
    """A packer that cannot be identified is a refusal, not a pass.

    This is the arm that separates a real check from one that reports green
    whenever it cannot run: `None` is what a namespace package or a stripped
    build reports, and the tempting reading of it is "nothing to compare, carry
    on".
    """
    monkeypatch.setattr(script_module.bioengine, "__file__", None)
    with pytest.raises(SystemExit) as excinfo:
        script_module._assert_packer_is_this_checkout()
    assert "cannot tell which" in str(excinfo.value)


def test_the_guard_runs_before_anything_is_connected():
    """Asserted on the source, because the ordering IS the property.

    A refusal that happens after the server connection and the file read has
    already cost the caller the thing the refusal exists to avoid. Anchored on
    the call appearing before `connect_to_server`, not on a line number.
    """
    source = SCRIPT.read_text()
    guard = source.index("_assert_packer_is_this_checkout()", source.index("logger ="))
    connect = source.index("await connect_to_server(")
    assert guard < connect, (
        "the packer guard must run before the server connection; "
        f"guard at {guard}, connect at {connect}"
    )
