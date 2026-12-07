"""``.env*`` and ``*.pyc`` are excluded from an upload whatever git says.

## Why this is not already covered

The packer already skipped ``__pycache__`` and ``.git`` unconditionally, and
everything else only because ``_git_ignored`` asked ``git check-ignore``. That
made ``.env`` protected by the CALLER'S REPOSITORY rather than by the packer.

Measured 2026-12-07 against the packer as it then was, with ``.env``,
``.env.local``, ``pkg/mod.pyc`` and ``secrets.txt`` planted in a directory:

    directory state                 .env       .env.local  pkg/mod.pyc  packed
    not a git repo                  PUBLISHED  PUBLISHED   PUBLISHED    6
    git repo, .gitignore covers     excluded   excluded    excluded     3
    git repo, no .gitignore         PUBLISHED  PUBLISHED   PUBLISHED    6

Two of those three states are ordinary. An app packed from a temporary
directory, from a staging copy made by a Ray actor, or from a checkout whose
ignore file does not list ``.env`` published the credential — and a committed
artifact version is immutable, so it could not be withdrawn afterwards.

That three-state table IS the control for these tests: a fix that merely
re-derives what git already said would keep arm 2 green and leave arms 1 and 3
red, so every assertion below is parametrised over all three.

## What is deliberately NOT asserted

``secrets.txt`` stays packed. The exclusion is a fixed list of
machine-generated and credential-conventional names, not a secret scanner, and
a test that demanded otherwise would be pinning a promise the code does not
make. It is asserted as a NEGATIVE control precisely so nobody reads the
feature as broader than it is.
"""

import subprocess
from pathlib import Path

import pytest

from bioengine.utils.artifact_utils import (
    _never_packed,
    create_file_list_from_directory,
)

# Planted in every arm. Keep `entry.py` and `manifest.yaml` first: if a fix ever
# over-excludes, these are what proves it.
PLANTED = [
    "entry.py",
    "manifest.yaml",
    ".env",
    ".env.local",
    ".envrc",
    ".git/config",
    "__pycache__/mod.cpython-311.pyc",
    "pkg/mod.pyc",
    "pkg/__pycache__/a.pyc",
    "secrets.txt",
]

MUST_NOT_BE_PACKED = [
    ".env",
    ".env.local",
    ".envrc",
    ".git/config",
    "__pycache__/mod.cpython-311.pyc",
    "pkg/mod.pyc",
    "pkg/__pycache__/a.pyc",
]

MUST_STILL_BE_PACKED = ["entry.py", "manifest.yaml", "secrets.txt"]

# The three directory states. `None` means "write no .gitignore at all".
ARMS = [
    ("not_a_git_repo", False, None),
    # `secrets.txt` is deliberately NOT in this ignore file. It is the negative
    # control and has to survive all three arms; listing it here would have the
    # git path drop it in this arm only, which is a fixture contradicting its own
    # assertion rather than a finding. (It did, on the first run.)
    ("git_repo_with_ignore", True, ".env\n.env.*\n.envrc\n*.pyc\n"),
    ("git_repo_without_ignore", True, None),
]
ARM_IDS = [a[0] for a in ARMS]


def _build(root: Path, make_repo: bool, gitignore):
    for rel in PLANTED:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("placeholder\n")
    if gitignore is not None:
        (root / ".gitignore").write_text(gitignore)
    if make_repo:
        # `git init` writes into .git/, which is fine: .git is excluded anyway, and
        # arm 1 deliberately has no repository so the git path cannot answer.
        subprocess.run(["git", "init", "-q"], cwd=root, check=True, capture_output=True)


def _packed_names(root: Path):
    return sorted(f["name"] for f in create_file_list_from_directory(root))


@pytest.fixture(params=ARMS, ids=ARM_IDS)
def packed(request, tmp_path):
    """The names packed from a freshly planted directory, per directory state."""
    name, make_repo, gitignore = request.param
    root = tmp_path / name
    root.mkdir()
    _build(root, make_repo, gitignore)
    return name, _packed_names(root)


@pytest.mark.parametrize("secret", MUST_NOT_BE_PACKED)
def test_a_credential_or_bytecode_file_is_never_packed(packed, secret):
    """Arms 1 and 3 are the ones that used to publish these."""
    arm, names = packed
    assert secret not in names, f"{arm}: packed {secret}; packed set was {names}"


def test_the_application_files_are_still_packed(packed):
    """The control. Without it, refusing everything would pass every test above."""
    arm, names = packed
    for keep in MUST_STILL_BE_PACKED:
        assert keep in names, f"{arm}: dropped {keep}; packed set was {names}"


def test_every_arm_packs_exactly_the_same_set(tmp_path):
    """The point of the fix stated as one assertion.

    Before it, the three arms packed 6, 3 and 6 files. The exclusion is now a
    property of the packer rather than of the directory it was run in, so the
    answer cannot depend on which arm you are in.
    """
    results = {}
    for name, make_repo, gitignore in ARMS:
        root = tmp_path / name
        root.mkdir()
        _build(root, make_repo, gitignore)
        results[name] = _packed_names(root)

    # .gitignore itself is only present in the arm that has one, so compare without it.
    trimmed = {k: [n for n in v if n != ".gitignore"] for k, v in results.items()}
    distinct = {tuple(v) for v in trimmed.values()}
    assert len(distinct) == 1, f"arms disagree: {trimmed}"
    assert sorted(next(iter(distinct))) == sorted(MUST_STILL_BE_PACKED), trimmed


def test_a_dropped_credential_is_reported_and_not_silent(tmp_path, caplog):
    """A silent drop is the other way to lose a file for ever.

    The existing git-ignored class is reported one line per path for exactly
    this reason. `.pyc` and `__pycache__` deliberately stay quiet — reporting
    them produced 169 warnings across this repo's app directories — so the
    assertion is specifically that the CREDENTIAL class speaks up.
    """
    root = tmp_path / "app"
    root.mkdir()
    (root / "manifest.yaml").write_text("id: x\n")
    (root / ".env").write_text("TOKEN=shhh\n")
    (root / "pkg").mkdir()
    (root / "pkg" / "mod.pyc").write_bytes(b"\x00")

    with caplog.at_level("WARNING"):
        names = _packed_names(root)

    assert ".env" not in names
    text = caplog.text
    assert ".env" in text, f"a dropped credential was silent; log was {text!r}"
    # ...and the quiet class stays quiet, or the signal is worthless.
    assert "mod.pyc" not in text, f"bytecode should not warn; log was {text!r}"
    # The warning must not echo the file's CONTENTS, which is the one thing
    # worse than publishing the path.
    assert "shhh" not in text


# --------------------------------------------------------------------------
# The rule itself, where a mutation is cheapest to catch
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel",
    [
        ".env",
        ".env.local",
        ".env.production",
        ".envrc",
        "nested/.env",
        "a/b/.env.test",
        "__pycache__/x.pyc",
        "a/__pycache__/x.pyc",
        ".git/config",
        "a/.git/config",
        "mod.pyc",
        "deep/mod.pyc",
    ],
)
def test_never_packed_names_a_reason(rel):
    reason = _never_packed(Path(rel))
    assert reason, f"{rel} should be excluded"
    assert reason.strip(), f"{rel}: excluded with an empty reason"


@pytest.mark.parametrize(
    "rel",
    [
        "entry.py",
        "manifest.yaml",
        "environment.yml",
        "envs.txt",
        "src/git_helper.py",
        "README.md",
        ".gitignore",
        "weights.pt",
        "pyc_notes.md",
        "a/mod.py",
    ],
)
def test_never_packed_lets_an_ordinary_file_through(rel):
    """The inclusions, which are what an over-broad rule breaks.

    `environment.yml` and `envs.txt` are the near misses for a substring match
    on "env"; `.gitignore` is the near miss for a prefix match on ".git", and it
    is genuinely packed today; `pyc_notes.md` is the near miss for ".pyc".
    """
    assert _never_packed(Path(rel)) is None, f"{rel} should be packed"


def test_the_credential_rule_is_about_the_name_not_the_contents(tmp_path):
    """An empty file named `.env` is still refused.

    Pinned because the cheap wrong fix is to look at what is inside, which
    cannot work: the packer must decide before reading, and a credential does
    not announce itself.
    """
    root = tmp_path / "app"
    root.mkdir()
    (root / "manifest.yaml").write_text("id: x\n")
    (root / ".env").write_text("")
    assert ".env" not in _packed_names(root)
