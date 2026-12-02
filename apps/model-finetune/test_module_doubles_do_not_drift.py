"""A hand-written module double must not be missing what the real module has.

THE DEFECT THIS EXISTS FOR, measured. `test_pool_bootstrap_merge_e2e.py` built a
`types.ModuleType("training")` by hand with three attributes and installed it over
`sys.modules`. A later change made `entry.contribute` call
`training.require_caller_may_mutate`; the double did not have it, so the arm died
at the guard with `AttributeError` **before reaching the merge it exists to
check** -- while still presenting as an ordinary red test.

That arm is the one the pool-bootstrap work singled out as the thing a reviewer
must not skip, so the protection it bought was not being exercised at all.

WHY A DOUBLE DRIFTS AND A PATCH CANNOT. A hand-written double is a second copy of
a module's contract, and nothing ties the copy to the original. The moment
production reads an attribute the copy lacks, the test fails for a reason that has
nothing to do with what it asserts. Patching the real module
(`monkeypatch.setattr(training, "get_status", ...)`) has no such copy: every
attribute the code reads that the test did not deliberately override is the
production one.

WHAT THIS GUARD DOES, and what it deliberately does not. It finds every test in
this app that installs a hand-built double over a module that REALLY EXISTS here,
and requires each to be declared below with the reason it is still a double. It
does not forbid doubles -- `torch`, `numpy` and `micro_sam` are legitimately
faked, because the point there is to run WITHOUT the real dependency. It forbids
an UNDECLARED double of a module this app ships, which is the case that drifts.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pytest

HERE = Path(__file__).resolve().parent

#: Modules this app ships. A double of one of these stands in for code that lives
#: beside it and changes with it, which is what makes drift possible. A double of
#: an external dependency (torch, numpy, micro_sam, ray, bioengine) does not have
#: that problem: it exists to avoid the dependency, not to mirror a local file.
LOCAL_MODULES = {"training", "pool", "entry"}

#: Doubles of a LOCAL module that are allowed to remain hand-written, each with
#: the reason. A new entry here is a deliberate decision, not an oversight -- and
#: the alternative is one line: patch the real module with monkeypatch.setattr.
DECLARED: Dict[Tuple[str, str], str] = {
    (
        "test_contribute_under_soup_sem.py",
        "training",
    ): "that test fakes numpy, torch AND pool, and training.py imports numpy at "
    "module scope, so the real module cannot be imported there at all",
    (
        "test_contribute_under_soup_sem.py",
        "pool",
    ): "same test, same reason: pool is faked alongside torch and numpy so the "
    "concurrency path can run without either",
}


def _doubles_in(path: Path) -> Set[str]:
    """Module names this file hand-builds via types.ModuleType("name")."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:  # pragma: no cover - a broken file is another test's job
        return set()
    found: Set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        is_module_type = (
            isinstance(fn, ast.Attribute)
            and fn.attr == "ModuleType"
            and isinstance(fn.value, ast.Name)
            and fn.value.id == "types"
        )
        if is_module_type and node.args and isinstance(node.args[0], ast.Constant):
            name = node.args[0].value
            if isinstance(name, str):
                found.add(name)
    return found


def _test_files() -> List[Path]:
    return sorted(p for p in HERE.glob("test_*.py") if p.name != Path(__file__).name)


def test_no_undeclared_hand_written_double_of_a_local_module():
    """THE guard. A new hand-built double of a module this app ships must either
    be replaced by patching the real module, or declared above with its reason."""
    offenders: List[str] = []
    for path in _test_files():
        for mod in sorted(_doubles_in(path) & LOCAL_MODULES):
            if (path.name, mod) not in DECLARED:
                offenders.append(f"{path.name} builds a double of '{mod}'")
    assert not offenders, (
        "hand-written double(s) of a module this app ships, which drift silently "
        "the moment production reads an attribute the double lacks:\n  "
        + "\n  ".join(offenders)
        + "\n\nPrefer monkeypatch.setattr on the real module; if the real module "
        "genuinely cannot be imported in that test, add it to DECLARED with the "
        "reason."
    )


def test_the_scanner_can_actually_see_a_double():
    """The control. A guard whose detector matches nothing passes for every file
    and proves nothing, so this pins that the AST walk finds a real one."""
    known = HERE / "test_contribute_under_soup_sem.py"
    if not known.exists():
        pytest.skip("the file this control reads has been renamed")
    found = _doubles_in(known)
    assert "training" in found, (
        f"the detector no longer finds the known hand-built training double in "
        f"{known.name}; it found {sorted(found)}"
    )


def test_every_declared_double_still_exists():
    """A declaration that no longer matches anything is stale, and a stale
    allow-list is how a guard quietly stops guarding."""
    stale = [
        f"{fname}:{mod}"
        for (fname, mod) in DECLARED
        if not (HERE / fname).exists() or mod not in _doubles_in(HERE / fname)
    ]
    assert not stale, (
        f"DECLARED names double(s) that are no longer there: {stale}. Remove the "
        f"entry so the allow-list keeps meaning something."
    )
