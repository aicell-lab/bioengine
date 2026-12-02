"""A module double must not quietly stop standing for the module it replaces.

THE DEFECT THIS EXISTS FOR, measured. ``test_pool_bootstrap_merge_e2e.py`` built
a ``types.ModuleType("training")`` by hand with three attributes and installed it
over ``sys.modules``. A later change made ``entry.contribute`` call
``training.require_caller_may_mutate``; the double did not have it, so the arm
died at the guard with ``AttributeError`` **before reaching the merge it exists
to check** -- while still presenting as an ordinary red test. That arm is the one
the pool-bootstrap work singled out as the thing a reviewer must not skip, so the
protection it bought was not being exercised at all.

WHY A HAND-BUILT DOUBLE DRIFTS. It is a second copy of a module's contract, and
nothing ties the copy to the original. The moment production reads an attribute
the copy lacks, the test fails for a reason that has nothing to do with what it
asserts. There are two cures, and this file permits both:

* Patch the real module -- ``monkeypatch.setattr(training, "get_status", ...)``.
  There is then no copy at all. Preferred where the real module can be imported.
* Copy the real namespace into the double --
  ``fake.__dict__.update(real.__dict__)`` -- then override. Every attribute the
  test did not deliberately replace is the production one. Needed where the test
  must also fake a third-party import the real module reaches for at module
  scope.

WHAT THIS FORBIDS. A *bare* double of a module this app ships: a
``types.ModuleType("x")`` for a local ``x`` whose own namespace is never copied
from the real module. Doubles of third-party modules (``torch``, ``numpy``,
``micro_sam``) are exempt and always will be -- the point there is to run WITHOUT
the real dependency, not to mirror a file that changes alongside this one.

THE CHECK IS PER DOUBLE, NOT PER FUNCTION, and that distinction is the whole
value of it. ``_install_stubs`` in ``test_contribute_under_soup_sem.py`` builds
two doubles in one function. A detector that merely asks "does this function copy
a namespace somewhere?" clears both the moment either one does, so a bare double
sitting next to an inheriting sibling passes -- which is precisely the defect
above, readmitted. Measured on an earlier draft of this guard: deleting only
``fake_training.__dict__.update(...)`` and leaving ``fake_pool``'s in place left
the guard green. So each double is matched to a copy of **its own** name.
``test_a_bare_double_beside_an_inheriting_sibling_is_still_caught`` pins it.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Optional, Set

APP_DIR = Path(__file__).resolve().parent

#: Parsed, never matched as text. A regex over the source would flag this very
#: file: the docstring above has to spell the constructor out to describe the
#: defect, and a text scan cannot tell a description from a call.


def _app_module_names() -> Set[str]:
    """Module names that live in this directory, so a real import is possible."""
    return {
        p.stem
        for p in APP_DIR.glob("*.py")
        if not p.stem.startswith("test_") and p.stem != "__init__"
    }


def _is_module_type_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "ModuleType"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "types"
    )


def _enclosing_scope(tree: ast.Module, lineno: int) -> ast.AST:
    """The innermost function containing *lineno*, else the module itself."""
    holder: ast.AST = tree
    best = -1
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        end = getattr(node, "end_lineno", None) or node.lineno
        if node.lineno <= lineno <= end and node.lineno > best:
            holder, best = node, node.lineno
    return holder


def _names_that_copy_a_namespace(scope: ast.AST) -> Set[str]:
    """Names ``n`` for which ``n.__dict__.update(...)`` is called in *scope*."""
    copied: Set[str] = set()
    for node in ast.walk(scope):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if (
            isinstance(fn, ast.Attribute)
            and fn.attr == "update"
            and isinstance(fn.value, ast.Attribute)
            and fn.value.attr == "__dict__"
            and isinstance(fn.value.value, ast.Name)
        ):
            copied.add(fn.value.value.id)
    return copied


def _double_bindings(tree: ast.Module) -> List[tuple]:
    """Every ``var = types.ModuleType("name")`` as ``(var, name, lineno)``.

    ``var`` is ``None`` when the double is not bound to a plain name, which
    counts as bare: nothing can be shown to copy into it.
    """
    bound: Dict[int, Optional[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _is_module_type_call(node.value):
            target = node.targets[0] if len(node.targets) == 1 else None
            bound[id(node.value)] = target.id if isinstance(target, ast.Name) else None

    out = []
    for node in ast.walk(tree):
        if not _is_module_type_call(node):
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        name = node.args[0].value
        if isinstance(name, str):
            out.append((bound.get(id(node)), name, node.lineno))
    return out


def _bare_doubles(source: str, app_modules: Set[str], label: str) -> List[str]:
    """Doubles of an app module in *source* that never copy the real namespace."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:  # a file that cannot parse is a louder problem
        return [f"{label}: could not parse ({exc.msg})"]

    offenders: List[str] = []
    for var, name, lineno in _double_bindings(tree):
        if name not in app_modules:
            continue  # third-party double: exempt, see the module docstring
        if var is not None and var in _names_that_copy_a_namespace(
            _enclosing_scope(tree, lineno)
        ):
            continue
        offenders.append(f"{label}:{lineno} builds a bare double of {name!r}")
    return offenders


def test_the_detector_separates_a_bare_double_from_an_inheriting_one() -> None:
    """CONTROL, and it comes first because the arm below passes when it is empty.

    A scan that matched nothing and a scan that never ran print the same thing.
    These synthetic sources differ only in the namespace copy, so the detector
    has to separate them or everything beneath is decoration.
    """
    app = {"training"}

    bare = 'mod = types.ModuleType("training")\nmod.get_status = lambda s: {}\n'
    assert _bare_doubles(bare, app, "synthetic"), "the detector missed a bare double"

    inheriting = (
        "import training as _real\n"
        'mod = types.ModuleType("training")\n'
        "mod.__dict__.update(_real.__dict__)\n"
        "mod.get_status = lambda s: {}\n"
    )
    assert not _bare_doubles(
        inheriting, app, "synthetic"
    ), "the detector flagged a double that does copy the real namespace"

    third_party = 'mod = types.ModuleType("torch")\nmod.cuda = None\n'
    assert not _bare_doubles(
        third_party, app, "synthetic"
    ), "the detector reached outside this app's own modules"


def test_a_bare_double_beside_an_inheriting_sibling_is_still_caught() -> None:
    """THE regression. A per-function check clears both doubles here; this file
    builds two in one function, copies only one namespace, and requires the other
    to be reported -- by its own name, not merely counted."""
    app = {"training", "pool"}
    source = (
        "def _install_stubs():\n"
        "    import pool as _real_pool\n"
        '    fake_pool = types.ModuleType("pool")\n'
        "    fake_pool.__dict__.update(_real_pool.__dict__)\n"
        '    fake_training = types.ModuleType("training")\n'
        "    fake_training.get_status = lambda s: {}\n"
    )
    offenders = _bare_doubles(source, app, "synthetic")
    assert any("'training'" in o for o in offenders), (
        "a bare double of 'training' went unreported because a SIBLING double in "
        f"the same function copies its namespace; got {offenders}"
    )
    assert not any(
        "'pool'" in o for o in offenders
    ), f"the inheriting sibling was reported as bare; got {offenders}"


def test_an_unbound_double_counts_as_bare() -> None:
    """Nothing can be shown to copy into a double that is never named, so the
    conservative reading is the safe one."""
    source = (
        'monkeypatch.setitem(sys.modules, "training", types.ModuleType("training"))\n'
    )
    assert _bare_doubles(
        source, {"training"}, "synthetic"
    ), "an unnamed double slipped through"


def test_no_test_builds_a_bare_double_of_an_app_module() -> None:
    """The arm itself, over every test file beside this one."""
    app_modules = _app_module_names()
    # A guard on the guard: with this set empty, every file would pass.
    assert "training" in app_modules and len(app_modules) > 5, (
        f"the app-module list looks wrong ({sorted(app_modules)[:8]}...); "
        "with it empty this arm would pass on anything"
    )

    scanned = 0
    offenders: List[str] = []
    for path in sorted(APP_DIR.glob("test_*.py")):
        if path.name == Path(__file__).name:
            continue
        scanned += 1
        offenders += _bare_doubles(
            path.read_text(encoding="utf-8"), app_modules, path.name
        )

    assert scanned > 10, f"only {scanned} test files scanned; the glob is wrong"
    assert not offenders, (
        "a double of one of this app's own modules never copies the real "
        "namespace, so it will silently stop standing for its subject the next "
        "time that subject grows:\n  "
        + "\n  ".join(offenders)
        + "\n\nEither patch the real module with monkeypatch.setattr, or add "
        "fake.__dict__.update(real.__dict__) before the overrides."
    )
