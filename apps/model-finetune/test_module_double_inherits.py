"""A stand-in for one of THIS app's modules must inherit the real namespace.

THE DEFECT THIS EXISTS FOR. A test built ``types.ModuleType("training")``, hung
three functions on it, and installed it over the real module. Later a caller
authorisation guard was added to the code under test. The double did not have
it, so the end-to-end arm — the one singled out as the thing a reviewer must not
skip — died at the guard with ``AttributeError`` before reaching any assertion,
and went on doing that on ``main``. Nothing was red that looked related: the arm
simply stopped testing what it was for.

The general shape is worth naming because the instance is not interesting: a
hand-written double starts as a faithful stand-in and silently stops being one
the moment its subject grows. Nobody edits the double, because nobody is
reminded it exists.

THE RULE. A double of a module that lives in THIS directory must copy the real
module's namespace first and override only what it needs to fake. Then a new
attribute is present with its real implementation, and if that implementation
cannot run in the test's world it fails loudly at its own call site rather than
vanishing.

WHAT IS DELIBERATELY EXEMPT. Doubles of third-party modules -- ``torch``,
``ray``, ``numpy``, ``micro_sam``, ``bioengine`` -- are untouched. They exist
precisely because the real thing is absent or too heavy to import, so "copy the
real namespace" is not available and demanding it would be a rule that cannot be
followed. The exemption is by *location*: a name is governed here only if a file
of that name sits beside this test.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import List, Set

APP_DIR = Path(__file__).resolve().parent

#: Parsed, not matched. A REGEX over the source flagged this very file: the
#: docstring above describes the defect and therefore contains the constructor
#: spelled out, and a text scan cannot tell a description from a call. (The
#: same trap is recorded in ``training.run_names_on_disk``'s own docstring,
#: about a different guard, which is how often it recurs.) The AST sees calls.


def _app_module_names() -> Set[str]:
    """Module names that live in this directory, so a real import is possible."""
    return {
        p.stem
        for p in APP_DIR.glob("*.py")
        if not p.stem.startswith("test_") and p.stem != "__init__"
    }


def _bare_doubles(source: str, app_modules: Set[str], label: str) -> List[str]:
    """Doubles of app modules in *source* that do not copy the real namespace.

    A double is a call ``types.ModuleType("x")``. It counts as inheriting if the
    function that builds it also calls ``<something>.__dict__.update(...)``.
    Both are read from the parse tree, so prose naming either one is invisible.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:  # a file that cannot parse is a louder problem
        return [f"{label}: could not parse ({exc.msg})"]

    def _is_module_type(call: ast.Call) -> bool:
        f = call.func
        return (
            isinstance(f, ast.Attribute)
            and f.attr == "ModuleType"
            and isinstance(f.value, ast.Name)
            and f.value.id == "types"
        )

    def _copies_namespace(node: ast.AST) -> bool:
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            f = sub.func
            if (
                isinstance(f, ast.Attribute)
                and f.attr == "update"
                and isinstance(f.value, ast.Attribute)
                and f.value.attr == "__dict__"
            ):
                return True
        return False

    # Map each ModuleType call to the function that contains it.
    offenders = []
    scopes = [
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    for call in [
        n for n in ast.walk(tree) if isinstance(n, ast.Call) and _is_module_type(n)
    ]:
        if not call.args or not isinstance(call.args[0], ast.Constant):
            continue
        name = call.args[0].value
        if not isinstance(name, str) or name not in app_modules:
            continue  # third-party: exempt, see the module docstring
        # The scope to search for the namespace copy: the innermost function
        # containing the call, or the module itself when the call is at top
        # level. Defaulting to "no scope" instead of the module made the
        # control fail -- its synthetic source builds the double at module
        # level, which is how the omission showed up at all.
        holder: ast.AST = tree
        for sc in scopes:
            if (
                sc.lineno
                <= call.lineno
                <= (getattr(sc, "end_lineno", None) or call.lineno)
            ):
                if holder is tree or sc.lineno > holder.lineno:  # type: ignore[attr-defined]
                    holder = sc
        if _copies_namespace(holder):
            continue
        offenders.append(f"{label}:{call.lineno} builds a bare double of {name!r}")
    return offenders


def test_the_detector_flags_a_bare_double_and_clears_an_inheriting_one() -> None:
    """CONTROL, and it runs FIRST because the arm below passes when it is empty.

    A scan that matched nothing and a scan that never ran print the same thing.
    These two synthetic sources differ only in the namespace copy, so the
    detector has to separate them or the arm beneath is decoration.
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

    # And a third-party double must stay exempt however it is written.
    third_party = 'mod = types.ModuleType("torch")\nmod.cuda = None\n'
    assert not _bare_doubles(
        third_party, app, "synthetic"
    ), "the detector reached outside this app's own modules"


def test_no_test_builds_a_bare_double_of_an_app_module() -> None:
    """The arm itself, over every test file beside this one."""
    app_modules = _app_module_names()
    # A guard on the guard: if this set were empty every file would pass.
    assert "training" in app_modules and len(app_modules) > 5, (
        f"the app-module list looks wrong ({sorted(app_modules)[:8]}…); "
        "with it empty this arm would pass on anything"
    )

    scanned = 0
    offenders: List[str] = []
    for path in sorted(APP_DIR.glob("test_*.py")):
        if path.name == Path(__file__).name:
            continue
        scanned += 1
        offenders += _bare_doubles(path.read_text(), app_modules, path.name)

    assert scanned > 10, f"only {scanned} test files scanned; the glob is wrong"
    assert not offenders, (
        "a module double of one of this app's own modules does not copy the real "
        "namespace, so it will silently stop standing for its subject the next "
        "time that subject grows:\n  " + "\n  ".join(offenders)
    )
