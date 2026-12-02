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
attribute is present with its real implementation instead of being absent.

WHAT THAT DOES AND DOES NOT BUY, because the difference was raised in review and
it is real. A copied function keeps the REAL module's globals, so its own
internal calls reach the real module, not the overrides installed beside it. So
this rule removes one failure mode -- ``AttributeError`` far from the cause --
and does not promise the replacement is always a loud one. It can be a real
implementation doing real work. Measured for the guard that prompted this file:
the copied ``require_caller_may_mutate`` raises
``training.InvalidSessionId: session_id is not a valid session identifier``
naming the fixture's own ``"sess"``, at the guard's call site. That is one
instance, not a general guarantee; a double whose copied function must not run
for real still needs it overridden explicitly.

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
from typing import List, Optional, Set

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


def _sys_modules_names(tree: ast.AST) -> Set[str]:
    """Local names that denote ``sys.modules`` itself.

    ``from sys import modules`` binds one; so does ``m = sys.modules``, and the
    table is a live reference rather than a copy, so a write through either name
    is a write to ``sys.modules``. Found by probing my own check rather than by
    review: all four shapes in the control marked "aliased table" walked past a
    version that recognised only the dotted spelling.
    """
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "sys":
            for a in node.names:
                if a.name == "modules":
                    names.add(a.asname or a.name)
        if isinstance(node, ast.Assign) and _dotted_sys_modules(node.value):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
    return names


def _dotted_sys_modules(node: ast.AST) -> bool:
    """The written form ``<anything>.modules``."""
    return isinstance(node, ast.Attribute) and node.attr == "modules"


def _is_sys_modules(node: ast.AST, aliases: Set[str]) -> bool:
    """``sys.modules``, dotted or reached through a local name bound to it."""
    if _dotted_sys_modules(node):
        return True
    return isinstance(node, ast.Name) and node.id in aliases


def _literal_str(node: ast.AST, tree: ast.AST) -> Optional[str]:
    """The string *node* denotes, or ``None`` if the scan cannot be sure.

    A bare ``ast.Name`` is chased to a module-level or function-level
    ``NAME = "literal"``, and only when that binding is UNIQUE in the file: two
    assignments to one name mean the value here depends on control flow, which
    an AST walk cannot decide, and guessing would be the failing-open this
    returns ``None`` to avoid.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        seen = [
            n.value.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and isinstance(n.value, ast.Constant)
            and isinstance(n.value.value, str)
            and any(isinstance(t, ast.Name) and t.id == node.id for t in n.targets)
        ]
        if len(set(seen)) == 1:
            return seen[0]
    return None


def _installed_doubles(tree: ast.AST) -> List[tuple]:
    """Every ``(name_or_None, value_node, lineno)`` put into ``sys.modules``.

    KEYED ON INSTALLATION, NOT CONSTRUCTION. An earlier version matched
    ``types.ModuleType("x")`` and therefore saw one spelling out of several: a
    review planted ``from types import ModuleType; ModuleType("training")``,
    ``types.ModuleType(name="pool")`` and a ``SimpleNamespace`` installed under
    the same key, and all three walked past it. What makes an object a stand-in
    is that it is put into ``sys.modules`` under a module's name; how it was
    built is incidental, so that is what is read here.

    IT FAILS CLOSED, which is the third thing review had to ask for. Matching
    only ``setitem`` with exactly three POSITIONAL arguments and a constant key
    let three more spellings through, every one of them a bare ``training``
    double: the keyword form ``setitem(sys.modules, name=..., value=...)``,
    ``sys.modules.update({...})``, and a key held in a variable. A write into
    ``sys.modules`` whose key this cannot resolve is therefore yielded with
    ``name=None``, and the caller reports it rather than skipping it: an
    installation the scan cannot read is the one shape most likely to be hiding
    something, so silence there is the failure mode, not the safe default.

    THE TABLE IS FOUND BY ALIAS TOO. ``m = sys.modules`` and
    ``from sys import modules`` both hand out a live reference, and ``|=`` and
    ``dict.__setitem__`` are two more ways to write through one. Those four were
    not reported by review: I planted them against my own check after it had
    survived three rounds, and all four walked past it.
    """
    aliases = _sys_modules_names(tree)
    found: List[tuple] = []

    def add_mapping(arg: Optional[ast.AST], lineno: int) -> None:
        """Keys of a dict literal, or one unreadable entry if it is not one."""
        if isinstance(arg, ast.Dict):
            for k, v in zip(arg.keys, arg.values):
                found.append((_literal_str(k, tree) if k else None, v, lineno))
        else:
            found.append((None, None, lineno))

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            # THE BOUND FORM FIRST, because it is the one that was missed.
            # `sys.modules.__setitem__(k, v)` puts the table in `func.value` and
            # the KEY in args[0] -- so reading it like the unbound call below
            # checks the key for being sys.modules and never matches. Measured
            # green by review at the previous head after I had reported it
            # closed, which is why the two spellings are now separate branches
            # rather than one list of names.
            if node.func.attr == "__setitem__" and _is_sys_modules(
                node.func.value, aliases
            ):
                k = node.args[0] if node.args else None
                v = node.args[1] if len(node.args) > 1 else None
                found.append((_literal_str(k, tree) if k else None, v, node.lineno))
            # setitem(sys.modules, <key>, <value>), positional or by keyword --
            # and `dict.__setitem__(sys.modules, ...)`, the same call unbound.
            elif node.func.attr in ("setitem", "__setitem__"):
                args = list(node.args)
                tgt = args[0] if args else kw.get("dic")
                key = args[1] if len(args) > 1 else (kw.get("name") or kw.get("key"))
                val = args[2] if len(args) > 2 else (kw.get("value") or kw.get("val"))
                if tgt is not None and _is_sys_modules(tgt, aliases):
                    found.append(
                        (_literal_str(key, tree) if key else None, val, node.lineno)
                    )
            elif node.func.attr in ("update", "setdefault") and _is_sys_modules(
                node.func.value, aliases
            ):
                if node.func.attr == "setdefault":
                    k = node.args[0] if node.args else None
                    v = node.args[1] if len(node.args) > 1 else None
                    found.append((_literal_str(k, tree) if k else None, v, node.lineno))
                else:
                    add_mapping(node.args[0] if node.args else None, node.lineno)
        # sys.modules[<key>] = obj
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Subscript) and _is_sys_modules(t.value, aliases):
                    found.append((_literal_str(t.slice, tree), node.value, node.lineno))
        # sys.modules |= {...}
        if (
            isinstance(node, ast.AugAssign)
            and isinstance(node.op, ast.BitOr)
            and _is_sys_modules(node.target, aliases)
        ):
            add_mapping(node.value, node.lineno)
    return found


def _real_module_aliases(tree: ast.AST, modname: str) -> Set[str]:
    """Names bound to the REAL *modname* by an ``import`` anywhere in the file.

    ``import training as _real_training`` binds ``_real_training``; a plain
    ``import training`` binds ``training``. Only these can be the source of a
    faithful namespace copy, which is what lets the check below reject a copy
    from somewhere else.
    """
    bound: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == modname:
                    bound.add(a.asname or a.name)
    return bound


def _copies_namespace(scope: ast.AST, target: str, sources: Set[str]) -> bool:
    """Does *scope* copy one of *sources*' namespaces into *target*?

    BOTH SIDES ARE CHECKED, and the argument side is the one a review had to
    ask for twice. Matching only the receiver accepts ``mod.__dict__.update({})``
    and ``mod.__dict__.update(json.__dict__)`` — a double that is filled from
    nothing, and one filled from the wrong module. Both leave exactly the gap
    this file exists to forbid, and both are in the control below.

    PER OBJECT, NOT PER SCOPE. The first version asked whether the enclosing
    function contained *any* ``__dict__.update(...)``, and a review measured the
    hole that leaves: one fixture installs doubles for two local modules, so a
    single copy anywhere in it cleared both. With the copy for ``training``
    deleted and the one for ``pool`` left in place -- a bare double of a local
    module, exactly the defect this file exists for -- the check stayed green
    while its control also passed, which is the unreadable kind of green. The
    target is matched by its written form, so ``mod.__dict__.update(...)``
    clears ``mod`` and nothing else.

    AN ALIAS THE SCOPE REBINDS IS NOT A SOURCE. ``import training`` at module
    level, then ``training = types.ModuleType("training")`` inside a test, then
    ``training.__dict__.update(training.__dict__)`` is a double filled from
    ITSELF, and the alias match is by name across the whole file, so without
    this it reads as a faithful copy. An assignment to the name inside the
    holder disqualifies it; an ``import`` binding does not, because that is how
    the legitimate form is written.
    """
    rebound = {
        t.id
        for sub in ast.walk(scope)
        if isinstance(sub, ast.Assign)
        for t in sub.targets
        if isinstance(t, ast.Name)
    }
    wanted = {f"{alias}.__dict__" for alias in sources - rebound}
    for sub in ast.walk(scope):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "update"
            and isinstance(sub.func.value, ast.Attribute)
            and sub.func.value.attr == "__dict__"
            and ast.unparse(sub.func.value.value) == target
            and len(sub.args) == 1
            and ast.unparse(sub.args[0]) in wanted
        ):
            return True
    return False


def _bare_doubles(source: str, app_modules: Set[str], label: str) -> List[str]:
    """App-module stand-ins in *source* that do not copy the real namespace."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:  # a file that cannot parse is a louder problem
        return [f"{label}: could not parse ({exc.msg})"]

    scopes = [
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    offenders = []
    for name, value, lineno in _installed_doubles(tree):
        if name is None:
            # FAILS CLOSED. The key could not be resolved to a literal, so the
            # scan cannot say whether this installs a double of an app module or
            # of torch. Reporting it is the only honest answer; the way to clear
            # it is to write the module name as a literal at the call.
            offenders.append(
                f"{label}:{lineno} writes into sys.modules under a key this scan "
                f"cannot resolve to a literal, so it cannot be checked"
            )
            continue
        if name not in app_modules:
            continue  # third-party: exempt, see the module docstring
        holder: ast.AST = tree
        for sc in scopes:
            end = getattr(sc, "end_lineno", None) or sc.lineno
            if sc.lineno <= lineno <= end:
                if holder is tree or sc.lineno > holder.lineno:  # type: ignore[attr-defined]
                    holder = sc
        # An object built inline in the call -- ``setitem(sys.modules, "x",
        # ModuleType("x"))`` -- has no name to have been updated through, so
        # ``unparse`` yields something no ``__dict__.update`` target matches and
        # it is reported, which is correct: nothing copied into it.
        sources = _real_module_aliases(tree, name)
        if _copies_namespace(holder, ast.unparse(value), sources):
            continue
        offenders.append(
            f"{label}:{lineno} installs a stand-in for {name!r} "
            f"({ast.unparse(value)}) that no "
            f"<import {name}>.__dict__ is copied into"
        )
    return offenders


def test_the_detector_sees_every_spelling_of_a_stand_in() -> None:
    """CONTROL, and it runs FIRST because the arm below passes when it is empty.

    A scan that matched nothing and a scan that never ran print the same thing.

    None of the spellings below is invented; each is a measured false negative
    of some earlier version of this check, and they arrived in four rounds:

    * five walked past the version keyed on ``types.ModuleType("literal")``;
    * one walked past the version keyed on the enclosing scope;
    * two walked past the version that matched only the receiver of the copy;
    * three walked past the version that required ``setitem`` with exactly three
      POSITIONAL arguments and a constant key.

    Every round found this check GREEN on a double it should have named, which
    is the argument for keeping all of them rather than the newest. The last
    entry is not a spelling but the fail-closed case: a key no AST walk can
    resolve.
    """
    app = {"training", "pool"}

    planted = {
        "plain constructor": (
            'mod = types.ModuleType("training")\n'
            'monkeypatch.setitem(sys.modules, "training", mod)\n'
        ),
        "imported constructor": (
            "from types import ModuleType\n"
            'mod = ModuleType("training")\n'
            'monkeypatch.setitem(sys.modules, "training", mod)\n'
        ),
        "keyword argument": (
            'mod = types.ModuleType(name="pool")\n'
            'monkeypatch.setitem(sys.modules, "pool", mod)\n'
        ),
        "not a module at all": (
            "mod = types.SimpleNamespace(get_status=lambda s: {})\n"
            'monkeypatch.setitem(sys.modules, "training", mod)\n'
        ),
        "direct assignment": ('sys.modules["training"] = types.SimpleNamespace()\n'),
        # THE MEASURED FALSE NEGATIVE. A review deleted one of two namespace
        # copies in a fixture that installs doubles for two local modules; the
        # scope-wide version of this check stayed green, and so did its control.
        # This is that shape, written as a function because the hole only exists
        # when both installations share one scope.
        "two doubles, one copy": (
            "def _install_stubs(monkeypatch):\n"
            "    import pool as _real_pool\n"
            '    fake_pool = types.ModuleType("pool")\n'
            "    fake_pool.__dict__.update(_real_pool.__dict__)\n"
            '    monkeypatch.setitem(sys.modules, "pool", fake_pool)\n'
            '    fake_training = types.ModuleType("training")\n'
            '    monkeypatch.setitem(sys.modules, "training", fake_training)\n'
        ),
        # FILLED FROM NOTHING, and FILLED FROM THE WRONG MODULE. Both were
        # measured to pass a version of this check that matched only the
        # RECEIVER of the update, and both leave a double missing exactly the
        # attribute whose absence this file exists to forbid.
        "updated with an empty dict": (
            "import training as _real\n"
            'mod = types.ModuleType("training")\n'
            "mod.__dict__.update({})\n"
            'monkeypatch.setitem(sys.modules, "training", mod)\n'
        ),
        "updated from the wrong module": (
            "import json\n"
            "import training as _real\n"
            'mod = types.ModuleType("training")\n'
            "mod.__dict__.update(json.__dict__)\n"
            'monkeypatch.setitem(sys.modules, "training", mod)\n'
        ),
        # THREE WAYS INTO sys.modules THAT A SCAN KEYED ON "setitem with three
        # POSITIONAL arguments and a constant key" does not see. All three were
        # planted by a review against the version that had just closed the two
        # above, and all three installed a bare `training`.
        "setitem by keyword": (
            'm = types.ModuleType("training")\n'
            'monkeypatch.setitem(sys.modules, name="training", value=m)\n'
        ),
        "dict update on sys.modules": (
            'sys.modules.update({"training": types.ModuleType("training")})\n'
        ),
        "key held in a variable": (
            'NAME = "training"\n'
            "monkeypatch.setitem(sys.modules, NAME, types.ModuleType(NAME))\n"
        ),
        # And the shape that cannot be resolved at all. There is no way to tell
        # whether this installs a double of an app module or of torch, so it is
        # reported: the scan fails CLOSED. Clearing it means writing a literal.
        "key the scan cannot resolve": (
            "for name in NAMES:\n"
            "    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))\n"
        ),
        # SELF-COPY THROUGH A SHADOWED NAME, reported as a nit in the same round
        # and closed here because it was cheap. The double is filled from
        # ITSELF, and the alias match is file-wide, so it used to read as a
        # faithful copy of the real module.
        # ALIASED TABLE, and four ways to write through one. Not reported by
        # review: I planted these against my own check after it had survived
        # three rounds of it, and all four walked past. `sys.modules` handed to
        # another name is the SAME table, so a write through the alias is a
        # write to it.
        "alias of the table": (
            "def test_x():\n"
            "    m = sys.modules\n"
            '    m["training"] = types.ModuleType("training")\n'
        ),
        "from sys import modules": (
            "from sys import modules as _mods\n"
            '_mods["training"] = types.ModuleType("training")\n'
        ),
        "augmented or-assign": (
            'sys.modules |= {"training": types.ModuleType("training")}\n'
        ),
        "dict.__setitem__ unbound": (
            'dict.__setitem__(sys.modules, "training", types.ModuleType("training"))\n'
        ),
        # The BOUND form of the same call. It is a separate entry because it is
        # a separate code path -- the table is the receiver and the key is the
        # first argument -- and because reading the unbound one as proof the
        # bound one works is the mistake that put it here: I reported this shape
        # closed while review measured it green.
        "__setitem__ bound": (
            'sys.modules.__setitem__("training", types.ModuleType("training"))\n'
        ),
        # The key supplied as ``**kw``, so it is ABSENT rather than unresolvable
        # -- the same fail-closed question one level out. Reported by review as
        # a nit against the previous head; measured to be already closed here by
        # the fail-closed branch, and kept so it stays closed.
        "key hidden in **kwargs": (
            'kw = {"name": "training", "value": types.ModuleType("training")}\n'
            "monkeypatch.setitem(sys.modules, **kw)\n"
        ),
        "filled from itself": (
            "import training\n"
            "def test_x(monkeypatch):\n"
            '    training = types.ModuleType("training")\n'
            "    training.__dict__.update(training.__dict__)\n"
            '    monkeypatch.setitem(sys.modules, "training", training)\n'
        ),
    }
    missed = [k for k, src in planted.items() if not _bare_doubles(src, app, "planted")]
    assert not missed, f"the detector walked past these spellings: {missed}"

    # ...and the two-double case is flagged for the RIGHT one. A check that
    # reported both would also have an empty ``missed`` while being useless.
    mixed = _bare_doubles(planted["two doubles, one copy"], app, "planted")
    assert len(mixed) == 1 and "'training'" in mixed[0], (
        "with one of two doubles filled, the detector should name exactly the "
        f"unfilled one; it said: {mixed}"
    )

    # ...and it clears one that copies the real namespace, whatever the spelling.
    inheriting = (
        "import training as _real\n"
        'mod = types.ModuleType("training")\n'
        "mod.__dict__.update(_real.__dict__)\n"
        'monkeypatch.setitem(sys.modules, "training", mod)\n'
    )
    assert not _bare_doubles(
        inheriting, app, "planted"
    ), "the detector flagged a stand-in that does copy the real namespace"

    # A third-party stand-in stays exempt however it is written -- including in
    # the spellings added above, or widening the scan would have quietly turned
    # into a rule the suite's torch and ray fakes all break.
    for label, third_party in {
        "positional": (
            'mod = types.ModuleType("torch")\n'
            'monkeypatch.setitem(sys.modules, "torch", mod)\n'
        ),
        "keyword": (
            'mod = types.ModuleType("torch")\n'
            'monkeypatch.setitem(sys.modules, name="torch", value=mod)\n'
        ),
        "dict update": ('sys.modules.update({"ray": types.ModuleType("ray")})\n'),
        "direct assignment": ('sys.modules["micro_sam.util"] = mod\n'),
    }.items():
        assert not _bare_doubles(
            third_party, app, "planted"
        ), f"the detector reached outside this app's own modules ({label})"


def test_no_test_builds_a_bare_double_of_an_app_module() -> None:
    """The arm itself, over every test file beside this one."""
    app_modules = _app_module_names()
    # A guard on the guard: if this set were empty every file would pass.
    assert "training" in app_modules and len(app_modules) > 5, (
        f"the app-module list looks wrong ({sorted(app_modules)[:8]}…); "
        "with it empty this arm would pass on anything"
    )

    scanned = 0
    seen = 0
    offenders: List[str] = []
    for path in sorted(APP_DIR.glob("test_*.py")):
        if path.name == Path(__file__).name:
            continue
        scanned += 1
        source = path.read_text()
        seen += sum(
            1
            for name, _v, _l in _installed_doubles(ast.parse(source))
            if name in app_modules
        )
        offenders += _bare_doubles(source, app_modules, path.name)

    assert scanned > 10, f"only {scanned} test files scanned; the glob is wrong"
    # NOT VACUOUS. With no stand-ins found this arm would pass on a suite full of
    # bare ones, which is the same green as a suite with none. The count is the
    # difference between "all of them inherit" and "I could not see any".
    assert seen >= 3, (
        f"only {seen} app-module stand-ins found across {scanned} files; the "
        "detector has stopped seeing them and this arm is passing on nothing"
    )
    assert not offenders, (
        "a module double of one of this app's own modules does not copy the real "
        "namespace, so it will silently stop standing for its subject the next "
        "time that subject grows:\n  " + "\n  ".join(offenders)
    )
