"""Every touch of the proxy actor's shared mutable state is under its lock.

WHY THIS IS A SOURCE CHECK AND NOT A BEHAVIOURAL ONE. The defect this guards
against is a missing `with self._state_lock:` around one dict access. That is a
race: it does not fail on any particular run, it fails on an interleaving, and a
test that exercised the method would pass whether or not the lock was taken. So
there is nothing to observe at runtime, and asserting on the source is the
honest way to pin it rather than a shortcut.

WHAT IT IS FOR. `BioEngineProxyActor` declares a `reads` concurrency group, so
its read-only methods run on several threads at once while its mutators stay in
Ray's serialised default group. Before that group existed, every method ran on
one thread and no access needed a lock; the lock is what replaces the guarantee
the group removed. A later edit that adds a touch of one of these attributes
without the lock would restore the gap silently, and the suite would stay green.

This arm is deliberately mechanical, so it keeps working on methods nobody has
thought about yet, including ones added after it was written.
"""

import ast
import inspect
import threading
from pathlib import Path
from typing import Dict, List, Set, Tuple

import bioengine.cluster.proxy_actor as proxy_actor_module

#: Attributes of `BioEngineProxyActor` that are mutated after construction and
#: therefore need the lock. Derived by AST census of this module, counting
#: direct touches, touches reached through a sibling helper, and touches made by
#: the `_touch_on_call` decorator's wrapper.
#:
#: `_last_called_at` is deliberately NOT here. It is a lone float, its store and
#: load are each atomic, and concurrent writers racing to the newest timestamp
#: is the correct outcome because any call counts as activity. It is also the
#: reason this actor was never single-threaded as a process: `_idle_check_loop`
#: reads it from its own `threading.Thread`, started in `__init__`.
GUARDED_ATTRIBUTES = frozenset(
    {
        "_app_secret_env_vars",
        "_cached_geo_location",
        "_last_per_node_gpu_info",
        "_pending_tokens",
        "app_self_registrations",
        "application_replicas",
        "node_gpu_memory",
        "replica_identities",
        "service_registrations",
    }
)

#: Methods allowed to touch the attributes above without holding the lock.
#: `__init__` creates them, and nothing else can see the instance yet.
EXEMPT_METHODS = frozenset({"__init__"})

LOCK_ATTRIBUTE = "_state_lock"


def _is_self_attribute(node: ast.AST, name: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == name
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    )


def _is_state_lock_with(node: ast.With) -> bool:
    """Whether this `with` statement acquires `self._state_lock`."""
    return any(
        _is_self_attribute(item.context_expr, LOCK_ATTRIBUTE) for item in node.items
    )


def _unguarded_touches(func: ast.AST) -> List[Tuple[str, int]]:
    """`(attribute, lineno)` for each guarded attribute touched without the lock.

    Walks the body tracking whether we are lexically inside a
    `with self._state_lock:` block. Lexical nesting is the right test and also
    the only one available to a source check: the lock is an RLock, so a nested
    acquisition is harmless, and a touch inside such a block is covered whether
    or not an enclosing frame also holds it.
    """
    found: List[Tuple[str, int]] = []

    def walk(node: ast.AST, holding: bool) -> None:
        if isinstance(node, ast.With) and _is_state_lock_with(node):
            # The context expressions themselves are evaluated BEFORE the lock
            # is held, so they are checked at the current level.
            for item in node.items:
                walk(item.context_expr, holding)
            for stmt in node.body:
                walk(stmt, True)
            return
        if isinstance(node, ast.Attribute) and not holding:
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and node.attr in GUARDED_ATTRIBUTES
            ):
                found.append((node.attr, node.lineno))
        for child in ast.iter_child_nodes(node):
            walk(child, holding)

    for stmt in getattr(func, "body", []):
        walk(stmt, False)
    return found


def _actor_methods() -> Dict[str, ast.AST]:
    source = Path(inspect.getsourcefile(proxy_actor_module)).read_text()
    tree = ast.parse(source)
    cls = next(
        (
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.ClassDef) and n.name == "BioEngineProxyActor"
        ),
        None,
    )
    # RAISES rather than returning {}. An empty mapping would make every
    # assertion below vacuously true, which is the one outcome this file must
    # never produce: a check that could not run is not a pass.
    assert cls is not None, (
        "could not find `class BioEngineProxyActor` in "
        f"{inspect.getsourcefile(proxy_actor_module)}. The checks below did NOT "
        "run -- treat this as CANTRUN, not as a pass, and re-point this probe."
    )
    methods = {
        n.name: n
        for n in cls.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert methods, "found no methods on BioEngineProxyActor; the probe is wrong"
    return methods


def test_ray_can_still_export_the_actor_class():
    """The class must stay cloudpicklable, which a lock in the class dict breaks.

    ⚠ THIS ARM EXISTS BECAUSE ITS ABSENCE SHIPPED A DEAD ACTOR. An earlier
    version of this change put `_state_lock = threading.RLock()` in the class
    body, so that instances built with `object.__new__` would find it. Ray
    exports an actor class by cloudpickling it BY VALUE, and an RLock cannot be
    pickled, so `BioEngineProxyActor.remote(...)` died with "Could not serialize
    the actor class ... cannot pickle '_thread.RLock' object" -- taking down the
    whole status path, not just this lock. MEASURED on Ray 2.55.1, the shipping
    pin.

    The entire suite passed anyway: 55 test files construct this actor with
    `object.__new__` and none of them, nor any other test, ever creates the real
    actor in Ray. This arm is the cheapest check that would have caught it --
    milliseconds, no cluster -- so it runs unconditionally rather than behind an
    `integration` marker nothing in CI selects.

    A behavioural proof (actor created on a live Ray, one read answering while
    another is stalled inside it) is NOT in the suite: this repository's tests
    start no Ray cluster today, and making this change the first one to do so
    puts that cost and that flake risk on every contributor. That proof was
    measured and recorded with this change's review instead. This arm is deliberately
    the narrow invariant, and it is honest about being narrow: it says the class
    can be EXPORTED, not that the actor behaves correctly once it is.
    """
    from ray import cloudpickle

    from bioengine.cluster.proxy_actor import BioEngineProxyActor

    cls = BioEngineProxyActor.__ray_metadata__.modified_class

    # Positive control FIRST, on a stand-in rather than on the product: if
    # cloudpickle in this environment happened to tolerate a class-dict lock,
    # the assertion below would pass for the wrong reason and this arm would be
    # a permanent silent pass.
    class WithAClassLevelLock:
        _state_lock = threading.RLock()

    try:
        cloudpickle.dumps(WithAClassLevelLock)
    except TypeError:
        pass
    else:
        raise AssertionError(
            "cloudpickle in this environment serialised a class with an RLock "
            "in its class dict, so this arm cannot detect the defect it exists "
            "to detect. Treat it as CANTRUN, not as a pass."
        )

    try:
        cloudpickle.dumps(cls)
    except TypeError as e:
        raise AssertionError(
            f"Ray cannot export BioEngineProxyActor: {e}. Something unpicklable "
            "was added to the class body -- a lock, an event, a client, a "
            "thread. `.remote()` will die at export and the worker will have no "
            "proxy actor at all. Keep such objects per-instance (see "
            "`__getattr__`/`__init__` in proxy_actor.py)."
        ) from e


def test_the_lock_is_reachable_without_running_init():
    """An `object.__new__` instance still gets one working, re-entrant lock.

    55 test files in this suite build this actor with `object.__new__` to avoid
    needing a live Ray cluster, so `__init__` never runs for them. MEASURED:
    with the lock assigned ONLY in `__init__`, 52 tests across 9 files failed on
    `AttributeError: 'BioEngineProxyActor' object has no attribute
    '_state_lock'` -- none of them about concurrency. The `__getattr__` fallback
    is what reconciles that with the export constraint in the arm above.

    It must be re-entrant: no lock body calls another method of this actor
    today (asserted mechanically below), and RLock keeps adding such a call a
    bug to find rather than an instant self-deadlock.
    """
    from bioengine.cluster.proxy_actor import BioEngineProxyActor

    cls = BioEngineProxyActor.__ray_metadata__.modified_class

    assert inspect.getattr_static(cls, LOCK_ATTRIBUTE, None) is None, (
        f"`{LOCK_ATTRIBUTE}` is a CLASS attribute again. If it holds a lock, Ray "
        "can no longer export this actor at all -- see the arm above."
    )

    instance = object.__new__(cls)
    lock = getattr(instance, LOCK_ATTRIBUTE)
    assert lock is not None, (
        f"an `object.__new__` instance has no `{LOCK_ATTRIBUTE}`. Every test "
        "that builds this actor that way will fail on AttributeError as soon as "
        "it touches shared state."
    )
    assert lock is getattr(instance, LOCK_ATTRIBUTE), (
        "two accesses returned DIFFERENT lock objects, so each caller would "
        "serialise against a lock of its own and the guard would protect "
        "nothing. The fallback must use an atomic `setdefault`, not a "
        "check-then-set."
    )

    assert lock.acquire(blocking=False), "the actor's lock was already held"
    try:
        assert lock.acquire(blocking=False), (
            f"`{LOCK_ATTRIBUTE}` is not re-entrant. Nothing re-enters it today, "
            "but RLock is what keeps a future nested acquisition a findable bug "
            "rather than a hang with no traceback."
        )
        lock.release()
    finally:
        lock.release()


def test_no_lock_body_calls_another_method_of_this_actor():
    """Invariant 2 from `__init__`, asserted rather than asserted-in-a-comment.

    It is what keeps "never hold the lock across I/O" checkable by reading one
    method at a time: if a lock body could call a sibling, the I/O could be two
    frames away. It also records the honest reason the lock is an RLock -- there
    is no re-entrant path today.
    """
    methods = _actor_methods()
    offences: List[str] = []
    for name, func in sorted(methods.items()):
        for node in ast.walk(func):
            if not (isinstance(node, ast.With) and _is_state_lock_with(node)):
                continue
            for inner in ast.walk(node):
                if (
                    isinstance(inner, ast.Call)
                    and isinstance(inner.func, ast.Attribute)
                    and isinstance(inner.func.value, ast.Name)
                    and inner.func.value.id == "self"
                ):
                    offences.append(
                        f"{name} calls self.{inner.func.attr}() at line {inner.lineno}"
                    )

    assert not offences, (
        "a lock body calls another method of this actor:\n  "
        + "\n  ".join(offences)
        + "\n\nThat makes the 'never hold the lock across I/O' invariant "
        "unreadable from one method, because the I/O can now be in the callee. "
        "Snapshot what you need under the lock, release it, then call."
    )

    # Positive control: the walker must find such a call when there is one.
    planted = ast.parse(
        "def m(self):\n" f"    with self.{LOCK_ATTRIBUTE}:\n" "        self.helper()\n"
    ).body[0]
    found = [
        inner
        for node in ast.walk(planted)
        if isinstance(node, ast.With) and _is_state_lock_with(node)
        for inner in ast.walk(node)
        if isinstance(inner, ast.Call)
        and isinstance(inner.func, ast.Attribute)
        and isinstance(inner.func.value, ast.Name)
        and inner.func.value.id == "self"
    ]
    assert len(found) == 1, (
        "the walker did not find a planted `self.helper()` inside a lock body, "
        "so the assertion above is vacuous."
    )


def test_every_shared_attribute_is_touched_only_under_the_lock():
    """The mechanical guard: no unlocked touch of any guarded attribute.

    Fails with the attribute and the line, so a missing `with` is a one-line
    fix rather than a hunt.
    """
    methods = _actor_methods()
    offences: Dict[str, List[Tuple[str, int]]] = {}
    for name, func in sorted(methods.items()):
        if name in EXEMPT_METHODS:
            continue
        unguarded = _unguarded_touches(func)
        if unguarded:
            offences[name] = unguarded

    assert not offences, (
        "these methods touch shared mutable state WITHOUT holding "
        f"`self.{LOCK_ATTRIBUTE}`:\n"
        + "\n".join(
            f"  {method}: "
            + ", ".join(f"self.{attr} (line {line})" for attr, line in touches)
            for method, touches in offences.items()
        )
        + "\n\nThe actor's read-only methods run concurrently in its `reads` "
        "concurrency group, so an unlocked touch can read a half-written "
        "structure or iterate one a mutator is changing. Wrap the access in "
        f"`with self.{LOCK_ATTRIBUTE}:` -- and do NOT hold it across I/O; "
        "snapshot what you need and release it first."
    )


def test_the_guard_above_can_actually_fail():
    """The guard's own positive control, because a scan that cannot match is not a pass.

    `_unguarded_touches` returns [] both for a correctly locked method and for
    one it failed to parse, and those two are indistinguishable from the arm
    above passing. So this feeds it source that MUST be reported, and source
    that must NOT be, and checks it separates them.

    Without this, renaming an attribute, renaming the lock, or any change that
    stopped the walker matching would turn the arm above into a permanent
    silent pass.
    """
    attribute = sorted(GUARDED_ATTRIBUTES)[0]

    unlocked = ast.parse(
        f"def m(self):\n" f"    return self.{attribute}.get('x')\n"
    ).body[0]
    reported = _unguarded_touches(unlocked)
    assert reported, (
        f"the scanner did NOT report an unlocked `self.{attribute}` access. It "
        "cannot detect the defect it exists to detect, so the arm above is "
        "vacuous. Check GUARDED_ATTRIBUTES against the attribute names in "
        "proxy_actor.py."
    )
    assert reported[0][0] == attribute

    locked = ast.parse(
        f"def m(self):\n"
        f"    with self.{LOCK_ATTRIBUTE}:\n"
        f"        return self.{attribute}.get('x')\n"
    ).body[0]
    assert not _unguarded_touches(locked), (
        "the scanner reported a correctly locked access, so it would fail the "
        f"arm above on compliant code. Check that `{LOCK_ATTRIBUTE}` is the "
        "name the product actually uses."
    )

    # A lock that is NOT this one must not count as cover.
    wrong_lock = ast.parse(
        f"def m(self):\n"
        f"    with self._some_other_lock:\n"
        f"        return self.{attribute}.get('x')\n"
    ).body[0]
    assert _unguarded_touches(wrong_lock), (
        "the scanner accepted a DIFFERENT lock as cover, so it would pass a "
        "method guarded by an unrelated lock -- which serialises nothing "
        "against the mutators."
    )


def test_the_census_list_still_matches_the_actor():
    """GUARDED_ATTRIBUTES must not drift from the actor.

    Two ways it goes stale, and both make the guard weaker without failing it:
    an attribute renamed in the product leaves a dead entry here that protects
    nothing, and a NEW mutated attribute is simply absent, so no arm asks about
    it. This checks the first directly, and catches the second for anything
    `__init__` declares.
    """
    methods = _actor_methods()
    init = methods.get("__init__")
    assert init is not None, "BioEngineProxyActor has no __init__; the probe is wrong"

    declared: Set[str] = set()
    for node in ast.walk(init):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and isinstance(
                    target.value, ast.Name
                ):
                    if target.value.id == "self":
                        declared.add(target.attr)
        elif isinstance(node, ast.AnnAssign):
            target = node.target
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
            ):
                declared.add(target.attr)

    assert declared, "found no `self.x = ...` in __init__; the probe is wrong"

    stale = sorted(GUARDED_ATTRIBUTES - declared)
    assert not stale, (
        f"GUARDED_ATTRIBUTES names attributes `__init__` does not create: "
        f"{stale}. They were renamed or removed, so those entries now guard "
        "nothing. Update the list against the product rather than leaving a "
        "dead name in it."
    )
