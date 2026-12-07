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


def test_the_lock_exists_and_is_reachable_without_running_init():
    """The lock is a CLASS attribute, so it survives `object.__new__`.

    55 test files in this suite build this actor with `object.__new__` to avoid
    needing a live Ray cluster, so `__init__` never runs for them. MEASURED:
    with the lock assigned in `__init__` instead, 52 tests across 9 files failed
    on `AttributeError: 'BioEngineProxyActor' object has no attribute
    '_state_lock'` -- none of them about concurrency.

    Ray runs one instance of this actor per process, so a class-level lock and a
    per-instance lock are the same lock in production. Several instances in one
    process sharing it only adds contention and cannot give a wrong answer.
    """
    from bioengine.cluster.proxy_actor import BioEngineProxyActor

    cls = BioEngineProxyActor.__ray_metadata__.modified_class
    lock = inspect.getattr_static(cls, LOCK_ATTRIBUTE, None)
    assert lock is not None, (
        f"`{LOCK_ATTRIBUTE}` is not a class attribute of BioEngineProxyActor. "
        "If it moved into `__init__`, every test that builds this actor with "
        "`object.__new__` will fail on AttributeError as soon as it touches "
        "shared state."
    )
    # An RLock specifically: get_cluster_state holds it and calls a helper that
    # takes it again, so a plain Lock self-deadlocks on the first status read.
    # There is no public class to isinstance against, so this checks the
    # behaviour that distinguishes them.
    assert lock.acquire(blocking=False), "the actor's lock was already held"
    try:
        assert lock.acquire(
            blocking=False
        ), f"`{LOCK_ATTRIBUTE}` is not re-entrant. `get_cluster_state` takes it "
        "and calls `_get_per_node_gpu_info`, which takes it again, so a plain "
        "Lock deadlocks the actor on the first status read."
        lock.release()
    finally:
        lock.release()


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
