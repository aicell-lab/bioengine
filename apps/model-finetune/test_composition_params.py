"""The GPU backends must be COMPOSED, and each composed handle must also be WRAPPED.

``EntryApp.__init__`` declares its two GPU backends as bare annotations::

    runtime: RuntimeApp = None
    cellpose_runtime: CellposeRuntime = None

Two lines further down the SAME signature already uses ``Optional[int]``, and
``Optional`` is already imported, so normalising the style — or taking the standard
advice a type checker gives for an ``X = None`` default — is the obvious way in.

## THE WORKER HAS TWO RESOLVERS, AND THEY DISAGREE. That is the point of this file.

An earlier version of this guard read only the second one and called its result "the
composition graph". It is not, and the distinction decides what each mutation means:

* **The deployment graph** — ``bootstrap._describe_init``, which produces the
  ``deployment_handle`` init params and the child deployments the worker actually
  deploys. It resolves annotations through ``bootstrap._resolve_annotation``, which
  **EVALs string forward references** against the user module's globals.
* **The handle-wrapping map** — ``_bioengine_composition_params``, computed at
  decoration time by ``decorators._extract_composition_params``, which **SKIPS string
  annotations**. Its only consumer is ``mixin._wrap_runtime_handles``, and all it
  decides is whether an incoming ``DeploymentHandle`` is wrapped in
  ``BioEngineRuntimeHandle`` before user code sees it.

So a string annotation is composed by the first and skipped by the second. Measured in
the worker image (ray 2.55.1, python 3.11), both backends enabled:

=========================  ==============================  ==========================
mutation                   deployment graph handles        wrapping map keys
=========================  ==============================  ==========================
(control)                  runtime, cellpose_runtime       runtime, cellpose_runtime
``runtime: "RuntimeApp"``  runtime, cellpose_runtime       cellpose_runtime
``Optional[RuntimeApp]``   n/a — ``import entry`` raises   n/a
=========================  ==============================  ==========================

**The string form therefore does NOT detach the backend.** It leaves it composed and
deployed, and silently delivers a RAW ``DeploymentHandle`` where user code expects a
``BioEngineRuntimeHandle``. That is a real defect and a quiet one, but it is a different
defect from "backend not deployed", and this file now names it correctly: one assertion
per resolver, each saying what its own failure costs.

``Optional[RuntimeApp]`` is **loud**, and not for a principled reason. ``@bioengine.app``
returns a Ray Serve ``Deployment`` INSTANCE, not a class, so ``RuntimeApp`` is not a
type; ``typing.Optional[...]`` calls ``_type_check``, which evaluates ``arg in (Any,
...)``, which calls ``Deployment.__eq__`` on a typing sentinel and raises. Measured here
on ray 2.55.1 the missing attribute is ``_name`` (``AttributeError: type object 'Any' has
no attribute '_name'``); ``bootstrap._resolve_annotation``'s own docstring cites
``_version`` for the same mechanism, so the attribute differs by sentinel or by ray
version and only the mechanism is stable. ``_resolve_annotation`` exists precisely to
avoid ``typing.get_type_hints`` for this reason.

That accident lives in ray, not here. If ``Deployment.__eq__`` is ever made to return
``NotImplemented`` for a foreign operand — the correct behaviour — ``Optional[RuntimeApp]``
becomes a constructible annotation which BOTH resolvers skip, and it would then detach
the backend for real and quietly. The guard covers that transition.

## Why a disabled backend is indistinguishable, which is why nothing caught this

A backend disabled through ``MODEL_FINETUNE_BACKENDS`` arrives the same way. ``entry.py``
sets ``RuntimeApp = None`` at module level and imports the real class only when the
backend is enabled, so a disabled backend's annotation is literally the object ``None``
and both resolvers skip it by design. A detached backend and a deliberate serving-only
configuration look identical at runtime, and before this file nothing in the app's suite
read either resolver.

Neither assertion greps ``entry.py`` for the annotation text: under the string mutation
that text is unchanged, so a source-grep guard passes while the wrapping is broken.

## How the arms are split, and why that is not a convenience

``@bioengine.app`` does ``from ray import serve`` as its first statement, so the real
decorator cannot run without ray and neither can ``import entry``.

* The HAZARD arms use ``_resolve_app_user_class`` / ``_extract_composition_params``
  directly, with classes marked by hand exactly as the decorator marks them. Those
  modules import without ray, so these run everywhere — including the repo suite outside
  the worker image. They describe the DECORATION-TIME resolver, so where the two
  resolvers diverge (strings) their subject is the wrapping map, not the graph.
* The REAL arms import ``entry`` lazily, inside the test, and skip with a stated reason
  where ray is absent. CI's app-bundle job runs inside the worker image, which has ray
  (and no GPU), so they run there.

Importing ``entry`` at module scope instead would have turned the ray-free arms into a
collection skip, and a collection skip emits no test case under its own name at all —
the suite would report green with this guard never having run.

The hazard arms set the marker by hand, which is an assumption about what the decorator
does; ``test_the_hand_set_marker_matches_what_the_decorator_really_sets`` captures it
from the real producer instead, so the fixture cannot drift away from the thing it
stands in for.
"""

# DO NOT add `from __future__ import annotations` to this file. It would make every
# annotation on the fixture classes below a STRING, and a string annotation is one of the
# exact shapes the resolver skips — so the hazard arms would stop measuring the hazard and
# start measuring the import. test_extract_skips_the_optional_parameter_and_keeps_the_bare_one
# fails loudly if anyone adds it, which is deliberate. (entry.py does not use it either,
# which is why its own annotations are real objects the decorator can resolve.)

from typing import Dict, List, Optional

import pytest

from bioengine._app.decorators import (
    _extract_composition_params,
    _resolve_app_user_class,
)

# The decorator sets this attribute on every @bioengine.app class
# (bioengine/_app/decorators.py, in app()'s inner decorator). The hazard arms below
# stand classes up with it set by hand, because the real decorator needs ray.
_MARKER = "_bioengine_app_marker"

# Which __init__ parameter carries which backend. Pinned here rather than derived from
# the annotations, because deriving it from the thing under test would make the arms
# vacuous. test_every_backend_has_a_parameter keeps it total over GPU_BACKENDS, so
# adding a third backend without extending this guard fails loudly instead of quietly
# leaving the new backend unchecked.
_BACKEND_PARAM = {"microsam": "runtime", "cellpose": "cellpose_runtime"}

# The module-level name in entry.py that holds each backend's runtime class. entry.py sets
# these to None and only imports the real class when the backend is enabled.
_BACKEND_CLASS = {"microsam": "RuntimeApp", "cellpose": "CellposeRuntime"}


class _Leaf:
    """A stand-in for a composed @bioengine.app class, marked as the decorator marks it."""


setattr(_Leaf, _MARKER, True)


class _Unmarked:
    """A plain class that is NOT a @bioengine.app — the negative control."""


class _Wrapper:
    """A stand-in for the Ray Serve Deployment wrapper the decorator actually returns.

    The resolver reaches through ``.func_or_class`` first, so this is the shape it sees
    in a real module namespace; the bare class is the other accepted shape.
    """

    func_or_class = _Leaf


# ------------------------------------------------------------------ hazard arms
# These need no ray and no GPU. They pin the resolver behaviour that makes the
# annotation in entry.py load-bearing.


def test_a_marked_class_resolves():
    """POSITIVE CONTROL. Without this, every "does not resolve" arm below could be
    passing because the resolver resolves nothing at all."""
    assert _resolve_app_user_class(_Leaf) is _Leaf
    assert _resolve_app_user_class(_Wrapper) is _Leaf


def test_an_unmarked_class_does_not_resolve():
    """NEGATIVE CONTROL: resolution is driven by the marker, not by being a class."""
    assert _resolve_app_user_class(_Unmarked) is None


@pytest.mark.parametrize(
    "annotation, shape",
    [
        (Optional[_Leaf], "Optional[X]"),
        (
            "_Leaf",
            "a string / forward reference — skipped HERE, but EVALd by the graph",
        ),
        (List[_Leaf], "List[X]"),
        (Dict[str, _Leaf], "Dict[str, X]"),
        (None, "None — what a disabled backend's annotation actually is"),
    ],
)
def test_a_wrapped_annotation_does_not_resolve(annotation, shape):
    """Anything but the bare class (or its Deployment wrapper) is skipped by this resolver.

    This is the DECORATION-TIME resolver, so a skip here means the handle is not WRAPPED.
    Whether the backend is also absent from the deployment graph is a separate question,
    answered by bootstrap._resolve_annotation, which EVALs strings — see the module
    docstring. If one of these ever starts resolving, the hazard for that shape is gone
    and this guard can relax for it, but check the two real arms first.
    """
    assert _resolve_app_user_class(annotation) is None, shape


def test_extract_skips_the_optional_parameter_and_keeps_the_bare_one():
    """The skip in miniature, at the function that decides handle WRAPPING."""

    class _Both:
        def __init__(self, bare: _Leaf = None, wrapped: Optional[_Leaf] = None) -> None:
            pass

    params = _extract_composition_params(_Both)
    assert "bare" in params, "a bare marked annotation must compose"
    assert "wrapped" not in params, (
        "Optional[X] must be absent — if it is present, the resolver changed and the "
        "premise of this guard needs re-reading, not this assertion loosening"
    )


def test_a_container_only_signature_composes_nothing():
    """A signature whose every parameter is wrapped records NO wrapping at all — which is
    what the app looks like after the one-keystroke mistake on both backends."""

    class _AllWrapped:
        def __init__(
            self, a: Optional[_Leaf] = None, b: List[_Leaf] = None
        ) -> None:  # noqa: B006
            pass

    assert _extract_composition_params(_AllWrapped) == {}


# -------------------------------------------------------------------- real arms
# These read the app as the worker builds it, so they need ray for the decorator.


def _entry_module():
    """Import ``entry`` for real, or skip this one test with the reason.

    Imported lazily, NOT at module scope: a module-level import that fails takes the
    ray-free arms above down with it as a collection skip, which emits no case under
    their names.
    """
    pytest.importorskip(
        "ray",
        reason=(
            "entry.py's @bioengine.app decorator does `from ray import serve` as its "
            "first statement, so neither the decorator nor `import entry` can run "
            "without ray, and the composition graph this arm reads does not exist. "
            "CI's app-bundle job runs in the worker image, which has ray and no GPU, "
            "so this arm runs there. Stubbing serve would measure the stub."
        ),
    )
    import entry

    return entry


def _entry_class(entry):
    return getattr(entry.EntryApp, "func_or_class", entry.EntryApp)


def _graph_handles(entry) -> Dict[str, str]:
    """``{param: "module:qualname"}`` for every DEPLOYMENT HANDLE the worker would build.

    This is the real composition graph: ``bootstrap._describe_init`` is what produces the
    child deployments and the ``deployment_handle`` init params at deploy time.
    """
    from bioengine._app.bootstrap import _describe_init

    init_params, child_refs = _describe_init(_entry_class(entry))
    kinds = {p.get("kind") for p in init_params}
    # Fail CLOSED on a renamed key. Without this, a changed `kind` string would make
    # every handle vanish and the arms below would compare two empty sets and pass.
    #
    # EXCEPT when the graph is legitimately empty, which `MODEL_FINETUNE_BACKENDS=none`
    # makes a SUPPORTED configuration rather than an impossible one. Before this
    # exemption the whole file went red on that value -- three arms failing on this
    # assert -- which is a suite refusing the one configuration the app documents.
    # The exemption is conditioned on the app's own enabled set being empty, so a
    # renamed key on a worker that DOES enable a backend still fails closed; it is not
    # "tolerate an empty graph", it is "an empty graph is correct iff nothing is on".
    if entry._ENABLED_BACKENDS:
        assert "deployment_handle" in kinds, (
            f"no init param has kind 'deployment_handle' (kinds seen: {sorted(k for k in kinds if k)}). "
            "The key was renamed, so this arm is reading nothing rather than measuring an empty graph."
        )
    handles = {
        p["name"]: p.get("target")
        for p in init_params
        if p.get("kind") == "deployment_handle"
    }
    assert len(child_refs) == len(handles), (
        f"{len(handles)} deployment_handle params but {len(child_refs)} child refs — "
        "the graph and its children disagree"
    )
    return handles


def _wrapping_map(entry) -> Dict[str, str]:
    """``_bioengine_composition_params`` — the HANDLE-WRAPPING map, not the graph.

    Read by ``mixin._wrap_runtime_handles`` only, to decide which incoming
    ``DeploymentHandle`` is wrapped in ``BioEngineRuntimeHandle``.
    """
    params = getattr(_entry_class(entry), "_bioengine_composition_params", None)
    assert params is not None, (
        "EntryApp carries no _bioengine_composition_params: the decorator did not run, "
        "so this arm would otherwise pass by reading nothing"
    )
    return dict(params)


def test_every_backend_has_a_parameter():
    """Keeps _BACKEND_PARAM total over the app's own backend list, so a third backend
    cannot be added and left silently unguarded by this file."""
    entry = _entry_module()
    assert set(_BACKEND_PARAM) == set(entry.GPU_BACKENDS), (
        f"this guard knows {sorted(_BACKEND_PARAM)} but the app declares "
        f"{sorted(entry.GPU_BACKENDS)} — extend _BACKEND_PARAM"
    )


def _expected_params(entry):
    enabled = set(entry._ENABLED_BACKENDS)
    return enabled, {_BACKEND_PARAM[b] for b in enabled if b in _BACKEND_PARAM}


def test_the_NO_BUILTIN_value_composes_no_runtime_and_books_no_GPU():
    """``MODEL_FINETUNE_BACKENDS=none`` costs ZERO GPUs, measured through the real counter.

    This is the whole point of having the value: a worker that trains only with
    external trainers should not reserve a whole GPU for a built-in runtime it
    never calls. The parse itself is asserted in ``test_trainer_interface.py``;
    what is asserted HERE is the consequence, through the code that actually
    decides the reservation.

    ``_gpu_placement_report`` is given the parsed set and asked what it would
    book. It counts against the module's own ``GPU_BACKENDS``, so a change that
    made ``"none"`` resolve to the built-ins — or that stopped ``GPU_BACKENDS``
    agreeing with the composition map — moves ``gpus_required`` off 0 and this
    fails. Reading ``_parse_backends`` alone could not see either.

    The partner assertions are what make the 0 meaningful: the SAME counter
    returns 2 for the default and 1 for a single named runtime. A counter stuck
    at 0 would satisfy the first assertion and fail the other two.
    """
    entry = _entry_module()
    none_set = entry._parse_backends("none")
    assert none_set == set()
    assert (
        entry._gpu_placement_report(none_set)["gpus_required"] == 0
    ), "the no-built-in value still books a GPU, which is the cost it exists to remove"
    assert entry._gpu_placement_report(none_set)["backends_enabled"] == []
    # Partners, on the same counter, so 0 is a measurement and not a constant.
    assert entry._gpu_placement_report(entry._parse_backends(None))[
        "gpus_required"
    ] == len(entry.GPU_BACKENDS)
    assert (
        entry._gpu_placement_report(entry._parse_backends("cellpose"))["gpus_required"]
        == 1
    )
    # WHAT THIS CASE DELIBERATELY DOES NOT CLAIM, because a first version of it
    # did and the claim was vacuous: it says nothing about the composition GRAPH.
    # `{_BACKEND_PARAM[b] for b in none_set}` over an empty set is the empty set
    # whatever the app does, so an assertion on it is true even if the runtime
    # imports are made unconditional and both runtimes are composed. The graph
    # under "none" is asserted by
    # test_IMPORTING_the_app_with_NO_BUILTIN_composes_an_EMPTY_graph below,
    # which has to re-import the module to see it.


def test_IMPORTING_the_app_with_NO_BUILTIN_composes_an_EMPTY_graph():
    """``MODEL_FINETUNE_BACKENDS=none`` really composes nothing — measured on a fresh import.

    This needs a SUBPROCESS and there is no way around it. ``_ENABLED_BACKENDS``
    is computed at import time and decides two conditional ``from runtime ...``
    statements, so the graph a process sees is fixed by the environment that
    process started with. Patching the set afterwards changes nothing: the
    classes are already bound, and ``_describe_init`` reads the annotations.
    ``importlib.reload`` is not a safe alternative either, since ray Serve's
    decorator registers the deployment on first import.

    So the arm the sibling case above could not make: run a child with the env
    set, build the real graph there, and report the counts back.

    What would make this RED, and did when checked: making the two runtime
    imports unconditional. That composes both runtimes whatever the env says,
    and this case then reports 2 handles instead of 0 — while every other new
    case in this change stays green, which is exactly why this one has to exist.
    """
    # Routed through the existing helper so the ray gate and its skip reason are
    # stated in ONE place; the module it returns is this process's, which is the
    # one thing this case cannot use, so it is discarded.
    _entry_module()
    import json
    import os
    import pathlib
    import subprocess
    import sys

    probe = (
        "import json,sys;"
        "sys.path.insert(0,'.');"
        "import entry;"
        "from bioengine._app.bootstrap import _describe_init;"
        "cls=getattr(entry.EntryApp,'func_or_class',entry.EntryApp);"
        "ip,cr=_describe_init(cls);"
        "print('RESULT='+json.dumps({"
        "  'enabled': sorted(entry._ENABLED_BACKENDS),"
        "  'handles': [p['name'] for p in ip if p.get('kind')=='deployment_handle'],"
        "  'children': len(cr),"
        "  'runtime_is_none': entry.RuntimeApp is None,"
        "  'cellpose_is_none': entry.CellposeRuntime is None,"
        "}))"
    )
    env = dict(os.environ, MODEL_FINETUNE_BACKENDS="none")
    out = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(pathlib.Path(__file__).parent),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    line = [l for l in out.stdout.splitlines() if l.startswith("RESULT=")]
    assert line, (
        "the probe produced no RESULT line, so this case measured NOTHING rather "
        f"than measuring an empty graph.\nrc={out.returncode}\n"
        f"stdout tail:\n{out.stdout[-1500:]}\nstderr tail:\n{out.stderr[-2000:]}"
    )
    got = json.loads(line[-1][len("RESULT=") :])
    assert got["enabled"] == [], f"the child did not get the env: {got}"
    assert got["handles"] == [], f"'none' still composes {got['handles']}"
    assert (
        got["children"] == 0
    ), f"'none' still builds {got['children']} child deployments"
    assert got["runtime_is_none"] and got["cellpose_is_none"], (
        "a runtime class was imported anyway, so its annotation can still resolve: "
        f"{got}"
    )
    # PARTNER, same probe, one runtime on: the 0s above are a measurement and not
    # a probe that always returns nothing.
    env["MODEL_FINETUNE_BACKENDS"] = "cellpose"
    out2 = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(pathlib.Path(__file__).parent),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    line2 = [l for l in out2.stdout.splitlines() if l.startswith("RESULT=")]
    assert line2, (
        "the PARTNER probe produced no RESULT line, so the 0s above are unattributed."
        f"\nrc={out2.returncode}\nstderr tail:\n{out2.stderr[-2000:]}"
    )
    got2 = json.loads(line2[-1][len("RESULT=") :])
    assert got2["handles"] == ["cellpose_runtime"], got2
    assert got2["children"] == 1, got2


def test_the_deployment_graph_composes_exactly_the_enabled_backends():
    """DONE WHEN 1: the DEPLOYMENT GRAPH's handles == the backends the env enabled.

    Read through ``bootstrap._describe_init``, which is what actually builds the child
    deployments — not through the wrapping map, which skips string annotations and would
    report a detached backend that is in fact deployed.

    Stated against whatever the environment enabled at import time rather than a fixed
    pair, so it holds on a cellpose-only or micro-sam-only worker and cannot be satisfied
    by hard-coding today's default.
    """
    entry = _entry_module()
    enabled, expected = _expected_params(entry)
    handles = set(_graph_handles(entry))
    assert handles == expected, (
        f"enabled backends {sorted(enabled)} expect deployment handles "
        f"{sorted(expected)}, but the worker would build {sorted(handles)}. "
        "A missing name means that backend is NOT in the deployment graph: the app will "
        "deploy, answer, and fail every call to it as 'backend not deployed'."
    )
    # "with ANY backend enabled" is this guard's own premise, and
    # `MODEL_FINETUNE_BACKENDS=none` makes it false: zero handles is then the
    # CORRECT graph, asserted positively by
    # test_IMPORTING_the_app_with_NO_BUILTIN_composes_an_EMPTY_graph. Guarding on
    # `enabled` keeps the detached-runtime trap armed everywhere it can apply --
    # on any worker with a backend on -- instead of turning the documented
    # no-built-in configuration into a suite failure.
    if enabled:
        assert handles, (
            "the graph has no deployment handles at all — with any backend enabled that "
            "means both GPU runtimes are detached"
        )


def test_every_composed_backend_also_gets_a_wrapped_handle():
    """The wrapping map must agree with the graph, or user code gets a RAW handle.

    ``_bioengine_composition_params`` is what ``mixin._wrap_runtime_handles`` reads to
    decide which ``DeploymentHandle`` becomes a ``BioEngineRuntimeHandle``. Because it
    skips string annotations while the graph EVALs them, a forward-reference annotation
    leaves the backend deployed and UNWRAPPED — no error, and user code holding a raw
    handle instead of the wrapper it expects.

    This is the arm the string mutation turns RED, and it is the one that names that
    defect correctly. The graph arm above stays green under it, which is the point.
    """
    entry = _entry_module()
    _, expected = _expected_params(entry)
    wrapped = set(_wrapping_map(entry))
    graph = set(_graph_handles(entry))
    assert wrapped == expected, (
        f"expected wrapped handles {sorted(expected)} but the decorator recorded "
        f"{sorted(wrapped)}; the deployment graph has {sorted(graph)}. "
        f"COMPOSED BUT NOT WRAPPED: {sorted(graph - wrapped)} — those backends deploy "
        "and answer, but user code receives a raw DeploymentHandle instead of a "
        "BioEngineRuntimeHandle, with nothing raised. The usual cause is a string or "
        "otherwise wrapped annotation, which _extract_composition_params skips and "
        "_resolve_annotation does not."
    )


def test_each_composed_parameter_names_its_runtime_class():
    """The graph's handle TARGETS must name the real runtime classes.

    A handle can be present and still point at the wrong class — the names alone do not
    say what was composed.
    """
    entry = _entry_module()
    params = _graph_handles(entry)
    for backend, param in _BACKEND_PARAM.items():
        if backend not in entry._ENABLED_BACKENDS:
            continue
        target = params.get(param) or "<ABSENT>"
        assert ":" in target, f"{param} resolved to {target!r}, not a module:qualname"
        module, _, qualname = target.rpartition(":")
        declared = getattr(entry, _BACKEND_CLASS[backend])
        declared_cls = getattr(declared, "func_or_class", declared)
        assert qualname == declared_cls.__qualname__, (
            f"{param} composed {target!r}, but entry declares "
            f"{declared_cls.__qualname__} for backend {backend}"
        )
        assert module, f"{param} composed {target!r} with an empty module"


def test_the_optional_spelling_is_still_rejected_at_annotation_time():
    """CANARY on the accident that currently makes ``Optional[RuntimeApp]`` loud.

    ``RuntimeApp`` is a Ray Serve ``Deployment`` instance, not a class, so
    ``typing.Optional[RuntimeApp]`` raises while entry.py is still importing — which is
    why that spelling fails fast today instead of silently detaching the backend.

    The raise comes out of ``Deployment.__eq__`` being called on a typing sentinel during
    ``arg in (Any, ...)``. Measured on ray 2.55.1 the missing attribute is ``_name``;
    ``bootstrap._resolve_annotation``'s docstring cites ``_version`` for the same
    mechanism, so only the mechanism is stable across sentinels and ray versions. That is
    ray's bug, not a guarantee. If ``__eq__`` is ever made to return ``NotImplemented``
    for a foreign operand — the correct behaviour — this arm goes RED, and that is the
    signal that ``Optional[RuntimeApp]`` has become a constructible annotation which BOTH
    resolvers skip, detaching the backend for real and quietly. Nothing needs fixing here
    when that happens: read the note, delete this arm, and rely on the two real arms,
    which catch it either way.
    """
    entry = _entry_module()
    if "microsam" not in entry._ENABLED_BACKENDS:
        pytest.skip(
            "micro-sam disabled, so RuntimeApp is None and Optional[None] is valid"
        )
    import typing

    with pytest.raises(Exception) as excinfo:
        typing.Optional[entry.RuntimeApp]
    assert not isinstance(
        excinfo.value, AssertionError
    ), "pytest.raises caught an assertion, not a typing rejection"


def test_the_hand_set_marker_matches_what_the_decorator_really_sets():
    """Ties the ray-free fixtures above to the real producer.

    The hazard arms mark ``_Leaf`` by hand. If the decorator's marker attribute were ever
    renamed, those arms would keep passing while measuring a marker nothing sets — so
    read it off a class the REAL decorator built.
    """
    entry = _entry_module()
    enabled = [b for b in entry.GPU_BACKENDS if b in entry._ENABLED_BACKENDS]
    if not enabled:
        pytest.skip("no GPU backend enabled, so there is no decorated class to read")
    name = _BACKEND_CLASS[enabled[0]]
    declared = getattr(entry, name)
    real_cls = getattr(declared, "func_or_class", declared)
    assert getattr(real_cls, _MARKER, False) is True, (
        f"{name} does not carry {_MARKER!r}: the decorator's marker was renamed, and "
        "the hand-marked fixtures in this file now stand for nothing"
    )
