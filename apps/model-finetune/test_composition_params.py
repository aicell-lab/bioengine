"""The GPU backends must actually be COMPOSED, and a wrong type hint must not silently un-compose them.

``EntryApp.__init__`` declares its two GPU backends as bare annotations::

    runtime: RuntimeApp = None
    cellpose_runtime: CellposeRuntime = None

Wrapping either annotation removes that backend from the composition graph. The app
still deploys, the entry still answers, and every serving and training call to the
missing backend then fails as "backend not deployed".

Two lines further down the SAME signature already uses ``Optional[int]``, and
``Optional`` is already imported, so normalising the style — or taking the standard
advice a type checker gives for an ``X = None`` default — is the obvious way in.

## Which spelling is actually silent, measured rather than assumed

The two mutations this guard is tested against do NOT behave alike, and only one of
them is quiet. Measured in the worker image (ray 2.55.1, python 3.11), both backends
enabled:

* ``runtime: "RuntimeApp"`` — the string / forward-reference form — is **silent**.
  ``import entry`` succeeds, ``RuntimeApp`` is still bound, and the composed set goes
  from ``{runtime, cellpose_runtime}`` to ``{cellpose_runtime}`` with nothing raised
  anywhere. This is the hazard exactly as described.
* ``runtime: Optional[RuntimeApp]`` is **loud**, and not for a principled reason.
  ``@bioengine.app`` returns a Ray Serve ``Deployment`` INSTANCE, not a class, so
  ``RuntimeApp`` is not a type; ``typing.Optional[...]`` calls ``_type_check``, which
  does ``arg in (Any, ...)``, which calls ``Deployment.__eq__``, which reads
  ``other._name`` and raises ``AttributeError: type object 'Any' has no attribute
  '_name'`` while the module is still importing.

So the Optional spelling currently fails fast by accident, and the accident lives in
ray's ``Deployment.__eq__``. If that is ever made well-behaved — returning
``NotImplemented`` for a foreign operand, which is what ``__eq__`` is supposed to do —
``Optional[RuntimeApp]`` becomes a valid annotation that the resolver skips, and the
Optional form joins the string form in being silent. The guard covers both so that
change cannot land this defect quietly.

## Why the failure is silent, which is the reason this file exists

A backend that is deliberately disabled through ``MODEL_FINETUNE_BACKENDS`` arrives the
same way. ``entry.py`` sets ``RuntimeApp = None`` at module level and only imports the
real class when the backend is enabled, so a disabled backend's annotation is literally
the object ``None`` and the resolver skips it by design. The broken state and the
correctly-configured serving-only state are therefore indistinguishable: there is no
error to notice, and nothing in the app's suite looked at the composition graph at all.

## What this reads, and what it refuses to read

The assertion goes through the worker's OWN resolver — ``_extract_composition_params``
in ``bioengine/_app/decorators.py``, whose result the decorator stores on the class as
``_bioengine_composition_params``. It deliberately does NOT grep ``entry.py`` for the
annotation text, because the string-form mutation ``runtime: "RuntimeApp"`` leaves that
text in place while still un-composing the backend: a source-grep guard passes under the
very mutation it is supposed to catch.

## How the arms are split, and why that is not a convenience

``@bioengine.app`` does ``from ray import serve`` as its first statement, so the real
decorator cannot run without ray and neither can ``import entry``.

* The HAZARD arms use ``_resolve_app_user_class`` / ``_extract_composition_params``
  directly, with classes marked by hand exactly as the decorator marks them. That module
  imports without ray, so these run everywhere — including the repo suite outside the
  worker image.
* The REAL arm imports ``entry`` lazily, inside the test, and skips with a stated reason
  where ray is absent. CI's app-bundle job runs inside the worker image, which has ray
  (and no GPU), so it runs there.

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
        ("_Leaf", "a string / forward reference — the SILENT hazard in the real app"),
        (List[_Leaf], "List[X]"),
        (Dict[str, _Leaf], "Dict[str, X]"),
        (None, "None — what a disabled backend's annotation actually is"),
    ],
)
def test_a_wrapped_annotation_does_not_resolve(annotation, shape):
    """Anything but the bare class (or its Deployment wrapper) un-composes the backend.

    If one of these ever starts resolving, the hazard for that shape is gone and this
    guard can relax for it — but check that test_the_composed_backends_are_exactly_the_enabled_ones
    still holds before deleting anything.
    """
    assert _resolve_app_user_class(annotation) is None, shape


def test_extract_skips_the_optional_parameter_and_keeps_the_bare_one():
    """The whole defect in miniature, at the function that decides composition."""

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
    """A signature whose every parameter is wrapped composes NOTHING — which is exactly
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


def _composed_params(entry) -> Dict[str, str]:
    """The composition mapping the DECORATOR computed, read off the class it built."""
    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    params = getattr(cls, "_bioengine_composition_params", None)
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


def test_the_composed_backends_are_exactly_the_enabled_ones():
    """DONE WHEN 1: composed parameters == the backends MODEL_FINETUNE_BACKENDS enabled.

    Stated against whatever the environment enabled at import time rather than against a
    fixed pair, so it holds on a cellpose-only or micro-sam-only worker too, and so it
    cannot be satisfied by hard-coding today's default.
    """
    entry = _entry_module()
    enabled = set(entry._ENABLED_BACKENDS)
    expected = {_BACKEND_PARAM[b] for b in enabled if b in _BACKEND_PARAM}
    composed = set(_composed_params(entry))
    assert composed == expected, (
        f"enabled backends {sorted(enabled)} expect composed parameters "
        f"{sorted(expected)}, but the worker's resolver composed {sorted(composed)}. "
        "A missing name means that backend is NOT in the composition graph: the app "
        "will deploy, answer, and fail every call to it as 'backend not deployed'."
    )
    assert composed, (
        "nothing at all is composed — with any backend enabled this means both GPU "
        "runtimes are detached, which is the failure this file exists to catch"
    )


def test_each_composed_parameter_names_its_runtime_class():
    """The resolver's VALUES must name the real runtime classes.

    A parameter can be present and still point at the wrong class — the keys alone do not
    say what was composed.
    """
    entry = _entry_module()
    params = _composed_params(entry)
    for backend, param in _BACKEND_PARAM.items():
        if backend not in entry._ENABLED_BACKENDS:
            continue
        target = params.get(param, "<ABSENT>")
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

    The raise comes out of ``Deployment.__eq__`` reading ``other._name`` during typing's
    ``arg in (Any, ...)`` check. That is ray's bug, not a guarantee. If ray makes
    ``__eq__`` return ``NotImplemented`` for a foreign operand — the correct behaviour —
    this arm goes RED, and that is the signal that ``Optional[RuntimeApp]`` has become a
    perfectly valid annotation which the resolver silently skips. Nothing needs fixing
    here when that happens: read the note, delete this arm, and rely on
    test_the_composed_backends_are_exactly_the_enabled_ones, which catches it either way.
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
