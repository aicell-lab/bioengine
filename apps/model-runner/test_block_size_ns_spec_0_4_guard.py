"""``_block_size_ns`` must decline a spec-0.4 descriptor instead of raising.

``_block_size_ns`` dereferences ``ipt.id`` on the first line of its loop. A
spec-0.4 input carries ``name`` instead, so a 0.4 descriptor raises
``AttributeError`` inside a helper rather than being declined. Its three
siblings — ``_fits_whole``, ``_all_space_axes_fixed`` and
``_fixed_extent_too_small`` — each call ``_axes_are_objects`` first for exactly
this reason; this one did not. The fix removes that asymmetry.

## This is hardening, not a live crash

No valid spec-0.4 model can reach the call. The sole call site is the
``elif cellpose:`` branch, and ``cellpose`` is ``_is_cellpose(descr)``, which
requires a cellpose **postprocessing op** on an output. Spec 0.4 admits a closed
set of seven postprocessing ops — ``binarize``, ``clip``, ``scale_linear``,
``scale_mean_variance``, ``scale_range``, ``sigmoid``,
``zero_mean_unit_variance`` — with no cellpose member and no ``custom`` escape
hatch (``custom`` and ``cellpose_flow_dynamics`` are both 0.5-only). Measured
against ``bioimageio.spec==0.5.12.0``, the pinned version. A scan of every zoo
model's RDF on 2026-12-05 read 185 of 185 and found 4 cellpose models, all
format 0.5.10, and 0 that were both 0.4 and cellpose.

So the guard protects against a later caller, not against today's traffic, and
these cases are a regression fence rather than a reproduction.

## Why the subject is exec'd rather than imported

All four helpers live inside ``runtime._WARM_CHILD_SCRIPT``, a raw source string
written out and run as a separate process. ``import runtime`` pulls in ray,
bioengine and bioimageio at module scope, none of which the CI image has, so
importing turns the subject into a collection ERROR rather than a result. The
named functions are exec'd out of the REAL shipped string — never a copy pasted
into this file — following ``test_halo_skip_path.py``.

## Where the 0.4 descriptor comes from

Not from my idea of spec 0.4. ``testdata_spec_0_4_rdf.yaml`` is byte-identical
to ``bioimage-io/ambitious-ant``'s zoo ``rdf.yaml`` (format 0.4.10), and
``testdata_spec_0_4_descriptor.json`` records what that RDF presents once
``bioimageio.spec`` has actually loaded it: inputs expose ``name`` and **no**
``id``, and ``axes`` is the string ``"bcyx"``. Measured inside the CI image on
2026-12-07: PyYAML is **present** and bioimageio is **absent** (an earlier
version of this docstring called PyYAML "not guaranteed" there, which was
wrong). So the guard cases read the JSON, which runs everywhere;
``test_the_json_matches_the_real_rdf`` re-derives it from the committed YAML and
does run in CI; and ``test_against_a_really_loaded_descriptor`` drives the real
loaded object wherever bioimageio.spec exists, so the three forms cannot drift
apart silently. That last case is the suite's single declared skip — see its own
docstring.

## The discrimination control

``test_removing_the_guard_turns_these_cases_RED`` strips the guard from a copy
of the shipped source and asserts the call then raises ``AttributeError``.
Without it, every case here would also pass against a file whose loop had been
deleted, and "nothing failed" would be indistinguishable from "nothing was
checked". It asserts the removal actually changed the text first, so it cannot
pass vacuously.

Plain pytest: no Ray, no network, no GPU, no bioimageio.
"""

from __future__ import annotations

import ast
import json
import pathlib
from typing import Any, Dict, List, Optional

import pytest

HERE = pathlib.Path(__file__).resolve().parent

# The helpers _block_size_ns needs in its namespace when exec'd on its own.
_SHIPPED_HELPERS = ("_proc_id", "_is_cellpose", "_axes_are_objects", "_block_size_ns")


def _warm_child_script() -> str:
    """``runtime._WARM_CHILD_SCRIPT`` read as TEXT, without importing runtime."""
    source = (HERE / "runtime.py").read_text()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", "") == "_WARM_CHILD_SCRIPT" for t in node.targets
        ):
            value = node.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                return value.value
    raise AssertionError("_WARM_CHILD_SCRIPT is not a top-level string assignment")


SCRIPT: str = _warm_child_script()


def _source_of(name: str, script: str = None, required: bool = True) -> Optional[str]:
    """The source text of one top-level ``def`` in the child script."""
    text = SCRIPT if script is None else script
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
    if required:
        raise AssertionError("no top-level def %s in _WARM_CHILD_SCRIPT" % name)
    return None


class _FakeParameterizedSize:
    def __init__(self, min_: int, step: int) -> None:
        self.min = min_
        self.step = step


def _load_fn(name: str, script: str = None, dino_block_size: int = 384):
    """Exec one named top-level def out of the shipped source, with stubs."""
    namespace: Dict[str, Any] = {
        "ParameterizedSize": _FakeParameterizedSize,
        "DINO_BLOCK_SIZE": dino_block_size,
        "Optional": Any,
    }
    for helper in _SHIPPED_HELPERS:
        src = _source_of(helper, script=script, required=False)
        if src:
            exec(compile(src, "<_WARM_CHILD_SCRIPT>", "exec"), namespace)
    assert name in namespace, "%s was not defined by the shipped source" % name
    return namespace[name]


# --- the spec-0.4 descriptor, built from the captured real shape --------------


def _captured() -> Dict[str, Any]:
    return json.loads((HERE / "testdata_spec_0_4_descriptor.json").read_text())


class _Spec04Input:
    """A 0.4 input: exposes ``name``, and has no ``id``, as the real one has not.

    **The absence of ``id`` comes from the captured data, not from this class.**
    ``has_id`` is read out of ``testdata_spec_0_4_descriptor.json``, which
    recorded what ``bioimageio.spec`` actually built from the real RDF. A capture
    recording ``has_id: true`` would give this object an ``id``, the guard cases
    would stop describing spec 0.4, and
    ``test_the_captured_shape_is_spec_0_4_and_not_0_5`` would refuse it. Before,
    the field was asserted on but fed nothing, so the stand-in's shape was this
    file's assumption rather than the measurement.

    ``__getattr__`` is NOT what makes the fixture faithful — an earlier version
    of this docstring claimed it was, and that claim was wrong. It changes
    nothing a caller can observe: ``__getattr__`` runs only after normal lookup
    fails, so a plain object without ``id`` already raises ``AttributeError`` on
    ``ipt.id`` and already yields ``None`` from ``getattr(ipt, "id", None)``. It
    is kept for one reason only — so the error names spec 0.4 rather than
    reading like a typo in the test.
    """

    def __init__(
        self, name: str, axes: str, shape: List[int], has_id: bool
    ) -> None:
        self.name = name
        self.axes = axes
        self.shape = shape
        if has_id:
            # Unreachable from the committed capture (has_id is false there).
            # Driven by the data so that a capture which ever says otherwise
            # changes the fixture instead of being silently ignored.
            self.id = name

    def __getattr__(self, item: str) -> Any:
        raise AttributeError(
            "%r object has no attribute %r (spec 0.4 carries 'name')"
            % (type(self).__name__, item)
        )


class _Spec04Output:
    def __init__(self, name: str, postprocessing: List[Any]) -> None:
        self.name = name
        self.postprocessing = postprocessing

    def __getattr__(self, item: str) -> Any:
        raise AttributeError("no attribute %r on a spec-0.4 output" % item)


class _Spec04Descr:
    def __init__(self, inputs: List[Any], outputs: List[Any]) -> None:
        self.inputs = inputs
        self.outputs = outputs


class _Sample:
    """Stands in for core's Sample. ``members`` is keyed by tensor id."""

    def __init__(self, members: Dict[str, Any] = None) -> None:
        self.members = members or {}


def _descr_0_4() -> _Spec04Descr:
    cap = _captured()
    return _Spec04Descr(
        inputs=[
            # has_id is passed positionally-by-keyword and NOT defaulted: a
            # capture missing the field must be an error, not a quiet False.
            _Spec04Input(i["name"], i["axes"], i["shape"], has_id=i["has_id"])
            for i in cap["inputs"]
        ],
        outputs=[
            _Spec04Output(o["name"], list(o["postprocessing"])) for o in cap["outputs"]
        ],
    )


# --- the fixture is really spec 0.4 ------------------------------------------


def test_the_captured_shape_is_spec_0_4_and_not_0_5() -> None:
    """Guards the fixture itself: a 0.5-shaped fixture would test nothing."""
    cap = _captured()
    assert cap["format_version"].startswith("0.4"), cap["format_version"]
    assert cap["inputs"], "no inputs captured"
    for i in cap["inputs"]:
        assert i["has_id"] is False, "a 0.4 input must not expose `id`"
        assert isinstance(i["axes"], str), (
            "0.4 axes must be a STRING such as 'bcyx'; got %r" % type(i["axes"])
        )
        assert i["name"], "a 0.4 input must carry a name"


def test_the_json_matches_the_real_rdf() -> None:
    """The derived JSON must still describe the committed real RDF.

    Skipped without PyYAML, which is why it is not the only fixture check:
    ``test_the_captured_shape_is_spec_0_4_and_not_0_5`` runs unconditionally.
    """
    yaml = pytest.importorskip("yaml")
    rdf = yaml.safe_load((HERE / "testdata_spec_0_4_rdf.yaml").read_text())
    cap = _captured()
    assert str(rdf["format_version"]) == cap["format_version"]
    assert len(rdf["inputs"]) == len(cap["inputs"])
    for real, derived in zip(rdf["inputs"], cap["inputs"]):
        assert real["name"] == derived["name"]
        assert real["axes"] == derived["axes"]
        assert list(real["shape"]) == list(derived["shape"])
        assert "id" not in real, "the real RDF must not carry a 0.5-style `id`"


# --- the behaviour under test ------------------------------------------------


def test_is_cellpose_is_false_for_a_real_0_4_descriptor() -> None:
    is_cellpose = _load_fn("_is_cellpose")
    assert is_cellpose(_descr_0_4()) is False


def test_axes_are_objects_declines_the_real_0_4_descriptor() -> None:
    axes_are_objects = _load_fn("_axes_are_objects")
    assert axes_are_objects(_descr_0_4()) is False


def test_block_size_ns_declines_a_0_4_descriptor_instead_of_raising() -> None:
    block_size_ns = _load_fn("_block_size_ns")
    assert block_size_ns(_descr_0_4(), _Sample()) == {}


def test_block_size_ns_still_computes_ns_for_a_0_5_descriptor() -> None:
    """The guard must not swallow the case the function exists for.

    Without this, deleting the body and returning ``{}`` unconditionally would
    pass every other case in this file.
    """

    class _Axis:
        def __init__(self, id_: str, size: Any) -> None:
            self.id = id_
            self.type = "space"
            self.size = size

    class _Input05:
        def __init__(self, id_: str, axes: List[Any]) -> None:
            self.id = id_
            self.axes = axes

    class _Member:
        def __init__(self, sizes: Dict[str, int]) -> None:
            self.sizes = sizes

    descr = _Spec04Descr(
        inputs=[
            _Input05(
                "input0",
                [
                    _Axis("y", _FakeParameterizedSize(64, 16)),
                    _Axis("x", _FakeParameterizedSize(64, 16)),
                ],
            )
        ],
        outputs=[],
    )
    sample = _Sample({"input0": _Member({"y": 512, "x": 512})})
    block_size_ns = _load_fn("_block_size_ns")
    ns = block_size_ns(descr, sample)
    # capped at DINO_BLOCK_SIZE=384: (384-64)//16 == 20
    assert ns == {("input0", "y"): 20, ("input0", "x"): 20}, ns


# --- the discrimination control ----------------------------------------------


def test_removing_the_guard_turns_these_cases_RED() -> None:
    """Strip the guard from a copy of the shipped source: the call must raise.

    This is what makes the cases above a gate. The removal is asserted to have
    changed the text, so the control cannot pass because the substitution missed.
    """
    original = _source_of("_block_size_ns")
    guard = "    if not _axes_are_objects(descr):\n        return {}\n"
    assert guard in original, (
        "the guard is not in _block_size_ns in the shape this control removes; "
        "update the control -- it is not testing anything as written"
    )
    patched_fn = original.replace(guard, "")
    assert patched_fn != original, "the guard removal did not change the text"

    patched_script = SCRIPT.replace(original, patched_fn)
    assert patched_script != SCRIPT, "the patched function did not land in the script"

    unguarded = _load_fn("_block_size_ns", script=patched_script)
    with pytest.raises(AttributeError):
        unguarded(_descr_0_4(), _Sample())

    # and the guarded one, from the real source, does not
    assert _load_fn("_block_size_ns")(_descr_0_4(), _Sample()) == {}


# --- opt-in: drive the REALLY loaded descriptor ------------------------------


def test_against_a_really_loaded_descriptor() -> None:
    """Same assertions against an object bioimageio.spec actually built.

    **This is the one case in this suite that skips in CI, and it is the whole
    of model-runner's declared allowance of 1 in
    ``.github/app-bundle-suites.json``.** The CI image
    (``ghcr.io/aicell-lab/bioengine-worker:latest``) ships PyYAML but not
    bioimageio — measured with ``find_spec`` inside the image on 2026-12-07 —
    and neither ``requirements-test.txt`` nor ``requirements-datasets.txt``
    brings it. So this case cannot run there, and the allowance exists for it
    alone: a SECOND skip appearing in model-runner, such as a whole module
    dropping out behind a module-level importorskip, still turns the job red.

    It is not decoration. Run against ``origin/main``'s ``runtime.py`` with
    bioimageio.spec present it FAILS with the genuine
    ``AttributeError: 'InputTensorDescr' object has no attribute 'id'`` raised
    from inside ``_block_size_ns`` — so wherever it does run, it is a true
    discriminator, and it is what keeps the captured JSON honest if a future
    spec release changes what a 0.4 input exposes.
    """
    spec = pytest.importorskip("bioimageio.spec")
    yaml = pytest.importorskip("yaml")
    from bioimageio.spec import ValidationContext, build_description

    rdf = yaml.safe_load((HERE / "testdata_spec_0_4_rdf.yaml").read_text())
    with ValidationContext(root="https://hypha.aicell.io", perform_io_checks=False):
        descr = build_description(rdf, format_version="discover")
    assert type(descr).__name__ == "ModelDescr", (
        "the fixture did not build as a ModelDescr but as %s -- with pydantic "
        ">=2.14 spec's package_weights serializer fails and every 0.4 RDF "
        "becomes InvalidDescr, which is a spec bug, not bad data"
        % type(descr).__name__
    )
    assert str(descr.format_version).startswith("0.4")

    assert _load_fn("_is_cellpose")(descr) is False
    assert _load_fn("_axes_are_objects")(descr) is False
    assert _load_fn("_block_size_ns")(descr, _Sample()) == {}
