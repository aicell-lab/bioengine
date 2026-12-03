"""#1074 — a model that cannot RETURN the result is refused before the GPU is spent.

MEASURED on a throwaway model-runner 2.11.15 (never production): `territorial-cricket`
(0.5.3, `input0 y=256 x=256`, `output0 y=256 x=256`) given (1,1,768,1024) returned
(1,1,256,256) — 8.3% of the image — with `state=completed`. The replica log shows the
full tiling ran:

    [predict:child] predict sample with territorial-cricket: 100%|██| 12/12 [00:00, 28.54block/s]

768/256 = 3 and 1024/256 = 4, so all 12 tiles were predicted. The loss is afterwards:
bioimageio.core sizes the output canvas from the DECLARED output extent, so 11 of the 12
predicted blocks are written into a canvas that cannot hold them. That part is #1131, and
it is not fixable from here.

What IS fixable from here is not spending the GPU at all. Hence this check.

IT IS A DIFFERENT QUESTION FROM #1103, and the distinction is the whole point: #1103 asks
"does the input fit the model's declared INPUT grid". A 768x1024 input to a 256-grid model
fits perfectly and passes that check. This asks "can the declared OUTPUT represent what
comes back", which only the output axes can answer.

THE DERIVED-OUTPUT CASES ARE NOT PADDING. Most segmentation models declare an output that
TRACKS the input — 0.4 `shape: {reference_tensor, scale, offset}`, 0.5 a parameterized size
or an axis reference. Those grow with the input and must never be refused. Reporting one of
them as "fixed" would reject the common case, which is far worse than the silent crop this
replaces.
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, List

import numpy as np
import pytest

import entry


def _check():
    """The helper under test, or a clean failure saying it is absent.

    A bare attribute access raises AttributeError on a tree without the fix, which
    reports as an ERROR rather than a failed assertion — so the RED demonstration
    would go red for the wrong reason.
    """
    fn = getattr(entry, "_unrepresentable_output_error", None)
    assert fn is not None, (
        "entry._unrepresentable_output_error is absent: model-runner still accepts an "
        "input whose result it can only return a single tile of (#1074)"
    )
    return fn


def _space(aid: str, size: Any) -> Dict[str, Any]:
    return {"type": "space", "id": aid, "size": size}


def _rdf_05(
    in_axes: List[Dict[str, Any]], out_axes: List[Dict[str, Any]]
) -> Dict[str, Any]:
    return {
        "inputs": [{"id": "input0", "axes": in_axes}],
        "outputs": [{"id": "output0", "axes": out_axes}],
    }


# territorial-cricket's real shape: fixed 256 in AND out.
_FIXED_256 = _rdf_05(
    [
        {"type": "batch", "id": "b"},
        {"type": "channel", "id": "c"},
        _space("y", 256),
        _space("x", 256),
    ],
    [
        {"type": "batch", "id": "b"},
        {"type": "channel", "id": "c"},
        _space("y", 256),
        _space("x", 256),
    ],
)


# --------------------------------------------------------------------------
# The reported case. RED today.
# --------------------------------------------------------------------------


def test_the_reported_crop_is_refused_before_queueing() -> None:
    err = _check()(_FIXED_256, {"input0": np.zeros((1, 1, 768, 1024))})
    assert err is not None, "a 768x1024 input to a fixed-256 OUTPUT cannot be returned"
    assert "256" in err and "768" in err, err


def test_the_message_says_what_to_do_instead() -> None:
    err = _check()(_FIXED_256, {"input0": np.zeros((1, 1, 768, 1024))})
    # Naming the cap is not enough; the caller needs the remedy.
    assert "tiles" in err.lower(), err
    assert "output0" in err, err


def test_the_other_axis_is_caught_too() -> None:
    """y fits, x does not. Checking only the first spatial axis would pass this."""
    err = _check()(_FIXED_256, {"input0": np.zeros((1, 1, 256, 1024))})
    # The message renders the axis unquoted ("fixed x=256"), so assert on that
    # form rather than on a repr that never appears.
    assert err is not None, "x=1024 exceeds the fixed output x=256"
    assert "x=256" in err and "1024" in err, err


# --------------------------------------------------------------------------
# Must NOT refuse. A false refusal rejects work that works.
# --------------------------------------------------------------------------


def test_an_exactly_sized_input_is_accepted() -> None:
    assert _check()(_FIXED_256, {"input0": np.zeros((1, 1, 256, 256))}) is None


def test_a_smaller_input_is_accepted() -> None:
    assert _check()(_FIXED_256, {"input0": np.zeros((1, 1, 128, 128))}) is None


def test_a_parameterized_output_grows_with_the_input_and_is_accepted() -> None:
    rdf = _rdf_05(
        [
            {"type": "batch", "id": "b"},
            _space("y", {"min": 64, "step": 16}),
            _space("x", {"min": 64, "step": 16}),
        ],
        [
            {"type": "batch", "id": "b"},
            _space("y", {"min": 64, "step": 16}),
            _space("x", {"min": 64, "step": 16}),
        ],
    )
    assert _check()(rdf, {"input0": np.zeros((1, 768, 1024))}) is None


def test_a_0_4_derived_output_is_accepted() -> None:
    """`shape: {reference_tensor, scale, offset}` TRACKS the input. This is how most
    0.4 segmentation models declare their output, so refusing it would break them."""
    rdf = {
        "inputs": [
            {
                "name": "input0",
                "axes": "bcyx",
                "shape": {"min": [1, 1, 64, 64], "step": [0, 0, 16, 16]},
            }
        ],
        "outputs": [
            {
                "name": "output0",
                "axes": "bcyx",
                "shape": {
                    "reference_tensor": "input0",
                    "scale": [1, 1, 1, 1],
                    "offset": [0, 0, 0, 0],
                },
            }
        ],
    }
    assert _check()(rdf, {"input0": np.zeros((1, 1, 768, 1024))}) is None


def test_a_0_5_output_axis_referencing_another_tensor_is_accepted() -> None:
    rdf = _rdf_05(
        [{"type": "batch", "id": "b"}, _space("y", 256), _space("x", 256)],
        [
            {"type": "batch", "id": "b"},
            _space("y", {"axis_id": "y", "tensor_id": "input0"}),
            _space("x", {"axis_id": "x", "tensor_id": "input0"}),
        ],
    )
    assert _check()(rdf, {"input0": np.zeros((1, 768, 1024))}) is None


def test_a_0_4_fixed_output_smaller_than_the_input_is_refused() -> None:
    rdf = {
        "inputs": [{"name": "input0", "axes": "bcyx", "shape": [1, 1, 256, 256]}],
        "outputs": [{"name": "output0", "axes": "bcyx", "shape": [1, 1, 256, 256]}],
    }
    err = _check()(rdf, {"input0": np.zeros((1, 1, 512, 512))})
    assert err is not None and "256" in err, err


# --------------------------------------------------------------------------
# Fail open.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rdf, why",
    [
        ({"inputs": [{"id": "i", "axes": []}]}, "no outputs key"),
        ({"outputs": [{"id": "o", "axes": []}]}, "no inputs key"),
        ({"inputs": [], "outputs": []}, "both empty"),
        ({"inputs": "x", "outputs": "y"}, "neither is a list"),
        (
            _rdf_05(
                [{"type": "space", "id": "y", "size": 256}],
                [{"type": "space", "id": "y", "size": 256}],
            ),
            "axis count disagrees with the array",
        ),
    ],
)
def test_an_unreadable_declaration_queues_rather_than_refuses(rdf, why) -> None:
    got = _check()(rdf, {"input0": np.zeros((1, 1, 999, 999))})
    assert got is None, f"must fail open for {why}, got: {got}"


def test_a_multi_input_model_is_left_alone() -> None:
    """Two inputs: this cannot say which array maps to which declared tensor, so it
    must not guess. #1103's per-key matching is a separate concern."""
    rdf = {
        "inputs": [
            {"id": "raw", "axes": [_space("y", 256)]},
            {"id": "mask", "axes": [_space("y", 256)]},
        ],
        "outputs": [{"id": "out", "axes": [_space("y", 256)]}],
    }
    assert _check()(rdf, {"raw": np.zeros((999,)), "mask": np.zeros((999,))}) is None


# --------------------------------------------------------------------------
# Wiring.
# --------------------------------------------------------------------------


def _infer_source() -> str:
    obj = entry.EntryDeployment
    cls = getattr(obj, "func_or_class", obj)
    return inspect.getsource(cls.infer)


def _preflight_source() -> str:
    """Source of the pre-check RDF read, WHEREVER it currently lives.

    The read was inline in ``infer`` and now sits behind
    ``_read_rdf_for_preflight`` (#1074 — a skipped check has to be REPORTABLE,
    and the retry plus the record are untestable while they are buried in a
    method that needs storage and a queue to call).

    The invariants below are about the READ, not about which function holds it.
    Asserting on ``infer``'s head alone goes red on a pure relocation and — worse
    — green on a bound that was deleted after being moved. So this returns
    ``infer``'s head, plus the helper's source when ``infer`` delegates to it.
    """
    obj = entry.EntryDeployment
    cls = getattr(obj, "func_or_class", obj)
    head = inspect.getsource(cls.infer).split("self._new_infer_job(")[0]
    helper = getattr(cls, "_read_rdf_for_preflight", None)
    if helper is not None and "_read_rdf_for_preflight" in head:
        head += inspect.getsource(helper)
    return head


def test_the_check_runs_before_the_job_is_queued() -> None:
    src = _infer_source()
    assert "_unrepresentable_output_error" in src, "infer does not pre-check the output"
    assert src.index("_unrepresentable_output_error(") < src.index(
        "self._new_infer_job("
    ), "the check must precede _new_infer_job, or the GPU is spent before the refusal"


def test_an_unreachable_rdf_does_not_fail_the_submit() -> None:
    head = _preflight_source()
    assert "get_model_rdf" in head
    assert "except Exception" in head, "the RDF fetch must be guarded"
    assert (
        "model_rdf = None" in head
    ), "a failed fetch must disable the check, not raise"


# --------------------------------------------------------------------------
# Round-1 review: the predicate refused models fed EXACTLY what they declare.
# The reviewer fed all 182 single-input models on bioimage.io their own declared
# minimum; 8 were refused. These are those shapes. Each must be ACCEPTED: the
# input fits whole, core never blocks it, and the model answers in its declared
# output shape with nothing discarded.
# --------------------------------------------------------------------------


def test_ambitious_sloth_fed_its_own_declared_input_is_accepted() -> None:
    """HyLFM-Net-stat: fixed 1235x1425 in, fixed 244x284 out. Fits whole."""
    rdf = _rdf_05(
        [{"type": "batch", "id": "b"}, _space("y", 1235), _space("x", 1425)],
        [{"type": "batch", "id": "b"}, _space("y", 244), _space("x", 284)],
    )
    assert _check()(rdf, {"input0": np.zeros((1, 1235, 1425))}) is None


def test_witty_whale_fed_its_own_declared_input_is_accepted() -> None:
    """detectron2 leaf segmentation: fixed 800x1067 in, 28x28 mask out."""
    rdf = _rdf_05(
        [{"type": "batch", "id": "b"}, _space("y", 800), _space("x", 1067)],
        [{"type": "batch", "id": "b"}, _space("y", 28), _space("x", 28)],
    )
    assert _check()(rdf, {"input0": np.zeros((1, 800, 1067))}) is None


def test_a_micro_sam_shape_is_accepted() -> None:
    """A PARAMETERIZED input beside a fixed 64x64 'embeddings' output. Core does
    not block a parameterized input on this path, so the small fixed output is
    legitimate and must not be read as a crop."""
    rdf = {
        "inputs": [
            {
                "id": "input0",
                "axes": [
                    {"type": "batch", "id": "b"},
                    _space("y", {"min": 520, "step": 1}),
                    _space("x", {"min": 704, "step": 1}),
                ],
            }
        ],
        "outputs": [
            {
                "id": "embeddings",
                "axes": [
                    {"type": "batch", "id": "b"},
                    _space("y", 64),
                    _space("x", 64),
                ],
            }
        ],
    }
    assert _check()(rdf, {"input0": np.zeros((1, 520, 704))}) is None


def test_a_valid_convolution_unet_is_accepted() -> None:
    """Fixed 572 in, fixed 388 out — the classic valid-padding U-Net. Fed its own
    input it returns 388 by design, and that is not a crop."""
    rdf = _rdf_05(
        [{"type": "batch", "id": "b"}, _space("y", 572), _space("x", 572)],
        [{"type": "batch", "id": "b"}, _space("y", 388), _space("x", 388)],
    )
    assert _check()(rdf, {"input0": np.zeros((1, 572, 572))}) is None


def test_a_0_4_valid_convolution_unet_is_accepted() -> None:
    rdf = {
        "inputs": [{"name": "input0", "axes": "bcyx", "shape": [1, 1, 572, 572]}],
        "outputs": [{"name": "output0", "axes": "bcyx", "shape": [1, 1, 388, 388]}],
    }
    assert _check()(rdf, {"input0": np.zeros((1, 1, 572, 572))}) is None


def test_a_downscaling_output_is_accepted() -> None:
    """A 0.5 output at half the input's resolution: 512 in, 256 out, fed 512."""
    rdf = _rdf_05(
        [{"type": "batch", "id": "b"}, _space("y", 512), _space("x", 512)],
        [{"type": "batch", "id": "b"}, _space("y", 256), _space("x", 256)],
    )
    assert _check()(rdf, {"input0": np.zeros((1, 512, 512))}) is None


def test_the_remedy_names_the_models_own_input_size_not_the_output_size() -> None:
    """Round-1 review: the old message said 'submit tiles of at most <output>'.
    A fixed-input model then REJECTS that size through _fixed_extent_too_small,
    so following the advice made such models unreachable by every input."""
    err = _check()(_FIXED_256, {"input0": np.zeros((1, 1, 768, 1024))})
    assert err is not None
    assert "at most" not in err, err
    assert "256" in err, err


def test_the_preflight_rdf_read_is_bounded() -> None:
    """Round-1 review, both rows: this read goes through _get_url_with_retry on
    EVERY submit, so a slow Hypha adds its whole retry budget to every call —
    including cache='reuse', which promises no freshness round-trip.

    Bounded rather than cached on purpose: a cache would have to decide when a
    newly published version invalidates it, and getting that wrong makes the
    check answer about the wrong model. The bound cannot be wrong, because the
    check is an optimisation over failing later — abandoning it costs only the
    early refusal.
    """
    head = _preflight_source()
    assert "asyncio.wait_for(" in head, "the pre-check RDF read is unbounded"
    assert "_PREFLIGHT_RDF_TIMEOUT_S" in head, head[-300:]
    assert entry._PREFLIGHT_RDF_TIMEOUT_S <= 10, "a submit must not wait this long"
