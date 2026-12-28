"""What a caller is told: errors that name the cause and the way out, and enough
in a search result to choose a model. Most callers are programs that read the text
once and act on it."""

import asyncio
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import entry  # noqa: E402

_ENTRY = entry.EntryDeployment.func_or_class


def _model(axes, minimum=None, step=None, fixed=None, name="input"):
    shape = fixed or {"min": minimum, "step": step}
    return {"inputs": [{"name": name, "axes": axes, "shape": shape}]}


_STARDIST = _model("byxc", [1, 208, 208, 1], [0, 16, 16, 0])
_UNET = _model("bcyx", [1, 1, 64, 64], [0, 0, 16, 16])


def _said(model, shape):
    return entry._input_fit_error(model, {entry.SINGLE_INPUT_KEY: np.zeros(shape)})


def test_a_wrong_order_of_axes_is_recognised():
    said = _said(_STARDIST, (1, 1, 520, 696))
    assert said.startswith(
        "Input 'input' axis 'y' is 1, which is not on the model's grid"
    )
    assert "You sent shape (1, 1, 520, 696)" in said
    assert "batch = 1, y = 208 + n*16, x = 208 + n*16, channel = 1" in said
    assert "numpy.transpose(image, (0, 2, 3, 1))" in said
    assert "Then pad y from 520 to 528, x from 696 to 704" in said
    fixed = np.pad(
        np.transpose(np.zeros((1, 1, 520, 696)), (0, 2, 3, 1)),
        ((0, 0), (0, 8), (0, 8), (0, 0)),
    )
    assert _said(_STARDIST, fixed.shape) is None, "the advice leads to a valid input"


def test_the_other_order_too():
    said = _said(_model("bcyx", [1, 3, 64, 64], [0, 0, 16, 16]), (1, 128, 128, 3))
    assert "numpy.transpose(image, (0, 3, 1, 2))" in said and "pad" not in said


def test_every_wrong_axis_is_named():
    said = _said(_UNET, (1, 1, 100, 50))
    assert said.startswith("Input 'input' axis 'y' is 100") and "96 or 112" in said
    assert "Pad y from 100 to 112, x from 50 to 64" in said
    assert "transpose" not in said


@pytest.mark.parametrize(
    "shape",
    [
        (1, 2, 128, 128),  # two channels for a model of one
        (1, 128, 128, 2),  # another order, and still the wrong number
        (1, 128, 1, 1),  # no image is left in this order
    ],
)
def test_no_order_is_suggested_when_none_fits(shape):
    said = _said(_UNET, shape)
    assert "fixed 1" in said or "grid" in said
    assert "transpose" not in said


def test_a_missing_axis_says_which_ones_are_wanted():
    said = _said(_UNET, (128, 128))
    assert "has 2 axes" in said and "batch = 1, channel = 1, y = 64 + n*16" in said


@pytest.mark.parametrize(
    "shape, named",
    [
        (
            (1, 520, 696, 3),
            ["channel axis has to be 1 long, not 3", "y from 520 to 528"],
        ),
        (
            (2, 520, 528, 3),
            ["batch axis has to be 1 long, not 2", "channel axis", "y from"],
        ),
    ],
)
def test_an_axis_that_padding_cannot_correct_is_named_too(shape, named):
    said = _said(_STARDIST, shape)
    assert all(n in said for n in named), said


def _model_0_5(channels, minimum=64, step=1):
    """Format 0.5: a channel axis has no size but a list of names."""
    size = {"min": minimum, "step": step}
    axes = [
        {"type": "batch"},
        {"type": "channel", "channel_names": channels},
        {"type": "space", "id": "y", "size": size},
        {"type": "space", "id": "x", "size": size},
    ]
    return {"inputs": [{"id": "input", "axes": axes}]}


def _missing(model, shape):
    return entry._missing_channels_error(
        model, {entry.SINGLE_INPUT_KEY: np.zeros(shape)}
    )


@pytest.mark.parametrize("shape", [(1, 1, 100, 100), (1, 4, 100, 100), (100, 100)])
def test_channels_that_were_not_sent_are_missed(shape):
    said = _missing(_model_0_5(["r", "g", "b"]), shape)
    assert said.startswith("Input 'input' has no axis with the 3 channels")
    assert "channel = 3" in said and f"You sent shape {shape}" in said


@pytest.mark.parametrize(
    "channels, shape",
    [
        (["r", "g", "b"], (1, 3, 100, 100)),
        (["r", "g", "b"], (1, 100, 100, 3)),  # core finds the order itself
        (["r", "g", "b"], (3, 100, 100)),  # and adds the batch axis
        (["gray"], (1, 3, 100, 100)),  # taken as three images
        (["gray"], (3, 100, 100)),  # the same, with no axis of length 1
    ],
)
def test_channels_that_core_can_find_are_not_refused(channels, shape):
    assert _missing(_model_0_5(channels), shape) is None


def _job(state, result):
    return {"state": state, "result": result}


@pytest.mark.parametrize(
    "state, result, error",
    [
        ("failed", {"error": "no memory"}, "no memory"),
        ("cancelled", {"error": "cancelled"}, "cancelled"),
        ("failed", None, "failed"),
        ("completed", {"error": np.zeros(1)}, None),  # an output of that name
        ("running", None, None),
    ],
)
def test_an_error_is_told_apart_from_an_output(state, result, error):
    assert entry._error_of(_job(state, result)) == error


def test_the_cause_comes_first_and_without_frames():
    from ray.exceptions import RayTaskError

    long_trace = "Traceback (most recent call last):\n" + "  File x\n" * 200
    wrapped = RayTaskError("run", long_trace, ValueError("no kernel"))
    assert str(wrapped).count("File x") > 100, "what a caller would have to read"
    assert entry._cause_of(wrapped) == "no kernel"
    assert entry._cause_of(wrapped.as_instanceof_cause()) == "no kernel"
    twice = RayTaskError("outer", long_trace, wrapped)
    assert entry._cause_of(twice) == "no kernel"
    assert entry._cause_of(ValueError("plain")) == "plain"
    assert entry._cause_of(asyncio.TimeoutError()) == "TimeoutError"


class _Package:
    source, latest_remote_modified = "/m/rdf.yaml", 1.0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass


def _service(tmp_path, rdf=None):
    """The real service with everything around it replaced: the disk of requests is
    a folder, the model is there, and the run fails as Ray reports it."""
    from ray.exceptions import RayTaskError

    inst = object.__new__(_ENTRY)
    inst._test_jobs, inst._infer_jobs, inst.learned = {}, {}, []
    inst._inference_dir = tmp_path
    inst.model_cache = types.SimpleNamespace(get_model_package=inst_package)
    trace = "Traceback (most recent call last):\n" + "  File x\n" * 200
    failure = RayTaskError("run", trace, RuntimeError("no kernel"))

    async def fails(*_, **__):
        raise failure

    async def nothing(*_, **__):
        return None

    async def note(model_id, rdf_path, remote_modified, error):
        inst.learned.append(error)

    async def read(model_id):
        return rdf, None

    inst._dispatch_predict = inst._execute_test = fails
    inst._localize_files = inst._persist_infer_job = nothing
    inst._resign_result_urls_if_stale = inst._unservable_environment_error = nothing
    inst._note_unservable_environment, inst._read_rdf_for_preflight = note, read
    inst._read_published_report = nothing
    return inst


async def inst_package(**_):
    return _Package()


def _infer_args(shape):
    names = "weights_format default_blocksize_parameter preprocessing postprocessing"
    return dict.fromkeys(names.split()) | {
        "model_id": "a-model",
        "inputs": np.zeros(shape, "float32"),
        "sample_id": "s",
        "cache": "check",
        "return_download_url": False,
    }


def test_a_failed_inference_says_the_cause_and_learns_from_the_whole_text(tmp_path):
    inst = _service(tmp_path)

    async def go():
        id_ = await inst.infer(**_infer_args((1, 1, 64, 64)))
        await asyncio.wait_for(inst._infer_jobs[id_]["_task"], 10)
        return await inst.get_infer_status(id_)

    answer = asyncio.run(go())
    assert answer["state"] == "failed" and answer["error"] == "no kernel"
    assert answer["result"] == {"error": "no kernel"}
    [text] = inst.learned  # a missing package is often named only in the trace
    assert text.count("File x") > 100


def test_a_failed_test_says_the_cause(tmp_path):
    inst = _service(tmp_path)

    async def go():
        id_ = await inst.test(
            model_id="a-model", stage=False, custom_environment=False, cache="skip"
        )
        await asyncio.wait_for(inst._test_jobs[id_]["_task"], 10)
        return await inst.get_test_status(id_)

    answer = asyncio.run(go())
    assert answer["state"] == "failed" and answer["error"] == "no kernel"
    assert answer["result"] == {"error": "no kernel"}


@pytest.mark.parametrize("cellpose", [True, False])
@pytest.mark.parametrize("blocks", [None, 2])
def test_missing_channels_are_refused_before_the_queue(tmp_path, cellpose, blocks):
    model = _model_0_5(["r", "g", "b"])
    steps = [{"id": "cellpose_flow_dynamics"}] if cellpose else []
    model["outputs"] = [{"id": "labels", "axes": _YX, "postprocessing": steps}]
    inst = _service(tmp_path, model)
    args = _infer_args((1, 1, 70, 70)) | {"default_blocksize_parameter": blocks}
    with pytest.raises(ValueError, match="no axis with the 3 channels"):
        asyncio.run(inst.infer(**args))
    assert inst._infer_jobs == {}


def _with_jobs():
    inst = object.__new__(_ENTRY)
    inst._test_jobs, inst._infer_jobs = {}, {}
    return inst


@pytest.mark.parametrize(
    "ask, id_, says",
    [
        (
            "get_infer_status",
            "tj-1",
            r"id of a test. Use get_test_status\(test_run_id='tj-1'",
        ),
        (
            "get_test_status",
            "ij-1",
            r"id of an inference. Use get_infer_status\(request_id='ij-1'",
        ),
        ("get_infer_status", "ij-1", "Unknown request_id"),
        ("get_test_status", "tj-1", "Unknown test_run_id"),
        ("cancel_request", "ij-1", "kept for 60 minutes"),
    ],
)
def test_an_id_of_the_other_kind_names_the_right_method(ask, id_, says):
    with pytest.raises(KeyError, match=says):
        asyncio.run(getattr(_ENTRY, ask)(_with_jobs(), id_))


def _outputs(*outputs):
    return {"outputs": list(outputs)}


_YX = [{"type": "batch"}, {"type": "space", "id": "y"}, {"type": "space", "id": "x"}]


@pytest.mark.parametrize(
    "manifest, kind",
    [
        (_outputs({"id": "labels", "axes": _YX}), "labels"),
        (_outputs({"name": "masks", "axes": "byx"}), "labels"),
        (_outputs({"name": "masks", "axes": "bcyx"}), "unknown"),
        (_outputs({"id": "instance_labels", "axes": _YX}), "labels"),
        (
            _outputs(
                {
                    "id": "o",
                    "axes": _YX,
                    "postprocessing": [{"id": "cellpose_flow_dynamics"}],
                }
            ),
            "labels",
        ),
        (_outputs({"name": "o", "axes": "bcyx", "data_type": "float32"}), "maps"),
        (
            _outputs({"id": "o", "axes": _YX, "postprocessing": [{"id": "sigmoid"}]}),
            "maps",
        ),
        (_outputs({"name": "o", "axes": "xyz", "data_type": "int32"}), "unknown"),
        (
            _outputs({"name": "features", "axes": "bc", "data_type": "float32"}),
            "unknown",
        ),
        (
            _outputs({"id": "embeddings", "axes": _YX}, {"id": "masks", "axes": _YX}),
            "unknown",
        ),
        ({}, "unknown"),
    ],
)
def test_what_a_model_returns(manifest, kind):
    assert entry._kind_of_output(manifest) == kind


def test_a_search_returns_as_many_as_asked_and_tells_them_apart():
    """Failed models are left out before the limit counts."""
    names = [f"m{i}" for i in range(6)]

    class _Artifacts:
        async def list(self, parent_id, limit, **kw):
            if parent_id == _ENTRY._TEST_REPORTS_COLLECTION:
                good = ("m3", "m4", "m5")
                return [
                    {
                        "alias": f"test-report-{n}",
                        "manifest": {"score": 5 if n in good else 0},
                    }
                    for n in names
                ]
            manifest = {"description": "same", "tags": ["nuclei"], **_outputs()}
            return [
                {"alias": n, "manifest": {**manifest, "name": n.upper()}} for n in names
            ][:limit]

    inst = object.__new__(_ENTRY)
    inst.artifact_manager = _Artifacts()

    async def headroom():
        return {"free_bytes": None, "unknown_nodes": True}

    inst._worker_gpu_headroom = headroom
    found = asyncio.run(inst.search_models(keywords=None, limit=2, ignore_checks=False))
    assert [m["model_id"] for m in found] == ["m3", "m4"]
    assert found[0]["name"] == "M3" and found[0]["tags"] == ["nuclei"]
    assert found[0]["output"] == "unknown" and found[0]["description"] == "same"
