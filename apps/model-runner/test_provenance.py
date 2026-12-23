"""What ``get_infer_status`` records about how a result was produced.

The model's own identity is covered in ``test_model_version.py``. This file
covers the rest: software, the weights format that ran, the inputs, and the
settings the caller changed.
"""

import ast
import asyncio
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import entry  # noqa: E402
import runtime  # noqa: E402

_ENTRY_CLS = entry.EntryDeployment.func_or_class


# --- the weights format that ran ---------------------------------------------


def _child_function(name):
    """A function of the shipped child script. The script itself cannot be
    imported here: it needs bioimageio."""
    for node in ast.parse(runtime._WARM_CHILD_SCRIPT).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            space = {}
            exec(ast.get_source_segment(runtime._WARM_CHILD_SCRIPT, node), space)
            return space[name]
    raise AssertionError(f"{name} is not in the child script")


def _format_run(adapter_class, shipped, requested=None):
    adapter = type(adapter_class, (), {})()
    weights = types.SimpleNamespace(**{wf: object() for wf in shipped})
    return _child_function("_weights_format_run")(adapter, weights, requested)


@pytest.mark.parametrize(
    "adapter, expected",
    [
        ("PytorchModelAdapter", "pytorch_state_dict"),
        ("TorchscriptModelAdapter", "torchscript"),
        ("ONNXModelAdapter", "onnx"),
    ],
)
def test_the_format_is_read_off_the_adapter_that_was_built(adapter, expected):
    """Core falls back silently, so the first format shipped is not the answer."""
    shipped = ["pytorch_state_dict", "torchscript", "onnx"]
    assert _format_run(adapter, shipped) == (expected, None)


def test_the_shared_keras_adapter_is_resolved_by_what_the_model_ships():
    run = _format_run("KerasModelAdapter", ["onnx", "keras_hdf5"])
    assert run == ("keras_hdf5", None)
    bundle = "tensorflow_saved_model_bundle"
    assert _format_run("KerasModelAdapter", [bundle, "onnx"]) == (bundle, None)


def test_the_shared_keras_adapter_is_resolved_by_an_explicit_request():
    shipped = ["tensorflow_saved_model_bundle", "keras_hdf5"]
    run = _format_run("KerasModelAdapter", shipped, requested="keras_hdf5")
    assert run == ("keras_hdf5", None)


def test_an_ambiguous_or_unknown_adapter_is_none_with_a_reason():
    shipped = ["tensorflow_saved_model_bundle", "keras_hdf5"]
    run, reason = _format_run("KerasModelAdapter", shipped)
    assert run is None and "keras_hdf5" in reason
    run, reason = _format_run("NewModelAdapter", ["onnx"])
    assert run is None and "NewModelAdapter" in reason


def _job_with_format():
    return {
        "provenance": {
            "weights_format": {"requested": None, "run": None, "reason": "not yet"}
        }
    }


def test_the_format_reaches_the_job_and_clears_the_reason():
    job = _job_with_format()
    entry._note_weights_format_run(
        job, {"weights_format_run": "onnx", "weights_format_reason": None}
    )
    assert job["provenance"]["weights_format"] == {"requested": None, "run": "onnx"}


@pytest.mark.parametrize("state", [None, {}, {"runtime_completed_at": 1.0}])
def test_a_missing_report_leaves_the_reason_in_place(state):
    job = _job_with_format()
    entry._note_weights_format_run(job, state)
    assert job["provenance"]["weights_format"]["reason"] == "not yet"


def test_a_job_saved_before_the_record_existed_is_left_alone():
    job = {"provenance": None}
    entry._note_weights_format_run(job, {"weights_format_run": "onnx"})
    assert job == {"provenance": None}


def test_a_run_adopted_after_a_replica_replacement_still_reports_its_format(tmp_path):
    inst = object.__new__(_ENTRY_CLS)
    inst._inference_dir = tmp_path
    job = _ENTRY_CLS._blank_infer_job(inst, "ij-a", "m", False)
    job.update(state="running", **_job_with_format())
    output = tmp_path / "ij-a" / "output"
    output.mkdir(parents=True)
    np.save(output / "o.npy", np.zeros(1))
    (tmp_path / "ij-a" / "state.json").write_text(
        json.dumps({"runtime_completed_at": 1.0, "weights_format_run": "onnx"})
    )
    _ENTRY_CLS._adopt_unfinished_infer_job(inst, job, tmp_path / "ij-a")
    assert job["state"] == "completed"
    assert job["provenance"]["weights_format"]["run"] == "onnx"


# --- the inputs --------------------------------------------------------------


def _callers_hash(x):
    """The recipe the served docstring gives a caller."""
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


_BASE = np.arange(4 * 6 * 5, dtype=np.uint16).reshape(4, 6, 5)


@pytest.mark.parametrize(
    "array",
    [
        _BASE,
        _BASE[:, ::2],
        np.asfortranarray(_BASE),
        _BASE.transpose(2, 0, 1),
        _BASE.astype(">u2"),
        _BASE.astype(">u2").T,
        np.zeros((0, 3), np.float32),
        np.float32(1.5).reshape(()),
        _BASE > 7,
    ],
    ids="plain strided fortran transposed big-endian be-t empty 0-d bool".split(),
)
def test_the_hash_is_the_one_a_caller_can_compute(array):
    assert entry._array_sha256(array) == _callers_hash(array)


def test_a_large_non_contiguous_array_is_hashed_across_several_buffers():
    big = np.arange(20_000_000, dtype=np.float64).reshape(4000, 5000).T
    for array in (big, big[None, None], big[:, None]):
        assert entry._array_sha256(array) == _callers_hash(array)


def test_changing_one_pixel_changes_the_hash():
    other = _BASE.copy()
    other[0, 0, 0] += 1
    assert entry._array_sha256(other) != entry._array_sha256(_BASE)


def test_the_inputs_are_named_as_the_caller_named_them():
    (single,) = entry._inputs_record({entry.SINGLE_INPUT_KEY: _BASE})
    assert single == {
        "name": None,
        "shape": [4, 6, 5],
        "dtype": "uint16",
        "sha256": _callers_hash(_BASE),
    }
    named = entry._inputs_record({"raw": _BASE, "mask": _BASE > 3})
    assert [r["name"] for r in named] == ["raw", "mask"]


def test_an_input_that_cannot_be_hashed_says_why_and_does_not_raise():
    (record,) = entry._inputs_record({"raw": np.array([{}, []], dtype=object)})
    assert record["sha256"] is None and record["reason"]


# --- settings and software ---------------------------------------------------


def test_only_changed_settings_are_recorded():
    assert entry._settings_record(preprocessing=None, postprocessing={}) == {}
    assert entry._settings_record(
        preprocessing={"scale_range": {"min_percentile": 1.0}},
        postprocessing={"cellpose_flow_dynamics": None},
        default_blocksize_parameter=0,
    ) == {
        "preprocessing": {"scale_range": {"min_percentile": 1.0}},
        "postprocessing": {"cellpose_flow_dynamics": None},
        "default_blocksize_parameter": 0,
    }


@pytest.mark.parametrize("bad", [np.float32(1.0), float("nan")])
def test_a_setting_json_cannot_hold_costs_only_itself(bad):
    record = entry._settings_record(
        preprocessing={"op": {"k": bad}}, default_blocksize_parameter=3
    )
    json.dumps(record, allow_nan=False)
    assert record["preprocessing"] is None and record["reasons"]["preprocessing"]
    assert record["default_blocksize_parameter"] == 3


def test_software_names_the_environment_the_model_ran_in(monkeypatch):
    monkeypatch.setenv("HYPHA_ARTIFACT_VERSION", "9.9.9")
    default = entry._software_record(None)
    cellpose3 = entry._software_record("cellpose3")
    assert default["model_runner"] == "9.9.9"
    assert default["bioengine"] == entry.__version__
    assert default["environment"]["name"] == "default"
    assert cellpose3["environment"]["name"] == "cellpose3"
    digest = cellpose3["environment"]["requirements_sha256"]
    assert digest != default["environment"]["requirements_sha256"]
    here = Path(entry.__file__).parent / "requirements-cellpose3.txt"
    folder = runtime._alt_venv_dirname("cellpose3", here.read_bytes())
    assert folder == f"cellpose3-{digest[:12]}", "the record names the venv used"


def test_an_unreadable_requirements_file_is_none_with_a_reason():
    environment = entry._software_record("no-such-env")["environment"]
    assert environment["requirements_sha256"] is None and environment["reason"]


# --- infer(), end to end up to the dispatch ----------------------------------


class _InferSelf:
    """Just enough of the entry for ``infer()`` to stage and queue a job."""

    def __init__(self, tmp_path):
        self._inference_dir = tmp_path
        self._infer_jobs = {}
        self.persisted = []

    def __getattr__(self, name):
        attribute = getattr(_ENTRY_CLS, name)
        return attribute.__get__(self) if callable(attribute) else attribute

    async def _read_rdf_for_preflight(self, model_id, **kw):
        return None, None

    async def _unservable_environment_error(self, model_id, rdf):
        return None

    async def _persist_infer_job(self, job):
        self.persisted.append(json.dumps(job["provenance"], allow_nan=False))

    async def _execute_infer(self, **kw):
        self.executed = kw


def _infer(me, **kw):
    args = dict(
        weights_format=None,
        model_version=None,
        default_blocksize_parameter=None,
        sample_id="sample",
        cache="check",
        preprocessing=None,
        postprocessing=None,
        return_download_url=False,
    )
    args.update(kw)
    return _ENTRY_CLS.infer(me, **args)


def test_infer_records_everything_but_the_data_and_who_asked(tmp_path):
    me = _InferSelf(tmp_path)

    async def go():
        request_id = await _infer(
            me,
            model_id="affable-shark",
            inputs=_BASE,
            weights_format="onnx",
            sample_id="patient-7",
            postprocessing={"op": {"k": 2}},
        )
        await asyncio.sleep(0)
        return request_id

    job = me._infer_jobs[asyncio.run(go())]
    record = job["provenance"]
    assert sorted(record) == "inputs model settings software weights_format".split()
    assert record["inputs"][0]["sha256"] == _callers_hash(_BASE)
    assert record["weights_format"]["requested"] == "onnx"
    assert record["settings"] == {"postprocessing": {"op": {"k": 2}}}
    assert "patient-7" not in json.dumps(record)


def test_the_event_loop_keeps_running_while_an_input_is_hashed(tmp_path, monkeypatch):
    """The guard for hashing on the event loop: another caller's poll is served
    by the same loop, so it must tick while the hash is being computed."""
    import threading

    started, release = threading.Event(), threading.Event()
    loop_ran = []

    def slow_hash(array):
        started.set()
        # Not an assert here: an input that cannot be hashed is recorded, not
        # raised, so the failure would be swallowed.
        loop_ran.append(release.wait(5))
        return "x"

    monkeypatch.setattr(entry, "_array_sha256", slow_hash)

    async def go():
        call = asyncio.ensure_future(
            _infer(_InferSelf(tmp_path), model_id="affable-shark", inputs=_BASE)
        )
        while not started.is_set():
            await asyncio.sleep(0.001)
        release.set()
        await call

    asyncio.run(go())
    assert loop_ran == [True], "the event loop stood still during the hash"


# --- from the inference child to the job -------------------------------------

_FAKE_CHILD = """
import json, os, sys, pathlib
resp = os.fdopen(int(sys.argv[3]), "w")
def say(o):
    resp.write(json.dumps(o) + chr(10)); resp.flush()
say({"status": "ready", "weights_format_run": "onnx", "weights_format_reason": None})
for line in sys.stdin:
    out = pathlib.Path(json.loads(line)["output_dir"])
    out.mkdir(exist_ok=True)
    (out / "o.npy").write_bytes(b"")
    say({"status": "ok"})
"""


def test_a_loaded_and_a_reused_child_both_report_their_format(tmp_path, monkeypatch):
    """The real spawn, send and state-file code around a stand-in child."""
    cls = runtime.RuntimeDeployment.func_or_class
    monkeypatch.setattr(runtime, "_WARM_CHILD_SCRIPT", _FAKE_CHILD)
    monkeypatch.setattr(cls, "_interpreter", lambda self, env: sys.executable)
    monkeypatch.setattr(cls, "_inference_child_env", lambda self, env: None)
    monkeypatch.setattr(cls, "_get_memory_usage", lambda self: (0, 0))
    monkeypatch.setattr(cls, "_inference_dir", lambda self: tmp_path)
    inst = object.__new__(cls)
    inst._warm = None
    rdf = tmp_path / "rdf.yaml"
    rdf.write_text("")

    async def go():
        inst._gpu_lock = asyncio.Lock()
        pids = []
        for request_id in ("ij-1", "ij-2"):
            (tmp_path / request_id / "input").mkdir(parents=True)
            await cls.predict_from_disk(inst, request_id, str(rdf))
            pids.append(inst._warm["proc"].pid)
        return pids

    try:
        first, second = asyncio.run(go())
    finally:
        cls._evict_warm(inst)
    assert first == second, "the second call must reuse the child"
    for request_id in ("ij-1", "ij-2"):
        state = json.loads((tmp_path / request_id / "state.json").read_text())
        assert state["weights_format_run"] == "onnx"
        assert "runtime_completed_at" in state


class _Package:
    def __init__(self, root):
        self.package_path = str(root)
        self.source = str(root / "rdf.yaml")
        self.latest_remote_modified = 1.0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _ExecuteSelf(_InferSelf):
    _execute_infer = _ENTRY_CLS._execute_infer

    def __init__(self, tmp_path, fail=False):
        super().__init__(tmp_path)
        self.fail = fail
        root = tmp_path / "package"
        root.mkdir()
        (root / "rdf.yaml").write_text("version: 0.2.0\nweights: {}\n")
        self.model_cache = types.SimpleNamespace(get_model_package=self._package)
        self.root = root

    async def _package(self, **kw):
        return _Package(self.root)

    async def _localize_hf_weights(self, package, model_id):
        return None

    async def _note_unservable_environment(self, *args):
        return None

    async def _dispatch_predict(self, request_id, **kw):
        if self.fail:
            raise RuntimeError("no luck")
        (self._inference_dir / request_id / "state.json").write_text(
            json.dumps({"weights_format_run": "torchscript"})
        )


def _run_to_the_end(me):
    async def go():
        request_id = await _infer(me, model_id="affable-shark", inputs=_BASE)
        await me._infer_jobs[request_id]["_task"]
        return me._infer_jobs[request_id]

    return asyncio.run(go())


def test_a_finished_run_saves_the_format_that_ran(tmp_path):
    me = _ExecuteSelf(tmp_path)
    job = _run_to_the_end(me)
    assert job["state"] == "completed"
    expected = {"requested": None, "run": "torchscript"}
    assert job["provenance"]["weights_format"] == expected
    assert job["provenance"]["model"]["rdf_version"] == "0.2.0"
    assert json.loads(me.persisted[-1]) == job["provenance"], "saved, not just held"


def test_a_failed_run_keeps_its_record_and_says_no_format_was_reported(tmp_path):
    job = _run_to_the_end(_ExecuteSelf(tmp_path, fail=True))
    assert job["state"] == "failed"
    assert job["provenance"]["inputs"][0]["sha256"] == _callers_hash(_BASE)
    assert job["provenance"]["weights_format"]["run"] is None
    assert job["provenance"]["weights_format"]["reason"]
