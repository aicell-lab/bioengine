"""A replica on a GPU that no longer works must stop taking requests.

Measured on a production cluster on 2026-12-18: 183 inference calls failed with
"CUDA out of memory" while loading the model, and every one that named its
replica named the same one of three. Its GPU was nearly empty and later found
broken. The replica had passed its start-up check, so it stayed in service and
failed every call it was given for at least five hours.
"""

from __future__ import annotations

import asyncio
import collections
import io
import json
import os
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

import runtime

_CLS = runtime.RuntimeDeployment.func_or_class
_REAL_ERROR = "return t.to(\n    | RuntimeError: CUDA error: out of memory\n"


def _replica(has_gpu=True):
    r = object.__new__(_CLS)
    r._bioengine_has_gpu, r._gpu_unusable, r._warm = has_gpu, None, None
    return r


def _probe(monkeypatch, *codes):
    """Make the probe process exit with each of ``codes`` in turn; count runs."""
    runs, left = [], list(codes)

    monkeypatch.setattr(runtime, "why_rights_stay", lambda: None)

    def run(cmd, **kw):
        assert cmd[-2:] == ["-c", runtime._GPU_PROBE_SCRIPT]
        assert cmd[3] == str(runtime._STARTER), "with the rights of a model"
        runs.append(cmd)
        code = left.pop(0)
        if isinstance(code, Exception):
            raise code
        return subprocess.CompletedProcess(cmd, code, "cuCtxCreate failed: 2\n", "")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(runtime.time, "sleep", lambda s: None)
    return runs


def _dead_child(r, monkeypatch, text, reply=""):
    """A resident child that has died (``reply=""``) or answers ``reply``."""
    evicted = []
    r._warm = {
        "stdin": io.StringIO(),
        "resp": io.StringIO(reply),
        "tail": collections.deque(text.splitlines()),
        "program": types.SimpleNamespace(
            own=Path("own"), give=Path, take=lambda made, target: None
        ),
        "watch": types.SimpleNamespace(
            begin=lambda: None, rest=lambda: None, note=lambda: ""
        ),
    }
    r._evict_warm = lambda: evicted.append(1)
    return evicted


def test_a_load_failure_on_a_broken_gpu_takes_the_replica_out_of_service(monkeypatch):
    r = _replica()
    runs = _probe(monkeypatch, 3, 3)
    evicted = _dead_child(r, monkeypatch, _REAL_ERROR)
    with pytest.raises(RuntimeError, match="not of the model") as e:
        r._send_predict("in", "out", "s")
    assert "submit the request again" in str(e.value).replace("\n", " ")
    assert len(runs) == 2 and evicted, "probed twice, after the child was gone"
    with pytest.raises(RuntimeError, match="cuCtxCreate failed: 2"):
        asyncio.run(r._report_an_unusable_gpu())


def test_a_model_that_is_too_big_keeps_its_error_and_the_replica(monkeypatch):
    r = _replica()
    _probe(monkeypatch, 0)
    _dead_child(r, monkeypatch, _REAL_ERROR)
    with pytest.raises(RuntimeError, match="^CUDA out of memory during inference"):
        r._send_predict("in", "out", "s")
    asyncio.run(r._report_an_unusable_gpu())


def test_an_error_reported_by_a_living_child_is_checked_too(monkeypatch):
    r = _replica()
    _probe(monkeypatch, 3, 3)
    _dead_child(
        r, monkeypatch, "", json.dumps({"status": "error", "message": _REAL_ERROR})
    )
    with pytest.raises(RuntimeError, match="fault of the server"):
        r._send_predict("in", "out", "s")


@pytest.mark.parametrize(
    "codes", [(3, 0), (4,), (subprocess.TimeoutExpired("p", 10),), (OSError("x"),)]
)
def test_only_a_repeated_answer_from_the_driver_condemns_a_gpu(monkeypatch, codes):
    _probe(monkeypatch, *codes)
    assert runtime._probe_gpu() is None


def test_a_failure_that_is_not_about_the_gpu_is_not_probed(monkeypatch):
    r = _replica()
    runs = _probe(monkeypatch)
    r._raise_if_gpu_unusable("ValueError: expected 4 channels, got 3")
    assert runs == []


def test_a_replica_without_a_gpu_is_never_probed(monkeypatch):
    r = _replica(has_gpu=False)
    runs = _probe(monkeypatch)
    r._raise_if_gpu_unusable(_REAL_ERROR)
    asyncio.run(r._refuse_an_unusable_gpu())
    assert runs == []


# --- through ``check_health``, which is what Ray Serve calls ------------------


def _served(**kw):
    """A replica as the framework hands it to Ray, minus its own GPU sampler."""
    r = _replica(**kw)
    r._bioengine_health_check_lock = asyncio.Lock()
    r._bioengine_replica_initialized = False
    r._bioengine_replica_test_failed = False
    r._bioengine_test_task = r._bioengine_proxy_handle = None
    r._bioengine_gpu_sampler = types.SimpleNamespace(sample=lambda: (0, 0))
    r._bioengine_gpu_init_failed = False
    return r


def test_ray_is_told_that_a_replica_started_on_a_broken_gpu(monkeypatch):
    _probe(monkeypatch, 3, 3)
    with pytest.raises(RuntimeError, match="GPU is not usable"):
        asyncio.run(_served().check_health())


def test_ray_is_told_when_the_gpu_breaks_after_the_start(monkeypatch):
    r = _served()

    async def go():
        runs = _probe(monkeypatch, 0)
        await r.check_health()
        await r.check_health()
        assert len(runs) == 1, "the GPU is probed at the start, not at every check"
        _probe(monkeypatch, 3, 3)
        with pytest.raises(RuntimeError, match="fault of the server"):
            r._raise_if_gpu_unusable(_REAL_ERROR)
        with pytest.raises(RuntimeError, match="GPU is not usable"):
            await r.check_health()

    asyncio.run(go())


def test_a_replica_without_a_gpu_stays_healthy_unprobed(monkeypatch):
    runs = _probe(monkeypatch)
    asyncio.run(_served(has_gpu=False).check_health())
    assert runs == []


@pytest.fixture(autouse=True)
def _any_machine(monkeypatch):
    monkeypatch.setenv("MODELS_WITHOUT_LIMITS", "*")


# --- the load path, where every one of the 183 failures happened --------------


def test_a_child_that_dies_while_loading_condemns_the_gpu(monkeypatch, tmp_path):
    """The real spawn around a child that prints the real error and exits."""
    monkeypatch.setattr(
        runtime,
        "_WARM_CHILD_SCRIPT",
        "print('RuntimeError: CUDA error: out of memory'); raise SystemExit(1)",
    )
    monkeypatch.setattr(runtime, "_probe_gpu", lambda: "cuInit failed")
    r = _replica()
    r._interpreter = lambda env: sys.executable
    r._inference_child_env = lambda env: dict(os.environ)
    with pytest.raises(RuntimeError, match="fault of the server"):
        r._spawn_warm(("k",), str(tmp_path / "rdf.yaml"), {})
    assert r._gpu_unusable == "cuInit failed" and r._warm is None

    monkeypatch.setattr(runtime, "_probe_gpu", lambda: None)
    healthy = _replica()
    healthy._interpreter, healthy._inference_child_env = (
        r._interpreter,
        r._inference_child_env,
    )
    with pytest.raises(RuntimeError, match="^CUDA out of memory during inference"):
        healthy._spawn_warm(("k",), str(tmp_path / "rdf.yaml"), {})
    assert healthy._gpu_unusable is None


@pytest.mark.parametrize("dies", ["while loading", "during a prediction"])
def test_the_last_lines_of_a_dead_child_are_never_missed(monkeypatch, tmp_path, dies):
    """Its output is read in a thread, which can lag behind the child's end."""

    class Late(threading.Thread):
        def run(self):
            time.sleep(0.3)
            super().run()

    ready = 'import os, sys; os.write(int(sys.argv[3]), b\'{"status": "ready"}\\n\'); input(); '
    monkeypatch.setattr(threading, "Thread", Late)
    monkeypatch.setattr(
        runtime,
        "_WARM_CHILD_SCRIPT",
        (ready if dies == "during a prediction" else "")
        + "print('RuntimeError: the reason'); raise SystemExit(1)",
    )
    monkeypatch.setattr(runtime, "_probe_gpu", lambda: None)
    r = _replica()
    r._interpreter = lambda env: sys.executable
    r._inference_child_env = lambda env: dict(os.environ)
    with pytest.raises(RuntimeError, match="the reason"):
        r._spawn_warm(("k",), str(tmp_path / "rdf.yaml"), {})
        assert dies == "during a prediction"
        (tmp_path / "in").mkdir()
        r._send_predict(str(tmp_path / "in"), str(tmp_path / "out"), "s")
    assert r._warm is None


# --- a condemned replica does no more work ------------------------------------


def _worker(tmp_path):
    r = _replica()
    r._gpu_lock = runtime.Turns()
    r._get_memory_usage = lambda: (0, 0)
    r._get_accelerator_name = lambda: None
    r._inference_dir = lambda: tmp_path
    return r


def test_requests_already_waiting_do_not_load_on_a_condemned_replica(
    monkeypatch, tmp_path
):
    r = _worker(tmp_path)
    rdf = tmp_path / "rdf.yaml"
    rdf.write_text("")
    loads = []
    monkeypatch.setattr(runtime, "_probe_gpu", lambda: "cuInit failed")

    def spawn(*args):
        loads.append(args)
        r._raise_if_gpu_unusable(_REAL_ERROR)

    r._spawn_warm = spawn

    async def go():
        for i in range(10):
            (tmp_path / f"ij-{i}" / "input").mkdir(parents=True)
        return await asyncio.gather(
            *(r.predict_from_disk(f"ij-{i}", str(rdf)) for i in range(10)),
            return_exceptions=True,
        )

    errors = asyncio.run(go())
    assert len(loads) == 1, "only the call that found the fault may load a model"
    assert all("fault of the server" in str(e) for e in errors)


def test_a_condemned_replica_does_not_test_a_model(tmp_path):
    r = _worker(tmp_path)
    r._gpu_unusable = "cuInit failed"
    r._test = lambda *a: pytest.fail("the model was tested")
    with pytest.raises(RuntimeError, match="fault of the server"):
        asyncio.run(r.test(str(tmp_path / "rdf.yaml")))


# --- test() must not blame the model for the GPU ------------------------------

_OK = {"status": "passed"}
_SMOKE_OK = {"status": "passed", "error": None}


def _test_run(monkeypatch, tmp_path, report, smoke, gpu):
    probes = []
    monkeypatch.setattr(runtime, "_probe_gpu", lambda: probes.append(1) or gpu)
    r = _worker(tmp_path)
    rdf = tmp_path / "rdf.yaml"
    rdf.write_text("weights: {}\n")

    def _test(*args):
        if isinstance(report, Exception):
            raise report
        return dict(report)

    r._test = _test
    r._run_inference_smoke_test = lambda *a: dict(smoke)
    return r, probes, lambda: asyncio.run(r.test(str(rdf)))


@pytest.mark.parametrize(
    "report, smoke",
    [
        (_OK, {"status": "failed", "error": _REAL_ERROR}),
        (_OK, {"status": "failed", "error": "failed call to cuInit: UNKNOWN"}),
        ({"status": "valid-format"}, _SMOKE_OK),
        (RuntimeError("no summary"), _SMOKE_OK),
    ],
    ids=["smoke", "smoke-other-wording", "report", "raised"],
)
def test_a_broken_gpu_never_becomes_a_verdict(monkeypatch, tmp_path, report, smoke):
    r, probes, run = _test_run(monkeypatch, tmp_path, report, smoke, "cuInit failed")
    with pytest.raises(RuntimeError, match="fault of the server"):
        run()
    assert probes and r._gpu_unusable


def test_a_model_that_fails_on_a_working_gpu_keeps_its_verdict(monkeypatch, tmp_path):
    smoke = {"status": "failed", "error": _REAL_ERROR}
    r, _, run = _test_run(
        monkeypatch, tmp_path, {"status": "valid-format"}, smoke, None
    )
    report = run()
    assert report["status"] == "valid-format" and report["inference_check"] == smoke
    assert r._gpu_unusable is None
    r, _, run = _test_run(monkeypatch, tmp_path, ValueError("bad"), smoke, None)
    with pytest.raises(ValueError, match="bad"):
        run()


def test_a_passing_test_is_not_probed(monkeypatch, tmp_path):
    _, probes, run = _test_run(monkeypatch, tmp_path, _OK, _SMOKE_OK, "broken")
    assert run()["inference_check"] == _SMOKE_OK and probes == []
