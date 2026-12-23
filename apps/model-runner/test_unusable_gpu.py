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
import subprocess
import types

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

    def run(cmd, **kw):
        assert cmd[1:] == ["-c", runtime._GPU_PROBE_SCRIPT]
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


def test_a_replica_does_not_start_on_a_broken_gpu(monkeypatch):
    _probe(monkeypatch, 3, 3)
    with pytest.raises(RuntimeError, match="not usable"):
        asyncio.run(_replica()._refuse_an_unusable_gpu())
    _probe(monkeypatch, 0)
    asyncio.run(_replica()._refuse_an_unusable_gpu())


def test_all_three_failure_sites_ask_about_the_gpu():
    """Load, exit during prediction, and an error reply each raise their own
    out-of-memory message; each must check the GPU first."""
    import inspect

    src = inspect.getsource(_CLS)
    assert src.count('raise RuntimeError(f"CUDA out of memory during inference') == 3
    assert src.count("self._raise_if_gpu_unusable(") == 3
