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


def _probe(monkeypatch, *codes, much=True):
    """Make the probe process exit with each of ``codes`` in turn; count runs."""
    runs, left = [], list(codes)

    monkeypatch.setattr(runtime, "why_rights_stay", lambda: None)

    class _Process:
        def __init__(self, cmd, **kw):
            asked = ["-c", runtime._GPU_PROBE_SCRIPT, *["much"] * much]
            assert cmd[-len(asked) :] == asked
            assert cmd[3] == str(runtime._STARTER), "with the rights of a model"
            runs.append(cmd)
            self.returncode = left.pop(0)
            if isinstance(self.returncode, OSError):
                raise self.returncode

        def communicate(self, timeout):
            if isinstance(self.returncode, Exception):
                raise self.returncode
            return "cuCtxCreate failed: 2\n", None

        def kill(self):
            pass

    monkeypatch.setattr(subprocess, "Popen", _Process)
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
    "codes", [(3, 0), (4,), (subprocess.TimeoutExpired("p", 10), 0), (OSError("x"),)]
)
def test_only_a_repeated_answer_from_the_driver_condemns_a_gpu(monkeypatch, codes):
    _probe(monkeypatch, *codes)
    assert runtime._probe_gpu() is None


def test_a_gpu_that_gives_no_answer_twice_is_condemned(monkeypatch):
    silent = subprocess.TimeoutExpired("p", 10)
    _probe(monkeypatch, silent, silent)
    assert "no answer" in runtime._probe_gpu()
    _probe(monkeypatch, silent, 3)
    assert "cuCtxCreate" in runtime._probe_gpu()


def test_a_probe_that_hangs_does_not_hold_the_replica(monkeypatch):
    """A real process that ignores what it can; one in the driver ignores all."""
    script = "import signal, time; print('x', flush=True); time.sleep(60)"
    monkeypatch.setattr(runtime, "_GPU_PROBE_SCRIPT", script)
    monkeypatch.setattr(runtime, "_GPU_PROBE_S", 0.5)
    monkeypatch.setattr(runtime, "why_rights_stay", lambda: "not here")

    def wait(self, *_, **__):
        raise AssertionError("waited for a process that may never end")

    monkeypatch.setattr(subprocess.Popen, "wait", wait)
    began = time.monotonic()
    assert "no answer" in runtime._probe_gpu(pause_s=0)
    assert time.monotonic() - began < 10


_FAKE_CUDA = """
import ctypes, sys
class _Function:
    def __init__(self, name): self.name = name
    def __call__(self, *a):
        global used
        if self.name == "cuMemGetInfo_v2":
            a[0]._obj.value, a[1]._obj.value = max(0, FREE - used) << 20, 16384 << 20
        if self.name == "cuCtxDestroy_v2":
            print("given back", file=sys.stderr)
        if self.name == "cuCtxCreate_v2" and GIVES < OPENS:
            return 2
        if self.name == "cuMemAlloc_v2":
            if used + (a[1].value >> 20) > GIVES:
                return 2
            used += a[1].value >> 20
            print("took", used, file=sys.stderr)
        return SYNC if self.name == "cuCtxSynchronize" else 0
class _Library:
    def __getattr__(self, name): return _Function(name)
def _open(name):
    assert "cuda" in name, "NVML is not to be asked, see gpu_memory.py"
    return _Library()
used = 0
ctypes.CDLL = _open
"""


def _run_probe(much=True, free=16000, gives=16000, sync=0, opens=300):
    """The real script. free: what the GPU calls free; gives: what it really gives;
    opens: with how much it can be opened."""
    given = f"FREE, GIVES, SYNC, OPENS = {free}, {gives}, {sync}, {opens}\n"
    command = [sys.executable, "-c", given + _FAKE_CUDA + runtime._GPU_PROBE_SCRIPT]
    done = subprocess.run(
        command + ["much"] * much, capture_output=True, text=True, timeout=30
    )
    lines = done.stderr.splitlines()
    assert ("given back" in lines) == (done.returncode == 0), "it closes the GPU"
    took = [line.split()[-1] for line in lines if line.startswith("took")]
    return done.returncode, int((took or [0])[-1]), done.stdout


@pytest.mark.parametrize(
    "gives, much, code, took",
    [
        (16000, True, 0, 11840),  # healthy: three quarters are taken
        (5200, True, 3, 5184),  # it calls 16 GB free and gives 5
        (5200, False, 0, 64),  # beside a model only a little is taken
        (0, True, 5, 0),  # it cannot be opened: who has it open has to say why
        (0, False, 5, 0),
    ],
)
def test_the_probe_takes_what_the_gpu_calls_free(gives, much, code, took):
    got = _run_probe(much, gives=gives)
    assert got[:2] == (code, took), got
    if code == 3:
        assert "with 10816 MiB free, failed with CUDA error 2" in got[2]


@pytest.mark.parametrize("much", [True, False])
@pytest.mark.parametrize("free", [0, 40, 300, 340, 700])
def test_a_full_gpu_is_a_healthy_one(free, much):
    """A model may fill its GPU, and the look comes beside it."""
    code, _, said = _run_probe(much, free=free, gives=free)
    assert code in (0, 5), said


def test_full_only_after_it_was_opened():
    assert _run_probe(free=40, gives=40, opens=0) == (0, 0, "the GPU is full\n")
    assert _run_probe(free=700, gives=0, opens=0)[0] == 3, "700 free, 64 refused"


@pytest.mark.parametrize(
    "free, broken",
    [(21, False), (1000, False), (15000, True), ("error", True), ("silent", True)],
)
def test_a_gpu_that_cannot_be_opened_is_full_or_broken(monkeypatch, free, broken):
    """Decided by the replica itself, which has had it open since its start."""
    monkeypatch.setattr(runtime, "_GPU_PROBE_S", 0.2)
    r = _replica()

    class _Sampler:
        def sample(self):
            if free == "error":
                raise RuntimeError("cuMemGetInfo failed with CUDA error 999")
            if free == "silent":
                threading.Event().wait(3)
            return (16384 << 20) - (
                (free if type(free) is int else 0) << 20
            ), 16384 << 20

    r._bioengine_gpu_sampler = _Sampler()
    _probe(monkeypatch, 5, 5)
    reason = runtime._probe_gpu(free_mb=r._free_gpu_mb())
    assert bool(reason) == broken
    _probe(monkeypatch, 5, 5, much=False)
    assert runtime._probe_gpu(much=False) is None  # beside a model: no verdict


def test_the_replica_asks_itself_after_an_error(monkeypatch):
    r = _replica()
    r._bioengine_gpu_sampler = types.SimpleNamespace(sample=lambda: (0, 16384 << 20))
    _probe(monkeypatch, 5, 5)
    with pytest.raises(RuntimeError, match="fault of the server"):
        r._raise_if_gpu_unusable(_REAL_ERROR)
    assert "although 16384 MiB are free" in r._gpu_unusable


def test_the_probe_waits_until_the_gpu_has_done_it():
    """Taking and writing only put work in the queue of the GPU."""
    code, _, said = _run_probe(sync=700)
    assert (code, said.split()[0]) == (3, "cuCtxSynchronize")


@pytest.mark.parametrize("has_gpu", [True, False])
def test_a_load_is_watched_with_a_probe_that_takes_little(
    monkeypatch, tmp_path, has_gpu
):
    """Beside a model that runs, which may need the memory itself."""
    given = {}

    class _Seen(Exception):
        pass

    def watch(process, **how):
        given.update(how)
        process.kill()
        raise _Seen

    monkeypatch.setattr(runtime, "_Watch", watch)
    monkeypatch.setattr(runtime, "_probe_gpu", lambda **how: how)
    r = _replica(has_gpu)
    r._interpreter = lambda env: sys.executable
    r._inference_child_env = lambda env: dict(os.environ)
    with pytest.raises(_Seen):
        r._spawn_warm(("k",), str(tmp_path / "rdf.yaml"), {})
    assert bool(given["gpu"]) == has_gpu
    if has_gpu:
        assert given["gpu"]() == {"much": False}


@pytest.mark.parametrize("said", ["broken", None])
def test_a_broken_gpu_takes_the_replica_out_at_once(monkeypatch, said):
    """The program may be stuck in the driver, and nothing after it ever runs."""
    r = _replica()
    monkeypatch.setattr(runtime, "_probe_gpu", lambda **how: said)
    assert r._gpu_look()() == said
    assert r._gpu_unusable == said
    if said:
        with pytest.raises(RuntimeError, match="fault of the server"):
            r._raise_if_gpu_unusable("the program was killed")


def test_the_test_of_a_model_is_watched_as_well(monkeypatch, tmp_path):
    (tmp_path / "m").mkdir()
    given = []
    real = runtime._Watch

    def watch(process, **how):
        given.append(how["gpu"])
        return real(process, **how)

    monkeypatch.setattr(runtime, "_Watch", watch)
    monkeypatch.setattr(runtime, "may_run", lambda *a: False)
    monkeypatch.setattr(runtime, "_fetch_for", lambda *a: None)
    look = lambda: None
    with runtime._ModelProgram(str(tmp_path / "m" / "rdf.yaml"), look) as program:
        assert program.run(["true"], dict(os.environ), []).returncode == 0
    assert given == [look]


def test_each_program_of_a_model_is_given_the_look():
    """Read in the source: these start only with a real model."""
    source = Path(runtime.__file__).read_text()
    made = [line for line in source.splitlines() if "_ModelProgram(" in line]
    assert len(made) == 4
    assert all("_ModelProgram(rdf_path, self._gpu_look())" in line for line in made)


# --- a program that waits for the GPU for ever --------------------------------


def _watched(answers, every=0.05):
    """A real program that never ends, under the real watch."""
    program = subprocess.Popen(["sleep", "60"], start_new_session=True)
    asked = []

    def gpu():
        asked.append(1)
        return answers.pop(0) if answers else None

    return program, runtime._Watch(program, gpu=gpu, gpu_every_s=every), asked


def test_a_program_that_hangs_on_a_broken_gpu_is_ended():
    program, watch, asked = _watched([None, None, "cuCtxCreate failed"])
    assert program.wait(20) != 0
    assert len(asked) == 3
    assert "the GPU of this server does not work: cuCtxCreate failed" in watch.note()


def test_a_long_run_on_a_working_gpu_is_left_alone():
    program, watch, asked = _watched([])
    time.sleep(0.6)
    assert program.poll() is None and len(asked) >= 3
    program.kill()


def test_nobody_asks_while_the_program_has_nothing_to_do():
    program, watch, asked = _watched(["broken"] * 9)
    watch.rest()
    time.sleep(0.3)
    assert program.poll() is None and not asked
    program.kill()


def test_a_run_that_ended_while_the_gpu_was_asked_is_not_punished():
    program = subprocess.Popen(["sleep", "60"], start_new_session=True)

    def gpu():
        watch.rest()
        return "broken"

    watch = runtime._Watch(program, gpu=gpu, gpu_every_s=0.05)
    time.sleep(0.4)
    assert program.poll() is None and not watch.reason
    program.kill()


def test_the_end_of_a_hanging_load_condemns_the_replica(monkeypatch):
    r = _replica()
    _probe(monkeypatch, 3, 3)
    said = "\nThe model was stopped: the GPU of this server does not work: x."
    with pytest.raises(RuntimeError, match="fault of the server"):
        r._raise_if_gpu_unusable(said)
    assert r._gpu_unusable


# --- a part on which a model has failed ---------------------------------------


def test_the_board_says_when_a_model_failed_for_the_gpu(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    r = _replica()
    r._part, r._gpu_lock = "x", runtime.Turns()
    board = runtime.Board(tmp_path / _CLS._PARTS_DIR_NAME)
    failed = lambda: board.read()["x"]["failed_at"]
    _probe(monkeypatch, 0, 0)
    r._raise_if_gpu_unusable()  # after a failed test, whatever it was
    r._write_board(None, 1.0)
    assert failed() == 0
    r._raise_if_gpu_unusable(_REAL_ERROR)
    assert time.time() - failed() < 60
    r._write_board(None, 2.0)  # the next load begins
    assert failed() > 0
    r._write_board("sheep", 3.0)  # and is good
    assert failed() == 0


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
    monkeypatch.setattr(runtime, "_probe_gpu", lambda **_: "cuInit failed")
    r = _replica()
    r._interpreter = lambda env: sys.executable
    r._inference_child_env = lambda env: dict(os.environ)
    with pytest.raises(RuntimeError, match="fault of the server"):
        r._spawn_warm(("k",), str(tmp_path / "rdf.yaml"), {})
    assert r._gpu_unusable == "cuInit failed" and r._warm is None

    monkeypatch.setattr(runtime, "_probe_gpu", lambda **_: None)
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
    monkeypatch.setattr(runtime, "_probe_gpu", lambda **_: None)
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
    monkeypatch.setattr(runtime, "_probe_gpu", lambda **_: "cuInit failed")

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
    monkeypatch.setattr(runtime, "_probe_gpu", lambda **_: probes.append(1) or gpu)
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
