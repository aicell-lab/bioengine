"""The program that holds a model on the GPU ends by itself where it can.

Killed, it leaves the driver to clean up in the middle of whatever it did. All
programs here are real ones; only the model is a stand-in.
"""

import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import runtime

_CLS = runtime.RuntimeDeployment.func_or_class

#: The end of the real script: what comes after the loop.
_LAST = runtime._WARM_CHILD_SCRIPT.split("# The input was closed")[1]
_CHILD = f"""
import atexit, json, os, signal, sys, time
HOW = {{how!r}}
resp = os.fdopen(int(sys.argv[3]), "w")
def say(**x): resp.write(json.dumps(x) + "\\n"); resp.flush()
class pipeline:
    def unload():
        if HOW == "fails": raise RuntimeError("no")
        print("model given back", flush=True)
atexit.register(lambda: print("last line", flush=True))
if HOW == "load": time.sleep(600)
if HOW == "slow load": time.sleep(1)
say(status="ready")
for line in sys.stdin:
    os.makedirs(json.loads(line).get("output_dir", "."), exist_ok=True)
    if HOW == "run": time.sleep(600)
    if HOW == "slow run": time.sleep(1)
    out = json.loads(line).get("output_dir")
    if out: import numpy; numpy.save(out + "/pid.npy", os.getpid())
    say(status="ok" if HOW != "error" else "error", message="bad input")
if HOW == "deaf": time.sleep(600)
if HOW == "slow": time.sleep(1.5)
#{_LAST.replace("{", "{{").replace("}", "}}")}"""


@pytest.fixture
def spawn(tmp_path, monkeypatch):
    """Starts the program of a model as the replica does; gives both."""
    monkeypatch.setattr(runtime, "may_run", lambda model: False)
    monkeypatch.setattr(runtime.tempfile, "tempdir", str(tmp_path))
    (tmp_path / "models" / "a").mkdir(parents=True)
    (tmp_path / "input").mkdir()
    (tmp_path / "input" / "x.npy").write_bytes(b"")

    def one(how):
        monkeypatch.setattr(runtime, "_WARM_CHILD_SCRIPT", _CHILD.format(how=how))
        r = object.__new__(_CLS)
        r._bioengine_has_gpu, r._gpu_unusable = False, None
        r._interpreter = lambda env: sys.executable
        r._inference_child_env = lambda env: dict(os.environ)
        r._spawn_warm(("k",), str(tmp_path / "models" / "a" / "rdf.yaml"), {})
        return r, r._warm["proc"]

    return one


@pytest.mark.parametrize("how", ["listens", "fails"])
def test_at_a_change_of_models_it_ends_by_itself(spawn, caplog, how):
    r, program = spawn(how)
    with caplog.at_level(logging.INFO, "ray.serve"):
        r._evict_warm()
    assert program.returncode == 0 and r._warm is None
    said = "model given back" if how == "listens" else "could not be given back"
    assert said in caplog.text and "last line" in caplog.text
    assert "ended by itself" in caplog.text


def test_one_that_does_not_listen_is_ended(spawn, caplog, monkeypatch):
    assert runtime._END_S <= 10
    monkeypatch.setattr(runtime, "_END_S", 0.5)
    r, program = spawn("deaf")
    began = time.monotonic()
    r._evict_warm()
    assert program.returncode == -9 and 0.5 <= time.monotonic() - began < 5
    assert "did not end in" in caplog.text


def test_in_the_middle_of_a_run_nobody_waits_for_it(spawn):
    r, program = spawn("run")
    r._warm["watch"].begin()
    r._warm["stdin"].write("{}\n")
    r._warm["stdin"].flush()
    began = time.monotonic()
    r._evict_warm()
    assert program.returncode == -9 and time.monotonic() - began < 5


def test_nor_when_the_watch_has_ended_it(spawn):
    r, program = spawn("deaf")
    r._warm["watch"].reason = "the server had almost no memory left"
    began = time.monotonic()
    r._evict_warm()
    assert program.returncode == -9 and time.monotonic() - began < 5


def test_after_an_input_it_refuses_it_ends_by_itself(spawn, tmp_path):
    r, program = spawn("error")
    with pytest.raises(RuntimeError, match="bad input"):
        r._send_predict(str(tmp_path / "input"), str(tmp_path / "output"), "s")
    assert program.returncode == 0


def test_when_the_replica_is_replaced_its_program_has_ended_before(spawn):
    """Ray Serve calls ``__del__`` before the process of a replica goes."""
    r, program = spawn("listens")
    _CLS.__del__(r)
    assert program.returncode == 0 and r._warm is None
    _CLS.__del__(r)  # Python calls it once more
    _CLS.__del__(object.__new__(_CLS))  # one whose start has failed


def test_ray_serve_calls_it():
    """It is an inner function of Ray, so look whether it is still like that."""
    import inspect

    from ray.serve._private import replica

    assert "self._callable.__del__" in inspect.getsource(replica)


@pytest.fixture
def cancelled(spawn, tmp_path, monkeypatch):
    """The real ``predict_from_disk``: model A rests, and a request for B is cancelled
    while A ends. Gives the replica, A's program and a function for the next request."""
    monkeypatch.setenv("HOME", str(tmp_path))
    r, _ = spawn("slow")
    r._evict_warm()
    r._gpu_lock, r._part = runtime.Turns(), None
    r._get_memory_usage = lambda: (0, 0)

    def job(name):
        rdf = tmp_path / "models" / name / "rdf.yaml"
        rdf.parent.mkdir(parents=True, exist_ok=True)
        rdf.write_text("")
        given = r._inference_dir() / name / "input"
        given.mkdir(parents=True, exist_ok=True)
        (given / "x.npy").write_bytes(b"")
        return r.predict_from_disk(name, str(rdf))

    async def cancel():
        await job("a")
        first = r._warm
        other = asyncio.create_task(job("b"))
        while r._warm is first and not first.get("ending"):
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.2)
        other.cancel()
        with pytest.raises(asyncio.CancelledError):
            await other
        assert first["proc"].poll() is None, "it still ends"
        return first["proc"]

    return r, job, cancel


@pytest.mark.parametrize("name", ["a", "c"])
def test_after_a_cancelled_change_no_two_models_are_there(cancelled, name):
    r, job, cancel = cancelled
    seen, load = [], r._spawn_warm

    async def run():
        first = await cancel()

        def spawn_and_look(*args):
            seen.append(first.poll())
            load(*args)

        r._spawn_warm = spawn_and_look
        await job(name)

    asyncio.run(run())
    assert seen == [0], "the first one had ended by itself before the next one began"
    r._evict_warm()


def test_after_a_cancelled_change_the_replica_waits_too(cancelled):
    r, _, cancel = cancelled

    async def run():
        first = await cancel()
        await asyncio.to_thread(_CLS.__del__, r)
        return first.returncode

    assert asyncio.run(run()) == 0 and r._warm is None


def test_a_late_end_does_not_forget_the_next_program(spawn, tmp_path):
    """The thread of a cancelled call may still tidy up when the next one goes on."""
    r, _ = spawn("listens")
    close, calls = r._warm["program"].close, []

    def slow_the_first_time():
        calls.append(1)
        if len(calls) == 1:
            time.sleep(1)
        close()

    r._warm["program"].close = slow_the_first_time
    late = threading.Thread(target=r._evict_warm)
    late.start()
    while not calls:
        time.sleep(0.005)
    r._evict_warm()
    r._spawn_warm(("k",), str(tmp_path / "models" / "a" / "rdf.yaml"), {})
    late.join()
    assert r._warm and r._warm["proc"].poll() is None
    r._evict_warm()


def test_nor_does_one_that_had_to_wait(spawn):
    r, _ = spawn("listens")
    old = r._warm
    with old["lock"]:
        late = threading.Thread(target=r._evict_warm)
        late.start()
        while not old.get("ending"):
            time.sleep(0.005)
        r._warm = following = {}  # another call was first, and has gone on
    late.join()
    assert r._warm is following
    r._warm = old
    r._evict_warm()


def test_the_log_does_not_call_a_kill_an_end_by_itself(spawn, caplog):
    r, program = spawn("deaf")
    os.kill(program.pid, signal.SIGKILL)
    with caplog.at_level(logging.INFO, "ray.serve"):
        r._evict_warm()
    assert "ended by force" in caplog.text and "by itself" not in caplog.text


@pytest.fixture
def requests(spawn, tmp_path, monkeypatch):
    """Requests to the real ``predict_from_disk`` of one replica, and its programs."""
    monkeypatch.setenv("HOME", str(tmp_path))
    programs, popen = [], subprocess.Popen

    class _Seen(popen):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            programs.append(self)

    def start(how):
        r, _ = spawn("listens")
        r._evict_warm()
        monkeypatch.setattr(runtime, "_WARM_CHILD_SCRIPT", _CHILD.format(how=how))
        monkeypatch.setattr(subprocess, "Popen", _Seen)
        r._gpu_lock, r._part = runtime.Turns(), "x"
        r._get_memory_usage = lambda: (0, 0)

        async def ask(number):
            rdf = tmp_path / "models" / "a" / "rdf.yaml"
            rdf.write_text("")
            folder = r._inference_dir() / f"q{number}"
            (folder / "input").mkdir(parents=True)
            (folder / "input" / "x.npy").write_bytes(b"")
            await r.predict_from_disk(f"q{number}", str(rdf))
            return int(np.load(folder / "output" / "pid.npy"))

        return r, ask, programs

    return start


def _on_board(r):
    file = r._inference_dir().parent / r._PARTS_DIR_NAME / "x.json"
    return json.loads(file.read_text())["model_key"]


async def _cancelled_after(call, ready):
    task = asyncio.create_task(call)
    while not ready():
        await asyncio.sleep(0.005)
    await asyncio.sleep(0.2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.parametrize("how", ["slow load", "slow run"])
def test_after_a_cancelled_call_the_same_model_answers(requests, how):
    r, ask, programs = requests(how)

    async def run():
        ready = lambda: r._warm and (  # noqa: E731
            how == "slow load" or not r._warm["watch"].resting()
        )
        if how == "slow run":
            await ask(0)
        await _cancelled_after(ask(1), ready)
        assert [p.poll() for p in programs] == [-9], "nothing is left on the GPU"
        assert r._warm is None and r._gpu_lock.loaded is None
        assert _on_board(r) is None, "the entry must not send its calls here"
        return await asyncio.wait_for(ask(2), 20)

    assert asyncio.run(run()) == programs[1].pid and len(programs) == 2
    assert programs[1].poll() is None
    r._evict_warm()


def test_a_call_cancelled_before_its_program_starts_leaves_none(requests, monkeypatch):
    """The files of a model may be fetched first, and that takes a while."""
    r, ask, programs = requests("listens")
    fetching = []

    def fetch(*args):
        fetching.append(1)
        time.sleep(0.6)

    monkeypatch.setattr(runtime, "_fetch_for", fetch)

    async def run():
        await _cancelled_after(ask(1), lambda: fetching)
        return await ask(2)

    assert asyncio.run(run()) == programs[-1].pid
    assert [p.poll() for p in programs[:-1]] == [-9] * (len(programs) - 1)
    assert r._warm["proc"] is programs[-1]
    r._evict_warm()


@pytest.fixture
def copying(monkeypatch):
    """The results are copied slowly; filled when that begins."""
    begun, take = [], runtime._ModelProgram.take

    def slow(self, *args):
        begun.append(1)
        time.sleep(0.6)
        take(self, *args)

    monkeypatch.setattr(runtime._ModelProgram, "take", slow)
    return begun


def test_a_program_that_has_answered_stays(requests, copying):
    """Cancelled while the results are copied: the program has nothing to do with it."""
    r, ask, programs = requests("listens")

    async def run():
        await ask(0)
        copying.clear()
        await _cancelled_after(ask(1), lambda: copying)
        assert r._gpu_lock.loaded == _on_board(r) is not None
        return await ask(2)

    assert asyncio.run(run()) == programs[0].pid and len(programs) == 1
    r._evict_warm()


def test_a_program_that_is_slow_to_go_is_not_used_again(requests, copying, monkeypatch):
    """With much memory it lives on for a moment. Here the kill comes just when it has
    answered, so nobody else has seen it end."""
    r, ask, programs = requests("listens")
    kill = os.killpg

    def late(*args):
        threading.Timer(1.5, kill, args).start()

    async def run():
        cancelled = asyncio.create_task(ask(1))
        while not copying:
            await asyncio.sleep(0.005)
        monkeypatch.setattr(r._warm["watch"], "resting", lambda: False)
        monkeypatch.setattr(os, "killpg", late)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert programs[0].poll() == -9 and r._warm is None
        assert r._gpu_lock.loaded is _on_board(r) is None
        monkeypatch.setattr(os, "killpg", kill)
        return await ask(2)

    assert asyncio.run(run()) == programs[1].pid
    r._evict_warm()


def test_cancelled_again_and_again(requests, monkeypatch):
    r, ask, programs = requests("slow load")

    async def run():
        call = asyncio.create_task(ask(1))
        while not r._warm:
            await asyncio.sleep(0.005)
        kill, begun = os.killpg, []

        def late(*args):
            begun or threading.Timer(0.5, kill, args).start()
            begun.append(1)

        monkeypatch.setattr(os, "killpg", late)
        while not call.done():
            call.cancel()
            await asyncio.sleep(0.002)
        assert call.cancelled() and [p.poll() for p in programs] == [-9]
        monkeypatch.setattr(os, "killpg", kill)
        return await ask(2)

    assert asyncio.run(run()) == programs[1].pid
    r._evict_warm()


def test_a_call_that_ends_well_leaves_its_program(requests):
    r, ask, programs = requests("listens")

    async def run():
        return [await ask(1), await ask(2)]

    assert asyncio.run(run()) == [programs[0].pid] * 2 and len(programs) == 1
    r._evict_warm()
