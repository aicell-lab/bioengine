"""The program that holds a model on the GPU ends by itself where it can.

Killed, it leaves the driver to clean up in the middle of whatever it did. All
programs here are real ones; only the model is a stand-in.
"""

import json
import logging
import os
import sys
import time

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
say(status="ready")
for line in sys.stdin:
    if HOW == "run": time.sleep(600)
    say(status="ok" if HOW != "error" else "error", message="bad input")
if HOW == "deaf": time.sleep(600)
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
