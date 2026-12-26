"""A worker that fails soon after its start waits before it is started again.

Only if ``bioengine worker start --restart`` started it, which sets the variable.
"""

import asyncio
import logging
import os
import signal
import subprocess
import sys
import time

import pytest

import bioengine.worker.__main__ as module
import bioengine.worker.worker as worker_module
from bioengine.worker.worker import BioEngineWorker


@pytest.fixture
def slept(monkeypatch):
    """The waits, without waiting. The process is as old as ``slept.age`` says."""

    class Slept(list):
        age = 20.0

    slept = Slept()
    monkeypatch.setattr(module.time, "sleep", slept.append)
    monkeypatch.setattr(module.time, "monotonic", lambda: 1000.0 + slept.age)
    monkeypatch.setattr(module.signal, "signal", lambda *args: None)
    monkeypatch.setattr(module, "_stop_signals", [])
    monkeypatch.setenv(module.RESTART_PAUSE_VARIABLE, "60")
    return slept


@pytest.mark.parametrize("age, waits", [(0, [60]), (599.9, [60]), (600, []), (9e5, [])])
def test_only_a_short_life_is_followed_by_a_wait(slept, age, waits):
    slept.age = age
    module.pause_before_restart(1000.0)
    assert slept == waits


@pytest.mark.parametrize("value", [None, "", "0", "-5", "soon", "nan", "inf", "1e9"])
def test_without_a_valid_number_there_is_no_wait(slept, monkeypatch, value):
    if value is None:
        monkeypatch.delenv(module.RESTART_PAUSE_VARIABLE)
    else:
        monkeypatch.setenv(module.RESTART_PAUSE_VARIABLE, value)
    module.pause_before_restart(1000.0)
    assert slept == []


def test_a_worker_that_was_told_to_stop_does_not_wait(slept):
    module._stop_signals.append("SIGTERM")
    module.pause_before_restart(1000.0)
    assert slept == []


@pytest.mark.parametrize("answers", [True, False])
async def test_the_cleanup_before_the_wait_leaves_hypha(monkeypatch, answers):
    """Otherwise the worker stays registered under its client id while it waits."""
    monkeypatch.setattr(worker_module, "_DISCONNECT_TIMEOUT_S", 0.05)
    left = []

    class Server:
        async def disconnect(self):
            left.append(self)
            await asyncio.sleep(0 if answers else 60)

    worker = object.__new__(BioEngineWorker)
    worker.logger = logging.getLogger("test.cleanup")
    worker.server = Server()
    worker._shutdown_event = asyncio.Event()
    await asyncio.wait_for(worker._cleanup(), timeout=5)
    assert left == [worker.server]


def _worker(*args, pause="60"):
    """The real command. A missing token file ends it before it starts Ray."""
    env = {**os.environ, module.RESTART_PAUSE_VARIABLE: pause}
    return subprocess.Popen(
        [sys.executable, "-m", "bioengine.worker", *args],
        env=env,
        cwd=os.getcwd(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


FAILS = ["--mode", "single-machine", "--token-file", "/nowhere/token"]


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_a_stop_ends_the_wait_at_once_with_the_same_exit_code(signum):
    process = _worker(*FAILS)
    for line in process.stdout:
        if "waits 60s" in line:
            break
    else:
        pytest.fail("the worker did not wait")
    begun = time.monotonic()
    process.send_signal(signum)
    assert process.wait(timeout=20) == 1
    assert time.monotonic() - begun < 5


def test_without_the_variable_a_failed_start_ends_as_before():
    process = _worker(*FAILS, pause="")
    output, _ = process.communicate(timeout=60)
    assert process.returncode == 1
    assert "Failed to start BioEngine worker" in output and "waits" not in output
