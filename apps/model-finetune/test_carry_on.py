"""An upload or a merge outlives the call that asked for it, and the next call joins it.

That a plain task would NOT outlive it was measured with real Ray Serve: Serve ends the
calls to other deployments together with the request they were made in, unless the task has
a context of its own."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import carry_on
import numpy as np
import pytest


def _carrier():
    app = type("App", (), {})()

    async def carry(key, work):
        return await carry_on.carry_on(app, key, work)

    carry.tasks = lambda: vars(app).get("_carry_on_tasks")
    return carry


REQUEST = contextvars.ContextVar("REQUEST", default="none")


def test_the_work_goes_on_and_the_next_call_JOINS_it():
    async def go():
        carry, started, gate = _carrier(), [], asyncio.Event()

        async def upload():
            started.append(REQUEST.get())
            await gate.wait()
            return "in the pool"

        REQUEST.set("the first call")
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(carry("k", upload), timeout=0.02)
        assert carry.tasks()
        second = asyncio.create_task(carry("k", upload))
        await asyncio.sleep(0)
        gate.set()
        assert await second == "in the pool"
        assert started == ["none"], "once, and not in the context of the first call"
        assert not carry.tasks()
        assert await carry("k", upload) == "in the pool"
        assert len(started) == 2, "a finished answer is not kept"

    asyncio.run(go())


def test_a_failure_reaches_the_caller_and_the_next_call_starts_again():
    async def go():
        carry, tries = _carrier(), []

        async def upload():
            tries.append(1)
            raise ValueError("refused")

        for _ in range(2):
            with pytest.raises(ValueError, match="refused"):
                await carry("k", upload)
        assert len(tries) == 2 and not carry.tasks()

    asyncio.run(go())


def test_different_questions_do_not_share_an_answer():
    async def go():
        carry = _carrier()

        async def say(what):
            await asyncio.sleep(0.01)
            return what

        out = await asyncio.gather(*(carry(k, lambda k=k: say(k)) for k in "abca"))
        assert out == list("abca")

    asyncio.run(go())


def test_the_name_of_a_question():
    key, image = carry_on.key_of, np.arange(12, dtype="uint8").reshape(3, 4)
    asked = {"token": "SECRET", "images": [image, "https://x/y"], "eps": 0.0}
    assert key("a", asked) == key(
        "a", {**asked, "images": [image.copy(), asked["images"][1]]}
    )
    assert "SECRET" not in key("a", asked)
    other = image.copy()
    other[0, 0] += 1
    names = {
        key("a", asked),
        key("b", asked),
        key("a", {**asked, "token": "ANOTHER"}),
        key("a", {**asked, "images": [other, "https://x/y"]}),
        key("a", {**asked, "images": [image.reshape(4, 3), "https://x/y"]}),
        key("a", {**asked, "images": [image.view("int8"), "https://x/y"]}),
    }
    assert len(names) == 6


def test_every_setting_of_a_call_is_in_its_name_and_reaches_the_work():
    """A setting left out of the name would hand a caller the answer to another call."""
    import entry

    app = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    for name in ("contribute", "aggregate"):
        asked = set(inspect.signature(getattr(app, name)).parameters) - {
            "self",
            "context",
        }
        inner = set(inspect.signature(getattr(app, "_" + name)).parameters)
        assert asked <= inner
        source = inspect.getsource(getattr(app, name))
        assert source.count("carry_on.carry_on(") == 1
        call = source[
            source.index("asked = dict(" if name == "aggregate" else "key_of(") :
        ]
        for one in asked:
            assert call.count(one) >= 2, (name, one)


def test_long_waits_leave_the_few_threads_of_a_replica_FREE():
    """Six uploads once held all six, and the health check had none for 90 seconds."""

    async def go():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(2))
        gate = threading.Event()
        waits = [
            asyncio.create_task(carry_on.long_wait(gate.wait, 10)) for _ in "123456"
        ]
        await asyncio.sleep(0.05)
        await asyncio.wait_for(asyncio.to_thread(int), 2)
        gate.set()
        assert await asyncio.gather(*waits) == [True] * 6

    asyncio.run(go())


def test_a_long_wait_gives_the_error_and_survives_a_caller_who_left():
    async def go():
        def refuse(why, *, code):
            raise OSError(why, code)

        with pytest.raises(OSError, match="full"):
            await carry_on.long_wait(refuse, "full", code=1)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(carry_on.long_wait(time.sleep, 0.05), 0.01)
        await asyncio.sleep(0.1)  # its answer finds nobody, and that is no error

    problems = []

    async def watched():
        asyncio.get_running_loop().set_exception_handler(
            lambda loop, what: problems.append(what)
        )
        await go()

    asyncio.run(watched())
    assert problems == []


def test_every_wait_of_minutes_has_a_thread_of_its_own():
    import re
    from pathlib import Path

    here = Path(carry_on.__file__).parent
    for name, long in (
        ("runtime.py", "_run_export_subprocess|_run_train_subprocess"),
        (
            "runtime_cellpose.py",
            "_send_weights|_run_export_subprocess|_run_train_subprocess",
        ),
        ("entry.py", "in_pieces|put_parts"),
    ):
        source = (here / name).read_text()
        for work in long.split("|"):
            passed = re.findall(rf"await ([\w.]+)\(\s*[\w.]*\b{work},", source)
            assert passed and set(passed) == {"carry_on.long_wait"}, (
                name,
                work,
                passed,
            )


def test_work_that_hangs_has_an_end(monkeypatch):
    monkeypatch.setattr(carry_on, "LONGEST_S", 0.02)

    async def go():
        carry = _carrier()
        with pytest.raises(asyncio.TimeoutError):
            await carry("k", lambda: asyncio.sleep(60))
        assert not carry.tasks()

    asyncio.run(go())


def test_the_modules_can_be_PACKED_as_the_worker_ships_them():
    """By value, with everything that stands in the module. A context variable in one of
    them passed every other test, and the app did not start."""
    import sys

    import availability
    import busy
    import entry
    import pool_links
    from ray import cloudpickle

    modules = [carry_on, availability, busy, pool_links, sys.modules["entry"]]
    for m in modules:
        cloudpickle.register_pickle_by_value(m)
    try:
        app = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
        for part in (app, carry_on.carry_on, availability.check, entry._pool_lock):
            assert cloudpickle.dumps(part)
    finally:
        for m in modules:
            cloudpickle.unregister_pickle_by_value(m)
