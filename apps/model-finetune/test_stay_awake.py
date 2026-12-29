"""A waiting run or an export keeps the entry replica alive; an idle app still goes to
sleep. That Ray Serve honours such calls was measured with real Serve: with the call the
replica stays, without it the replica is stopped as soon as the idle time is over."""

from __future__ import annotations

import asyncio

import busy


class _Handle:
    def __init__(self, fail=False):
        self.calls, self.fail, self.stay_awake = [], fail, self

    async def remote(self, seconds):
        self.calls.append(seconds)
        if self.fail:
            raise RuntimeError("no route")


def _run(working, handle, turns=5):
    async def go():
        awake = busy.StayAwake(working, lambda: handle, interval=0.001)
        awake.start()
        first = awake._task
        awake.start()
        assert awake._task is first
        for _ in range(500):
            if len(handle.calls) >= turns:
                break
            await asyncio.sleep(0.001)
        first.cancel()

    asyncio.run(go())
    return handle.calls


def test_it_calls_while_there_is_work():
    assert len(_run(lambda: True, _Handle())) >= 5


def test_an_idle_app_makes_no_call():
    assert _run(lambda: False, _Handle()) == []


def test_one_failed_call_does_not_end_it():
    assert len(_run(lambda: True, _Handle(fail=True))) >= 5


def _entry():
    import entry

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    return object.__new__(cls)


def test_a_waiting_run_an_export_and_an_upload_count_and_a_finished_one_does_not():
    async def go():
        app = _entry()
        app._training_tasks, app._export_tasks, app._carry_on_tasks = {}, {}, {}
        assert not app._work_nobody_waits_for()
        for tasks in (app._training_tasks, app._export_tasks, app._carry_on_tasks):
            tasks["x"] = asyncio.create_task(asyncio.sleep(30))
            assert app._work_nobody_waits_for()
            tasks["x"].cancel()
            await asyncio.gather(tasks["x"], return_exceptions=True)
            assert not app._work_nobody_waits_for()

    asyncio.run(go())


def test_the_calls_fit_the_apps_own_idle_time():
    """Longer than what Serve averages over, and several within the idle time."""
    import inspect

    import entry

    source = inspect.getsource(entry)

    def setting(name):
        return float(source.split(f'"{name}": ')[1].split(",")[0])

    awake = busy.StayAwake(lambda: True, lambda: None)
    assert awake.CALL_S > setting("look_back_period_s")
    assert 3 * (awake._interval + awake.CALL_S) < setting("downscale_delay_s")


def test_the_entry_starts_it_and_answers_the_call():
    import inspect

    app = _entry()
    assert "self._awake.start()" in inspect.getsource(type(app)._connect)
    asyncio.run(app.stay_awake(0))
