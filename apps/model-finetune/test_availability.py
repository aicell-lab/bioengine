"""There, busy, or not running: what a caller waits for and what it is told."""

from __future__ import annotations

import asyncio
import time

import pytest

import availability
import carry_on
import trainers


class _Part:
    """A GPU part with *places*. Work holds a place, and so does the question."""

    def __init__(self, places=availability.PLACES, slow=0.0, error=None):
        self.places, self.slow, self.error = asyncio.Semaphore(places), slow, error

    async def work(self, until):
        async with self.places:
            await until.wait()

    async def ping(self):
        async with self.places:
            await asyncio.sleep(self.slow)
            if self.error:
                raise self.error
            return {"status": "ok"}


@pytest.fixture(autouse=True)
def short(monkeypatch):
    for name, seconds in (
        ("QUICK_S", 0.05),
        ("PATIENCE_S", 0.25),
        ("SHORT_S", 0.2),
        ("LOOK_S", 0.1),
    ):
        monkeypatch.setattr(availability, name, seconds)
    monkeypatch.setattr(availability, "_told", {})


async def _ask(part, states=None, trainings=None, place=1):
    async def none():
        return None

    await none()
    now = trainings if callable(trainings) else lambda: trainings or {}
    mine = place if callable(place) else lambda: place
    says = states if callable(states) else lambda r: states
    await availability.check(part, now, mine, states=says)
    await availability.door(mine, now)


def _said(*a, **k):
    with pytest.raises(trainers.TrainerUnavailable) as told:
        asyncio.run(_ask(*a, **k))
    return told.value


# ── the part ────────────────────────────────────────────────────────────────────────


def test_TEN_calls_that_wait_in_the_part_leave_the_question_a_place():
    """With ten places a training and nine waiting calls took them all, and the next
    caller was told that the part is not there."""

    async def go(places):
        part, end = _Part(places), asyncio.Event()
        held = [asyncio.create_task(part.work(end)) for _ in range(10)]
        await asyncio.sleep(0)
        try:
            await _ask(part, {"STARTING": 1})
        finally:
            end.set()
            await asyncio.gather(*held)

    asyncio.run(go(availability.PLACES))
    with pytest.raises(trainers.TrainerUnavailable):
        asyncio.run(go(10))


def test_a_part_that_answers_is_not_looked_up():
    def never(runtime):
        raise AssertionError("asked Serve")

    asyncio.run(_ask(_Part(), never))


def test_a_part_that_answers_LATE_refuses_nobody():
    asyncio.run(_ask(_Part(slow=0.15), {"RUNNING": 1}))


def test_a_part_that_runs_and_never_answers_is_called_busy():
    assert "busy, not gone" in str(_said(_Part(slow=9), {"RUNNING": 1}))


@pytest.mark.parametrize("states", [{"STARTING": 1}, {}, {"RUNNING": 0}])
def test_a_part_that_does_NOT_RUN_is_said_at_once(states):
    said = str(_said(_Part(slow=9), states))
    assert "not available yet" in said and "busy" not in said


@pytest.mark.parametrize("slow", [0.0, 0.12], ids=["at-once", "while-one-waits"])
def test_a_part_that_FAILS_is_not_called_busy(slow):
    told = _said(_Part(slow=slow, error=OSError("it died")), {"RUNNING": 1})
    assert "not available yet" in str(told) and "it died" in str(told.__cause__)


def test_a_Serve_that_does_not_ANSWER_keeps_nobody():
    """Its status has no time limit. The answer comes, and the few threads that a
    replica has stay free."""
    import threading

    gate, began = threading.Event(), time.monotonic()

    async def go():
        with pytest.raises(trainers.TrainerUnavailable, match="not available yet"):
            await _ask(_Part(slow=9), lambda r: gate.wait(30))
        took = time.monotonic() - began
        names = [t.name for t in threading.enumerate()]
        return took, sum(n.startswith("asyncio_") for n in names)

    try:
        took, of_the_few = asyncio.run(go())
    finally:
        gate.set()
    assert took < 1 and of_the_few == 0


# ── the door ────────────────────────────────────────────────────────────────────────

ONE = {"running": 1, "waiting": 2}


def test_NINE_callers_wait_behind_a_training_and_the_tenth_is_told():
    asyncio.run(_ask(_Part(), trainings=ONE, place=9))
    said = str(_said(_Part(), trainings=ONE, place=10))
    assert "busy, not gone: 1 training running and 2 waiting" in said
    assert "Try again" in said


def test_after_one_was_told_the_next_hear_it_AT_ONCE(monkeypatch):
    """A question for the state of the training stands behind them at the door."""

    def took():
        began = time.monotonic()
        _said(_Part(), trainings=ONE, place=10)
        return time.monotonic() - began

    first, second = took(), took()
    assert first >= 0.2 and second < 0.1
    monkeypatch.setattr(availability, "AGAIN_S", 0.05)
    time.sleep(0.06)
    assert took() >= 0.2, "later the training may be about to end again"


def test_without_a_training_everybody_waits_for_the_quick_calls():
    asyncio.run(_ask(_Part(), trainings={"running": 0, "waiting": 0}, place=30))


@pytest.mark.parametrize("what", ["a caller leaves", "the training ends"])
def test_a_SHORT_delay_refuses_nobody(what):
    began = time.monotonic()
    over = lambda: time.monotonic() - began > 0.1  # noqa: E731
    leaves = what == "a caller leaves"
    asyncio.run(
        _ask(
            _Part(),
            trainings=lambda: {"running": int(leaves or not over()), "waiting": 0},
            place=lambda: 9 if leaves and over() else 10,
        )
    )
    assert over()


def test_an_AVERAGING_holds_the_card_like_a_training():
    """Ten callers behind the averaging of a community all stayed, and nobody could ask
    for the state of a run."""
    averaging = {"running": 0, "waiting": 0, "averaging": 1}
    asyncio.run(_ask(_Part(), trainings=averaging, place=9))
    said = str(_said(_Part(), trainings=averaging, place=10))
    assert "busy, not gone: models are being averaged, and there" in said
    said = availability.busy_text({"running": 1, "waiting": 0, "averaging": 1})
    assert "1 training running and 0 waiting and models are being averaged" in said


def test_the_last_caller_does_not_wait_LONG_for_a_part_that_is_silent(monkeypatch):
    """Ten of them held the door for a minute."""
    monkeypatch.setattr(availability, "PATIENCE_S", 2.0)

    def took(place):
        began = time.monotonic()
        said = str(_said(_Part(slow=9), {"RUNNING": 1}, place=place))
        assert "busy, not gone" in said
        return time.monotonic() - began

    assert took(10) < 1 and took(9) >= 2


def test_the_words_for_several_and_for_none():
    assert "2 trainings running and 0 waiting" in availability.busy_text({"running": 2})
    assert "other calls are at work" in availability.busy_text({})


# ── the entry ───────────────────────────────────────────────────────────────────────


def _entry():
    import entry

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    app = object.__new__(cls)
    app._training_tasks = {}
    return cls, app


def test_the_entry_asks_for_its_calls_and_counts_its_callers(monkeypatch):
    cls, app = _entry()
    monkeypatch.setattr(cls, "_runtime_for", lambda self, m: _Part())
    monkeypatch.setattr(cls, "_trainings_now", lambda self: {"running": 1})

    async def call(end):
        await app._check_runtime_available("cpsam")
        await app._check_runtime_available("cpsam")  # one call may ask twice
        await end.wait()

    async def go():
        end = asyncio.Event()
        jobs = [asyncio.create_task(call(end)) for _ in range(9)]
        await asyncio.sleep(0.05)
        assert len(app._gpu_callers) == 9 and not any(j.done() for j in jobs)
        with pytest.raises(trainers.TrainerUnavailable, match="busy, not gone"):
            await call(end)
        end.set()
        await asyncio.gather(*jobs)

    asyncio.run(go())
    assert not app._gpu_callers, "a call that has ended is not counted"


@pytest.mark.parametrize("many, served", [(10, 9), (14, 9), (9, 9)])
def test_callers_that_come_in_ONE_MOMENT_are_not_all_refused(monkeypatch, many, served):
    """One script that sends ten images at once. When each counted all the others, each
    was one too many, and nearly all were refused."""
    cls, app = _entry()
    monkeypatch.setattr(cls, "_runtime_for", lambda self, m: _Part())
    end = []
    monkeypatch.setattr(cls, "_trainings_now", lambda self: {"running": int(not end)})

    async def call():
        await app._check_runtime_available("cpsam")
        while not end:
            await asyncio.sleep(0.01)

    async def go():
        jobs = [asyncio.create_task(call()) for _ in range(many)]
        await asyncio.sleep(0.6)
        end.append(1)
        return await asyncio.gather(*jobs, return_exceptions=True)

    said = asyncio.run(go())
    assert [r is None for r in said] == [i < served for i in range(many)], "in order"


def test_an_EARLY_caller_that_asks_again_keeps_its_turn(monkeypatch):
    """One call may ask twice. Later callers must not make the first one too many."""
    cls, app = _entry()
    monkeypatch.setattr(cls, "_runtime_for", lambda self, m: _Part())
    monkeypatch.setattr(cls, "_trainings_now", lambda self: {"running": 1})

    async def call(again):
        await app._check_runtime_available("cpsam")
        await asyncio.sleep(0.02)
        if again:
            began = time.monotonic()
            await app._check_runtime_available("cpsam")
            assert time.monotonic() - began < 0.1, "it stood in line with the last"
        await asyncio.sleep(0.4)

    async def go():
        jobs = [asyncio.create_task(call(i == 0)) for i in range(12)]
        return await asyncio.gather(*jobs, return_exceptions=True)

    assert [r is None for r in asyncio.run(go())] == [True] * 9 + [False] * 3


def test_the_entry_asks_whether_the_part_is_THERE(monkeypatch):
    cls, app = _entry()
    gone = _Part(error=OSError("it died"))
    monkeypatch.setattr(cls, "_runtime_for", lambda self, m: gone)
    with pytest.raises(trainers.TrainerUnavailable, match="not available yet"):
        asyncio.run(app._check_runtime_available("cpsam"))


def test_a_carried_upload_is_not_asked_at_the_door_AGAIN(monkeypatch):
    """Its caller was. Ten others may have come since."""
    cls, app = _entry()
    monkeypatch.setattr(cls, "_runtime_for", lambda self, m: _Part())
    monkeypatch.setattr(cls, "_trainings_now", lambda self: {"running": 1})

    async def go():
        app._gpu_callers = {i: True for i in range(12)}
        await carry_on.carry_on(app, "k", lambda: app._check_runtime_available("cpsam"))

    asyncio.run(go())


def test_an_upload_without_its_caller_takes_no_place_at_the_door(monkeypatch):
    cls, app = _entry()
    monkeypatch.setattr(cls, "_runtime_for", lambda self, m: _Part())

    async def go():
        end = asyncio.Event()

        async def upload():
            await app._check_runtime_available("cpsam")
            await end.wait()

        call = asyncio.create_task(carry_on.carry_on(app, "k", upload))
        await asyncio.sleep(0.02)
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
        assert app._carry_on_tasks, "it goes on"
        count = len(vars(app).get("_gpu_callers", ()))
        end.set()
        await asyncio.gather(*app._carry_on_tasks.values())
        return count

    assert asyncio.run(go()) == 0


def test_a_caller_of_contribute_and_aggregate_is_counted():
    import inspect

    cls, _ = _entry()
    for name in ("contribute", "aggregate"):
        source = inspect.getsource(getattr(cls, name))
        assert source.index("_at_the_door(self)") < source.index("carry_on(")


def test_an_averaging_is_counted_while_it_goes_on(monkeypatch):
    import entry

    cls, app = _entry()
    seen = []

    async def aggregate(self, **asked):
        seen.append(self._trainings_now().get("averaging"))
        raise OSError("it failed")

    monkeypatch.setattr(cls, "_aggregate", aggregate)
    source = __import__("inspect").getsource(cls.aggregate)
    assert "_average(self, lambda: __class__._aggregate(self, **asked))" in source
    with pytest.raises(OSError):
        asyncio.run(entry._average(app, lambda: cls._aggregate(app)))
    assert (
        seen == [1] and "averaging" not in app._trainings_now()
    ), "also after a failure"


def test_a_caller_has_its_place_BEFORE_the_part_has_answered(monkeypatch):
    cls, app = _entry()
    monkeypatch.setattr(cls, "_runtime_for", lambda self, m: _Part(slow=9))
    monkeypatch.setattr(availability, "replica_states", lambda runtime: {"RUNNING": 1})
    monkeypatch.setattr(availability, "PATIENCE_S", 0.4)

    async def go():
        call = asyncio.create_task(app._check_runtime_available("cpsam"))
        await asyncio.sleep(0.02)
        count = len(app._gpu_callers)
        call.cancel()
        return count

    assert asyncio.run(go()) == 1


def test_only_trainings_that_use_THIS_card_are_named(monkeypatch):
    import training

    _, app = _entry()
    status = {
        "a": "TRAINING",
        "b": "QUEUED",
        "c": "PREPARING",
        "d": "COMPLETED",
        "far": "TRAINING",
    }
    monkeypatch.setattr(training, "read_status", lambda i: {"status": status[i]})
    of = lambda i: "somebody-elses" if i == "far" else "cellpose"  # noqa: E731
    monkeypatch.setattr(training, "session_backend", of)

    async def go():
        app._training_tasks = {
            i: asyncio.create_task(asyncio.sleep(9 if i != "d" else 0)) for i in status
        }
        await asyncio.sleep(0.01)
        count = app._trainings_now()
        for task in app._training_tasks.values():
            task.cancel()
        return count

    assert asyncio.run(go()) == {"running": 1, "waiting": 2}


def test_every_part_and_the_entry_have_more_places_than_the_door():
    from pathlib import Path

    here = Path(availability.__file__).parent
    for name in ("entry.py", "runtime.py", "runtime_cellpose.py"):
        assert (here / name).read_text().count(
            "    max_ongoing_requests=availability.PLACES,"
        ) == 1, name
    assert availability.CROWD < 10 and availability.PLACES >= 3 * 10


# ── what Ray Serve says ─────────────────────────────────────────────────────────────


def _serve(monkeypatch, states):
    import types

    from ray import serve

    part = types.SimpleNamespace(replica_states=states)
    app = types.SimpleNamespace(deployments={"CellposeRuntime": part})
    here = types.SimpleNamespace(app_name="the-app")
    all_apps = types.SimpleNamespace(applications={"the-app": app})
    monkeypatch.setattr(serve, "status", lambda: all_apps)
    monkeypatch.setattr(serve, "get_replica_context", lambda: here)


def _as_the_entry_holds_it():
    """The app's own classes, one in the other. A stand-in without them once passed all
    tests while the live app could not read the state of a single part."""
    import types

    from bioengine._app.runtime_handle import BioEngineRuntimeHandle

    of_serve = types.SimpleNamespace(deployment_name="CellposeRuntime")
    spec = trainers.builtin_spec("cellpose")
    return trainers.BuiltinTrainer(spec, BioEngineRuntimeHandle(of_serve))


def test_what_serve_says_is_read_through_the_apps_OWN_wrappers(monkeypatch):
    from ray.serve.schema import ReplicaState

    _serve(monkeypatch, {ReplicaState.RUNNING: 1, ReplicaState.STARTING: 2})
    seen = availability.replica_states(_as_the_entry_holds_it())
    assert seen == {"RUNNING": 1, "STARTING": 2}
