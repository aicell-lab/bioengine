"""There, busy, or not running: what a caller waits for and what it is told.

That Ray Serve tells a full part from one that starts, in 0.03 s and without a place in
the part, was measured with real Serve: STARTING against RUNNING, no answer in both."""

from __future__ import annotations

import asyncio

import pytest

import availability
import trainers


class _Part:
    """Answers after *after* seconds, or raises."""

    def __init__(self, after=0.0, error=None):
        self.after, self.error, self.asked = after, error, 0

    async def ping(self):
        self.asked += 1
        await asyncio.sleep(self.after)
        if self.error:
            raise self.error
        return {"status": "ok"}


@pytest.fixture(autouse=True)
def short(monkeypatch):
    monkeypatch.setattr(availability, "QUICK_S", 0.03)
    monkeypatch.setattr(availability, "PATIENCE_S", 0.15)


def _check(part, states, trainings=None, calls=1):
    asked = []

    def serve_says(runtime):
        asked.append(runtime)
        return states

    out = asyncio.run(
        availability.check(
            part, lambda: trainings or {}, lambda: calls, states=serve_says
        )
    )
    return out, asked


def test_a_part_that_answers_is_not_looked_up():
    _, asked = _check(_Part(), None)
    assert asked == []


def test_a_part_that_answers_LATE_refuses_nobody():
    part = _Part(after=0.1)
    _check(part, {"RUNNING": 1})
    assert part.asked == 1, "the same question waits on; a second one takes a place too"


@pytest.mark.parametrize(
    "trainings, words",
    [
        ({"running": 1, "waiting": 2}, "1 training running and 2 waiting"),
        ({"running": 2, "waiting": 0}, "2 trainings running and 0 waiting"),
        ({}, "other calls are at work"),
    ],
)
def test_a_part_that_is_FULL_is_called_busy(trainings, words):
    with pytest.raises(trainers.TrainerUnavailable) as told:
        _check(_Part(after=9), {"RUNNING": 1}, trainings)
    said = str(told.value)
    assert "busy, not gone" in said and words in said and "Try again" in said
    assert "not running" not in said


def test_with_MANY_calls_at_work_the_next_is_not_kept_waiting():
    """It would take the last places of the app, and quick questions wait behind it."""
    late = _Part(after=0.1)
    _check(late, {"RUNNING": 1}, calls=availability.CROWD)
    with pytest.raises(trainers.TrainerUnavailable, match="busy, not gone"):
        _check(late, {"RUNNING": 1}, calls=availability.CROWD + 1)
    _check(_Part(), {"RUNNING": 1}, calls=99)  # a part that answers takes everybody


def test_the_entry_counts_the_calls_that_are_here_for_the_GPU(monkeypatch):
    import entry

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    app = object.__new__(cls)
    monkeypatch.setattr(cls, "_runtime_for", lambda self, m: _Part())
    seen = []

    async def one(hold):
        await app._check_runtime_available("cpsam")
        await app._check_runtime_available("cpsam")  # one call may ask twice
        seen.append(len(app._gpu_calls))
        await hold.wait()

    async def go():
        hold = asyncio.Event()
        jobs = [asyncio.create_task(one(hold)) for _ in range(3)]
        await asyncio.sleep(0.05)
        hold.set()
        await asyncio.gather(*jobs)
        await asyncio.sleep(0)
        return len(app._gpu_calls)

    assert asyncio.run(go()) == 0, "a call that has ended is not counted"
    assert max(seen) == 3


@pytest.mark.parametrize("states", [{"STARTING": 1}, {}, None, {"RUNNING": 0}])
def test_a_part_that_does_NOT_RUN_is_said_at_once(states):
    with pytest.raises(trainers.TrainerUnavailable, match="not available yet") as told:
        _check(_Part(after=9), states)
    assert "busy" not in str(told.value)


def test_a_part_that_FAILS_is_not_called_busy():
    with pytest.raises(trainers.TrainerUnavailable, match="not available yet") as told:
        _check(_Part(error=OSError("gone")), {"RUNNING": 1})
    assert isinstance(told.value.__cause__, OSError)


def test_the_entry_counts_its_own_trainings(monkeypatch):
    import entry
    import training

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    app = object.__new__(cls)
    status = {"a": "TRAINING", "b": "QUEUED", "c": "PREPARING", "d": "COMPLETED"}
    monkeypatch.setattr(training, "read_status", lambda i: {"status": status[i]})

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


def test_a_state_that_cannot_be_read_is_given_up_and_not_an_error(monkeypatch):
    assert availability.replica_states(object()) is None
    _serve(monkeypatch, {})
    assert availability.replica_states(_as_the_entry_holds_it()) == {}


def test_a_part_that_breaks_WHILE_one_waits_is_not_called_busy():
    with pytest.raises(trainers.TrainerUnavailable, match="not available yet") as told:
        _check(_Part(after=0.08, error=OSError("it died")), {"RUNNING": 1})
    assert "it died" in str(told.value.__cause__)


def test_every_call_of_the_entry_goes_through_it(monkeypatch):
    import entry

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    app = object.__new__(cls)
    app._training_tasks = {}
    monkeypatch.setattr(cls, "_runtime_for", lambda self, m: _Part(after=9))
    monkeypatch.setattr(availability, "replica_states", lambda r: {"RUNNING": 1})
    monkeypatch.setattr(availability.check, "__defaults__", (lambda r: {"RUNNING": 1},))
    with pytest.raises(trainers.TrainerUnavailable, match="busy, not gone"):
        asyncio.run(app._check_runtime_available("cpsam"))


def test_the_entry_has_places_for_its_OWN_calls_beside_the_ten_callers():
    """`stay_awake` holds one for 15 s while a training runs."""
    import inspect

    import entry

    source = inspect.getsource(entry)
    places = int(source.split("max_ongoing_requests=")[1].split(",")[0])
    assert places >= 10 + 2 and availability.CROWD < 10
