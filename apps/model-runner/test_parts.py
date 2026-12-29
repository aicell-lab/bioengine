"""A model stays loaded while it is in use: which GPU replica takes a call, and when.

The two replicas here are the real ``Turns`` with a stand-in for loading and running a
model, and the choice is the real one of the entry, through its own methods.
"""

import asyncio
import json
import threading
import time

import pytest

import entry
import parts
import runtime

_ENTRY = getattr(entry.EntryDeployment, "func_or_class", entry.EntryDeployment)
_RUNTIME = getattr(runtime.RuntimeDeployment, "func_or_class", None)

LOAD, RUN = 0.03, 0.002


class _Replica:
    """One GPU. To load a model takes 15 times as long as to run it."""

    def __init__(self, board, name, limit=0.03, pause=0.004):
        self.turns = parts.Turns(limit, pause)
        self.board, self.name = board, name
        self.loads, self.runs = [], []
        board.write(name)

    async def run(self, model, received=None):
        async with self.turns.turn(model):
            if model is None or self.turns.loaded != model:
                self.loads.append(model)
                await asyncio.sleep(LOAD)
                self.turns.loaded = model
            await asyncio.sleep(RUN)
            self.runs.append(model)
            self.board.write(self.name, model=model, model_key=model, used=time.time())


class _Handle:
    """The Ray Serve handle: goes where ``multiplexed_model_id`` says.

    But when more than six calls have gone out within 5 ms, the next one goes to another
    replica. Seen with the real one: of 10 calls at once, 3 came to the wrong replica.
    """

    def __init__(self, replicas, sent, method="predict_from_disk"):
        self.replicas, self.sent = replicas, sent
        self.method, self.part = method, None
        self.times, self.handed_back = [], []

    def __getattr__(self, name):
        other = _Handle(self.replicas, self.sent, name)
        other.times, other.handed_back = self.times, self.handed_back
        return other

    def options(self, multiplexed_model_id):
        other = _Handle(self.replicas, self.sent, self.method)
        other.part = multiplexed_model_id
        other.times, other.handed_back = self.times, self.handed_back
        return other

    async def __call__(self, rdf_path=None, only_on=None, **_):
        now = asyncio.get_running_loop().time()
        self.sent.append((self.method, self.part))
        self.times.append(now)
        replica = self.replicas.get(self.part) or next(iter(self.replicas.values()))
        if sum(now - t < 0.005 for t in self.times) > 6:
            replica = next(r for r in self.replicas.values() if r is not replica)
        if only_on and only_on != replica.name:
            self.handed_back.append(only_on)
            return parts.ELSEWHERE
        model = None
        if self.method == "predict_from_disk":
            model = parts.identity({"rdf_path": rdf_path})
        await replica.run(model)


class _Entry:
    _PARTS_DIR_NAME = _ENTRY._PARTS_DIR_NAME

    def __init__(self, tmp_path, names=("x", "y"), **turns):
        self._board = parts.Board(tmp_path / "parts")
        self._calls = parts.Calls()
        self.replicas = {n: _Replica(self._board, n, **turns) for n in names}
        self.sent = []
        self.runtime = _Handle(self.replicas, self.sent)
        self.state = {}
        for name in (
            "_dispatch_predict",
            "_choose_part",
            "_send_to",
            "_really_on",
            "_test_on_a_part",
            "_loaded_models",
        ):
            setattr(self, name, getattr(_ENTRY, name).__get__(self))

    def _read_runtime_state_file(self, request_id):
        return self.state.get(request_id)

    def _runtime_has_received(self, request_id):
        return True

    async def infer(self, model):
        await self._dispatch_predict("r", rdf_path=f"/models/{model}/rdf.yaml")

    def loads(self):
        return [len(r.loads) for r in self.replicas.values()]


def test_two_tests_at_once_use_both_replicas(tmp_path):
    e = _Entry(tmp_path)

    async def go():
        await asyncio.gather(*(e._test_on_a_part(rdf_path="/m") for _ in range(2)))

    asyncio.run(go())
    assert {part for _, part in e.sent} == {"x", "y"}


def _run(coroutine):
    """``asyncio.run`` with a clock that jumps to the next timer: exact, and at once."""
    loop = asyncio.new_event_loop()
    now = [0.0]
    select = loop._selector.select

    def jump(timeout):
        now[0] += timeout or 0
        return select(0)

    loop._selector.select, loop.time = jump, lambda: now[0]
    try:
        return loop.run_until_complete(asyncio.wait_for(coroutine, 1e6))
    finally:
        loop.close()


async def _caller(infer, model, n, longest=None):
    for _ in range(n):
        began = time.monotonic()
        await infer(model)
        if longest is not None:
            longest.append(time.monotonic() - began)
        await asyncio.sleep(0.001)


def test_two_callers_with_two_models_each_keep_a_replica(tmp_path):
    e = _Entry(tmp_path)

    async def go():
        await asyncio.gather(_caller(e.infer, "a", 25), _caller(e.infer, "b", 25))

    asyncio.run(go())
    assert e.loads() == [1, 1]


def test_three_callers_with_three_models_do_not_push_each_other_out_in_turn(
    tmp_path, monkeypatch
):
    """With the times of KTH, on the simulated clock."""

    async def at_once(call, *args):
        return call(*args)

    monkeypatch.setattr(entry.asyncio, "to_thread", at_once)
    monkeypatch.setitem(globals(), "LOAD", 28)
    monkeypatch.setitem(globals(), "RUN", 1)
    e = _Entry(tmp_path, limit=parts.LIMIT_S, pause=parts.PAUSE_S)

    async def caller(model):
        for _ in range(40):
            await e.infer(model)
            await asyncio.sleep(1.5)

    async def go():
        await asyncio.gather(*(caller(m) for m in "abc"))

    _run(go())
    # Without a home for each model it is about one load for each of the 120 calls.
    assert sum(e.loads()) <= 12


def test_the_replica_whose_model_was_used_longest_ago_gives_way(tmp_path):
    e = _Entry(tmp_path)

    async def go():
        for model in ("a", "b", "a", "c"):
            await e.infer(model)

    asyncio.run(go())
    a, b, c = (parts.identity({"rdf_path": f"/models/{m}/rdf.yaml"}) for m in "abc")
    # Which of the two empty ones is first does not matter.
    assert sorted(r.runs for r in e.replicas.values()) == sorted([[a, a], [b, c]])


def test_a_model_that_is_nowhere_does_not_wait_for_the_longer_queue(tmp_path):
    e = _Entry(tmp_path)
    state = {n: {"seen": time.time(), "used": 0} for n in "xy"}
    for _ in range(3):
        e._calls.given("x", "a")
    e._calls.given("y", "b")
    assert e._calls.choose(state, "new") == "y"


def test_many_calls_for_one_model_use_both_replicas(tmp_path):
    e = _Entry(tmp_path)

    async def go():
        await e.infer("a")
        await asyncio.gather(*(e.infer("a") for _ in range(16)))

    asyncio.run(go())
    assert e.loads() == [1, 1]
    assert min(len(r.runs) for r in e.replicas.values()) >= 5


def test_many_calls_at_once_do_not_push_out_the_model_of_another_caller(tmp_path):
    e = _Entry(tmp_path, limit=1)

    async def many():
        await asyncio.sleep(3 * LOAD)
        for _ in range(4):
            await asyncio.gather(*(e.infer("a") for _ in range(8)))

    async def go():
        await e.infer("a")
        await asyncio.gather(many(), _caller(e.infer, "b", 40))

    asyncio.run(go())
    assert e.runtime.handed_back  # or this has tested nothing
    assert e.loads() == [1, 1]


def test_a_call_that_no_replica_takes_by_name_is_taken_by_any(tmp_path):
    e = _Entry(tmp_path)
    e._board.write("gone")
    e._calls.given("x", "a")
    e._calls.given("y", "a")
    asyncio.run(e.infer("b"))
    assert [part for _, part in e.sent] == ["gone"] * len(parts.ASK_AGAIN_S) + [None]
    assert sum(e.loads()) == 1


def test_a_test_counts_like_an_inference(tmp_path):
    e = _Entry(tmp_path)

    async def go():
        test = asyncio.ensure_future(e._test_on_a_part(rdf_path="/m/rdf.yaml"))
        await asyncio.sleep(RUN)
        await e.infer("a")
        await test

    asyncio.run(go())
    assert sorted(method for method, _ in e.sent) == ["predict_from_disk", "test"]
    assert {part for _, part in e.sent} == {"x", "y"}
    assert e._calls.open("x") == e._calls.open("y") == 0


# --- the order in one replica --------------------------------------------------


def _order(turns, calls, hold=0.0):
    """Run ``calls`` = (start, model); each model as it ran, and how long it waited."""
    ran = []

    async def one(start, model):
        await asyncio.sleep(start)
        clock = asyncio.get_running_loop().time
        asked = clock()
        async with turns.turn(model):
            ran.append((model, clock() - asked))
            turns.loaded = model
            await asyncio.sleep(hold)

    async def go():
        await asyncio.gather(*(one(*c) for c in calls))

    _run(go())
    return ran


def test_waiting_calls_for_the_loaded_model_go_first():
    calls = [(0, "a"), (1, "b"), (2, "a"), (3, "b"), (4, "a")]
    ran = _order(parts.Turns(100, 0), calls, hold=10)
    assert [m for m, _ in ran] == ["a", "a", "a", "b", "b"]


def test_nobody_waits_longer_than_the_limit_behind_the_loaded_model():
    """Counted from the arrival of the waiting call, not from the last change."""
    calls = [(i, "a") for i in range(200)] + [(50.5, "b")]
    ran = _order(parts.Turns(30, 3), calls, hold=1.5)
    waited = next(w for m, w in ran if m == "b")
    assert 30 <= waited <= 31.5  # the limit, and the run that was under way


def test_a_replica_waits_a_moment_for_the_next_image_of_the_same_caller():
    calls = [(0, "a"), (0.5, "b"), (3, "a"), (6, "a")]
    ran = _order(parts.Turns(30, 3), calls, hold=1)
    assert ran == [("a", 0), ("a", 0), ("a", 0), ("b", 9.5)]


def test_and_then_gives_way():
    ran = _order(parts.Turns(30, 3), [(0, "a"), (0.5, "b")], hold=1)
    assert ran == [("a", 0), ("b", 3.5)]


def test_the_moment_does_not_make_the_limit_longer():
    ran = _order(parts.Turns(5, 3), [(0, "a"), (0.5, "b")], hold=4)
    assert ran == [("a", 0), ("b", 5)]


def test_the_moment_is_not_waited_when_the_model_was_used_long_ago():
    assert _order(parts.Turns(30, 3), [(0, "a"), (60, "b")], hold=1)[1] == ("b", 0)


def test_a_call_without_a_model_has_its_turn_too():
    """A test of a model needs an empty GPU, so it never fits what is loaded."""
    calls = [(i, "a") for i in range(100)] + [(10.5, None)]
    ran = _order(parts.Turns(30, 3), calls, hold=1.5)
    assert next(w for m, w in ran if m is None) <= 31.5


@pytest.mark.parametrize("when", ["waiting", "running"])
def test_a_cancelled_call_does_not_block_the_replica(when):
    turns = parts.Turns(1, 0)

    async def hold(model, seconds):
        async with turns.turn(model):
            await asyncio.sleep(seconds)

    async def go():
        first = asyncio.ensure_future(hold("a", 20))
        await asyncio.sleep(2)
        second = asyncio.ensure_future(hold("b", 20))
        await asyncio.sleep(2)
        (second if when == "waiting" else first).cancel()
        await hold("c", 0)
        await asyncio.gather(first, second, return_exceptions=True)
        assert not turns.locked() and not turns._waiting

    _run(go())


def test_a_call_that_is_cancelled_as_its_turn_comes_is_left_out():
    turns = parts.Turns(1, 0)

    async def hold(model):
        async with turns.turn(model):
            return model

    async def go():
        async with turns.turn("a"):
            second = asyncio.ensure_future(hold("b"))
            third = asyncio.ensure_future(hold("c"))
            await asyncio.sleep(1)
            second.cancel()  # and the GPU is free before it hears of it
        assert await third == "c"

    _run(go())


def test_an_error_in_a_call_frees_the_gpu():
    turns = parts.Turns(1, 0)

    async def go():
        with pytest.raises(ValueError):
            async with turns.turn("a"):
                raise ValueError
        async with turns.turn("b"):
            pass

    _run(go())


# --- the choice of the entry ---------------------------------------------------


def _state(x=None, y=None, used=(2, 1)):
    now = time.time()
    return {
        "x": {"seen": now, "model_key": x, "used": used[0]},
        "y": {"seen": now, "model_key": y, "used": used[1]},
    }


def test_tests_go_to_the_part_with_the_fewest_calls():
    """A test leaves nothing loaded, so there is no reason to follow another test."""
    calls, chosen = parts.Calls(), []
    for _ in range(6):
        chosen.append(calls.choose(_state(x="a", y="b"), None))
        calls.given(chosen[-1], None)
    assert chosen == ["y", "x", "y", "x", "y", "x"]


@pytest.mark.parametrize("model", ["c", None])
def test_an_empty_gpu_is_used_before_one_with_a_model(model):
    """As after a test, which was the last to use it."""
    now = time.time()
    assert parts.Calls().choose(_state(x="a", used=(now - 60, now)), model) == "y"


def test_a_test_does_not_wait_behind_another_one():
    calls = parts.Calls()
    calls.given("x", None)
    calls.given("y", "b")
    calls.given("y", "b")
    assert calls.choose(_state(), None) == "y"


def test_a_part_on_which_models_fail_is_not_the_first_to_be_chosen():
    """It is always empty, so each new model would go there."""
    now, calls = time.time(), parts.Calls()
    state = _state(y="b", used=(now, now))
    state["x"]["failed_at"] = now - 10
    for _ in range(parts.FAILED_CALLS):
        assert calls.choose(state, "new") == "y"
        calls.given("y", "b")
    assert calls.choose(state, "new") == "x"  # it is not left out for good
    state["x"]["failed_at"] = now - parts.FAILED_S - 1
    assert parts.Calls().choose(state, "new") == "x"


def test_a_model_does_not_go_home_behind_a_test():
    calls = parts.Calls()
    calls.given("x", "a")
    calls.done("x", "a")
    calls.given("x", None)
    calls.given("y", "b")
    calls.done("y", "b")
    assert calls.choose(_state(x="a", y="b"), "a") == "y"
    calls.done("x", None)
    assert calls.choose(_state(y="b"), "a") == "x"


@pytest.mark.parametrize(
    "ago, y_calls, chosen", [(1, 0, "x"), (60, 0, "y"), (60, 1, "x")]
)
def test_many_calls_of_one_caller_do_not_push_out_a_model_in_use(ago, y_calls, chosen):
    calls = parts.Calls()
    for _ in range(8):
        calls.given("x", "a")
    for _ in range(y_calls):
        calls.given("y", "b")
    now = time.time()
    assert calls.choose(_state(x="a", y="b", used=(now, now - ago)), "a") == chosen


def test_but_when_its_part_is_full_a_call_goes_to_the_other():
    calls = parts.Calls()
    now = time.time()
    state = _state(x="a", y="b", used=(now, now))
    for _ in range(parts.MAX_CALLS):
        assert calls.choose(state, "a") == "x"
        calls.given("x", "a")
    assert calls.choose(state, "a") == "y"


def test_a_part_is_full_when_ray_serve_says_so():
    assert runtime.RuntimeDeployment.max_ongoing_requests == parts.MAX_CALLS


def test_nothing_follows_a_call_that_waits_behind_a_test():
    """The model of that call is not loaded, and the test may take minutes."""
    calls = parts.Calls()
    now = time.time()
    state = _state(x="c", y="b", used=(now - 60, now))
    calls.given("x", None)
    calls.given("x", "a")
    for _ in range(8):
        assert calls.choose(state, "a") == "y"
        calls.given("y", "a")


def test_a_free_part_is_better_than_one_with_a_test_on_a_tie():
    calls = parts.Calls()
    calls.given("x", None)
    calls.given("y", "b")
    assert calls.choose(_state(used=(1, 2)), "a") == "y"
    calls.given("y", None)
    assert calls.choose(_state(used=(1, 2)), "a") == "x"  # a test on both


def test_a_new_entry_replica_finds_the_loaded_model():
    assert parts.Calls().choose(_state(x="a", y="b"), "a") == "x"


def test_what_is_under_way_counts_more_than_what_is_loaded():
    """``x`` still has ``a``, but a call for ``b`` is on its way there."""
    calls = parts.Calls()
    calls.given("x", "b")
    assert calls.choose(_state(x="a"), "a") == "y"


def test_a_model_does_not_go_home_to_a_much_longer_queue():
    calls = parts.Calls()
    calls.given("x", "a")
    for _ in range(parts.HOME_CALLS - 1):
        calls.given("x", "b")
    assert calls.choose(_state(), "a") == "x"
    calls.given("x", "b")
    assert calls.choose(_state(), "a") == "y"


# --- the real GPU replica ------------------------------------------------------


class _Proc:
    def poll(self):
        return None


@pytest.fixture
def replica(tmp_path, monkeypatch):
    """The real ``predict_from_disk`` and ``test``; only the child is a stand-in."""
    monkeypatch.setenv("HOME", str(tmp_path))
    r = object.__new__(_RUNTIME)
    r._gpu_lock, r._gpu_unusable, r._part, r._warm = parts.Turns(), None, "x", None
    r._get_memory_usage = lambda: (0, 0)
    r._get_accelerator_name = lambda: None
    r.loads = []

    def spawn(key, rdf_path, *_):
        r.loads.append(parts.model_name(rdf_path))
        time.sleep(0.05)
        r._warm = {"proc": _Proc(), "key": key}

    r._spawn_warm = spawn
    r._evict_warm = lambda: setattr(r, "_warm", None)
    r._send_predict = lambda *_: None
    r._test = lambda *_: {"status": "passed"}
    r._run_inference_smoke_test = lambda *_: {"status": "passed", "error": None}

    async def infer(request, model):
        (tmp_path / _RUNTIME._INFERENCE_DIR_NAME / request / "input").mkdir(
            parents=True
        )
        rdf = tmp_path / "models" / model / "rdf.yaml"
        rdf.parent.mkdir(parents=True, exist_ok=True)
        rdf.write_text("{}")
        await r.predict_from_disk(request, str(rdf))
        return parts.identity({"rdf_path": str(rdf)})

    r.infer = infer
    r.board = parts.Board(tmp_path / _RUNTIME._PARTS_DIR_NAME)
    return r


def test_the_replica_says_what_it_has_and_which_call_is_there(replica, tmp_path):
    key = asyncio.run(replica.infer("r1", "sheep"))
    said = replica.board.read()["x"]
    assert (said["model"], said["model_key"]) == ("sheep", key)
    assert time.time() - said["used"] < 5
    folder = tmp_path / _RUNTIME._INFERENCE_DIR_NAME / "r1"
    assert json.loads((folder / "state.json").read_text())["part"] == "x"


def test_the_replica_says_which_environment_is_loaded(replica, tmp_path):
    """The entry must not remove it. After the model it is free again."""
    replica._ensure_alt_venv = lambda name: "/python"

    async def go():
        await replica.infer("r1", "sheep")
        rdf = str(tmp_path / "models" / "sheep" / "rdf.yaml")
        (tmp_path / _RUNTIME._INFERENCE_DIR_NAME / "r2" / "input").mkdir(parents=True)
        await replica.predict_from_disk("r2", rdf, python_env="own:abc")
        assert replica.board.read()["x"]["python_env"] == "own:abc"
        await replica.infer("r3", "sheep")

    asyncio.run(go())
    assert replica.board.read()["x"]["python_env"] is None


def test_an_environment_is_in_use_from_the_start_of_the_load(replica, tmp_path):
    """A load can take minutes, and a cancelled request no longer protects it."""
    replica._ensure_alt_venv = lambda name: "/python"
    load, seen = replica._spawn_warm, []

    def spawn(*args):
        seen.append(replica.board.read()["x"]["python_env"])
        load(*args)

    replica._spawn_warm = spawn

    async def go():
        await replica.infer("r1", "sheep")
        rdf = str(tmp_path / "models" / "sheep" / "rdf.yaml")
        (tmp_path / _RUNTIME._INFERENCE_DIR_NAME / "r2" / "input").mkdir(parents=True)
        await replica.predict_from_disk("r2", rdf, python_env="own:abc")

    asyncio.run(go())
    assert seen == [None, "own:abc"]


def test_the_replica_runs_the_waiting_calls_of_its_model_first(replica):
    """The first load ends only when all the others wait, however slow this machine is."""
    load, all_wait = replica._spawn_warm, threading.Event()

    def spawn(*args):
        assert all_wait.wait(30)
        load(*args)

    replica._spawn_warm = spawn
    replica._gpu_lock = turns = parts.Turns(30, 0)

    async def go():
        calls = []
        for i, model in enumerate(["a", "b", "a", "b", "a"]):
            calls.append(asyncio.ensure_future(replica.infer(f"r{i}", model)))
            while not turns.locked() or len(turns._waiting) < i:
                await asyncio.sleep(0.001)
        all_wait.set()
        await asyncio.gather(*calls)

    asyncio.run(asyncio.wait_for(go(), 60))
    assert replica.loads == ["a", "b"]


def test_a_replica_hands_back_what_is_meant_for_another_one(replica, tmp_path):
    async def go():
        assert (
            await replica.predict_from_disk("r", "/m", only_on="y") == parts.ELSEWHERE
        )
        assert await replica.test("/m", only_on="y") == parts.ELSEWHERE

    asyncio.run(go())
    assert not replica.loads and replica.board.read() == {}
    assert not (tmp_path / _RUNTIME._INFERENCE_DIR_NAME).exists()


def test_a_test_leaves_no_model_loaded(replica, tmp_path):
    async def go():
        await replica.infer("r1", "a")
        await replica.test(str(tmp_path / "models" / "a" / "rdf.yaml"))

    asyncio.run(go())
    assert replica._gpu_lock.loaded is None
    assert replica.board.read()["x"]["model_key"] is None


def test_a_child_that_is_gone_leaves_no_model_loaded(replica):
    def dies(*_):
        replica._warm = None
        raise RuntimeError("the child died")

    async def go():
        await replica.infer("r1", "a")
        replica._send_predict = dies
        with pytest.raises(RuntimeError, match="the child died"):
            await replica.infer("r2", "a")

    asyncio.run(go())
    assert replica._gpu_lock.loaded is None
    assert replica.board.read()["x"]["model_key"] is None


def test_the_replica_shows_at_each_health_check_that_it_lives(replica):
    replica._write_board("a", 1.0)
    file = replica.board.folder / "x.json"
    file.unlink()
    asyncio.run(replica._report_an_unusable_gpu())
    assert replica.board.read()["x"]["model"] == "a"


# --- what the entry knows ------------------------------------------------------


def test_without_names_ray_serve_chooses_as_before(tmp_path):
    e = _Entry(tmp_path, names=("x",))
    (tmp_path / "parts" / "x.json").unlink()
    asyncio.run(e.infer("a"))
    assert e.sent == [("predict_from_disk", None)]


def test_a_replica_that_is_silent_is_not_chosen(tmp_path, monkeypatch):
    board = parts.Board(tmp_path)
    board.write("old", model_key="a", used=1)
    board.write("new")
    text = json.loads((tmp_path / "old.json").read_text())
    text["seen"] -= parts.SILENT_S + 1
    (tmp_path / "old.json").write_text(json.dumps(text))
    (tmp_path / "broken.json").write_text("{")
    assert list(board.read()) == ["new"]


def test_a_call_that_comes_to_another_replica_is_counted_there(tmp_path):
    e = _Entry(tmp_path)
    e.state["r"] = {"runtime_received_at": 1.0, "part": "y"}
    e._calls.given("x", "a")
    assert e._really_on("x", "r", "a") == "y"
    assert (e._calls.open("x"), e._calls.open("y")) == (0, 1)
    old = {n: {"seen": time.time() - 1} for n in "xy"}
    assert e._calls.choose(old, "b") == "y"
    new = {n: {"seen": time.time() + 1} for n in "xy"}
    assert e._calls.choose(new, "b") == "x"


def test_the_entry_looks_where_each_call_has_come(tmp_path):
    e = _Entry(tmp_path)
    chosen = e._calls.choose(e._board.read(), "a")
    e.state["r"] = {"part": "z"}  # a replica that the entry did not choose
    asyncio.run(e.infer("a"))
    assert e.sent[0][1] == chosen
    assert list(e._calls._gone) == [chosen]
    assert e._calls.open("z") == e._calls.open(chosen) == 0


def test_the_status_names_the_loaded_models(tmp_path):
    e = _Entry(tmp_path)
    e._board.write("x", model="famous-sheep", model_key="k", used=1)
    e._calls.given("x", "k")
    assert asyncio.run(e._loaded_models()) == [
        {"model": "famous-sheep", "calls": 1},
        {"model": None, "calls": 0},
    ]


@pytest.mark.parametrize("position, started", [(2, False), (0, False), (0, True)])
def test_a_waiting_request_says_how_long_others_may_go_first(position, started):
    """Also the next one, while the GPU waits for the caller of its loaded model."""
    e = object.__new__(_ENTRY)
    e._run_queue_position = lambda job: position
    e._env_queue_position = lambda job: None
    said = {"runtime_received_at": 1.0, "part": "x"}
    if started:
        said["runtime_started_at"] = 2.0
    e._read_runtime_state_file = lambda request_id: said
    job = dict.fromkeys(
        "model_download_ts env_setup_ts running_ts completed_at run_started_ts "
        "env_started_ts started_at result error".split()
    )
    run = e._infer_job_progress({**job, "job_id": "r", "state": "running"})["stages"][
        "run"
    ]
    assert run["queue_position"] == position
    assert run["start"] == (2.0 if started else None)
    assert run.get("others_first_max_s") == (None if started else parts.LIMIT_S)


def test_the_status_does_not_name_a_model_that_is_not_public():
    assert parts.model_name("/h/models/famous-sheep/rdf.yaml") == "famous-sheep"
    assert parts.model_name("/h/models/.ws-lab-secret/rdf.yaml") == "not a public model"


def test_every_setting_that_reloads_a_model_makes_another_identity():
    base = dict(rdf_path="/m/a/rdf.yaml", remote_modified=1, overrides={})
    assert parts.identity(base) == parts.identity(dict(base, overrides=None))
    assert parts.identity(base) == parts.identity(dict(base, sample_id="other"))
    for change in (
        {"rdf_path": "/m/b/rdf.yaml"},
        {"remote_modified": 2},
        {"weights_format": "onnx"},
        {"default_blocksize_parameter": 3},
        {"overrides": {"x": {"y": 1}}},
        {"python_env": "cellpose3"},
    ):
        assert parts.identity(base) != parts.identity(dict(base, **change)), change


def test_a_replica_with_an_unusable_gpu_takes_its_name_away(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    r = object.__new__(_RUNTIME)
    r._gpu_lock, r._gpu_unusable, r._part = parts.Turns(), None, "x"
    board = parts.Board(tmp_path / _RUNTIME._PARTS_DIR_NAME)
    r._gpu_lock.loaded = "k"
    r._write_board("a", 5.0)
    assert board.read()["x"]["model_key"] == "k"
    r._write_board()
    assert board.read()["x"]["used"] == 5.0
    r._gpu_unusable = "broken"
    r._write_board()
    assert board.read() == {}


def test_both_sides_use_the_same_folder():
    assert _RUNTIME._PARTS_DIR_NAME == _ENTRY._PARTS_DIR_NAME
