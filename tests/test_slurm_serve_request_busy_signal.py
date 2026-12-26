"""The busy signals neither a short call nor a long one can slip past.

``_sample_gpu_is_busy`` reads ``nvidia-smi`` once per monitoring turn, and the
turn is 60s. That is an instantaneous reading, so a request that starts and
finishes between two samples is never observed at all — for an interactive app
that is the normal case, not an edge case, and the consequence is a GPU node
released as unused while it is in active service.

Ray Serve's ``ray_serve_deployment_request_counter_total`` is CUMULATIVE, so
such a request still leaves the count higher than it was. It rises only when a
request ENDS, so a call that is still running is asked of the replicas instead.
These cases pin both properties, the rule that combines the signals, and the
rule that a node nobody could measure is never treated as idle.

Everything is driven through stubs: no Ray, no SLURM, no GPU and no Serve
controller. The stand-in deliberately supplies the signals as collaborators,
so this file is runnable against the PRE-CHANGE ``_find_gpu_idle_nodes`` as
well — where it fails on behaviour, releasing a node the counter says is in
use, rather than failing to import.
"""

import asyncio
import enum
import itertools
import logging
import time
from types import SimpleNamespace

import pytest

from bioengine.cluster import slurm_workers as slurm_workers_module
from bioengine.cluster.slurm_workers import SlurmWorkers

logger = logging.getLogger("test")

TURN = 60  # the monitoring interval, in seconds
THRESHOLD = 300  # scale_down_threshold: idle for longer than this releases


def _node(job_id, total_gpu=1, used_cpu=16, used_gpu=1):
    return {
        "slurm_job_id": job_id,
        "total_cpu": 16,
        "used_cpu": used_cpu,
        "total_gpu": total_gpu,
        "used_gpu": used_gpu,
    }


_UNSET = object()


class _Scaler:
    """Stand-in exposing exactly what ``_find_gpu_idle_nodes`` consumes.

    ``gpu_samples`` and ``serve_totals`` are keyed by SLURM job ID.
    ``serve_totals`` holds a LIST read one entry per turn, which is how a
    request served between two turns is expressed: the entry rises while every
    GPU sample stays idle.
    """

    def __init__(self, gpu_samples, serve_totals=None, replicas=_UNSET, running=False):
        self.logger = logger
        self.scale_down_threshold = THRESHOLD
        self.scale_down_check_interval = TURN
        self.last_gpu_sample_time = time.time()
        self.gpu_idle_since = {}
        self.worker_deletion_tasks = {}
        self.enable_gpu_churn_brake = True
        self.gpu_min_power_watts = None  # no site power limit
        self.gpu_observed_busy = set()
        self.submitted_shapes = {}
        self.shape_unused_releases = {}
        self.shape_backoff_until = {}
        self.shape_backoff_logged = {}

        self.gpu_samples = gpu_samples
        self.serve_requests_seen = {}
        #: node id -> replica ids Serve places there. ``None`` models a
        #: placement that could not be read at all, which is why "not given"
        #: needs its own sentinel: passing None has to stay expressible.
        self.replicas = {"n1": {"r1": "a1"}} if replicas is _UNSET else replicas
        #: what the replicas answer to "is a request running now"
        self.running = running
        self.serve_totals = {} if serve_totals is None else dict(serve_totals)
        self.serve_reads = []

    async def _sample_gpu_is_busy(self, job_id):
        return self.gpu_samples[job_id]

    async def _serve_replicas_by_node(self):
        return self.replicas

    async def _serve_request_running(self, node_id, replicas):
        return None if replicas is None else self.running

    async def _serve_traffic_rose(self, node_id, job_id, replica_ids):
        # The real method: the baseline rule and the counter-went-backwards
        # rule are part of what is under test, not part of the harness.
        return await SlurmWorkers._serve_traffic_rose(
            self, node_id, job_id, replica_ids
        )

    async def _sample_serve_requests(self, job_id, replica_ids):
        self.serve_reads.append((job_id, frozenset(replica_ids)))
        readings = self.serve_totals.get(job_id)
        if not readings:
            return None
        return readings.pop(0)

    def _note_gpu_release(self, node_id, job_id, current_time):
        return SlurmWorkers._note_gpu_release(self, node_id, job_id, current_time)

    _worker_shape = staticmethod(SlurmWorkers._worker_shape)


async def _find(scaler, nodes):
    return await SlurmWorkers._find_gpu_idle_nodes(scaler, nodes)


def _turn(scaler):
    """Advance to the next monitoring turn without tripping the gap reset."""
    scaler.last_gpu_sample_time = time.time()


# --------------------------------------------------------------------------- #
# The headline case: a call that lives entirely between two samples
# --------------------------------------------------------------------------- #


async def test_a_call_that_began_and_ended_between_two_turns_is_still_use():
    """THE case this signal exists for, and the one the GPU sample cannot see.

    Every ``nvidia-smi`` sample reads idle, because by sampling time the call
    is over. The cumulative counter rises from 5 to 6 across the same interval,
    which is the only remaining evidence that the node was serving. The node
    must not be released, and the churn brake must count it as observed busy —
    a node in active service is precisely what the brake exists to protect.

    On the pre-change code this fails: with the GPU sample the only signal,
    the node is released once the idle clock passes the threshold.
    """
    scaler = _Scaler({"1": False}, serve_totals={"1": [5.0, 6.0]})
    nodes = {"n1": _node("1")}

    # Turn 1 establishes the baseline. A cumulative counter says nothing about
    # the past on its own, so this turn is unmeasurable and starts no clock.
    assert await _find(scaler, nodes) == set()
    assert "n1" not in scaler.gpu_idle_since

    # The call happens here, between the two turns, and is over before the
    # next sample. Backdate the clock so that if the node were treated as idle
    # it would be well past the threshold — the assertion below then separates
    # "not released yet" from "not released because it is in use".
    _turn(scaler)
    scaler.gpu_idle_since["n1"] = time.time() - (THRESHOLD + 100)

    assert await _find(scaler, nodes) == set()
    assert "n1" not in scaler.gpu_idle_since
    assert "n1" in scaler.gpu_observed_busy


async def test_a_node_with_no_traffic_and_an_idle_gpu_is_still_released():
    """The control for the case above, and the only combination that releases.

    Without it, "never released" would satisfy the previous test for the wrong
    reason — a signal stuck at busy would pass it too.
    """
    scaler = _Scaler({"1": False}, serve_totals={"1": [5.0, 5.0]})
    nodes = {"n1": _node("1")}

    assert await _find(scaler, nodes) == set()  # baseline turn
    _turn(scaler)
    scaler.gpu_idle_since["n1"] = time.time() - (THRESHOLD + 100)

    assert await _find(scaler, nodes) == {"n1"}


# --------------------------------------------------------------------------- #
# Which signal wins when they disagree
# --------------------------------------------------------------------------- #


async def test_traffic_wins_over_an_idle_gpu():
    scaler = _Scaler({"1": False}, serve_totals={"1": [1.0, 9.0]})
    nodes = {"n1": _node("1")}
    await _find(scaler, nodes)
    _turn(scaler)
    scaler.gpu_idle_since["n1"] = time.time() - (THRESHOLD + 100)

    assert await _find(scaler, nodes) == set()


async def test_a_busy_gpu_wins_over_a_counter_that_did_not_move():
    """Work on a node need not arrive through Serve at all — a Ray task holds a
    GPU without touching a replica — so power is still evidence of work."""
    scaler = _Scaler({"1": True}, serve_totals={"1": [4.0, 4.0]})
    nodes = {"n1": _node("1")}
    await _find(scaler, nodes)
    _turn(scaler)
    scaler.gpu_idle_since["n1"] = time.time() - (THRESHOLD + 100)

    assert await _find(scaler, nodes) == set()
    assert "n1" in scaler.gpu_observed_busy


# --------------------------------------------------------------------------- #
# Unmeasurable is not idle
# --------------------------------------------------------------------------- #


async def test_an_unreadable_counter_is_not_idle():
    """``None`` from the counter probe is not evidence of anything. A node whose
    counter cannot be read, with a GPU that merely looks idle, must be held."""
    scaler = _Scaler({"1": False}, serve_totals={"1": []})
    nodes = {"n1": _node("1")}
    scaler.gpu_idle_since["n1"] = time.time() - (THRESHOLD + 100)

    assert await _find(scaler, nodes) == set()
    assert "n1" not in scaler.gpu_idle_since
    # ... and it is NOT credited as busy either: an unmeasurable node must not
    # clear the churn brake any more than it may release the node.
    assert "n1" not in scaler.gpu_observed_busy


async def test_an_unreadable_placement_makes_every_node_unmeasurable():
    """If the controller cannot say which replicas run where, no node can be
    shown to have served nothing. ``None`` placement, not an empty one."""
    scaler = _Scaler({"1": False}, serve_totals={"1": [1.0, 1.0]}, replicas=None)
    nodes = {"n1": _node("1")}
    scaler.gpu_idle_since["n1"] = time.time() - (THRESHOLD + 100)

    assert await _find(scaler, nodes) == set()
    assert scaler.serve_reads == []  # no point reading a counter it cannot attribute


async def test_a_node_serve_runs_no_replicas_on_is_left_to_the_gpu_sample():
    """An EMPTY placement is a measurement, not a failure: no replica there
    means no request can have been served there. The GPU sample then decides
    alone, exactly as it did before this signal existed — otherwise adding the
    signal would freeze scale-down on every non-Serve node."""
    scaler = _Scaler({"1": False}, replicas={})
    nodes = {"n1": _node("1")}
    scaler.gpu_idle_since["n1"] = time.time() - (THRESHOLD + 100)

    assert await _find(scaler, nodes) == {"n1"}
    assert scaler.serve_reads == []


async def test_a_counter_that_went_backwards_is_unmeasurable():
    """Replicas were replaced, so the count restarted and an increment went
    with them. Lower than last time is not 'no traffic'."""
    scaler = _Scaler({"1": False}, serve_totals={"1": [9.0, 2.0]})
    nodes = {"n1": _node("1")}

    assert await _find(scaler, nodes) == set()
    _turn(scaler)
    scaler.gpu_idle_since["n1"] = time.time() - (THRESHOLD + 100)

    assert await _find(scaler, nodes) == set()
    assert "n1" not in scaler.gpu_observed_busy


async def test_the_first_reading_alone_never_releases_a_node():
    """One reading of a cumulative counter cannot say what happened before it.
    Reporting 'no traffic' from the baseline turn would credit an unobserved
    interval as idle, which is the defect this signal fixes."""
    scaler = _Scaler({"1": False}, serve_totals={"1": [7.0]})
    nodes = {"n1": _node("1")}
    scaler.gpu_idle_since["n1"] = time.time() - (THRESHOLD + 100)

    assert await _find(scaler, nodes) == set()
    assert scaler.serve_requests_seen["n1"] == 7.0


# --------------------------------------------------------------------------- #
# A gap in sampling must not lose a request
# --------------------------------------------------------------------------- #


async def test_a_sampling_gap_does_not_discard_the_counter_baseline():
    """``gpu_idle_since`` is cleared after a long gap because an instantaneous
    sample says nothing about an unobserved interval. The counter is the
    opposite: it survives the gap, and a request served during it still shows
    up. Clearing the baseline too would throw that away."""
    scaler = _Scaler({"1": False}, serve_totals={"1": [5.0, 6.0]})
    nodes = {"n1": _node("1")}
    await _find(scaler, nodes)
    assert scaler.serve_requests_seen["n1"] == 5.0

    # A gap longer than two check intervals, which trips the idle-clock reset.
    scaler.last_gpu_sample_time = time.time() - (3 * TURN)
    scaler.gpu_idle_since["n1"] = time.time() - (THRESHOLD + 100)

    assert await _find(scaler, nodes) == set()
    assert "n1" in scaler.gpu_observed_busy


# --------------------------------------------------------------------------- #
# The two probes for one node must not add up
# --------------------------------------------------------------------------- #


async def test_the_probes_for_a_node_run_concurrently():
    """Serially the probe timeouts ADD, and the sum is not merely slower.

    ``_find_gpu_idle_nodes`` clears every idle clock once a turn overruns twice
    the check interval, so a turn stretched by probe timeouts stops idle time
    accumulating at all — healthy idle nodes then never reach the threshold.
    Serial probes would lower the number of wedged nodes needed to cause that.

    This is a real concurrency assertion, not a count of calls: each probe waits
    on an event that only the LAST probe can set, so if they were awaited one
    after another the first would wait for something that cannot happen and the
    test would fail on the timeout.
    """
    both_in_flight = asyncio.Event()
    started = []

    class _Concurrent(_Scaler):
        async def _arrive(self, tag):
            started.append(tag)
            if len(started) == 3:
                both_in_flight.set()
            await asyncio.wait_for(both_in_flight.wait(), timeout=5)

        async def _sample_gpu_is_busy(self, job_id):
            await self._arrive("gpu")
            return False

        async def _sample_serve_requests(self, job_id, replica_ids):
            await self._arrive("serve")
            return 1.0

        async def _serve_request_running(self, node_id, replicas):
            await self._arrive("running")
            return False

    scaler = _Concurrent({"1": False})
    scaler.serve_requests_seen["n1"] = 1.0  # a baseline, so the read is reached

    await _find(scaler, {"n1": _node("1")})

    assert sorted(started) == ["gpu", "running", "serve"]
    assert both_in_flight.is_set()


# --------------------------------------------------------------------------- #
# A request that is still running: the counter stands still until it ends
# --------------------------------------------------------------------------- #


async def _turns(scaler, n, monkeypatch, start=1_000_000.0):
    """Run ``n`` monitoring turns on a simulated clock; the first release, or None."""
    clock = [start]
    monkeypatch.setattr(
        slurm_workers_module, "time", SimpleNamespace(time=lambda: clock[0])
    )
    scaler.last_gpu_sample_time = start
    for turn in range(1, n + 1):
        clock[0] = start + turn * TURN
        if await _find(scaler, {"n1": _node("1")}):
            return turn * TURN
    return None


async def test_a_call_that_outlasts_the_threshold_with_an_idle_gpu_keeps_its_node(
    monkeypatch,
):
    """A long call, or a training inside one, in a phase that does not use the
    GPU. The counter does not move and every GPU sample reads idle, for longer
    than the threshold. Only the replica knows. The node goes once it ends."""
    scaler = _Scaler({"1": False}, serve_totals={"1": [5.0] * 60}, running=True)

    assert await _turns(scaler, 20, monkeypatch) is None
    assert "n1" in scaler.gpu_observed_busy

    scaler.running = False
    released = await _turns(scaler, 20, monkeypatch, start=1_002_000.0)
    assert released is not None and released > THRESHOLD


async def test_without_any_call_the_node_is_still_released(monkeypatch):
    """The other half: a parked replica answers "no request", and the idle
    release keeps doing what it is for."""
    scaler = _Scaler({"1": False}, serve_totals={"1": [5.0] * 60})
    released = await _turns(scaler, 20, monkeypatch)
    assert released is not None and THRESHOLD < released <= THRESHOLD + 3 * TURN


async def test_replicas_that_cannot_say_are_not_idle_and_not_busy(monkeypatch):
    scaler = _Scaler({"1": False}, serve_totals={"1": [5.0] * 60}, running=None)
    assert await _turns(scaler, 20, monkeypatch) is None
    assert "n1" not in scaler.gpu_observed_busy


class _FakeActors:
    """``ray.get_actor`` over a dict of actor name -> ongoing count or exception."""

    def __init__(self, answers):
        self.answers = answers
        self.asked = []

    def get_actor(self, name, namespace=None):
        self.asked.append((name, namespace))
        answer = self.answers[name]  # KeyError: no such actor
        method = SimpleNamespace(remote=lambda: _FakeObjectRef(answer))
        return SimpleNamespace(get_num_ongoing_requests=method)


async def _running(monkeypatch, answers, replicas):
    fake = _FakeActors(answers)
    monkeypatch.setattr(slurm_workers_module, "ray", fake)
    scaler = SimpleNamespace(logger=logger)
    return await SlurmWorkers._serve_request_running(scaler, "n1", replicas), fake


async def test_one_running_request_on_any_replica_is_enough(monkeypatch):
    got, fake = await _running(
        monkeypatch, {"a1": 0, "a2": 1}, {"r1": "a1", "r2": "a2"}
    )
    assert got is True
    assert fake.asked == [("a1", "serve"), ("a2", "serve")]


async def test_no_running_request_takes_an_answer_from_every_replica(monkeypatch):
    replicas = {"r1": "a1", "r2": "a2"}
    assert (await _running(monkeypatch, {"a1": 0, "a2": 0}, replicas))[0] is False
    for silent in (RuntimeError("replica died"), asyncio.TimeoutError()):
        got, _ = await _running(monkeypatch, {"a1": 0, "a2": silent}, replicas)
        assert got is None
    # the actor is gone from Ray
    assert (await _running(monkeypatch, {"a1": 0}, replicas))[0] is None
    # Serve did not say which actor it is
    assert (await _running(monkeypatch, {"a1": 0}, {"r1": "a1", "r2": None}))[0] is None


async def test_a_running_request_counts_even_if_another_replica_is_silent(monkeypatch):
    got, _ = await _running(
        monkeypatch, {"a1": RuntimeError("x"), "a2": 2}, {"r1": "a1", "r2": "a2"}
    )
    assert got is True


async def test_a_starting_replica_is_not_asked_and_is_neither_busy_nor_idle(
    monkeypatch,
):
    got, fake = await _running(monkeypatch, {"a1": 0}, {"r1": "a1", "r2": ""})
    assert got is None
    assert fake.asked == [("a1", "serve")]
    # a request on another replica of the node is still evidence of use
    got, _ = await _running(monkeypatch, {"a1": 1}, {"r1": "a1", "r2": ""})
    assert got is True


async def test_a_node_whose_replica_is_still_starting_is_kept_until_it_is_ready(
    monkeypatch,
):
    """A constructor that loads a model from disk for longer than the threshold:
    no request, no counter, an idle GPU. Releasing the node would end the start
    and begin it again elsewhere. Once the replica is ready and nobody calls it,
    the ordinary idle time counts from then on."""

    class _Asks(_Scaler):
        _serve_request_running = SlurmWorkers._serve_request_running

    monkeypatch.setattr(slurm_workers_module, "ray", _FakeActors({"a1": 0}))
    scaler = _Asks(
        {"1": False}, serve_totals={"1": [0.0] * 60}, replicas={"n1": {"r1": ""}}
    )
    assert await _turns(scaler, 20, monkeypatch) is None
    # kept, but not used: starting must not clear the churn brake
    assert "n1" not in scaler.gpu_observed_busy

    scaler.replicas = {"n1": {"r1": "a1"}}
    released = await _turns(scaler, 20, monkeypatch, start=1_002_000.0)
    assert released is not None and released > THRESHOLD


async def test_no_replicas_and_no_placement_are_different_answers(monkeypatch):
    assert (await _running(monkeypatch, {}, {}))[0] is False
    assert (await _running(monkeypatch, {}, None))[0] is None


# --------------------------------------------------------------------------- #
# The counter read itself
# --------------------------------------------------------------------------- #


class _FakeObjectRef:
    def __init__(self, result):
        self.result = result

    def __await__(self):
        async def resolve():
            if isinstance(self.result, BaseException):
                raise self.result
            return self.result

        return resolve().__await__()


class _FakeRay:
    def __init__(self, result, nodes):
        self.result = result
        self._nodes = nodes
        self.options = None
        self.cancelled = []
        self.call_args = None

    def remote(self, **options):
        self.options = options

        def decorate(fn):
            def remote_call(*args):
                self.call_args = args
                return _FakeObjectRef(self.result)

            return SimpleNamespace(remote=remote_call)

        return decorate

    def nodes(self):
        return self._nodes

    def cancel(self, obj_ref, force=False):
        self.cancelled.append(obj_ref)


_NODES = [
    {
        "Alive": True,
        "MetricsExportPort": 54311,
        "Resources": {"slurm_job_id:1": 1.0, "GPU": 1.0},
    },
    {
        "Alive": True,
        "MetricsExportPort": 54312,
        "Resources": {"slurm_job_id:2": 1.0, "GPU": 1.0},
    },
]

_SERIES = (
    'ray_serve_deployment_request_counter_total{application="a",'
    'deployment="D",replica="r1",route="/"} 3.0\n'
    'ray_serve_deployment_request_counter_total{application="a",'
    'deployment="D",replica="r2",route="/"} 4.0\n'
)


async def _read(monkeypatch, result, replica_ids, job_id="1", nodes=_NODES):
    fake_ray = _FakeRay(result, nodes)
    monkeypatch.setattr(slurm_workers_module, "ray", fake_ray)
    scaler = SimpleNamespace(
        logger=logger,
        _metrics_port_for_job=lambda jid: SlurmWorkers._metrics_port_for_job(
            scaler, jid
        ),
    )
    total = await SlurmWorkers._sample_serve_requests(scaler, job_id, replica_ids)
    return total, fake_ray


async def test_only_this_nodes_replicas_are_counted(monkeypatch):
    """The join is the point: a series for a replica Serve places elsewhere must
    not be credited to this node, even if it appears in the same output."""
    total, _ = await _read(monkeypatch, _SERIES, {"r1"})
    assert total == 3.0


async def test_every_named_replica_is_summed(monkeypatch):
    total, _ = await _read(monkeypatch, _SERIES, {"r1", "r2"})
    assert total == 7.0


async def test_a_node_whose_replicas_are_all_absent_reads_zero(monkeypatch):
    """Absent is not unreadable: the endpoint answered, and the counter series
    is simply not there because nothing has been served yet."""
    total, _ = await _read(monkeypatch, "", {"r1"})
    assert total == 0.0


async def test_the_read_is_pinned_to_the_job_and_books_no_cpu(monkeypatch):
    """A node whose CPUs are fully reserved is exactly the case being measured,
    so the read must not queue behind those reservations."""
    _, fake_ray = await _read(monkeypatch, _SERIES, {"r1"})
    assert fake_ray.options["num_cpus"] == 0
    assert "slurm_job_id:1" in fake_ray.options["resources"]


async def test_the_read_uses_that_nodes_own_metrics_port(monkeypatch):
    """Route (i): the task reads its own node's agent over loopback, so the port
    is the one Ray assigned to THAT node, not to the head."""
    _, fake_ray = await _read(monkeypatch, _SERIES, {"r1"}, job_id="2")
    assert fake_ray.call_args[0] == 54312


async def test_unmeasurable_when_the_read_raises(monkeypatch):
    total, fake_ray = await _read(monkeypatch, RuntimeError("node is gone"), {"r1"})
    assert total is None
    assert len(fake_ray.cancelled) == 1


async def test_unmeasurable_when_the_node_has_no_known_metrics_port(monkeypatch):
    total, _ = await _read(monkeypatch, _SERIES, {"r1"}, job_id="9")
    assert total is None


async def test_a_dead_node_is_not_a_source_of_a_port(monkeypatch):
    dead = [dict(_NODES[0], Alive=False)]
    total, _ = await _read(monkeypatch, _SERIES, {"r1"}, nodes=dead)
    assert total is None


# --------------------------------------------------------------------------- #
# The replica -> node join
# --------------------------------------------------------------------------- #


class _Handle:
    def __init__(self, details):
        self.details = details

    class _Method:
        def __init__(self, details):
            self.details = details

        def remote(self):
            if isinstance(self.details, BaseException):
                raise self.details
            return _FakeObjectRef(self.details)

    @property
    def get_serve_instance_details(self):
        return self._Method(self.details)


async def _placement(details):
    scaler = SimpleNamespace(
        logger=logger,
        ray_cluster=SimpleNamespace(
            proxy_actor_handle=None if details is _NO_HANDLE else _Handle(details)
        ),
    )
    scaler._read_serve_details = lambda: SlurmWorkers._read_serve_details(scaler)
    return await SlurmWorkers._serve_replicas_by_node(scaler)


_NO_HANDLE = object()


def _details(*replicas):
    return {
        "applications": {
            "app": {
                "deployments": {
                    "D": {"replicas": [dict(r) for r in replicas]},
                }
            }
        }
    }


async def test_replicas_are_grouped_by_the_node_serve_reports():
    got = await _placement(
        _details(
            {"replica_id": "r1", "node_id": "nodeA", "actor_name": "a1"},
            {"replica_id": "r2", "node_id": "nodeA", "actor_name": "a2"},
            {"replica_id": "r3", "node_id": "nodeB", "actor_name": "a3"},
        )
    )
    assert got == {"nodeA": {"r1": "a1", "r2": "a2"}, "nodeB": {"r3": "a3"}}


async def test_a_starting_replica_is_told_apart_from_one_without_an_actor_name():
    """A starting replica cannot have a request, so it must not be asked: it may
    not answer while its constructor runs. A missing actor name on any other
    replica is a gap in what Serve told us, not an answer."""

    class _State(str, enum.Enum):
        STARTING = "STARTING"

    got = await _placement(
        _details(
            {
                "replica_id": "r1",
                "node_id": "n",
                "actor_name": "a",
                "state": "STARTING",
            },
            {"replica_id": "r2", "node_id": "n", "state": _State.STARTING},
            {"replica_id": "r3", "node_id": "n", "actor_name": "c", "state": "RUNNING"},
            {"replica_id": "r4", "node_id": "n", "state": "RUNNING"},
        )
    )
    assert got == {"n": {"r1": "", "r2": "", "r3": "c", "r4": None}}


async def test_an_answer_with_no_applications_is_an_empty_map_not_a_failure():
    """Serve running nothing is a valid answer, and it must stay distinct from
    a failed read — otherwise a worker with no apps deployed could never
    release a GPU node again."""
    assert await _placement({"applications": {}}) == {}


async def test_a_reply_without_the_applications_key_is_a_failure():
    """``get_serve_instance_details`` reports its own failure as ``{}``, so the
    key's ABSENCE is the only thing that distinguishes a failed read from a
    controller with no applications."""
    assert await _placement({}) is None


async def test_a_raising_controller_is_a_failure():
    assert await _placement(RuntimeError("controller is gone")) is None


async def test_no_proxy_actor_handle_is_a_failure():
    """The handle is dropped when the head node restarts. Reading that as
    'no replicas anywhere' would release every GPU node on the next turn."""
    assert await _placement(_NO_HANDLE) is None


async def test_a_replica_without_a_node_is_skipped_not_guessed():
    got = await _placement(
        {
            "applications": {
                "app": {
                    "deployments": {
                        "D": {
                            "replicas": [
                                {"replica_id": "r1", "node_id": None},
                                {"replica_id": "r2", "node_id": "nodeA"},
                            ]
                        }
                    }
                }
            }
        }
    )
    assert got == {"nodeA": {"r2": None}}


# --------------------------------------------------------------------------- #
# Several nodes in the same turn
# --------------------------------------------------------------------------- #


class _AskingScaler(_Scaler):
    """Asks the replicas of each node whether a request runs, like production."""

    _serve_request_running = SlurmWorkers._serve_request_running


@pytest.mark.parametrize(
    "order", itertools.permutations(["idle", "call", "count", "gpu", "blind"])
)
async def test_each_of_several_nodes_is_judged_by_its_own_signals(monkeypatch, order):
    """Only the idle one goes, wherever it stands among the others.

    On ``call`` a request runs, on ``count`` one ended since the last turn, on ``gpu``
    the GPU works, and the GPU of ``blind`` cannot be read.
    """
    actors = {f"a-{node}": int(node == "call") for node in order}
    monkeypatch.setattr(slurm_workers_module, "ray", _FakeActors(actors))
    totals = {node: [5.0, 5.0] for node in order}
    totals["count"] = [5.0, 6.0]
    scaler = _AskingScaler(
        {"idle": False, "call": False, "count": False, "gpu": True, "blind": None},
        serve_totals=totals,
        replicas={node: {f"r-{node}": f"a-{node}"} for node in order},
    )
    nodes = {node: _node(node) for node in order}

    assert await _find(scaler, nodes) == set()  # the first turn only sets baselines
    _turn(scaler)
    scaler.gpu_observed_busy.clear()
    for node in order:
        scaler.gpu_idle_since[node] = time.time() - (THRESHOLD + 100)

    assert await _find(scaler, nodes) == {"idle"}
    # A node that could not be read is kept, but does not count as used.
    assert scaler.gpu_observed_busy == {"call", "count", "gpu"}
