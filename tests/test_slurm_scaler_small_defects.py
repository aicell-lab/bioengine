"""Four faults of the SLURM scaler that stay unseen until a site is busy or slow.

* One failed read of ``squeue`` or Ray cancelled a job that had waited in the queue.
* A job that ran without ever joining Ray held its GPU until its time limit.
* ``min_workers`` was not kept when several nodes were idle in the same turn.
* An answer of Ray in an unknown form broke every read of the cluster status.
"""

import asyncio
import itertools
import logging
import sys
import time
from types import ModuleType, SimpleNamespace

import pytest

from bioengine.cluster import proxy_actor as proxy_actor_module
from bioengine.cluster import slurm_workers as slurm_workers_module
from bioengine.cluster.slurm_workers import (
    CANCEL_ATTEMPTS,
    CANCEL_RETRY_SECONDS,
    WORKER_JOIN_LIMIT_SECONDS,
    SlurmWorkers,
)

logger = logging.getLogger("slurm-small-defects")


# --------------------------------------------------------------------------- #
# A job on its way into the cluster
# --------------------------------------------------------------------------- #

QUEUED = {"7": {"state": "PENDING", "runtime": "0:00"}}
RUNNING = {"7": {"state": "RUNNING", "runtime": "0:20"}}
JOINED = {"nodes": {"n7": {"slurm_job_id": "7"}}}
EMPTY = {"nodes": {}}


def _clock(seconds):
    return f"{seconds // 60}:{seconds % 60:02d}"


def _run_for(seconds, state="RUNNING"):
    return {"7": {"state": state, "runtime": _clock(seconds)}}


async def _add(monkeypatch, turns, cancel_answers=()):
    """Run the real ``_add_worker`` over ``turns``, each (SLURM's jobs, Ray's nodes).

    Returns the node and the attempts to cancel. ``cancel_answers`` are what the first
    attempts raise or return; after them it works.
    """
    turns = iter(turns)
    now = {}
    cancelled = []

    answers = iter(cancel_answers)

    async def next_turn(seconds):
        if seconds == CANCEL_RETRY_SECONDS:
            return
        try:
            now["jobs"], now["nodes"] = next(turns)
        except StopIteration:
            raise asyncio.CancelledError("the test is out of turns") from None

    def answer(name):
        async def read():
            if isinstance(now[name], Exception):
                raise now[name]
            return now[name]

        return read

    async def submit(script, delete_script):
        return "7"

    async def cancel(job_ids):
        cancelled.extend(job_ids)
        answer = next(answers, job_ids)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(
        slurm_workers_module, "asyncio", SimpleNamespace(**vars(asyncio))
    )
    monkeypatch.setattr(slurm_workers_module.asyncio, "sleep", next_turn)
    w = SlurmWorkers.__new__(SlurmWorkers)
    w.logger = logger
    w.default_num_gpus, w.default_num_cpus = 1, 8
    w.default_mem_in_gb_per_cpu, w.default_time_limit = 4, "1:00:00"
    w.further_slurm_args = []
    w.submitted_shapes, w.submitted_accounts, w.refusals = {}, {}, {}
    w.worker_creation_tasks = set()
    w._create_sbatch_script = lambda **kwargs: "script"
    w._submit_job = submit
    w._cancel_jobs = cancel
    w._get_jobs = answer("jobs")
    w.ray_cluster = SimpleNamespace(_get_cluster_state_bounded=answer("nodes"))
    return await w._add_worker(), cancelled


@pytest.mark.parametrize(
    "bad_turn",
    [
        (RuntimeError("squeue: socket timed out"), EMPTY),
        (QUEUED, TimeoutError("Ray did not answer")),
    ],
    ids=["squeue", "ray"],
)
async def test_a_failed_read_does_not_cancel_a_waiting_job(monkeypatch, bad_turn):
    turns = [(QUEUED, EMPTY), bad_turn, bad_turn, (RUNNING, JOINED)]
    assert await _add(monkeypatch, turns) == ("n7", [])


async def test_a_job_that_is_gone_is_still_given_up(monkeypatch):
    node, cancelled = await _add(monkeypatch, [(QUEUED, EMPTY), ({}, EMPTY)])
    assert (node, cancelled) == (None, ["7"])


async def test_a_job_that_never_joins_is_cancelled(monkeypatch, caplog):
    late = _run_for(WORKER_JOIN_LIMIT_SECONDS + 1)
    with caplog.at_level(logging.ERROR):
        node, cancelled = await _add(monkeypatch, [(RUNNING, EMPTY), (late, EMPTY)])
    assert (node, cancelled) == (None, ["7"])
    assert "without joining the Ray cluster" in caplog.text


@pytest.mark.parametrize(
    "turn",
    [
        (_run_for(WORKER_JOIN_LIMIT_SECONDS), EMPTY),
        (_run_for(WORKER_JOIN_LIMIT_SECONDS + 1, "PENDING"), EMPTY),
        (_run_for(WORKER_JOIN_LIMIT_SECONDS + 1, "CONFIGURING"), EMPTY),
        ({"7": {"state": "RUNNING", "runtime": "INVALID"}}, EMPTY),
        # Ray did not answer, so nobody knows whether the job has joined.
        (_run_for(WORKER_JOIN_LIMIT_SECONDS + 1), TimeoutError()),
    ],
    ids=["at-the-limit", "queued", "configuring", "no-runtime", "ray-silent"],
)
async def test_a_job_is_not_given_up_early(monkeypatch, turn):
    joined = (_run_for(WORKER_JOIN_LIMIT_SECONDS + 5), JOINED)
    assert await _add(monkeypatch, [turn, joined]) == ("n7", [])


GIVEN_UP = [(_run_for(WORKER_JOIN_LIMIT_SECONDS + 1), EMPTY)]


async def test_a_given_up_job_is_cancelled_again_if_slurm_did_not_answer(monkeypatch):
    """One failed read of the queue would leave it with its GPU, and unwatched."""
    failures = [RuntimeError("squeue: socket timed out")] * 2
    assert await _add(monkeypatch, GIVEN_UP, failures) == (None, ["7"] * 3)


async def test_a_job_that_is_gone_is_not_cancelled_again(monkeypatch):
    assert await _add(monkeypatch, GIVEN_UP, [ValueError()]) == (None, ["7"])


async def test_a_job_still_listed_after_the_cancel_is_cancelled_again(monkeypatch):
    """SLURM took the cancel, but the job outlived the grace period."""
    assert await _add(monkeypatch, GIVEN_UP, [[], []]) == (None, ["7"] * 3)


async def test_no_result_for_a_job_that_is_gone_is_enough(monkeypatch):
    turns = [(QUEUED, EMPTY), ({}, EMPTY)]
    assert await _add(monkeypatch, turns, [[]] * 3) == (None, ["7"])


async def test_a_job_that_cannot_be_cancelled_is_named(monkeypatch, caplog):
    failures = [RuntimeError("socket timed out")] * (CANCEL_ATTEMPTS + 5)
    with caplog.at_level(logging.ERROR):
        _, attempts = await _add(monkeypatch, GIVEN_UP, failures)
    assert len(attempts) == CANCEL_ATTEMPTS
    assert "scancel 7" in caplog.text


async def test_an_outage_is_logged_once(monkeypatch, caplog):
    bad = [(RuntimeError("down"), EMPTY), (QUEUED, TimeoutError("down"))]
    turns = [*bad, *bad, (QUEUED, EMPTY), *bad, (RUNNING, JOINED)]
    with caplog.at_level(logging.WARNING):
        assert await _add(monkeypatch, turns) == ("n7", [])
    assert len(caplog.records) == 2


async def test_a_failing_squeue_is_logged_once(monkeypatch, caplog):
    answers = iter([1, 1, 0, 1])

    async def squeue(*args, **kwargs):
        code = next(answers)

        async def communicate():
            return b"JOBID NAME STATE TIME TIME_LEFT", b"down"

        return SimpleNamespace(returncode=code, communicate=communicate)

    monkeypatch.setenv("USER", "someone")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", squeue)
    w = SlurmWorkers.__new__(SlurmWorkers)
    w.logger, w.job_name = logger, "job"
    failed = []
    with caplog.at_level(logging.ERROR):
        for _ in range(4):
            try:
                await w._get_jobs()
                failed.append(False)
            except Exception:
                failed.append(True)
    assert failed == [True, True, False, True]
    assert len(caplog.records) == 2


# --------------------------------------------------------------------------- #
# min_workers
# --------------------------------------------------------------------------- #


NEAR_DEADLINE = 3590  # of a grace period of 3600 s


def _node(i, used_gpu=0):
    return {
        "slurm_job_id": str(i),
        "total_cpu": 8,
        "used_cpu": used_gpu,
        "total_gpu": 1,
        "used_gpu": used_gpu,
    }


async def _release(
    nodes, min_workers, power=None, age=0, ages=None, closing=(), history=(400, 200, 0)
):
    """One real scale-down turn over ``nodes``; returns the nodes given back."""
    w = SlurmWorkers.__new__(SlurmWorkers)
    now = time.time()
    closed, noted = [], []
    w.logger = logger
    w.min_workers = min_workers
    w.scale_down_threshold, w.scale_down_check_interval = 300, 60
    w.last_scale_down_check = 0
    w.gpu_min_power_watts = power
    w.gpu_observed_busy, w.serve_requests_seen = set(), {}
    w.gpu_idle_since = {node: now - 400 for node in nodes}
    w.last_gpu_sample_time = now
    w.gpu_power_low_since = {node: now - 400 for node in nodes}
    w.gpu_node_first_seen, w.gpu_power_samplers = {}, {}
    w.gpu_power_ema_seconds, w.gpu_power_grace_seconds = 300, 3600
    w.grace_period = 60
    w.ray_cluster = SimpleNamespace(
        status={"nodes": nodes, "cluster": {}},
        cluster_status_history={now - t: {"nodes": nodes} for t in history},
        monitoring_interval_seconds=60,
    )
    w.worker_deletion_tasks = {node: asyncio.sleep(0) for node in closing}

    async def jobs():
        return len(nodes) - len(closing)

    async def close(node_id, job_id):
        closed.append(node_id)

    async def nothing(*args, **kwargs):
        return {}

    async def no(*args, **kwargs):
        return False

    async def watts(node_id, job_id):
        return {"ema": {0: 50.0}, "latest": {0: 50.0}, "sample_age": 1}

    async def job_status():
        running = [
            {
                "job_id": node["slurm_job_id"],
                "elapsed_seconds": (ages or {}).get(name, age),
            }
            for name, node in nodes.items()
        ]
        return {"queued": [], "running": running}

    w.get_num_worker_jobs = jobs
    w.get_job_status = job_status
    w._close_worker = close
    w._log_replicas_that_stop = nothing
    w._serve_replicas_by_node = nothing
    w._sample_gpu_is_busy = no
    w._serve_traffic_rose = no
    w._serve_request_running = no
    w._read_gpu_power = watts
    w._note_gpu_release = lambda node_id, *args: noted.append(node_id)
    await w._check_scale_down(probe_gpus=True)
    await asyncio.gather(*w.worker_deletion_tasks.values())
    # The churn brake hears of every GPU node that is given back, and of no other.
    assert set(noted) == {node for node in closed if nodes[node]["total_gpu"]}
    return closed


@pytest.mark.parametrize("min_workers", [0, 1, 2, 3])
@pytest.mark.parametrize("power", [None, 90.0], ids=["idle-rule", "power-rule"])
@pytest.mark.parametrize("used_gpu", [0, 1], ids=["empty", "parked-replica"])
async def test_min_workers_is_kept_when_all_are_idle(min_workers, power, used_gpu):
    nodes = {f"n{i}": _node(i, used_gpu) for i in range(3)}
    closed = await _release(nodes, min_workers, power)
    # Under a power policy only the site's deadline takes a node with a replica.
    expected = 0 if power and used_gpu else 3 - min_workers
    assert len(closed) == len(set(closed)) == expected


def _in_every_order(**nodes):
    return [
        pytest.param(dict(order), id="-".join(name for name, _ in order))
        for order in itertools.permutations(nodes.items())
    ]


MIXED = _in_every_order(empty=_node(1), parked_1=_node(2, 1), parked_2=_node(3, 1))


@pytest.mark.parametrize(
    "n_parked, min_workers, stopped", [(1, 1, 0), (2, 1, 1), (2, 2, 0)]
)
@pytest.mark.parametrize("empty_last", [True, False])
@pytest.mark.parametrize("power", [None, 90.0], ids=["idle-rule", "power-rule"])
async def test_no_replica_stops_while_an_empty_node_stays(
    n_parked, min_workers, stopped, empty_last, power
):
    # Under a power policy a GPU replica stays until the deadline, so the replica that
    # can be stopped there is one without a GPU.
    parked = {**_node(0), "used_cpu": 1} if power else _node(0, used_gpu=1)
    names = [f"parked_{i}" for i in range(n_parked)]
    names = [*names, "empty"] if empty_last else ["empty", *names]
    nodes = {
        name: {**(_node(0) if name == "empty" else parked), "slurm_job_id": str(i)}
        for i, name in enumerate(names)
    }
    closed = await _release(nodes, min_workers, power=power)
    assert "empty" in closed and len(closed) == 1 + stopped


@pytest.mark.parametrize("nodes", MIXED)
@pytest.mark.parametrize("min_workers", [1, 2])
async def test_an_empty_node_goes_before_an_unused_replica(nodes, min_workers):
    """The replica would have to start again, and the empty node costs the same."""
    closed = await _release(nodes, min_workers)
    assert len(closed) == 3 - min_workers and "empty" in closed


@pytest.mark.parametrize(
    "nodes",
    _in_every_order(
        gpu=_node(1, used_gpu=1), cpu_only={**_node(2), "used_cpu": 1}, empty=_node(3)
    ),
)
async def test_a_node_that_became_empty_a_moment_ago_goes_first_too(nodes):
    """Its GPU was unused for long enough, its reservation is gone only since then."""
    assert await _release(nodes, min_workers=2, history=(100, 0)) == ["empty"]


@pytest.mark.parametrize("nodes", MIXED)
async def test_an_empty_node_without_a_gpu_goes_first_too(nodes):
    """Only the check of the reservations sees it, not the one of the GPUs."""
    nodes = {**nodes, "empty": {**nodes["empty"], "total_gpu": 0}}
    assert await _release(nodes, min_workers=2) == ["empty"]


@pytest.mark.parametrize(
    "nodes",
    _in_every_order(
        old=_node(1, used_gpu=1), empty=_node(2), cpu_only={**_node(3), "used_cpu": 1}
    ),
)
@pytest.mark.parametrize(
    "min_workers, left",
    [(0, set()), (1, {"cpu_only"}), (2, {"cpu_only", "empty"})],
)
async def test_the_order_under_a_power_policy(nodes, min_workers, left):
    """The deadline, then nothing on it, then a replica without a GPU."""
    ages = {"old": NEAR_DEADLINE}
    closed = await _release(nodes, min_workers, power=90.0, ages=ages)
    assert set(nodes) - set(closed) == left


@pytest.mark.parametrize("n_nodes, min_workers", [(3, 2), (2, 1), (3, 3), (1, 1)])
async def test_a_job_the_site_is_about_to_cancel_goes_regardless(n_nodes, min_workers):
    """Also when the cluster is at its minimum: the site ends the job either way."""
    nodes = {f"n{i}": _node(i, used_gpu=1) for i in range(n_nodes)}
    closed = await _release(nodes, min_workers, power=90.0, age=NEAR_DEADLINE)
    assert len(closed) == n_nodes


@pytest.mark.parametrize("order", [("young", "old"), ("old", "young")])
@pytest.mark.parametrize("min_workers, left", [(0, set()), (1, {"young"})])
async def test_a_job_at_the_deadline_counts_before_an_unused_one(
    order, min_workers, left
):
    kinds = {"young": _node(1), "old": _node(2, used_gpu=1)}
    nodes = {name: kinds[name] for name in order}
    ages = {"old": NEAR_DEADLINE}
    closed = await _release(nodes, min_workers, power=90.0, ages=ages)
    assert set(nodes) - set(closed) == left


@pytest.mark.parametrize("power", [None, 90.0], ids=["idle-rule", "power-rule"])
async def test_an_unused_node_stays_at_the_minimum(power):
    assert await _release({"n1": _node(1)}, min_workers=1, power=power) == []


@pytest.mark.parametrize("power", [None, 90.0], ids=["idle-rule", "power-rule"])
@pytest.mark.parametrize("gpus", [0, 1])
async def test_a_node_already_closing_takes_nothing_of_the_allowance(power, gpus):
    names = enumerate(("a", "b", "c"))
    nodes = {name: {**_node(i), "total_gpu": gpus} for i, name in names}
    for closing in nodes:
        closed = await _release(nodes, min_workers=1, power=power, closing=(closing,))
        assert len(closed) == 1 and closing not in closed


# --------------------------------------------------------------------------- #
# Ray's answer in an unknown form
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "demands",
    [
        SimpleNamespace(),
        SimpleNamespace(
            ray_task_actor_demand=[SimpleNamespace()], placement_group_demand=[]
        ),
        SimpleNamespace(
            ray_task_actor_demand=[
                SimpleNamespace(bundles_by_count=[SimpleNamespace(bundle={"CPU": 1})])
            ],
            placement_group_demand=[],
        ),
    ],
    ids=["no-lists", "no-bundles", "no-count"],
)
def test_an_unknown_answer_of_ray_is_a_failed_read(monkeypatch, demands):
    sdk = ModuleType("ray.autoscaler.v2.sdk")
    sdk.get_cluster_status = lambda address: SimpleNamespace(resource_demands=demands)
    monkeypatch.setitem(sys.modules, "ray.autoscaler.v2.sdk", sdk)
    actor_class = proxy_actor_module.BioEngineProxyActor
    cls = actor_class.__ray_metadata__.modified_class
    actor = SimpleNamespace(gcs_address="gcs", _demand_view_failing=False)
    assert cls._get_resource_demands(actor) is None
    assert actor._demand_view_failing is True
