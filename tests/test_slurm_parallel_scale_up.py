"""Tests for parallel scale-up and account overflow in ``SlurmWorkers``.

The scaler used to start one worker job at a time and wait for it to JOIN Ray
before it would submit the next. On a queue-bound site that made eight GPUs
eight queue waits back to back, and any one long wait held every other pending
request behind it. It now submits one job per pending request, in parallel, up
to ``max_pending_workers``.

These drive the real ``_check_scale_up`` and ``_choose_account`` against stubs:
no Ray, no SLURM.
"""

import asyncio
import logging
from types import SimpleNamespace

import pytest

from bioengine.cluster.slurm_workers import SlurmWorkers

logger = logging.getLogger("test")

GPU_REQUEST = {"required_resources": {"CPU": 1.0, "GPU": 1.0}}


def _scaler(n_pending, *, n_worker_jobs=0, max_workers=16, max_pending=4):
    """A real ``SlurmWorkers`` with the state ``_check_scale_up`` reads, built
    without ``__init__`` (which needs SLURM)."""
    w = SlurmWorkers.__new__(SlurmWorkers)
    w.logger = logger
    w.worker_creation_tasks = set()
    w.max_pending_workers = max_pending
    w.slurm_accounts = []
    w.refusals = {}
    w.creation_shapes = {}
    w.submitted_accounts = {}
    w.submitted_shapes = {}
    w.account_overflow_after = 1800
    w.last_scale_up_time = 0
    w.scale_up_cooldown = 60
    w.max_workers = max_workers
    w.default_num_cpus = 16
    w.default_num_gpus = 1
    w.default_mem_in_gb_per_cpu = 16
    w.default_time_limit = "08:00:00"
    w.further_slurm_args = []
    w.enable_gpu_churn_brake = False
    w.shape_backoff_until = {}
    w.shape_unused_releases = {}
    w.shape_backoff_logged = {}
    w.ray_cluster = SimpleNamespace(
        status={
            "cluster": {
                "pending_resources": {
                    "actors": [dict(GPU_REQUEST) for _ in range(n_pending)],
                    "tasks": [],
                    "jobs": [],
                    "total": n_pending,
                }
            }
        }
    )
    w.n_worker_jobs = n_worker_jobs
    w.submitted = []
    w.release = asyncio.Event()

    async def get_num_worker_jobs():
        return w.n_worker_jobs

    async def add_worker(**kwargs):
        # Stands for a job that sits in the queue until the test releases it.
        w.submitted.append(kwargs)
        await w.release.wait()

    w.get_num_worker_jobs = get_num_worker_jobs
    w._add_worker = add_worker
    return w


async def _turn(w):
    await SlurmWorkers._check_scale_up(w)
    await asyncio.sleep(0)  # let the created tasks start


async def _finish(w):
    w.release.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)


async def test_eight_pending_gpu_replicas_get_four_jobs_in_one_turn():
    """The headline case, and the one that fails on the serial scaler, which
    submits exactly one job per turn and no more until that job has joined."""
    w = _scaler(8)
    await _turn(w)
    try:
        assert len(w.submitted) == 4
    finally:
        await _finish(w)


async def test_no_more_than_max_pending_are_in_flight():
    w = _scaler(8)
    await _turn(w)
    w.last_scale_up_time = 0  # past the cooldown
    w.n_worker_jobs = 4  # SLURM now lists the four pending jobs
    await _turn(w)
    try:
        assert len(w.submitted) == 4
    finally:
        await _finish(w)


async def test_a_freed_slot_is_refilled():
    w = _scaler(8)
    await _turn(w)
    await _finish(w)  # all four joined Ray
    assert not any(not t.done() for t in w.worker_creation_tasks)

    w.release = asyncio.Event()
    w.last_scale_up_time = 0
    w.n_worker_jobs = 4
    # Four requests were satisfied; four are still pending.
    w.ray_cluster.status["cluster"]["pending_resources"]["actors"] = [
        dict(GPU_REQUEST) for _ in range(4)
    ]
    await _turn(w)
    try:
        assert len(w.submitted) == 8
    finally:
        await _finish(w)


async def test_only_as_many_jobs_as_pending_requests():
    w = _scaler(2)
    await _turn(w)
    try:
        assert len(w.submitted) == 2
    finally:
        await _finish(w)


async def test_max_workers_still_bounds_the_total():
    w = _scaler(8, n_worker_jobs=14, max_workers=16)
    await _turn(w)
    try:
        assert len(w.submitted) == 2
    finally:
        await _finish(w)


async def test_max_pending_one_keeps_the_serial_behaviour():
    w = _scaler(8, max_pending=1)
    await _turn(w)
    try:
        assert len(w.submitted) == 1
    finally:
        await _finish(w)


# --------------------------------------------------------------------------- #
# Account overflow
# --------------------------------------------------------------------------- #


def _with_queue(w, queued):
    async def get_job_status():
        return {"queued": queued, "running": []}

    w.get_job_status = get_job_status
    return w


async def test_jobs_go_to_the_first_account_by_default():
    w = _with_queue(_scaler(1), [])
    w.slurm_accounts = ["primary", "overflow"]
    await _turn(w)
    try:
        assert w.submitted[0]["account"] == "primary"
    finally:
        await _finish(w)


async def test_a_job_stuck_on_the_first_account_sends_the_next_to_the_second():
    w = _scaler(2, n_worker_jobs=1)
    w.slurm_accounts = ["primary", "overflow"]
    w.submitted_accounts = {"101": "primary"}
    _with_queue(w, [{"job_id": "101", "pending_seconds": 1801}])
    await _turn(w)
    try:
        assert [s["account"] for s in w.submitted] == ["overflow", "overflow"]
    finally:
        await _finish(w)


async def test_a_short_wait_does_not_overflow():
    w = _scaler(1, n_worker_jobs=1)
    w.slurm_accounts = ["primary", "overflow"]
    w.submitted_accounts = {"101": "primary"}
    _with_queue(w, [{"job_id": "101", "pending_seconds": 600}])
    await _turn(w)
    try:
        assert w.submitted[0]["account"] == "primary"
    finally:
        await _finish(w)


async def test_another_users_waiting_job_does_not_decide_the_account():
    """Only jobs this worker submitted under an account count toward it."""
    w = _scaler(1, n_worker_jobs=1)
    w.slurm_accounts = ["primary", "overflow"]
    _with_queue(w, [{"job_id": "999", "pending_seconds": 99999}])
    await _turn(w)
    try:
        assert w.submitted[0]["account"] == "primary"
    finally:
        await _finish(w)


async def test_the_account_is_added_to_the_sbatch_arguments(tmp_path):
    w = SlurmWorkers(
        ray_cluster=SimpleNamespace(),
        worker_workspace_dir=tmp_path,
        image="bioengine-worker.sif",
        further_slurm_args=["--partition=gpu"],
        slurm_accounts=["primary", "overflow"],
    )
    seen = {}

    def create_sbatch_script(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop before submitting")

    w._create_sbatch_script = create_sbatch_script
    await w._add_worker(account="overflow")
    assert seen["further_slurm_args"] == ["--partition=gpu", "--account=overflow"]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_pending_workers": 0},
        {"account_overflow_after_seconds": -1},
        {"slurm_accounts": ["a"], "further_slurm_args": ["--account=b"]},
        {"slurm_accounts": ["a"], "further_slurm_args": ["-A", "b"]},
        {"slurm_accounts": ["a"], "further_slurm_args": ["-Ab"]},
    ],
)
def test_contradictory_or_nonsense_values_are_refused(tmp_path, kwargs):
    with pytest.raises(ValueError):
        SlurmWorkers(
            ray_cluster=SimpleNamespace(),
            worker_workspace_dir=tmp_path,
            image="bioengine-worker.sif",
            **kwargs,
        )


def test_shipped_defaults(tmp_path):
    w = SlurmWorkers(
        ray_cluster=SimpleNamespace(),
        worker_workspace_dir=tmp_path,
        image="bioengine-worker.sif",
    )
    assert w.max_pending_workers == 4
    assert w.slurm_accounts == []


# --------------------------------------------------------------------------- #
# A job stuck on a slow account must not keep covering its request
# --------------------------------------------------------------------------- #


async def _stuck_single_request(pending_seconds):
    """One GPU request; its job (101) went to "primary" and has waited
    ``pending_seconds``. Returns the scaler after a second turn."""
    w = _scaler(1)
    w.slurm_accounts = ["primary", "overflow"]
    _with_queue(w, [])
    await _turn(w)  # first turn: job for the one request goes to "primary"
    assert [s["account"] for s in w.submitted] == ["primary"]
    w.submitted_accounts = {"101": "primary"}
    w.submitted_shapes = {"101": (1, 16, 16)}
    w.n_worker_jobs = 1
    _with_queue(w, [{"job_id": "101", "pending_seconds": pending_seconds}])
    w.last_scale_up_time = 0  # past the cooldown
    await _turn(w)
    return w


async def test_a_single_request_whose_job_is_stuck_gets_a_job_on_the_next_account():
    """The measured shape: one 1-GPU replica pending, its only job
    waiting on a low-priority account. That job's creation task never ends
    while SLURM lists it, so it used to count as covering the request
    (``n_submit = 1 - 1 = 0``) and the spill-over was never consulted: the
    replica waited ~4 h for a job SLURM expected to start a day later."""
    w = await _stuck_single_request(1801)
    try:
        assert [s["account"] for s in w.submitted] == ["primary", "overflow"]
    finally:
        await _finish(w)


async def test_the_spill_job_is_submitted_once_not_every_turn():
    w = await _stuck_single_request(1801)
    w.last_scale_up_time = 0
    w.n_worker_jobs = 2
    await _turn(w)
    w.last_scale_up_time = 0
    await _turn(w)
    try:
        assert [s["account"] for s in w.submitted] == ["primary", "overflow"]
    finally:
        await _finish(w)


async def test_a_job_waiting_less_than_the_overflow_still_covers_its_request():
    w = await _stuck_single_request(10)
    try:
        assert [s["account"] for s in w.submitted] == ["primary"]
    finally:
        await _finish(w)


async def test_a_job_on_the_last_account_still_covers_its_request():
    """There is nowhere further to spill to, so a long wait on the LAST
    account must not submit a duplicate on that same account."""
    w = await _stuck_single_request(10)
    w.submitted_accounts = {"101": "overflow"}
    _with_queue(w, [{"job_id": "101", "pending_seconds": 99999}])
    w.last_scale_up_time = 0
    await _turn(w)
    try:
        assert [s["account"] for s in w.submitted] == ["primary"]
    finally:
        await _finish(w)


def _two_account_queue(w, waited):
    """Give the scaler two accounts and a queue in which each submitted job has
    waited ``waited(index, account)`` seconds. Returns the accounts, in order."""
    w.slurm_accounts = ["proj-a", "proj-b"]
    accounts = []

    async def add_worker(**kwargs):
        job = str(len(accounts))
        w.submitted_accounts[job] = kwargs["account"]
        w.submitted_shapes[job] = w._worker_shape(
            kwargs["num_gpus"], kwargs["num_cpus"], kwargs["mem_in_gb_per_cpu"]
        )
        accounts.append(kwargs["account"])
        w.n_worker_jobs += 1
        w.submitted.append(kwargs)
        await w.release.wait()

    async def get_job_status():
        return {
            "queued": [
                {"job_id": str(i), "pending_seconds": waited(i, account)}
                for i, account in enumerate(accounts)
            ]
        }

    w._add_worker = add_worker
    w.get_job_status = get_job_status
    return accounts


async def _turns(w, n):
    for _ in range(n):
        w.last_scale_up_time = 0  # past the cooldown
        await _turn(w)


@pytest.mark.parametrize("requests", [4, 8])
async def test_a_full_set_of_stuck_jobs_does_not_block_the_spill(requests):
    """Four stuck jobs used to fill all four pending slots, so nothing was ever
    submitted to the second account: a burst waited for the slow one."""
    w = _scaler(requests)
    stuck = {"proj-a"}
    accounts = _two_account_queue(w, lambda i, a: 7200 if a in stuck else 10)
    try:
        await _turns(w, 1)
        assert accounts == ["proj-a"] * 4
        await _turns(w, 1)
        assert accounts == ["proj-a"] * 4 + ["proj-b"] * 4
    finally:
        await _finish(w)


async def test_each_account_holds_at_most_max_pending_jobs():
    """The ceiling the spill must respect, however long everything waits."""
    w = _scaler(16)
    accounts = _two_account_queue(w, lambda i, a: 86400)
    try:
        await _turns(w, 6)
        assert (accounts.count("proj-a"), accounts.count("proj-b")) == (4, 4)
    finally:
        await _finish(w)


async def test_only_the_stuck_part_of_a_burst_is_resubmitted():
    """Two of four jobs are stuck: their two requests spill, the other two jobs
    still cover theirs."""
    w = _scaler(4)
    accounts = _two_account_queue(w, lambda i, a: 7200 if i < 2 else 10)
    try:
        await _turns(w, 3)
        assert accounts == ["proj-a"] * 4 + ["proj-b"] * 2
    finally:
        await _finish(w)


async def test_max_workers_bounds_the_spill_too():
    w = _scaler(4, max_workers=6)
    accounts = _two_account_queue(w, lambda i, a: 7200 if a == "proj-a" else 10)
    try:
        await _turns(w, 3)
        assert accounts == ["proj-a"] * 4 + ["proj-b"] * 2
    finally:
        await _finish(w)


async def test_a_queue_that_cannot_be_read_twice_does_not_overfill_an_account():
    """Which jobs are stuck and where the next ones go must come from one reading:
    with two, a failure in between sent the new jobs back to the full account."""
    w = _scaler(4)
    accounts = _two_account_queue(w, lambda i, a: 7200 if a == "proj-a" else 10)
    try:
        await _turns(w, 1)
        reads = 0
        whole_queue = w.get_job_status

        async def flaky():
            nonlocal reads
            reads += 1
            return await whole_queue() if reads == 1 else {"queued": []}

        w.get_job_status = flaky
        await _turns(w, 1)
        assert accounts == ["proj-a"] * 4 + ["proj-b"] * 4
    finally:
        await _finish(w)
