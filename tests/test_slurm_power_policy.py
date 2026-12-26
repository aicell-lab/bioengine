"""Tests for the opt-in site power policy in ``SlurmWorkers``.

Some SLURM sites cancel a GPU job whose moving-average power per GPU falls
below a floor; NSC Berzelius documents an exponential moving average and a
one-hour grace period after the job starts. The worker's instantaneous idle
check (one ``nvidia-smi`` reading per turn, utilization above 0 counts as busy)
does not match that rule: a GPU that serves a trickle of tiny calls reads busy
at every turn while its average sits at idle power, so the site cancels the job
before the worker releases it.

These replay power traces through the real ``_find_gpu_idle_nodes`` and
``_check_scale_down`` code, with a real ``GpuPowerSampler`` folding in synthetic
``nvidia-smi`` readings. No Ray, no SLURM and no GPU are needed.
"""

import logging
from types import SimpleNamespace

import pytest

from bioengine.cluster import slurm_workers as slurm_workers_module
from bioengine.cluster.slurm_workers import SlurmWorkers

logger = logging.getLogger("test")

T0 = 1_800_000_000.0  # job start, wall clock
TURN = 60  # monitoring turn, seconds
SAMPLE = 5  # sampler interval, seconds
FLOOR = 90.0  # the floor quoted in NSC's cancellation mails
GRACE = 3600.0  # NSC: jobs younger than one hour are exempt
# Two turns, and two waits of ``grace_period`` (60 s) in ``_close_worker``.
DEADLINE_LEAD = 2 * TURN + 2 * 60


class _Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


def _make_sampler(clock):
    """A ``GpuPowerSampler`` without its ``nvidia-smi`` thread.

    The constructor starts a thread that reads the real GPUs, which on a GPU box
    would mix live readings into the trace, so the state is set up by hand and
    readings arrive only through ``ingest``.
    """
    import threading

    sampler = slurm_workers_module.GpuPowerSampler.__new__(
        slurm_workers_module.GpuPowerSampler
    )
    sampler.interval = SAMPLE
    sampler.tau = 300.0
    sampler.started = clock()
    sampler.ema = {}
    sampler.latest = {}
    sampler.samples = 0
    sampler.last_sample_time = None
    sampler.last_error = None
    sampler._lock = threading.Lock()
    return sampler


def _worker(clock, sampler, *, policy, threshold=600, tau=300.0):
    """A real ``SlurmWorkers`` with the state ``_find_gpu_idle_nodes`` reads.

    Built without ``__init__`` (which needs a Ray cluster and SLURM) and with
    the policy fields set as attributes, so the same object is a faithful
    stand-in on a codebase without the policy, where those attributes are
    simply ignored.
    """
    w = SlurmWorkers.__new__(SlurmWorkers)
    w.logger = logger
    w.scale_down_threshold = threshold
    w.scale_down_check_interval = TURN
    w.grace_period = 60
    w.last_gpu_sample_time = clock()
    w.gpu_idle_since = {}
    w.worker_deletion_tasks = {}
    w.enable_gpu_churn_brake = False
    w.gpu_observed_busy = set()
    w.submitted_shapes = {}
    w.shape_unused_releases = {}
    w.shape_backoff_until = {}
    w.shape_backoff_logged = {}
    w.gpu_min_power_watts = FLOOR if policy else None
    w.gpu_power_ema_seconds = tau
    w.gpu_power_grace_seconds = GRACE
    w.gpu_power_samplers = {}
    w.gpu_power_low_since = {}
    w.gpu_node_first_seen = {}
    w.trace_now = None  # (utilization, watts) the instantaneous probe sees

    async def sample_gpu_is_busy(job_id):
        util, watts = w.trace_now
        # main's instantaneous rule, verbatim in spirit: any utilization or
        # power at the floor is busy.
        return util > 0 or watts >= slurm_workers_module.GPU_BUSY_POWER_WATTS

    async def serve_replicas_by_node():
        # Without the policy the idle rule also asks Serve. No replicas here, so
        # these traces stay about the hardware reading alone.
        return {}

    async def read_gpu_power(node_id, job_id):
        return sampler.read()

    async def get_job_status():
        return {
            "queued": [],
            "running": [{"job_id": "1", "elapsed_seconds": int(clock() - T0)}],
        }

    w._sample_gpu_is_busy = sample_gpu_is_busy
    w._serve_replicas_by_node = serve_replicas_by_node
    w.serve_requests_seen = {}
    w._read_gpu_power = read_gpu_power
    w.get_job_status = get_job_status
    return w


def _node(n_gpus=1):
    return {
        "n1": {
            "slurm_job_id": "1",
            "total_cpu": 16,
            "used_cpu": 16,
            "total_gpu": n_gpus,
            "used_gpu": n_gpus,
        }
    }


async def _replay(monkeypatch, trace, *, policy, minutes, n_gpus=1, pending=False):
    """Advance a job through ``minutes`` of monitoring turns.

    ``trace(t)`` gives ``[(utilization, watts), ...]`` per GPU at ``t`` seconds
    after the job started. The sampler takes a reading every ``SAMPLE`` seconds;
    the instantaneous probe sees the reading at the turn itself. Returns the job
    age, in seconds, at which the node was released, or None.
    """
    clock = _Clock(T0)
    monkeypatch.setattr(slurm_workers_module.time, "time", clock)
    sampler = _make_sampler(clock)
    w = _worker(clock, sampler, policy=policy)
    nodes = _node(n_gpus)

    for t in range(0, minutes * 60 + 1, SAMPLE):
        clock.now = T0 + t
        readings = trace(t)
        sampler.ingest(
            "\n".join(f"{i}, {watts:.2f}" for i, (_, watts) in enumerate(readings)),
            clock.now,
        )
        if t == 0 or t % TURN:
            continue
        w.trace_now = max(readings, key=lambda r: (r[0], r[1]))
        w.last_gpu_sample_time = clock.now - TURN
        if pending:
            released = await SlurmWorkers._find_power_policy_nodes(
                w, nodes, deadline_only=True
            )
        else:
            released = await SlurmWorkers._find_gpu_idle_nodes(w, nodes)
        if released:
            assert released == {"n1"}
            return t
    return None


def _burst_then_trickle(t):
    """Five minutes of training, then a tiny call landing on every turn.

    The trickle is exactly what the site counts as idle: the GPU sits at
    58 W, and a call of a few seconds lifts it to 70 W at 3% utilization.
    """
    if t < 300:
        return [(95, 250.0)]
    if t % TURN == 0:
        return [(3, 70.0)]
    return [(0, 58.0)]


async def test_a_trickle_of_tiny_calls_is_released_before_the_site_would_cancel_it(
    monkeypatch,
):
    """The headline case, and the one that fails under main's instantaneous rule.

    Main sees utilization 3% at every turn, calls the GPU busy, and holds the
    job past the one-hour grace period, after which the site cancels it; a
    worker job was cancelled this way at 62 min. Under the power policy the
    average decays to idle after the burst, and the job is released well
    before the hour.
    """
    released_at = await _replay(
        monkeypatch, _burst_then_trickle, policy=True, minutes=70
    )
    assert released_at is not None, "held past the site's grace period"
    # The node holds a replica, so only the deadline rule releases it: one
    # turn plus the cancellation grace before the hour, so the cancel lands
    # inside it.
    assert released_at <= GRACE - 2 * TURN


async def test_main_rule_holds_the_trickle_past_the_grace_period(monkeypatch):
    """The control: with the policy off the same trace is never released.

    This pins the defect the policy exists for. If it starts passing as
    "released", the instantaneous rule changed and the headline test above no
    longer shows a difference.
    """
    released_at = await _replay(
        monkeypatch, _burst_then_trickle, policy=False, minutes=70
    )
    assert released_at is None


async def test_steady_work_is_never_released(monkeypatch):
    released_at = await _replay(
        monkeypatch, lambda t: [(90, 260.0)], policy=True, minutes=180
    )
    assert released_at is None


async def test_low_but_busy_work_is_released_even_at_full_utilization(monkeypatch):
    """A dataloader-bound job can show utilization at every sample and still
    average under the floor; the site cancels it, so the worker must not keep it
    on the strength of utilization."""
    released_at = await _replay(
        monkeypatch, lambda t: [(40, 80.0)], policy=True, minutes=70
    )
    assert released_at is not None
    assert released_at < GRACE


async def test_the_weakest_gpu_decides(monkeypatch):
    """The site judges each allocated GPU. One busy GPU does not save an idle
    second one, so a two-GPU job with one idle GPU is released."""
    released_at = await _replay(
        monkeypatch,
        lambda t: [(90, 300.0), (0, 58.0)],
        policy=True,
        minutes=70,
        n_gpus=2,
    )
    assert released_at is not None
    assert released_at < GRACE


def _work_until_50_min_then_idle(t):
    return [(90, 250.0)] if t < 3000 else [(0, 58.0)]


async def test_the_deadline_rule_releases_before_the_grace_period_ends(monkeypatch):
    """While work is pending only the deadline rule applies. A job that worked
    until minute 50 and then went idle is released shortly before the hour,
    not after the ordinary threshold, which would come too late."""
    released_at = await _replay(
        monkeypatch,
        _work_until_50_min_then_idle,
        policy=True,
        minutes=70,
        pending=True,
    )
    assert released_at is not None
    assert 3000 < released_at <= GRACE - TURN


async def test_while_pending_a_young_idle_job_is_kept(monkeypatch):
    """A replica building its runtime draws idle power. While work is pending
    the ordinary idle release is off, so the job is kept until the deadline."""
    released_at = await _replay(
        monkeypatch, lambda t: [(0, 58.0)], policy=True, minutes=50, pending=True
    )
    assert released_at is None


async def test_an_unmeasurable_job_is_never_released(monkeypatch):
    clock = _Clock(T0 + 7200)
    monkeypatch.setattr(slurm_workers_module.time, "time", clock)
    w = _worker(clock, sampler=None, policy=True)

    async def unreadable(node_id, job_id):
        return None

    w._read_gpu_power = unreadable
    assert await SlurmWorkers._find_gpu_idle_nodes(w, _node()) == set()


async def test_a_stale_sampler_is_unmeasurable(monkeypatch):
    clock = _Clock(T0 + 7200)
    monkeypatch.setattr(slurm_workers_module.time, "time", clock)
    w = _worker(clock, sampler=None, policy=True)

    async def stale(node_id, job_id):
        return {
            "ema": {"0": 58.0},
            "latest": {"0": 58.0},
            "samples": 100,
            "sample_age": slurm_workers_module.GPU_POWER_SAMPLE_STALE_SECONDS + 1,
            "error": "nvidia-smi timed out",
        }

    w._read_gpu_power = stale
    assert await SlurmWorkers._find_gpu_idle_nodes(w, _node()) == set()


async def test_scale_down_runs_the_power_check_while_work_is_pending(monkeypatch):
    """Without the policy, pending work switches the hardware probe off. Under
    the policy the site cancels regardless, so the check must still run, in
    deadline-only mode."""
    calls = []

    async def power_check(self, nodes, deadline_only, **_):
        calls.append(deadline_only)
        return set()

    monkeypatch.setattr(SlurmWorkers, "_find_power_policy_nodes", power_check)
    w = SlurmWorkers.__new__(SlurmWorkers)
    w.logger = logger
    w.gpu_min_power_watts = FLOOR
    w.min_workers = 0
    w.scale_down_check_interval = TURN
    w.scale_down_threshold = 600
    w.last_scale_down_check = 0
    w.worker_deletion_tasks = {}
    w.ray_cluster = SimpleNamespace(
        cluster_status_history={},
        status={"nodes": _node()},
    )

    async def one_job():
        return 1

    w.get_num_worker_jobs = one_job
    w._reset_gpu_churn_state = lambda: None

    await SlurmWorkers._check_scale_down(w, probe_gpus=False)
    assert calls == [True]


# --------------------------------------------------------------------------- #
# The averaging itself
# --------------------------------------------------------------------------- #


def test_the_first_reading_seeds_the_average():
    assert slurm_workers_module.update_power_ema(None, 120.0, 5, 300) == 120.0


def test_the_average_covers_63_percent_of_a_step_in_one_time_constant():
    ema = slurm_workers_module.update_power_ema(60.0, 260.0, 300, 300)
    assert ema == pytest.approx(60 + 200 * 0.6321, abs=0.1)


def test_irregular_sampling_decays_at_the_same_rate():
    update = slurm_workers_module.update_power_ema
    two_steps = update(update(200.0, 60.0, 5, 300), 60.0, 5, 300)
    one_step = update(200.0, 60.0, 10, 300)
    assert two_steps == pytest.approx(one_step)


def test_the_projection_moves_toward_the_latest_reading():
    project = slurm_workers_module.project_power_ema
    assert project(150.0, 60.0, 0, 300) == pytest.approx(150.0)
    assert 60.0 < project(150.0, 60.0, 120, 300) < 150.0


def test_the_sampler_skips_mig_readings_and_reports_an_unusable_one():
    clock = _Clock(T0)
    sampler = _make_sampler(clock)
    sampler.ingest("0, [N/A]\n1, 75.5\n", T0)
    assert sampler.read()["latest"] == {"1": 75.5}

    sampler = _make_sampler(clock)
    sampler.ingest("0, [N/A]\n", T0)
    reading = sampler.read()
    assert reading["ema"] == {}
    assert "no usable power reading" in reading["error"]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gpu_min_power_watts": 0},
        {"gpu_min_power_watts": -5},
        {"gpu_power_ema_seconds": 0},
        {"gpu_power_grace_seconds": -1},
    ],
)
def test_nonsense_policy_values_are_refused(tmp_path, kwargs):
    with pytest.raises(ValueError):
        SlurmWorkers(
            ray_cluster=SimpleNamespace(),
            worker_workspace_dir=tmp_path,
            image="bioengine-worker.sif",
            **kwargs,
        )


def test_the_policy_is_off_by_default(tmp_path):
    w = SlurmWorkers(
        ray_cluster=SimpleNamespace(),
        worker_workspace_dir=tmp_path,
        image="bioengine-worker.sif",
    )
    assert w.gpu_min_power_watts is None


def _replay_occupancy(monkeypatch, occupied_at, minutes):
    """Idle power throughout; ``occupied_at(t)`` says whether a replica sits on
    the node. Returns the job age at release, or None."""
    clock = _Clock(T0)
    monkeypatch.setattr(slurm_workers_module.time, "time", clock)
    sampler = _make_sampler(clock)
    w = _worker(clock, sampler, policy=True)
    nodes = _node()

    async def run():
        for t in range(0, minutes * 60 + 1, SAMPLE):
            clock.now = T0 + t
            sampler.ingest("0, 58.00", clock.now)
            if t == 0 or t % TURN:
                continue
            nodes["n1"]["used_gpu"] = 1 if occupied_at(t) else 0
            if await SlurmWorkers._find_gpu_idle_nodes(w, nodes):
                return t
        return None

    return run()


async def test_a_node_holding_a_replica_is_kept_until_the_deadline(monkeypatch):
    """The headline case for occupied nodes. A replica serving one call a
    minute draws idle power. Releasing its node at the idle threshold only
    restarts the replica elsewhere -- measured, every ~10 min -- while the site
    would not act until the hour. So it is kept until the deadline rule."""
    released_at = await _replay_occupancy(monkeypatch, lambda t: True, minutes=70)
    assert released_at == GRACE - DEADLINE_LEAD


async def test_a_replica_placed_on_a_long_idle_node_is_not_taken_down(monkeypatch):
    """Measured before this: a replica landed on three nodes that had been
    idle past the threshold, and lived 31-43 s on each."""
    released_at = await _replay_occupancy(
        monkeypatch, lambda t: t >= 9 * 60, minutes=70
    )
    assert released_at == GRACE - DEADLINE_LEAD


async def test_an_empty_node_is_released_after_the_threshold_counted_from_empty(
    monkeypatch,
):
    """The ordinary idle release still applies once the replica has left, and
    its clock starts when the node became empty, not when it went low."""
    released_at = await _replay_occupancy(
        monkeypatch, lambda t: t < 20 * 60, minutes=70
    )
    assert released_at is not None
    assert 20 * 60 + 600 <= released_at <= 20 * 60 + 600 + 2 * TURN


async def test_the_slowest_release_still_beats_the_site(monkeypatch):
    """The turn at which the deadline rule fires is not when the job is gone.

    Find the oldest age at which a low job is still kept, then let everything
    that follows take its full time: the next turn comes up to a turn late, and
    ``_close_worker`` waits ``grace_period`` for Ray to stop and again for the
    node to leave before it calls ``scancel``. That must be before the site may
    cancel the job itself.
    """

    async def released(age):
        clock = _Clock(T0)
        monkeypatch.setattr(slurm_workers_module.time, "time", clock)
        sampler = _make_sampler(clock)
        w = _worker(clock, sampler, policy=True)
        clock.now = T0 + age
        sampler.ingest("0, 58.0", clock.now)
        return bool(await w._find_power_policy_nodes(_node(), deadline_only=True))

    ages = range(2400, 3601, 5)
    last_kept = max([age for age in ages if not await released(age)])
    next_turn = last_kept + 2 * TURN
    scancel_at = next_turn + 60 + 60
    assert scancel_at <= GRACE


async def test_a_job_missing_from_squeue_is_reported(monkeypatch, caplog):
    """Its age then counts from when this worker first saw the node, which is
    too young after a restart, so the deadline may come too late."""
    clock = _Clock(T0 + 600)
    monkeypatch.setattr(slurm_workers_module.time, "time", clock)
    sampler = _make_sampler(clock)
    sampler.ingest("0, 58.0", clock.now)
    w = _worker(clock, sampler, policy=True)

    async def get_job_status():
        return {"queued": [], "running": []}

    w.get_job_status = get_job_status
    with caplog.at_level(logging.WARNING, logger=logger.name):
        await w._find_power_policy_nodes(_node(), deadline_only=True)
    assert "age of job '1'" in caplog.text
