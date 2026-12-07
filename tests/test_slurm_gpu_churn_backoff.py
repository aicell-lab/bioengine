"""The scale-up/GPU-idle-release loop for a replica that never uses its GPU.

``_check_scale_up`` fires on a pending resource request. ``_find_gpu_idle_nodes``
releases a node whose physical GPU has drawn no power past the threshold. A Ray
Serve replica that is deployed and never called makes both true in alternation
and for ever: it requests a GPU, the request is satisfied, the GPU is never used,
the node is released, the replica is unscheduled, and the request is pending
again. ``check_scaling``'s either/or sends the two halves straight back to each
other.

These tests drive that loop on a fake clock, so a simulated hour runs in
milliseconds and no SLURM, Ray or GPU is involved. What the simulation models is
the handoff: there is a pending request exactly when no GPU node exists, which is
``check_scaling``'s own branch condition. What it does NOT model is queue wait
time, Ray's accounting lag, or node startup — all of which make the real loop
*slower* than this one, never faster, so a bound proved here is not optimistic.
"""

import logging
import time
from types import SimpleNamespace

import pytest

from bioengine.cluster import slurm_workers as slurm_workers_module
from bioengine.cluster.slurm_workers import SlurmWorkers

logger = logging.getLogger("test")

#: One turn of the autoscaler's monitoring loop.
CHECK_INTERVAL = 60
#: Seconds between cancelling a job and submitting the next one, as observed on
#: a GPU site: the release and the next submission were 19s apart.
CANCEL_TO_SUBMIT = 19
#: The site's own GPU-idle release threshold, which must not be weakened.
RELEASE_THRESHOLD = 300
ONE_HOUR = 3600

#: How long a GPU is actually held before release, MEASURED on origin/main
#: a473c8ad with this harness: the threshold, plus the sampling turn that
#: starts the idle clock, plus the turn that crosses it, plus the gap between
#: cancelling and the next submission. This is the reference for clause 2 --
#: it is main's own behaviour, not a target, so any increase is a regression.
MAIN_HELD_SECONDS = RELEASE_THRESHOLD + 2 * CHECK_INTERVAL + CANCEL_TO_SUBMIT


class _Clock:
    """Stands in for the module's ``time`` so an hour costs no wall-clock."""

    def __init__(self, start=1_000_000.0):
        self.now = start

    def time(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class _RayClusterView:
    """Reads ``pending_resources`` off the simulated world on every access."""

    def __init__(self, loop):
        self._loop = loop
        self.cluster_status_history = None

    @property
    def status(self):
        pending = 0 if self._loop.live_node else 1
        return {
            "cluster": {
                "pending_resources": {
                    "total": pending,
                    "actors": (
                        [{"required_resources": {"CPU": 1, "GPU": 1}}]
                        if pending
                        else []
                    ),
                    "tasks": [],
                    "jobs": [],
                }
            }
        }


class _Loop:
    """A ``SlurmWorkers`` stand-in wired to one simulated parked replica.

    Only the attributes the two decision functions actually read are provided,
    so a production change that starts reading something new fails here loudly
    rather than silently taking a default.
    """

    def __init__(self, clock, *, gpu_busy=False, max_workers=4):
        self.logger = logger
        self.clock = clock

        # --- scale-up state -------------------------------------------------
        self.worker_creation_task = None
        self.last_scale_up_time = 0
        self.scale_up_cooldown = 60
        self.max_workers = max_workers
        self.default_num_cpus = 1
        self.default_num_gpus = 0
        self.default_mem_in_gb_per_cpu = 1
        self.default_time_limit = "01:00:00"
        self.further_slurm_args = ""

        # --- GPU-idle release state ----------------------------------------
        self.scale_down_threshold = RELEASE_THRESHOLD
        self.scale_down_check_interval = CHECK_INTERVAL
        self.last_gpu_sample_time = clock.time()
        self.gpu_idle_since = {}
        self.worker_deletion_tasks = {}

        # --- GPU-churn brake state (the subject of this file) ---------------
        self.gpu_observed_busy = set()
        self.unused_gpu_releases = 0
        self.scale_up_backoff_until = 0
        self.scale_up_backoff_logged = False
        self.last_scale_up_shape = None
        self.churned_shape = None

        # --- the simulated world -------------------------------------------
        #: node_id -> slurm job id, or empty when the replica is unscheduled.
        self.live_node = None
        self.submissions = []
        self.releases = []
        #: Whether the replica's GPU draws power. A parked replica never does.
        self.gpu_busy = gpu_busy
        self._next_job = 1000

        # A pending request exists exactly when the replica has no node. This
        # must be read fresh on every access: a snapshot taken here would
        # freeze `pending` at its startup value and the loop would never turn.
        self.ray_cluster = _RayClusterView(self)

    # -- surface the production code calls on itself ------------------------

    async def get_num_worker_jobs(self):
        return 1 if self.live_node else 0

    async def _sample_gpu_is_busy(self, job_id):
        return self.gpu_busy

    async def _add_worker(self, **kwargs):  # pragma: no cover - replaced per turn
        raise AssertionError("_turn installs a recording stand-in; see _turn")

    def _note_gpu_release(self, node_id, current_time):
        # The real method. The whole point of this file is the loop production
        # code actually runs, so the brake must not be reimplemented here.
        return SlurmWorkers._note_gpu_release(self, node_id, current_time)

    def _reset_gpu_churn_state(self):
        return SlurmWorkers._reset_gpu_churn_state(self)

    # -- the world's own transitions ----------------------------------------

    def _submit(self):
        self._next_job += 1
        self.live_node = ("n%d" % self._next_job, str(self._next_job))
        self.submissions.append((self.clock.time(), str(self._next_job)))

    def _release(self, node_id):
        self.releases.append((self.clock.time(), node_id))
        self.live_node = None
        self.gpu_idle_since.pop(node_id, None)


async def _turn(loop, monkeypatch):
    """One turn of ``check_scaling``, with the simulated world applied.

    Mirrors ``check_scaling``: scale up while a request is pending, otherwise
    look for something to release.
    """
    if loop.live_node is None:
        # Let production create a real task around a recording stand-in, rather
        # than patching ``asyncio.create_task`` -- that is the module-level
        # asyncio, so patching it would also break the test runner's own tasks.
        submitted = {}

        async def fake_add_worker(**kwargs):
            submitted["kwargs"] = kwargs

        loop._add_worker = fake_add_worker
        await SlurmWorkers._check_scale_up(loop)
        if loop.worker_creation_task is not None:
            await loop.worker_creation_task
            loop.worker_creation_task = None
        if submitted:
            loop._submit()
    else:
        node_id, job_id = loop.live_node
        nodes = {
            node_id: {
                "slurm_job_id": job_id,
                "total_cpu": 16,
                "used_cpu": 16,
                "total_gpu": 1,
                "used_gpu": 1,
            }
        }
        released = await SlurmWorkers._find_gpu_idle_nodes(loop, nodes)
        if node_id in released:
            loop.clock.advance(CANCEL_TO_SUBMIT)
            loop._release(node_id)


async def _run_for(loop, monkeypatch, seconds, stop_after_release=False):
    deadline = loop.clock.time() + seconds
    while loop.clock.time() < deadline:
        releases_before = len(loop.releases)
        await _turn(loop, monkeypatch)
        loop.clock.advance(CHECK_INTERVAL)
        if stop_after_release and len(loop.releases) > releases_before:
            # Stop ON the release rather than running past it: the very next
            # turn resubmits, so a caller that wants to observe the
            # just-released state has to be handed it before that happens.
            return loop
    return loop


@pytest.fixture
def clocked(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr("bioengine.cluster.slurm_workers.time", clock)
    return clock


# --------------------------------------------------------------------------- #
# The defect
# --------------------------------------------------------------------------- #


async def test_a_parked_replica_does_not_make_the_cluster_settle(clocked, monkeypatch):
    """The shape this row is about, stated as a property rather than a count.

    Over an hour the loop must not keep asking SLURM for a GPU it has already
    been given and released unused. Pinning an exact number would pin the
    simulation's step size instead of the behaviour, so the assertion is on the
    bound.
    """
    loop = _Loop(clocked)
    await _run_for(loop, monkeypatch, ONE_HOUR)

    assert len(loop.releases) >= 1, (
        "the simulation never released a GPU, so it is not exercising the loop "
        "at all -- check the threshold and the step size, not the product"
    )
    assert len(loop.submissions) <= 4, (
        f"asked SLURM for a GPU {len(loop.submissions)} times in one hour for a "
        f"replica that never used one: {[s[1] for s in loop.submissions]}"
    )


async def test_the_release_threshold_is_not_weakened(clocked, monkeypatch):
    """Clause 2: the bound must not come from holding the GPU longer.

    Every release in the run has to happen within one check interval of the
    threshold, exactly as it does today.
    """
    loop = _Loop(clocked)
    await _run_for(loop, monkeypatch, ONE_HOUR)

    assert loop.releases, "no release to measure"
    for submitted_at, released_at in zip(
        [s[0] for s in loop.submissions], [r[0] for r in loop.releases]
    ):
        held = released_at - submitted_at
        assert held <= MAIN_HELD_SECONDS, (
            f"a GPU was held idle for {held:.0f}s, longer than the "
            f"{MAIN_HELD_SECONDS}s this loop holds one today -- the submission "
            "bound was bought by weakening the release, which clause 2 refuses"
        )


# --------------------------------------------------------------------------- #
# What must keep working
# --------------------------------------------------------------------------- #


async def test_a_replica_that_uses_its_gpu_is_never_released(clocked, monkeypatch):
    """A busy GPU is not a churn candidate, so nothing here may touch it."""
    loop = _Loop(clocked, gpu_busy=True)
    await _run_for(loop, monkeypatch, ONE_HOUR)

    assert loop.releases == [], "released a node whose GPU was doing work"
    assert len(loop.submissions) == 1, (
        "a busy replica needed more than one GPU submission in an hour: "
        f"{[s[1] for s in loop.submissions]}"
    )


async def test_a_used_app_gets_its_gpu_back_after_a_genuine_idle_release(
    clocked, monkeypatch
):
    """Clause 3: called, idle, released, called again -- the second call wins.

    This is the case a blanket "do not resubmit" would break, so it is the one
    that decides whether the remedy is acceptable at all.
    """
    loop = _Loop(clocked, gpu_busy=True)

    # Phase 1: the app is called and keeps its GPU.
    await _run_for(loop, monkeypatch, 600)
    assert len(loop.submissions) == 1
    assert loop.releases == []

    # Phase 2: callers go away. The GPU goes quiet and is released. Stop ON the
    # release -- running one turn further resubmits, so the just-released state
    # would never be observable.
    loop.gpu_busy = False
    await _run_for(
        loop,
        monkeypatch,
        RELEASE_THRESHOLD + 5 * CHECK_INTERVAL,
        stop_after_release=True,
    )
    assert len(loop.releases) == 1, "a genuinely idle GPU was not released"
    assert loop.live_node is None, "stopped after the release but a node is live"

    # Phase 3: a caller returns. The replica is pending again and must get a
    # GPU on the next turn -- not after a backoff earned by someone else's
    # churn.
    submissions_before = len(loop.submissions)
    await _turn(loop, monkeypatch)
    assert len(loop.submissions) == submissions_before + 1, (
        "an app that had been in real use did not get a GPU back after a "
        "genuine idle release -- clause 3 of the row fails"
    )


# --------------------------------------------------------------------------- #
# The brake itself
# --------------------------------------------------------------------------- #


class _Brake:
    """The minimum surface ``_note_gpu_release`` touches."""

    def __init__(self, threshold=RELEASE_THRESHOLD):
        self.logger = logger
        self.scale_down_threshold = threshold
        self.gpu_observed_busy = set()
        self.unused_gpu_releases = 0
        self.scale_up_backoff_until = 0
        self.scale_up_backoff_logged = False
        self.last_scale_up_shape = None
        self.churned_shape = None


def test_the_brake_doubles_from_one_threshold_and_is_capped():
    """Pins the schedule, because the bound is the whole deliverable.

    Doubling from one release threshold means the brake is never shorter than
    the idle interval that earned it; the cap means a first caller arriving
    late still waits at most an hour.
    """
    brake = _Brake()
    seen = []
    for n in range(1, 7):
        brake.scale_up_backoff_until = 0
        SlurmWorkers._note_gpu_release(brake, "n%d" % n, 0)
        seen.append(brake.scale_up_backoff_until)

    assert seen == [600, 1200, 2400, 3600, 3600, 3600], seen
    assert max(seen) == slurm_workers_module.GPU_CHURN_BACKOFF_MAX_SECONDS


def test_a_release_after_real_work_clears_the_brake_outright():
    """Clause 3's mechanism, tested at the unit it lives in.

    A node that did work and went quiet must not leave a brake behind, or an
    application in genuine use is denied the GPU it just earned.
    """
    brake = _Brake()
    SlurmWorkers._note_gpu_release(brake, "parked", 0)
    assert brake.unused_gpu_releases == 1
    assert brake.scale_up_backoff_until > 0

    brake.gpu_observed_busy.add("worked")
    SlurmWorkers._note_gpu_release(brake, "worked", 1000)

    assert brake.unused_gpu_releases == 0
    assert brake.scale_up_backoff_until == 0


def test_a_quiet_cluster_forgets_a_brake_it_is_no_longer_about():
    """A stopped application must not hand its brake to the next one."""
    brake = _Brake()
    SlurmWorkers._note_gpu_release(brake, "parked", 0)
    SlurmWorkers._note_gpu_release(brake, "parked2", 0)
    assert brake.unused_gpu_releases == 2

    SlurmWorkers._reset_gpu_churn_state(brake)

    assert brake.unused_gpu_releases == 0
    assert brake.scale_up_backoff_until == 0
    assert brake.gpu_observed_busy == set()


async def test_an_unmeasurable_gpu_is_not_counted_as_work():
    """``None`` means the probe could not read the node, not that it was busy.

    Letting it clear the brake would make a wedged node -- which cannot be
    released either, by the existing rule -- also silently re-enable churn.
    """
    worker = _Loop(_Clock())
    worker.gpu_busy = None
    nodes = {
        "n1": {
            "slurm_job_id": "1",
            "total_cpu": 16,
            "used_cpu": 16,
            "total_gpu": 1,
            "used_gpu": 1,
        }
    }
    assert await SlurmWorkers._find_gpu_idle_nodes(worker, nodes) == set()
    assert (
        worker.gpu_observed_busy == set()
    ), "an unmeasurable node was recorded as having done work"


async def test_the_reset_runs_before_the_scale_down_cooldown_can_skip_it():
    """The reset's call site, not just the function.

    ``_check_scale_down`` returns early on its own cooldown and worker-count
    guards. If the reset sat after those, a cluster that went quiet would keep
    its brake for as long as the guards kept refusing -- so this pins the
    ordering rather than the arithmetic.
    """

    class _Quiet:
        def __init__(self):
            self.logger = logger
            self.min_workers = 0
            self.scale_down_check_interval = CHECK_INTERVAL
            self.last_scale_down_check = time.time()  # cooldown NOT elapsed
            self.gpu_observed_busy = {"old"}
            self.unused_gpu_releases = 3
            self.scale_up_backoff_until = time.time() + 3600
            self.scale_up_backoff_logged = False
            self.last_scale_up_shape = None
            self.churned_shape = None
            self.ray_cluster = SimpleNamespace(cluster_status_history=None)

        async def get_num_worker_jobs(self):
            return 0

        def _reset_gpu_churn_state(self):
            return SlurmWorkers._reset_gpu_churn_state(self)

    quiet = _Quiet()
    await SlurmWorkers._check_scale_down(quiet, probe_gpus=True)

    assert quiet.unused_gpu_releases == 0, (
        "the brake survived a quiet cluster because the reset is placed after "
        "an early return"
    )
    assert quiet.scale_up_backoff_until == 0


# --------------------------------------------------------------------------- #
# The brake must be aimed, not cluster-wide
# --------------------------------------------------------------------------- #


class _Shaped:
    """A scale-up stand-in whose pending request has a configurable shape."""

    def __init__(self, clock, required):
        self.logger = logger
        self.clock = clock
        self.required = required
        self.submitted = []

        self.worker_creation_task = None
        self.last_scale_up_time = 0
        self.scale_up_cooldown = 0
        self.max_workers = 4
        self.default_num_cpus = 1
        self.default_num_gpus = 0
        self.default_mem_in_gb_per_cpu = 1
        self.default_time_limit = "01:00:00"
        self.further_slurm_args = ""

        self.gpu_observed_busy = set()
        self.unused_gpu_releases = 0
        self.scale_up_backoff_until = 0
        self.scale_up_backoff_logged = False
        self.last_scale_up_shape = None
        self.churned_shape = None
        self.scale_down_threshold = RELEASE_THRESHOLD

        self.ray_cluster = SimpleNamespace(
            status={
                "cluster": {
                    "pending_resources": {
                        "total": 1,
                        "actors": [{"required_resources": self.required}],
                        "tasks": [],
                        "jobs": [],
                    }
                }
            },
            cluster_status_history=None,
        )

    async def get_num_worker_jobs(self):
        return 0

    def _note_gpu_release(self, node_id, current_time):
        return SlurmWorkers._note_gpu_release(self, node_id, current_time)


async def _ask(worker):
    async def fake_add_worker(**kwargs):
        worker.submitted.append(kwargs)

    worker._add_worker = fake_add_worker
    await SlurmWorkers._check_scale_up(worker)
    if worker.worker_creation_task is not None:
        await worker.worker_creation_task
        worker.worker_creation_task = None


async def test_a_braked_gpu_shape_does_not_hold_up_cpu_only_work(clocked):
    """A parked GPU replica must not stall the rest of the cluster.

    The brake is armed by a GPU release that never did work; a CPU-only
    pending request is a different question and has to be satisfied at once.
    """
    gpu = _Shaped(clocked, {"CPU": 1, "GPU": 1})
    await _ask(gpu)
    assert len(gpu.submitted) == 1, "the GPU request was never submitted"
    gpu._note_gpu_release("n1", clocked.time())
    assert gpu.scale_up_backoff_until > clocked.time(), "the brake was not armed"

    # Same worker state, but the pending work now asks for CPUs only.
    cpu = _Shaped(clocked, {"CPU": 4})
    cpu.unused_gpu_releases = gpu.unused_gpu_releases
    cpu.scale_up_backoff_until = gpu.scale_up_backoff_until
    cpu.churned_shape = gpu.churned_shape
    await _ask(cpu)

    assert len(cpu.submitted) == 1, (
        "CPU-only pending work was refused a worker by a brake earned by a GPU "
        "replica -- the brake is being applied cluster-wide, not to the shape "
        "that churned"
    )
    assert cpu.submitted[0]["num_gpus"] == 0


async def test_the_brake_still_holds_the_shape_that_churned(clocked):
    """The control for the test above: the aimed brake must still bite.

    Without this, scoping the brake could satisfy the previous test by never
    braking anything at all.
    """
    worker = _Shaped(clocked, {"CPU": 1, "GPU": 1})
    await _ask(worker)
    worker._note_gpu_release("n1", clocked.time())

    again = _Shaped(clocked, {"CPU": 1, "GPU": 1})
    again.unused_gpu_releases = worker.unused_gpu_releases
    again.scale_up_backoff_until = worker.scale_up_backoff_until
    again.churned_shape = worker.churned_shape
    await _ask(again)

    assert again.submitted == [], (
        "the GPU shape that was just released unused was provisioned again "
        "immediately -- the brake no longer applies to anything"
    )
