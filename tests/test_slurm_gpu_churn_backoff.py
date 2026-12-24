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

import inspect
import asyncio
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

#: The two shapes the aiming cases use. Distinct in the GPU figure, so a
#: brake aimed at one can never be mistaken for a brake aimed at the other.
GPU_SHAPE = (1, 1, 1)
CPU_SHAPE = (0, 4, 1)

#: What ``enable_gpu_churn_brake`` ships as, READ OFF PRODUCTION rather than
#: restated here. The brake is disarmed by default and is expected to stay that
#: way until a busy signal a short call cannot slip between exists. The
#: equivalence case below runs on this value, so flipping the shipped default
#: turns that case RED instead of letting it go on passing against a literal
#: ``False`` nobody would have thought to update.
SHIPPED_BRAKE_DEFAULT = (
    inspect.signature(SlurmWorkers.__init__)
    .parameters["enable_gpu_churn_brake"]
    .default
)


class _ServeSignalStub:
    """The Serve-counter signal for a replica that is deployed and never called.

    A parked replica is exactly that: its placement is readable, and its
    cumulative request counter never moves. So these simulations now assert
    "no traffic AND no GPU power", which is strictly more than the GPU power
    alone they asserted before. Set ``serve_requests_total`` to model a call.
    The counter signal's own behaviour lives in
    test_slurm_serve_request_busy_signal.py.
    """

    serve_requests_total = 0.0

    _is_held = SlurmWorkers._is_held
    _without_a_job = staticmethod(SlurmWorkers._without_a_job)

    async def _serve_replicas_by_node(self):
        node = getattr(self, "live_node", None)
        return {node: {"r1": "actor-r1"}} if node else {}

    async def _sample_serve_requests(self, job_id, replica_ids):
        return self.serve_requests_total

    async def _serve_request_running(self, node_id, replicas):
        return False

    async def _serve_traffic_rose(self, node_id, job_id, replica_ids):
        return await SlurmWorkers._serve_traffic_rose(
            self, node_id, job_id, replica_ids
        )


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


class _Loop(_ServeSignalStub):
    """A ``SlurmWorkers`` stand-in wired to one simulated parked replica.

    Only the attributes the two decision functions actually read are provided,
    so a production change that starts reading something new fails here loudly
    rather than silently taking a default.
    """

    def __init__(
        self,
        clock,
        *,
        gpu_busy=False,
        max_workers=4,
        enable_gpu_churn_brake=SHIPPED_BRAKE_DEFAULT,
    ):
        # Defaults to what PRODUCTION ships, so a stand-in built without an
        # opinion is the shipped worker -- and a probe written against this
        # harness measures the configuration that actually goes out. Every
        # case below that is about the brake arms it explicitly instead.
        self.enable_gpu_churn_brake = enable_gpu_churn_brake
        self.logger = logger
        self.clock = clock
        # The site power policy is opt-in and off in what production ships;
        # its own behaviour is covered in test_slurm_power_policy.py.
        self.gpu_min_power_watts = None

        # --- scale-up state -------------------------------------------------
        self.worker_creation_tasks = set()
        self.max_pending_workers = 4  # what production ships
        self.slurm_accounts = []
        self.refusals = {}
        self.creation_shapes = {}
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
        self.serve_requests_seen = {}
        self.submitted_shapes = {}
        self.shape_unused_releases = {}
        self.shape_backoff_until = {}
        self.shape_backoff_logged = {}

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

    _worker_shape = staticmethod(SlurmWorkers._worker_shape)

    def _requested_resources(self, required_resources):
        # The real method, for the same reason as below: the defaults floor
        # decides which brake a request lands under, so a local copy here could
        # disagree with production and the loop cases would not notice.
        return SlurmWorkers._requested_resources(self, required_resources)

    def _note_gpu_release(self, node_id, job_id, current_time):
        # The real method. The whole point of this file is the loop production
        # code actually runs, so the brake must not be reimplemented here.
        return SlurmWorkers._note_gpu_release(self, node_id, job_id, current_time)

    def _reset_gpu_churn_state(self):
        return SlurmWorkers._reset_gpu_churn_state(self)

    # -- the world's own transitions ----------------------------------------

    def _submit(self, kwargs):
        self._next_job += 1
        job = str(self._next_job)
        self.live_node = ("n%d" % self._next_job, job)
        self.submissions.append((self.clock.time(), job))
        # The pairing production records in ``_add_worker``. Without it a
        # release has no shape to aim a brake from and brakes nothing, so the
        # whole file would measure the unbraked loop and still look busy.
        self.submitted_shapes[job] = self._worker_shape(
            kwargs["num_gpus"], kwargs["num_cpus"], kwargs["mem_in_gb_per_cpu"]
        )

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
        for task in list(loop.worker_creation_tasks):
            await task
        loop.worker_creation_tasks.clear()
        if submitted:
            loop._submit(submitted["kwargs"])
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
    loop = _Loop(clocked, enable_gpu_churn_brake=True)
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
    loop = _Loop(clocked, enable_gpu_churn_brake=True)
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
    loop = _Loop(clocked, gpu_busy=True, enable_gpu_churn_brake=True)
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
    loop = _Loop(clocked, gpu_busy=True, enable_gpu_churn_brake=True)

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


class _Brake(_ServeSignalStub):
    """The minimum surface ``_note_gpu_release`` touches."""

    def __init__(
        self, threshold=RELEASE_THRESHOLD, enable_gpu_churn_brake=SHIPPED_BRAKE_DEFAULT
    ):
        self.logger = logger
        self.enable_gpu_churn_brake = enable_gpu_churn_brake
        self.scale_down_threshold = threshold
        self.gpu_observed_busy = set()
        self.serve_requests_seen = {}
        self.submitted_shapes = {}
        self.shape_unused_releases = {}
        self.shape_backoff_until = {}
        self.shape_backoff_logged = {}


def _release(brake, node_id, when, shape=GPU_SHAPE, job=None):
    """Release ``node_id``, having recorded the shape its job was submitted with.

    The pairing is what the brake is aimed from, so a helper that forgot to
    record it would make every case below pass for the wrong reason -- the
    unrecorded path brakes nothing at all. ``test_an_unrecorded_shape_brakes_nothing``
    pins that path on purpose.
    """
    job = job if job is not None else f"job-{node_id}"
    brake.submitted_shapes[job] = shape
    return SlurmWorkers._note_gpu_release(brake, node_id, job, when)


def test_the_brake_doubles_from_one_threshold_and_is_capped():
    """Pins the schedule, because the bound is the whole deliverable.

    Doubling from one release threshold means the brake is never shorter than
    the idle interval that earned it; the cap means a first caller arriving
    late still waits at most an hour.
    """
    brake = _Brake(enable_gpu_churn_brake=True)
    seen = []
    for n in range(1, 7):
        brake.shape_backoff_until.clear()
        _release(brake, "n%d" % n, 0)
        seen.append(brake.shape_backoff_until[GPU_SHAPE])

    assert seen == [600, 1200, 2400, 3600, 3600, 3600], seen
    assert max(seen) == slurm_workers_module.GPU_CHURN_BACKOFF_MAX_SECONDS


def test_a_release_after_real_work_clears_the_brake_outright():
    """Clause 3's mechanism, tested at the unit it lives in.

    A node that did work and went quiet must not leave a brake behind, or an
    application in genuine use is denied the GPU it just earned.
    """
    brake = _Brake(enable_gpu_churn_brake=True)
    _release(brake, "parked", 0)
    assert brake.shape_unused_releases[GPU_SHAPE] == 1
    assert brake.shape_backoff_until[GPU_SHAPE] > 0

    brake.gpu_observed_busy.add("worked")
    _release(brake, "worked", 1000)

    assert GPU_SHAPE not in brake.shape_unused_releases
    assert GPU_SHAPE not in brake.shape_backoff_until


def test_real_work_clears_only_its_own_shape():
    """The per-shape brakes must not be a shared scalar wearing a dict.

    A node of one shape doing real work says nothing about a different shape
    that is still churning, so clearing both would hand the churning one a
    free resubmission.
    """
    brake = _Brake(enable_gpu_churn_brake=True)
    _release(brake, "gpu-parked", 0, shape=GPU_SHAPE)
    _release(brake, "cpu-parked", 0, shape=CPU_SHAPE)
    assert set(brake.shape_backoff_until) == {GPU_SHAPE, CPU_SHAPE}

    brake.gpu_observed_busy.add("gpu-worked")
    _release(brake, "gpu-worked", 1000, shape=GPU_SHAPE)

    assert GPU_SHAPE not in brake.shape_backoff_until, "its own brake survived"
    assert CPU_SHAPE in brake.shape_backoff_until, (
        "a node of one shape doing real work cleared a DIFFERENT shape's brake, "
        "so the per-shape brakes are not independent"
    )


def test_each_shape_counts_its_own_doubling_ladder():
    """Two churning shapes must not accelerate each other's backoff."""
    brake = _Brake(enable_gpu_churn_brake=True)
    _release(brake, "a1", 0, shape=GPU_SHAPE)
    _release(brake, "b1", 0, shape=CPU_SHAPE)
    _release(brake, "a2", 0, shape=GPU_SHAPE)

    assert brake.shape_unused_releases[GPU_SHAPE] == 2
    assert brake.shape_unused_releases[CPU_SHAPE] == 1, (
        "the second GPU release advanced the CPU shape's ladder too, so the "
        "counters are shared"
    )
    assert brake.shape_backoff_until[GPU_SHAPE] == 1200
    assert brake.shape_backoff_until[CPU_SHAPE] == 600


def test_an_unrecorded_shape_brakes_nothing():
    """A node the worker adopted has no submitted shape to aim a brake from.

    Guessing one would aim it at an unrelated request, which is the defect
    this file's aiming cases exist to prevent. Nothing is braked instead.
    """
    brake = _Brake(enable_gpu_churn_brake=True)
    SlurmWorkers._note_gpu_release(brake, "adopted", "job-unknown", 0)

    assert brake.shape_backoff_until == {}, (
        "a release whose shape was never recorded armed a brake anyway, so it "
        f"is aimed at a shape nobody asked for: {brake.shape_backoff_until}"
    )
    assert brake.shape_unused_releases == {}


def test_a_quiet_cluster_forgets_a_brake_it_is_no_longer_about():
    """A stopped application must not hand its brake to the next one."""
    brake = _Brake(enable_gpu_churn_brake=True)
    _release(brake, "parked", 0, shape=GPU_SHAPE)
    _release(brake, "parked2", 0, shape=CPU_SHAPE)
    assert sum(brake.shape_unused_releases.values()) == 2

    SlurmWorkers._reset_gpu_churn_state(brake)

    assert brake.shape_unused_releases == {}
    assert brake.shape_backoff_until == {}
    assert brake.shape_backoff_logged == {}
    assert brake.submitted_shapes == {}
    assert brake.gpu_observed_busy == set()


async def test_an_unmeasurable_gpu_is_not_counted_as_work():
    """``None`` means the probe could not read the node, not that it was busy.

    Letting it clear the brake would make a wedged node -- which cannot be
    released either, by the existing rule -- also silently re-enable churn.
    """
    worker = _Loop(_Clock(), enable_gpu_churn_brake=True)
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
            self.gpu_min_power_watts = None
            self.min_workers = 0
            self.scale_down_check_interval = CHECK_INTERVAL
            self.last_scale_down_check = time.time()  # cooldown NOT elapsed
            self.gpu_observed_busy = {"old"}
            self.submitted_shapes = {"job-old": GPU_SHAPE}
            self.shape_unused_releases = {GPU_SHAPE: 3}
            self.shape_backoff_until = {GPU_SHAPE: time.time() + 3600}
            self.shape_backoff_logged = {GPU_SHAPE: True}
            self.ray_cluster = SimpleNamespace(cluster_status_history=None)

        async def get_num_worker_jobs(self):
            return 0

        def _reset_gpu_churn_state(self):
            return SlurmWorkers._reset_gpu_churn_state(self)

    quiet = _Quiet()
    await SlurmWorkers._check_scale_down(quiet, probe_gpus=True)

    assert quiet.shape_unused_releases == {}, (
        "the brake survived a quiet cluster because the reset is placed after "
        "an early return"
    )
    assert quiet.shape_backoff_until == {}
    assert quiet.submitted_shapes == {}


# --------------------------------------------------------------------------- #
# The brake must be aimed, not cluster-wide
# --------------------------------------------------------------------------- #


class _ShapedView:
    """Serves ``_Shaped.required`` fresh on every access.

    ``required`` may be one requirement dict or a LIST of them, which is what
    a cluster with two different pending shapes actually looks like. The list
    form matters: a pending list that only ever holds one item cannot show
    whether a braked item ends the walk or is stepped past, so a case written
    against the single form is blind to the starvation path by construction.
    """

    def __init__(self, worker):
        self._w = worker
        self.cluster_status_history = None

    @property
    def status(self):
        required = self._w.required
        items = required if isinstance(required, list) else [required]
        return {
            "cluster": {
                "pending_resources": {
                    "total": len(items),
                    "actors": [{"required_resources": r} for r in items],
                    "tasks": [],
                    "jobs": [],
                }
            }
        }


class _Shaped(_ServeSignalStub):
    """A scale-up stand-in whose pending request has a configurable shape."""

    def __init__(self, clock, required, enable_gpu_churn_brake=SHIPPED_BRAKE_DEFAULT):
        self.logger = logger
        self.enable_gpu_churn_brake = enable_gpu_churn_brake
        self.clock = clock
        self.required = required
        self.submitted = []

        self.worker_creation_tasks = set()
        self.max_pending_workers = 4  # what production ships
        self.slurm_accounts = []
        self.refusals = {}
        self.creation_shapes = {}
        self.last_scale_up_time = 0
        self.scale_up_cooldown = 0
        self.max_workers = 4
        self.default_num_cpus = 1
        self.default_num_gpus = 0
        self.default_mem_in_gb_per_cpu = 1
        self.default_time_limit = "01:00:00"
        self.further_slurm_args = ""

        self.gpu_observed_busy = set()
        self.serve_requests_seen = {}
        self.submitted_shapes = {}
        self.shape_unused_releases = {}
        self.shape_backoff_until = {}
        self.shape_backoff_logged = {}
        self.scale_down_threshold = RELEASE_THRESHOLD

        self._next_job = 500
        # Read LIVE, so one worker can be asked for one shape and then another
        # within a single run. A snapshot here would freeze the first shape and
        # the between-submissions case below could not be written at all.
        self.ray_cluster = _ShapedView(self)

    async def get_num_worker_jobs(self):
        return 0

    _worker_shape = staticmethod(SlurmWorkers._worker_shape)

    def _requested_resources(self, required_resources):
        # Delegated to production rather than reimplemented, so the defaults
        # floor and the VRAM rule that decide which brake a request lands under
        # are the real ones. A local copy here would let the two sides disagree
        # and every aiming case would still pass.
        return SlurmWorkers._requested_resources(self, required_resources)

    def _note_gpu_release(self, node_id, job_id, current_time):
        return SlurmWorkers._note_gpu_release(self, node_id, job_id, current_time)


async def _ask(worker):
    """One scale-up decision, returning the job id if one was submitted.

    The stand-in records ``job id -> shape`` the way ``_add_worker`` does.
    ``test_add_worker_records_the_shape_against_the_job_id`` pins that the
    production method really does this, so the harness cannot drift into
    recording a pairing the product does not.
    """

    async def fake_add_worker(**kwargs):
        worker._next_job += 1
        job = str(worker._next_job)
        worker.submitted.append(kwargs)
        worker.submitted_shapes[job] = worker._worker_shape(
            kwargs["num_gpus"], kwargs["num_cpus"], kwargs["mem_in_gb_per_cpu"]
        )
        worker.last_job = job

    worker.last_job = None
    worker._add_worker = fake_add_worker
    # The scale-up cooldown is a STRICT ``>``, so two decisions taken at the
    # same instant cannot both fire and the second ask would read as "the
    # brake held" when it was really the cooldown. One second is enough and
    # is far below every brake window in this file.
    worker.clock.advance(1)
    await SlurmWorkers._check_scale_up(worker)
    for task in list(worker.worker_creation_tasks):
        await task
    worker.worker_creation_tasks.clear()
    return worker.last_job


async def test_a_submission_in_between_does_not_steal_the_brake(clocked):
    """The brake belongs to the RELEASED node, not to the latest submission.

    Aiming it at "whatever was submitted last" is wrong in both directions at
    once, and this is the run that shows both: an orphan GPU worker is
    submitted, unrelated CPU-only work is submitted after it, and only then is
    the GPU node released unused. If the brake is aimed at the most recent
    submission it lands on the CPU shape -- so the churning GPU request is
    resubmitted immediately AND the innocent CPU work is held back.

    One worker, one timeline. The earlier version of this case built a fresh
    harness per shape, which is exactly why it could not catch this.
    """
    w = _Shaped(clocked, {"CPU": 1, "GPU": 1}, enable_gpu_churn_brake=True)
    gpu_job = await _ask(w)
    assert gpu_job is not None, "the GPU request was never submitted"
    assert w.submitted_shapes[gpu_job] == GPU_SHAPE

    # Unrelated CPU-only work arrives and is submitted BEFORE the release.
    w.required = {"CPU": 4}
    cpu_job = await _ask(w)
    assert cpu_job is not None, "the CPU request was never submitted"
    assert w.submitted_shapes[cpu_job] == CPU_SHAPE

    # Now the GPU node is released without ever having used its GPU.
    w._note_gpu_release("gpu-node", gpu_job, clocked.time())

    assert GPU_SHAPE in w.shape_backoff_until, (
        "the GPU shape that actually churned was not braked; the brake was "
        f"aimed elsewhere: {w.shape_backoff_until}"
    )
    assert CPU_SHAPE not in w.shape_backoff_until, (
        "unrelated CPU-only work was braked because it happened to be the "
        "most recent submission when the GPU node was released"
    )

    # And act on it, rather than only asserting the bookkeeping.
    w.required = {"CPU": 4}
    before = len(w.submitted)
    await _ask(w)
    assert (
        len(w.submitted) == before + 1
    ), "CPU-only work was refused a worker by a brake the GPU shape earned"

    w.required = {"CPU": 1, "GPU": 1}
    before = len(w.submitted)
    await _ask(w)
    assert len(w.submitted) == before, (
        "the GPU shape that was just released unused was provisioned again "
        "immediately -- the brake is not aimed at the shape that churned"
    )


async def test_the_brake_lifts_when_its_own_window_expires(clocked):
    """The control: the brake must be a delay, not a permanent refusal.

    Without this, aiming the brake could be satisfied by one that never lifts.
    """
    w = _Shaped(clocked, {"CPU": 1, "GPU": 1}, enable_gpu_churn_brake=True)
    job = await _ask(w)
    w._note_gpu_release("gpu-node", job, clocked.time())
    until = w.shape_backoff_until[GPU_SHAPE]

    before = len(w.submitted)
    await _ask(w)
    assert len(w.submitted) == before, "the brake did not hold at all"

    clocked.advance(until - clocked.time() + 1)
    await _ask(w)
    assert len(w.submitted) == before + 1, (
        f"the brake was still holding after its window ({until:.0f}s) expired, "
        "so it is a refusal rather than a delay"
    )


async def test_the_shape_key_survives_rays_float_resources(clocked):
    """Ray reports resources as floats; the two sides must still agree.

    ``(1.0, 1, 1) != (1, 1, 1)``, so a brake filed by the submission side
    would never be found by the decision side. That failure is silent and
    looks exactly like the pre-brake behaviour, so it needs its own case.
    """
    w = _Shaped(
        clocked,
        {"CPU": 1.0, "GPU": 1.0, "memory": 1024**3},
        enable_gpu_churn_brake=True,
    )
    job = await _ask(w)
    assert all(
        isinstance(v, int) for v in w.submitted_shapes[job]
    ), f"the recorded shape is not all ints: {w.submitted_shapes[job]!r}"

    w._note_gpu_release("gpu-node", job, clocked.time())
    before = len(w.submitted)
    await _ask(w)
    assert len(w.submitted) == before, (
        "a float-valued pending request was resubmitted immediately: the shape "
        "the brake was filed under does not equal the shape it is looked up by"
    )


async def test_add_worker_records_the_shape_against_the_job_id(monkeypatch):
    """Production, not the harness, must record ``job id -> shape``.

    Every aiming case above leans on that pairing, and they all install a
    stand-in for ``_add_worker``. If the real method stopped recording it, the
    brake would have nothing to aim from and would silently brake nothing --
    the pre-brake behaviour -- while those cases stayed green on a pairing only
    the test harness writes. So the pairing is asserted against the real method
    here, with the SLURM side of it faked and nothing else.
    """

    class _Submitter:
        def __init__(self):
            self.logger = logger
            self.default_num_gpus = 0
            self.default_num_cpus = 1
            self.default_mem_in_gb_per_cpu = 1
            self.default_time_limit = "01:00:00"
            self.further_slurm_args = ""
            self.submitted_shapes = {}
            self.worker_creation_tasks = set()
            self.submitted_accounts = {}
            self._note_accepted = lambda account, shape: None

        _worker_shape = staticmethod(SlurmWorkers._worker_shape)
        _cancel_given_up_job = SlurmWorkers._cancel_given_up_job

        def _create_sbatch_script(self, **kwargs):
            return "/tmp/does-not-matter.sh"

        async def _submit_job(self, script, delete_script=True):
            return "7654321"

        async def _get_jobs(self):
            # Stop the join wait immediately: this case is about the record
            # written before the wait, not about the wait.
            return {}

        async def _cancel_jobs(self, job_ids):
            self.cancelled = list(job_ids)

    w = _Submitter()
    # Float resources on purpose, so this also pins the int coercion at the
    # place the record is written. The join wait then fails and ``_add_worker``
    # handles that itself, so the outcome of the CALL is not what is asserted
    # -- the record written before the wait is. Asserting on the raise instead
    # would couple this case to the error handling it is not about, and it
    # already moved once: with ``_cancel_jobs`` reachable, nothing propagates.
    try:
        await SlurmWorkers._add_worker(
            w, num_gpus=1.0, num_cpus=2.0, mem_in_gb_per_cpu=3.0
        )
    except Exception:
        pass
    assert w.cancelled == ["7654321"], (
        "the submit path was not reached, so this case proves nothing about "
        "the record written on it"
    )

    assert w.submitted_shapes == {"7654321": (1, 2, 3)}, (
        "_add_worker did not record the shape against the submitted job id, so "
        "every brake aimed from a released node would have nothing to read: "
        f"{w.submitted_shapes!r}"
    )


async def test_a_braked_shape_last_in_the_pending_list_does_not_starve_the_others(
    clocked,
):
    """One parked GPU replica must not hold up every other pending shape.

    The scale-up walk used to read a SINGLE pending item -- the last one
    carrying explicit requirements -- derive its shape, and return if that
    shape was braked. So whenever the churning request happened to be the last
    pending item, nothing else was provisioned for the whole brake: up to an
    hour at the top of the ladder, and again on every rung. The brake is meant
    to hold back its own shape only, and this is the case that says so.

    Written with the braked shape LAST on purpose. With it first the walk
    reaches the CPU item on its very first step and passes even on the
    unwalked code, which would make this a case that cannot fail.
    """
    worker = _Shaped(clocked, {"CPU": 1, "GPU": 1}, enable_gpu_churn_brake=True)
    clock = clocked

    # Brake the GPU shape the way a real churn would: a GPU node released
    # having never been seen busy.
    _release(worker, "node-a", clock.time(), shape=GPU_SHAPE, job="900")
    assert GPU_SHAPE in worker.shape_backoff_until, (
        "the GPU shape was not braked, so this case would pass without "
        "exercising anything"
    )
    gpu_until = worker.shape_backoff_until[GPU_SHAPE]

    # Two pending shapes, the braked one last.
    worker.required = [
        {"CPU": 4},  # CPU-only work, unbraked -> CPU_SHAPE
        {"CPU": 1, "GPU": 1},  # the braked GPU shape
    ]

    job = await _ask(worker)

    assert job is not None, (
        "nothing was provisioned while unbraked CPU-only work was pending: one "
        "parked GPU replica is still starving every other shape"
    )
    assert worker.submitted_shapes[job] == CPU_SHAPE, (
        "the walk provisioned something other than the unbraked CPU shape: "
        f"{worker.submitted_shapes[job]!r}"
    )
    # And the brake it stepped past is untouched -- stepping past is not
    # clearing.
    assert worker.shape_backoff_until.get(GPU_SHAPE) == gpu_until, (
        "walking past the braked shape altered its brake, so a starved "
        "cluster would now also forget why it was braking"
    )


async def test_when_every_pending_shape_is_braked_nothing_is_provisioned(clocked):
    """The brake still has to be a brake when it applies to everything.

    The counterpart of the case above: stepping past a braked candidate must
    not turn into provisioning something anyway once the list runs out. If it
    did, the walk would have replaced a starvation bug with a brake that never
    holds, and no other case in this file would notice.
    """
    worker = _Shaped(clocked, {"CPU": 1, "GPU": 1}, enable_gpu_churn_brake=True)
    clock = clocked

    _release(worker, "node-a", clock.time(), shape=GPU_SHAPE, job="900")
    _release(worker, "node-b", clock.time(), shape=CPU_SHAPE, job="901")
    assert set(worker.shape_backoff_until) == {
        GPU_SHAPE,
        CPU_SHAPE,
    }, f"both shapes were not braked: {worker.shape_backoff_until!r}"

    worker.required = [{"CPU": 4}, {"CPU": 1, "GPU": 1}]

    assert (
        await _ask(worker) is None
    ), "a worker was provisioned although every pending shape was braked"
    assert worker.submitted == [], f"submitted anyway: {worker.submitted!r}"


async def test_the_hold_off_message_reports_the_longest_of_several_brakes(
    clocked, caplog
):
    """A hold-off message must not understate how long the hold is.

    With more than one shape braked the function reports one of them. Reporting
    the shortest would tell an operator to wait 600s when the cluster is held
    for 2400s, which reads as the brake being broken when it is working.
    """
    worker = _Shaped(clocked, {"CPU": 1, "GPU": 1}, enable_gpu_churn_brake=True)
    clock = clocked

    # Three releases of the GPU shape, one of the CPU shape, so the GPU ladder
    # is further along and its window is strictly the longer one.
    for i in range(3):
        _release(worker, "node-a", clock.time(), shape=GPU_SHAPE, job=f"90{i}")
    _release(worker, "node-b", clock.time(), shape=CPU_SHAPE, job="910")
    gpu_window = worker.shape_backoff_until[GPU_SHAPE] - clock.time()
    cpu_window = worker.shape_backoff_until[CPU_SHAPE] - clock.time()
    assert gpu_window > cpu_window, (
        f"the GPU window is not the longer one ({gpu_window} vs {cpu_window}), "
        "so this case cannot tell the longest from the shortest"
    )

    worker.required = [{"CPU": 4}, {"CPU": 1, "GPU": 1}]

    with caplog.at_level(logging.INFO, logger="test"):
        assert await _ask(worker) is None
    held = [r.message for r in caplog.records if "Holding off" in r.message]
    assert (
        held
    ), f"no hold-off message was logged: {[r.message for r in caplog.records]}"
    reported = int(held[-1].split("another ")[1].split("s:")[0])
    assert reported >= int(gpu_window) - 2, (
        f"the message reported {reported}s while the cluster is held for "
        f"{gpu_window:.0f}s -- the shortest brake was reported, not the longest"
    )
    assert "2 pending resource shapes are held" in held[-1], (
        "the message does not say other shapes are also held, so an operator "
        f"reading it would expect work to resume at once: {held[-1]!r}"
    )


async def test_add_worker_prunes_pairings_for_jobs_slurm_no_longer_lists():
    """``submitted_shapes`` must not grow without bound.

    Only a GPU-idle release consumes an entry. A job that ends any other way --
    ordinary scale-down, a SLURM time limit, a failed start -- leaves its entry
    behind, and on a cluster that never goes fully quiet (the only thing that
    clears the dict wholesale) that is unbounded growth. The prune uses the
    live job list the join wait already reads, and that list includes pending
    and configuring jobs, so a worker that has not joined Ray yet must KEEP its
    pairing -- which is the half that would silently disarm the brake.
    """

    class _Submitter:
        def __init__(self):
            self.logger = logger
            self.default_num_gpus = 0
            self.default_num_cpus = 1
            self.default_mem_in_gb_per_cpu = 1
            self.default_time_limit = "01:00:00"
            self.further_slurm_args = ""
            self.worker_creation_tasks = set()
            self.submitted_accounts = {}
            self._note_accepted = lambda account, shape: None
            # Two stale pairings and one that SLURM still lists.
            self.submitted_shapes = {
                "dead-1": GPU_SHAPE,
                "dead-2": CPU_SHAPE,
                "still-queued": GPU_SHAPE,
            }

        _worker_shape = staticmethod(SlurmWorkers._worker_shape)

        def _create_sbatch_script(self, **kwargs):
            return "/tmp/does-not-matter.sh"

        async def _submit_job(self, script, delete_script=True):
            return "7654321"

        async def _get_jobs(self):
            # The submitted job and one still queued; the two dead ones are
            # gone from SLURM. Returning the submitted job keeps the loop past
            # its "no longer running" check and into the prune.
            job = {"state": "PENDING", "runtime": "0:00"}
            return {"7654321": job, "still-queued": job}

        async def _cancel_jobs(self, job_ids):
            self.cancelled = list(job_ids)

        class _NoNodes:
            async def _get_cluster_state_bounded(self):
                # No node carries the job, so the loop goes round again -- the
                # prune has already run by then, which is what is asserted.
                # Cancelled, because the wait goes on after a read that failed.
                raise asyncio.CancelledError("stop the join wait here")

        ray_cluster = _NoNodes()

    w = _Submitter()
    try:
        await SlurmWorkers._add_worker(w, num_gpus=1, num_cpus=1, mem_in_gb_per_cpu=1)
    except Exception:
        pass

    assert getattr(w, "cancelled", None) == [
        "7654321"
    ], "the submit path was not reached, so nothing here was exercised"
    assert set(w.submitted_shapes) == {"7654321", "still-queued"}, (
        "the prune did not keep exactly the jobs SLURM still lists: "
        f"{w.submitted_shapes!r}"
    )
    assert (
        w.submitted_shapes["still-queued"] == GPU_SHAPE
    ), "a queued job's pairing was rewritten rather than kept"


# --------------------------------------------------------------------------- #
# The config switch: with it off, this is main
# --------------------------------------------------------------------------- #

#: The parked-replica loop's submit/release schedule on origin/main
#: ``a473c8ad``, in seconds from the first turn, MEASURED by running this file's
#: own harness against that commit's ``slurm_workers.py``: the pre-brake
#: ``_check_scale_up`` and ``_find_gpu_idle_nodes``, loaded side by side with the
#: branch's and driven through the same ``_turn``. These are not a target and
#: not a derivation -- they are what the unbraked loop does, which is the churn
#: this row is about.
MAIN_PARKED_SUBMISSIONS = [0, 499, 998, 1497, 1996, 2495, 2994, 3493]
MAIN_PARKED_RELEASES = [439, 938, 1437, 1936, 2435, 2934, 3433]


async def _schedule(loop, monkeypatch, seconds=ONE_HOUR):
    """Run the loop and return its submit/release times relative to the start."""
    t0 = loop.clock.time()
    await _run_for(loop, monkeypatch, seconds)
    return (
        [round(t - t0) for t, _ in loop.submissions],
        [round(t - t0) for t, _ in loop.releases],
    )


async def test_the_disarmed_brake_changes_no_submit_decision(clocked, monkeypatch):
    """As shipped, the brake must not change a single scale-up decision.

    The brake rests on one instantaneous power sample per monitoring turn, so a
    call that starts and finishes between two samples is never seen and the
    replica is braked for work it really did. Until a busy signal a short call
    cannot slip between exists, the brake ships OFF, and "off" has to mean
    *byte-for-byte the old behaviour*, not "mostly the old behaviour".

    So this runs the worst case for the brake -- the parked replica, which is
    the only scenario where an armed brake does anything at all -- on the
    SHIPPED default, and pins the whole schedule against main's.

    The armed arm at the end is what stops this being vacuous. An equivalence
    assertion that passed under both settings would prove only that the
    scenario never reaches the brake; here the same scenario under the same
    harness demonstrably diverges the moment the switch is on.
    """
    assert SHIPPED_BRAKE_DEFAULT is False, (
        "the GPU-churn brake is shipped ARMED. It may only be armed on a site "
        "once the autoscaler has a busy signal a short call cannot fall "
        "between -- an instantaneous per-turn power sample is not one, and "
        "arming it costs an interactive app its GPU for 600s or more instead "
        "of about 19s. If this default was changed deliberately, that decision "
        "belongs on the record, not in a test's expectations."
    )

    disarmed = _Loop(clocked, enable_gpu_churn_brake=SHIPPED_BRAKE_DEFAULT)
    submissions, releases = await _schedule(disarmed, monkeypatch)

    assert submissions == MAIN_PARKED_SUBMISSIONS, (
        "the disarmed brake changed a scale-up decision: the loop asked SLURM "
        f"for a GPU at {submissions}, where main a473c8ad asks at "
        f"{MAIN_PARKED_SUBMISSIONS}"
    )
    assert releases == MAIN_PARKED_RELEASES, (
        f"the disarmed brake changed a release: {releases} against main's "
        f"{MAIN_PARKED_RELEASES}"
    )
    assert disarmed.shape_backoff_until == {}, (
        "the disarmed brake filed a hold-off anyway: "
        f"{disarmed.shape_backoff_until!r}. Nothing reads it while the switch "
        "is off, but a brake that keeps accumulating state is one flipped "
        "default away from being live"
    )
    assert disarmed.shape_unused_releases == {}, (
        f"the disarmed brake counted unused releases: "
        f"{disarmed.shape_unused_releases!r}"
    )

    # The control. Same harness, same scenario, switch on -- and the schedule
    # has to move, or the two assertions above are measuring nothing.
    armed = _Loop(_Clock(), enable_gpu_churn_brake=True)
    monkeypatch.setattr("bioengine.cluster.slurm_workers.time", armed.clock)
    armed_submissions, _ = await _schedule(armed, monkeypatch)
    assert armed_submissions != MAIN_PARKED_SUBMISSIONS, (
        "the armed brake made the same decisions as main, so this scenario "
        "never reaches the brake and the equivalence above is vacuous"
    )
    assert armed.shape_backoff_until, (
        "the armed brake filed no hold-off, so the switch is not reaching the "
        "code it is supposed to gate"
    )


async def test_a_busy_replica_is_untouched_by_the_switch_either_way(
    clocked, monkeypatch
):
    """The other branch of ``check_scaling``, for completeness.

    A replica that uses its GPU is never released, so the brake has nothing to
    file and both settings must look exactly like main. Measured against the
    same main arm: one submission, no release.
    """
    off = _Loop(clocked, gpu_busy=True, enable_gpu_churn_brake=SHIPPED_BRAKE_DEFAULT)
    off_submissions, off_releases = await _schedule(off, monkeypatch)

    on = _Loop(_Clock(), gpu_busy=True, enable_gpu_churn_brake=True)
    monkeypatch.setattr("bioengine.cluster.slurm_workers.time", on.clock)
    on_submissions, on_releases = await _schedule(on, monkeypatch)

    assert (
        off_submissions == on_submissions == [0]
    ), f"a busy replica was resubmitted: off={off_submissions} on={on_submissions}"
    assert (
        off_releases == on_releases == []
    ), f"a busy replica's GPU was released: off={off_releases} on={on_releases}"
