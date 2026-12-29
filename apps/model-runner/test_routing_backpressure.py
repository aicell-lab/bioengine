"""The runner refuses a request it cannot place, instead of retrying it for ever.

MEASURED on production KTH after the campaign that caused it was cut from 16
concurrent sessions to 2. Per minute from the runtime replica log, rejections
("Replica at capacity of max_ongoing_requests=10") against completions:

    00:52  rej=406 ok=2     00:56  rej=341 ok=5
    00:53  rej=700 ok=11    00:57  rej=504 ok=5
    00:54  rej=437 ok=5     00:58  rej=418 ok=4
    00:55  rej=589 ok=8     00:59  rej=540 ok=4

Demand had already dropped. The entry logged "Failed to route request after 50
attempts over 22.89s. Retrying." — a Ray Serve router message, present in
neither this app nor the bioengine package — while a caller's own read showed
``get_load 0.04`` and an empty worker queue, and its job never completed.

THREE SEPARATE THINGS MADE THAT INVISIBLE, and each gets its own arm here:

1. ``RuntimeDeployment`` declared no ``max_queued_requests``. Absent is Ray
   Serve's UNBOUNDED default, so the router accepted every dispatch and retried
   placement for ever rather than refusing anything.
2. The entry awaited that call with no deadline.
3. The job is marked ``running`` BEFORE the RPC, so a request parked in the
   router reports the same state as one computing on a GPU, and the only
   per-service metric (``get_load``) belongs to the worker proxy and measures
   its semaphore — which is genuinely near-idle, because every call to this
   service returns in milliseconds.

WHAT THIS DELIBERATELY DOES NOT ASSERT: that a slow prediction is cancelled.
Bounding the whole call would turn a 126 s predict, a queue behind
``_gpu_lock``, or a multi-gigabyte venv build into failed work. Only the wait
BEFORE any replica takes the request is bounded, and the ``runtime_received_at``
marker is what makes that distinction measurable rather than assumed. The arm
``test_a_replica_that_has_the_request_is_never_timed_out`` is the one that would
catch a fix which over-reaches, and it is the most important arm in this file.
"""

from __future__ import annotations

import asyncio
import inspect
import textwrap

import pytest

import entry
import runtime


# --------------------------------------------------------------------------
# helpers that fail with a sentence rather than an AttributeError, so the RED
# demonstration on an unfixed tree reports a failed assertion and not an ERROR
# --------------------------------------------------------------------------
def _attr(owner, name, why, label=None):
    obj = getattr(owner, name, None)
    assert obj is not None, f"{label or owner!r}.{name} is absent: {why}"
    return obj


def _impl(deployment):
    """The class behind a ``@bioengine.app``.

    ``@bioengine.app`` leaves a Ray Serve ``Deployment`` OBJECT in the module,
    not the class, so ``EntryDeployment._dispatch_predict`` is an
    ``AttributeError`` rather than the method. Reaching through
    ``func_or_class`` is how a test gets at the real implementation.
    """
    return getattr(deployment, "func_or_class", deployment)


def _queued_cap(deployment):
    """The EFFECTIVE ``max_queued_requests`` this deployment would ship with.

    Read off the built ``DeploymentConfig`` rather than grepping the decorator
    source: the config is what Ray actually applies, so it also catches a cap
    that is overridden or defaulted somewhere between the decorator and the
    deployment. ``None``/absent is the unbounded default.
    """
    cfg = getattr(deployment, "_deployment_config", None)
    if cfg is None:
        return None
    return getattr(cfg, "max_queued_requests", None)


def _is_bounded(cap) -> bool:
    """Whether a ``max_queued_requests`` value is an actual bound.

    MEASURED on origin/main: a deployment that declares nothing reports
    ``max_queued_requests == -1``, not ``None``. A ``cap is not None`` test
    therefore passes on the unbounded default: ``200 > -1`` is true, so
    comparing two caps proves nothing unless both are known to be real
    bounds. Anything non-positive is Ray's "no limit" sentinel.
    """
    return cap is not None and cap > 0


class _FakeRuntime:
    """Stands in for the RuntimeDeployment handle.

    ``behaviour`` decides what the awaited call does, which is the only thing
    the entry can observe about placement.
    """

    def __init__(self, behaviour, exc=None):
        self.behaviour = behaviour
        self.exc = exc
        self.calls = 0
        self.cancelled = False
        self.received = None  # the kwargs the runtime actually got

    async def predict_from_disk(self, request_id, **kwargs):
        # ``request_id`` is REQUIRED here because it is required on the real
        # ``RuntimeDeployment.predict_from_disk``. A double that accepts
        # ``**kwargs`` alone cannot refuse a call missing a required argument,
        # and that is precisely how a dropped ``request_id`` stayed invisible.
        self.calls += 1
        self.received = dict(kwargs, request_id=request_id)
        if self.behaviour == "raise":
            raise self.exc
        if self.behaviour == "ok":
            return None
        # "hang" — never returns on its own, exactly like a request the router
        # cannot place.
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            self.cancelled = True
            raise


class _Entry:
    """The two methods under test, bound to a minimal object.

    Binding the real functions to a bare object keeps the test on the actual
    implementation while avoiding RuntimeDeployment, Ray and a Hypha client.
    Only what the methods touch is provided.
    """

    def __init__(self, received=False, runtime_=None, started=False):
        self._received = received or started
        self._started = started
        self.runtime = runtime_
        self._infer_jobs = {}
        self._test_jobs = {}
        self._board = None  # no replica has written its name
        impl = _impl(entry.EntryDeployment)
        # Bind ONLY what the class actually has. Binding unconditionally would
        # make every arm die of AttributeError on an unfixed tree, including the
        # controls — an ERROR where a named assertion belongs.
        for name in (
            "_dispatch_predict",
            "_choose_part",
            "_send_to",
            "_really_on",
            "_queue_snapshot",
            "_runtime_has_received",
            "_runtime_phase",
        ):
            fn = getattr(impl, name, None)
            if fn is not None:
                setattr(self, name, fn.__get__(self))

    # what the marker reader sees on the shared PVC. Every arm before this one
    # returned at most ``runtime_received_at``, so no arm ever presented a
    # STARTED job and the snapshot's blindness to one could not show up.
    def _read_runtime_state_file(self, request_id):
        if self._started:
            return {"runtime_received_at": 1.0, "runtime_started_at": 2.0}
        return {"runtime_received_at": 1.0} if self._received else None


def _job(state, run_started_ts=None, job_id="r1"):
    return {"job_id": job_id, "state": state, "run_started_ts": run_started_ts}


# ==========================================================================
# clause 1 — the router is bounded, and the entry refuses rather than waits
# ==========================================================================
def test_the_runtime_declares_a_finite_router_queue():
    """An absent max_queued_requests is the unbounded default — the root cause."""
    depth = _queued_cap(runtime.RuntimeDeployment)
    assert _is_bounded(depth), (
        f"RuntimeDeployment ships max_queued_requests={depth!r}, which is Ray "
        "Serve's UNBOUNDED sentinel (measured as -1 on origin/main): the router "
        "accepts every dispatch and retries placement for ever instead of "
        "refusing anything"
    )


def test_the_entry_queue_stays_deeper_than_the_runtimes():
    """Bounding the runtime must not start dropping at the entry instead.

    A request refused at the RUNTIME comes back as a failed job carrying a
    reason. One dropped at the ENTRY loses a request id the caller is already
    holding. So the entry's queue has to remain the roomier of the two, or this
    fix would trade an invisible backlog for an invisible drop.
    """
    runtime_cap = _queued_cap(runtime.RuntimeDeployment)
    entry_cap = _queued_cap(entry.EntryDeployment)
    assert _is_bounded(runtime_cap), (
        f"the runtime router is still unbounded (max_queued_requests="
        f"{runtime_cap!r}), so there is no back pressure to position the "
        "entry's queue against"
    )
    assert _is_bounded(entry_cap), f"entry max_queued_requests={entry_cap!r}"
    assert entry_cap > runtime_cap, (
        f"entry max_queued_requests={entry_cap} is not deeper than the "
        f"runtime's {runtime_cap}: back pressure would surface as an entry-side "
        "drop, which loses the caller's request id"
    )


def test_backpressure_becomes_a_busy_refusal_not_an_endless_retry():
    """A full router queue must reach the caller as a refusal with a reason."""
    try:
        from ray.serve.exceptions import BackPressureError
    except ImportError:
        pytest.skip("this Ray build has no BackPressureError to raise")
    rt = _FakeRuntime("raise", BackPressureError(60, 60))
    e = _Entry(received=False, runtime_=rt)
    with pytest.raises(RuntimeError) as got:
        asyncio.run(e._dispatch_predict(request_id="r1"))
    msg = str(got.value)
    assert (
        "busy" in msg.lower() and "retry" in msg.lower()
    ), f"a backpressure drop must say the service is busy and to retry; got: {msg}"
    assert "r1" in msg, f"the refusal must name the request; got: {msg}"


def test_a_request_that_never_reaches_a_replica_is_refused_not_retried_for_ever(
    monkeypatch,
):
    """The defect itself: no replica ever takes it, so the wait must END."""
    monkeypatch.setattr(entry, "_ROUTING_DEADLINE_S", 0.25, raising=False)
    monkeypatch.setattr(entry, "_ROUTING_POLL_S", 0.05, raising=False)
    rt = _FakeRuntime("hang")
    e = _Entry(received=False, runtime_=rt)
    with pytest.raises(RuntimeError) as got:
        asyncio.run(asyncio.wait_for(e._dispatch_predict(request_id="r1"), timeout=10))
    msg = str(got.value)
    assert (
        "busy" in msg.lower() and "retry" in msg.lower()
    ), f"an unplaceable request must be refused with a busy/retry message; got: {msg}"
    assert rt.cancelled, "the abandoned runtime call was never cancelled"


def test_the_refusal_says_nothing_ran_so_the_caller_does_not_blame_its_model():
    """Wording matters: the caller must not read this as a bad model or input."""
    err = _attr(
        entry,
        "_busy_retry_later_error",
        "there is no distinct busy/retry refusal, so a saturated runner is "
        "indistinguishable from a broken model",
    )
    msg = str(err("req-7", 611.0))
    assert "req-7" in msg
    assert "611" in msg, f"the wait length is the actionable number; got: {msg}"
    low = msg.lower()
    assert (
        "no inference was attempted" in low or "nothing ran" in low
    ), f"the refusal must say no inference happened; got: {msg}"
    assert (
        "not" in low and "fault" in low
    ), f"the refusal must clear the model and input of blame; got: {msg}"


def test_a_replica_that_has_the_request_is_never_timed_out(monkeypatch):
    """THE OVER-REACH ARM. A slow prediction is slow, not stuck.

    Same deadline, same hanging call — the ONLY difference from the arm above
    is that the received marker exists. A fix that bounds the whole call rather
    than the pre-assignment wait passes that arm and fails this one, and would
    convert every 126 s predict, GPU-lock queue and venv build into lost work.
    """
    monkeypatch.setattr(entry, "_ROUTING_DEADLINE_S", 0.25, raising=False)
    monkeypatch.setattr(entry, "_ROUTING_POLL_S", 0.05, raising=False)
    rt = _FakeRuntime("hang")
    e = _Entry(received=True, runtime_=rt)
    # Our own wait_for is what ends this test. The entry must NOT have raised
    # the busy refusal, even though four deadlines' worth of time passed: a
    # RuntimeError here is the over-reach this arm exists to catch.
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(asyncio.wait_for(e._dispatch_predict(request_id="r1"), timeout=1.0))


def test_a_placed_call_still_returns_its_result(monkeypatch):
    """The happy path keeps working — the bound must not change it."""
    monkeypatch.setattr(entry, "_ROUTING_DEADLINE_S", 0.25, raising=False)
    monkeypatch.setattr(entry, "_ROUTING_POLL_S", 0.05, raising=False)
    rt = _FakeRuntime("ok")
    e = _Entry(received=False, runtime_=rt)
    assert asyncio.run(e._dispatch_predict(request_id="r1")) is None
    assert rt.calls == 1


# ==========================================================================
# clause 2 — queued work is countable at the service level
# ==========================================================================
def test_the_snapshot_counts_a_job_waiting_to_be_routed():
    """The number a retry storm shows up in."""
    e = _Entry(received=False)
    snap = _attr(
        _impl(entry.EntryDeployment),
        "_queue_snapshot",
        "nothing reports the service-level backlog, so jobs waiting to be "
        "routed are counted by no metric",
    )
    assert snap is not None  # _attr already enforced this; keeps the name used
    e._infer_jobs["r1"] = _job("running")
    counts = e._queue_snapshot()
    assert counts["waiting_to_route"] == 1, counts
    assert counts["running_on_gpu"] == 0, counts
    assert counts["unfinished"] == 1, counts


def test_the_snapshot_separates_waiting_to_route_from_waiting_for_the_gpu():
    """A replica has it but the GPU is busy — a different problem, counted apart."""
    _attr(
        _impl(entry.EntryDeployment),
        "_queue_snapshot",
        "no service-level backlog count",
        label="EntryDeployment",
    )
    e = _Entry(received=True)
    e._infer_jobs["r1"] = _job("running")
    counts = e._queue_snapshot()
    assert counts["waiting_for_gpu"] == 1, counts
    assert counts["waiting_to_route"] == 0, (
        "a request a replica has already taken is not waiting to be routed; "
        f"got {counts}"
    )


def test_the_snapshot_counts_a_running_job_as_running():
    """A job actually on the GPU is counted as running.

    The fixture uses ``started=True``, so the state file carries
    ``runtime_started_at``. Its first version paired ``run_started_ts=5.0`` with
    a state file holding only ``runtime_received_at``, which the system cannot
    be in: ``run_started_ts`` is DERIVED from that file by the poll path, so a
    set field implies the marker. The snapshot reads the file rather than the
    field — see the arm about a job nobody polled — and the old pairing
    described an unreachable state.
    """
    _attr(
        _impl(entry.EntryDeployment),
        "_queue_snapshot",
        "no service-level backlog count",
        label="EntryDeployment",
    )
    e = _Entry(started=True)
    e._infer_jobs["r1"] = _job("running", run_started_ts=5.0)
    counts = e._queue_snapshot()
    assert counts["running_on_gpu"] == 1, counts
    assert counts["waiting_to_route"] == 0 and counts["waiting_for_gpu"] == 0, counts


def test_finished_jobs_are_not_counted_as_backlog():
    _attr(
        _impl(entry.EntryDeployment),
        "_queue_snapshot",
        "no service-level backlog count",
        label="EntryDeployment",
    )
    e = _Entry(received=False)
    for i, st in enumerate(("completed", "failed", "cancelled")):
        e._infer_jobs[f"r{i}"] = _job(st)
    counts = e._queue_snapshot()
    assert counts["unfinished"] == 0, counts


def test_a_test_job_is_never_miscounted_as_unrouted():
    """Test jobs write no state.json, so a filesystem probe reads 'absent'.

    Without the registry distinction every queued TEST job would be reported as
    waiting to be routed — inflating exactly the number an operator would act
    on. The marker is only meaningful for infer jobs.
    """
    _attr(
        _impl(entry.EntryDeployment),
        "_queue_snapshot",
        "no service-level backlog count",
        label="EntryDeployment",
    )
    e = _Entry(received=False)
    e._test_jobs["t1"] = _job("running", job_id="t1")
    counts = e._queue_snapshot()
    assert (
        counts["waiting_to_route"] == 0
    ), f"a test job has no runtime marker to be missing; got {counts}"
    assert counts["waiting_for_gpu"] == 1, counts


def test_get_status_exposes_the_queue():
    """Clause 2's deliverable: readable without the worker's get_load."""
    src = inspect.getsource(_impl(entry.EntryDeployment).get_status)
    assert "queue" in src and "_queue_snapshot" in src, (
        "get_status does not report the queue, so the only service-level "
        "load signal remains the worker proxy's get_load — which measures the "
        "proxy's semaphore and reads ~0 through a full inference backlog "
        "(clause 2)"
    )


def test_a_job_on_the_gpu_counts_as_running_even_if_nobody_polled_it():
    """The orphaned-backlog case: `run_started_ts` is filled only by a POLL.

    `job["run_started_ts"]` is populated lazily, inside the `get_infer_status`
    progress path. A job whose submitting session has stopped polling — the case
    this whole change exists for — therefore keeps it None however long the GPU
    has been busy with it. A snapshot keyed on that field reports
    `running_on_gpu == 0` during a backlog, which is worse than no number: an
    operator reads it as "nothing is running" and goes looking for the wrong
    fault. The runtime marker is the authority, and it is on disk whether or not
    anyone asks.
    """
    _attr(
        _impl(entry.EntryDeployment),
        "_queue_snapshot",
        "no service-level backlog count",
        label="EntryDeployment",
    )
    e = _Entry(started=True)
    e._infer_jobs["r1"] = _job("running", run_started_ts=None)
    counts = e._queue_snapshot()
    assert counts["running_on_gpu"] == 1, (
        "a job whose runtime wrote runtime_started_at is on the GPU; it must be "
        f"counted as running even though nothing has polled it. got {counts}"
    )
    assert counts["waiting_for_gpu"] == 0, counts
    assert counts["waiting_to_route"] == 0, counts


def test_a_received_but_unstarted_job_is_still_waiting_for_the_gpu():
    """The other side of the same read: received != started.

    Without this, a fix could satisfy the arm above by counting every received
    job as running, which would hide a real queue behind the GPU lock.
    """
    e = _Entry(received=True)
    e._infer_jobs["r1"] = _job("running", run_started_ts=None)
    counts = e._queue_snapshot()
    assert counts["waiting_for_gpu"] == 1, counts
    assert counts["running_on_gpu"] == 0, counts


def test_the_runtime_checks_its_input_before_stamping_or_building_anything():
    """The safety claim `_dispatch_predict` makes must be true in the runtime.

    An abandoned request's dir is RE-CREATED by persisting its failed record
    (`mkdir(parents=True)`), so "the dir is gone" cannot be the guarantee. The
    input check therefore has to come before the received marker, before the
    venv build and before the GPU lock — otherwise a late-assigned call stamps a
    marker that confuses the snapshot, and may spend a multi-gigabyte venv build
    and the GPU lock before failing.

    Ordered by AST LINE NUMBER over the function BODY, not by string offset over
    its source: the first version searched the whole source, and this function's
    own docstring names `runtime_received_at` and `self._gpu_lock` in prose, so
    the prose matched before the code and the arm failed on a correct tree.
    """
    import ast as _ast

    impl = _impl(runtime.RuntimeDeployment)
    src = inspect.getsource(impl)
    tree = _ast.parse(textwrap.dedent(src))
    fn = next(
        (
            n
            for n in _ast.walk(tree)
            if isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef))
            and n.name == "predict_from_disk"
        ),
        None,
    )
    assert fn is not None, "predict_from_disk not found in the runtime class"

    body = list(fn.body)
    if (
        body
        and isinstance(body[0], _ast.Expr)
        and isinstance(getattr(body[0], "value", None), _ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]  # drop the docstring node, prose is not code

    def first_line(needle):
        for stmt in body:
            for node in _ast.walk(stmt):
                seg = _ast.get_source_segment(textwrap.dedent(src), node) or ""
                if needle in seg:
                    return stmt.lineno
        return None

    l_check = first_line("input_dir.is_dir")
    l_marker = first_line("runtime_received_at")
    l_venv = first_line("_ensure_alt_venv")
    l_lock = first_line("self._gpu_lock")
    assert l_check is not None, "predict_from_disk no longer checks the input directory"
    for name, line in (
        ("the received marker", l_marker),
        ("the venv build", l_venv),
        ("the GPU lock", l_lock),
    ):
        assert line is not None, f"{name} not found in predict_from_disk's body"
        assert l_check < line, (
            f"the input check is at line {l_check}, {name} at {line}: a "
            "late-assigned call would reach the check having already paid for that"
        )


def _scaling(deployment):
    """``(max_ongoing_requests, max_replicas)`` off the BUILT deployment config.

    Derived rather than hard-coded: the queue-coherence arm below reasons from
    how many requests can be at the replicas holding the marker, and that is
    ``max_ongoing_requests x max_replicas``. Writing those as literals makes the
    arm silently wrong the day either is changed — which is the same drift this
    file exists to catch, one level up.
    """
    cfg = getattr(deployment, "_deployment_config", None)
    ongoing = getattr(cfg, "max_ongoing_requests", None)
    auto = getattr(cfg, "autoscaling_config", None)
    replicas = getattr(auto, "max_replicas", None)
    return ongoing, replicas


def test_the_router_queue_is_shallower_than_the_entrys():
    """The two bounds must stay coherent, derived from the config.

    The deadline is the guarantee; the depth decides how fast a request that
    cannot be served finds out. A depth whose worst-case wait dwarfs the
    deadline makes admission a promise the service cannot keep.

    FAST_PREDICT_S is the only literal left, and it is an observed property of
    the workload rather than a setting: 22 s was the quickest completion seen on
    the production cluster. Everything else is read from the deployments.
    """
    FAST_PREDICT_S = 22.0

    runtime_cap = _queued_cap(runtime.RuntimeDeployment)
    entry_cap = _queued_cap(entry.EntryDeployment)
    assert _is_bounded(runtime_cap), f"the runtime router is unbounded: {runtime_cap!r}"
    assert _is_bounded(entry_cap), f"entry max_queued_requests={entry_cap!r}"
    assert entry_cap > runtime_cap, (
        f"entry max_queued_requests={entry_cap} is not deeper than the runtime's "
        f"{runtime_cap}: back pressure would surface as an entry-side drop, "
        "which loses the caller's request id"
    )

    ongoing, replicas = _scaling(runtime.RuntimeDeployment)
    assert ongoing and replicas, (
        f"could not read the runtime's scaling from its config "
        f"(max_ongoing_requests={ongoing!r}, max_replicas={replicas!r}); this arm "
        "cannot reason about the queue without them"
    )
    at_replicas = ongoing * replicas  # already hold the marker, deadline-exempt
    worst_fast_s = ((runtime_cap + at_replicas) / replicas) * FAST_PREDICT_S
    assert worst_fast_s <= entry._ROUTING_DEADLINE_S, (
        f"a full {runtime_cap}-deep router queue waits ~{worst_fast_s:.0f}s even at "
        f"the fastest observed predict ({at_replicas} already at {replicas} replicas), "
        f"which exceeds the {entry._ROUTING_DEADLINE_S:.0f}s deadline — admission "
        "would routinely be followed by a refusal"
    )


def test_the_venv_actually_ARRIVES_at_the_runtime(monkeypatch):
    """The env must REACH `predict_from_disk`, not merely be forwarded-looking.

    A syntactic check of the wrapper cannot answer this. Asserting that the
    wrapper splats `**call_kwargs` into the runtime proves only that a splat
    exists — it says nothing about what is IN it. Measured on this head: a
    wrapper that does `call_kwargs.pop("python_env", None)`, or forwards a
    filtered comprehension, or sets `call_kwargs["python_env"] = None` before
    the splat, passes every syntactic form of the check and all 135 tests across
    both suites.

    So this arm is behavioural: drive the real `_dispatch_predict` and ask the
    RUNTIME what it received. A sentinel is used rather than a realistic value
    so a default, a None or an empty string cannot be mistaken for success.
    """
    monkeypatch.setattr(entry, "_ROUTING_DEADLINE_S", 0.25, raising=False)
    monkeypatch.setattr(entry, "_ROUTING_POLL_S", 0.05, raising=False)
    rt = _FakeRuntime("ok")
    e = _Entry(received=False, runtime_=rt)

    asyncio.run(e._dispatch_predict(request_id="r1", python_env="SENTINEL-VENV"))

    assert rt.received is not None, "the runtime was never called at all"
    assert "python_env" in rt.received, (
        "predict_from_disk received no python_env: the dispatch wrapper dropped it "
        f"on the way through. It got: {sorted(rt.received)}"
    )
    assert rt.received["python_env"] == "SENTINEL-VENV", (
        "predict_from_disk received python_env="
        f"{rt.received['python_env']!r}, not the value the caller passed — the "
        "wrapper altered it in transit"
    )


def test_the_dispatch_wrapper_forwards_every_kwarg_it_is_given(monkeypatch):
    """The companion: nothing else is silently dropped either.

    `_dispatch_predict` exists to add a deadline, not to filter arguments. If it
    ever starts choosing which kwargs to pass on, that is a behaviour change the
    previous arm would catch only for `python_env`.
    """
    monkeypatch.setattr(entry, "_ROUTING_DEADLINE_S", 0.25, raising=False)
    monkeypatch.setattr(entry, "_ROUTING_POLL_S", 0.05, raising=False)
    rt = _FakeRuntime("ok")
    e = _Entry(received=False, runtime_=rt)

    sent = {
        "request_id": "r1",
        "rdf_path": "/tmp/x/rdf.yaml",
        "weights_format": "torchscript",
        "default_blocksize_parameter": 7,
        "sample_id": "s",
        "remote_modified": "tok",
        "force_reload": True,
        "overrides": {"preprocessing": {}},
        "python_env": "SENTINEL-VENV",
    }
    asyncio.run(e._dispatch_predict(**sent))

    assert rt.received is not None, "the runtime was never called"
    missing = sorted(k for k in sent if k not in rt.received)
    altered = sorted(k for k in sent if k in rt.received and rt.received[k] != sent[k])
    assert not missing, f"the wrapper dropped these kwargs: {missing}"
    assert not altered, f"the wrapper altered these kwargs in transit: {altered}"
