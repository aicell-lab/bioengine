"""`get_app_status` bounds each application's read, and keeps the rest.

Before this, the per-app status reads were gathered with no timeout and no
`return_exceptions`, so one application that never returned hung the whole call.
The caller then got nothing: not a partial result, not an indication of which
application was stuck, and so no way to tell a wedged application from a wedged
worker.

THE ARMS DRIVE THE REAL `get_app_status`, NOT A COPY OF ITS GATHER
  An earlier draft of this file lifted the gather block into the test and asserted
  against that. It passed -- and it would have passed with the production fix
  deleted, because the thing it exercised was the copy. So the real unbound
  `AppsManager.get_app_status` is bound onto a stub here, and only its four
  collaborators are doubled:

      self._deployed_applications   -- which apps exist
      self.ray_cluster              -- check_connection + the two .remote() reads
      self._get_app_status          -- the per-application read being bounded
      self.logger / _may_read_app_identity

  Everything else -- the gather, the timeout, the exception routing, the
  permission projection -- is the shipped code. Delete the `timeout=` or the
  `return_exceptions=True` and these arms hang or fail.

HOW THE SLOW APP IS MADE SLOW
  By doubling `_get_app_status`, which is exactly the unit the gather bounds.

THE BOUND IS MONKEYPATCHED DOWN, NEVER WAITED OUT
  The shipped bound is 30 s and a suite may not spend that. Each arm lowers
  `APP_STATUS_TIMEOUT_S` on the module and asserts elapsed time against the
  LOWERED value, so the arm proves the call is bounded by that constant rather
  than by whatever the sleep happened to be.
"""

import asyncio
import time
from typing import Any, Dict, List

import pytest

from bioengine.apps import manager as manager_module
from bioengine.apps.manager import AppsManager, public_app_status


class _FakeLogger:
    def __init__(self) -> None:
        self.errors: List[str] = []
        self.error_exc_info: List[Any] = []

    def error(self, msg: str, *, exc_info: Any = None) -> None:
        # `exc_info` is captured rather than ignored: whether a traceback reaches the
        # worker log is itself asserted on. A read that RAISED must carry one -- a
        # KeyError that logs as one line of `type: str` is an unrecoverable diagnosis
        # -- and a read that merely ran out of time must NOT, because that traceback
        # is only this bound firing. A `**kwargs` sink would have accepted both
        # silently and made the distinction untestable.
        self.errors.append(str(msg))
        self.error_exc_info.append(exc_info)

    def warning(self, msg: str) -> None:  # pragma: no cover - not asserted on
        pass

    def info(self, msg: str) -> None:  # pragma: no cover - not asserted on
        pass

    def debug(self, msg: str) -> None:  # pragma: no cover - not asserted on
        pass


class _Remote:
    """Stands in for a Ray `.remote()` handle returning a fixed value."""

    def __init__(self, value: Any) -> None:
        self._value = value

    async def remote(self) -> Any:
        return self._value


class _FakeProxyHandle:
    def __init__(self) -> None:
        self.get_serve_instance_details = _Remote({"applications": {}})
        self.get_all_death_causes = _Remote({})


class _FakeRayCluster:
    def __init__(self) -> None:
        self.proxy_actor_handle = _FakeProxyHandle()

    async def check_connection(self) -> None:
        return None


def _healthy(app_id: str) -> Dict[str, Any]:
    """A status entry rich enough that losing it is visibly a loss."""
    return {
        "status": "RUNNING",
        "artifact_id": f"ws/{app_id}",
        "version": "1.2.3",
        "running_version": "1.2.3",
        "available_methods": ["ping"],
        "deployments": {"EntryApp": {"status": "HEALTHY"}},
    }


class _Manager:
    """The REAL `get_app_status`, with only its collaborators doubled."""

    # The methods under test, taken off the real class.
    get_app_status = AppsManager.get_app_status
    _unavailable_app_status = AppsManager._unavailable_app_status

    def __init__(self, app_ids: List[str], slow: Dict[str, float]) -> None:
        self._deployed_applications = {a: {} for a in app_ids}
        self._slow = slow
        self.logger = _FakeLogger()
        self.ray_cluster = _FakeRayCluster()
        self.reads_started: List[str] = []

    async def _get_app_status(
        self, application_id: str, **_kwargs: Any
    ) -> Dict[str, Any]:
        self.reads_started.append(application_id)
        delay = self._slow.get(application_id)
        if delay is not None:
            await asyncio.sleep(delay)
        return _healthy(application_id)

    def _may_read_app_identity(self, context: Any, application_id: str) -> bool:
        return True

    async def call(self, **over: Any) -> Dict[str, Any]:
        """Invoke the real method with every argument given explicitly.

        Explicit because the signature's defaults are pydantic ``Field`` objects:
        omitting one hands the body a ``FieldInfo``, not the number in it.
        """
        kwargs: Dict[str, Any] = dict(
            application_ids=None,
            logs_tail=30,
            n_previous_replica=0,
            deployment_logs=None,
            context={"user": {"id": "tester", "is_anonymous": False}},
        )
        kwargs.update(over)
        return await self.get_app_status(**kwargs)


@pytest.fixture
def bound(monkeypatch):
    """Lower the shipped bound for the duration of one arm, and hand it back."""

    def _set(seconds: float) -> float:
        # ``raising=False`` ON PURPOSE, and it is the difference between a red arm
        # that demonstrates this defect and one that demonstrates nothing.
        # Measured against the pre-fix tree: with the default ``raising=True`` this
        # fixture itself raises AttributeError, because the constant does not exist
        # there -- so every arm taking this fixture reddens pre-fix, INCLUDING the
        # controls, which must pass pre-fix for the red arms to mean anything. A
        # red arm whose controls cannot run is not specific to anything.
        #
        # The cost is that a RENAME of the constant would no longer be caught here:
        # setattr would quietly create the new name, the shipped code would keep
        # reading 30 s, and a bounded arm would wait out a 30 s sleep instead of
        # failing. That hole is closed in
        # `test_the_real_method_is_under_test_not_a_copy_of_it`, which asserts the
        # name exists -- so the name is checked exactly once, where a failure reads
        # as "the constant moved" rather than as a handful of mystery errors.
        monkeypatch.setattr(
            manager_module, "APP_STATUS_TIMEOUT_S", seconds, raising=False
        )
        return seconds

    return _set


@pytest.mark.asyncio
async def test_the_real_method_is_under_test_not_a_copy_of_it():
    """Guard the premise of every other arm in this file.

    If `get_app_status` or `_unavailable_app_status` stops being the real
    attribute -- renamed, moved, wrapped -- these arms would quietly test a stub.

    This arm is also where the constant's NAME is checked, because the `bound`
    fixture deliberately does not check it (see the comment there).
    """
    assert _Manager.get_app_status is AppsManager.get_app_status
    assert _Manager._unavailable_app_status is AppsManager._unavailable_app_status
    # And the bound the arms lower is the one the shipped code reads...
    assert isinstance(manager_module.APP_STATUS_TIMEOUT_S, float)
    # ...and the shipped default really is the long one, so no arm above is
    # accidentally passing because the production bound is already sub-second.
    assert manager_module.APP_STATUS_TIMEOUT_S >= 10.0


@pytest.mark.asyncio
async def test_one_unresponsive_app_does_not_cost_the_others_their_status(bound):
    """The half that matters: the survivors are present AND correct."""
    limit = bound(0.3)
    # 'stuck' sleeps far past the bound; the others return immediately.
    m = _Manager(["alpha", "stuck", "omega"], slow={"stuck": 30.0})

    t0 = time.monotonic()
    out = await m.call()
    elapsed = time.monotonic() - t0

    # 1. It returned at all, and within the bound rather than within the sleep.
    assert elapsed < limit * 4, f"took {elapsed:.2f}s against a {limit}s bound"

    # 2. Every application is keyed, including the one that could not be read.
    assert sorted(out) == ["alpha", "omega", "stuck"]

    # 3. THE SURVIVORS CARRY THEIR REAL DATA -- not a placeholder, not an empty dict.
    for ok in ("alpha", "omega"):
        assert out[ok] == _healthy(ok), f"{ok}'s status was degraded by its neighbour"

    # 4. The unreadable one says so, in the agreed shape and nothing more.
    assert out["stuck"]["status"] == "STATUS_UNAVAILABLE"
    assert set(out["stuck"]) == {"status", "message"}

    # 5. The message names the application, the reason and the bound, because
    #    "unavailable" with no cause is the dead end the bound exists to end.
    msg = out["stuck"]["message"]
    assert "stuck" in msg
    assert "timed out" in msg
    assert f"{limit:g}s" in msg

    # 6. And the server-side log names which application, which is what an
    #    operator reading the worker log needs.
    assert any("stuck" in e for e in m.logger.errors)


@pytest.mark.asyncio
async def test_the_status_string_is_the_one_the_dashboard_was_told_to_expect(bound):
    """`STATUS_UNAVAILABLE` is a pinned contract, not an implementation detail.

    The dashboard renders the raw status string verbatim until a label ships for
    it, so re-spelling this value puts a different token on a user's screen. This
    arm exists to fail if someone "tidies" it.
    """
    bound(0.2)
    m = _Manager(["only"], slow={"only": 30.0})
    out = await m.call()
    assert out["only"]["status"] == "STATUS_UNAVAILABLE"
    # Not any value that would read as a fault of the application, nor as health.
    assert out["only"]["status"] not in {
        "RUNNING",
        "NOT_RUNNING",
        "FAILED",
        "UNKNOWN",
        "DEPLOYING",
    }


@pytest.mark.asyncio
async def test_a_raising_app_is_reported_without_losing_the_others(bound):
    """A read that RAISES is the same loss as one that hangs, and was also fatal.

    `return_exceptions=True` is what fixes this half; the timeout alone would not.
    """
    bound(5.0)  # generous: nothing here should time out

    class _Raiser(_Manager):
        async def _get_app_status(self, application_id: str, **kwargs: Any):
            if application_id == "broken":
                raise RuntimeError("ray serve said no")
            return await _Manager._get_app_status(self, application_id, **kwargs)

    m = _Raiser(["alpha", "broken", "omega"], slow={})
    out = await m.call()

    assert sorted(out) == ["alpha", "broken", "omega"]
    assert out["alpha"] == _healthy("alpha")
    assert out["omega"] == _healthy("omega")
    assert out["broken"]["status"] == "STATUS_UNAVAILABLE"
    # The reason is carried through rather than flattened into "timed out", which
    # would send a reader looking for a slow app that does not exist.
    assert "RuntimeError" in out["broken"]["message"]
    assert "timed out" not in out["broken"]["message"]


@pytest.mark.asyncio
async def test_a_raising_read_still_leaves_a_traceback_in_the_worker_log(bound):
    """The reply is two keys, so the TRACEBACK has to survive somewhere.

    Collecting exceptions instead of propagating them means a programming error in
    a per-app read no longer reaches the caller as a stack. If the log does not
    carry it either, the change has converted a loud failure into one line of
    `type: str` and the cause is unrecoverable. So the log gets `exc_info` for a
    read that RAISED -- and deliberately not for one that merely timed out, whose
    traceback is just this bound firing.
    """
    bound(0.2)

    boom = RuntimeError("ray serve said no")

    class _Raiser(_Manager):
        async def _get_app_status(self, application_id: str, **kwargs: Any):
            if application_id == "broken":
                raise boom
            return await _Manager._get_app_status(self, application_id, **kwargs)

    m = _Raiser(["broken", "stuck"], slow={"stuck": 30.0})
    out = await m.call()

    assert out["broken"]["status"] == "STATUS_UNAVAILABLE"
    assert out["stuck"]["status"] == "STATUS_UNAVAILABLE"

    # Pair each log line with the exc_info it was logged with, by the app it names.
    logged = {}
    for msg, exc in zip(m.logger.errors, m.logger.error_exc_info):
        for app_id in ("broken", "stuck"):
            if f"'{app_id}'" in msg:
                logged[app_id] = exc
    assert set(logged) == {"broken", "stuck"}, f"an app was not logged: {m.logger.errors}"

    # The RAISING read carries its exception, so the traceback is recoverable...
    assert logged["broken"] is boom
    # ...and the TIMED-OUT one does not, so the log is not filled with this bound's
    # own unwinding. Asserted as `is None`, not as falsy: a different exception
    # object here would be a real change and must not read as "no traceback".
    assert logged["stuck"] is None


@pytest.mark.asyncio
async def test_no_app_is_marked_unavailable_when_every_read_succeeds(bound):
    """The NO-OP arm. It must survive, or the arms above prove nothing.

    A change that marked everything `STATUS_UNAVAILABLE` would satisfy every
    assertion above. This is what refuses it.
    """
    bound(5.0)
    m = _Manager(["alpha", "beta", "gamma"], slow={"beta": 0.01})
    out = await m.call()

    assert sorted(out) == ["alpha", "beta", "gamma"]
    for app_id in ("alpha", "beta", "gamma"):
        assert out[app_id] == _healthy(app_id)
    assert not any(v["status"] == "STATUS_UNAVAILABLE" for v in out.values())
    assert m.logger.errors == [], f"a healthy call logged errors: {m.logger.errors}"


@pytest.mark.asyncio
async def test_the_reads_run_concurrently_rather_than_one_after_another(bound):
    """The bound must be PER APP, not a budget the apps share.

    Three apps each sleeping 0.2 s must still finish in about 0.2 s. Were the
    reads serialised, a 16-app site would pay sixteen bounds in the worst case and
    the whole point of bounding would be lost.
    """
    bound(5.0)
    n = 3
    delay = 0.2
    m = _Manager(
        [f"app{i}" for i in range(n)], slow={f"app{i}": delay for i in range(n)}
    )

    t0 = time.monotonic()
    out = await m.call()
    elapsed = time.monotonic() - t0

    assert len(out) == n
    assert all(v["status"] == "RUNNING" for v in out.values())
    assert (
        elapsed < delay * n * 0.8
    ), f"{n} reads of {delay}s took {elapsed:.2f}s, which is serial, not concurrent"


@pytest.mark.asyncio
async def test_an_unavailable_entry_survives_the_public_projection(bound):
    """An unauthorized caller must still learn the status could not be read.

    `public_app_status` is an ALLOWLIST, so a field absent from it is dropped. If
    `message` were ever removed from that list this entry would degrade to a bare
    status with no cause, which is the dead end the bound exists to end.
    """
    bound(0.2)

    class _Outsider(_Manager):
        def _may_read_app_identity(self, context: Any, application_id: str) -> bool:
            return False

    m = _Outsider(["only"], slow={"only": 30.0})
    out = await m.call()
    assert out["only"]["status"] == "STATUS_UNAVAILABLE"
    assert "message" in out["only"], (
        "the unavailable reason is dropped for unauthorized callers; "
        "'message' must stay in PUBLIC_APP_STATUS_FIELDS"
    )
    # Both keys are public, so the projection is a no-op on this entry.
    assert out["only"] == public_app_status(out["only"])


@pytest.mark.asyncio
async def test_cancelling_the_outer_call_still_propagates(bound):
    """THE CONTROL. Cancelling this call must raise, and needs no code to do it.

    An earlier arm here was named "cancelling the whole call" and never cancelled
    anything: it made one CHILD raise `CancelledError` and then asserted the whole
    call died. That pinned the harmful behaviour while its name claimed the
    opposite, and it is why the mutation harness's "cancellation arm reddened"
    result was evidence FOR the defect rather than against it.

    This arm cancels the OUTER task, which is what the name says. It passes with or
    without any `CancelledError` branch in the result loop, and that is the point:
    `asyncio.gather` re-raises `CancelledError` itself when the awaiting task is
    cancelled, whatever `return_exceptions` is set to, so the result loop is never
    reached and no code in it can be what protects this.
    """
    bound(5.0)
    m = _Manager(["alpha", "beta"], slow={"alpha": 5.0, "beta": 5.0})

    task = asyncio.create_task(m.call())
    await asyncio.sleep(0.05)          # let the gather actually start
    assert m.reads_started, "cancelled before the reads began; arm proves nothing"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # Nothing was reported as a degraded read on the way out, because the loop that
    # would have reported it never ran.
    assert not any("STATUS_UNAVAILABLE" in e for e in m.logger.errors)


@pytest.mark.asyncio
async def test_one_cancelled_child_does_not_cost_the_others_their_status(bound):
    """One child cancelled is a FAILED READ, not a reason to lose fifteen apps.

    This is the arm the previous version of this file got backwards. A single child
    raising `CancelledError` is the only case that reaches the result loop at all,
    and re-raising it there discards every other application's status -- the exact
    one-app-costs-all failure the bound exists to remove, moved to a different
    exception type. MEASURED on 3.11: three apps where one child raises
    `CancelledError` returned all three keys with no re-raise, and lost both
    survivors with one.

    So this arm reddens against the revision that re-raised, and it is the reason
    that branch is gone.
    """
    bound(5.0)

    class _OneCancelled(_Manager):
        async def _get_app_status(self, application_id: str, **kwargs: Any):
            if application_id == "cancelled":
                raise asyncio.CancelledError()
            return await _Manager._get_app_status(self, application_id, **kwargs)

    m = _OneCancelled(["alpha", "cancelled", "omega"], slow={})
    out = await m.call()

    # Every app is keyed -- nothing was lost to the one that was cancelled.
    assert sorted(out) == ["alpha", "cancelled", "omega"]
    # The survivors carry their REAL data, not a placeholder.
    for ok in ("alpha", "omega"):
        assert out[ok] == _healthy(ok), f"{ok}'s status was lost to a cancelled sibling"
    # And the cancelled one says so in the agreed shape, naming its own cause.
    assert out["cancelled"]["status"] == "STATUS_UNAVAILABLE"
    assert "CancelledError" in out["cancelled"]["message"]
    # Not misreported as a timeout: no bound was reached.
    assert "timed out" not in out["cancelled"]["message"]


@pytest.mark.asyncio
async def test_the_abandoned_read_is_cancelled_not_left_running(bound):
    """A bound that abandons the RESULT but not the WORK leaks a task per call.

    The dashboard polls this method, so a read left running behind each reply
    accumulates: on a wedged application, one task per poll, for as long as the
    page is open, each still holding whatever its read was waiting on. This is
    `asyncio.wait_for`'s own behaviour rather than something the fix adds -- which
    is exactly why it is worth pinning, because reaching the same bound with
    `asyncio.wait`, or with one timeout around the whole gather, would satisfy
    every other arm in this file and silently lose this property.
    """
    bound(0.2)

    class _Watcher(_Manager):
        def __init__(self, *a: Any, **k: Any) -> None:
            super().__init__(*a, **k)
            self.cancelled: List[str] = []

        async def _get_app_status(self, application_id: str, **kwargs: Any):
            try:
                return await _Manager._get_app_status(self, application_id, **kwargs)
            except asyncio.CancelledError:
                self.cancelled.append(application_id)
                raise

    m = _Watcher(["alpha", "stuck"], slow={"stuck": 30.0})
    out = await m.call()

    assert out["stuck"]["status"] == "STATUS_UNAVAILABLE"
    assert out["alpha"] == _healthy("alpha")
    assert m.cancelled == ["stuck"], (
        f"the abandoned read was not cancelled, so it is still running behind "
        f"the reply; cancelled={m.cancelled!r}"
    )


def test_the_shipped_bound_is_the_measured_one():
    """The bound's VALUE is the whole safety argument, so it is pinned.

    Every other arm lowers this constant, so none of them would notice it being
    changed in production. The value is justified by measurement, not taste: on
    the largest live site the whole 16-application call returns ~294 kB in
    1.9-2.6 s, so one application's share of a healthy call is well under a
    second and 30 s is roughly two orders of magnitude above it.

    The failure this guards against is a bound set NEAR the healthy
    distribution. At 1 s it would mark healthy applications unreadable whenever a
    read was slow -- turning a working call into a degraded one, which is a worse
    outcome than the unbounded hang being fixed here because it is silent and
    intermittent. So this arm is a limit on how far anyone may tighten the bound
    without re-measuring first.
    """
    assert manager_module.APP_STATUS_TIMEOUT_S == 30.0
