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
  per-application `except` and these arms hang or fail.

  Note the fix does NOT use `gather(..., return_exceptions=True)`. Each read is
  wrapped individually, which is what lets a failed read be reported in the
  caller's own shape -- an exception object handed back by `gather` would still
  have to be translated, and `return_exceptions=True` would additionally
  swallow a `CancelledError`, which the last arm in this file refuses.

HOW THE SLOW APP IS MADE SLOW
  By doubling `_get_app_status`, which is exactly the unit the gather bounds.

THE BOUND IS MONKEYPATCHED DOWN, NEVER WAITED OUT
  The shipped bound is 30 s and a suite may not spend that. Each arm lowers
  `_PER_APP_STATUS_TIMEOUT_SECONDS` on the module and asserts elapsed time
  against the LOWERED value, so the arm proves the call is bounded by that
  constant rather than by whatever the sleep happened to be.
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
        #: ``(message, exc_info)`` per call. Recorded rather than discarded
        #: because whether the traceback was logged is an assertion of its own:
        #: the status entry tells the caller the worker log carries the cause, so
        #: a branch that logs without ``exc_info`` makes that sentence false and
        #: reduces a programming error to one line of ``type: str``.
        self.error_calls: List[Any] = []

    def error(self, msg: str, *, exc_info: Any = None) -> None:
        # `exc_info` is a NAMED keyword-only parameter rather than a `**kwargs`
        # sink. A sink accepts every spelling of every argument, so it would have
        # accepted a branch that logged no traceback at all and made the
        # distinction asserted on here untestable. A read that RAISED must carry
        # one; a read that merely timed out must NOT.
        self.errors.append(str(msg))
        self.error_calls.append((str(msg), exc_info))

    @property
    def error_exc_info(self) -> List[Any]:
        """The ``exc_info`` column of ``error_calls``, aligned with ``errors``.

        One recorder, two views: arms that pair a message with its traceback read
        `error_calls`, arms that zip against `errors` read this. Deriving it
        rather than appending twice is what stops the two drifting apart.
        """
        return [exc for _, exc in self.error_calls]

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

    # The method under test, taken off the real class. The entry builder it calls
    # is a MODULE function, not a method, so it is not bound here -- the shipped
    # code looks it up as a module global at call time and therefore gets the real
    # one, which `test_the_real_method_is_under_test_not_a_copy_of_it` asserts.
    get_app_status = AppsManager.get_app_status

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
        # Measured against the pre-fix code: the default ``raising=True`` makes this
        # fixture itself raise AttributeError, because the constant does not exist
        # there -- so ALL SEVEN arms that take this fixture reddened pre-fix,
        # including the three that are controls and MUST pass pre-fix. A red arm
        # where the controls cannot run is not specific to anything.
        #
        # The cost is that a RENAME of the constant would no longer be caught here:
        # setattr would quietly create the new name, the shipped code would keep
        # reading 30 s, and a bounded arm would wait out a 30 s sleep. That hole is
        # closed in `test_the_real_method_is_under_test_not_a_copy_of_it`, which
        # asserts the name exists -- so the name is checked exactly once, where a
        # failure reads as "the constant moved" instead of as seven mystery errors.
        monkeypatch.setattr(
            manager_module, "_PER_APP_STATUS_TIMEOUT_SECONDS", seconds, raising=False
        )
        return seconds

    return _set


@pytest.mark.asyncio
async def test_the_real_method_is_under_test_not_a_copy_of_it():
    """Guard the premise of every other arm in this file.

    If `get_app_status` stops being the real attribute -- renamed, moved, wrapped
    -- these arms would quietly test a stub. And if the module constant the
    fixture lowers were renamed, `monkeypatch.setattr` would still succeed on a
    plain module (it creates the attribute), the shipped code would keep reading
    30 s, and every bounded arm would wait out a 30 s sleep or fail for the wrong
    reason. So the name is asserted, not assumed.
    """
    assert _Manager.get_app_status is AppsManager.get_app_status
    # The bound the arms lower is the one the shipped code reads...
    assert isinstance(manager_module._PER_APP_STATUS_TIMEOUT_SECONDS, float)
    # ...and the shipped default really is the long one, so no arm is accidentally
    # passing because the production bound is already sub-second.
    assert manager_module._PER_APP_STATUS_TIMEOUT_SECONDS >= 10.0
    # The entry builder and the pinned status token are module-level, which is how
    # the shipped code reaches them and how this file asserts on them.
    assert callable(manager_module._status_unavailable)
    assert manager_module.APP_STATUS_UNAVAILABLE == "STATUS_UNAVAILABLE"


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
    assert "exceeded" in msg, f"the message does not say WHY: {msg!r}"
    assert f"{limit:g}s" in msg, (
        f"the message does not state the bound it exceeded, so a reader cannot "
        f"tell a tight bound from a wedged app: {msg!r}"
    )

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

    The per-application `except Exception` is what fixes this half; the timeout
    alone would not -- a read that raises in a millisecond never reaches it.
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
    assert "ray serve said no" in out["broken"]["message"]
    assert "exceeded" not in out["broken"]["message"]

    # THE TRACEBACK MUST REACH THE WORKER LOG, which is the other half of the
    # same finding. This branch catches programming errors too, and before the
    # fix such an error propagated and was logged with its traceback by whoever
    # caught it. Swallowing it into one line of `type: str` would be quieter
    # than the behaviour being replaced -- and the status entry tells the caller
    # the worker log holds the cause, so that sentence has to be true.
    raising_logs = [
        (msg, exc)
        for msg, exc in m.logger.error_calls
        if "broken" in msg and "failed" in msg
    ]
    assert (
        raising_logs
    ), f"nothing was logged for the raising app: {m.logger.error_calls!r}"
    # ASSERTS THE BEHAVIOUR, NOT THE SPELLING. `logging` renders a traceback from
    # either form of `exc_info`: `True`, which makes it read ambient
    # `sys.exc_info()`, or an exception instance, which does not. An earlier
    # revision of this arm demanded `exc is True` and so failed the product for
    # passing the exception OBJECT -- a stricter log, not a missing one. What has
    # to be true is that SOMETHING a traceback can be rendered from was passed,
    # and the two forms below are exhaustive for that. `None`, absent, or any
    # other falsy value still fails, which is the regression being guarded.
    assert all(
        exc is True or isinstance(exc, BaseException) for _, exc in raising_logs
    ), (
        "the raising branch logged with no renderable exc_info, so the traceback "
        "is gone and the status message points at a log that lacks it: "
        f"{raising_logs!r}"
    )
    # ...and the TIMEOUT branch must not claim a traceback it does not have:
    # there is no exception there to render, only a deadline that passed.
    assert not any("exceeded" in msg and exc for msg, exc in m.logger.error_calls)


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
    """THE CONTROL. Cancelling this call must raise, and no code here does that.

    An earlier arm in this position was named "cancelling the whole call" and
    never cancelled anything: it made one CHILD raise `CancelledError` and then
    asserted the whole call died. It pinned the harmful behaviour while its name
    claimed the opposite, which is why a mutation harness reported that arm
    reddening as evidence FOR the defect.

    Its docstring also argued that gathering with `return_exceptions=True` would
    hand an outer cancellation back as a per-app value and render it as
    `STATUS_UNAVAILABLE`. MEASURED on 3.11.18, that is false: `asyncio.gather`
    re-raises `CancelledError` itself when the awaiting task is cancelled,
    whatever `return_exceptions` is set to, and the result list is never produced
    -- so the loop that would render it never runs. That is what this arm pins,
    and it passes with or without any `CancelledError` handling in that loop.
    """
    bound(5.0)
    m = _Manager(["alpha", "beta"], slow={"alpha": 5.0, "beta": 5.0})

    task = asyncio.create_task(m.call())
    await asyncio.sleep(0.05)  # let the gather actually start
    assert m.reads_started, "cancelled before the reads began; arm proves nothing"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # Nothing was rendered as a degraded read, because that loop never ran.
    assert not any("STATUS_UNAVAILABLE" in e for e in m.logger.errors)


@pytest.mark.asyncio
async def test_one_cancelled_child_does_not_cost_the_others_their_status(bound):
    """One child cancelled is a FAILED READ, not a reason to lose the others.

    `bounded_status` catches `Exception`, and `CancelledError` is a
    `BaseException`, so a child cancelled on its own passes straight through it.
    Without `return_exceptions=True` on the gather that single cancellation
    propagates and discards every other application's status -- the exact
    one-app-costs-all failure this bound exists to remove, reached by a different
    exception type.

    MEASURED both ways on 3.11.18: three applications where one child raises
    `CancelledError` returned all three keys with the collection in place, and
    lost both survivors without it.
    """
    bound(5.0)

    class _OneCancelled(_Manager):
        async def _get_app_status(self, application_id: str, **kwargs: Any):
            if application_id == "cancelled":
                raise asyncio.CancelledError()
            return await _Manager._get_app_status(self, application_id, **kwargs)

    m = _OneCancelled(["alpha", "cancelled", "omega"], slow={})
    out = await m.call()

    assert sorted(out) == ["alpha", "cancelled", "omega"]
    for ok in ("alpha", "omega"):
        assert out[ok] == _healthy(ok), f"{ok}'s status was lost to a cancelled sibling"
    assert out["cancelled"]["status"] == "STATUS_UNAVAILABLE"
    assert "CancelledError" in out["cancelled"]["message"]

    # AND IT IS LOGGED. This was the one failure path that logged nothing while
    # the entry it returns tells the operator the worker log carries the cause,
    # so the reply pointed at an empty log and no line named the application.
    # Asserted on the message naming BOTH the application and the cancellation:
    # a line that says only "cancelled" does not tell an operator which app, and
    # this arm existing without that pairing is what let the gap through before.
    cancelled_lines = [
        msg for msg in m.logger.errors if "'cancelled'" in msg and "cancelled:" in msg
    ]
    assert cancelled_lines, (
        "a cancelled child logged nothing, so the message's "
        f"'see the worker log' promise is false: {m.logger.errors}"
    )

    # NO `exc_info` on this path: a cancellation has no traceback worth the noise,
    # and `bounded_status` has already logged every `Exception` with one. Asserted
    # `is None` rather than falsy so that a different object here reads as a
    # change rather than as "no traceback".
    assert [exc for msg, exc in m.logger.error_calls if "'cancelled'" in msg] == [None]

    # The empty `str(CancelledError())` must NOT leave a dangling separator. The
    # pre-fix message was "CancelledError: ." once the sentence was appended.
    assert "CancelledError: ." not in out["cancelled"]["message"]
    assert not out["cancelled"]["message"].startswith(
        "Status for 'cancelled' could not be read: CancelledError: ."
    )


@pytest.mark.asyncio
async def test_a_raising_read_still_leaves_a_traceback_in_the_worker_log(bound):
    """The reply is two keys, so the TRACEBACK has to survive somewhere.

    Collecting an exception instead of propagating it means a programming error
    in a per-app read no longer reaches the caller as a stack. If the log does
    not carry it either, the change has converted a loud failure into one line of
    `type: str` and the cause is unrecoverable. So the raising branch logs with
    `exc_info`, and the timeout branch deliberately does not: a timeout's
    traceback is only this bound firing.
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

    logged = {}
    for msg, exc in zip(m.logger.errors, m.logger.error_exc_info):
        for app_id in ("broken", "stuck"):
            if f"'{app_id}'" in msg:
                logged[app_id] = exc
    assert set(logged) == {
        "broken",
        "stuck",
    }, f"an app was not logged: {m.logger.errors}"

    # The RAISING read carries its exception, so the traceback is recoverable...
    assert logged["broken"] is boom
    # ...and the TIMED-OUT one does not. Asserted `is None`, not falsy: a different
    # exception object here is a real change and must not read as "no traceback".
    assert logged["stuck"] is None


@pytest.mark.asyncio
async def test_the_abandoned_read_is_cancelled_not_left_running(bound):
    """A bound that abandons the RESULT but not the WORK leaks a task per call.

    The dashboard polls this method, so a read left running behind each reply
    accumulates: on a wedged application, one task per poll, for as long as the
    page is open, each still holding whatever the read was waiting on. This is
    `asyncio.wait_for`'s documented behaviour rather than something the fix adds
    -- which is exactly why it is worth pinning, because reaching the same
    bound with `asyncio.wait`, or with a timeout around the whole gather, would
    satisfy every other arm here and silently lose this property.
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
    changed in production. Measured healthy per-application read latency, 57
    samples across the two Kubernetes sites: min 0.40 s, median 0.65 s,
    p95 1.06 s, max 1.19 s. 30 s is ~25x the slowest healthy observation, so it
    fires on nothing that was measured.

    The failure this guards against is a bound set NEAR the healthy
    distribution: at 1 s it would mark healthy applications unreadable on a slow
    poll, turning a working call into a degraded one -- a worse outcome than the
    unbounded hang being fixed, because it is silent and intermittent. So this
    arm is an upper bound on how far anyone may tighten it without re-measuring.
    """
    assert manager_module._PER_APP_STATUS_TIMEOUT_SECONDS == 30.0


def _proxy_actor_read_concurrency() -> int:
    """How many reads the REAL `BioEngineProxyActor` can run at once.

    DERIVED FROM THE SHIPPED ACTOR, NEVER HARD-CODED, and that is the whole
    difference between an oracle that watches the product and one that watches
    the test. An earlier version of this pair wrote `concurrency = 1` as a
    literal, so adding `max_concurrency` to the real actor -- which is one of the
    two shapes the fix for this limitation takes -- left both arms GREEN, while
    editing the literal with no product change produced exactly the
    "limitation RED, bounded GREEN" pattern that is supposed to mean the
    limitation is gone. The oracle could not tell a product fix from a test edit,
    and reported the test edit as the product fix.

    Reading the option off the actor class inverts that: the fix moves the arm
    and the test edit cannot.

    READS BOTH WIDENING OPTIONS, and it has to. It used to read
    ``max_concurrency`` alone, and the fix for this row took the other shape --
    ``concurrency_groups={"reads": N}``. MEASURED: with the fix applied and this
    function still reading only ``max_concurrency``, the derived width stayed 1
    and the limitation arm stayed GREEN against an actor that no longer
    serialises reads, while the product-fact arm correctly went RED. A width
    reader that can see only one of the two shapes reports the other as
    "nothing changed".
    """
    from bioengine.cluster.proxy_actor import BioEngineProxyActor

    options = getattr(BioEngineProxyActor, "_default_options", None) or {}
    declared = options.get("max_concurrency")
    if declared:
        return int(declared)
    # A named group widens only the methods assigned to it, which is exactly
    # what the per-application status reads are, so for this arm's purposes the
    # group's width IS the read width.
    groups = options.get("concurrency_groups") or {}
    reads = groups.get("reads")
    return int(reads) if reads else 1


#: The concurrency options that must NOT appear at the proxy actor's
#: construction site, because the arm below reads the actor's concurrency off
#: the decorator and an option passed to `.options(...)` never reaches it.
#:
#: They are refused there for different reasons, both measured on Ray 2.55.1:
#:
#: - `max_concurrency` at `.options(...)` widens Ray's DEFAULT group, which is
#:   where the mutators live. Three 0.5 s default-group calls took 1.5 s on an
#:   actor shaped like this one and 0.5 s with `.options(max_concurrency=8)` --
#:   so `claim_service_registration` would stop being mutually exclusive while
#:   every group assignment the arm reads still looked right.
#: - `concurrency_groups` at `.options(...)` is not a widening at all: Ray's
#:   `.options()` raises `ValueError: Setting 'concurrency_groups' is not
#:   supported in '.options()'`, so the actor would never be constructed. The
#:   declaration belongs in the decorator, where it is.
_WIDENING_OPTIONS = ("max_concurrency", "concurrency_groups")


def _proxy_actor_options_call_kwargs() -> List[str]:
    """Keyword names passed to `BioEngineProxyActor.options(...)` in the product.

    WHY SOURCE AND NOT RUNTIME. The actor's concurrency can be set in two
    places, and only one of them is readable off the class. The decorator's
    options land in `_default_options`; the ones passed to `.options(...)` at
    the construction site do not exist until that line runs, which needs a live
    Ray cluster. So this reads the call out of the source with `ast`.

    RAISES rather than returning empty when the call cannot be found. An empty
    list would make the construction-site arm vacuously true, which is the exact
    failure mode these arms exist to prevent: a check that could not run is not
    a pass.

    A `**` SPLAT IS RESOLVED OR REFUSED, NEVER DROPPED. An earlier version read
    `[kw.arg for kw in node.keywords if kw.arg is not None]`, and in `ast` a
    keyword with `arg is None` is exactly a `**` splat -- so that comprehension
    silently discarded it, and `**{"max_concurrency": 8}` at the construction
    site was invisible while the identical `max_concurrency=8` was not. A splat
    whose value is a literal dict of string keys is resolved to those names.
    Anything else -- `**opts`, a call, a comprehension, a non-string key --
    cannot be read statically, so it RAISES with a CANTRUN message rather than
    returning a list that silently omits it. Reporting "no concurrency option
    found" for a call the probe could not read is the same mistake in a new
    place.
    """
    import ast
    from pathlib import Path

    import bioengine.cluster.ray_cluster as ray_cluster_module

    source_path = Path(ray_cluster_module.__file__)
    tree = ast.parse(source_path.read_text())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        # Matches `BioEngineProxyActor.options(...)` and nothing else.
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "options"
            and isinstance(func.value, ast.Name)
            and func.value.id == "BioEngineProxyActor"
        ):
            names: List[str] = []
            for kw in node.keywords:
                if kw.arg is not None:
                    names.append(kw.arg)
                    continue
                # `kw.arg is None` is a `**` splat. Resolve it when it is a
                # literal mapping with string keys; refuse otherwise.
                value = kw.value
                keys = value.keys if isinstance(value, ast.Dict) else [None]
                if not all(
                    isinstance(k, ast.Constant) and isinstance(k.value, str)
                    for k in keys
                ):
                    raise AssertionError(
                        "`BioEngineProxyActor.options(...)` passes a `**` splat "
                        "this probe cannot read statically "
                        f"({ast.dump(value)[:120]}), so the construction-site "
                        "check did NOT run. Treat this as CANTRUN, not as a "
                        "pass: resolve the splat here, or move the option into "
                        "the `@ray.remote` decorator where the arms read it. A "
                        "splat is how `max_concurrency` can be passed without "
                        "any named keyword appearing at all."
                    )
                names.extend(k.value for k in keys)
            return names
    raise AssertionError(
        "could not find a `BioEngineProxyActor.options(...)` call in "
        f"{source_path.name}, so the construction-site check did NOT run. Treat "
        "this as CANTRUN, not as a pass: if that call was renamed or removed, "
        "re-point this probe before reading the arms below."
    )


def _probe_against_source(monkeypatch, tmp_path, source: str) -> List[str]:
    """Run `_proxy_actor_options_call_kwargs` over `source` instead of the product.

    The probe reads `bioengine.cluster.ray_cluster.__file__`, so pointing that
    at a temporary file is enough to drive it over crafted input. This is how
    the two arms below cover the splat branches WITHOUT mutating the product:
    a product mutation can only be run by hand, while these run on every CI job.
    """
    import bioengine.cluster.ray_cluster as ray_cluster_module

    path = tmp_path / "ray_cluster_stand_in.py"
    path.write_text(source)
    monkeypatch.setattr(ray_cluster_module, "__file__", str(path))
    return _proxy_actor_options_call_kwargs()


def test_a_literal_splat_at_the_construction_site_is_seen(monkeypatch, tmp_path):
    """A `**{...}` literal is RESOLVED, not dropped.

    In `ast` a keyword whose `arg` is `None` is exactly a splat, and an earlier
    version of the probe filtered those out, so `**{"max_concurrency": 8}` was
    the one way of widening the default group at the construction site that
    named no keyword -- and it never reaches `_default_options` either.
    """
    names = _probe_against_source(
        monkeypatch,
        tmp_path,
        'BioEngineProxyActor.options(name="x", **{"max_concurrency": 8})\n',
    )
    assert names == ["name", "max_concurrency"], names
    # The consequence, stated as the thing that matters: a splat-written option
    # is now in the set the construction-site arm screens against.
    assert [k for k in names if k in _WIDENING_OPTIONS] == ["max_concurrency"]
    # Control: with no splat the probe is unchanged, so the line above is not
    # passing because the probe now reports extra names for every call.
    assert _probe_against_source(
        monkeypatch, tmp_path, 'BioEngineProxyActor.options(name="x")\n'
    ) == ["name"]


def test_an_unreadable_splat_is_a_REFUSAL_not_an_empty_answer(monkeypatch, tmp_path):
    """`**opts` cannot be read statically, so the probe REFUSES.

    Returning the named keywords and quietly omitting what the splat might hold
    is the same defect as dropping it: the construction-site arm would then
    screen a set it knows is incomplete and report that as a pass. A check that
    could not run is not a pass, so this raises and says CANTRUN.
    """
    with pytest.raises(AssertionError, match="CANTRUN"):
        _probe_against_source(
            monkeypatch,
            tmp_path,
            'BioEngineProxyActor.options(name="x", **opts)\n',
        )
    # A non-string key is equally unreadable as a kwarg name, and must refuse
    # for the same reason rather than crashing somewhere later.
    with pytest.raises(AssertionError, match="CANTRUN"):
        _probe_against_source(
            monkeypatch, tmp_path, "BioEngineProxyActor.options(**{1: 2})\n"
        )
    # And the refusal is specific to a splat it cannot read: a call with no
    # `options(...)` at all still raises its own, different message.
    with pytest.raises(AssertionError, match="could not find"):
        _probe_against_source(monkeypatch, tmp_path, "x = 1\n")


def test_the_construction_site_leaves_the_concurrency_declaration_alone():
    """No concurrency option is passed to `BioEngineProxyActor.options(...)`.

    `test_the_proxy_actor_widens_reads_but_not_mutators` reads the actor's
    concurrency off the `@ray.remote` decorator and Ray's resolved group map.
    Neither can see an option passed at the construction site, because that
    option exists only when the line runs. So without this arm, the one change
    that breaks the mutator half outright -- `max_concurrency` at
    `.options(...)`, which widens the default group the mutators rely on --
    would leave every arm in this file GREEN. See `_WIDENING_OPTIONS` for what
    each option does there, measured.

    This probe existed before the `reads` group did, but nothing called it once
    the serialisation arm it served was replaced, so the construction site had
    gone unchecked.
    """
    passed = _proxy_actor_options_call_kwargs()
    found = [name for name in passed if name in _WIDENING_OPTIONS]
    assert not found, (
        f"`BioEngineProxyActor.options(...)` now passes {found}. "
        "`max_concurrency` there widens Ray's default group, so the mutators "
        "-- `claim_service_registration` among them -- are no longer serialised "
        "and no longer mutually exclusive; `concurrency_groups` there is "
        "refused by Ray's `.options()` and the actor would not start. Declare "
        "concurrency in the `@ray.remote` decorator, where the arms read it."
    )


#: Methods that MUTATE state shared across calls. Measured by AST census of
#: `proxy_actor.py` (direct touches, transitively through helpers, and through
#: the `_touch_on_call` decorator's wrapper). These must stay in Ray's DEFAULT
#: concurrency group, which Ray keeps strictly serialised -- that serialisation
#: is what `claim_service_registration` exists to provide.
_PROXY_ACTOR_MUTATORS = (
    "claim_service_registration",
    "clear_application_replicas",
    "register_serve_replica",
    "report_app_self_registration",
    "report_gpu_memory",
    "report_service_registration",
    "set_app_secret_env_vars",
    "keep_tokens",
    "set_pending_token",
    "take_pending_token",
)

#: Read-only methods that MUST be widened, because a stall in one of them is
#: what costs the other applications their status. The first three are the
#: actor calls a per-application status read makes; the last two are the calls
#: `get_app_status` makes before the per-application fan-out.
_PROXY_ACTOR_STATUS_PATH_READS = (
    "get_deployment_logs",
    "get_app_self_registration",
    "get_reported_token_issued_at",
    "get_serve_instance_details",
    "get_all_death_causes",
)


def _proxy_actor_group_for_methods() -> Dict[str, str]:
    """Ray's own resolved {method_name: concurrency_group} map for the actor.

    Read from `__ray_metadata__.method_meta.concurrency_group_for_methods`
    rather than from each function's `__ray_concurrency_group__` attribute:
    that map is what Ray itself dispatches on, so an assertion against it
    cannot pass while the running actor behaves differently.

    RAISES if the map cannot be reached, rather than returning {} -- an empty
    map would make every assertion below vacuously true, which is the precise
    failure these arms exist to prevent.
    """
    from bioengine.cluster.proxy_actor import BioEngineProxyActor

    metadata = getattr(BioEngineProxyActor, "__ray_metadata__", None)
    method_meta = getattr(metadata, "method_meta", None)
    mapping = getattr(method_meta, "concurrency_group_for_methods", None)
    if mapping is None:
        raise AssertionError(
            "could not reach `__ray_metadata__.method_meta."
            "concurrency_group_for_methods` on BioEngineProxyActor, so the "
            "group assignments were NOT checked. Treat this as CANTRUN, not as "
            "a pass: Ray may have moved it between versions, in which case "
            "re-point this probe before reading the assertions below."
        )
    return dict(mapping)


def test_the_proxy_actor_widens_reads_but_not_mutators():
    """THE PRODUCT FACT that makes the fixed arm's result attributable.

    Replaces `test_the_proxy_actor_is_still_serialised`, which asserted that no
    widening option was declared anywhere. That was true until this row was
    fixed and is now false by design; keeping it would have meant a suite
    asserting the limitation it had just removed.

    It pins BOTH HALVES, because either alone is a defect:

    1. The reads ARE widened -- otherwise the stall is still there and the
       fixed arm above is passing for some other reason.
    2. The MUTATORS ARE NOT -- `claim_service_registration`'s entire purpose is
       mutual exclusion, and it has no lock of its own; it relies on Ray
       serialising the default group. Moving it into a widened group would make
       two replicas able to claim one application's record concurrently, which
       no arm in this file would otherwise notice.

    AND IT REFUSES AN UNCLASSIFIED PUBLIC METHOD. A method added later is
    neither in the mutator list nor in the read list, so it fails here and the
    author has to say which it is. Without that, the natural way to add a
    mutator -- copy a neighbour, including its `@ray.method` line -- puts it in
    the widened group silently, and this arm would keep passing because it
    never looked at the new name.

    THE DEFAULT GROUP'S WIDTH IS PART OF THE MUTATOR HALF. Keeping the mutators
    in the default group serialises them only while that group is one thread
    wide, and `max_concurrency` in the decorator sets exactly that width.
    Measured on Ray 2.55.1 with an actor shaped like this one: three 0.5 s
    default-group calls took 1.5 s, and 0.5 s once the decorator also declared
    `max_concurrency=8` -- with every group assignment unchanged. The same
    option at the construction site is checked by
    `test_the_construction_site_leaves_the_concurrency_declaration_alone`.

    AND THE ACTOR MUST NOT BECOME ONE RAY RUNS AS ASYNCIO. That is decided by
    Ray, not by this file: `ray.actor` calls
    `ray._private.async_compat.has_async_methods` on the class as it is,
    without unwrapping, and it counts async GENERATORS as well as coroutines.
    So the arm asks that predicate rather than re-deriving it. Measured on Ray
    2.55.1, an asyncio actor undoes BOTH halves:

    - the widened reads are serialised again. Three 0.5 s sync `reads`-group
      calls took 0.5 s on a threaded actor and 1.5 s once the class also had
      one async member -- an async generator in the `reads` group, or an
      `async def` mutator, either one -- while Ray's group map still said
      `reads`. Every assertion above the asyncio one stays green there;
    - an `async def` mutator runs concurrently with itself: three 0.5 s calls
      took 0.5 s, so a coroutine mutator is not mutually exclusive.

    An `async def` written behind `_touch_on_call`'s plain sync wrapper is
    deliberately NOT refused here. Ray sees the sync wrapper, the actor stays
    threaded and serialised, and the method merely hands back an un-awaited
    coroutine -- a defect, but not a concurrency change, and this arm is about
    concurrency.
    """
    import inspect

    from bioengine.cluster.proxy_actor import BioEngineProxyActor

    options = getattr(BioEngineProxyActor, "_default_options", None) or {}
    groups = options.get("concurrency_groups") or {}
    reads_width = groups.get("reads")
    assert reads_width, (
        "the proxy actor no longer declares a `reads` concurrency group "
        f"(concurrency_groups={groups!r}). The reads are serialised onto one "
        "worker thread again, so a stall in one application's status read "
        "costs every other application its status."
    )
    assert int(reads_width) >= 3, (
        f"the `reads` group is only {reads_width} wide, which cannot serve the "
        "three applications the arms in this file use concurrently."
    )

    group_for = _proxy_actor_group_for_methods()

    widened = [m for m in _PROXY_ACTOR_STATUS_PATH_READS if group_for.get(m) != "reads"]
    assert not widened, (
        f"status-path reads NOT in the `reads` group: {widened}. A read left in "
        "the default group still holds the serialised thread, so the stall this "
        "row fixed is back for any caller that reaches it."
    )

    escaped = [m for m in _PROXY_ACTOR_MUTATORS if group_for.get(m) is not None]
    assert not escaped, (
        f"these MUTATORS are no longer in the default group: "
        f"{ {m: group_for[m] for m in escaped} }. Ray serialises the default "
        "group and that serialisation is the only thing making "
        "`claim_service_registration` mutually exclusive -- it holds no lock of "
        "its own for that purpose. Two replicas could now claim one "
        "application's registration record at the same time."
    )

    default_width = options.get("max_concurrency")
    assert default_width in (None, 1), (
        f"the proxy actor's decorator now declares max_concurrency="
        f"{default_width!r}, which widens Ray's DEFAULT group -- the group the "
        "mutators are in. They run concurrently with each other again, so "
        "`claim_service_registration` is no longer mutually exclusive, even "
        "though every group assignment above still looks right."
    )

    metadata = getattr(BioEngineProxyActor, "__ray_metadata__", None)
    cls = getattr(metadata, "modified_class", None)
    assert cls is not None, (
        "cannot reach the proxy actor's underlying class, so the "
        "public-method half of this check did not run -- and a check that "
        "could not run is not a pass"
    )
    public = sorted(
        name
        for name, _fn in inspect.getmembers(cls, inspect.isfunction)
        if not name.startswith("_")
    )
    assert public, "found no public methods on the proxy actor; the probe is wrong"

    classified = set(_PROXY_ACTOR_MUTATORS) | {
        name for name in public if group_for.get(name) == "reads"
    }
    unclassified = [name for name in public if name not in classified]
    assert not unclassified, (
        f"these public proxy-actor methods are classified neither as mutators "
        f"nor as widened reads: {unclassified}. Decide which each one is. If it "
        "mutates state shared across calls, leave it OUT of the `reads` group "
        "and add it to _PROXY_ACTOR_MUTATORS. If it is read-only, give it "
        '`@ray.method(concurrency_group="reads")` so a slow call cannot hold '
        "the thread every other caller needs."
    )

    # ASK RAY, DO NOT RE-DERIVE IT. See the docstring for why: Ray reads the
    # class without unwrapping, and counts async generators, which an
    # `iscoroutinefunction` check does not see.
    try:
        from ray._private.async_compat import has_async_methods
    except Exception as err:  # pragma: no cover - import shape, not behaviour
        raise AssertionError(
            "cannot import Ray's own async predicate "
            f"(ray._private.async_compat.has_async_methods): {err!r}. The "
            "asyncio half of this check did NOT run, so treat this as CANTRUN "
            "and not as a pass. If Ray moved it, find where `ray.actor` decides "
            "whether an actor class is asyncio and assert THAT."
        ) from err
    # The names, by Ray's own rule, so the failure says which members did it.
    # Deliberately NOT unwrapped, because Ray does not unwrap either.
    async_members = [
        name
        for name, fn in inspect.getmembers(cls, inspect.isroutine)
        if not name.startswith("_")
        and (inspect.iscoroutinefunction(fn) or inspect.isasyncgenfunction(fn))
    ]
    blamed = async_members or "no PUBLIC member explains it; look at the private ones"
    assert not has_async_methods(cls), (
        f"Ray now runs the proxy actor as asyncio ({blamed}). Its sync `reads` "
        "methods then share one event-loop thread, so a stalled status read "
        "costs every other application its status again even though the group "
        "map still says `reads`; and an `async def` mutator is no longer "
        "mutually exclusive with itself."
    )
    # And the mirror must agree with Ray. Note WHICH direction this can catch:
    # if Ray WIDENS its rule, the assert above fires and this line is never
    # reached. This one can only fire when `inspect` sees an async member and
    # Ray says the actor is not asyncio -- i.e. when Ray NARROWS its rule, or
    # the two stop meaning the same thing. That is still worth catching,
    # because it is the case where this arm would otherwise go quiet while
    # believing itself covered.
    assert not async_members, (
        f"{async_members} look async to `inspect` while Ray's own predicate "
        "says this actor is not asyncio. One of the two is now wrong: either "
        "Ray stopped counting a shape it used to count, or these members are "
        "reached in a way this probe cannot see. Either way the asyncio half "
        "of this arm is no longer measuring what it claims."
    )


class _SharedActorStandIn(_Manager):
    """The proxy actor's worker thread, as a resource with a declared width.

    WHY THE STALL IS AN EVENT THAT IS NEVER SET, and not a sleep.
    The arm this replaces made the stuck application sleep 3.0 s while the bound
    was lowered to 0.3 s, and then raced every application's coroutine to the
    permit. ``asyncio.Lock`` is FIFO among WAITERS, so a survivor whose task
    happened to reach the lock before the stuck one took it uncontended, found
    no delay, and returned healthy -- and the arm read that scheduling accident
    as the product having improved. Measured on CI: ``['alpha', 'stuck']``, i.e.
    ``omega`` won the lock. Lengthening the sleep does not help, because the
    winner returns in zero time however long the loser would have held it.

    Here the permit is taken and NEVER returned for the duration of the call, so
    there is no duration to race and no fast machine that can get in first.

    WHY SURVIVORS WAIT ON ``_stall_established``, AND WHY THAT IS RECORDED.
    So that "the stall exists before anyone else asks" is established rather
    than hoped for. That await is inside the region the shipped
    ``asyncio.wait_for`` can cancel, so with a width of 1 the survivors are
    cancelled at the bound deterministically. Each survivor that passes the gate
    is appended to ``ordered``, and the arm ASSERTS that list -- because
    deleting the gate is a harness change that would otherwise reproduce the
    "limitation RED, bounded GREEN" pattern and be read as a product fix. With
    the list asserted, that edit fails on the ordering instead, naming itself.

    WHY ``shield``.
    In the real code the queue wait and the work both happen inside Ray, behind
    ``.remote()``, where the caller's ``wait_for`` cannot reach them. Shielding
    reproduces that: cancelling the local await does not release the thread.
    """

    #: Reads the stand-in will run at once. Derived from the SHIPPED actor, so a
    #: fix to the real actor moves this arm. Overridden only by the bounded arm,
    #: which is describing a hypothetical wider actor on purpose.
    concurrency = None  # resolved in __init__, so a product change is seen

    def __init__(self, app_ids: List[str], stuck_id: str = "stuck") -> None:
        super().__init__(app_ids, slow={})
        self._stuck_id = stuck_id
        width = (
            self.concurrency
            if self.concurrency is not None
            else _proxy_actor_read_concurrency()
        )
        self.width = width
        self._permit = asyncio.Semaphore(width)
        #: Set by the stuck read once it OWNS a permit.
        self._stall_established = asyncio.Event()
        #: Never set during the call under test; set by `release()` afterwards.
        self._release = asyncio.Event()
        #: Survivors that reached the permit only AFTER the stall existed.
        self.ordered: List[str] = []

    async def _get_app_status(
        self, application_id: str, **_kwargs: Any
    ) -> Dict[str, Any]:
        self.reads_started.append(application_id)
        if application_id == self._stuck_id:
            async with self._permit:
                self._stall_established.set()
                await asyncio.shield(self._release.wait())
                return _healthy(application_id)
        await self._wait_for_the_stall(application_id)
        async with self._permit:
            return _healthy(application_id)

    async def _wait_for_the_stall(self, application_id: str) -> None:
        """Block until the stuck read owns a permit, and WITNESS that it does.

        The witness is deliberately a separate statement from the wait, and it
        re-checks the event rather than assuming the wait above did its job.
        That looks redundant and is not: deleting the wait is a HARNESS edit
        which leaves the survivors racing the stuck read exactly as the old arm
        did, and the race can still end with all three unavailable -- so the
        limitation arm would pass, or fail, for reasons that have nothing to do
        with the product. Measured: with the witness tied to the read rather
        than to the event, deleting the wait left the arm GREEN and the harness
        edit invisible.

        With the event re-checked here, that edit empties ``ordered`` and the
        arm fails on its ordering assertion, which says in terms that it is a
        harness failure and not a finding about the product.
        """
        await self._stall_established.wait()
        if self._stall_established.is_set():
            self.ordered.append(application_id)

    async def release(self) -> None:
        """Let the shielded read finish, so no task outlives the arm.

        The shielded wait survives the cancellation on purpose -- that is the
        point of the arm -- so without this it would still be pending when the
        loop closes, and a leaked task is noise that makes a real failure in
        this file harder to read.
        """
        self._release.set()
        for _ in range(3):
            await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_a_stall_inside_the_shared_actor_no_longer_costs_the_survivors(bound):
    """THE FIX, asserted at the width the shipped actor actually declares.

    This replaces ``test_a_stall_inside_the_shared_actor_is_not_fixed``, which
    pinned the opposite outcome. That arm was correct for as long as the proxy
    actor ran every method on one worker thread; the actor now declares a
    ``reads`` concurrency group, so a stalled status read no longer holds the
    thread its neighbours need.

    WHAT WOULD HAVE MADE THIS RED, and did: run it against the actor before the
    group was added and the derived width is 1, the survivors queue behind the
    stuck read, and all three come back ``STATUS_UNAVAILABLE``. That is the
    measured before-state, and it is what the deleted arm asserted.

    THE WIDTH IS STILL DERIVED FROM THE SHIPPED ACTOR, never written here, so
    reverting the product reverts this arm. Read the companion arm below before
    believing a red here: if BOTH moved, the stand-in changed and not the
    product.
    """
    limit = bound(0.3)
    m = _SharedActorStandIn(["stuck", "alpha", "omega"])
    overridden = type(m).concurrency is not None
    assert not overridden, (
        "_SharedActorStandIn.concurrency is overridden to "
        f"{type(m).concurrency!r}, so this arm is measuring a HARNESS value and "
        "not the shipped actor. That is a harness failure and says nothing "
        "about the product."
    )
    assert m.width >= 3, (
        "this arm describes the WIDENED actor, and the width derived from the "
        f"shipped actor is {m.width}. Below 3 it cannot serve three "
        "applications concurrently, so the actor has been narrowed again -- "
        "which would make the fix for this row a regression, not a harness "
        "problem."
    )
    started = time.monotonic()
    try:
        out = await m.call()
    finally:
        await m.release()
    elapsed = time.monotonic() - started

    assert sorted(out) == ["alpha", "omega", "stuck"]
    # Asserted FIRST, for the same reason the deleted arm asserted it first: if
    # the survivors never passed the stall gate they raced the stuck read, and
    # nothing below is a statement about the product.
    assert sorted(m.ordered) == ["alpha", "omega"], (
        "the survivors did not go through the stall gate, so they raced the "
        "stuck read instead of queueing behind an established stall. This is a "
        "HARNESS failure, not a finding about the product: do NOT read the "
        f"result below as the fix working. ordered={m.ordered!r}"
    )
    unavailable = [a for a, v in out.items() if v["status"] == "STATUS_UNAVAILABLE"]
    assert unavailable == ["stuck"], (
        "a stall inside the shared actor still costs the OTHER applications "
        "their status, which is the defect this row fixed. Check that the "
        "proxy actor still declares its `reads` concurrency group and that the "
        "status-path reads are still assigned to it -- "
        f"test_the_proxy_actor_widens_reads_but_not_mutators pins both. "
        f"unavailable={unavailable!r}"
    )
    # The survivors kept their REAL entry, not merely a non-unavailable one.
    assert out["alpha"]["status"] == "RUNNING"
    assert out["alpha"]["running_version"] == "1.2.3"
    assert out["omega"]["available_methods"] == ["ping"]
    # The stuck application is still lost at the bound, and that is correct: the
    # group widens the actor, it does not make a hung read return.
    assert elapsed >= limit, f"the call returned before the bound: {elapsed:.3f}s"


@pytest.mark.asyncio
async def test_a_bounded_actor_lets_the_survivors_through(bound):
    """THE OTHER DIRECTION, and the half the arm above never had.

    Same scenario, same stand-in class, same never-released permit for the stuck
    application -- only the actor's width differs, and here it is set WIDE on
    purpose, because this arm is describing the actor the fix would leave behind
    rather than the one that ships.

    This is what makes the pair an oracle. An arm that can only be read one way
    is what let a lock race be reported as the limitation disappearing: whatever
    outcome appeared, there was no second arm whose disagreement would have said
    "the stand-in moved, not the product". It must stay GREEN both before and
    after the limitation is fixed, so a red here is always about the harness.
    """
    limit = bound(0.3)

    class _Bounded(_SharedActorStandIn):
        concurrency = 3  # >= len(app_ids): the stall no longer blocks the rest

    m = _Bounded(["stuck", "alpha", "omega"])
    assert m.width >= 3, "this arm is about the BOUNDED actor"
    started = time.monotonic()
    try:
        out = await m.call()
    finally:
        await m.release()
    elapsed = time.monotonic() - started

    assert sorted(out) == ["alpha", "omega", "stuck"]
    assert sorted(m.ordered) == [
        "alpha",
        "omega",
    ], f"the survivors did not go through the stall gate: {m.ordered!r}"
    unavailable = [a for a, v in out.items() if v["status"] == "STATUS_UNAVAILABLE"]
    assert unavailable == ["stuck"], (
        "with a bounded actor only the stuck application should be lost. If the "
        "survivors are unavailable here, the stand-in is serialising when it was "
        "asked not to -- so a red arm above would mean nothing. "
        f"unavailable={unavailable!r}"
    )
    # The survivors kept their REAL entry, not merely a non-unavailable one: the
    # whole point of the bound is that the rest of the reply is still usable.
    assert out["alpha"]["status"] == "RUNNING"
    assert out["alpha"]["running_version"] == "1.2.3"
    assert out["omega"]["available_methods"] == ["ping"]
    assert elapsed >= limit, f"the call returned before the bound: {elapsed:.3f}s"
