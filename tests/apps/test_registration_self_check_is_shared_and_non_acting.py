"""A post-startup registration self-check that acts ONLY on a confirmed absence.

Two things are under test and they fail differently, so they are separated below.

**ONE DEFINITION OF "GONE".** The worker's proxy and the app each had their own copy of the
"slow vs gone" test, and the copies had already diverged: the app's also matched ``"keyerror"``
anywhere in the exception's type name or message. That is strictly wider, and wider in the
dangerous direction — a ``KeyError`` raised by anything else on the call path read as "the server
says my service is gone" and earned a reconnect under the pinned identity whose collision is the
suspected trigger. Arm 1 is the regression arm for exactly that string, and arm 2 asserts the two
layers now answer identically over a table rather than merely both existing.

**NOTHING ACTS ON THE RESULT.** The rejected alternative was to report a lost registration
through the health check, which hands it to Ray Serve, whose only lever is replica replacement. Measured
on a live Serve: three consecutive health-check failures condemn a replica, a replacement that
comes up healthy and only then goes bad is never charged to the startup budget, and the cycle
therefore does not terminate — a replacement every ~73-103 s at this deployment's settings, with
the app status reading RUNNING in between. So the arms below assert the health check does NOT
raise in any verdict, including the one where recovery itself fails.

WHAT WOULD MAKE THESE ARMS VACUOUS, and is therefore asserted directly:
* a fake whose ``get_service`` never raises would make every "confirmed absence" arm unreachable
  while they all pass — arm 3 asserts the fake can produce all four verdicts;
* a recovery that is never called would satisfy "the health check did not raise" trivially — the
  arms count recovery calls rather than only checking for the absence of an exception.
"""

import asyncio
import importlib.util
import pathlib
import sys
import time
from types import SimpleNamespace

import pytest

from bioengine.utils.registration_verdict import (
    RegistrationVerdict,
    classify_registration_error,
    is_definitive_absence,
    verify_registration,
)

APP_DIR = pathlib.Path(__file__).resolve().parents[2] / "apps" / "omezarr-view"
SERVICE_ID = "omezarr-view"
PINNED = "omezarr-view"

# Hypha's real answer for a service it does not have, measured against the production
# hypha-server image with hypha_rpc 0.21.40: a RemoteException whose message ENDS with a
# repr'd KeyError. The point of keeping the whole shape here is that the narrow substring
# test still matches it, so narrowing lost nothing.
REAL_ABSENCE = (
    'RemoteError: Failed to get service: KeyError: "Service not found: '
    'ws-user/omezarr-view:omezarr-view@*"'
)
# The exception the WIDE copy mis-classified: a KeyError from somewhere else entirely.
UNRELATED_KEYERROR = KeyError("datasets_cache")


def _load_app_class():
    """The @bioengine.app decorator returns a Serve Deployment; the class is behind it."""
    path = APP_DIR / "deployment.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("ozv_selfcheck_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, module.OmeZarrViewApp.func_or_class


class FakeClient:
    """A Hypha client whose get_service can produce ALL FOUR verdicts.

    ``mode`` drives it, and arm 3 asserts each mode produces the verdict it claims — a double
    that cannot express a state makes every arm about that state vacuous while they pass.
    """

    def __init__(self, mode="present", slow_s=0.0):
        self.mode = mode
        self.slow_s = slow_s
        self.config = SimpleNamespace(client_id=PINNED, workspace="ws-test")
        self.asked = []

    async def get_service(self, scoped):
        self.asked.append(scoped)
        if self.mode == "slow":
            await asyncio.sleep(self.slow_s)
            return {"id": scoped}
        if self.mode == "present":
            return {"id": scoped}
        if self.mode == "returns_none":
            return None
        if self.mode == "absent":
            raise Exception(REAL_ABSENCE)
        if self.mode == "unrelated_keyerror":
            raise UNRELATED_KEYERROR
        if self.mode == "transport":
            raise ConnectionError("Connection is closed")
        raise AssertionError(f"unknown mode {self.mode!r}")


class FakeProxyHandle:
    """Records what the app reported, and whether it was fire-and-forget."""

    def __init__(self, explode=False):
        self.reports = []
        self.explode = explode

    class _Method:
        def __init__(self, outer):
            self.outer = outer

        def remote(self, **kwargs):
            if self.outer.explode:
                raise RuntimeError("actor unreachable")
            self.outer.reports.append(kwargs)

    @property
    def report_app_self_registration(self):
        return self._Method(self)


async def _drive(cls, app, passes=1):
    """Run `passes` health checks, letting a started recovery task finish between them.

    The recovery is a TASK the health check does not await, so its outcome is folded in by the
    NEXT pass. An arm that ran one pass and asserted the repair had landed would be asserting
    against a task that is still running.
    """
    out = None
    for _ in range(passes):
        out = await cls._health(app)
        task = getattr(app, "_recovery_task", None)
        if task is not None:
            try:
                await task
            except Exception:
                pass
    return out


def _instance(module, cls, client, handle=None, recover=None):
    """A part-built app instance: the self-check must not need a real __init__."""
    app = cls.__new__(cls)
    app.hypha_client = client
    app._asgi = object()  # startup finished
    app.service_url = "https://example.invalid/ws/apps/omezarr-view:omezarr-view"
    app._next_verify_at = 0.0
    app._next_recovery_at = 0.0
    app._consecutive_recoveries = 0
    app._repairs_total = 0
    app._repair_times = []
    app._last_absence_at = None
    app._recovery_task = None
    app._recovery_started_at = None
    app._recovery_stuck = False
    app._unanswered_streak = 0
    app._recovery_outcome = None
    app._recovery_finished = False
    app._last_verdict = None
    app._last_verified_at = None
    app._verify_note = None
    if handle is not None:
        app._bioengine_proxy_handle = handle
    calls = []
    if recover is None:

        async def recover(_url):
            calls.append(_url)

    else:
        original = recover

        async def recover(_url):
            calls.append(_url)
            await original(_url)

    app._register_and_confirm = recover
    # The recovery opens a FRESH client first, so the rig has to stand in for that too -- and
    # COUNT it, because "a new connection was opened" is the thing a recovery actually means. An
    # arm that counts calls to `_register_and_confirm` instead counts the intention, not the act.
    opens: list = []

    async def _open():
        opens.append(1)

    app._open_client = _open
    app.opened = opens

    # GUARD AGAINST RIG DRIFT. This helper hand-lists the instance state, so the app gaining a
    # field makes every arm here fail with an AttributeError that looks like a subject failure --
    # it has happened twice. Parse the methods under test and assert every `self._x` they read is
    # actually set, so the failure names the missing field instead.
    import ast as _ast
    import inspect as _inspect

    missing = set()
    for meth in (
        cls._verify_and_recover,
        cls._report_self_registration,
        cls._harvest_recovery,
    ):
        tree = _ast.parse(_inspect.getsource(meth).lstrip())
        for node in _ast.walk(tree):
            if (
                isinstance(node, _ast.Attribute)
                and isinstance(node.value, _ast.Name)
                and node.value.id == "self"
                and node.attr.startswith("_")
                and not hasattr(app, node.attr)
            ):
                missing.add(node.attr)
    assert not missing, (
        f"the test rig does not set instance state the code reads: {sorted(missing)}. Add it to "
        f"_instance rather than letting every arm fail with an AttributeError."
    )
    return app, calls


# ---------------------------------------------------------------------------- arm 1
def test_an_unrelated_keyerror_is_NOT_read_as_the_server_saying_the_service_is_gone():
    """THE REGRESSION ARM for the divergence this change removes.

    The app's old copy matched ``"keyerror"`` in ``f"{type(exc).__name__}: {exc}".lower()``, so a
    bare ``KeyError`` from anywhere on the call path classified as a definitive absence and earned
    a reconnect under the pinned client id. The control is the SAME test against Hypha's real
    answer, which must still classify as absent — without it, a definition that simply returns
    False for everything would pass this arm.
    """
    assert is_definitive_absence(UNRELATED_KEYERROR) is False
    assert classify_registration_error(UNRELATED_KEYERROR) is (
        RegistrationVerdict.UNREACHABLE
    )
    # CONTROL: the real answer is still recognised, so the narrowing lost nothing.
    assert is_definitive_absence(Exception(REAL_ABSENCE)) is True
    assert classify_registration_error(Exception(REAL_ABSENCE)) is (
        RegistrationVerdict.ABSENT
    )
    # And the old wide rule really would have differed, which is what makes this arm about a
    # change in behaviour rather than a restatement of the new code.
    old_wide = (
        "service not found"
        in f"{type(UNRELATED_KEYERROR).__name__}: {UNRELATED_KEYERROR}".lower()
        or "keyerror"
        in f"{type(UNRELATED_KEYERROR).__name__}: {UNRELATED_KEYERROR}".lower()
    )
    assert (
        old_wide is True
    ), "the arm would not discriminate if the old rule also said False"


# ---------------------------------------------------------------------------- arm 2
def test_both_layers_now_answer_the_same_question_identically():
    """Not "both exist" — the same verdict on every row of a table.

    A test that only checked the app delegates would pass if the proxy kept its own copy, which
    is the state this change exists to end.
    """
    from bioengine.apps.proxy_deployment import ProxyDeployment as _ProxyDeployment

    # @deployment wraps the class too, exactly as @bioengine.app does on the app side.
    ProxyDeployment = getattr(_ProxyDeployment, "func_or_class", _ProxyDeployment)
    assert hasattr(
        ProxyDeployment, "_is_definitive_absence"
    ), "the proxy's name for the shared test moved; this arm would silently stop comparing"

    module, cls = _load_app_class()
    cases = [
        Exception(REAL_ABSENCE),
        UNRELATED_KEYERROR,
        ConnectionError("Connection is closed"),
        asyncio.TimeoutError(),
        Exception("Service not found: anything"),
        Exception("permission denied"),
    ]
    for exc in cases:
        assert ProxyDeployment._is_definitive_absence(exc) == cls._reads_as_absent(
            exc
        ), f"layers disagree about {exc!r}"
    # The table has to contain at least one True and one False, or agreement is trivial.
    verdicts = {ProxyDeployment._is_definitive_absence(e) for e in cases}
    assert verdicts == {True, False}


# ---------------------------------------------------------------------------- arm 3
@pytest.mark.asyncio
async def test_the_fake_can_produce_all_four_verdicts():
    """CONTROL OVER THE DOUBLE. Every later arm is about one verdict; if the fake cannot
    produce it, that arm is vacuous and still green."""
    seen = {}
    for mode, want in (
        ("present", RegistrationVerdict.PRESENT),
        ("absent", RegistrationVerdict.ABSENT),
        ("returns_none", RegistrationVerdict.ABSENT),
        ("transport", RegistrationVerdict.UNREACHABLE),
    ):
        client = FakeClient(mode=mode)
        verdict, _, _ = await verify_registration(
            lambda: client.get_service(f"{PINNED}:{SERVICE_ID}"), timeout=1.0
        )
        seen[mode] = verdict
        assert verdict is want, f"{mode} gave {verdict}"
    # and the timeout, which needs the bound to actually bite
    client = FakeClient(mode="slow", slow_s=0.5)
    verdict, exc, _ = await verify_registration(
        lambda: client.get_service(f"{PINNED}:{SERVICE_ID}"), timeout=0.05
    )
    assert verdict is RegistrationVerdict.UNANSWERED
    assert isinstance(exc, asyncio.TimeoutError)
    assert len(set(seen.values())) == 3  # present, absent, unreachable


# ---------------------------------------------------------------------------- arm 4
@pytest.mark.asyncio
async def test_a_confirmed_absence_RECOVERS_in_place_and_reports():
    module, cls = _load_app_class()
    handle = FakeProxyHandle()
    app, calls = _instance(module, cls, FakeClient(mode="absent"), handle)

    # TWO passes: the recovery is a task the health check does not await, so the first pass
    # STARTS it and the second folds in its outcome. An arm that ran one pass and asserted the
    # budget was cleared would be asserting against a task that is still running.
    out = await _drive(cls, app, passes=2)

    assert calls == [app.service_url], "a confirmed absence must run the recovery"
    assert app._consecutive_recoveries == 0, "a successful recovery clears the budget"
    assert out["status"] == "ok", "the health check must NOT fail on this path"
    assert (
        handle.reports
    ), "the non-acting signal is the only report, so it must be sent"
    assert handle.reports[-1]["verdict"] == RegistrationVerdict.PRESENT.value


# ---------------------------------------------------------------------------- arm 5
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["transport", "slow"])
async def test_no_answer_is_NOT_an_absence_so_nothing_is_reconnected(mode):
    """The inversion that turned a slow server into a 22-minute outage, as an arm."""
    module, cls = _load_app_class()
    handle = FakeProxyHandle()
    client = FakeClient(mode=mode, slow_s=10.0)
    app, calls = _instance(module, cls, client, handle)
    # make the bound bite without waiting 10 s
    module._VERIFY_TIMEOUT_S = 0.05

    out = await cls._health(app)

    assert calls == [], "a verdict that is not a confirmed absence must not reconnect"
    assert app._consecutive_recoveries == 0
    assert out["status"] == "ok"
    assert handle.reports[-1]["verdict"] in (
        RegistrationVerdict.UNANSWERED.value,
        RegistrationVerdict.UNREACHABLE.value,
    )
    assert handle.reports[-1]["giving_up"] is False


# ---------------------------------------------------------------------------- arm 6
@pytest.mark.asyncio
async def test_recovery_is_CAPPED_so_a_reconnect_loop_cannot_replace_a_restart_loop():
    """The cap is the whole reason (c) is better than (a); without it the remedy is the defect."""
    module, cls = _load_app_class()
    handle = FakeProxyHandle()

    async def failing_recover(_url):
        raise RuntimeError("the server still will not keep it")

    app, calls = _instance(
        module, cls, FakeClient(mode="absent"), handle, recover=failing_recover
    )

    cap = module._RECOVERY_ATTEMPT_CAP
    for _ in range(cap + 4):
        # force both clocks so the test measures the CAP and not the backoff
        app._next_verify_at = 0.0
        app._next_recovery_at = 0.0
        out = await _drive(cls, app)
        assert out["status"] == "ok", "the health check must never raise, even here"

    assert len(calls) == cap, f"expected exactly {cap} attempts, got {len(calls)}"
    assert app._consecutive_recoveries == cap
    assert handle.reports[-1]["giving_up"] is True
    assert handle.reports[-1]["verdict"] == RegistrationVerdict.ABSENT.value


# ---------------------------------------------------------------------------- arm 7
@pytest.mark.asyncio
async def test_recovery_BACKS_OFF_so_a_refusing_server_costs_one_attempt_per_window():
    module, cls = _load_app_class()
    handle = FakeProxyHandle()

    async def failing_recover(_url):
        raise RuntimeError("nope")

    app, calls = _instance(
        module, cls, FakeClient(mode="absent"), handle, recover=failing_recover
    )
    # Only the VERIFY clock is released each round; the recovery clock is left alone, which is
    # what the backoff is. If backoff were missing, every round would recover.
    for _ in range(5):
        app._next_verify_at = 0.0
        await _drive(cls, app)

    assert (
        len(calls) == 1
    ), f"backoff should allow one attempt per window, got {len(calls)}"
    assert app._next_recovery_at > 0.0


# ---------------------------------------------------------------------------- arm 8
@pytest.mark.asyncio
async def test_the_verify_interval_is_a_floor_not_every_health_check():
    module, cls = _load_app_class()
    client = FakeClient(mode="present")
    app, _ = _instance(module, cls, client, FakeProxyHandle())

    await cls._health(app)
    await cls._health(app)
    await cls._health(app)

    assert len(client.asked) == 1, (
        "the first check asks immediately and the rest are inside the interval, so the server "
        f"should have been asked once; it was asked {len(client.asked)} times"
    )
    assert app._next_verify_at > 0.0


# ---------------------------------------------------------------------------- arm 9
@pytest.mark.asyncio
async def test_a_replica_that_has_not_finished_STARTING_is_not_self_checked():
    """`_asgi is None` means startup has not registered anything yet; asking then would report a
    confirmed absence for a service that was never meant to exist."""
    module, cls = _load_app_class()
    client = FakeClient(mode="absent")
    app, calls = _instance(module, cls, client, FakeProxyHandle())
    app._asgi = None

    out = await cls._health(app)

    assert out == {"status": "starting"}
    assert client.asked == [], "no server read before startup has registered"
    assert calls == []


# ---------------------------------------------------------------------------- arm 10
@pytest.mark.asyncio
async def test_an_unreportable_signal_does_not_break_the_replica_or_the_recovery():
    """The report is fire-and-forget: telemetry is not the job."""
    module, cls = _load_app_class()
    handle = FakeProxyHandle(explode=True)
    app, calls = _instance(module, cls, FakeClient(mode="absent"), handle)

    out = await _drive(cls, app, passes=2)

    assert out["status"] == "ok"
    assert calls == [app.service_url], "the recovery still ran"
    assert handle.reports == []


# ---------------------------------------------------------------------------- arm 11
@pytest.mark.asyncio
async def test_an_app_with_no_proxy_handle_still_self_checks():
    """A single-machine worker, or a framework version without the handle, must not break the
    check — only its reporting."""
    module, cls = _load_app_class()
    app, calls = _instance(module, cls, FakeClient(mode="absent"), handle=None)
    assert not hasattr(app, "_bioengine_proxy_handle")

    out = await _drive(cls, app, passes=2)

    assert out["status"] == "ok"
    assert calls == [app.service_url]


# ---------------------------------------------------------------------------- arm 12
@pytest.mark.asyncio
async def test_cancellation_is_not_a_verdict():
    """A shutdown must propagate, not be classified as "the server did not answer"."""

    async def cancelled():
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await verify_registration(cancelled, timeout=1.0)


# ---------------------------------------------------------------------------- arm 13
@pytest.mark.asyncio
async def test_a_loss_REPAIRED_BETWEEN_PASSES_is_still_visible_in_the_signal():
    """A repair that works must not read like an app that never lost anything.

    The repair is a task the health check does not await, so its success lands on the NEXT pass --
    and the success path resets the verdict to PRESENT and clears the consecutive counter, so the
    record at that point looks exactly like an app that never lost a thing.

    Measured against a real server before this arm existed: a confirmed absence repaired within the
    same `_health` call reported `verdict: present, recoveries: 0`, because the success path resets
    the consecutive counter and the verdict. The only trace was a log line. A registration flapping
    once a minute and self-healing would have been invisible to the one signal this design has, and
    `giving_up` only flips at the cap, so nothing would ever surface it.

    Two things make it visible, and this arm requires BOTH: the absence is reported BEFORE the
    repair is attempted, and a monotonic repair count survives the reset.
    """
    module, cls = _load_app_class()
    handle = FakeProxyHandle()
    app, calls = _instance(module, cls, FakeClient(mode="absent"), handle)

    out = await _drive(cls, app, passes=2)

    assert calls, "premise: the recovery must have run for this arm to mean anything"
    assert out["status"] == "ok"
    verdicts = [r["verdict"] for r in handle.reports]
    assert RegistrationVerdict.ABSENT.value in verdicts, (
        "the ABSENCE itself was never reported, so a loss repaired in the same pass leaves no "
        f"trace in the signal; reports were {verdicts}"
    )
    assert handle.reports[-1]["verdict"] == RegistrationVerdict.PRESENT.value
    assert handle.reports[-1]["repairs_total"] == 1, (
        "the monotonic repair count did not survive the success-path reset, so a flapping "
        "registration would read as healthy"
    )
    assert handle.reports[-1]["recoveries"] == 0, (
        "the CONSECUTIVE counter should still be cleared by a success -- the two counters mean "
        "different things and this arm must not conflate them"
    )


# ---------------------------------------------------------------------------- arm 14
@pytest.mark.asyncio
async def test_the_reported_note_is_BOUNDED_and_one_line():
    """The record goes into worker app status, which a dashboard polls for every app.

    Measured against a real server: the absence answer is a `RemoteException` whose message embeds
    the server's full traceback TWICE — about 2.5 kB for a single event, newlines and all. An
    unbounded note makes the status payload grow with the length of somebody else's stack trace.
    """
    module, cls = _load_app_class()
    handle = FakeProxyHandle()
    # a server answer shaped like the real one: the marker, then a long embedded traceback
    huge = Exception(
        "RemoteError:Traceback (most recent call last):\n"
        + '  File "x.py", line 1, in f\n    raise KeyError\n' * 60
        + "KeyError: 'Service not found: ws/p:omezarr-view@*'"
    )

    class HugeClient(FakeClient):
        async def get_service(self, scoped):
            self.asked.append(scoped)
            raise huge

    app, calls = _instance(module, cls, HugeClient(mode="absent"), handle)
    await cls._health(app)

    notes = [r["note"] for r in handle.reports if r["note"]]
    assert notes, "premise: the absence must have been reported with a note"
    for note in notes:
        assert len(note) <= module._NOTE_MAX_CHARS, f"note is {len(note)} chars"
        assert "\n" not in note, "a note with newlines is a traceback in a status field"
    # and the bound must actually have bitten, or this arm proves nothing
    assert (
        len(str(huge)) > module._NOTE_MAX_CHARS * 3
    ), "the fixture is not long enough for the truncation to be exercised"
    # the part that identifies the failure survives
    assert notes[0].startswith("Exception:")


# ---------------------------------------------------------------------------- arm 15
@pytest.mark.asyncio
async def test_a_FLAPPING_loss_is_capped_too_not_just_a_failing_repair():
    """Reap after EVERY successful repair, which the consecutive counter cannot see.

    `_consecutive_recoveries` is cleared by a success, so a registration reaped again after each
    repair never reaches `_RECOVERY_ATTEMPT_CAP`. Measured against the previous code: 20 reaped
    checks gave 20 reconnects under the pinned id, every attempt labelled "1/3", counter ending at
    0 — an endless reconnect loop at about one a minute, under the identity whose collision is the
    suspected trigger. The earlier cap arm could not see it, because its recovery always FAILED.
    """
    module, cls = _load_app_class()
    handle = FakeProxyHandle()

    async def repair_that_works(_url):
        pass  # the repair succeeds every time; the server loses it again anyway

    app, calls = _instance(
        module, cls, FakeClient(mode="absent"), handle, recover=repair_that_works
    )

    for _ in range(20):
        app._next_verify_at = 0.0
        app._next_recovery_at = 0.0
        out = await _drive(cls, app)
        assert out["status"] == "ok", "the health check must never raise, even here"

    assert len(calls) == module._REPAIR_FLAP_CAP, (
        f"a flapping loss must stop at {module._REPAIR_FLAP_CAP} repairs; it ran {len(calls)} "
        "times, which is the endless reconnect loop"
    )
    assert handle.reports[-1]["giving_up"] is True
    assert handle.reports[-1]["repairs_total"] == module._REPAIR_FLAP_CAP
    # A RATE LIMIT, NOT A LATCH: pruning the window lets repairs resume. Without this the cap
    # could be a permanent give-up and the arm above would not notice.
    app._repair_times = []
    app._next_verify_at = 0.0
    app._next_recovery_at = 0.0
    await _drive(cls, app)
    assert len(calls) == module._REPAIR_FLAP_CAP + 1, (
        "once the window has emptied the app must repair again; a cap that never lifts would "
        "leave the surface 404 until a human intervened"
    )


# ---------------------------------------------------------------------------- arm 16
@pytest.mark.asyncio
async def test_the_health_check_stays_INSIDE_its_own_timeout_against_a_slow_server():
    """The recovery runs inside the health check, so it must be bounded.

    Measured against the previous code with every Hypha call taking L seconds and the register
    never sticking: L=2 gave `_health` 24.0 s and L=3 gave 34.0 s, over this deployment's
    `health_check_timeout_s=30`. A slow Hypha therefore made the self-check itself fail a Serve
    health check — which hands the condition to Serve, the rejected alternative, arriving through
    the timeout instead of through a raise.
    """
    module, cls = _load_app_class()
    handle = FakeProxyHandle()
    slow = 3.0

    async def slow_repair(_url):
        await asyncio.sleep(slow * 20)  # far beyond any budget

    app, calls = _instance(
        module, cls, FakeClient(mode="absent"), handle, recover=slow_repair
    )

    t0 = asyncio.get_running_loop().time()
    out = await cls._health(app)
    elapsed = asyncio.get_running_loop().time() - t0

    assert out["status"] == "ok", "the health check must not raise"
    # The TASK is the evidence the recovery was started, not `calls`: the pass returns before the
    # scheduled coroutine has had a chance to run its first line, so asserting `calls` here reads
    # as "no recovery" when in fact one is queued. This ordering is deliberate.
    assert app._recovery_task is not None, "no recovery was started at all"
    await asyncio.sleep(0)  # one loop tick, so the queued recovery actually enters
    assert calls, "premise: the recovery must have been attempted"
    # The pass does not await the recovery at all now, so the only thing it can spend is the
    # verify's own bound. That is STRICTER than the earlier verify-plus-recovery budget.
    budget = module._VERIFY_TIMEOUT_S
    assert (
        elapsed < budget + 1.0
    ), f"_health took {elapsed:.1f}s, verify bound {budget:.0f}s"
    assert (
        budget < 30.0 * 0.6
    ), f"the per-pass cost {budget:.0f}s is not comfortably inside health_check_timeout_s=30"
    # AND the recovery must still be RUNNING after the pass returned. That is the direct evidence
    # it was neither awaited nor cancelled -- and a cancel mid-reconnect is what left the replica
    # holding a disconnected client, losing the RPC surface as well as the HTTP one.
    assert (
        app._recovery_task is not None and not app._recovery_task.done()
    ), "the recovery was awaited or cancelled on the way out of the health check"
    app._recovery_task.cancel()  # the arm's own cleanup, not the code's behaviour


# ---------------------------------------------------------------------------- arm 17
def test_the_prefixed_note_is_capped_INCLUDING_its_prefix():
    """The cap was applied to the body and the prefix added after, giving 317 against a 300 cap."""
    module, _ = _load_app_class()
    body = "x" * 1000
    out = module._prefixed_note("recovery failed: ", body)
    assert len(out) <= module._NOTE_MAX_CHARS, len(out)
    assert out.startswith("recovery failed: ")
    # the bound must actually bite, or the arm proves nothing
    assert len("recovery failed: " + body) > module._NOTE_MAX_CHARS


# ---------------------------------------------------------------------------- arm 18
@pytest.mark.asyncio
async def test_the_absence_SURVIVES_the_last_write_wins_sink():
    """The early absence report is overwritten by the PRESENT report of the same pass.

    The sink is last-write-wins, so reporting the absence first adds no DURABLE record on its own —
    which is more than the commit that introduced it claimed. `last_absence_at` is what survives.
    """
    module, cls = _load_app_class()
    handle = FakeProxyHandle()
    app, _ = _instance(module, cls, FakeClient(mode="absent"), handle)

    await _drive(cls, app, passes=2)

    final = handle.reports[-1]
    assert (
        final["verdict"] == RegistrationVerdict.PRESENT.value
    ), "premise: the repair succeeded, so the LAST report says present"
    assert final[
        "last_absence_at"
    ], "the durable record shows a healthy app with no sign the loss happened"


# ---------------------------------------------------------------------------- arm 19
def test_the_reported_replica_id_is_not_a_field_that_is_always_None():
    """It read `BIOENGINE_REPLICA_ID`, which nothing in the framework sets."""
    module, _ = _load_app_class()
    import pathlib as _p

    src = _p.Path(module.__file__).read_text()
    # The READ, not the name. A bare substring also matches the comment explaining why the
    # variable is no longer read, so it would fail against a file that is correct.
    assert (
        'os.environ.get("BIOENGINE_REPLICA_ID")' not in src
    ), "the report still reads an environment variable nothing sets, so the field is always None"
    # outside a replica the honest answer is None, and it must not raise
    assert module._replica_id() is None


# ---------------------------------------------------------------------------- arm 21
@pytest.mark.asyncio
async def test_a_failed_recovery_never_logs_TASK_EXCEPTION_NEVER_RETRIEVED():
    """An unharvested task exception is logged by asyncio WITH A TRACEBACK.

    Measured: a finished-and-failed task whose `.exception()` nobody calls makes asyncio log
    "Task exception was never retrieved" and the whole traceback. In a replica log that reads
    exactly like a crash, and it fires in the bad case — a failed recovery outstanding when the
    replica goes away before the next health check. A done-callback that retrieves at completion
    removes it; measured both ways.
    """
    import gc
    import io
    import logging

    module, cls = _load_app_class()
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    aio_log = logging.getLogger("asyncio")
    saved = aio_log.handlers[:]
    aio_log.handlers = [handler]
    aio_log.setLevel(logging.DEBUG)
    try:

        async def failing(_url):
            raise RuntimeError("the recovery failed")

        app, calls = _instance(
            module, cls, FakeClient(mode="absent"), FakeProxyHandle(), recover=failing
        )
        await cls._health(app)  # starts the task
        task = app._recovery_task
        assert task is not None, "premise: a recovery must have been started"
        await asyncio.sleep(0.05)  # it finishes and FAILS; no harvest happens
        app._recovery_task = None  # the replica goes away before the next pass
        del task
        gc.collect()
        await asyncio.sleep(0.05)
        gc.collect()
    finally:
        aio_log.handlers = saved

    out = buf.getvalue()
    assert "never retrieved" not in out, (
        "asyncio logged an un-retrieved task exception, which in a replica log reads as a crash:\n"
        + out[:400]
    )


# ---------------------------------------------------------------------------- arm 22
@pytest.mark.asyncio
async def test_the_stuck_watchdog_is_REACHABLE_and_does_not_cancel():
    """A watchdog that can never fire is decoration; one that cancels causes the defect above."""
    module, cls = _load_app_class()
    handle = FakeProxyHandle()
    started = asyncio.Event()

    async def hangs(_url):
        started.set()
        await asyncio.sleep(3600)

    app, calls = _instance(
        module, cls, FakeClient(mode="absent"), handle, recover=hangs
    )
    await cls._health(app)
    await started.wait()
    task = app._recovery_task
    assert task is not None and not task.done()

    # Walk the clock past the watchdog without waiting for it in real time.
    app._recovery_started_at -= module._RECOVERY_STUCK_AFTER_S + 1
    app._next_verify_at = 0.0
    out = await cls._health(app)

    assert out["status"] == "ok", "the watchdog must not fail the health check"
    assert app._recovery_stuck is True, "the watchdog never fired, so it is decoration"
    assert not task.done(), (
        "the watchdog CANCELLED the recovery; a cancel mid-reconnect is what left the replica "
        "holding a disconnected client"
    )
    assert len(calls) == 1, "a second recovery must not start while one is in flight"
    note = handle.reports[-1]["note"] or ""
    assert "stuck" in note, f"the stuck state is not in the signal: {note!r}"
    task.cancel()  # the arm's own cleanup


# ---------------------------------------------------------------------------- arm 23
@pytest.mark.asyncio
async def test_a_PERSISTENT_no_answer_eventually_earns_a_reconnect():
    """ "Act on a confirmed absence only" is necessary and NOT sufficient.

    Reproduced by the production mechanism: when a replacement connects under the pinned id while
    the incumbent cannot answer a ping, the server reaps the incumbent — an outside reader then
    gets a clean "Service not found", but from INSIDE the reaped replica every question TIMES OUT.
    `get_service` and `get_service_info`, bare and workspace-qualified, all of them. So UNANSWERED
    is what the reaped replica actually sees, and a design that acts on ABSENT alone does nothing
    in the one state it exists for.

    One timeout must still earn nothing — that inversion caused the original outage — so this is
    deliberately a STREAK, and both halves are asserted.
    """
    module, cls = _load_app_class()
    handle = FakeProxyHandle()
    client = FakeClient(mode="slow", slow_s=10.0)
    app, calls = _instance(module, cls, client, handle)
    module._VERIFY_TIMEOUT_S = 0.05  # make the bound bite without waiting

    cap = module._UNANSWERED_BEFORE_RECONNECT
    for i in range(cap - 1):
        app._next_verify_at = 0.0
        await _drive(cls, app)
        assert calls == [], (
            f"a no-answer streak of {i + 1} must NOT reconnect; one timeout says nothing about "
            "the registration and tearing it down on that is the original inversion"
        )

    app._next_verify_at = 0.0
    app._next_recovery_at = 0.0
    out = await _drive(cls, app, passes=2)

    assert out["status"] == "ok", "the health check must not raise"
    assert len(calls) == 1, (
        f"after {cap} unanswerable checks the replica must reconnect, or a reaped client waits for "
        f"a confirmed absence it can never receive; calls={len(calls)}"
    )
    assert (
        app._unanswered_streak == 0
    ), "the streak must reset once it has been acted on"


# ---------------------------------------------------------------------------- arm 24
@pytest.mark.asyncio
async def test_any_ANSWER_resets_the_no_answer_streak():
    """Otherwise "consecutive" is a lie: five slow checks spread over an hour, each with healthy
    checks between them, would add up to a reconnect that nothing justified."""
    module, cls = _load_app_class()
    handle = FakeProxyHandle()
    client = FakeClient(mode="slow", slow_s=10.0)
    app, calls = _instance(module, cls, client, handle)
    module._VERIFY_TIMEOUT_S = 0.05

    for _ in range(module._UNANSWERED_BEFORE_RECONNECT - 1):
        app._next_verify_at = 0.0
        await _drive(cls, app)
    assert app._unanswered_streak == module._UNANSWERED_BEFORE_RECONNECT - 1

    client.mode = "present"  # one healthy answer
    app._next_verify_at = 0.0
    await _drive(cls, app)
    assert app._unanswered_streak == 0, "an answer did not reset the streak"

    client.mode = "slow"
    app._next_verify_at = 0.0
    await _drive(cls, app)
    assert (
        calls == []
    ), "the streak restarted from zero, so one more timeout must do nothing"


# ---------------------------------------------------------------------------- arm 25
@pytest.mark.asyncio
async def test_only_ONE_recovery_runs_at_a_time_under_the_pinned_id():
    """The one-at-a-time guard had NO arm, and losing it is silent.

    Measured by the reviewer at the head before this one: replacing the guard with `if False:`
    leaves all twenty of these arms green, while a register slower than the gap between checks goes
    from 1 reconnect to 2. A second reconnect under the pinned identity is the churn this whole
    check exists to avoid — and the collision it causes is the suspected trigger of the original
    outage — so the guard being lost must not be invisible.

    Both clocks are forced on the second pass, so nothing but the guard can stop it.
    """
    module, cls = _load_app_class()
    handle = FakeProxyHandle()
    gate = asyncio.Event()

    async def slow_repair(_url):
        await gate.wait()  # still in flight until the arm says otherwise

    app, calls = _instance(
        module, cls, FakeClient(mode="absent"), handle, recover=slow_repair
    )

    await cls._health(app)  # pass 1: starts the recovery
    await asyncio.sleep(0)  # let it enter
    assert (
        len(calls) == 1
    ), f"premise: one recovery should have started, got {len(calls)}"
    assert app._recovery_task is not None and not app._recovery_task.done()

    app._next_verify_at = 0.0  # force BOTH clocks, so only the guard can hold it
    app._next_recovery_at = 0.0
    out = await cls._health(app)
    await asyncio.sleep(0)

    assert out["status"] == "ok"
    assert len(calls) == 1, (
        f"a SECOND recovery started while one was in flight ({len(calls)} total). That is a second "
        "reconnect under the pinned client id, which is the collision this check exists to avoid."
    )
    gate.set()
    await app._recovery_task


# ---------------------------------------------------------------------------- arm 26
def test_the_DOCUMENTED_detection_bounds_match_the_constants():
    """A bound in a comment rots the moment a constant moves, and nothing notices.

    Two bounds, because the two routes to the same fault are detected differently: a confirmed
    absence is seen on the first check after the interval, while a REAPED client -- which cannot
    answer any question, the route the production mechanism takes -- needs a whole unanswered
    streak. Stating only the fast one understates the real exposure fourfold, which an earlier
    version of this file did.
    """
    module, _ = _load_app_class()
    import pathlib as _p

    src = _p.Path(module.__file__).read_text()
    period = 30.0  # the app's own health_check_period_s, asserted below

    absence_bound = module._VERIFY_INTERVAL_S + period
    reaped_bound = (
        module._UNANSWERED_BEFORE_RECONNECT * module._VERIFY_INTERVAL_S + period
    )
    assert (
        f"health_check_period_s={period:g}" in src
        or "health_check_period_s=30.0" in src
    ), "the arm's assumed health check period is not the one the deployment declares"
    assert (
        f"{absence_bound:.0f} s" in src or f"<= {absence_bound:.0f} s" in src
    ), f"the absence bound of {absence_bound:.0f}s is not stated in the file"
    assert f"{reaped_bound:.0f} s" in src, (
        f"the reaped-client bound of {reaped_bound:.0f}s is not stated in the file; a comment that "
        "states only the fast route understates the exposure fourfold"
    )
    # and the two must not be equal, or one of them is wrong
    assert reaped_bound > absence_bound


# ---------------------------------------------------------------------------- arm 27
@pytest.mark.asyncio
async def test_the_escalation_OPENS_A_NEW_CONNECTION_not_merely_calls_the_recovery():
    """The escalation was INERT and its arm was green, because the arm counted the wrong thing.

    `_register_and_confirm` reconnects only when its OWN read-back reads a definitive absence —
    right at startup, useless in the reaped state, where every read from inside the replica times
    out. So the read-back came back "could not tell", the retries went to the same dead client, and
    the method raised with `connects=0`. The previous arm asserted "the replica must reconnect" from
    a count of calls to a MOCKED `_register_and_confirm`, and a call to the recovery is not a
    reconnect.

    This arm counts the ACT: a new connection opened. Nothing else is evidence of a recovery.
    """
    module, cls = _load_app_class()
    handle = FakeProxyHandle()
    client = FakeClient(
        mode="slow", slow_s=10.0
    )  # every read times out: the reaped shape
    app, calls = _instance(module, cls, client, handle)
    module._VERIFY_TIMEOUT_S = 0.05

    for _ in range(module._UNANSWERED_BEFORE_RECONNECT):
        app._next_verify_at = 0.0
        app._next_recovery_at = 0.0
        await _drive(cls, app)

    assert app.opened, (
        "the escalation never opened a new connection, so it cannot have recovered anything — "
        "which is the state it was added for"
    )
    assert len(app.opened) == 1, (
        f"exactly one reconnect per streak, got {len(app.opened)}; more than one is the churn the "
        "guard and the caps exist to prevent"
    )


# ---------------------------------------------------------------------------- arm 28
@pytest.mark.asyncio
async def test_a_CONFIRMED_ABSENCE_also_opens_a_new_connection():
    """The same act on the other route, so the two cannot drift apart.

    A confirmed absence under our own pinned client id means the client entry is the suspect, so
    the recovery starts with a fresh connection there too rather than leaving it to a read-back.
    """
    module, cls = _load_app_class()
    handle = FakeProxyHandle()
    app, calls = _instance(module, cls, FakeClient(mode="absent"), handle)

    await _drive(cls, app, passes=2)

    assert (
        len(app.opened) == 1
    ), f"a confirmed absence must also open a fresh connection; opened={len(app.opened)}"
    assert (
        calls
    ), "premise: the register-and-confirm step must still run after the reconnect"


# ---------------------------------------------------------------------------- arm 29
@pytest.mark.asyncio
async def test_the_REAL_register_and_confirm_opens_exactly_one_connection_when_it_works():
    """Arm 28 measures the RIG'S STUB, and I put that in the brief myself. This measures the code.

    `_register_and_confirm` has its own `_open_client()` call on its retry path, so now that the
    recovery opens one up front the two could add up to a redundant second reconnect under the
    pinned id — which is the churn everything here exists to avoid. Arm 28 cannot see it, because
    the recovery it drives is a stub.

    Two properties, and the second is what stops this arm being the next vacuous one:
      * the happy case opens EXACTLY one — no redundant reconnect;
      * the retry case is BOUNDED by one plus the register attempts, not unbounded.
    """
    module, cls = _load_app_class()

    class _CountingClient(FakeClient):
        """Reads absent until the service is registered, then present."""

        def __init__(self, absent_reads=0):
            super().__init__(mode="present")
            self.registered = False
            self.absent_reads = absent_reads
            self.registers = 0

        async def register_service(self, info):
            self.registers += 1
            self.registered = True
            return {"id": f"{self.config.client_id}:{info['id']}"}

        async def get_service(self, scoped):
            self.asked.append(scoped)
            if self.absent_reads > 0:
                self.absent_reads -= 1
                raise Exception(REAL_ABSENCE)
            if not self.registered:
                raise Exception(REAL_ABSENCE)
            return {"id": scoped}

    for absent_reads, label in ((0, "happy"), (99, "always absent")):
        client = _CountingClient(absent_reads=absent_reads)
        app = cls.__new__(cls)
        app.hypha_client = client
        app._asgi = object()
        app.service_url = "https://example.invalid/app"
        opens = []

        async def _open(_c=client, _o=opens):
            _o.append(1)
            _c.registered = False  # a fresh connection has registered nothing yet

        app._open_client = _open

        if absent_reads == 0:
            await app._recover_with_fresh_client()
            assert len(opens) == 1, (
                f"{label}: a successful recovery opened {len(opens)} connections; more than one is "
                "a redundant reconnect under the pinned id"
            )
            assert (
                client.registers == 1
            ), f"{label}: registered {client.registers} times"
        else:
            with pytest.raises(RuntimeError):
                await app._recover_with_fresh_client()
            bound = 1 + (module._REGISTER_ATTEMPTS - 1)
            assert len(opens) <= bound, (
                f"{label}: {len(opens)} connections opened, bound is {bound}; the retry path must "
                "not reconnect without limit"
            )
            # and the bound must actually be exercised, or the arm says nothing about it
            assert len(opens) > 1, f"{label}: the retry path never reconnected at all"
