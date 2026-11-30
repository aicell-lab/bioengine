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

    out = await cls._health(app)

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
        out = await cls._health(app)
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
        await cls._health(app)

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

    out = await cls._health(app)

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

    out = await cls._health(app)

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
async def test_a_loss_REPAIRED_IN_THE_SAME_PASS_is_still_visible_in_the_signal():
    """A repair that works inside one pass must not read like an app that never lost anything.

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

    out = await cls._health(app)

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
