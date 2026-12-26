"""The reachability probe must tell a SLOW Hypha from a LOST registration.

#1061. ``_maintenance_tick`` probed with ``get_service_info`` and passed no
timeout, so it inherited ``hypha_rpc``'s 30 s default; then ANY exception set
``_connection_lost = True``, whose remedy is ``_register_services()`` ->
``_reset_server_connection()`` -> ``server.disconnect()``. So a slow server made
the proxy tear down a registration that was fine, the rebuild cost 23-44 s of
absence against the already-slow server, and 60 s later the probe timed out
again. On the live cluster that loop held a public app unreachable for 22
minutes while Ray Serve reported every deployment HEALTHY — Hypha is
deliberately off the replica condemnation path, so nothing else noticed.

The distinction is measurable, and these arms encode the measurement rather
than a guess. Against the hypha-server production image with **hypha_rpc
0.21.40**, 2026-11-27:

* absent service (never registered, or unregistered out from under us):
  ``hypha_rpc.rpc.RemoteException`` in ~0.0 s, message ending
  ``KeyError: 'Service not found: <id>@*'``
* server merely slow: ``asyncio.TimeoutError`` at the probe's bound

The ``Service not found`` text is a server-side message format and will rot
across Hypha versions. ``_is_definitive_absence`` therefore fails CLOSED — an
unrecognised error leaves the registration alone — so a format change degrades
to "slower to notice a real eviction", never to "destroys a live registration".
That degradation is silent, which is why the timeout counter is reported
through ``get_usage_stats`` and not only logged.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import time

import pytest


@contextlib.contextmanager
def _capture_proxy_logs(caplog):
    """Capture the proxy's own logger whatever ray has done to it.

    The proxy logs to ``logging.getLogger("ray.serve")``. Whether those records
    reach ``caplog`` depends on ray's handler and ``propagate`` configuration,
    which differs by ray version: on ray 2.33 nothing is captured, so the
    NEGATIVE half of the guard arm below would pass VACUOUSLY — "no success
    line" is indistinguishable from "no records at all". Attaching caplog's own
    handler directly to that logger makes the arm independent of the ray
    version, and the arm additionally asserts that something WAS captured.
    """
    proxy_logger = logging.getLogger("ray.serve")
    previous_level = proxy_logger.level
    proxy_logger.addHandler(caplog.handler)
    proxy_logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        proxy_logger.removeHandler(caplog.handler)
        proxy_logger.setLevel(previous_level)


from bioengine.apps import proxy_deployment as pd_module
from tests.apps._proxy_double import PROXY_CLS as _ProxyCls
from tests.apps._proxy_double import ProxyDouble


def _bare_proxy(**attrs):
    inst = object.__new__(ProxyDouble)
    inst.application_id = "app"
    inst.entry_deployment_ready = True
    inst.server = None
    inst.websocket_service_id = None
    inst._registration_lock = asyncio.Lock()
    inst._maintenance_task = None
    inst._connection_lost = False
    inst._registration_absent = False
    inst._probe_timeouts = 0
    inst._probe_timeouts_consecutive = 0
    inst._registration_failure = None
    inst._usage_ledger = None
    inst._probe_due_at = 0.0
    inst._next_register_at = 0.0
    inst._proxy_actor_handle = None
    for key, value in attrs.items():
        setattr(inst, key, value)
    return inst


class _RecordingServer:
    """A live connection that answers the probe however the test wants.

    ``raise_times`` bounds how many calls raise, which is what lets a test
    model the server CHANGING ITS ANSWER — the thing this whole fix turns
    on. A re-assert that actually worked looks like: absent on the probe, then
    PRESENT when the re-assert asks again. ``None`` (the default) raises for
    ever, which is the reaped-connection case where the register returns
    normally and the server never honours it.

    ``calls`` is counted because "the server was asked a second time" is itself
    part of the fix: before it, the proxy cleared its flags without asking.
    """

    def __init__(
        self, exc: BaseException | None = None, raise_times: int | None = None
    ):
        self._exc = exc
        self._raise_times = raise_times
        self.calls = 0
        self.disconnects = 0

    async def get_service_info(self, _sid):
        self.calls += 1
        if self._exc is not None and (
            self._raise_times is None or self.calls <= self._raise_times
        ):
            raise self._exc
        return {"id": "ws"}

    async def disconnect(self):
        self.disconnects += 1


class _RecordingRegister:
    def __init__(self, exc: BaseException | None = None):
        self.calls: list[bool] = []
        self._exc = exc

    async def __call__(self, reuse_connection: bool = False):
        self.calls.append(reuse_connection)
        if self._exc is not None:
            raise self._exc


# --------------------------------------------------------------------------
# The arm that is RED on main: a timeout must not tear anything down.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_probe_timeout_does_not_disconnect_or_reregister() -> None:
    server = _RecordingServer(asyncio.TimeoutError())
    register = _RecordingRegister()
    inst = _bare_proxy(server=server, websocket_service_id="ws")
    inst._register_services = register

    await inst._maintenance_tick()  # the probe times out
    await inst._maintenance_tick()  # and the NEXT tick must not act on it

    assert server.disconnects == 0, "a slow server must not cost us the connection"
    assert register.calls == [], "a timeout is not grounds to re-register"
    assert inst._connection_lost is False
    assert inst._registration_absent is False


@pytest.mark.asyncio
async def test_repeated_timeouts_are_counted_and_do_not_escalate() -> None:
    """Constraint: repeated timeouts are logged loudly and counted, but never
    disconnect. Counting is the only trace this branch leaves, because the
    branch's whole point is to do nothing."""
    server = _RecordingServer(asyncio.TimeoutError())
    register = _RecordingRegister()
    inst = _bare_proxy(server=server, websocket_service_id="ws")
    inst._register_services = register

    for _ in range(5):
        inst._probe_due_at = 0.0  # make each probe due again
        await inst._maintenance_tick()

    assert inst._probe_timeouts == 5
    assert inst._probe_timeouts_consecutive == 5
    assert server.disconnects == 0
    assert register.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("restarted", [True, False])
async def test_only_a_restarted_server_that_never_answers_leads_to_a_rebuild(
    monkeypatch, restarted
) -> None:
    """The same silence, from a slow server and from a manager that is gone."""
    monkeypatch.setattr(pd_module, "calls_an_old_manager", lambda _server: restarted)
    register = _RecordingRegister()
    inst = _bare_proxy(
        server=_RecordingServer(TimeoutError()), websocket_service_id="ws"
    )
    inst._register_services = register

    await inst._maintenance_tick()
    assert inst._connection_lost is False  # the library may be at it
    inst._probe_due_at = 0.0
    await inst._maintenance_tick()
    assert inst._connection_lost is restarted
    inst._probe_due_at = 0.0
    await inst._maintenance_tick()
    assert register.calls == ([False] if restarted else [])


@pytest.mark.asyncio
async def test_a_successful_probe_resets_the_consecutive_counter() -> None:
    server = _RecordingServer(asyncio.TimeoutError())
    inst = _bare_proxy(server=server, websocket_service_id="ws")
    inst._register_services = _RecordingRegister()

    await inst._maintenance_tick()
    assert inst._probe_timeouts_consecutive == 1

    server._exc = None  # Hypha recovers
    inst._probe_due_at = 0.0
    await inst._maintenance_tick()

    assert inst._probe_timeouts_consecutive == 0
    # The running total is NOT reset: it is the operator's evidence that this
    # replica has been living with a slow server.
    assert inst._probe_timeouts == 1


# --------------------------------------------------------------------------
# Control: a definitive absence must still be repaired. Without this arm a
# "fix" that simply never re-registers would pass everything above.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_definitive_absence_reregisters_in_place() -> None:
    # raise_times=1: absent on the PROBE, then present when the re-assert asks
    # again. That is what a re-assert which actually took looks like, and since
    # that outage it is the only thing that counts as success — a register that
    # merely returns is not enough.
    server = _RecordingServer(KeyError("Service not found: ws@*"), raise_times=1)
    register = _RecordingRegister()
    inst = _bare_proxy(server=server, websocket_service_id="ws")
    inst._register_services = register

    await inst._maintenance_tick()  # probe answers: you are not there
    assert inst._registration_absent is True

    await inst._maintenance_tick()  # the remedy runs on the next tick

    assert register.calls == [True], "must re-assert on the EXISTING connection"
    assert server.disconnects == 0, "constraint 3: no unregistered window at all"
    assert inst._registration_absent is False, "cleared on success"
    assert server.calls == 2, (
        "the server must be ASKED AGAIN after the re-assert (probe + verify). "
        f"Got {server.calls} call(s) — one means the proxy cleared its flags on "
        "its own say-so, which is the outage this arm exists for"
    )


@pytest.mark.asyncio
async def test_a_failed_in_place_reassert_leaves_the_flag_set() -> None:
    """The failure path, which a success-path arm cannot see.

    ``_reset_server_connection`` is what clears ``_connection_lost``, and the
    in-place path deliberately does not call it — so ``_registration_absent``
    has no clearer except the explicit one on success. If that were the only
    place it were touched and the re-assert raised, the flag would be stuck
    SET and every later tick would re-register for the life of the replica;
    if it were cleared unconditionally, a failed repair would be forgotten and
    the service would stay unregistered. Neither is acceptable, and only
    driving the raise shows which one you built.
    """
    server = _RecordingServer()
    register = _RecordingRegister(RuntimeError("hypha said no"))
    inst = _bare_proxy(
        server=server, websocket_service_id="ws", _registration_absent=True
    )
    inst._register_services = register

    await inst._maintenance_tick()

    assert register.calls == [True]
    assert inst._registration_absent is True, "a failed repair must be retried"
    assert server.disconnects == 0
    # And it must not have escalated to a connection rebuild either.
    assert inst._connection_lost is False


@pytest.mark.asyncio
async def test_the_in_place_path_reports_the_registration() -> None:
    """Bookkeeping parity with the full-rebuild success path: an in-place
    re-assert that skips ``_report_service_registration`` leaves the record
    saying unregistered while the service is live."""
    reported: list[bool] = []
    server = _RecordingServer()
    inst = _bare_proxy(
        server=server, websocket_service_id="ws", _registration_absent=True
    )
    inst._register_services = _RecordingRegister()
    inst._report_service_registration = lambda ok: reported.append(ok)

    await inst._maintenance_tick()

    assert reported == [True]
    assert inst._next_register_at == 0.0
    assert inst._probe_due_at > 0.0


# --------------------------------------------------------------------------
# Shape assertions — read, not run.
# --------------------------------------------------------------------------


def test_the_probe_carries_its_own_bound() -> None:
    src = inspect.getsource(_ProxyCls._maintenance_tick)
    assert "get_service_info(self.websocket_service_id)" in src
    assert "_PROBE_TIMEOUT_S" in src, "the probe must not inherit the 30 s default"
    # The BOUND, not the call that applies it. `asyncio.wait_for(` used to sit in
    # this method literally; the ask now goes through the shared registration
    # classifier, so asserting the literal here would fail for a reason that has
    # nothing to do with the property. Both halves are checked instead, which is
    # STRICTER than the single string was: the tick must PASS a bound, and the
    # helper it passes it to must APPLY one. A helper that accepted `timeout` and
    # ignored it would have satisfied the old assertion and fails this one.
    assert (
        "timeout=_PROBE_TIMEOUT_S" in src
    ), "the probe must hand its own bound to whatever performs the ask"
    from bioengine.utils import registration_verdict as _rv

    helper_src = inspect.getsource(_rv.verify_registration)
    assert (
        "asyncio.wait_for(" in helper_src
    ), "the shared asker must actually apply the bound it is given"
    assert (
        "timeout=timeout" in helper_src
    ), "the shared asker must apply the CALLER's bound, not one of its own"
    # Sized against the tick, because a blocking probe also stalls
    # _flush_usage and the sibling gate, which run ahead of it.
    assert pd_module._PROBE_TIMEOUT_S <= 2 * pd_module._MAINTENANCE_TICK_S


def test_absence_does_not_enter_the_connection_rebuild_branch() -> None:
    """``needs_registration`` calls ``_register_services()`` with no arguments
    — the destructive rebuild. ``_registration_absent`` must not be folded
    into it, or the in-place path would be bypassed by its own trigger."""
    src = inspect.getsource(_ProxyCls._maintenance_tick)
    head, _, _ = src.partition("if needs_registration:")
    needs_block = head.partition("needs_registration = (")[2]
    assert "_registration_absent" not in needs_block


def test_reuse_connection_skips_the_connection_reset() -> None:
    src = inspect.getsource(_ProxyCls._register_services)
    assert "reuse_connection" in src
    reset_at = src.index("await self._reset_server_connection()")
    guard_at = src.index("if not reuse_connection:")
    assert guard_at < reset_at, "the reset must sit behind the reuse guard"


def test_the_in_place_reassert_passes_overwrite() -> None:
    """The in-place repair MUST ask Hypha to overwrite, and the fresh path must not.

    Measured 2026-11-27 against the hypha-server production image with
    hypha_rpc 0.21.40: re-registering an id this client already holds, on the
    same live connection, is not an upsert — it raises

        Exception: Service already exists: <id>, please specify a different id
        (not <id>) or overwrite=True

    so an in-place re-assert without the flag fails outright and the service
    stays unregistered. With the flag it returns the same service id in 0.01 s
    and the service remains resolvable and callable. The fresh path must NOT
    pass it: a new connection has no prior registration of its own, and the id
    is namespaced by client_id, so the only thing overwrite can replace is this
    client's own earlier registration.
    """
    src = inspect.getsource(_ProxyCls._register_services)
    assert '{"overwrite": True} if reuse_connection else {}' in src


# --------------------------------------------------------------------------
# Round-1 review findings. Each of these is a case the first version of this
# fix got WRONG, so they are controls against repeating it, not decoration.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_closed_transport_still_rebuilds() -> None:
    """A transport that says it is CLOSED is not a slow server.

    Round-1 regression, caught in review. Narrowing the rebuild to "definitive
    absence only" left ``_connection_lost`` with no setter but token renewal,
    so once hypha_rpc marks its connection closed — every call then raising
    ``ConnectionError("Connection is closed")`` IMMEDIATELY, which is how it
    reports a refused reconnection — the proxy sat in the do-nothing branch
    for the life of the replica, logging "did not answer within 5.0s" about an
    error that came back in 0 s.

    Only ``asyncio.TimeoutError`` earns the do-nothing branch. Everything that
    is neither a timeout nor a definitive absence keeps the behaviour it had
    before #1061: rebuild.
    """
    server = _RecordingServer(ConnectionError("Connection is closed"))
    register = _RecordingRegister()
    inst = _bare_proxy(server=server, websocket_service_id="ws")
    inst._register_services = register

    await inst._maintenance_tick()  # probe fails, fast and definitively
    assert inst._connection_lost is True
    assert inst._registration_absent is False
    assert inst._probe_timeouts == 0, "a closed transport is not a timeout"

    await inst._maintenance_tick()  # and the rebuild actually happens
    assert register.calls == [False], "a full rebuild, not an in-place re-assert"


@pytest.mark.asyncio
async def test_repeated_in_place_failures_escalate_to_a_rebuild() -> None:
    """The in-place path assumes the transport is fine. When that assumption is
    wrong there is no other way back, because the rebuild branch is reached
    through ``_connection_lost``, which this path never sets. So it gives up."""
    server = _RecordingServer()
    register = _RecordingRegister(RuntimeError("hypha said no"))
    inst = _bare_proxy(
        server=server, websocket_service_id="ws", _registration_absent=True
    )
    inst._register_services = register

    for _ in range(pd_module._INPLACE_FAILURES_BEFORE_REBUILD):
        inst._next_register_at = 0.0  # make each attempt due
        await inst._maintenance_tick()

    assert inst._connection_lost is True, "must stop insisting the socket is fine"
    assert inst._registration_absent is False
    assert len(register.calls) == pd_module._INPLACE_FAILURES_BEFORE_REBUILD
    assert all(c is True for c in register.calls)


def test_the_in_place_path_clears_the_rtc_registration_first() -> None:
    """``register_rtc_service(server, service_id, config)`` takes no overwrite
    and calls ``register_service`` without one, so on the reuse path the
    client's own ``_services`` dict refuses the id.

    Measured 2026-11-27 on the throwaway hypha-server (production image,
    hypha_rpc 0.21.40): re-asserting the RTC id on a live connection raises
    "Service already exists: <id>-rtc ... or overwrite=True". That exception is
    swallowed by the warn-only handler, because WebRTC must never fail the
    deployment — so without clearing it first, an in-place repair leaves -rtc
    unregistered permanently and nothing retries it, since the probe only ever
    asks about the main id. After ``unregister_service`` the re-register
    succeeds and both ids resolve.
    """
    src = inspect.getsource(_ProxyCls._register_services)
    # Anchor on the CALLS, not on any mention: the source comment next to them
    # names register_rtc_service(...) too, and matching that instead silently
    # compares a comment's position with a call's.
    rtc_at = src.index("await register_rtc_service(")
    clear_at = src.index("await self.server.unregister_service(")
    assert clear_at < rtc_at, "the -rtc entry must be dropped BEFORE re-registering"
    head = src[:rtc_at]
    assert "if reuse_connection:" in head
    # AND it must be notify=False. Ordering alone is not enough, and a
    # source-order check passed on the broken behaviour in round 1: with the
    # default notify=True, hypha_rpc asks the SERVER first, which in this
    # path has already forgotten the id, so it raises and the client-local
    # entry — the thing actually blocking re-registration — survives.
    # Measured both ways on a throwaway server in repro/rtc_server_forgot.py:
    # notify=True leaves rtc unresolvable, notify=False leaves both resolving.
    clear_call = src[clear_at : src.index(")", clear_at) + 1]
    assert "notify=False" in clear_call, (
        "the -rtc entry must be dropped CLIENT-LOCALLY (notify=False); the "
        "server has already forgotten it on this path"
    )


# --------------------------------------------------------------------------
# The in-place re-assert must not believe its own report.
#
# The arm above drives a register that RAISES, which is the case the escape
# hatch already counts. This one drives the case that caused the KTH outage of
# 2026-11-29 20:34:51Z: the register SUCCEEDS -- client-locally, on a
# connection whose server-side record Hypha has reaped -- while the server goes
# on answering "Service not found". Nothing raises, so _inplace_failures is
# reset every cycle and the rebuild fallback is never reached.
#
# Nine cycles were observed in production under a three-cycle fallback, which
# is only possible if the counter resets each cycle. Later the three cycles
# themselves were 90 s of a production outage, so an absence right after the
# register leads to the rebuild at once.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_reassert_the_server_does_not_honour_leads_to_a_rebuild_at_once() -> (
    None
):
    """A re-assert that does not raise is not a re-assert that WORKED.

    The server answers a definitive absence right after ``_register_services`` has
    reported success. It has removed this client and refuses every service on this
    connection, so another try on it only costs time. In production three of them took
    90 s, and the rebuild after them less than one.
    """
    absent = KeyError("Service not found: ws@*")
    server = _RecordingServer(absent, raise_times=2)  # the probe and the re-assert
    register = _RecordingRegister()
    inst = _bare_proxy(server=server, websocket_service_id="ws")
    inst._register_services = register

    await inst._maintenance_tick()  # -> definitive absence
    assert register.calls == [] and inst._registration_absent is True
    await inst._maintenance_tick()  # -> in-place re-assert, refused, rebuild

    assert register.calls == [True, False]
    assert inst._connection_lost is False and inst._registration_absent is False
    assert inst._next_register_at == 0.0


@pytest.mark.asyncio
async def test_a_refused_rebuild_waits_before_the_next_one(caplog) -> None:
    """The server is overloaded in just these moments."""
    server = _RecordingServer(KeyError("Service not found: ws@*"))  # for ever
    register = _RecordingRegister()
    inst = _bare_proxy(
        server=server, websocket_service_id="ws", _registration_absent=True
    )

    async def connect_again(reuse_connection: bool = False):
        await register(reuse_connection)
        if not reuse_connection:
            inst._connection_lost = False  # as _reset_server_connection does

    inst._register_services = connect_again
    reported: list[bool] = []
    inst._report_service_registration = reported.append

    before = time.time()
    with _capture_proxy_logs(caplog):
        for _ in range(4):
            await inst._maintenance_tick()
    assert register.calls == [True, False]
    wait = inst._next_register_at - before
    assert wait == pytest.approx(pd_module._REREGISTER_BACKOFF_S, abs=1)
    assert inst._connection_lost is True
    assert reported == [] and "Successfully registered" not in caplog.text

    inst._next_register_at = 0.0  # the wait is over
    await inst._maintenance_tick()
    assert register.calls == [True, False, False]


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [None, RuntimeError("slow, then an error")])
async def test_the_wait_starts_when_a_slow_rebuild_has_ended(
    monkeypatch, fails
) -> None:
    """One rebuild against a slow server took 23 to 44 s, longer than the backoff."""
    clock = [1000.0]
    monkeypatch.setattr(pd_module.time, "time", lambda: clock[0])
    inst = _bare_proxy(
        server=_RecordingServer(KeyError("Service not found: ws@*")),
        _connection_lost=True,
    )
    starts: list[float] = []

    async def slow(reuse_connection: bool = False):
        starts.append(clock[0])
        clock[0] += 40
        if fails:
            raise fails

    inst._register_services = slow
    while clock[0] < 1200:
        await inst._maintenance_tick()
        clock[0] += pd_module._MAINTENANCE_TICK_S
    pauses = [later - start - 40 for start, later in zip(starts, starts[1:])]
    assert len(pauses) >= 2 and min(pauses) >= pd_module._REREGISTER_BACKOFF_S
    assert max(pauses) <= pd_module._REREGISTER_BACKOFF_S + 5


@pytest.mark.asyncio
async def test_a_rebuild_asked_for_during_the_confirmation_is_not_lost() -> None:
    inst = _bare_proxy(websocket_service_id="ws", _connection_lost=True)
    register = _RecordingRegister()
    inst._register_services = register

    class _Server(_RecordingServer):
        async def get_service_info(self, sid):
            if not self.calls:
                await inst.request_reregistration("Hypha says it is gone")
            return await super().get_service_info(sid)

    inst.server = _Server()
    await inst._maintenance_tick()
    await inst._maintenance_tick()
    assert register.calls == [False, False]
    assert inst._connection_lost is False


@pytest.mark.asyncio
async def test_a_connection_that_fails_the_confirmation_keeps_its_tries() -> None:
    """Only the ANSWER "not there" says that this client is gone for the server."""
    server = _RecordingServer(ConnectionError("Connection is closed"))
    register = _RecordingRegister()
    inst = _bare_proxy(
        server=server, websocket_service_id="ws", _registration_absent=True
    )
    inst._register_services = register
    for _ in range(pd_module._INPLACE_FAILURES_BEFORE_REBUILD):
        assert inst._connection_lost is False
        inst._next_register_at = 0.0
        await inst._maintenance_tick()
    assert register.calls == [True] * pd_module._INPLACE_FAILURES_BEFORE_REBUILD
    assert inst._connection_lost is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer, says",
    [
        (None, "Successfully registered"),
        (TimeoutError(), "has not confirmed it yet"),
        (ConnectionError("closed"), "has not confirmed it yet"),
    ],
)
async def test_a_rebuild_says_whether_the_server_has_confirmed_it(
    caplog, answer, says
) -> None:
    inst = _bare_proxy(server=_RecordingServer(answer), _connection_lost=True)
    inst._register_services = _RecordingRegister()
    reported: list[bool] = []
    inst._report_service_registration = reported.append
    with _capture_proxy_logs(caplog):
        await inst._maintenance_tick()
    assert says in caplog.text
    assert ("Successfully registered" in caplog.text) is (answer is None)
    # Without an answer it counts as registered, and the next probe asks again.
    assert reported == [True] and inst._connection_lost is False


@pytest.mark.asyncio
async def test_a_registration_alone_does_not_claim_success(caplog, monkeypatch) -> None:
    """``register_service`` returns normally for a client that the server refuses."""

    class _Refusing(dict):
        async def register_service(self, service, **_kwargs):
            return {"id": "ws/me:app"}

    followed = []

    async def connect(_config):
        return _Refusing(config={"workspace": "ws", "client_id": "me"})

    async def nothing(*_args, **_kwargs):
        return None

    monkeypatch.setattr(pd_module, "connect_to_server", connect)
    monkeypatch.setattr(pd_module, "follow_manager", followed.append)
    inst = _bare_proxy(
        workspace="ws",
        client_id="me",
        server_url="https://example.invalid",
        proxy_service_token="t",
        method_schemas=[],
        application_name="App",
        application_description="",
    )
    inst._reset_server_connection = nothing
    inst._fetch_ice_servers = nothing
    with _capture_proxy_logs(caplog):
        await inst._register_services()
    assert inst.websocket_service_id == "ws/me:app"
    assert followed == [inst.server]  # its calls survive a restart of the server
    assert "Successfully connected" in caplog.text
    assert "Successfully registered WebSocket" not in caplog.text


@pytest.mark.asyncio
async def test_the_success_line_is_never_logged_without_the_server_confirming(
    caplog,
) -> None:
    """The proxy must not be its own witness.

    The outage was readable only as a contradiction between two log lines —
    "is not registered" immediately followed by "Re-asserted … in place", nine
    times over. Whoever reads that log next must be able to trust the second
    line, so it may only appear once the SERVER has confirmed the service.

    Both directions are asserted. Without the positive half this arm would
    pass on a build that never logs the line at all, which is not the fix.
    """
    absent = KeyError("Service not found: ws@*")

    # NEGATIVE: the server never honours the re-assert -> no success line.
    never = _bare_proxy(server=_RecordingServer(absent), websocket_service_id="ws")
    never._register_services = _RecordingRegister()
    with _capture_proxy_logs(caplog):
        await never._maintenance_tick()
        never._next_register_at = 0.0
        await never._maintenance_tick()
    unconfirmed = caplog.text
    # ANTI-VACUITY, asserted FIRST: "Re-asserted is absent" is also what a run
    # that captured NOTHING AT ALL looks like. The warning below is emitted on
    # this very path, so if it is missing the capture failed and the absence of
    # the success line says nothing.
    assert "not registered" in unconfirmed, (
        "no proxy log records were captured at all, so this arm cannot speak "
        "to whether the success line was logged. Fix the capture, not the code"
    )
    assert "Re-asserted" not in unconfirmed, (
        "the success line was logged while the server still reported the "
        "service absent — that is exactly the outage log, and it is what made "
        "a 10-minute outage look like a working repair"
    )

    caplog.clear()

    # POSITIVE: the server confirms on the second ask -> the line IS logged.
    healed = _bare_proxy(
        server=_RecordingServer(absent, raise_times=1), websocket_service_id="ws"
    )
    healed._register_services = _RecordingRegister()
    with _capture_proxy_logs(caplog):
        await healed._maintenance_tick()
        healed._next_register_at = 0.0
        await healed._maintenance_tick()
    assert "Re-asserted" in caplog.text, (
        "a re-assert the server DID confirm must still say so, or the guard "
        "has simply removed the line"
    )


# --------------------------------------------------------------------------
# A SLOW verify is not an ABSENT registration.
#
# The verify added to the in-place path asks the server whether the re-assert
# took. If that question times out, the honest answer is "no information" — the
# probe's own rule, and the whole point of the slow-vs-gone work: a server that
# does not answer has not told you the service is gone. Counting a timeout as a
# failed re-assert would put back exactly the teardown that rule removed.
#
# It cannot be free either, so timeouts get their own looser counter. Both
# halves are asserted: a timeout must NOT reach the re-assert threshold, and it
# must still escalate eventually.
# --------------------------------------------------------------------------


class _SlowServer:
    """Answers the probe, then never answers the verify."""

    def __init__(self) -> None:
        self.calls = 0
        self.disconnects = 0

    async def get_service_info(self, _sid):
        self.calls += 1
        if self.calls == 1:
            raise KeyError("Service not found: ws@*")  # the probe: definitively gone
        await asyncio.sleep(3600)  # the verify: never answers

    async def disconnect(self):
        self.disconnects += 1


@pytest.mark.asyncio
async def test_a_slow_verify_does_not_count_as_a_failed_reassert(monkeypatch) -> None:
    monkeypatch.setattr(pd_module, "_PROBE_TIMEOUT_S", 0.01)
    inst = _bare_proxy(server=_SlowServer(), websocket_service_id="ws")
    inst._register_services = _RecordingRegister()

    for _ in range(pd_module._INPLACE_FAILURES_BEFORE_REBUILD):
        inst._probe_due_at = 0.0
        await inst._maintenance_tick()
        inst._next_register_at = 0.0
        await inst._maintenance_tick()

    assert inst._inplace_failures == 0, (
        "a verify that TIMED OUT was counted as a failed re-assert. A server "
        "that did not answer has not said the service is gone, and counting it "
        "reinstates the teardown the probe bound exists to prevent"
    )
    assert (
        inst._connection_lost is False
    ), "a slow verify must not reach the re-assert threshold; it has its own"
    assert inst._verify_timeouts == pd_module._INPLACE_FAILURES_BEFORE_REBUILD


@pytest.mark.asyncio
async def test_verifies_that_never_answer_do_eventually_escalate(monkeypatch) -> None:
    """The other half: unconfirmable for ever is its own stuck state."""
    monkeypatch.setattr(pd_module, "_PROBE_TIMEOUT_S", 0.01)
    inst = _bare_proxy(server=_SlowServer(), websocket_service_id="ws")
    inst._register_services = _RecordingRegister()

    for _ in range(pd_module._VERIFY_TIMEOUTS_BEFORE_REBUILD):
        inst._probe_due_at = 0.0
        await inst._maintenance_tick()
        inst._next_register_at = 0.0
        await inst._maintenance_tick()

    assert inst._connection_lost is True, (
        "after _VERIFY_TIMEOUTS_BEFORE_REBUILD unanswered verifies the path "
        "must hand over to the rebuild rather than insist for ever"
    )
    assert pd_module._VERIFY_TIMEOUTS_BEFORE_REBUILD > (
        pd_module._INPLACE_FAILURES_BEFORE_REBUILD
    ), "the timeout threshold must be LOOSER than the failed-re-assert one"


# --------------------------------------------------------------------------
# A TIMED-OUT REGISTER IS NOT A SLOW VERIFY.
#
# hypha_rpc rejects a timed-out RPC with the builtin ``TimeoutError``, and on
# Python 3.11 that IS ``asyncio.TimeoutError`` — the type the slow-verify branch
# catches. Sharing one ``try`` between the register and the verify therefore
# mislabelled a timed-out REGISTER as an unanswered verify and doubled the
# cycles it took to escalate. A half-dead connection is exactly what makes a
# register time out, so this is the common case, not a corner.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_register_that_times_out_escalates_at_the_reassert_threshold(
    caplog,
) -> None:
    absent = KeyError("Service not found: ws@*")
    inst = _bare_proxy(
        server=_RecordingServer(absent, raise_times=1), websocket_service_id="ws"
    )
    # The REGISTER times out. Builtin TimeoutError on purpose: that is what the
    # RPC layer raises, and it is indistinguishable from asyncio.TimeoutError.
    inst._register_services = _RecordingRegister(TimeoutError("register timed out"))

    with _capture_proxy_logs(caplog):
        for _ in range(pd_module._INPLACE_FAILURES_BEFORE_REBUILD):
            inst._probe_due_at = 0.0
            await inst._maintenance_tick()
            inst._next_register_at = 0.0
            await inst._maintenance_tick()

    assert inst._connection_lost is True, (
        "a register that times out must escalate at "
        f"{pd_module._INPLACE_FAILURES_BEFORE_REBUILD} cycles like any other "
        "failed re-assert, not at the looser verify-timeout threshold"
    )
    assert (
        inst._verify_timeouts == 0
    ), "a timed-out REGISTER was counted as an unanswered VERIFY; no verify ran"
    assert (
        "did not answer the re-assert verify" not in caplog.text
    ), "the log blamed the verify for a register failure — no verify ran"
    assert (
        "the re-assert itself" in caplog.text
    ), "the log must name the call that actually failed"


@pytest.mark.asyncio
async def test_a_confirmed_verify_resets_the_slow_verify_counter(monkeypatch) -> None:
    """ "Consecutive" must mean consecutive.

    Episode one: several slow verifies, then a confirmed one. Episode two, any
    time later: a single slow verify. If the counter carried over, that one
    slow answer would read as the Nth in a row and tear down a healthy
    connection — the exact harm the separate counter exists to prevent.

    Note the call pattern, which is a property of the code and not a choice
    here: once ``_registration_absent`` is set the probe STOPS running, so the
    first call is the probe and every call after it is a verify.
    """
    carry = pd_module._VERIFY_TIMEOUTS_BEFORE_REBUILD - 1

    class _SlowThenConfirming:
        def __init__(self, slow: int) -> None:
            self.slow = slow
            self.calls = 0
            self.verifies = 0
            self.disconnects = 0

        async def get_service_info(self, _sid):
            self.calls += 1
            if self.calls == 1:
                raise KeyError("Service not found: ws@*")  # the probe
            self.verifies += 1
            if self.verifies <= self.slow:
                await asyncio.sleep(3600)  # a verify that never answers
            return {"id": "ws"}  # and finally one that does

        async def disconnect(self):
            self.disconnects += 1

    monkeypatch.setattr(pd_module, "_PROBE_TIMEOUT_S", 0.01)
    server = _SlowThenConfirming(carry)
    inst = _bare_proxy(server=server, websocket_service_id="ws")
    inst._register_services = _RecordingRegister()

    inst._probe_due_at = 0.0
    await inst._maintenance_tick()  # probe -> definitive absence
    assert inst._registration_absent is True

    for _ in range(carry + 1):  # `carry` slow verifies, then a confirmed one
        inst._next_register_at = 0.0
        await inst._maintenance_tick()

    assert (
        server.verifies == carry + 1
    ), f"expected {carry + 1} verifies, got {server.verifies}"
    assert inst._registration_absent is False, "the confirmed verify should clear it"
    assert inst._verify_timeouts == 0, (
        f"the confirmed verify left {inst._verify_timeouts} timeout(s) on the "
        "counter, so a single slow verify in a later episode would escalate"
    )
    assert inst._connection_lost is False, "nothing here should force a rebuild"


# --------------------------------------------------------------------------
# The guard's check must be a SERVER ROUND-TRIP, never a local lookup.
#
# Required by the lead's ruling that an own-connection get_service_info
# satisfies the "separate client" clause: it does so ONLY because the server
# answers it. The client's own registry would say "registered" in exactly the
# state that matters, so a guard reading it would re-create the defect while
# looking like the fix.
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_guard_asks_the_SERVER_not_the_local_registry(caplog) -> None:
    class _ServerWithAStaleLocalRegistry:
        """The reaped state: the client still lists the service, the server does not."""

        def __init__(self) -> None:
            # What a local lookup would consult, and it is WRONG here.
            self._services = {"ws": {"id": "ws", "name": "ws"}}
            self.asked = 0
            self.disconnects = 0

        async def get_service_info(self, _sid):
            self.asked += 1
            raise KeyError("Service not found: ws@*")

        async def disconnect(self):
            self.disconnects += 1

    server = _ServerWithAStaleLocalRegistry()
    inst = _bare_proxy(server=server, websocket_service_id="ws")
    inst._register_services = _RecordingRegister()

    with _capture_proxy_logs(caplog):
        await inst._maintenance_tick()  # probe: absent
        inst._next_register_at = 0.0
        await inst._maintenance_tick()  # the re-assert + its verify

    assert server.asked >= 2, (
        "the guard did not go to the server: it must ask get_service_info after "
        f"the re-assert, not read the client's own registry. asked={server.asked}"
    )
    assert "Re-asserted" not in caplog.text, (
        "the guard logged success while the SERVER said absent and only the "
        "client's local registry said otherwise — that is the defect wearing "
        "the fix's clothes"
    )
    assert inst._connection_lost is True, "the refused rebuild must be tried again"


@pytest.mark.asyncio
async def test_a_probe_whose_ask_RETURNS_NONE_is_treated_as_an_absence() -> None:
    """Nothing here pinned the None case, so reverting it would have left this file green.

    Every other `get_service_info` double in this file returns a dict or raises, so the branch that
    reads a non-raising None as an absence had no arm at all. It is the stricter of the two
    readings and the right one — reading a non-raising call as a registration that took is the bug
    the verify exists to close — but "right and unpinned" is how a behaviour gets reverted by
    someone who cannot see it.

    Measured against production hypha for a service that IS present, `get_service_info` answers
    with a truthy proxy and never None, so this branch does not fire in practice there. It still
    has to be the behaviour, and it still has to be pinned.
    """

    class _NoneServer:
        def __init__(self) -> None:
            self.calls = 0
            self.disconnects = 0

        async def get_service_info(self, _sid):
            self.calls += 1
            return None  # no exception, no service

        async def disconnect(self):
            self.disconnects += 1

    server = _NoneServer()
    inst = _bare_proxy(server=server, websocket_service_id="ws")
    reported: list = []
    inst._report_service_registration = lambda ok: reported.append(ok)

    await inst._maintenance_tick()

    assert server.calls == 1, "premise: the probe must have asked"
    assert inst._registration_absent is True, (
        "a non-raising None is the server answering that it does not have the service; reading it "
        "as confirmation is the bug the verify was added to close"
    )
    assert (
        inst._connection_lost is False
    ), "an absence must not take the rebuild branch — that is the slow-vs-gone distinction"
    assert reported == [], "nothing may be advertised on the strength of a None"
