"""Pin that ``service_registered`` is Hypha's answer, not the proxy's self-report.

The reported failure: an app read ``RUNNING`` with ``service_registered: True``
while every call to its service failed, because the value was only what the
proxy last wrote to the ``BioEngineProxyActor``. A registration Hypha dropped
while the proxy's socket stayed open, or a proxy whose own probe kept timing out
(its deliberate do-nothing branch), left that record at True indefinitely.

The contract now:

* ``get_app_status`` asks Hypha (``get_service_info``) over the WORKER's
  connection. An ANSWER decides: "Service not found" reports False and withholds
  the ids; a found service reports True. A check that got no answer leaves the
  self-report standing and says so in ``service_registration_check``.
* A proxy that reported itself unregistered (the sibling gate) is not checked.
* Status reads reuse a recent check, so a polling dashboard is not one Hypha
  round trip per app per poll.
* The monitor re-checks every running app, and once Hypha has answered "not
  found" repeatedly for minutes it asks the proxy to rebuild its client — once
  per cooldown, never on a timeout.
"""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

from bioengine.apps import manager as manager_module
from bioengine.apps.manager import (
    PUBLIC_APP_STATUS_FIELDS,
    AppsManager,
    public_app_status,
)
from tests.apps._proxy_double import ProxyDouble

APP_ID = "cell-tracker"
WORKER_CLIENT_ID = "worker-abc"

# What production Hypha answers for a service it does not hold (measured against
# the hypha-server image with hypha_rpc 0.21.40; see registration_verdict.py).
NOT_FOUND = Exception(
    "RemoteException: KeyError: 'Service not found: "
    "bioimage-io/worker-abc-1234abcd:cell-tracker@*'"
)


class _Clock:
    def __init__(self, start: float = 1_800_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    c = _Clock()
    monkeypatch.setattr(manager_module.time, "time", c)
    return c


def _make_app_info() -> dict:
    deployed = asyncio.Event()
    deployed.set()
    return {
        "is_deployed": deployed,
        "display_name": "Cell Tracker",
        "description": "Track cells.",
        "artifact_id": "bioimage-io/cell-tracker",
        "version": "1.0.0",
        "recovered_app": False,
        "application_kwargs": {},
        "application_env_vars": {},
        "disable_gpu": False,
        "application_resources": {},
        "authorized_users": ["*"],
        "available_methods": ["track"],
        "max_ongoing_requests": 1,
        "scaling": {},
        "static_site_url": None,
        "started_at": 1_700_000_000.0,
        "last_updated_at": 1_700_000_000.0,
        "last_updated_by": "user@example.com",
        "auto_redeploy": False,
        "deployed_by_worker_client_id": WORKER_CLIENT_ID,
        "proxy_service_token_issued_at": None,
        "proxy_service_token_ttl_seconds": None,
    }


def _make_manager(*, self_report, hypha) -> AppsManager:
    """``self_report``: the proxy actor's record. ``hypha``: what
    ``get_service_info`` does — an exception to raise, or a value to return."""
    manager = object.__new__(AppsManager)
    manager.logger = logging.getLogger("test")
    manager._deployed_applications = {APP_ID: _make_app_info()}
    manager.startup_applications = []

    server = MagicMock()
    server.config.workspace = "bioimage-io"
    server.config.client_id = WORKER_CLIENT_ID
    server.config.public_base_url = "https://hypha.example"
    if isinstance(hypha, BaseException):
        server.get_service_info = AsyncMock(side_effect=hypha)
    else:
        server.get_service_info = AsyncMock(return_value=hypha)
    manager.server = server

    ray_cluster = MagicMock()
    handle = ray_cluster.proxy_actor_handle
    handle.get_deployment_replicas.remote = AsyncMock(return_value={"r0": "a0"})
    handle.get_service_registration.remote = AsyncMock(return_value=self_report)
    manager.ray_cluster = ray_cluster
    return manager


async def _status(manager: AppsManager) -> dict:
    return await manager._get_app_status(
        application_id=APP_ID,
        instance_details={
            "applications": {APP_ID: {"status": "RUNNING", "deployments": {}}}
        },
        n_previous_replica=0,
        logs_tail=30,
    )


# ===== get_app_status reports what Hypha says =====


@pytest.mark.asyncio
async def test_a_lost_registration_is_not_reported_as_registered(clock) -> None:
    # THE REPORTED BUG. The proxy's record still says True; Hypha says the
    # service does not exist. On main this read RUNNING + registered True with a
    # service id that answered "Service not found".
    manager = _make_manager(self_report=True, hypha=NOT_FOUND)

    status = await _status(manager)

    assert status["status"] == "RUNNING"
    assert status["service_registered"] is False
    assert status["service_ids"] == {
        "websocket_service_id": None,
        "webrtc_service_id": None,
    }
    assert status["service_registration_check"]["verdict"] == "absent"
    # It was asked under the address the proxy registers.
    asked = manager.server.get_service_info.await_args.args[0]
    assert asked.endswith(f":{APP_ID}") and asked.startswith("bioimage-io/")


@pytest.mark.asyncio
async def test_a_found_service_is_reported_registered(clock) -> None:
    manager = _make_manager(self_report=True, hypha={"id": "svc"})

    status = await _status(manager)

    assert status["service_registered"] is True
    assert status["service_ids"]["websocket_service_id"].endswith(f":{APP_ID}")
    assert status["service_registration_check"]["verdict"] == "present"


@pytest.mark.asyncio
async def test_hypha_finding_it_overrides_a_proxy_that_never_reported(clock) -> None:
    manager = _make_manager(self_report=None, hypha={"id": "svc"})

    status = await _status(manager)

    assert status["service_registered"] is True


@pytest.mark.asyncio
async def test_an_unanswered_check_leaves_the_self_report_and_says_so(
    clock,
) -> None:
    # A timeout says nothing about the registration, so it must not flip the
    # value -- but the caller must be able to see the value was not confirmed.
    manager = _make_manager(self_report=True, hypha=asyncio.TimeoutError())

    status = await _status(manager)

    assert status["service_registered"] is True
    assert status["service_ids"]["websocket_service_id"] is not None
    assert status["service_registration_check"]["verdict"] == "unanswered"


@pytest.mark.asyncio
async def test_a_proxy_that_deregistered_itself_is_not_checked(clock) -> None:
    manager = _make_manager(self_report=False, hypha={"id": "svc"})

    status = await _status(manager)

    assert status["service_registered"] is False
    assert status["service_registration_check"] is None
    manager.server.get_service_info.assert_not_awaited()


@pytest.mark.asyncio
async def test_status_reads_reuse_a_recent_check(clock) -> None:
    manager = _make_manager(self_report=True, hypha={"id": "svc"})

    await _status(manager)
    clock.now += manager_module._REGISTRATION_CHECK_MAX_AGE_S - 1
    await _status(manager)
    assert manager.server.get_service_info.await_count == 1

    clock.now += 2
    await _status(manager)
    assert manager.server.get_service_info.await_count == 2


@pytest.mark.asyncio
async def test_the_check_is_published_without_the_server_error_text(clock) -> None:
    manager = _make_manager(self_report=True, hypha=NOT_FOUND)

    public = public_app_status(await _status(manager))

    assert "service_registration_check" in PUBLIC_APP_STATUS_FIELDS
    assert set(public["service_registration_check"]) == {
        "verdict",
        "checked_at",
        "consecutive_absent",
    }
    assert "Service not found" not in repr(public["service_registration_check"])


# ===== the monitor re-checks, and asks the proxy to re-register =====


def _wire_nudge(manager: AppsManager) -> AsyncMock:
    app_handle = MagicMock()
    app_handle.request_reregistration.remote = AsyncMock(
        return_value={"accepted": True}
    )

    async def call_with_reconnect(fn, *args, **kwargs):
        return app_handle

    manager.ray_cluster.call_with_reconnect = call_with_reconnect
    return app_handle.request_reregistration.remote


async def _tick(manager: AppsManager, clock: _Clock, seconds: float) -> None:
    await manager._check_proxy_registrations()
    clock.now += seconds


@pytest.mark.asyncio
async def test_a_persistent_absence_asks_the_proxy_to_re_register_once(
    clock,
) -> None:
    manager = _make_manager(self_report=True, hypha=NOT_FOUND)
    nudge = _wire_nudge(manager)
    interval = manager_module._REGISTRATION_CHECK_INTERVAL_S

    # Two absent answers: not yet.
    await _tick(manager, clock, interval)
    await _tick(manager, clock, interval)
    nudge.assert_not_awaited()
    # Third absent answer, 120 s after the first: still under the minimum span.
    await _tick(manager, clock, interval)
    nudge.assert_not_awaited()
    # Fourth, 180 s after the first: asked, once.
    await _tick(manager, clock, interval)
    assert nudge.await_count == 1
    # Still absent, inside the cooldown: not asked again.
    for _ in range(5):
        await _tick(manager, clock, interval)
    assert nudge.await_count == 1
    # Past the cooldown: asked again.
    for _ in range(6):
        await _tick(manager, clock, interval)
    assert nudge.await_count == 2


@pytest.mark.asyncio
async def test_timeouts_never_ask_the_proxy_to_re_register(clock) -> None:
    manager = _make_manager(self_report=True, hypha=asyncio.TimeoutError())
    nudge = _wire_nudge(manager)

    for _ in range(20):
        await _tick(manager, clock, manager_module._REGISTRATION_CHECK_INTERVAL_S)

    nudge.assert_not_awaited()
    # A timeout is not counted as an absence at all, so a run of them can never
    # add up to the threshold together with a few real answers.
    assert manager._registration_checks[APP_ID]["consecutive_absent"] == 0


@pytest.mark.asyncio
async def test_a_timeout_between_absences_restarts_the_count(clock) -> None:
    manager = _make_manager(self_report=True, hypha=NOT_FOUND)
    nudge = _wire_nudge(manager)
    interval = manager_module._REGISTRATION_CHECK_INTERVAL_S
    answers = [NOT_FOUND, NOT_FOUND, asyncio.TimeoutError(), NOT_FOUND, NOT_FOUND]

    for answer in answers:
        manager.server.get_service_info.side_effect = answer
        await _tick(manager, clock, interval)

    nudge.assert_not_awaited()
    assert manager._registration_checks[APP_ID]["consecutive_absent"] == 2


@pytest.mark.asyncio
async def test_the_monitor_tick_runs_the_check_even_with_no_auto_redeploy_app(
    clock,
) -> None:
    # Drives the real monitor_applications: the defect would be WHERE the call
    # sits. An app that opted out of auto-redeploy takes the early return, and a
    # check placed after it would never run for that app.
    manager = _make_manager(self_report=True, hypha=NOT_FOUND)
    manager._renew_proxy_tokens = AsyncMock()
    manager._report_orphans_if_due = AsyncMock()
    manager._reconcile_stops_left_behind = AsyncMock()
    manager._last_controller_recovery = clock.now
    assert manager._deployed_applications[APP_ID]["auto_redeploy"] is False

    await AppsManager.monitor_applications(manager)

    manager.server.get_service_info.assert_awaited_once()
    assert manager._registration_checks[APP_ID]["verdict"] == "absent"


@pytest.mark.asyncio
async def test_a_recovered_registration_resets_the_count(clock) -> None:
    manager = _make_manager(self_report=True, hypha=NOT_FOUND)
    nudge = _wire_nudge(manager)
    interval = manager_module._REGISTRATION_CHECK_INTERVAL_S

    await _tick(manager, clock, interval)
    await _tick(manager, clock, interval)
    manager.server.get_service_info.side_effect = None
    manager.server.get_service_info.return_value = {"id": "svc"}
    await _tick(manager, clock, interval)
    manager.server.get_service_info.side_effect = NOT_FOUND
    await _tick(manager, clock, interval)
    await _tick(manager, clock, interval)

    nudge.assert_not_awaited()
    record = manager._registration_checks[APP_ID]
    assert record["consecutive_absent"] == 2


@pytest.mark.asyncio
async def test_a_failing_nudge_does_not_break_the_monitor(clock) -> None:
    manager = _make_manager(self_report=True, hypha=NOT_FOUND)

    async def broken(fn, *args, **kwargs):
        raise RuntimeError("no such application")

    manager.ray_cluster.call_with_reconnect = broken
    for _ in range(5):
        await _tick(manager, clock, manager_module._REGISTRATION_CHECK_INTERVAL_S)
    # Reached here: nothing raised out of the monitor step.
    assert manager._registration_checks[APP_ID]["nudged_at"] is not None


# The text of a RayTaskError raised by a replica: the replica's traceback,
# then the exception line. Measured from a live worker whose app proxies were
# deployed by an older worker version.
_REPLICA_TRACEBACK = (
    "ray::ServeReplica:demo:ProxyDeployment.handle_request() "
    "(pid=1, ip=10.0.0.1)\n"
    '  File "ray/serve/_private/replica.py", line 3042, in get_user_method_info\n'
    "    raise RayServeException(\n"
)


def _fail_nudge_with(manager: AppsManager, text: str) -> None:
    app_handle = MagicMock()
    app_handle.request_reregistration.remote = AsyncMock(side_effect=RuntimeError(text))

    async def call_with_reconnect(fn, *args, **kwargs):
        return app_handle

    manager.ray_cluster.call_with_reconnect = call_with_reconnect


async def _nudge_once(manager: AppsManager, clock: _Clock) -> None:
    for _ in range(5):
        await _tick(manager, clock, manager_module._REGISTRATION_CHECK_INTERVAL_S)
    assert manager._registration_checks[APP_ID]["nudged_at"] is not None


@pytest.mark.asyncio
async def test_a_proxy_without_the_method_is_logged_in_one_line(clock, caplog) -> None:
    manager = _make_manager(self_report=True, hypha=NOT_FOUND)
    _fail_nudge_with(
        manager,
        _REPLICA_TRACEBACK
        + "ray.serve.exceptions.RayServeException: Tried to call a method "
        "'request_reregistration' that does not exist. Available methods: "
        "['__call__', 'get_status']",
    )

    with caplog.at_level(logging.DEBUG, logger="test"):
        await _nudge_once(manager, clock)

    about_it = [r for r in caplog.records if "re-register" in r.getMessage()]
    assert len(about_it) == 1
    (record,) = about_it
    assert record.levelno == logging.WARNING
    assert "redeployed" in record.getMessage()
    assert "\n" not in record.getMessage()
    assert not any('File "' in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_any_other_nudge_failure_logs_only_the_last_line(clock, caplog) -> None:
    manager = _make_manager(self_report=True, hypha=NOT_FOUND)
    _fail_nudge_with(
        manager, _REPLICA_TRACEBACK + "RuntimeError: the proxy refused\n\n"
    )

    with caplog.at_level(logging.DEBUG, logger="test"):
        await _nudge_once(manager, clock)

    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    message = errors[0].getMessage()
    assert "RuntimeError: RuntimeError: the proxy refused)" in message
    assert "\n" not in message
    assert 'File "' not in message


@pytest.mark.asyncio
async def test_an_untracked_app_loses_its_record(clock) -> None:
    manager = _make_manager(self_report=True, hypha=NOT_FOUND)
    await manager._check_proxy_registrations()
    assert APP_ID in manager._registration_checks

    manager._deployed_applications.clear()
    await manager._check_proxy_registrations()

    assert manager._registration_checks == {}


# ===== the proxy acts on the request =====


def _bare_proxy(ready: bool) -> ProxyDouble:
    proxy = object.__new__(ProxyDouble)
    proxy.application_id = APP_ID
    proxy.entry_deployment_ready = ready
    proxy._connection_lost = False
    proxy._next_register_at = 10**12
    return proxy


@pytest.mark.asyncio
async def test_the_proxy_rebuilds_on_the_next_tick_when_asked() -> None:
    proxy = _bare_proxy(ready=True)
    proxy.server = MagicMock()
    proxy.websocket_service_id = f"bioimage-io/x:{APP_ID}"
    proxy._flush_usage = AsyncMock()
    proxy._collect_renewed_token = AsyncMock()
    proxy._register_services = AsyncMock()
    proxy._report_service_registration = MagicMock()
    proxy._registration_lock = asyncio.Lock()

    reply = await proxy.request_reregistration("test")
    await proxy._maintenance_tick()

    assert reply == {"accepted": True}
    proxy._register_services.assert_awaited_once_with()
    proxy._report_service_registration.assert_called_once_with(True)
    assert proxy._connection_lost is False


@pytest.mark.asyncio
async def test_the_proxy_ignores_the_request_while_deregistered_on_purpose() -> None:
    proxy = _bare_proxy(ready=False)

    reply = await proxy.request_reregistration("test")

    assert reply["accepted"] is False
    assert proxy._connection_lost is False


# ===== round-1 review: the branches the first 16 tests left unpinned =====


@pytest.mark.asyncio
async def test_a_broken_worker_connection_leaves_the_self_report(clock) -> None:
    # A transport that fails fast (the WORKER's own Hypha connection dropped) is
    # not an answer about the app. Reading it as "absent" would report every app
    # unregistered and withhold every service id during a worker-side drop.
    manager = _make_manager(
        self_report=True, hypha=ConnectionError("Connection is closed")
    )
    nudge = _wire_nudge(manager)

    status = await _status(manager)

    assert status["service_registered"] is True
    assert status["service_ids"]["websocket_service_id"] is not None
    assert status["service_registration_check"]["verdict"] == "unreachable"
    assert status["service_registration_check"]["consecutive_absent"] == 0
    for _ in range(10):
        await _tick(manager, clock, manager_module._REGISTRATION_CHECK_INTERVAL_S)
    nudge.assert_not_awaited()


@pytest.mark.asyncio
async def test_two_absences_far_apart_do_not_ask_the_proxy(clock) -> None:
    # The span alone is not enough: it also takes the count.
    manager = _make_manager(self_report=True, hypha=NOT_FOUND)
    nudge = _wire_nudge(manager)

    await _tick(manager, clock, manager_module._REGISTRATION_NUDGE_MIN_ABSENT_S + 10)
    await _tick(manager, clock, 1)

    nudge.assert_not_awaited()
    assert manager._registration_checks[APP_ID]["consecutive_absent"] == 2


@pytest.mark.asyncio
async def test_a_new_service_address_restarts_the_absence_streak(clock) -> None:
    manager = _make_manager(self_report=True, hypha=NOT_FOUND)
    interval = manager_module._REGISTRATION_CHECK_INTERVAL_S
    await _tick(manager, clock, interval)
    await _tick(manager, clock, interval)
    assert manager._registration_checks[APP_ID]["consecutive_absent"] == 2

    # The app is now served by a proxy registered under another client id.
    manager._deployed_applications[APP_ID]["deployed_by_worker_client_id"] = "w2"
    await _tick(manager, clock, 1)

    record = manager._registration_checks[APP_ID]
    assert record["consecutive_absent"] == 1
    assert record["service_id"].split("/")[1].startswith("w2-")


@pytest.mark.asyncio
async def test_a_proxy_that_deregisters_later_drops_the_old_check(clock) -> None:
    manager = _make_manager(self_report=True, hypha=NOT_FOUND)
    first = await _status(manager)
    assert first["service_registration_check"]["verdict"] == "absent"

    manager.ray_cluster.proxy_actor_handle.get_service_registration.remote = AsyncMock(
        return_value=False
    )
    status = await _status(manager)

    assert status["service_registration_check"] is None


@pytest.mark.asyncio
async def test_a_proxy_with_no_live_replica_drops_the_old_check(clock) -> None:
    manager = _make_manager(self_report=True, hypha={"id": "svc"})
    first = await _status(manager)
    assert first["service_registration_check"]["verdict"] == "present"

    manager.ray_cluster.proxy_actor_handle.get_deployment_replicas.remote = AsyncMock(
        return_value={}
    )
    status = await _status(manager)

    assert status["service_registration_check"] is None
