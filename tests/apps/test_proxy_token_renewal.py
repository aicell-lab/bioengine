"""A proxy's Hypha token is renewed before its 30-day TTL runs out.

Without this, a deploy was the only thing that ever minted one. An app in the
worker's startup list is redeployed on every worker restart and so quietly got
a fresh token; an **adopted** app kept the one from its original deploy and died
at exactly 30 days with ``HTTP Error 401: Unauthorized`` — surfaced as
``ProxyDeployment=UNHEALTHY``, which points at the app rather than at the
credential. smart-microscopy-assistant failed that way at KTH on 2026-10-18 at
32.1 days; cellpose3-runner was measured at 16.3 days with 13.7 left.

**The proxy cannot renew its own token, and an earlier version of this file
asserted that it could.** Hypha's ``generate_token`` requires admin on the
target workspace; the proxy is given ``read_write`` and gets
``PermissionError: Only admin can generate token.`` — measured against
hypha.aicell.io on 2026-10-27. Every test here used to feed the proxy a fake
client whose ``generate_token`` always succeeded, so the suite was green on a
mechanism the server refuses. The renewal is therefore split: the worker holds
the admin credential and mints, the proxy actor holds the result, and the
replica collects it.

The clock is moved rather than waited on, so every threshold case below is a
real call with a synthetic age.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bioengine._app.mixin import OF_THE_FRAMEWORK
from bioengine.apps import builder as builder_module
from bioengine.apps.builder import AppBuilder
from bioengine.apps import manager as manager_module
from bioengine.apps import proxy_deployment as pd_module
from bioengine.apps.manager import _TOKEN_RENEW_AFTER_FRACTION, AppsManager
from tests.apps._proxy_double import ProxyDouble

TTL = 3600 * 24 * 30  # the production value, builder.py:738
DAY = 86400
APP_ID = "cellpose3-runner"
RENEWED = "RENEWED-NOT-A-CREDENTIAL"
ORIGINAL = "ORIGINAL-NOT-A-CREDENTIAL"


# ===== the proxy must not try to mint: the server refuses it =====


def test_the_proxy_never_calls_generate_token() -> None:
    """The regression guard for the measured fact.

    A re-introduced self-mint fails in the worst possible way: renewal is on the
    advisory path, so Hypha's refusal is one warning per tick and the app dies
    of expiry 30 days later with a 401 that points at the app. Asserted over the
    AST rather than by grepping, because a call split across adjacent string
    literals is invisible to a text search.
    """
    tree = ast.parse(Path(pd_module.__file__).read_text())
    calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "generate_token"
    ]
    assert calls == [], (
        f"proxy_deployment.py calls generate_token at line(s) {calls}; the proxy "
        f"holds a read_write token and Hypha requires admin, so this cannot work"
    )


def test_the_worker_is_the_one_that_mints() -> None:
    """The positive control for the test above: the call did not just vanish."""
    tree = ast.parse(Path(manager_module.__file__).read_text())
    calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "generate_token"
    ]
    assert calls, "nothing in the apps manager mints a token any more"


# ===== the worker side: when it mints, and what it does with the result =====


SOURCE, PROXY = OF_THE_FRAMEWORK


class _Server:
    """Minimal stand-in for the worker's admin Hypha client."""

    def __init__(self, token: str = RENEWED, fail: Exception | None = None):
        self.token = token
        self.fail = fail
        self.calls: list[dict] = []
        self.config = SimpleNamespace(workspace="bioimage-io")

    async def generate_token(self, config):
        self.calls.append(config)
        if self.fail is not None:
            raise self.fail
        return self.token


@pytest.fixture(autouse=True)
def _ray_is_connected(monkeypatch) -> None:
    monkeypatch.setattr(manager_module.ray, "is_initialized", lambda: True)


def _manager(
    age_days: float,
    *,
    server: _Server | None = None,
    ttl: float = TTL,
    auto_redeploy: bool = False,
    pending: bool = False,
    reported_issued_at: float | None = None,
) -> AppsManager:
    is_deployed = asyncio.Event()
    is_deployed.set()

    manager = object.__new__(AppsManager)
    manager.logger = logging.getLogger("test.renewal")
    manager.server = _Server() if server is None else server
    manager._redeploy_backoff = {}
    manager._missing_from_status = {}
    manager._deleted_pending_redeploy = set()
    manager._identity_warned = set()
    manager._last_controller_recovery = 0.0
    manager._deploy_application = AsyncMock()
    manager._deployed_applications = {
        APP_ID: {
            "is_deployed": is_deployed,
            "artifact_id": "bioimage-io/cellpose3-runner",
            "version": "1.0.0",
            # Default False on purpose: the app that hit this in production was
            # adopted, so the flag was unset and the auto-redeploy filter would
            # have skipped it.
            "auto_redeploy": auto_redeploy,
            "entry_deployment_name": "Entry",
            "built_app": None,
            "deployment_task": None,
            "proxy_service_token_issued_at": time.time() - age_days * DAY,
            "proxy_service_token_ttl_seconds": float(ttl),
            "proxy_actor_name": "actor-self",
        }
    }

    ray_cluster = MagicMock()
    ray_cluster.proxy_actor_name = "actor-self"
    ray_cluster.check_connection = AsyncMock()
    ray_cluster.call_with_reconnect = AsyncMock(
        return_value=SimpleNamespace(applications={})
    )
    handle = ray_cluster.proxy_actor_handle
    handle.get_reported_token_issued_at.remote = AsyncMock(
        return_value=reported_issued_at
    )
    handle.has_pending_token.remote = AsyncMock(return_value=pending)
    handle.has_proxy_token.remote = AsyncMock(return_value=True)
    handle.keep_tokens.remote = AsyncMock(return_value=None)
    handle.set_pending_token.remote = AsyncMock(return_value=None)
    handle.get_serve_instance_details.remote = AsyncMock(return_value={})
    handle.get_replica_identities.remote = AsyncMock(return_value={})
    manager.ray_cluster = ray_cluster
    manager.app_claims = None
    manager.app_builder = MagicMock()
    manager.app_builder.make_download_token = AsyncMock(return_value="for the source")
    # Not due by itself: each test says what it is about.
    now = time.time()
    manager._deployed_applications[APP_ID]["tokens_made_at"] = {PROXY: now, SOURCE: now}
    manager._deployed_applications[APP_ID]["clear_old_tokens_tries"] = 0

    return manager


def _deposits(manager: AppsManager) -> list:
    return (
        manager.ray_cluster.proxy_actor_handle.set_pending_token.remote.await_args_list
    )


@pytest.mark.asyncio
async def test_a_fresh_token_is_left_alone() -> None:
    manager = _manager(age_days=1)
    await manager._renew_proxy_tokens()
    assert manager.server.calls == []
    assert _deposits(manager) == []


@pytest.mark.asyncio
async def test_renewal_happens_at_two_thirds_of_the_ttl() -> None:
    """Early enough to matter: an expired token cannot be exchanged for a fresh
    one, so the margin is the point. Two thirds of 30 days leaves ten."""
    just_before = _manager(age_days=19.9)
    await just_before._renew_proxy_tokens()
    assert just_before.server.calls == [], "renewed too early"

    just_after = _manager(age_days=20.1)
    await just_after._renew_proxy_tokens()
    assert len(just_after.server.calls) == 1, "did not renew at the threshold"


@pytest.mark.asyncio
async def test_the_adopted_app_case_that_broke_production() -> None:
    """16.3 days is cellpose3-runner as measured; 25 is past the threshold."""
    survives = _manager(age_days=16.3)
    await survives._renew_proxy_tokens()
    assert survives.server.calls == []

    renews = _manager(age_days=25)
    await renews._renew_proxy_tokens()
    assert len(_deposits(renews)) == 1
    assert _deposits(renews)[0].kwargs["token"] == RENEWED


@pytest.mark.asyncio
async def test_it_asks_for_the_same_scope_the_proxy_was_given() -> None:
    """A narrower renewal would fail later and elsewhere, when the proxy next
    needs a permission the original token had."""
    manager = _manager(age_days=25)
    await manager._renew_proxy_tokens()
    assert manager.server.calls[0] == {
        "workspace": "bioimage-io",
        "permission": "read_write",
        "expires_in": TTL,
    }


@pytest.mark.asyncio
async def test_the_deposit_carries_the_ttl_so_the_proxy_can_renew_again() -> None:
    """The replica adopts issue time and TTL from the deposit. Without the TTL a
    collected token would inherit whatever the replica last had, and a proxy
    started from a deploy-time value would renew on the wrong schedule."""
    manager = _manager(age_days=25)
    before = time.time()
    await manager._renew_proxy_tokens()
    kwargs = _deposits(manager)[0].kwargs
    assert kwargs["application_id"] == APP_ID
    assert kwargs["ttl_seconds"] == TTL
    assert before <= kwargs["issued_at"] <= time.time()


@pytest.mark.asyncio
async def test_an_uncollected_token_is_not_minted_twice() -> None:
    """Each mint is a live credential. Minting on every tick while a replica is
    slow to collect would leave a trail of valid tokens nothing accounts for."""
    manager = _manager(age_days=25, pending=True)
    await manager._renew_proxy_tokens()
    assert manager.server.calls == []
    assert _deposits(manager) == []


@pytest.mark.asyncio
async def test_the_replicas_own_report_wins_over_the_deploy_time_value() -> None:
    """After one renewal the deploy-time value is 25 days stale. Reading it
    instead of the replica's report would re-mint on every tick forever."""
    manager = _manager(age_days=25, reported_issued_at=time.time() - DAY)
    await manager._renew_proxy_tokens()
    assert manager.server.calls == [], "renewed against a superseded issue time"


@pytest.mark.asyncio
async def test_a_zero_ttl_disables_renewal() -> None:
    manager = _manager(age_days=25, ttl=0)
    await manager._renew_proxy_tokens()
    assert manager.server.calls == []


@pytest.mark.asyncio
async def test_no_hypha_client_yet_is_not_an_error() -> None:
    manager = _manager(age_days=25)
    manager.server = None
    await manager._renew_proxy_tokens()  # must not raise


@pytest.mark.asyncio
async def test_a_failed_mint_is_advisory(caplog) -> None:
    """Days of margin remain, so the next tick can retry. Failing the caller's
    whole pass over a retryable mint would be worse than the expiry it
    prevents."""
    manager = _manager(age_days=25, server=_Server(fail=RuntimeError("hypha down")))
    with caplog.at_level(logging.WARNING, logger="test.renewal"):
        await manager._renew_proxy_tokens()
    assert _deposits(manager) == []
    assert any("hypha down" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_a_failure_reading_the_issue_time_is_advisory() -> None:
    """The warning interpolates the age, which is unknown on this path — an
    unbound local here would turn an advisory failure into a raise."""
    manager = _manager(age_days=25)
    manager.ray_cluster.proxy_actor_handle.get_reported_token_issued_at.remote = (
        AsyncMock(side_effect=RuntimeError("actor gone"))
    )
    await manager._renew_proxy_tokens()  # must not raise


@pytest.mark.asyncio
async def test_one_apps_failure_does_not_stop_the_next() -> None:
    manager = _manager(age_days=25)
    second = dict(manager._deployed_applications[APP_ID])
    manager._deployed_applications["other-app"] = second
    calls = {"n": 0}

    async def flaky(config):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient")
        return RENEWED

    manager.server.generate_token = flaky
    await manager._renew_proxy_tokens()
    assert len(_deposits(manager)) == 1, "a failure on the first app skipped the rest"


# ===== it must not sit behind the auto-redeploy filter =====


@pytest.mark.asyncio
async def test_the_monitor_renews_an_app_that_opted_out_of_auto_redeploy() -> None:
    """``monitor_applications`` returns early when no app has ``auto_redeploy``.
    A token expires either way, and the app that hit this in production was an
    adopted one with the flag unset — so a renewal placed after that filter
    would reach nobody.
    """
    manager = _manager(age_days=25, auto_redeploy=False)
    await manager.monitor_applications()
    assert (
        len(_deposits(manager)) == 1
    ), "monitor_applications skipped renewal for an app with auto_redeploy off"


@pytest.mark.asyncio
async def test_the_monitor_still_renews_when_auto_redeploy_is_on() -> None:
    manager = _manager(age_days=25, auto_redeploy=True)
    await manager.monitor_applications()
    assert len(_deposits(manager)) == 1


# ===== the proxy side: collecting the deposit =====


def _proxy(pending=None, *, handle: bool = True, fail: Exception | None = None):
    inst = object.__new__(ProxyDouble)
    inst.application_id = APP_ID
    inst.workspace = "bioimage-io"
    inst.entry_deployment_ready = True
    inst.proxy_service_token = ORIGINAL
    inst._token_issued_at = time.time() - 25 * DAY
    inst._token_ttl_seconds = float(TTL)
    inst._connection_lost = False
    inst.server = SimpleNamespace()
    inst._registration_absent = False
    inst._replica_id = "replica"

    if handle:
        actor = MagicMock()
        actor.take_pending_token.remote = AsyncMock(
            return_value=pending, side_effect=fail
        )
        inst._proxy_actor_handle = actor
    else:
        inst._proxy_actor_handle = None
    return inst


def _deposit(issued_at: float | None = None, ttl: float = TTL) -> dict:
    return {
        "token": RENEWED,
        "issued_at": time.time() if issued_at is None else issued_at,
        "ttl_seconds": ttl,
    }


@pytest.mark.asyncio
async def test_nothing_waiting_is_a_no_op() -> None:
    inst = _proxy(pending=None)
    await inst._collect_renewed_token()
    assert inst.proxy_service_token == ORIGINAL
    assert inst._connection_lost is False


@pytest.mark.asyncio
async def test_a_waiting_token_is_adopted_with_its_clock() -> None:
    issued = time.time() - 60
    inst = _proxy(pending=_deposit(issued_at=issued, ttl=TTL / 2))
    await inst._collect_renewed_token()
    assert inst.proxy_service_token == RENEWED
    assert inst._token_issued_at == issued
    assert inst._token_ttl_seconds == TTL / 2


@pytest.mark.asyncio
async def test_a_renewed_token_leaves_the_open_connection_alone() -> None:
    """Hypha asks for the token when a client connects, not afterwards. Closing the
    connection would lose the answers of all calls that run, several times a day."""
    inst = _proxy(pending=_deposit())
    inst._next_register_at = 7.0
    await inst._collect_renewed_token()
    assert inst.proxy_service_token == RENEWED
    assert inst._connection_lost is False
    assert inst._next_register_at == 7.0
    # The worker learns at once that this one is new, or it would make more of them.
    report = inst._proxy_actor_handle.report_service_registration.remote
    report.assert_called_once()
    assert report.call_args.kwargs["token_issued_at"] == inst._token_issued_at
    assert report.call_args.kwargs["registered"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("server, lost", [(None, False), (SimpleNamespace(), True)])
async def test_a_proxy_without_a_connection_uses_it_at_once(server, lost) -> None:
    """Such a proxy has been refused with its old token, and waits before it tries again."""
    inst = _proxy(pending=_deposit())
    inst.server, inst._connection_lost = server, lost
    inst._next_register_at = time.time() + 30
    await inst._collect_renewed_token()
    assert inst._next_register_at == 0.0


@pytest.mark.asyncio
async def test_the_token_value_is_never_logged(caplog) -> None:
    """These logs are readable through ``get_app_status``."""
    inst = _proxy(pending=_deposit())
    with caplog.at_level(logging.INFO, logger=pd_module.logger.name):
        await inst._collect_renewed_token()
    assert any("Collected a renewed" in r.getMessage() for r in caplog.records)
    assert all(RENEWED not in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_an_unreachable_actor_keeps_the_working_token() -> None:
    inst = _proxy(fail=RuntimeError("actor gone"))
    await inst._collect_renewed_token()
    assert inst.proxy_service_token == ORIGINAL
    assert (
        inst._connection_lost is False
    ), "a failed collection must not force a rebuild"


@pytest.mark.asyncio
async def test_no_actor_handle_is_not_an_error() -> None:
    """A replica that could not resolve the actor logs that at construction; the
    maintenance loop must still run."""
    inst = _proxy(handle=False)
    await inst._collect_renewed_token()  # must not raise


# ===== the maintenance loop drives it =====


@pytest.mark.asyncio
async def test_the_maintenance_tick_collects() -> None:
    """A collection nothing invokes is the original bug in a new place."""
    inst = _proxy(pending=_deposit())
    inst._flush_usage = lambda: asyncio.sleep(0)
    inst.websocket_service_id = "ws-id"
    inst._next_register_at = 0.0
    inst._registration_lock = asyncio.Lock()
    inst._register_services = lambda: asyncio.sleep(0)
    inst._report_service_registration = lambda ok: None
    inst._probe_due_at = 0.0
    inst._registration_failure = None
    inst._is_permanent_registration_error = lambda e: False

    await inst._maintenance_tick()
    assert (
        inst.proxy_service_token == RENEWED
    ), "_maintenance_tick did not collect; the token would expire untouched"


@pytest.mark.asyncio
async def test_the_maintenance_tick_does_not_raise_on_a_bare_replica() -> None:
    """``_maintenance_tick`` documents that it never raises. The deleted
    renewal constant left its callee raising ``NameError`` on every tick, which
    the loop swallowed into one warning while silently dropping re-registration,
    the reachability probe and usage reporting for the rest of the replica's
    life.
    """
    inst = _proxy(handle=False)
    inst._flush_usage = lambda: asyncio.sleep(0)
    inst.entry_deployment_ready = False
    await inst._maintenance_tick()


# ===== the constant =====


def test_the_renewal_fraction_leaves_real_margin() -> None:
    """Guards the constant itself. Renewing with only hours left would make the
    fix depend on the worker being up at the right moment."""
    margin_days = TTL * (1 - _TOKEN_RENEW_AFTER_FRACTION) / DAY
    assert margin_days >= 7, f"only {margin_days:.1f} days of margin"


@pytest.mark.asyncio
async def test_the_worker_replaces_a_token_that_the_actor_has_lost() -> None:
    """A restart by Ray empties the actor, and a new proxy replica starts with nothing."""
    manager = _manager(age_days=1)
    handle = manager.ray_cluster.proxy_actor_handle
    handle.has_proxy_token.remote.return_value = False
    await manager._renew_proxy_tokens()
    assert handle.keep_tokens.remote.await_count == 2  # one for each token
    assert handle.keep_tokens.remote.await_args.args[0] == APP_ID
    assert len(manager.server.calls) == 1  # the other one comes from the builder
    # The proxy that runs has a token and is not made to connect again.
    assert _deposits(manager) == []


@pytest.mark.asyncio
async def test_an_adopted_app_gets_its_own_actor_refilled_not_the_workers(
    monkeypatch,
) -> None:
    """The regression finding 1 named: an adopted app's proxy reads from the actor of the
    OLDER worker that deployed it. The new worker must refill THAT actor, not its own.
    """
    manager = _manager(age_days=1)
    manager.ray_cluster.proxy_actor_name = "actor-NEW"  # this worker's own
    manager._deployed_applications[APP_ID]["proxy_actor_name"] = "actor-OLD"  # adopted

    old_actor = MagicMock()
    old_actor.has_proxy_token.remote = AsyncMock(return_value=False)  # restarted empty
    old_actor.keep_tokens.remote = AsyncMock(return_value=None)

    import ray

    got = {}

    def _get_actor(name, namespace):
        got["name"] = name
        assert name == "actor-OLD" and namespace == "bioengine"
        return old_actor

    monkeypatch.setattr(ray, "get_actor", _get_actor)

    await manager._renew_proxy_tokens()

    # The OLD actor was refilled; the worker's own was never asked to hold a proxy token.
    assert got["name"] == "actor-OLD"
    assert old_actor.keep_tokens.remote.await_count == 2  # one for each token
    assert old_actor.keep_tokens.remote.await_args.args[0] == APP_ID
    manager.ray_cluster.proxy_actor_handle.keep_tokens.remote.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_legacy_app_without_a_recorded_actor_is_not_refilled() -> None:
    """An app deployed before this token path records no actor name and its proxy still
    carries the token itself; the worker must not try to refill anything for it."""
    manager = _manager(age_days=1)
    manager._deployed_applications[APP_ID]["proxy_actor_name"] = None
    await manager._renew_proxy_tokens()
    manager.ray_cluster.proxy_actor_handle.keep_tokens.remote.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_app_that_is_starting_gets_a_token_too() -> None:
    """Its deployment waits for the proxy, and the proxy waits for this token."""
    manager = _manager(age_days=1)
    manager._deployed_applications[APP_ID]["is_deployed"].clear()
    handle = manager.ray_cluster.proxy_actor_handle
    handle.has_proxy_token.remote.return_value = False
    await manager._renew_proxy_tokens()
    assert handle.keep_tokens.remote.await_count == 2  # one for each token
    assert _deposits(manager) == []


@pytest.mark.asyncio
async def test_an_app_that_is_being_removed_gets_no_token() -> None:
    """Neither for its next replica nor for its running proxy, since both are kept."""
    manager = _manager(age_days=TTL / DAY * 0.9)
    removal = MagicMock()
    removal.done.return_value = False
    manager._deployed_applications[APP_ID]["undeployment_task"] = removal
    handle = manager.ray_cluster.proxy_actor_handle
    handle.has_proxy_token.remote.return_value = False
    await manager._renew_proxy_tokens()
    handle.keep_tokens.remote.assert_not_awaited()
    assert _deposits(manager) == []
    assert manager.server.calls == []

    removal.done.return_value = True  # It failed, so the app still runs.
    await manager._renew_proxy_tokens()
    assert handle.keep_tokens.remote.await_count == 2  # one for each token
    assert len(_deposits(manager)) == 1


@pytest.mark.asyncio
async def test_a_failed_refill_does_not_stop_the_renewal() -> None:
    manager = _manager(age_days=TTL / DAY * 0.9)
    handle = manager.ray_cluster.proxy_actor_handle
    handle.has_proxy_token.remote.side_effect = RuntimeError("the actor restarts")
    await manager._renew_proxy_tokens()
    assert len(_deposits(manager)) == 1


@pytest.mark.asyncio
async def test_an_adopted_app_renews_on_its_own_actor_not_the_workers() -> None:
    """Renewal must deposit on the actor the adopted proxy collects from (its deploying
    version), not the worker's own, or the app loses Hypha at the end of the TTL."""
    manager = _manager(age_days=TTL / DAY * 0.9)  # two-thirds spent -> due
    manager.ray_cluster.proxy_actor_name = "actor-NEW"
    manager._deployed_applications[APP_ID]["proxy_actor_name"] = "actor-OLD"
    old_actor = MagicMock()
    old_actor.has_proxy_token.remote = AsyncMock(return_value=True)
    old_actor.has_pending_token.remote = AsyncMock(return_value=False)
    old_actor.set_pending_token.remote = AsyncMock(return_value=None)
    old_actor.get_reported_token_issued_at.remote = AsyncMock(return_value=None)
    import ray
    import unittest.mock as m

    with m.patch.object(ray, "get_actor", lambda name, namespace: old_actor):
        await manager._renew_proxy_tokens()
    old_actor.set_pending_token.remote.assert_awaited_once()
    manager.ray_cluster.proxy_actor_handle.set_pending_token.remote.assert_not_awaited()


def _kept(manager) -> list:
    actor = manager.ray_cluster.proxy_actor_handle
    return [c.args for c in actor.keep_tokens.remote.await_args_list]


def _made(manager, share_of_life: float) -> None:
    at = time.time() - TTL * share_of_life
    app = manager._deployed_applications[APP_ID]
    app["tokens_made_at"] = {PROXY: at, SOURCE: at}


@pytest.mark.asyncio
async def test_replicas_that_start_later_get_tokens_that_are_valid() -> None:
    manager = _manager(age_days=0)
    _made(manager, 0.6)
    await manager._renew_proxy_tokens()
    assert _kept(manager) == []

    _made(manager, 0.7)
    await manager._renew_proxy_tokens()
    await manager._renew_proxy_tokens()  # and only once
    assert _kept(manager) == [
        (APP_ID, {PROXY: RENEWED}),
        (APP_ID, {SOURCE: "for the source"}),
    ]


@pytest.mark.asyncio
async def test_a_public_app_has_no_token_for_its_source() -> None:
    manager = _manager(age_days=0)
    _made(manager, 1)
    manager.app_builder.make_download_token.return_value = None
    await manager._renew_proxy_tokens()
    await manager._renew_proxy_tokens()
    assert _kept(manager) == [(APP_ID, {PROXY: RENEWED})]
    manager.app_builder.make_download_token.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_token_that_could_not_be_made_is_tried_again_at_the_next_tick() -> None:
    """And not only when the other one is due, hours after the old one has ended."""
    manager = _manager(age_days=0)
    _made(manager, 0.7)
    manager.app_builder.make_download_token.side_effect = [TimeoutError(), "later"]
    for _ in range(3):
        await manager._renew_proxy_tokens()
    assert _kept(manager) == [(APP_ID, {PROXY: RENEWED}), (APP_ID, {SOURCE: "later"})]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, public",
    [
        ("You do not have any permission for workspace: ws", True),
        ("Only admin can generate token.", True),
        ("timed out", False),
    ],
)
async def test_only_a_missing_permission_means_that_the_app_is_public(
    error, public
) -> None:
    builder = object.__new__(AppBuilder)
    builder.logger = logging.getLogger("test.renewal")
    builder.server = _Server(fail=RuntimeError(error))
    if public:
        assert await builder.make_download_token("ws/app", or_raise=True) is None
    else:
        with pytest.raises(RuntimeError):
            await builder.make_download_token("ws/app", or_raise=True)
    assert await builder.make_download_token("ws/app") is None  # a deployment goes on


@pytest.mark.asyncio
@pytest.mark.parametrize("adopted, new", [(True, 2), (False, 0)])
async def test_a_worker_makes_new_ones_for_an_app_it_adopts(adopted, new) -> None:
    """It may have been down for longer than the tokens live."""
    manager = _manager(age_days=0)
    app = manager._deployed_applications[APP_ID]
    del app["tokens_made_at"]
    app["recovered_app"] = adopted
    await manager._renew_proxy_tokens()
    assert len(_kept(manager)) == new


@pytest.mark.asyncio
async def test_an_app_whose_actor_is_gone_says_so_once(monkeypatch, caplog) -> None:
    manager = _manager(age_days=TTL / DAY * 0.9)
    app = manager._deployed_applications[APP_ID]
    app["proxy_actor_name"] = "actor-OLD"

    def gone(name, namespace):
        raise ValueError("Failed to look up actor")

    monkeypatch.setattr(manager_module.ray, "get_actor", gone)
    with caplog.at_level(logging.WARNING, logger="test.renewal"):
        for _ in range(3):
            await manager._renew_proxy_tokens()
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 1 and "actor-OLD" in said[0] and "Deploy it again" in said[0]
    assert "Deploy it again" in manager_module._token_note(app)  # so in the status too
    # Nothing goes to the worker's own actor, where nobody would collect it.
    assert _deposits(manager) == [] and _kept(manager) == []


@pytest.mark.asyncio
async def test_a_slow_lookup_does_not_stop_the_worker(monkeypatch) -> None:
    manager = _manager(age_days=0)
    manager._deployed_applications[APP_ID]["proxy_actor_name"] = "actor-OLD"
    own = manager.ray_cluster.proxy_actor_handle
    monkeypatch.setattr(
        manager_module.ray, "get_actor", lambda name, namespace: time.sleep(0.5) or own
    )
    beats = 0

    async def beat():
        nonlocal beats
        while True:
            await asyncio.sleep(0.01)
            beats += 1

    task = asyncio.create_task(beat())
    await manager._renew_proxy_tokens()
    task.cancel()
    assert beats > 5


def _actors(monkeypatch, *names) -> dict:
    """Ray with these proxy actors, one that is none, and one in another namespace."""
    actors = {name: MagicMock() for name in (*names, "OTHER")}
    for actor in actors.values():
        actor.clear_application_replicas.remote = AsyncMock()
    listed = [{"name": n, "namespace": "bioengine"} for n in actors]
    listed.append({"name": "BIOENGINE_PROXY_ACTOR_x", "namespace": "of somebody else"})
    monkeypatch.setattr(
        manager_module.ray.util, "list_named_actors", lambda all_namespaces: listed
    )
    monkeypatch.setattr(
        manager_module.ray, "get_actor", lambda name, namespace: actors[name]
    )
    return actors


def _cleared(actors) -> list:
    return [
        n for n, a in actors.items() if a.clear_application_replicas.remote.await_count
    ]


OLD, NEW = "BIOENGINE_PROXY_ACTOR_0_1", "BIOENGINE_PROXY_ACTOR_0_2"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "what, cleared",
    [
        ({}, [OLD]),
        ({"recovered_app": True}, []),  # still lives from the actor it came with
        ({"handed_over_to": {"client_id": "w"}}, []),  # of the other worker by now
        ({"handed_over_to": {"client_id": "w", "former": True}}, [OLD]),  # of this one
    ],
)
async def test_a_new_deployment_leaves_no_tokens_in_the_actor_of_the_old_one(
    monkeypatch, what, cleared
) -> None:
    manager = _manager(age_days=0)
    actors = _actors(monkeypatch, OLD, NEW)
    manager.ray_cluster.proxy_actor_name = NEW
    app = manager._deployed_applications[APP_ID]
    app.update({"proxy_actor_name": NEW, "clear_old_tokens_tries": 5, **what})
    app["is_deployed"].clear()
    await manager._renew_proxy_tokens()
    assert _cleared(actors) == []  # A replica of the old one may still start.

    app["is_deployed"].set()
    await manager._renew_proxy_tokens()
    await manager._renew_proxy_tokens()
    assert _cleared(actors) == cleared
    if cleared:
        actors[OLD].clear_application_replicas.remote.assert_awaited_once_with(APP_ID)


@pytest.mark.asyncio
async def test_both_tokens_live_as_long_as_the_one_constant_says() -> None:
    from bioengine.apps.unchanged import RENEWED_TOKEN_LIFE_S

    assert RENEWED_TOKEN_LIFE_S == 12 * 3600
    builder = object.__new__(AppBuilder)
    builder.server = _Server()
    await builder.make_download_token("ws/app")
    assert builder.server.calls[0]["expires_in"] == RENEWED_TOKEN_LIFE_S
    source = Path(builder_module.__file__).read_text()
    assert "proxy_service_token_ttl_seconds = RENEWED_TOKEN_LIFE_S" in source


def test_a_restarted_proxy_reports_the_age_of_its_token_not_of_the_deployment() -> None:
    claims = base64.urlsafe_b64encode(b'{"iat": 500.0}').decode().rstrip("=")
    assert pd_module._issued_at(f"header.{claims}.signature", 1.0) == 500.0
    assert pd_module._issued_at("no such token", 1.0) == 1.0
    assert pd_module._issued_at("a.e30.c", 1.0) == 1.0


def test_the_status_asks_the_actor_of_the_app_for_the_age_of_its_token() -> None:
    """An adopted app reports to the actor of the version that deployed it. Read from the
    worker's own actor, its token looks as old as the deployment, so long since ended.
    """
    tree = ast.parse(Path(manager_module.__file__).read_text())
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_reported_token_issued_at"
    ]
    assert len(calls) == 2
    assert all(len(call.args) == 3 for call in calls)


@pytest.mark.asyncio
async def test_without_a_connection_nothing_asks_ray(monkeypatch) -> None:
    """Such a question starts a second Ray on this computer, for example while the worker
    ends."""
    manager = _manager(age_days=0)
    manager._deployed_applications[APP_ID]["proxy_actor_name"] = "actor-OLD"
    monkeypatch.setattr(manager_module.ray, "is_initialized", lambda: False)
    asked = MagicMock()
    monkeypatch.setattr(manager_module.ray, "get_actor", asked)
    monkeypatch.setattr(manager_module.ray.util, "list_named_actors", asked)
    await manager._renew_proxy_tokens()
    assert await manager._clear_tokens(APP_ID) is False
    asked.assert_not_called()
    app = manager._deployed_applications[APP_ID]
    assert not app.get("proxy_actor_is_gone")  # Not known is not gone.


@pytest.mark.asyncio
async def test_after_a_restart_of_the_actor_both_tokens_are_tried_until_they_are_there() -> (
    None
):
    manager = _manager(age_days=0)
    handle = manager.ray_cluster.proxy_actor_handle
    handle.has_proxy_token.remote.side_effect = [False, True, True]
    manager.app_builder.make_download_token.side_effect = [TimeoutError(), "later"]
    for _ in range(3):
        await manager._renew_proxy_tokens()
    assert _kept(manager) == [(APP_ID, {PROXY: RENEWED}), (APP_ID, {SOURCE: "later"})]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claim, left",
    [
        ({"client_id": "w2", "action": "stop", "silent_for": 1, "former": False}, True),
        (
            {"client_id": "w2", "action": "stop", "silent_for": 9e9, "former": False},
            True,
        ),
        (
            {"client_id": "w2", "action": "deploy", "silent_for": 1, "former": False},
            True,
        ),
        (
            {"client_id": "w2", "action": "deploy", "silent_for": 9e9, "former": False},
            False,
        ),  # it is gone
        (
            {"client_id": "w2", "action": "deploy", "silent_for": 1, "former": True},
            False,
        ),  # this worker
        (None, False),
    ],
)
async def test_no_token_for_an_app_that_another_worker_has_just_taken(
    claim, left
) -> None:
    """Its claim is newer than the last look of the monitor at the claims. That worker
    clears the tokens, and one that is put there afterwards would stay."""
    manager = _manager(age_days=TTL / DAY * 0.9)
    actor = manager.ray_cluster.proxy_actor_handle
    actor.has_proxy_token.remote.return_value = False
    manager.app_claims = MagicMock()
    order = []

    async def made(*args, **kwargs):
        order.append("made")
        return "token"

    async def asked(application_id):
        order.append("asked")
        return claim

    manager._make_proxy_token = made
    manager.app_builder.make_download_token = made
    manager.app_claims.of_another_worker = asked
    await manager._renew_proxy_tokens()
    assert (_kept(manager), _deposits(manager)) == ([], []) or not left
    assert bool(_kept(manager)) is not left and bool(_deposits(manager)) is not left
    # Before, so that none is made for nothing, and after, since making one takes time.
    assert order[:3] == (["asked"] * 2 if left else ["asked", "made", "asked"])


@pytest.mark.asyncio
async def test_another_worker_that_comes_while_the_token_is_made() -> None:
    manager = _manager(age_days=TTL / DAY * 0.9)
    manager.ray_cluster.proxy_actor_handle.has_proxy_token.remote.return_value = False
    manager.app_claims = MagicMock()
    claim = {"client_id": "w2", "action": "stop", "silent_for": 1, "former": False}
    made = []

    async def make(*args, **kwargs):
        made.append("token")
        return "token"

    async def asked(application_id):
        # The question that follows a token is the first to see the stop.
        return claim if made and len(made) % 2 else None

    manager._make_proxy_token = manager.app_builder.make_download_token = make
    manager.app_claims.of_another_worker = asked
    await manager._renew_proxy_tokens()
    assert made and _kept(manager) == []


@pytest.mark.asyncio
async def test_a_failed_stop_by_a_worker_that_is_gone_is_said_once(caplog) -> None:
    manager = _manager(age_days=TTL / DAY * 0.9)
    manager.app_claims = MagicMock()
    manager.app_claims.of_another_worker = AsyncMock(
        return_value={
            "client_id": "w2",
            "action": "stop",
            "silent_for": 9e9,
            "former": False,
        }
    )
    manager._make_proxy_token = AsyncMock()
    with caplog.at_level("WARNING"):
        for _ in range(3):
            await manager._renew_proxy_tokens()
    manager._make_proxy_token.assert_not_awaited()
    said = [m for m in caplog.messages if "the application still runs" in m]
    assert len(said) == 1 and "'w2'" in said[0], caplog.messages
