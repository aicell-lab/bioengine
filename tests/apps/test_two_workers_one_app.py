"""Two workers on one Ray cluster do not undo each other's deployments.

While a worker is replaced, the old and the new one run side by side. Each deleted the
version that the other had deployed: 4 to 5 interruptions instead of one.
"""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import bioengine.apps.app_claims as claims_module
from bioengine.apps.app_claims import WORKER_SILENT_AFTER_S, AppClaims
from tests.apps.test_auto_redeploy_gives_up import (
    APP_ID,
    VERSION,
    _make_manager,
    _serve_status,
)
from tests.apps.test_update_says_it_is_in_progress import APP_ID as UPDATED_APP
from tests.apps.test_update_says_it_is_in_progress import SERVE_EMPTY, _Harness


class _Store:
    """The key-value store of the Ray head."""

    def __init__(self):
        self.data = {}
        self.broken = False

    def _check(self):
        if self.broken:
            raise ConnectionError("no answer")

    def _internal_kv_put(self, key, value, overwrite=True, namespace=None):
        self._check()
        existed = key in self.data
        if overwrite or not existed:
            self.data[key] = value
        return existed

    def _internal_kv_get(self, key, namespace=None):
        self._check()
        return self.data.get(key)

    def _internal_kv_del(self, key, namespace=None):
        self._check()
        self.data.pop(key, None)

    def _internal_kv_list(self, prefix, namespace=None):
        self._check()
        return [key for key in list(self.data) if key.startswith(prefix)]


@pytest.fixture
def store(monkeypatch):
    store = _Store()
    monkeypatch.setattr(claims_module, "internal_kv", store)
    return store


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(value=1000.0)
    fake = SimpleNamespace(monotonic=lambda: now.value)
    monkeypatch.setattr(claims_module, "time", fake)
    return now


def _claims(name, workspace="ws"):
    claims = AppClaims(logging.getLogger("test.claims"))
    claims.workspace, claims.client_id = workspace, name
    return claims


# --- the claims -------------------------------------------------------------------------


async def test_the_last_claim_counts(store):
    old, new = _claims("old"), _claims("new")
    assert await old.of_another_worker("app") is None
    await old.claim("app", "deploy", "1")
    await new.claim("app", "deploy", "2")

    claim = await old.of_another_worker("app")
    assert (claim["client_id"], claim["version"], claim["alive"]) == ("new", "2", True)
    assert await new.of_another_worker("app") is None

    await old.claim("app", "deploy", "1")
    assert await old.of_another_worker("app") is None
    assert (await new.of_another_worker("app"))["client_id"] == "old"


async def test_a_worker_started_again_under_its_name_is_another_worker(store):
    before, after = _claims("same"), _claims("same")
    await before.claim("app", "deploy", "1")
    assert (await after.of_another_worker("app"))["client_id"] == "same"


async def test_apps_and_workspaces_are_kept_apart(store):
    old = _claims("old")
    await _claims("new").claim("app-2", "deploy")
    await _claims("new", workspace="other").claim("app", "deploy")
    assert await old.of_another_worker("app") is None


async def test_claims_at_the_same_time_get_different_numbers(store, monkeypatch):
    """Both see the same last number; the store gives the next one to the first."""
    old, new = _claims("old"), _claims("new")
    await old.claim("app", "deploy", "1")
    listed = store._internal_kv_list
    before = listed(b"claim/")
    monkeypatch.setattr(store, "_internal_kv_list", lambda *args, **kwargs: before)
    await old.claim("app", "deploy", "1")
    await new.claim("app", "deploy", "2")
    monkeypatch.setattr(store, "_internal_kv_list", listed)
    assert (await old.of_another_worker("app"))["client_id"] == "new"


async def test_old_claims_do_not_pile_up(store):
    for _ in range(20):
        await _claims("w").claim("app", "deploy")
    assert len(store._internal_kv_list(b"claim/")) == 1


async def test_a_silent_worker_is_gone_after_a_while(store, clock):
    old, new = _claims("old"), _claims("new")
    await new.claim("app", "deploy", "2")
    assert (await old.of_another_worker("app"))["alive"]
    clock.value += WORKER_SILENT_AFTER_S - 1
    assert (await old.of_another_worker("app"))["alive"]
    clock.value += 1
    assert not (await old.of_another_worker("app"))["alive"]
    await new.beat()  # it was only slow
    assert (await old.of_another_worker("app"))["alive"]


async def test_a_worker_that_leaves_is_gone_at_once(store):
    old, new = _claims("old"), _claims("new")
    await new.claim("app", "deploy", "2")
    await new.leave()
    assert not (await old.of_another_worker("app"))["alive"]


async def test_a_broken_store_means_no_claim_and_one_warning(store, caplog):
    claims = _claims("old")
    await _claims("new").claim("app", "deploy", "2")
    store.broken = True
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            await claims.claim("app", "deploy")
            assert await claims.of_another_worker("app") is None
        await claims.leave()
    assert len(caplog.records) == 1


async def test_a_store_that_does_not_answer_is_not_waited_for(store, monkeypatch):
    monkeypatch.setattr(claims_module, "_STORE_TIMEOUT_S", 0.05)

    async def never(*args):
        await asyncio.sleep(60)

    monkeypatch.setattr(claims_module.asyncio, "to_thread", never)
    async with asyncio.timeout(5):
        assert await _claims("old").of_another_worker("app") is None


# --- the monitor ------------------------------------------------------------------------


def _manager(store, state):
    """The old worker. Ray Serve reports the application in this state, or not at all."""
    manager = _make_manager()
    manager.app_claims = _claims("old")
    manager.deleted = []
    status = _serve_status(state or "RUNNING")
    if state is None:
        status.applications = {"another": status.applications[APP_ID]}

    async def call(function, *args):
        if function.__name__ == "delete":
            manager.deleted.append(args[0])
            return None
        return status

    manager.ray_cluster.call_with_reconnect = call
    # A replica runs, and it has loaded another version than this worker deployed.
    manager._verify_running_identities = AsyncMock(return_value=("2", False, None))
    manager._renew_proxy_tokens = AsyncMock()
    manager._check_proxy_registrations = AsyncMock()
    manager._report_orphans_if_due = AsyncMock()
    manager._reconcile_stops_left_behind = AsyncMock()
    manager._serve_keeps_failing = lambda *args: None
    manager._serve_cannot_repair = lambda *args: "it is broken"
    return manager


async def _ticks(manager, count):
    for _ in range(count):
        await manager.monitor_applications()
        await asyncio.sleep(0)
    return manager.deleted, manager._deploy_application.await_count


STATES = ["RUNNING", "UNHEALTHY", "DEPLOY_FAILED", None]


@pytest.mark.parametrize("state", STATES)
async def test_an_app_of_another_worker_is_left_alone(store, state):
    manager = _manager(store, state)
    await _claims("new").claim(APP_ID, "deploy", "2")
    assert await _ticks(manager, 6) == ([], 0)


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("reason", ["no claim", "own claim", "broken store"])
async def test_otherwise_it_is_repaired_as_before(store, state, reason):
    manager = _manager(store, state)
    if reason == "own claim":
        await _claims("new").claim(APP_ID, "deploy", "2")
        await manager.app_claims.claim(APP_ID, "deploy", VERSION)
    if reason == "broken store":
        await _claims("new").claim(APP_ID, "deploy", "2")
        store.broken = True
    deleted, deployed = await _ticks(manager, 4)
    assert (deleted != []) is (state == "RUNNING")
    assert (deployed > 0) is (state != "RUNNING")


@pytest.mark.parametrize("state", STATES)
async def test_after_a_dead_worker_only_a_broken_app_is_touched(store, state):
    """What it deployed still serves, so its version is no reason to delete it."""
    manager = _manager(store, state)
    new = _claims("new")
    await new.claim(APP_ID, "deploy", "2")
    await new.leave()
    deleted, deployed = await _ticks(manager, 4)
    assert deleted == []
    assert (deployed > 0) is (state != "RUNNING")


async def test_a_lost_controller_is_restored_by_one_worker(store):
    manager = _manager(store, None)
    manager._last_controller_recovery = 0.0
    await _claims("new").claim(APP_ID, "deploy", "2")
    await manager._recover_from_controller_loss([APP_ID])
    await asyncio.sleep(0)
    assert manager._deploy_application.await_count == 0


async def test_an_app_stopped_by_another_worker_stays_stopped(store):
    manager = _manager(store, None)
    await _claims("new").claim(APP_ID, "stop")
    assert await _ticks(manager, 5) == ([], 0)
    assert APP_ID not in manager._deployed_applications


async def test_an_app_that_another_worker_is_stopping_is_still_listed(store):
    manager = _manager(store, "RUNNING")
    await _claims("new").claim(APP_ID, "stop")
    assert await _ticks(manager, 5) == ([], 0)
    assert APP_ID in manager._deployed_applications


# --- deploy and status ------------------------------------------------------------------


async def test_the_claim_comes_before_the_delete(store):
    """In the time without the application, the other worker must know already."""
    harness = _Harness(gate="delete")
    harness.m.app_claims = _claims("new")
    old = _claims("old")
    future = harness.start()
    try:
        await asyncio.wait_for(harness.reached.wait(), timeout=5)
        assert (await old.of_another_worker(UPDATED_APP))["client_id"] == "new"
    finally:
        await harness.finish(future)


async def _status(claim, serve):
    harness = _Harness(gate="build")
    harness.m._in_flight_deploys = lambda: {}
    harness.m._verify_running_identities = AsyncMock(return_value=("9", True, False))
    entry = harness.m._deployed_applications[UPDATED_APP]
    if claim:
        entry["handed_over_to"] = claim
    details = {"status": "RUNNING", "message": "", "deployments": {}}
    applications = {"applications": {UPDATED_APP: details}} if serve else SERVE_EMPTY
    return entry["version"], await harness.status(applications)


async def test_the_status_names_the_worker_and_its_version():
    claim = {"client_id": "new", "version": "9", "action": "deploy", "alive": True}
    _, status = await _status(claim, serve=True)
    assert (status["status"], status["version"]) == ("RUNNING", "9")
    assert status["handed_over_to"] == "new" and "'new'" in status["message"]
    assert status["code_verified"] is None

    _, status = await _status(claim, serve=False)
    assert status["status"] == "DEPLOYING"  # not UNHEALTHY: the other one is at it


async def test_the_status_without_another_worker_is_as_before():
    version, status = await _status(None, serve=True)
    assert status["version"] == version and status["handed_over_to"] is None
    _, status = await _status(None, serve=False)
    assert status["status"] == "UNHEALTHY"

    gone = {"client_id": "new", "version": "9", "action": "deploy", "alive": False}
    _, status = await _status(gone, serve=False)
    assert status["status"] == "UNHEALTHY" and status["handed_over_to"] is None
