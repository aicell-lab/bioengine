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
from bioengine.apps.app_claims import (
    KEEP_VERSION_FOR_S,
    WORKER_SILENT_AFTER_S,
    AppClaims,
)
from tests.apps.test_auto_redeploy_gives_up import (
    APP_ID,
    VERSION,
    _make_manager,
    _serve_status,
)
from tests.apps.test_update_says_it_is_in_progress import APP_ID as UPDATED_APP
from tests.apps.test_update_says_it_is_in_progress import (
    ARTIFACT_ID,
    NEW,
    OLD,
    SERVE_EMPTY,
    _Harness,
)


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
    assert (claim["client_id"], claim["version"]) == ("new", "2")
    assert claim["silent_for"] < WORKER_SILENT_AFTER_S
    assert await new.of_another_worker("app") is None

    await old.claim("app", "deploy", "1")
    assert await old.of_another_worker("app") is None
    assert (await new.of_another_worker("app"))["client_id"] == "old"


async def test_the_claim_of_a_former_process_of_this_worker_is_marked(store):
    before, after = _claims("same"), _claims("same")
    await before.claim("app", "deploy", "1")
    await _claims("other").claim("theirs", "deploy", "1")
    # It counts like the claim of another worker, but the status does not name it.
    claim = await after.of_another_worker("app")
    assert (claim["client_id"], claim["former"]) == ("same", True)
    assert (await after.of_another_worker("theirs"))["former"] is False


async def test_a_newer_process_under_the_same_name_is_another_worker(store):
    """Two workers can have one fixed client id while one of them is replaced."""
    old, new = _claims("same"), _claims("same")
    await old.claim("app", "deploy", "1")
    await new.claim("app", "deploy", "2")
    claim = await old.of_another_worker("app")
    assert (claim["version"], claim["former"]) == ("2", False)
    assert await new.of_another_worker("app") is None
    # What the old one does after the start of the new one is no former claim.
    await old.claim("app", "deploy", "3")
    claim = await new.of_another_worker("app")
    assert (claim["version"], claim["former"]) == ("3", False)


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


async def test_silence_is_counted_from_the_last_sign_of_life(store, clock):
    old, new = _claims("old"), _claims("new")
    await new.claim("app", "deploy", "2")
    for seconds in (0, 50, 700):
        clock.value = 1000.0 + seconds
        assert (await old.of_another_worker("app"))["silent_for"] == seconds
    await new.beat()  # it was only slow
    assert (await old.of_another_worker("app"))["silent_for"] == 0


async def test_a_worker_that_leaves_is_gone_at_once(store):
    old, new = _claims("old"), _claims("new")
    await new.claim("app", "deploy", "2")
    await new.leave()
    assert (await old.of_another_worker("app"))["silent_for"] == float("inf")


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
    manager._last_controller_recovery = float("inf")  # Serve is there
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
    # So that it can still be dropped, see below.
    assert all(c.kwargs["repair"] for c in manager._deploy_application.mock_calls)


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if "own version" in r.getMessage()]


@pytest.mark.parametrize("state", STATES)
async def test_after_a_normal_end_this_worker_puts_its_version_back(
    store, state, caplog
):
    """Otherwise the version of a worker that was replaced would stay for good."""
    manager = _manager(store, state)
    new = _claims("new")
    await new.claim(APP_ID, "deploy", "2")
    assert await _ticks(manager, 3) == ([], 0)
    await new.leave()
    deleted, deployed = await _ticks(manager, 4)
    assert (deleted != []) is (state == "RUNNING")
    assert (deployed > 0) is (state != "RUNNING")
    assert "handed_over_to" not in manager._deployed_applications[APP_ID]
    [warning] = _warnings(caplog)
    assert "'2'" in warning and f"'{VERSION}'" in warning


@pytest.mark.parametrize("state", STATES)
async def test_after_a_crash_a_running_version_is_kept_for_a_while(
    store, clock, state, caplog
):
    """The crashed worker may be started again. A broken application cannot wait."""
    manager = _manager(store, state)
    entry = manager._deployed_applications[APP_ID]
    await _claims("new").claim(APP_ID, "deploy", "2")
    assert await _ticks(manager, 1) == ([], 0)

    clock.value += WORKER_SILENT_AFTER_S
    deleted, deployed = await _ticks(manager, 4)
    assert deleted == []
    assert (deployed > 0) is (state != "RUNNING")
    assert entry["version_kept"]["version"] == "2"
    assert len(_warnings(caplog)) == 1

    if state == "RUNNING":
        clock.value += KEEP_VERSION_FOR_S - WORKER_SILENT_AFTER_S - 1
        assert await _ticks(manager, 2) == ([], 0)
        clock.value += 1
        assert (await _ticks(manager, 1))[0] == [APP_ID]
        assert "version_kept" not in entry
        assert "has ended" in _warnings(caplog)[1]


async def test_a_crashed_worker_that_is_started_again_takes_over(store, clock):
    manager = _manager(store, "RUNNING")
    await _claims("new").claim(APP_ID, "deploy", "2")
    await _ticks(manager, 1)
    clock.value += WORKER_SILENT_AFTER_S
    await _ticks(manager, 1)
    await _claims("new").claim(APP_ID, "deploy", "2")
    assert await _ticks(manager, 2) == ([], 0)
    entry = manager._deployed_applications[APP_ID]
    assert "handed_over_to" in entry and "version_kept" not in entry


@pytest.mark.parametrize("how", ["store failed for a moment", "repair in flight"])
async def test_the_last_claim_of_a_worker_that_ends_does_not_stay(store, how):
    """This worker has the pin that shall stay. The other one gets the last claim."""
    manager = _manager(store, "RUNNING")
    mine, other = manager.app_claims, _claims("other")
    await other.claim(APP_ID, "deploy", "1")
    await mine.claim(APP_ID, "deploy", VERSION)
    if how == "store failed for a moment":
        store.broken = True
        assert await other.of_another_worker(APP_ID) is None  # as if it were alone
        store.broken = False
    await other.claim(APP_ID, "deploy", "1")
    assert await _ticks(manager, 2) == ([], 0)
    await other.leave()
    assert (await _ticks(manager, 1))[0] == [APP_ID]


@pytest.mark.parametrize("change", [{"auto_redeploy": False}, {"built_app": None}])
async def test_nothing_is_announced_that_this_worker_cannot_do(store, change, caplog):
    manager = _manager(store, "RUNNING")
    manager._deployed_applications[APP_ID].update(change)
    new = _claims("new")
    await new.claim(APP_ID, "deploy", "2")
    await _ticks(manager, 1)
    await new.leave()
    assert await _ticks(manager, 2) == ([], 0)
    assert _warnings(caplog) == []


async def test_a_repair_is_dropped_if_another_worker_was_faster(store):
    """The other one claims the application after the monitor has found it broken."""
    manager = _manager(store, "RUNNING")
    del manager._deploy_application
    manager.app_builder = SimpleNamespace(submit=AsyncMock())
    await _claims("new").claim(APP_ID, "deploy", "2")
    async with asyncio.timeout(5):
        await manager._deploy_application(APP_ID, repair=True)
    assert manager.app_builder.submit.await_count == 0
    assert manager._deployed_applications[APP_ID]["is_deployed"].is_set()
    # One that somebody asked for is not.
    task = asyncio.create_task(manager._deploy_application(APP_ID))
    await asyncio.sleep(0.2)  # it goes on to wait for the service of the application
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert manager.app_builder.submit.await_count == 1
    assert await manager.app_claims.of_another_worker(APP_ID) is None


async def test_an_app_without_repairs_is_handed_over_too(store):
    manager = _manager(store, "RUNNING")
    entry = manager._deployed_applications[APP_ID]
    entry["auto_redeploy"] = False
    new = _claims("new")
    await new.claim(APP_ID, "deploy", "2")
    assert await _ticks(manager, 1) == ([], 0)
    assert entry["handed_over_to"]["client_id"] == "new"
    await new.claim(APP_ID, "stop")
    manager._serve_application_names = AsyncMock(return_value=set())
    await _ticks(manager, 1)
    assert APP_ID not in manager._deployed_applications


async def test_a_lost_controller_is_restored_by_one_worker(store):
    manager = _manager(store, None)
    manager._last_controller_recovery = 0.0
    await _claims("new").claim(APP_ID, "deploy", "2")
    await manager._recover_from_controller_loss([APP_ID])
    await asyncio.sleep(0)
    assert manager._deploy_application.await_count == 0


@pytest.mark.parametrize("leaves", [False, True])
async def test_an_app_stopped_by_another_worker_stays_stopped(store, leaves):
    manager = _manager(store, None)
    new = _claims("new")
    await new.claim(APP_ID, "stop")
    if leaves:
        await new.leave()
    assert await _ticks(manager, 5) == ([], 0)
    assert APP_ID not in manager._deployed_applications


async def test_an_unreadable_serve_does_not_mean_that_the_app_is_stopped(store):
    manager = _manager(store, None)
    manager._serve_application_names = AsyncMock(return_value=None)
    await _claims("new").claim(APP_ID, "stop")
    assert await _ticks(manager, 5) == ([], 0)
    assert APP_ID in manager._deployed_applications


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


@pytest.mark.parametrize(
    "claim, deleted",
    [
        (None, True),  # OLD runs here, NEW is asked for
        ({"version": NEW, "artifact_id": ARTIFACT_ID}, False),
        ({"version": NEW, "artifact_id": "ws/another"}, True),
        ({"version": OLD, "artifact_id": ARTIFACT_ID}, True),
    ],
)
@pytest.mark.parametrize("field", ["handed_over_to", "version_kept"])
async def test_an_update_deletes_only_an_app_that_runs_something_else(
    store, claim, deleted, field
):
    harness = _Harness(gate="none")
    entry = harness.m._deployed_applications[UPDATED_APP]
    entry["source_signature"] = "of the version that this worker deployed"
    build = harness.m.app_builder.build

    async def build_with_signature(**kwargs):
        app = await build(**kwargs)
        app.metadata["source_signature"] = "of the version that is asked for"
        return app

    harness.m.app_builder.build = build_with_signature
    if claim:
        entry[field] = claim
    await asyncio.wait_for(harness.start(), timeout=5)
    calls = [c.args[0] for c in harness.m.ray_cluster.call_with_reconnect.mock_calls]
    assert ("delete" in [c.__name__ for c in calls]) is deleted


async def test_a_restarted_worker_does_not_hand_over_to_its_former_self(store):
    manager = _manager(store, "RUNNING")
    before = _claims("old")
    await before.claim(APP_ID, "deploy", VERSION)
    await before.leave()
    await _ticks(manager, 1)
    assert "handed_over_to" not in manager._deployed_applications[APP_ID]


async def _status(claim, serve, field="handed_over_to"):
    harness = _Harness(gate="build")
    harness.m._in_flight_deploys = lambda: {}
    harness.m._verify_running_identities = AsyncMock(return_value=("9", True, False))
    entry = harness.m._deployed_applications[UPDATED_APP]
    if claim:
        entry[field] = claim
    details = {"status": "RUNNING", "message": "", "deployments": {}}
    applications = {"applications": {UPDATED_APP: details}} if serve else SERVE_EMPTY
    return entry["version"], await harness.status(applications)


async def test_the_status_names_the_worker_and_its_version():
    claim = {"client_id": "new", "version": "9", "action": "deploy"}
    _, status = await _status(claim, serve=True)
    assert (status["status"], status["version"]) == ("RUNNING", "9")
    assert status["handed_over_to"] == "new" and "'new'" in status["message"]
    assert status["code_verified"] is None

    _, status = await _status(claim, serve=False)
    assert status["status"] == "DEPLOYING"  # not UNHEALTHY: the other one is at it


async def test_the_status_says_that_another_worker_is_stopping_the_app():
    claim = {"client_id": "new", "version": "", "action": "stop"}
    version, status = await _status(claim, serve=True)
    assert status["version"] == version
    assert "'new' is stopping the application" in status["message"]
    assert "has deployed" not in status["message"]


@pytest.mark.parametrize("serve, status", [(True, "RUNNING"), (False, "UNHEALTHY")])
async def test_the_status_does_not_name_a_former_process(serve, status):
    claim = {"client_id": "me", "version": "9", "action": "deploy", "former": True}
    _, found = await _status(claim, serve=serve)
    assert found["handed_over_to"] is None and "'me'" not in found["message"]
    assert (found["status"], found["version"]) == (status, "9")


async def test_the_status_without_another_worker_is_as_before():
    version, status = await _status(None, serve=True)
    assert status["version"] == version and status["handed_over_to"] is None
    _, status = await _status(None, serve=False)
    assert status["status"] == "UNHEALTHY"


async def test_the_status_says_that_the_pin_is_not_what_runs():
    claim = {"client_id": "new", "version": "9", "action": "deploy"}
    own, status = await _status(claim, serve=True, field="version_kept")
    assert status["version"] == "9" and status["handed_over_to"] is None
    assert "no sign of life" in status["message"] and f"'{own}'" in status["message"]
