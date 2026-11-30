"""A failed stop keeps its entry on purpose; pin that the entry also has an EXIT.

When a stop cannot confirm the application gone, the worker keeps the entry: that is what
keeps the application visible to ``get_app_status`` and reachable by ``stop_app`` instead of an
orphan holding resources with no API route to release it. `auto_redeploy` stays off so the
monitor does not redeploy it.

Both of those are right, and together they were also why nothing ever re-checked. Ray Serve
does eventually drop such an application, and the entry then described a state that had stopped
being true: measured on a live external-cluster worker as an ``UNHEALTHY`` entry with zero
deployments 65 minutes after the delete, behind a "marked as deployed but not found in Ray
Serve status" warning every ~4 s — 72% of the worker log's lines and 434 of its 435 WARNINGs.

WHAT THESE ARMS ASSERT, AND WHY IT IS THE APPLICATION LIST. The symptom is a log warning; the
deliverable is the worker's tracked applications. So every arm here reads
``manager._deployed_applications`` — the mapping ``get_app_status`` projects — and never a log
line. An arm on the warning text would pass while the list stayed wrong.

THE THREE WAYS TO GET THIS WRONG, each pinned by its own arm below:

* untrack on elapsed time — that also untracks a slow-but-recovering deploy, which is why the
  adjacent missing-from-status path counts consecutive sweeps and not seconds. Absence has to
  be Ray Serve's own answer, repeated (``test_a_reappearance_resets_the_absence_count``);
* untrack anything absent from Serve — absence during a build is the NORMAL deploy window
  (``test_absent_while_a_build_is_in_flight_stays_tracked``);
* untrack on a failed stop regardless of Serve — the application may still be there, which is
  the whole reason the entry is kept (``test_still_present_in_serve_stays_tracked``).
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bioengine.apps.manager import _MISSING_FROM_STATUS_TOLERANCE, AppsManager

APP_ID = "model-runner-left-behind"
ENTRY = "ModelRunner"
VERSION = "2.11.16"


def _serve_status(app_ids):
    """A ``serve.status()`` stand-in holding exactly ``app_ids``."""
    return SimpleNamespace(
        applications={
            app_id: SimpleNamespace(status=SimpleNamespace(value="RUNNING"))
            for app_id in app_ids
        }
    )


def _make_manager(
    *, stop_left_behind: bool, auto_redeploy: bool = False
) -> AppsManager:
    """A manager tracking one application, as a failed stop would have left it.

    ``auto_redeploy`` defaults to False because that is what the failed-stop path sets, and it
    is load-bearing for this fix: such an entry is never in ``apps_to_redeploy``, so a reconcile
    placed after the monitor's ``if not apps_to_redeploy: return`` would never see the only
    entries it exists for.
    """
    is_deployed = asyncio.Event()
    is_deployed.set()

    manager = object.__new__(AppsManager)
    manager.logger = logging.getLogger("test.reconcile")
    manager.server = None
    manager._redeploy_backoff = {}
    manager._missing_from_status = {}
    manager._deleted_pending_redeploy = set()
    manager._identity_warned = set()
    manager._last_orphan_report = 1e18  # keep the orphan sweep out of these arms
    manager._last_controller_recovery = 1e18

    entry = {
        "is_deployed": is_deployed,
        "artifact_id": "bioimage-io/model-runner",
        "version": VERSION,
        "auto_redeploy": auto_redeploy,
        "entry_deployment_name": ENTRY,
        "built_app": SimpleNamespace(
            spec={"entry_id": f"deployment:{ENTRY}", "classes": {}}
        ),
        "deployment_task": None,
    }
    if stop_left_behind:
        entry["stop_left_behind"] = True
    manager._deployed_applications = {APP_ID: entry}

    ray_cluster = MagicMock()
    ray_cluster.check_connection = AsyncMock()
    ray_cluster.call_with_reconnect = AsyncMock()
    ray_cluster.proxy_actor_handle.get_serve_instance_details.remote = AsyncMock(
        return_value={}
    )
    ray_cluster.proxy_actor_handle.get_replica_identities.remote = AsyncMock(
        return_value={}
    )
    manager.ray_cluster = ray_cluster
    manager._deploy_application = AsyncMock()
    manager._renew_proxy_tokens = AsyncMock()
    return manager


def _tracked(manager: AppsManager) -> list:
    """The worker's own application list — the thing under test."""
    return sorted(manager._deployed_applications)


async def _sweeps(manager: AppsManager, serve_app_ids, n: int) -> None:
    """Run ``n`` monitor sweeps with Serve holding exactly ``serve_app_ids``."""
    manager.ray_cluster.call_with_reconnect.return_value = _serve_status(serve_app_ids)
    for _ in range(n):
        await manager.monitor_applications()
        await asyncio.sleep(0)


def test_the_tolerance_is_finite_and_above_one() -> None:
    # Every count below is expressed in this constant. At 1 the arms would still pass while
    # the code untracked on a single absence, which is the behaviour they exist to forbid.
    assert 1 < _MISSING_FROM_STATUS_TOLERANCE < 100


@pytest.mark.asyncio
async def test_serve_dropping_it_removes_the_entry_from_the_application_list() -> None:
    """Clause 1. The exit that was missing, asserted on the list and not on a log line."""
    manager = _make_manager(stop_left_behind=True)
    assert _tracked(manager) == [APP_ID], "premise: the failed stop kept it"

    # Below the tolerance it must still be tracked: one incomplete status report is not a
    # verdict, and this is the half that stops the fix becoming "untrack on first absence".
    await _sweeps(manager, [], _MISSING_FROM_STATUS_TOLERANCE - 1)
    assert _tracked(manager) == [APP_ID], (
        "absence below the tolerance is not yet Ray Serve's answer; untracking here would "
        "drop an application on a single incomplete status report"
    )

    await _sweeps(manager, [], 1)
    assert _tracked(manager) == [], (
        "Ray Serve has reported it absent on the full tolerance of consecutive sweeps with no "
        "build in flight, so the worker must no longer list it"
    )


@pytest.mark.asyncio
async def test_still_present_in_serve_stays_tracked() -> None:
    """Clause 2. The visibility the retention exists for, kept.

    A change that untracks on a failed delete is worse than the defect it fixes: the
    application then holds its resources with nothing listing it and no route to stop it.
    """
    manager = _make_manager(stop_left_behind=True)
    await _sweeps(manager, [APP_ID], _MISSING_FROM_STATUS_TOLERANCE * 3)
    assert _tracked(manager) == [APP_ID], (
        "Ray Serve still reports the application, which is exactly the case the entry is kept "
        "for — it must stay visible and stoppable"
    )


@pytest.mark.asyncio
async def test_absent_while_a_build_is_in_flight_stays_tracked() -> None:
    """Clause 3. Absence from Serve during a build is the deploy window, not a ghost.

    This is the arm that makes clause 1 and clause 3 compatible: without the in-flight guard,
    "absent from Serve" would untrack an application that is merely coming up.
    """
    manager = _make_manager(stop_left_behind=True)
    # Set through the accessor, not by assigning the backing attribute: it is read lazily
    # under a different name (`_deploying_application_ids`), so writing the name this test
    # guesses would silently mark nothing. Measured while writing this arm — the premise
    # assertion below is what caught it, and is why it stays.
    manager._in_flight_deploys()[APP_ID] = VERSION
    assert manager._in_flight_deploys().get(APP_ID) == VERSION, (
        "premise: the id must actually read as mid-build through the same accessor "
        "get_app_status publishes `updating_to_version` from, or this arm proves nothing"
    )

    await _sweeps(manager, [], _MISSING_FROM_STATUS_TOLERANCE * 3)
    assert _tracked(manager) == [APP_ID], (
        "a build is in flight, so absence from Ray Serve is the normal deploy window; "
        "untracking here would drop an application that is still coming up"
    )


@pytest.mark.asyncio
async def test_an_entry_no_failed_stop_left_behind_is_never_a_candidate() -> None:
    """The scope of the fix: reconciliation only ever considers a stop that failed.

    Without the marker, "absent from Serve" alone would be the condition, and every app in its
    deploy window would be a candidate — the clause-3 hazard, reached from the other side.
    """
    manager = _make_manager(stop_left_behind=False)
    await _sweeps(manager, [], _MISSING_FROM_STATUS_TOLERANCE * 3)
    assert _tracked(manager) == [
        APP_ID
    ], "no failed stop left this entry behind, so reconciliation must not consider it at all"


@pytest.mark.asyncio
async def test_an_unreadable_serve_list_is_not_absence() -> None:
    """ "Cannot tell" is not "gone".

    ``_serve_application_names`` returns None when Serve is unreachable, deliberately distinct
    from an empty set. Reading a broken status call as every application being gone would
    untrack the whole worker during a Serve hiccup.
    """
    manager = _make_manager(stop_left_behind=True)
    manager.ray_cluster.call_with_reconnect = AsyncMock(
        side_effect=RuntimeError("Serve unreachable")
    )
    for _ in range(_MISSING_FROM_STATUS_TOLERANCE * 3):
        # monitor_applications raises on an unreadable Serve further down; the reconcile runs
        # before that and is what this arm is about.
        try:
            await manager.monitor_applications()
        except Exception:
            pass
        await asyncio.sleep(0)
    assert _tracked(manager) == [
        APP_ID
    ], "an unreadable Serve list answers nothing, so it must not be read as absence"


@pytest.mark.asyncio
async def test_a_reappearance_resets_the_absence_count() -> None:
    """Absences must be CONSECUTIVE, not cumulative.

    Counting absences cumulatively would let a flapping application be untracked by summing
    unrelated gaps, each of which Serve answered by showing the app again.
    """
    manager = _make_manager(stop_left_behind=True)
    for _ in range(_MISSING_FROM_STATUS_TOLERANCE * 2):
        await _sweeps(manager, [], _MISSING_FROM_STATUS_TOLERANCE - 1)
        await _sweeps(manager, [APP_ID], 1)  # Serve shows it again
    assert _tracked(manager) == [APP_ID], (
        "every run of absences was broken by Ray Serve reporting the application present, so "
        "no run ever reached the tolerance"
    )


@pytest.mark.asyncio
async def test_a_running_deployment_task_defers_reconciliation() -> None:
    """Something still working on the id is not a settled absence."""
    manager = _make_manager(stop_left_behind=True)

    async def _never() -> None:
        await asyncio.sleep(3600)

    task = asyncio.create_task(_never())
    try:
        manager._deployed_applications[APP_ID]["deployment_task"] = task
        assert not task.done(), "premise: the task must still be running"
        await _sweeps(manager, [], _MISSING_FROM_STATUS_TOLERANCE * 3)
        assert _tracked(manager) == [APP_ID], (
            "a deployment task is still running for this id, so its absence from Serve is not "
            "settled and the entry must stay"
        )
    finally:
        task.cancel()
