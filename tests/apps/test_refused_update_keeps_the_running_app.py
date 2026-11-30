"""A redeploy must not destroy the running application before it is admitted.

``deploy_app`` used to call ``serve.delete`` on the old application and only THEN run
``_check_resources``. An update that over-requested therefore raised with the old application
already gone and no new one created — the worst shape an update can have: destructive, then
unsuccessful. Reproduced on a live single-machine worker: the refused update raised, the old
application reported ``NOT_STARTED``, and nothing restored it within three minutes.

The ordering was justified in a comment as releasing the old application's reservation before free
capacity was measured. That was stale: ``_check_resources`` already credits this application's own
per-node reservation on an update. Measured live — one application holding 8 of 10 CPUs, updated to
ask for 9, was ADMITTED, which is only possible if its own 8 were credited back. The delete was
never what made an in-place update fit.

So admission now runs first. These arms pin both halves, and both fail on the old order.
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from ray import serve

from bioengine.apps.manager import AppsManager

WORKSPACE = "bioimage-io"
ARTIFACT_ID = f"{WORKSPACE}/nuclei-seg"
APP_ID = "nuclei-seg"
CONTEXT = {"user": {"id": "u-1", "email": "u@lab.test"}}
OLD_VERSION = "1.0.0"
NEW_VERSION = "1.0.1"

# What the running application reserves. The point of the fix is that this is still readable when
# admission runs, because nothing has been torn down yet.
OLD_RESOURCES = {"num_cpus": 8, "num_gpus": 0, "memory": 0}
NEW_RESOURCES = {"num_cpus": 9, "num_gpus": 0, "memory": 0}


def _fake_app(version, resources):
    return SimpleNamespace(
        metadata={
            "name": "Nuclei Seg",
            "description": "Segment nuclei.",
            "version": version,
            "application_kwargs": {},
            "application_env_vars": {},
            "resources": resources,
            "authorized_users": {"*": ["*"]},
            "available_methods": ["segment"],
            "deployed_by_worker_client_id": "client-1",
            "proxy_service_token_issued_at": 0.0,
            "proxy_service_token_ttl_seconds": 3600,
            # Differs from the running application's, so `content_changed` is True and the delete
            # branch is the one under test. A config-only update takes the in-place serve.run path
            # and never deletes, which would make these arms pass while testing nothing.
            "source_signature": f"sig-{version}",
        },
        spec={"classes": {}},
        scaling={},
    )


def _make_manager(timeline: list, *, refuse: bool):
    """An ``AppsManager`` driven through the real ``deploy_app``.

    ``timeline`` records the order of the two operations that matter, so the arms assert the
    ORDER rather than merely that both happened.
    """
    manager = object.__new__(AppsManager)
    manager.logger = logging.getLogger("test.refused_update")
    manager.admin_users = ["*"]
    manager._deployment_lock = asyncio.Lock()
    manager._check_initialized = lambda: None
    manager.server = MagicMock()
    manager.server.config.workspace = WORKSPACE

    manager.artifact_manager = MagicMock()
    manager.artifact_manager.read = AsyncMock(
        return_value={
            "versions": [
                {"version": OLD_VERSION, "created_at": 1},
                {"version": NEW_VERSION, "created_at": 2},
            ]
        }
    )

    async def _call_with_reconnect(fn, *args, **kwargs):
        if fn is serve.delete:
            timeline.append(("delete", args[0] if args else None))
        return None

    manager.ray_cluster = MagicMock()
    manager.ray_cluster.check_connection = AsyncMock()
    manager.ray_cluster.call_with_reconnect = AsyncMock(
        side_effect=_call_with_reconnect
    )

    async def _build(*, version, **_kwargs):
        return _fake_app(version or NEW_VERSION, NEW_RESOURCES)

    manager.app_builder = SimpleNamespace(build=_build)

    async def _check(*, application_id, required_resources, proxy_memory_in_gb=None):
        # Record what admission could SEE. The old reservation still being here is the whole
        # reason the check does not need the delete to have happened first.
        entry = manager._deployed_applications.get(application_id) or {}
        timeline.append(("check", dict(entry.get("application_resources") or {})))
        if refuse:
            raise ValueError(
                f"Insufficient resources for '{application_id}': {required_resources}"
            )
        return None

    manager._check_resources = _check
    manager._cancel_deployment_process = AsyncMock()
    manager._deploy_application = AsyncMock()
    manager._generate_application_id = AsyncMock(return_value="wandering-cloud-1234")

    deployed_event = asyncio.Event()
    deployed_event.set()
    manager._deployed_applications = {
        APP_ID: {
            "started_at": 0.0,
            "version": OLD_VERSION,
            "artifact_id": ARTIFACT_ID,
            "application_kwargs": {},
            "application_env_vars": {},
            "application_resources": OLD_RESOURCES,
            "source_signature": f"sig-{OLD_VERSION}",
            "hypha_token": "tok",
            "disable_gpu": False,
            "max_ongoing_requests": 10,
            "proxy_memory_in_gb": 0.5,
            "auto_redeploy": False,
            "debug": False,
            "scaling": {},
            "is_deployed": deployed_event,
        }
    }
    return manager


@pytest.mark.asyncio
async def test_a_refused_update_does_not_delete_the_running_application() -> None:
    timeline: list = []
    manager = _make_manager(timeline, refuse=True)

    with pytest.raises(ValueError):
        await manager.deploy_app(
            context=CONTEXT,
            artifact_id=ARTIFACT_ID,
            application_id=APP_ID,
            version=NEW_VERSION,
        )

    deletes = [op for op in timeline if op[0] == "delete"]
    assert not deletes, (
        "The refused update deleted the running application before admission refused it: "
        f"timeline={timeline}. That leaves the caller with no application at all, which is "
        "strictly worse than a rejected update."
    )

    entry = manager._deployed_applications[APP_ID]
    assert (
        entry["version"] == OLD_VERSION
    ), "the refused update moved the recorded version off the one still serving"
    assert entry["is_deployed"].is_set(), (
        "`is_deployed` was cleared for an application that was never torn down, so the monitor "
        "loop is told a healthy application is not deployed"
    )


@pytest.mark.asyncio
async def test_admission_sees_the_old_reservation_so_an_in_place_GROWTH_is_still_admitted() -> (
    None
):
    timeline: list = []
    manager = _make_manager(timeline, refuse=False)

    await manager.deploy_app(
        context=CONTEXT,
        artifact_id=ARTIFACT_ID,
        application_id=APP_ID,
        version=NEW_VERSION,
    )
    task = manager._deployed_applications[APP_ID].get("deployment_task")
    if task is not None:
        await asyncio.gather(task, return_exceptions=True)

    kinds = [op[0] for op in timeline]
    assert "check" in kinds and "delete" in kinds, f"timeline={timeline}"
    assert kinds.index("check") < kinds.index(
        "delete"
    ), f"admission must run before the delete; timeline={timeline}"

    # The reason the order is safe: at admission time the old reservation is still recorded, so
    # `_check_resources` can credit it and an update that only fits once the old replicas go is
    # still admitted WITHOUT deleting them first. If this were empty, swapping the order would
    # have broken in-place growth.
    seen = next(op[1] for op in timeline if op[0] == "check")
    assert seen == OLD_RESOURCES, (
        "admission could not see the running application's own reservation, so crediting it back "
        f"is impossible and in-place growth would be refused; saw {seen!r}"
    )


@pytest.mark.asyncio
async def test_an_ADMITTED_update_still_deletes_so_replicas_reload_the_new_source() -> (
    None
):
    # The guard on the fix itself: moving admission earlier must not drop the delete, or a
    # content change would quietly keep serving the old module on a reused replica.
    timeline: list = []
    manager = _make_manager(timeline, refuse=False)

    await manager.deploy_app(
        context=CONTEXT,
        artifact_id=ARTIFACT_ID,
        application_id=APP_ID,
        version=NEW_VERSION,
    )
    task = manager._deployed_applications[APP_ID].get("deployment_task")
    if task is not None:
        await asyncio.gather(task, return_exceptions=True)

    assert [op for op in timeline if op[0] == "delete"] == [
        ("delete", APP_ID)
    ], f"an admitted content change must still delete exactly once; timeline={timeline}"


# ── the premise, driven through the REAL admission check ──────────────────────
#
# The arm above asserts the ORDER and that the entry is visible, but it stubs `_check_resources`.
# That is not enough and a review proved it by mutation: with the per-node CPU credit deleted from
# `_check_resources`, every arm above still passed, because a stub that always admits makes
# "admitted" true by construction. The arms below run the REAL function, so the credit is the only
# thing that can make them pass.


def _manager_for_real_check(
    *,
    total_cpu: float = 10,
    used_cpu: float = 0,
    total_gpu: float = 0,
    used_gpu: float = 0,
    total_memory: float = 64 * 1024**3,
    used_memory: float = 0,
    holding=None,
):
    """A manager with just enough state for the real ``_check_resources``.

    One node, single-machine, so per-node and aggregate coincide and the only variable is whether
    this application's own reservation is credited back.
    """
    manager = object.__new__(AppsManager)
    manager.logger = logging.getLogger("test.real_check")
    ready = asyncio.Event()
    ready.set()
    manager.ray_cluster = SimpleNamespace(
        mode="single-machine",
        is_ready=ready,
        status={
            "nodes": {
                "node-1": {
                    "total_cpu": total_cpu,
                    "used_cpu": used_cpu,
                    "total_gpu": total_gpu,
                    "used_gpu": used_gpu,
                    "total_memory": total_memory,
                    "used_memory": used_memory,
                }
            }
        },
    )
    manager._deployed_applications = {}
    if holding is not None:
        # `holding` is the full resource dict this application already reserves, so a test can
        # exercise the CPU, GPU and memory credits independently. It used to be a bare CPU count,
        # which is why only the CPU credit ever had an arm.
        manager._deployed_applications[APP_ID] = {
            "application_resources": dict(holding)
        }
    return manager


_NO_HOLD = None


def _holds(*, cpus=0, gpus=0, memory=0):
    return {"num_cpus": cpus, "num_gpus": gpus, "memory": memory}


def _asks(*, cpus=0, gpus=0, memory=0):
    return {"num_cpus": cpus, "num_gpus": gpus, "memory": memory}


@pytest.mark.asyncio
async def test_the_REAL_check_admits_a_growth_that_only_fits_once_its_OWN_reservation_counts():
    # 8 of 10 CPUs are used, and this application is what uses them. Asking for 9 fits only if its
    # own 8 are credited back: free would otherwise be 2. Deleting the CPU credit in
    # `_check_resources` makes this arm RED, which is what makes it a test of clause 3 rather than
    # a test of a stub.
    manager = _manager_for_real_check(total_cpu=10, used_cpu=8, holding=_holds(cpus=8))

    shortfall = await manager._check_resources(
        application_id=APP_ID,
        required_resources=_asks(cpus=9),
    )

    assert shortfall is None, (
        "an in-place growth that fits once the application's own reservation is credited was "
        f"refused; shortfall={shortfall!r}. Clause 3 is what makes checking before the delete "
        "safe, so this failing means the ordering change is not safe."
    )


@pytest.mark.asyncio
async def test_the_REAL_check_still_REFUSES_a_growth_that_does_not_fit_even_with_the_credit():
    # The discriminating control. Same node, same ask, but the 8 in use belong to somebody else,
    # so there is nothing of this application's to credit: free is 2 and 9 does not fit. Without
    # this, the arm above could pass because the check is simply lax.
    manager = _manager_for_real_check(total_cpu=10, used_cpu=8, holding=_NO_HOLD)

    with pytest.raises(ValueError):
        await manager._check_resources(
            application_id=APP_ID,
            required_resources=_asks(cpus=9),
        )


# The GPU and memory credits had no arm at all. A review measured that: deleting the GPU credit
# left every arm green. Each resource is credited by its own line in `_check_resources`, so one
# arm per resource is the only thing that pins all three.


@pytest.mark.asyncio
async def test_the_REAL_check_credits_this_applications_own_GPUs_on_an_update():
    # Both GPUs are busy and this application is what holds them. Asking for both again fits only
    # if its own 2 are credited back; without the credit free_gpu is 0.
    manager = _manager_for_real_check(
        total_gpu=2, used_gpu=2, holding=_holds(gpus=2), total_cpu=4, used_cpu=0
    )

    shortfall = await manager._check_resources(
        application_id=APP_ID, required_resources=_asks(gpus=2)
    )

    assert shortfall is None, f"the GPU credit was not applied; shortfall={shortfall!r}"


@pytest.mark.asyncio
async def test_the_REAL_check_still_REFUSES_GPUs_held_by_somebody_else():
    manager = _manager_for_real_check(
        total_gpu=2, used_gpu=2, holding=_NO_HOLD, total_cpu=4, used_cpu=0
    )

    with pytest.raises(ValueError):
        await manager._check_resources(
            application_id=APP_ID, required_resources=_asks(gpus=2)
        )


@pytest.mark.asyncio
async def test_the_REAL_check_credits_this_applications_own_MEMORY_on_an_update():
    gib = 1024**3
    manager = _manager_for_real_check(
        total_memory=8 * gib, used_memory=6 * gib, holding=_holds(memory=6 * gib)
    )

    shortfall = await manager._check_resources(
        application_id=APP_ID, required_resources=_asks(memory=7 * gib)
    )

    assert (
        shortfall is None
    ), f"the memory credit was not applied; shortfall={shortfall!r}"


@pytest.mark.asyncio
async def test_the_REAL_check_still_REFUSES_MEMORY_held_by_somebody_else():
    gib = 1024**3
    manager = _manager_for_real_check(
        total_memory=8 * gib, used_memory=6 * gib, holding=_NO_HOLD
    )

    with pytest.raises(ValueError):
        await manager._check_resources(
            application_id=APP_ID, required_resources=_asks(memory=7 * gib)
        )


# ── a redeploy whose DELETE fails must abort, not carry on ────────────────────
#
# The delete's `except` used to only log, so the redeploy continued as though the old application
# were gone. Measured live with an injected delete failure, against a control where the delete
# succeeds: the call RETURNED SUCCESS and the status reported the new version and RUNNING while
# the OLD code was still answering. On a cluster with surge headroom the replica was then replaced
# within seconds, so that is a WINDOW of false success, not a permanent stale deployment -- an
# earlier reading here said "went on serving the old code" on the strength of a single ping taken
# just after RUNNING, and a second ping 15s later would have corrected it.
#
# Whether it can last indefinitely is UNMEASURED; the case to suspect is `num_replicas=1` with no
# room for a surge replica. The version field reads the new version in BOTH columns regardless, so
# only calling the application can tell them apart. These arms pin the abort at the level a unit
# test can see: the raise, and the tracked state left behind.


def _make_manager_delete_fails(timeline: list, *, delete_raises: bool):
    """Like `_make_manager`, but the delete itself can be made to fail."""
    manager = _make_manager(timeline, refuse=False)

    async def _call_with_reconnect(fn, *args, **kwargs):
        if fn is serve.delete:
            timeline.append(("delete", args[0] if args else None))
            if delete_raises:
                raise RuntimeError("injected: serve.delete failed")
        return None

    manager.ray_cluster.call_with_reconnect = AsyncMock(
        side_effect=_call_with_reconnect
    )
    return manager


@pytest.mark.asyncio
async def test_a_redeploy_whose_delete_FAILS_aborts_instead_of_reporting_success() -> (
    None
):
    timeline: list = []
    manager = _make_manager_delete_fails(timeline, delete_raises=True)

    with pytest.raises(Exception) as excinfo:
        await manager.deploy_app(
            context=CONTEXT,
            artifact_id=ARTIFACT_ID,
            application_id=APP_ID,
            version=NEW_VERSION,
        )

    msg = str(excinfo.value)
    assert "could not be deleted" in msg, (
        "the error must name the failed delete, or an operator cannot tell this apart from any "
        f"other deployment failure; got {msg!r}"
    )
    assert (
        OLD_VERSION in msg
    ), f"the error should say which version is still running; got {msg!r}"


@pytest.mark.asyncio
async def test_after_an_aborted_update_the_TRACKED_STATE_matches_what_is_running() -> (
    None
):
    # The lead's condition 2. Nothing was torn down, so the recorded version must still be the old
    # one and the application must still be marked deployed -- a half-updated entry would make the
    # status endpoint lie in the other direction.
    timeline: list = []
    manager = _make_manager_delete_fails(timeline, delete_raises=True)
    entry = manager._deployed_applications[APP_ID]
    assert entry["is_deployed"].is_set(), "precondition: the fixture starts deployed"

    with pytest.raises(Exception):
        await manager.deploy_app(
            context=CONTEXT,
            artifact_id=ARTIFACT_ID,
            application_id=APP_ID,
            version=NEW_VERSION,
        )

    entry = manager._deployed_applications[APP_ID]
    assert entry["version"] == OLD_VERSION, (
        f"the aborted update moved the recorded version to {entry['version']!r} while the old "
        "application is what is still running"
    )
    assert entry["is_deployed"].is_set(), (
        "`is_deployed` was cleared before the delete and never restored, so the monitor loop is "
        "told a running application is not deployed"
    )
    # The abort must not leave a half-built deployment behind that a later pass could mistake for
    # work in progress. (The previous assertion here was `"deployment_task" not in entry or
    # entry.get("version") == OLD_VERSION`, which the version assert above already guarantees --
    # it could not fail, so it tested nothing.)
    assert (
        entry.get("deployment_task") is None
    ), f"the aborted update left a deployment_task on the entry: {entry.get('deployment_task')!r}"


@pytest.mark.asyncio
async def test_a_redeploy_whose_delete_SUCCEEDS_still_updates() -> None:
    # The control. Without it, "it raised" could be caused by anything in the harness rather than
    # by the delete failing.
    timeline: list = []
    manager = _make_manager_delete_fails(timeline, delete_raises=False)

    await manager.deploy_app(
        context=CONTEXT,
        artifact_id=ARTIFACT_ID,
        application_id=APP_ID,
        version=NEW_VERSION,
    )
    task = manager._deployed_applications[APP_ID].get("deployment_task")
    if task is not None:
        await asyncio.gather(task, return_exceptions=True)

    assert [op for op in timeline if op[0] == "delete"] == [("delete", APP_ID)]
    assert (
        manager._deployed_applications[APP_ID]["version"] == NEW_VERSION
    ), "a successful delete must still let the update through"
