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
        # The remaining keys are the ones the status helper subscripts WITHOUT a default, so a
        # missing one is a KeyError rather than a wrong answer. Enumerated over the helper's
        # whole AST span (289 lines) rather than added one crash at a time — a first pass that
        # read a fixed 250-line window reported 14 of the 18 and sent me round the loop twice.
        "display_name": "Model Runner",
        "description": "a worker-deployed application",
        "authorized_users": ["*"],
        "available_methods": [],
        "application_kwargs": {},
        "application_env_vars": {},
        "application_resources": {},
        "max_ongoing_requests": 10,
        "disable_gpu": False,
        "recovered_app": False,
        "started_at": 1764000000.0,
        "last_updated_at": 1764000000.0,
        "last_updated_by": "a-worker-client",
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
    # Only reached on the TRACKED branch of _get_app_status; the reconciled branch returns
    # before either of these. Stubbed so the status arm below can call the real status helper
    # rather than a paraphrase of it.
    manager._get_application_service_ids = AsyncMock(return_value=([], False))
    manager._reported_token_issued_at = AsyncMock(return_value=None)
    # Read by _get_startup_version_pin on the tracked branch of the status helper. Empty = no
    # startup pin, which is the case under test; absent would be an AttributeError.
    manager.startup_applications = []
    return manager


async def _status(manager: AppsManager) -> dict:
    """What a caller gets from ONE status read, with Ray Serve holding nothing.

    Clause 4 is written about `get_app_status`'s own answer, "checkable from one call without
    cross-referencing Serve" — so this arm calls the shipped status helper instead of asserting
    the backing mapping, which is all the other arms here can see. `instance_details={}` is Ray
    Serve reporting no applications, the state the whole row is about.
    """
    return await manager._get_app_status(
        application_id=APP_ID,
        instance_details={},
        n_previous_replica=0,
        logs_tail=0,
    )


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
    assert manager._stopped_here == {APP_ID}  # Nobody may adopt it if it comes back.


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


@pytest.mark.asyncio
async def test_one_status_call_distinguishes_the_reconciled_state() -> None:
    """Clause 4, asserted on `get_app_status`'s OWN answer rather than the backing mapping.

    The other arms read ``_deployed_applications``, which is what the status surface projects —
    necessary, but a paraphrase. The clause is written about what a CALLER sees from one read,
    so this drives the shipped status helper on both sides of reconciliation and shows the two
    states are told apart without anyone consulting Ray Serve.

    Before: the worker believes it is deployed, Serve has nothing, and the honest answer is
    ``UNHEALTHY`` — indistinguishable, by design, from an application that really is unhealthy.
    That ambiguity is the defect's user-visible face, and it persisted indefinitely.

    After: the entry is gone, so the status helper's own early return answers ``NOT_RUNNING``
    and names the remedy. A caller can act on that from one call.
    """
    manager = _make_manager(stop_left_behind=True)

    before = await _status(manager)
    assert before["status"] == "UNHEALTHY", (
        "premise: before reconciliation the tracked-but-absent entry must read UNHEALTHY, or "
        f"this arm is not measuring the state the row is about (got {before['status']!r})"
    )

    await _sweeps(manager, [], _MISSING_FROM_STATUS_TOLERANCE)
    # NO assertion on the tracked mapping here, deliberately. An
    # `assert _tracked(manager) == []` at this point reads like a harmless premise check and is
    # not harmless: it restates what the first arm already pins, and because it comes FIRST it
    # fires before the status read whenever reconciliation is broken. Measured — the mutant that
    # removes the reconcile call then killed this arm on the mapping line instead of on the
    # clause-4 line, so the arm's own claim was never the thing being tested. The status read
    # below is this arm's whole verdict: if nothing was reconciled it still answers UNHEALTHY,
    # and that is exactly the failure this arm should report.
    after = await _status(manager)
    assert after["status"] != "UNHEALTHY", (
        "after reconciliation a caller still cannot tell this from a live-but-unhealthy "
        f"application, which is the ambiguity clause 4 exists to remove (got {after!r})"
    )
    assert (
        after["status"] == "NOT_RUNNING"
    ), f"expected the reconciled state to read NOT_RUNNING from one call, got {after!r}"
    # And the two answers must be distinguishable WITHOUT a second source: it is the status
    # field itself that differs, not something the caller has to cross-reference.
    assert before["status"] != after["status"]


def test_the_fixture_entry_covers_every_key_the_status_helper_requires() -> None:
    """One named failure instead of a KeyError in whichever arm happens to run first.

    The status arm calls the real `_get_app_status`, which subscripts the tracked entry for 18
    keys with no default. Building that fixture by crashing and adding a key at a time took two
    rounds, and a window-bounded grep reported 14 of the 18 — so the set is derived here from
    the helper's own AST span, and compared against what `_make_manager` actually builds.
    """
    import ast
    import inspect
    import textwrap

    # The METHOD's source, dedented -- not the class's. `inspect.cleandoc` on a whole class
    # strips the body's indentation relative to the `class` line and the result does not parse.
    src = textwrap.dedent(inspect.getsource(AppsManager._get_app_status))
    helper = next(
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.AsyncFunctionDef) and n.name == "_get_app_status"
    )
    required = {
        n.slice.value
        for n in ast.walk(helper)
        if isinstance(n, ast.Subscript)
        and isinstance(n.value, ast.Name)
        and n.value.id == "application_info"
        and isinstance(n.slice, ast.Constant)
        and isinstance(n.slice.value, str)
    }
    assert len(required) >= 15, (
        f"only {len(required)} required keys were found, which means this extraction has "
        "stopped matching the helper and would pass vacuously"
    )
    have = set(_make_manager(stop_left_behind=True)._deployed_applications[APP_ID])
    assert not (required - have), (
        f"the status helper now subscripts {sorted(required - have)}, which the fixture entry "
        "does not provide — add them to _make_manager rather than letting an arm KeyError"
    )


# ──────── the production half: arms that drive the REAL _undeploy_application ────────────────
#
# Every arm above hand-writes `stop_left_behind` into the fixture. That pins the reconcile and
# pins NOTHING about the code that sets the marker — measured by an independent reviewer:
# replacing the marker write with `pass` left 35 arms and all of tests/apps green with the defect
# fully restored. These arms close that hole by running the real stop path.


class _StopDriver:
    """Routes `call_with_reconnect` by the function being called.

    A blanket mock cannot express these arms: the same method carries BOTH `serve.delete` (which
    one arm needs to RAISE) and the `serve.status` read the monitor sweeps use (which must keep
    answering). Keying on the callable's name is what lets one arm fail the delete and still
    sweep afterwards.
    """

    def __init__(self, delete_raises: bool) -> None:
        self.delete_raises = delete_raises
        self.serve_ids: list = []
        self.deletes = 0

    def __call__(self, fn, *args):
        # SYNCHRONOUS on purpose. As an `AsyncMock` side effect, an `async def` is called but
        # its coroutine is handed back unawaited — measured: the router's body never ran, the
        # delete silently "succeeded", and the Serve read returned a coroutine object that
        # `_serve_application_names` turned into "cannot tell". Two arms then passed for
        # reasons that had nothing to do with what they assert. A sync side effect's return
        # value (or exception) is what AsyncMock resolves to, which is the behaviour wanted.
        name = getattr(fn, "__name__", "")
        if name == "delete":
            self.deletes += 1
            if self.delete_raises:
                raise RuntimeError("Ray Serve refused the delete")
            return None
        return _serve_status(self.serve_ids)


def _make_stop_manager(
    *, delete_raises: bool, build_cancel_unconfirmed: bool
) -> AppsManager:
    """A manager whose `_undeploy_application` can actually be driven."""
    manager = _make_manager(stop_left_behind=False, auto_redeploy=True)
    manager._deployed_applications[APP_ID]["stopping"] = False

    driver = _StopDriver(delete_raises)
    manager._stop_driver = driver
    manager.ray_cluster.call_with_reconnect = AsyncMock(side_effect=driver)
    manager.ray_cluster.proxy_actor_handle.clear_application_replicas.remote = (
        AsyncMock(return_value=None)
    )

    manager.app_builder = MagicMock()
    # Called TWICE by the stop path: once to discard any stale record, once to read this
    # stop's. Only the SECOND answer decides `build_cancel_unconfirmed`.
    manager.app_builder.take_unconfirmed_build_cancellation = MagicMock(
        side_effect=[False, build_cancel_unconfirmed, False, False]
    )
    manager._cancel_deployment_process = AsyncMock(return_value=None)
    # A delete that SUCCEEDED and whose confirm window stayed clear. The failed-delete arm
    # never reaches this, because a raising delete skips the confirm entirely.
    manager._delete_and_confirm_absent = AsyncMock(return_value=True)
    manager._unregister_application_services = AsyncMock(return_value=None)
    return manager


async def _stop(manager: AppsManager) -> None:
    await manager._undeploy_application(APP_ID, user_id="a-user")


async def _sweeps_driven(manager: AppsManager, serve_app_ids, n: int) -> None:
    """Sweeps for a driven manager, whose Serve answer comes from the router."""
    manager._stop_driver.serve_ids = list(serve_app_ids)
    for _ in range(n):
        await manager.monitor_applications()
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_a_delete_that_FAILS_sets_the_marker_and_is_later_reconciled() -> None:
    """The production half, end to end, through the real stop path.

    This is the state the incident was in: `serve.delete` raised, so the stop could not confirm
    the application gone and kept the entry. Nothing here writes the marker by hand — if the
    stop path stops setting it, this arm is what notices.
    """
    manager = _make_stop_manager(delete_raises=True, build_cancel_unconfirmed=False)

    await _stop(manager)
    assert manager._stop_driver.deletes == 1, (
        "premise: the arm must actually have reached serve.delete, or it is not driving the "
        "stop path at all"
    )
    entry = manager._deployed_applications.get(APP_ID)
    assert entry is not None, (
        "a stop that could not confirm the application gone must KEEP the entry — dropping it "
        "makes the application invisible to get_app_status and unstoppable"
    )
    assert entry.get("stop_left_behind") is True, (
        "the stop path did not mark the entry, so reconciliation will never consider it and "
        "the entry stays for ever — the defect, with the fix present but unreachable"
    )
    assert (
        entry.get("auto_redeploy") is False
    ), "a failed stop must not leave auto_redeploy on"

    await _sweeps_driven(manager, [], _MISSING_FROM_STATUS_TOLERANCE)
    assert _tracked(manager) == [], (
        "Ray Serve reported it absent on the full tolerance of sweeps after a failed stop, so "
        "the entry must be gone"
    )
    assert APP_ID not in manager._stop_left_behind_absences(), (
        "the absence counter outlived the entry it belonged to. A later marked entry under the "
        "same id would start from a count that was never about it"
    )
    # And the MONITOR's counter must never have been touched by the reconcile at all: sharing
    # it is what let a ghost's count be inherited by a redeploy of the same id.
    assert APP_ID not in manager._missing_from_status, (
        "the reconcile wrote to the monitor's shared counter; a redeploy of this id would "
        "inherit the ghost's absence count and could be redeployed on its first absent tick"
    )


@pytest.mark.asyncio
async def test_an_unconfirmed_build_cancel_is_NOT_reconciled_away() -> None:
    """The fifth state: all four reconcile conditions hold and the application may still return.

    Found by an independent reviewer, and it is a real hazard rather than a theoretical one.
    Here the delete SUCCEEDED and the confirm window stayed clear, so Serve already reports the
    application absent. The entry is kept for a different reason: the build task behind it was
    never confirmed finished, and if it reaches ``serve.run`` the application comes back.

    None of the reconcile's guards can see that task — ``_in_flight_deploys`` covers only
    ``deploy_app``'s own call, and ``deployment_task`` is set to None by its own ``finally``. So
    if this branch carried the marker, the entry would be dropped after the tolerance and a late
    re-creation would be an orphan nothing lists and ``stop_app`` refuses: strictly worse than
    the defect being fixed. The marker therefore belongs to the failed-delete case ONLY, and the
    remedy for this branch stays the orphan sweep, exactly as its own comment says.
    """
    manager = _make_stop_manager(delete_raises=False, build_cancel_unconfirmed=True)

    await _stop(manager)
    entry = manager._deployed_applications.get(APP_ID)
    assert (
        entry is not None
    ), "premise: this branch keeps the entry, so that a late re-creation is visible"
    assert entry.get("stop_left_behind") is not True, (
        "an unconfirmed build cancellation must NOT carry the reconcile marker: the reconcile "
        "cannot see the build task that may re-create the application, so marking this entry "
        "makes a late re-creation an untracked orphan"
    )

    await _sweeps_driven(manager, [], _MISSING_FROM_STATUS_TOLERANCE * 3)
    assert _tracked(manager) == [APP_ID], (
        "the entry was reconciled away while a never-confirmed build task could still "
        "re-create the application — the re-creation is now invisible and unstoppable"
    )

    # And the thing it was kept FOR: Ray Serve lists the application again.
    await _sweeps_driven(manager, [APP_ID], 1)
    assert _tracked(manager) == [
        APP_ID
    ], "the build task re-created the application and the worker must still be listing it"


@pytest.mark.asyncio
async def test_a_failed_delete_with_an_unconfirmed_build_cancel_is_NOT_marked() -> None:
    """The THIRD case: both risks at once, and only one of them is Serve's to settle.

    `delete_failed` and `build_cancel_unconfirmed` are computed independently in the stop path,
    and the if/elif that picks the message lets `delete_failed` win. So this stop reports the
    delete reason while carrying both risks. Keying the marker on `delete_failed` alone marks it,
    and once Serve finishes the slow delete the reconcile drops the entry — while the wedged
    build task can still re-create the application. That is the same hazard the build-cancel arm
    guards, reached through the other door, and it is not exotic: the measured incident's delete
    failed on a 60 s timeout for an application that could not be placed, which is exactly when a
    build stuck in a runtime_env install is likeliest.

    So the marker requires BOTH: the delete failed, and the build cancel WAS confirmed.
    """
    manager = _make_stop_manager(delete_raises=True, build_cancel_unconfirmed=True)

    await _stop(manager)
    assert (
        manager._stop_driver.deletes == 1
    ), "premise: the arm must actually have reached serve.delete"
    entry = manager._deployed_applications.get(APP_ID)
    assert entry is not None, "premise: this stop keeps the entry either way"
    assert entry.get("stop_left_behind") is not True, (
        "the delete failed AND the build cancel was never confirmed, so Serve settling the "
        "application is NOT the whole of what is unknown — marking it lets the reconcile drop "
        "an entry whose build task may still re-create the application"
    )

    await _sweeps_driven(manager, [], _MISSING_FROM_STATUS_TOLERANCE * 3)
    assert _tracked(manager) == [APP_ID], (
        "the entry was reconciled away while an unconfirmed build task could still re-create "
        "the application, which would make the re-creation an untracked orphan"
    )
    await _sweeps_driven(manager, [APP_ID], 1)
    assert _tracked(manager) == [
        APP_ID
    ], "the application came back and the worker must still be listing it"


@pytest.mark.asyncio
async def test_the_reconcile_also_runs_when_the_worker_HAS_an_auto_redeploy_app() -> (
    None
):
    """The MAIN monitor path, not just the early-return one.

    Every other arm here sweeps a worker whose apps are all opted out of auto-redeploy — a stop
    turns `auto_redeploy` off — so they only ever exercise the `if not apps_to_redeploy: return`
    branch. The common worker is the opposite: new apps default to auto-redeploy on, and the
    worker that produced the measured incident tracked 21 other applications.

    On such a worker the monitor runs its main path, and without this arm nothing pins the
    reconcile there: moving the call INSIDE the `if not apps_to_redeploy:` block leaves the whole
    of tests/apps green.
    """
    manager = _make_manager(stop_left_behind=True)

    other = dict(manager._deployed_applications[APP_ID])
    other["auto_redeploy"] = True
    other.pop("stop_left_behind", None)
    other["is_deployed"] = asyncio.Event()
    other["is_deployed"].set()
    manager._deployed_applications["healthy-other"] = other

    # Serve lists ONLY the healthy app, so the marked entry is absent while a genuine
    # auto-redeploy app keeps `apps_to_redeploy` non-empty and the main path running.
    manager._verify_running_identities = AsyncMock(return_value=(None, None, None))

    assert any(
        info.get("auto_redeploy") for info in manager._deployed_applications.values()
    ), "premise: at least one app must be opted IN, or this is the early-return path again"

    await _sweeps(manager, ["healthy-other"], _MISSING_FROM_STATUS_TOLERANCE)
    # The STRONGER premise: "some app is opted in" only shows the early return was not taken.
    # This shows the main loop actually reached the RUNNING branch for the healthy app, so the
    # path the arm claims to exercise is not hollow.
    assert manager._verify_running_identities.await_count >= 1, (
        "the main path was never actually walked for the healthy application, so this arm does "
        "not establish that the reconcile runs there"
    )
    assert _tracked(manager) == ["healthy-other"], (
        "on a worker that also tracks an auto-redeploy app the monitor takes its main path, and "
        "the reconcile must still run there — otherwise the entry a failed stop left behind "
        "survives for ever on exactly the kind of worker the incident happened on"
    )


@pytest.mark.asyncio
async def test_a_redeploy_DURING_a_failing_stop_is_not_marked_or_overwritten() -> None:
    """The fourth state: a LIVE deployment of the same id, landing while the stop is blocked.

    `deploy_app` takes `_deployment_lock` and the stop path does not, and `deploy_app` never
    consults `stopping` — while `serve.delete` can block for up to 60 s, which is what the
    measured incident did. So an operator redeploying the id during a hanging stop (the
    incident's other two ids recovered exactly that way) installs a NEW entry with its own
    running deployment task, and the stop's failure branch then re-inserted its OWN dict over
    the top.

    Marking that overwritten dict is what makes it dangerous: the reconcile reads the OLD
    dict's `deployment_task` (None), and the new deploy has already left `_in_flight_deploys`,
    so a live deployment still coming up is dropped after the tolerance and nothing lists it
    when it reaches Serve. The overwrite predates this change; turning a stale-but-visible entry
    into an invisible live application would not.

    So the failure branch is identity-guarded, exactly like the success path's pop.
    """
    manager = _make_stop_manager(delete_raises=True, build_cancel_unconfirmed=False)
    stop_entry = manager._deployed_applications[APP_ID]

    async def _still_building() -> None:
        await asyncio.sleep(3600)

    new_task = asyncio.create_task(_still_building())
    replacement = dict(stop_entry)
    replacement["deployment_task"] = new_task
    replacement.pop("stop_left_behind", None)
    replacement["is_deployed"] = asyncio.Event()  # a build still coming up: NOT set

    driver = manager._stop_driver
    original_call = driver.__class__.__call__

    def _deploy_then_fail(self, fn, *args):
        # The redeploy lands DURING the delete, before it raises — the real ordering.
        if getattr(fn, "__name__", "") == "delete":
            manager._deployed_applications[APP_ID] = replacement
        return original_call(self, fn, *args)

    manager.ray_cluster.call_with_reconnect = AsyncMock(
        side_effect=lambda fn, *a: _deploy_then_fail(driver, fn, *a)
    )

    try:
        await _stop(manager)
        assert driver.deletes == 1, "premise: the stop must have reached serve.delete"
        assert (
            not new_task.done()
        ), "premise: the new deployment's build is still running"

        tracked_entry = manager._deployed_applications.get(APP_ID)
        assert tracked_entry is replacement, (
            "the stop re-inserted its OWN entry over a deployment that landed during the "
            "teardown, discarding the new deployment's tracking"
        )
        assert tracked_entry.get("stop_left_behind") is not True, (
            "a LIVE deployment's entry carries the reconcile marker, so it will be dropped "
            "after the tolerance while its build is still coming up"
        )

        await _sweeps_driven(manager, [], _MISSING_FROM_STATUS_TOLERANCE * 3)
        assert _tracked(manager) == [APP_ID], (
            "the live deployment was untracked while its build was still running — when it "
            "reaches Ray Serve nothing will list it and stop_app will refuse it"
        )
    finally:
        new_task.cancel()


@pytest.mark.asyncio
async def test_a_redeploy_does_not_INHERIT_the_ghosts_absence_count() -> None:
    """The fifth state, and a different class from the other four.

    `_missing_from_status` is keyed by application ID, not by dict, and it is shared with the
    monitor's own auto-redeploy tolerance. The reconcile increments it for a marked entry; if a
    redeploy of that id then installs a fresh dict — `auto_redeploy` True, no marker — the main
    loop reads the GHOST's count as the new application's. One incomplete Serve report then
    fires an immediate redeploy, logged as "absent for 3 consecutive checks" where the checks
    belonged to the dead entry.

    That defeats precisely what the tolerance exists for: redeploying on a single incomplete
    report destroys the in-flight state of a healthy application. And recovery BY redeploy is
    how the measured incident's other two ids came back, so the window is ordinary.

    It is round 1's counter leak reached through REPLACEMENT rather than through the drop, which
    is why fixing the drop path alone was not enough.
    """
    manager = _make_manager(stop_left_behind=True)
    manager._deploy_application = AsyncMock()

    # Run the ghost's count up to one below the tolerance.
    await _sweeps(manager, [], _MISSING_FROM_STATUS_TOLERANCE - 1)
    ghost_count = manager._missing_from_status.get(APP_ID)
    assert _tracked(manager) == [APP_ID], "premise: the marked entry is still tracked"

    # Now replace the dict the way deploy_app's update path does: fresh entry, auto_redeploy ON,
    # no marker, and a build still running.
    async def _building() -> None:
        await asyncio.sleep(3600)

    task = asyncio.create_task(_building())
    try:
        fresh = dict(manager._deployed_applications[APP_ID])
        fresh.pop("stop_left_behind", None)
        fresh["auto_redeploy"] = True
        fresh["deployment_task"] = task
        fresh["is_deployed"] = asyncio.Event()
        fresh["is_deployed"].set()
        manager._deployed_applications[APP_ID] = fresh
        manager._verify_running_identities = AsyncMock(return_value=(None, None, None))

        # ONE absent tick. For a genuinely new application this is its FIRST absence.
        await _sweeps(manager, [], 1)

        inherited = manager._missing_from_status.get(APP_ID, 0)
        assert inherited <= 1, (
            f"the replacement application inherited the ghost's absence count "
            f"(ghost had {ghost_count}, the new entry reads {inherited} after ONE absent tick), "
            f"so the monitor's tolerance is spent before this application has been absent twice"
        )
        assert manager._deploy_application.await_count == 0, (
            "a redeploy fired on the replacement application's FIRST absent tick, because the "
            "tolerance was already spent by the ghost that previously held this id — one "
            "incomplete Serve report is now enough to destroy a healthy app's in-flight state"
        )
    finally:
        task.cancel()
