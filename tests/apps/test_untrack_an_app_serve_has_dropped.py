"""An application Ray Serve has dropped must stop being tracked.

THE INCIDENT. On a Kubernetes site, one undeploy's Serve delete timed out:

    22:45:54  ERROR  Error deleting Ray Serve application after 60.07 seconds:
                     Some of these applications weren't deleted after 60s: ['<app>']
    22:45:56  ERROR  Undeployment FAILED: it is still running in Ray Serve.
                     Keeping it tracked so it stays visible and can be stopped again.

Keeping it tracked there is right: the application may still be running, and the tracking entry is
the only thing that makes it visible and stoppable. What was missing is the EXIT. Ray Serve later
dropped the application and nothing re-checked, so the entry outlived the thing it described —
``get_app_status`` reported it UNHEALTHY with zero deployments and re-emitted "marked as deployed
but not found in Ray Serve status" every ~4 s, 592 times in the following hour, with no state it
could ever reach that would clear it.

These arms drive the reconciliation directly and assert on ``_deployed_applications`` — the mapping
``get_app_status`` reads — rather than on a log line. The warning is the symptom; the application
list is the deliverable.

Each arm names the mutant that must redden it. An arm that survives its own mutant is decorative.
"""

from __future__ import annotations

import asyncio
import itertools
import logging

import pytest


class _Task:
    """A deployment task whose doneness the reconciliation asks about."""

    def __init__(self, done: bool):
        self._done = done

    def done(self) -> bool:
        return self._done


_DEPLOY_STAMP = itertools.count(1000.0, 1.0)


def _entry(
    *,
    deployed: bool = True,
    auto_redeploy: bool = False,
    exhausted=None,
    task: _Task | None = None,
    artifact_id: str = "ws/some-artifact",
):
    """One tracking entry, with a DISTINCT ``last_updated_at`` per call.

    `deploy_app` bumps `last_updated_at` on every (re)deploy of an id, and the absence budget is
    keyed to it. Handing every fixture the same stamp would make the reused-id arm pass for the
    wrong reason — the fixture, not the code, would be what distinguishes two deploys.
    """
    event = asyncio.Event()
    if deployed:
        event.set()
    return {
        "is_deployed": event,
        "auto_redeploy": auto_redeploy,
        "auto_redeploy_exhausted_at": exhausted,
        "deployment_task": task,
        "artifact_id": artifact_id,
        "last_updated_at": next(_DEPLOY_STAMP),
    }


@pytest.fixture
def manager(monkeypatch):
    """A real AppsManager with only the state this path touches, and a PRESENT controller.

    The controller probe is replaced per-arm rather than globally so the arm that needs it
    missing can say so, and so an arm that forgets to set it cannot silently reach the network.
    """
    from bioengine.apps.manager import AppsManager
    import bioengine.apps.manager as manager_mod

    mgr = AppsManager.__new__(AppsManager)
    mgr.logger = logging.getLogger("test-untrack")
    mgr._deployed_applications = {}
    mgr._dropped_from_serve = {}
    mgr._redeploy_backoff = {}
    mgr._missing_from_status = {}
    mgr._deleted_pending_redeploy = set()
    mgr._identity_warned = set()

    async def controller_present():
        return False

    monkeypatch.setattr(manager_mod, "_controller_is_missing_off_loop", controller_present)
    return mgr, manager_mod


def _run_until_dropped(mgr, status, times):
    """Drive the sweep ``times`` times and return the ids dropped on the last call."""
    last = []
    for _ in range(times):
        last = asyncio.run(mgr._untrack_applications_serve_has_dropped(status))
    return last


# ───────────────────────── clause 1: it is untracked ─────────────────────────


def test_a_an_app_serve_dropped_is_untracked(manager):
    """THE ROW. A failed undeploy left it tracked; Serve no longer has it; nothing can restore
    it. The sweep must remove it from the worker's application list.

    RED under a mutant that never pops `_deployed_applications`.
    """
    mgr, mod = manager
    mgr._deployed_applications["ghost"] = _entry()

    dropped = _run_until_dropped(mgr, {"other"}, mod._DROPPED_FROM_SERVE_TOLERANCE)

    assert dropped == ["ghost"], f"expected the ghost to be reported dropped, got {dropped!r}"
    assert "ghost" not in mgr._deployed_applications, (
        "the application is still tracked, so get_app_status would keep reporting it UNHEALTHY "
        "for ever — this is the defect, not the fix"
    )


def test_b_get_app_status_stops_listing_it(manager):
    """Clause 4, through the real status reader rather than the dict: once reconciled, a caller
    asking about the id gets NOT_RUNNING, distinguishable from a live-but-unhealthy app.
    """
    mgr, mod = manager
    mgr._deployed_applications["ghost"] = _entry()
    _run_until_dropped(mgr, {"other"}, mod._DROPPED_FROM_SERVE_TOLERANCE)

    status = asyncio.run(
        mgr._get_app_status(
            application_id="ghost",
            instance_details={},
            n_previous_replica=0,
            logs_tail=0,
        )
    )
    assert status["status"] == "NOT_RUNNING", (
        f"after reconciliation the id must not read as a deployed application; got "
        f"{status['status']!r}"
    )


# ───────────────── the three states that must NOT be untracked ─────────────────


def test_c_an_app_serve_still_reports_is_kept(manager):
    """Clause 2, and the whole reason the keep-tracked behaviour exists. A delete that failed
    while the application is STILL in Serve must leave it visible and stoppable.

    RED under a mutant that untracks without consulting the status report. That mutant passes
    arm A, which is why this arm is not optional.
    """
    mgr, mod = manager
    mgr._deployed_applications["survivor"] = _entry()

    dropped = _run_until_dropped(
        mgr, {"survivor"}, mod._DROPPED_FROM_SERVE_TOLERANCE + 2
    )

    assert dropped == []
    assert "survivor" in mgr._deployed_applications, (
        "untracked an application Ray Serve still reports, which would leave it holding "
        "resources with nothing listing it — worse than the defect being fixed"
    )
    assert mgr._dropped_from_serve == {}, (
        f"a present application must leave no absence counter behind: "
        f"{mgr._dropped_from_serve!r}"
    )


def test_d_an_app_mid_build_is_kept(manager):
    """Clause 3. Absence from Serve while a build runs is the ordinary deploy window. Untracking
    there would delete the entry of an application that is about to exist.

    RED under a mutant that ignores `deployment_task`.
    """
    mgr, mod = manager
    mgr._deployed_applications["building"] = _entry(task=_Task(done=False))

    dropped = _run_until_dropped(
        mgr, {"other"}, mod._DROPPED_FROM_SERVE_TOLERANCE + 2
    )

    assert dropped == []
    assert "building" in mgr._deployed_applications
    assert mgr._dropped_from_serve == {}, (
        "a build in flight must not even accrue absence ticks, or a slow build is untracked "
        "the moment it finishes"
    )


def test_e_an_app_that_never_deployed_is_kept(manager):
    """`is_deployed` unset means it was never in Serve, so Serve cannot have dropped it. Its
    status is NOT_STARTED and that is a different story from this one."""
    mgr, mod = manager
    mgr._deployed_applications["pending"] = _entry(deployed=False)

    dropped = _run_until_dropped(
        mgr, {"other"}, mod._DROPPED_FROM_SERVE_TOLERANCE + 2
    )

    assert dropped == []
    assert "pending" in mgr._deployed_applications


def test_f_an_app_still_eligible_for_redeploy_is_kept(manager):
    """The redeploy path owns an opted-in application until its attempts are exhausted. Two
    owners for one entry is how a retry gets cancelled by a cleanup."""
    mgr, mod = manager
    mgr._deployed_applications["retrying"] = _entry(auto_redeploy=True, exhausted=None)

    dropped = _run_until_dropped(
        mgr, {"other"}, mod._DROPPED_FROM_SERVE_TOLERANCE + 2
    )

    assert dropped == []
    assert "retrying" in mgr._deployed_applications


def test_g_an_exhausted_opted_in_app_is_untracked(manager):
    """The other half of arm F: once auto-redeploy has given up, nothing remains that would bring
    it back, so it is in exactly the state this fix is about. Without this the defect merely
    moves from opted-out apps to exhausted ones."""
    mgr, mod = manager
    mgr._deployed_applications["spent"] = _entry(auto_redeploy=True, exhausted=1234.0)

    dropped = _run_until_dropped(mgr, {"other"}, mod._DROPPED_FROM_SERVE_TOLERANCE)

    assert dropped == ["spent"], f"got {dropped!r}"
    assert "spent" not in mgr._deployed_applications


# ──────────────────── the two ways this could destroy something ────────────────────


def test_h_a_missing_controller_untracks_nothing(manager):
    """THE DANGEROUS ONE. A lost Serve controller reports EVERY application as absent. Untracking
    on that report would erase the worker's whole application list in a single tick — the exact
    opposite of the visibility this fix exists to restore.

    RED under a mutant that drops the controller check.
    """
    mgr, mod = manager

    async def controller_missing():
        return True

    mod._controller_is_missing_off_loop = controller_missing
    try:
        for name in ("a", "b", "c"):
            mgr._deployed_applications[name] = _entry()
        dropped = _run_until_dropped(
            mgr, set(), mod._DROPPED_FROM_SERVE_TOLERANCE + 3
        )
    finally:
        pass

    assert dropped == []
    assert set(mgr._deployed_applications) == {"a", "b", "c"}, (
        f"a missing controller erased tracking entries: {sorted(mgr._deployed_applications)}"
    )


def test_i_a_reused_id_is_not_untracked(manager):
    """A deploy may legitimately reuse the id between the observation and the removal. That
    replacement is a LIVE application. The undeploy path guards itself with `is` for this exact
    reason; so must this one.

    RED under a mutant that compares with `in` instead of identity.
    """
    mgr, mod = manager
    old = _entry()
    mgr._deployed_applications["recycled"] = old

    status = {"other"}
    # Wear the counter down to one tick short of removal...
    for _ in range(mod._DROPPED_FROM_SERVE_TOLERANCE - 1):
        asyncio.run(mgr._untrack_applications_serve_has_dropped(status))
    # ...then a fresh deploy replaces the entry under us. Same id, different dict.
    fresh = _entry()
    mgr._deployed_applications["recycled"] = fresh

    dropped = asyncio.run(mgr._untrack_applications_serve_has_dropped(status))

    assert dropped == [], f"untracked a replacement deployment: {dropped!r}"
    assert mgr._deployed_applications.get("recycled") is fresh, (
        "the NEW deployment's entry was removed, which is the original defect re-created by the "
        "cleanup meant to prevent it"
    )
    # And it must get a WHOLE budget, not merely survive one tick: inheriting even part of its
    # predecessor's absence would untrack a live application early.
    assert mgr._dropped_from_serve["recycled"]["ticks"] == 1, (
        f"the replacement inherited absence ticks from the deploy it replaced: "
        f"{mgr._dropped_from_serve['recycled']!r}"
    )


# ──────────────────────────── the tolerance ────────────────────────────


def test_j_one_absent_report_is_not_enough(manager):
    """Absence is not a verdict on a single tick: the status report can be momentarily
    incomplete. It must still converge, which arm A covers."""
    mgr, mod = manager
    assert mod._DROPPED_FROM_SERVE_TOLERANCE > 1, (
        "a tolerance of 1 makes this arm vacuous — one incomplete report would untrack a "
        "healthy application"
    )
    mgr._deployed_applications["ghost"] = _entry()

    dropped = asyncio.run(mgr._untrack_applications_serve_has_dropped({"other"}))

    assert dropped == []
    assert "ghost" in mgr._deployed_applications
    assert mgr._dropped_from_serve["ghost"]["ticks"] == 1


def test_k_the_counter_resets_when_the_app_comes_back(manager):
    """A flapping report must not accumulate across recoveries, or an application that is absent
    on alternate ticks is eventually untracked while healthy."""
    mgr, mod = manager
    mgr._deployed_applications["flapper"] = _entry()

    for _ in range(mod._DROPPED_FROM_SERVE_TOLERANCE - 1):
        asyncio.run(mgr._untrack_applications_serve_has_dropped({"other"}))
    assert (
        mgr._dropped_from_serve["flapper"]["ticks"]
        == mod._DROPPED_FROM_SERVE_TOLERANCE - 1
    )

    asyncio.run(mgr._untrack_applications_serve_has_dropped({"flapper"}))
    assert "flapper" not in mgr._dropped_from_serve, "the counter survived a recovery"

    dropped = asyncio.run(mgr._untrack_applications_serve_has_dropped({"other"}))
    assert dropped == [], "one absent tick after a recovery untracked it"
    assert "flapper" in mgr._deployed_applications


def test_l_sibling_state_is_cleared_with_the_entry(manager):
    """Leaving per-app state behind under an id that is no longer tracked is how a later deploy
    of the same id inherits a stale retry budget."""
    mgr, mod = manager
    mgr._deployed_applications["ghost"] = _entry()
    mgr._redeploy_backoff["ghost"] = {"consecutive_failures": 2}
    mgr._missing_from_status["ghost"] = 7
    mgr._deleted_pending_redeploy.add("ghost")
    mgr._identity_warned.add("ghost")

    _run_until_dropped(mgr, {"other"}, mod._DROPPED_FROM_SERVE_TOLERANCE)

    assert "ghost" not in mgr._deployed_applications
    leftovers = {
        "_redeploy_backoff": "ghost" in mgr._redeploy_backoff,
        "_missing_from_status": "ghost" in mgr._missing_from_status,
        "_deleted_pending_redeploy": "ghost" in mgr._deleted_pending_redeploy,
        "_identity_warned": "ghost" in mgr._identity_warned,
        "_dropped_from_serve": "ghost" in mgr._dropped_from_serve,
    }
    assert not any(leftovers.values()), f"state left behind: {leftovers}"


def test_m_a_deploy_landing_mid_sweep_is_not_untracked(manager, monkeypatch):
    """The window INSIDE a single call, which arm I does not reach.

    Candidates are chosen, then the controller is probed, and only then are entries removed. A
    deploy can land in that gap. Its entry is a LIVE application under an id the sweep has
    already judged absent, so removal must be decided by identity — is THIS the entry I looked
    at? — and not by whether something with that id is present.

    The controller probe is the real await in the middle of the sweep, so it is used here as the
    moment the deploy lands. RED under a mutant that checks presence instead of identity, which
    every other arm survives.
    """
    mgr, mod = manager
    old = _entry()
    mgr._deployed_applications["recycled"] = old
    status = {"other"}
    for _ in range(mod._DROPPED_FROM_SERVE_TOLERANCE - 1):
        asyncio.run(mgr._untrack_applications_serve_has_dropped(status))

    fresh = _entry()
    landed = []

    async def a_deploy_lands_then_the_controller_answers():
        mgr._deployed_applications["recycled"] = fresh
        landed.append(True)
        return False

    monkeypatch.setattr(
        mod, "_controller_is_missing_off_loop", a_deploy_lands_then_the_controller_answers
    )
    dropped = asyncio.run(mgr._untrack_applications_serve_has_dropped(status))

    assert landed, (
        "the controller probe never ran, so this arm never created the race it is about — it "
        "would pass whatever the removal logic does"
    )
    assert dropped == [], f"untracked a deploy that landed mid-sweep: {dropped!r}"
    assert mgr._deployed_applications.get("recycled") is fresh, (
        "the entry of a deploy that landed during the sweep was removed, leaving a running "
        "application that the worker does not list — the very fault this file is about"
    )


def test_n_an_unreadable_serve_list_untracks_nothing(manager):
    """`_serve_application_names` returns None when Serve could not be read, which is NOT the
    same answer as "Serve holds nothing" — and only the second one says anything about any
    particular application.

    Treating None as an empty set would untrack every application the worker has the first time
    a status call failed three times. RED under a mutant that drops the None guard.
    """
    mgr, mod = manager
    for name in ("a", "b", "c"):
        mgr._deployed_applications[name] = _entry()

    dropped = _run_until_dropped(mgr, None, mod._DROPPED_FROM_SERVE_TOLERANCE + 3)

    assert dropped == []
    assert set(mgr._deployed_applications) == {"a", "b", "c"}, (
        f"an unreadable Serve list erased tracking entries: "
        f"{sorted(mgr._deployed_applications)}"
    )
    assert mgr._dropped_from_serve == {}, (
        "an unreadable list must not even accrue ticks, or three failed status calls untrack a "
        "healthy application"
    )
