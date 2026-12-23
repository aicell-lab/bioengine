"""One unhealthy replica does not make the worker redeploy the whole application.

Ray Serve reports an application as ``UNHEALTHY`` from the moment one replica
fails its health check until the replacement runs, and it repairs that by itself.
``monitor_applications`` used to redeploy on the first such observation. A
redeploy replaces every replica, so the healthy ones and the entry went too, with
the jobs running on them.

Both halves have to hold at once: an application that still serves is left alone,
and one that Serve cannot bring back is still redeployed. A fix that never
redeploys satisfies the first alone.
"""

from __future__ import annotations

import asyncio
import logging
from enum import Enum
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import bioengine.apps.manager as manager_module
from bioengine.apps.manager import (
    _REDEPLOY_MAX_ATTEMPTS,
    _SERVE_REPAIR_LASTING_SECONDS,
    _SERVE_REPAIR_MAX_FAILED_STARTS,
    _SERVE_REPAIR_MAX_SECONDS,
    AppsManager,
)

APP_ID = "model-finetune"
TICK = 10.0


class _State(str, Enum):
    """Serve's details carry an enum when they come as a model dump."""

    RUNNING = "RUNNING"
    STARTING = "STARTING"


class _Monitor:
    """The real ``monitor_applications`` on a simulated clock."""

    def __init__(self, monkeypatch, auto_redeploy: bool = True) -> None:
        self.now = 1_000_000.0
        monkeypatch.setattr(manager_module.time, "time", lambda: self.now)
        monkeypatch.setattr(
            manager_module,
            "_controller_is_missing_off_loop",
            AsyncMock(return_value=False),
        )
        is_deployed = asyncio.Event()
        is_deployed.set()
        m = object.__new__(AppsManager)
        m.logger = logging.getLogger("test.unhealthy")
        m.server = None
        m._redeploy_backoff = {}
        m._missing_from_status = {}
        m._deleted_pending_redeploy = set()
        m._identity_warned = set()
        m._last_controller_recovery = 0.0
        self.info = {
            "is_deployed": is_deployed,
            "last_updated_at": 1.0,
            "artifact_id": "bioimage-io/model-finetune",
            "version": "1.0.0",
            "auto_redeploy": auto_redeploy,
            "entry_deployment_name": "Entry",
            "built_app": SimpleNamespace(
                spec={"entry_id": "entry:Entry", "classes": {}}
            ),
            "deployment_task": None,
        }
        m._deployed_applications = {APP_ID: self.info}
        m.ray_cluster = MagicMock()
        m.ray_cluster.check_connection = AsyncMock()
        m.ray_cluster.call_with_reconnect = AsyncMock()
        self.details = m.ray_cluster.proxy_actor_handle.get_serve_instance_details
        self.details.remote = AsyncMock(return_value={})
        m.ray_cluster.proxy_actor_handle.get_replica_identities.remote = AsyncMock(
            return_value={}
        )
        m._deploy_application = AsyncMock()
        self.manager = m

    async def tick(
        self, state: str, deployments: dict | None, targets: dict | None = None
    ) -> int:
        """One monitor turn. ``deployments`` maps a name to {replica id: state};
        None means the details could not be read. Returns the redeploys so far."""
        self.manager.ray_cluster.call_with_reconnect.return_value = SimpleNamespace(
            applications={APP_ID: SimpleNamespace(status=SimpleNamespace(value=state))}
        )
        self.details.remote.return_value = (
            {}
            if deployments is None
            else {
                "applications": {
                    APP_ID: {
                        "deployments": {
                            name: {
                                "target_num_replicas": (targets or {}).get(
                                    name, max(len(replicas), 1)
                                ),
                                "replicas": [
                                    {"replica_id": rid, "state": s}
                                    for rid, s in replicas.items()
                                ],
                            }
                            for name, replicas in deployments.items()
                        }
                    }
                }
            }
        )
        await self.manager.monitor_applications()
        await asyncio.sleep(0)
        self.now += TICK
        return self.manager._deploy_application.await_count


@pytest.fixture
def monitor(monkeypatch):
    return _Monitor(monkeypatch)


HEALTHY = {"Entry": {"e": "RUNNING"}, "ProxyDeployment": {"p": "RUNNING"}}


async def test_one_bad_replica_among_healthy_ones_is_never_a_redeploy(monitor, caplog):
    """The defect. Even if the replacement keeps failing for an hour: the other
    replicas serve and work, and a redeploy would end that."""
    with caplog.at_level(logging.WARNING, logger="test.unhealthy"):
        for i in range(360):
            runtime = {
                "a": _State.RUNNING,
                "b": _State.RUNNING,
                f"new{i}": _State.STARTING,
            }
            assert await monitor.tick("UNHEALTHY", {**HEALTHY, "Runtime": runtime}) == 0
    # said once, not on every turn
    said = [r for r in caplog.records if "not redeploying" in r.getMessage()]
    assert len(said) == 1


async def test_a_deployment_without_a_replica_gets_a_chance_and_then_a_redeploy(
    monitor,
):
    """The other half. Every replacement dies in its constructor."""
    redeploys = []
    for i in range(_SERVE_REPAIR_MAX_FAILED_STARTS + 1):
        redeploys.append(
            await monitor.tick(
                "UNHEALTHY", {**HEALTHY, "Runtime": {f"try{i}": "STARTING"}}
            )
        )
    assert redeploys == [0] * _SERVE_REPAIR_MAX_FAILED_STARTS + [1]


async def test_one_long_start_is_not_interrupted_before_the_time_limit(monitor):
    """A replacement that loads a model for minutes. Redeploying begins it again."""
    down = {**HEALTHY, "Runtime": {"slow": "STARTING"}}
    turns = int(_SERVE_REPAIR_MAX_SECONDS / TICK)
    for _ in range(turns):
        assert await monitor.tick("UNHEALTHY", down) == 0
    assert await monitor.tick("UNHEALTHY", down) == 1


@pytest.mark.parametrize("deployments", [None, {}])
async def test_unreadable_details_wait_for_the_time_limit(monitor, deployments):
    """Neither "all serving" nor "down" can be claimed, so only time decides."""
    for _ in range(int(_SERVE_REPAIR_MAX_SECONDS / TICK)):
        assert await monitor.tick("UNHEALTHY", deployments) == 0
    assert await monitor.tick("UNHEALTHY", deployments) == 1


async def test_the_entry_alone_being_down_counts_as_down(monitor):
    """Healthy runtimes nobody can reach are not a serving application."""
    runtime = {"Runtime": {"a": "RUNNING", "b": "RUNNING"}}
    for i in range(_SERVE_REPAIR_MAX_FAILED_STARTS):
        await monitor.tick("UNHEALTHY", {**runtime, "Entry": {f"e{i}": "STARTING"}})
    assert await monitor.tick("UNHEALTHY", {**runtime, "Entry": {"e": "STARTING"}}) == 1


async def test_two_deployments_down_and_one_recovers_first(monitor):
    """A node dies and takes both with it. The runtimes are back while the entry
    is still in its slow first start. No start failed, so nothing is redeployed
    over the replicas Serve has just repaired."""
    entry = {"ProxyDeployment": {"p": "RUNNING"}, "Entry": {"e": "STARTING"}}
    runtime = {"a": "STARTING", "b": "STARTING", "c": "STARTING"}
    assert await monitor.tick("UNHEALTHY", {**entry, "Runtime": runtime}) == 0
    for up in ({"a"}, {"a", "b"}, {"a", "b", "c"}):
        now = {k: "RUNNING" if k in up else "STARTING" for k in runtime}
        assert await monitor.tick("UNHEALTHY", {**entry, "Runtime": now}) == 0
    for _ in range(40):
        assert await monitor.tick("UNHEALTHY", {**entry, "Runtime": now}) == 0
    assert monitor.info["serve_repair"]["deployments"]["Entry"]["failed"] == 0


async def test_two_deployments_down_and_the_other_one_really_fails(monitor):
    """The control for the case above: the runtimes are back, but the entry dies
    in its constructor each time."""
    runtime = {"Runtime": {"a": "RUNNING", "b": "RUNNING"}}
    await monitor.tick("UNHEALTHY", {"Runtime": {"a": "STARTING"}, "Entry": {}})
    for i in range(_SERVE_REPAIR_MAX_FAILED_STARTS):
        n = await monitor.tick("UNHEALTHY", {**runtime, "Entry": {f"e{i}": "STARTING"}})
        assert n == 0
    assert await monitor.tick("UNHEALTHY", {**runtime, "Entry": {"e": "STARTING"}}) == 1


async def test_the_budget_is_per_replica(monitor):
    """Three replicas that fail together are one failed try, not three."""
    down = {**HEALTHY}
    for i in range(_SERVE_REPAIR_MAX_FAILED_STARTS):
        down["Runtime"] = {f"{k}{i}": "STARTING" for k in "abc"}
        assert await monitor.tick("UNHEALTHY", down) == 0
    down["Runtime"] = {f"{k}-last": "STARTING" for k in "abc"}
    assert await monitor.tick("UNHEALTHY", down) == 1


async def test_replacements_that_run_only_for_a_moment_are_failed_ones(monitor):
    """Each replacement starts, runs briefly and fails its health check again, and
    Serve never reports the application as RUNNING in between. That is not a
    repair, so it must not go on for ever."""
    redeploys = []
    for i in range(_SERVE_REPAIR_MAX_FAILED_STARTS + 1):
        for state in ("STARTING", "STARTING", "RUNNING"):
            down = {**HEALTHY, "Runtime": {f"r{i}": state}}
            redeploys.append(await monitor.tick("UNHEALTHY", down))
    assert redeploys.index(1) == 3 * _SERVE_REPAIR_MAX_FAILED_STARTS


async def test_a_failure_while_the_deployment_serves_is_not_held_against_it(monitor):
    """A second replica of the deployment keeps failing while the first serves.
    That says nothing about whether the deployment can run."""
    await monitor.tick("UNHEALTHY", {**HEALTHY, "Runtime": {"x": "STARTING"}})
    for i in range(10):
        runtime = {"a": "RUNNING", f"b{i}": "STARTING"}
        assert await monitor.tick("UNHEALTHY", {**HEALTHY, "Runtime": runtime}) == 0
    assert monitor.info["serve_repair"]["deployments"]["Runtime"]["failed"] == 0


def _broken_chain(start_s: float, up_s: float = 30.0, stop_s: float = 20.0):
    """A deployment whose every replica breaks after ``up_s``. Serve starts the next
    one when it stops the last one, and says UNHEALTHY until the next one runs and
    the last one is gone. Returns the (status, replicas) at a time."""

    def at(t: float):
        period = start_s + up_s
        n, into = int(t // period), t % period
        running = into >= start_s
        replicas = {f"r{n}": "RUNNING" if running else "STARTING"}
        stopping = n > 0 and into < stop_s
        if stopping:
            replicas[f"r{n - 1}"] = "STOPPING"
        return ("RUNNING" if running and not stopping else "UNHEALTHY"), replicas

    return at


@pytest.mark.parametrize("start_s", [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 14.0])
@pytest.mark.parametrize("phase", [0.0, 3.0, 7.0])
@pytest.mark.parametrize("stop_s", [2.0, 20.0])
async def test_a_row_of_replicas_that_each_break_soon_is_not_a_recovery(
    monitor, start_s, phase, stop_s
):
    """The monitor looks every 10 s. With a short start, every look may find a
    running replica, but never the same one for long."""
    at = _broken_chain(start_s, stop_s=stop_s)
    noticed = first = None
    for i in range(720):  # two hours
        status, replicas = at(phase + i * TICK)
        if noticed is None and status == "UNHEALTHY":
            noticed = i * TICK
        if await monitor.tick(status, {**HEALTHY, "Runtime": replicas}):
            first = i * TICK
            break
    assert first is not None, "never redeployed in two hours"
    # the limit, and one more replica to break after it
    assert first - noticed <= _SERVE_REPAIR_MAX_SECONDS + start_s + 30 + 2 * TICK


@pytest.mark.parametrize("phase", range(0, 10, 2))
@pytest.mark.parametrize("every_s", [10.0, 10.1, 10.2, 10.35, 10.5])
async def test_the_time_limit_holds_with_the_timing_measured_on_a_real_worker(
    monitor, phase, every_s
):
    """Replicas that break after half a minute, a new one every 31.2 s, and Serve
    says UNHEALTHY for 14 % of the time. That runs in and out of step with the
    monitor, whose turns are 10 s and their own work apart, so it can go unseen for
    minutes."""
    at = _broken_chain(start_s=3.4, up_s=27.8, stop_s=4.4)
    begin = monitor.now
    noticed = first = None
    for i in range(720):
        monitor.now = begin + i * every_s
        status, replicas = at(phase + i * every_s)
        if noticed is None and status == "UNHEALTHY":
            noticed = i * every_s
        if await monitor.tick(status, {**HEALTHY, "Runtime": replicas}):
            first = i * every_s
            break
    assert first is not None
    assert first - noticed <= _SERVE_REPAIR_MAX_SECONDS + 60


async def test_a_row_is_ended_even_if_no_look_ever_finds_it_down(monitor):
    """Each look finds another running replica, for longer than the limit."""
    redeploys = []
    for i in range(int(_SERVE_REPAIR_MAX_SECONDS / TICK) + 1):
        up = {**HEALTHY, "Runtime": {f"r{i // 3}": "RUNNING"}}
        redeploys.append(await monitor.tick("UNHEALTHY", up))
    assert redeploys == [0] * (len(redeploys) - 1) + [1]


async def test_a_running_replica_is_not_redeployed_over_because_others_failed(monitor):
    """The tries are used up, but the last replacement runs, and it stays."""
    await monitor.tick("UNHEALTHY", {**HEALTHY, "Runtime": {}})
    for i in range(_SERVE_REPAIR_MAX_FAILED_STARTS + 2):
        up = {**HEALTHY, "Runtime": {f"r{i}": "RUNNING"}}
        assert await monitor.tick("UNHEALTHY", up) == 0
    record = monitor.info["serve_repair"]["deployments"]["Runtime"]
    assert record["failed"] > _SERVE_REPAIR_MAX_FAILED_STARTS
    for _ in range(120):
        assert await monitor.tick("UNHEALTHY", up) == 0


async def test_a_replacement_that_lasted_is_no_failed_one_when_it_goes(monitor):
    """It repaired the deployment. When it dies later, that is a new outage."""
    await monitor.tick("UNHEALTHY", {**HEALTHY, "Runtime": {"r0": "STARTING"}})
    for _ in range(int(_SERVE_REPAIR_LASTING_SECONDS / TICK) + 1):
        await monitor.tick("UNHEALTHY", {**HEALTHY, "Runtime": {"r0": "RUNNING"}})
    await monitor.tick("UNHEALTHY", {**HEALTHY, "Runtime": {"r1": "STARTING"}})
    assert monitor.info["serve_repair"]["deployments"]["Runtime"]["failed"] == 0


async def test_a_row_is_ended_even_if_it_reads_running_at_every_later_look(monitor):
    """Serve says UNHEALTHY only for a few seconds per failure. One look caught it,
    all later ones find the application RUNNING, with a new replica each time."""
    await monitor.tick("UNHEALTHY", {**HEALTHY, "Runtime": {"r": "STARTING"}})
    redeploys = []
    for i in range(int(_SERVE_REPAIR_MAX_SECONDS / TICK) + 20):
        up = {**HEALTHY, "Runtime": {f"r{i // 3}": "RUNNING"}}
        redeploys.append(await monitor.tick("RUNNING", up))
    # and the record went with it: the next row has its own ten minutes
    assert redeploys[-1] == 1
    first = redeploys.index(1)
    assert _SERVE_REPAIR_MAX_SECONDS <= (first + 1) * TICK
    assert (first + 1) * TICK <= _SERVE_REPAIR_MAX_SECONDS + 3 * TICK


async def test_a_young_replica_that_runs_is_left_alone_after_the_limit(monitor):
    """The row may just have ended. The time limit alone is no reason while the
    application reads RUNNING; it takes one more replica that broke."""
    await monitor.tick("UNHEALTHY", {**HEALTHY, "Runtime": {"r": "STARTING"}})
    n = int(_SERVE_REPAIR_MAX_SECONDS / TICK) - 3
    for i in range(n):
        up = {**HEALTHY, "Runtime": {f"r{i // 3}": "RUNNING"}}
        await monitor.tick("RUNNING", up)
    for _ in range(60):
        good = {**HEALTHY, "Runtime": {"good": "RUNNING"}}
        assert await monitor.tick("RUNNING", good) == 0
    assert "serve_repair" not in monitor.info


async def test_scaling_down_is_not_a_failure(monitor):
    """Autoscaling takes a young replica away again after a burst."""
    await monitor.tick("UNHEALTHY", {**HEALTHY, "Runtime": {"r": "STARTING"}})
    both = {**HEALTHY, "Runtime": {"r": "RUNNING", "extra": "RUNNING"}}
    await monitor.tick("RUNNING", both, targets={"Runtime": 2})
    one = {**HEALTHY, "Runtime": {"r": "RUNNING"}}
    await monitor.tick("RUNNING", one, targets={"Runtime": 1})
    assert monitor.info["serve_repair"]["deployments"]["Runtime"]["failed"] == 0


async def test_the_same_looks_at_one_replica_that_stays_are_a_recovery(monitor):
    """The counterpart: as many looks, all RUNNING, but one and the same replica."""
    await monitor.tick("UNHEALTHY", {**HEALTHY, "Runtime": {"r0": "STARTING"}})
    for i in range(720):
        status = "UNHEALTHY" if i % 3 else "RUNNING"
        up = {**HEALTHY, "Runtime": {"r1": "RUNNING", f"x{i}": "STARTING"}}
        assert await monitor.tick(status, up) == 0


async def test_a_redeploy_nobody_saw_pass_still_starts_anew(monitor):
    """The transition can be over between two looks. The record must not outlive
    the replicas it is about, or the next outage gets a redeploy at once."""
    for i in range(_SERVE_REPAIR_MAX_FAILED_STARTS + 1):
        n = await monitor.tick(
            "UNHEALTHY", {**HEALTHY, "Runtime": {f"r{i}": "STARTING"}}
        )
    assert n == 1
    assert "serve_repair" not in monitor.info
    for _ in range(5):
        await monitor.tick("RUNNING", {**HEALTHY, "Runtime": {"new": "RUNNING"}})
    for i in range(_SERVE_REPAIR_MAX_FAILED_STARTS):
        down = {**HEALTHY, "Runtime": {f"n{i}": "STARTING"}}
        assert await monitor.tick("UNHEALTHY", down) == 1


async def test_healthy_replicas_beside_a_dying_one_reset_nothing_and_lose_nothing(
    monitor,
):
    """What already ran when the trouble began is no failed replacement: three
    replicas die one after the other, and Serve still has its whole budget."""
    looks = [
        {"a": "STOPPING", "b": "RUNNING", "c": "RUNNING", "n1": "STARTING"},
        {"b": "STOPPING", "c": "STOPPING", "n1": "STARTING", "n2": "STARTING"},
    ]
    for runtime in looks:
        await monitor.tick("UNHEALTHY", {**HEALTHY, "Runtime": runtime})
    assert monitor.info["serve_repair"]["deployments"]["Runtime"]["failed"] == 0


LASTING = int(_SERVE_REPAIR_LASTING_SECONDS / TICK)


@pytest.mark.parametrize("state", ["UNHEALTHY", "RUNNING"])
@pytest.mark.parametrize("up_turns, lasts", [(LASTING, False), (LASTING + 1, True)])
async def test_only_a_recovery_that_lasts_starts_the_clock_again(
    monitor, state, up_turns, lasts
):
    """Both sides of the duration, whether Serve reports the whole application as
    RUNNING meanwhile or not. ``n`` turns are ``n - 1`` intervals apart."""
    slow = {**HEALTHY, "Runtime": {"a": "STARTING"}}
    nearly = int(_SERVE_REPAIR_MAX_SECONDS / TICK) - LASTING - 5
    for _ in range(nearly):
        assert await monitor.tick("UNHEALTHY", slow) == 0
    for _ in range(up_turns):
        await monitor.tick(state, {**HEALTHY, "Runtime": {"a": "RUNNING"}})
    again = {**HEALTHY, "Runtime": {"b": "STARTING"}}
    n = [await monitor.tick("UNHEALTHY", again) for _ in range(nearly)][-1]
    assert (n == 0) is lasts


@pytest.mark.parametrize("up_turns, lasts", [(LASTING, False), (LASTING + 1, True)])
async def test_only_a_recovery_that_lasts_starts_the_count_again(
    monitor, up_turns, lasts
):
    """The same for the failed starts: a replacement that breaks again soon after
    Serve called the application RUNNING is one more failed one."""
    n = 0
    for i in range(_SERVE_REPAIR_MAX_FAILED_STARTS + 1):
        await monitor.tick("UNHEALTHY", {**HEALTHY, "Runtime": {f"r{i}": "STARTING"}})
        for _ in range(up_turns):
            await monitor.tick("RUNNING", {**HEALTHY, "Runtime": {f"r{i}": "RUNNING"}})
        n = await monitor.tick("UNHEALTHY", {**HEALTHY, "Runtime": {}})
    assert (n == 0) is lasts


async def test_after_a_redeploy_serve_gets_a_fresh_chance(monitor):
    async def fail_starts(tag):
        for i in range(_SERVE_REPAIR_MAX_FAILED_STARTS + 1):
            n = await monitor.tick(
                "UNHEALTHY", {**HEALTHY, "Runtime": {f"{tag}{i}": "STARTING"}}
            )
        return n

    assert await fail_starts("a") == 1
    await monitor.tick("DEPLOYING", {**HEALTHY, "Runtime": {"n": "STARTING"}})
    assert "serve_repair" not in monitor.info
    down = {**HEALTHY, "Runtime": {"n": "STARTING"}}
    assert await monitor.tick("UNHEALTHY", down) == 1


async def test_a_deployment_scaled_to_zero_is_not_down(monitor, caplog):
    """Autoscaling may keep a deployment at zero replicas on purpose."""
    details = {**HEALTHY, "Runtime": {"a": "RUNNING"}, "Idle": {}}
    with caplog.at_level(logging.WARNING, logger="test.unhealthy"):
        for _ in range(90):
            assert await monitor.tick("UNHEALTHY", details, targets={"Idle": 0}) == 0
    assert not any("no running replica" in r.getMessage() for r in caplog.records)


async def test_deploy_failed_is_still_redeployed_at_once(monitor):
    """Serve has given up there, so there is nothing to wait for."""
    assert await monitor.tick("DEPLOY_FAILED", {**HEALTHY, "Runtime": {}}) == 1


async def test_an_app_that_stays_down_is_still_given_up_on(monitor):
    """The bound on the number of redeploys holds for this route too."""
    for i in range(2000):
        await monitor.tick("UNHEALTHY", {**HEALTHY, "Runtime": {f"r{i}": "STARTING"}})
    assert monitor.manager._deploy_application.await_count == _REDEPLOY_MAX_ATTEMPTS
    assert monitor.info["auto_redeploy_exhausted_at"] is not None


async def test_an_opted_out_app_is_not_redeployed(monkeypatch):
    monitor = _Monitor(monkeypatch, auto_redeploy=False)
    for i in range(100):
        assert await monitor.tick("UNHEALTHY", {"Runtime": {f"r{i}": "STARTING"}}) == 0
