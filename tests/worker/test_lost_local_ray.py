"""A worker whose own Ray is gone must not hang, it must exit.

A worker on a single machine or on SLURM runs Ray itself. When its raylet died, the next call to Ray Serve
never returned: Ray retries calls to the Serve controller for ever and its client waits
without a limit. The monitoring loop stopped, the process stayed alive, and no restart
policy started it again.
"""

import asyncio
import logging
import os
import signal
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from bioengine.apps import manager as manager_module
from bioengine.cluster import ray_cluster as ray_cluster_module
from bioengine.cluster.ray_cluster import (
    LocalRayLostError,
    RayCallTimeoutError,
    RayCluster,
    psutil,
)
from bioengine.worker import worker as worker_module
from bioengine.worker.worker import BioEngineWorker


def _cluster(mode="single-machine") -> RayCluster:
    cluster = object.__new__(RayCluster)
    cluster.mode = mode
    cluster.logger = logging.getLogger("test.lost_local_ray")
    cluster._local_ray_processes = []
    cluster._local_ray_lost_at = None
    cluster._abandoned_calls = []
    cluster._last_abandoned_at = 0.0
    return cluster


@pytest.fixture
def never():
    """A call that does not return until the test is over."""
    release = threading.Event()
    yield lambda: release.wait(30)
    release.set()


@pytest.fixture
def short_limits(monkeypatch):
    monkeypatch.setattr(ray_cluster_module, "LOCAL_RAY_CALL_TIMEOUT_S", 0.05)
    monkeypatch.setattr(ray_cluster_module, "LOCAL_RAY_DELETE_TIMEOUT_S", 1.0)


# --- calls into the local Ray -----------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["single-machine", "slurm"])
async def test_a_call_that_never_returns_is_given_up(mode, never, short_limits):
    with pytest.raises(RayCallTimeoutError, match="did not answer"):
        await asyncio.wait_for(_cluster(mode).call_with_reconnect(never), 5)


@pytest.mark.asyncio
async def test_a_delete_gets_more_time_than_a_read(short_limits):
    def delete(name):
        time.sleep(0.3)  # longer than a read may take
        return f"{name} deleted"

    assert await _cluster().call_with_reconnect(delete, "app") == "app deleted"


@pytest.mark.asyncio
async def test_the_error_of_a_call_is_passed_on():
    def delete():
        raise TimeoutError("Ray's own limit")  # serve.delete raises this itself

    with pytest.raises(TimeoutError, match="Ray's own limit"):
        await _cluster().call_with_reconnect(delete)


@pytest.mark.asyncio
async def test_calls_that_never_return_do_not_pile_up(never, short_limits, monkeypatch):
    cluster, before = _cluster(), threading.active_count()

    for _ in range(20):
        with pytest.raises(RayCallTimeoutError):
            await cluster.call_with_reconnect(never)
    assert threading.active_count() - before == ray_cluster_module._ABANDONED_CALLS_FREE

    # One more is tried after a while, so that a Ray which answers again is noticed.
    monkeypatch.setattr(ray_cluster_module, "_ABANDONED_CALL_RETRY_S", 0.0)
    assert await cluster.call_with_reconnect(lambda: "back") == "back"


@pytest.mark.asyncio
async def test_calls_that_return_late_free_their_place(short_limits):
    cluster, release = _cluster(), threading.Event()
    for _ in range(ray_cluster_module._ABANDONED_CALLS_FREE):
        with pytest.raises(RayCallTimeoutError):
            await cluster.call_with_reconnect(lambda: release.wait(30))

    release.set()
    await asyncio.sleep(0.2)
    assert await cluster.call_with_reconnect(lambda: "back") == "back"


@pytest.mark.asyncio
async def test_an_external_cluster_keeps_waiting(short_limits):
    """There the stuck loop stops the heartbeat, and the liveness probe acts on it."""

    def slow():
        time.sleep(0.3)
        return "answer"

    assert await _cluster("external-cluster").call_with_reconnect(slow) == "answer"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode, given_up", [("single-machine", True), ("external-cluster", False)]
)
async def test_reads_from_the_proxy_actor(mode, given_up, monkeypatch):
    monkeypatch.setattr(manager_module, "CLUSTER_STATE_TIMEOUT_S", 0.05)

    async def answer():
        await asyncio.sleep(0.3)
        return "answer"

    read = manager_module._read_proxy_actor(SimpleNamespace(mode=mode), answer())
    if given_up:
        with pytest.raises(RuntimeError, match="did not answer"):
            await read
    else:
        assert await read == "answer"


# --- is the local Ray gone? ---------------------------------------------------------------


@pytest.fixture
def ray_processes():
    """Two real processes in the place of the raylet and the GCS server."""
    started = [subprocess.Popen(["sleep", "60"]) for _ in range(2)]
    yield started
    for process in started:
        process.kill()
        process.wait()


def _with_processes(processes, mode="single-machine"):
    cluster = _cluster(mode)
    cluster._local_ray_processes = [psutil.Process(p.pid) for p in processes]
    return cluster


@pytest.mark.parametrize("victim", [0, 1])
@pytest.mark.parametrize("reaped", [True, False])
def test_a_missing_process_means_ray_is_gone(ray_processes, victim, reaped):
    cluster = _with_processes(ray_processes)
    assert cluster.local_ray_lost_seconds() is None

    ray_processes[victim].kill()
    if reaped:
        ray_processes[victim].wait()
    else:
        time.sleep(0.3)  # stays behind as a zombie, as in a container

    first = cluster.local_ray_lost_seconds()
    time.sleep(0.1)
    assert first is not None and cluster.local_ray_lost_seconds() >= first + 0.1


def test_a_stalled_ray_is_not_gone(ray_processes):
    cluster = _with_processes(ray_processes)
    os.kill(ray_processes[0].pid, signal.SIGSTOP)

    assert cluster.local_ray_lost_seconds() is None


def test_nothing_is_claimed_about_processes_that_were_never_found():
    assert _cluster().local_ray_lost_seconds() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["single-machine", "slurm", "external-cluster"])
async def test_a_starting_cluster_remembers_its_own_processes(
    ray_processes, mode, monkeypatch
):
    cluster = _cluster(mode)
    cluster.is_ready = asyncio.Event()

    async def nothing(*_):
        return None

    for name in ("_start_cluster", "_connect_to_cluster", "monitor_cluster"):
        monkeypatch.setattr(cluster, name, nothing, raising=False)
    for name in ("_set_head_node_address", "_set_serve_http_url"):
        monkeypatch.setattr(cluster, name, lambda: None, raising=False)
    raylet, gcs = (psutil.Process(p.pid) for p in ray_processes)
    cluster._find_cluster_processes = lambda: [[raylet], [], [gcs]]

    await cluster.start()
    assert cluster.local_ray_lost_seconds() is None
    ray_processes[0].kill()
    ray_processes[0].wait()
    noticed = cluster.local_ray_lost_seconds() is not None
    assert noticed is (mode != "external-cluster")


@pytest.mark.asyncio
async def test_the_rest_of_a_lost_ray_is_removed(ray_processes, tmp_path):
    """Without a call into Ray, which would never return."""
    cluster = _with_processes(ray_processes)
    cluster.is_ready = asyncio.Event()
    cluster.is_ready.set()
    cluster.lock_file = tmp_path / "bioengine.lock"
    cluster.lock_file.touch()
    withdrawn = []
    cluster._withdraw_host_census = lambda: withdrawn.append(1)
    gcs = psutil.Process(ray_processes[1].pid)
    cluster._find_cluster_processes = lambda: [[], [], [gcs]]

    await cluster.discard_lost_local_ray()

    assert not gcs.is_running()
    assert not cluster.lock_file.exists() and not cluster.is_ready.is_set()
    assert withdrawn


# --- the worker -------------------------------------------------------------------------


def _worker(cluster) -> BioEngineWorker:
    worker = object.__new__(BioEngineWorker)
    worker.logger = cluster.logger
    worker.ray_cluster = cluster
    worker.server = None
    worker._local_ray_loss_logged = False
    return worker


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["single-machine", "slurm"])
async def test_a_worker_gives_up_when_its_own_ray_is_gone(
    ray_processes, mode, monkeypatch, caplog
):
    worker = _worker(_with_processes(ray_processes, mode))
    await worker._check_local_ray()
    assert not caplog.records

    ray_processes[0].kill()
    ray_processes[0].wait()
    await worker._check_local_ray()  # just gone: not yet
    await worker._check_local_ray()
    assert len(caplog.records) == 1 and "is gone" in caplog.text

    monkeypatch.setattr(worker_module, "_LOCAL_RAY_LOST_EXIT_S", 0.0)
    with pytest.raises(LocalRayLostError):
        await worker._check_local_ray()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["single-machine", "slurm"])
async def test_a_stalled_ray_does_not_end_the_worker(ray_processes, mode, monkeypatch):
    """An exit costs the running jobs, so only a missing process may cause it."""
    monkeypatch.setattr(worker_module, "_LOCAL_RAY_LOST_EXIT_S", 0.0)
    worker = _worker(_with_processes(ray_processes, mode))
    for process in ray_processes:
        os.kill(process.pid, signal.SIGSTOP)

    await worker._check_local_ray()


class _Exited(BaseException):
    pass


def _start_loop(worker, monkeypatch, steps) -> asyncio.Task:
    """Start the real monitoring loop with these steps in place of the real ones."""

    async def nothing():
        return None

    for name in (
        "_fetch_geo_location",
        "_check_service_registration",
        "_check_token_expiry",
        "_ping_data_server",
        "_discover_data_server",
        "_refresh_datasets",
    ):
        monkeypatch.setattr(worker, name, nothing, raising=False)
    worker.ray_cluster.check_connection = nothing
    worker.ray_cluster.monitor_cluster = steps.get("cluster", nothing)
    worker.apps_manager = SimpleNamespace(
        monitor_applications=steps.get("applications", nothing)
    )
    worker.is_ready = asyncio.Event()
    worker.is_ready.set()
    worker.monitoring_interval_seconds = 0
    worker._last_monitoring = 0
    worker.heartbeat_file = None
    worker._monitor_degraded_threshold = 5
    worker._touch_heartbeat = lambda *_: None

    async def cleaned():
        return None

    worker._cleanup = cleaned
    return asyncio.create_task(
        worker._create_monitoring_task(backoff_initial_seconds=0, backoff_max_seconds=0)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode, squeue, named",
    [
        ("single-machine", None, "180s. Exiting"),
        ("slurm", ["41", "42"], "It leaves these SLURM jobs: 41, 42."),
        ("slurm", [], "No SLURM jobs of this worker could be listed."),
        ("slurm", OSError("no squeue"), "Its SLURM jobs could not be listed"),
    ],
)
async def test_the_loop_ends_the_process_with_an_error(
    ray_processes, mode, squeue, named, monkeypatch, caplog
):
    worker = _worker(_with_processes(ray_processes, mode))
    monkeypatch.setattr(worker_module, "_LOCAL_RAY_LOST_EXIT_S", 0.0)
    monkeypatch.setattr(worker_module, "_LOST_RAY_CLEANUP_TIMEOUT_S", 0.1)
    monkeypatch.setattr(
        worker.ray_cluster, "local_ray_lost_seconds", lambda: 180.0, raising=False
    )
    codes = []

    async def get_job_status():
        if isinstance(squeue, Exception):
            raise squeue
        jobs = [{"job_id": job} for job in squeue]
        return {"running": jobs[:1], "queued": jobs[1:]}

    def leave(code):
        codes.append(code)
        raise _Exited

    async def stuck_cleanup():
        await asyncio.sleep(60)

    worker.ray_cluster.slurm_workers = SimpleNamespace(get_job_status=get_job_status)
    monkeypatch.setattr(worker_module.os, "_exit", leave)
    worker.ray_cluster.discard_lost_local_ray = stuck_cleanup

    with pytest.raises(_Exited):
        await asyncio.wait_for(_start_loop(worker, monkeypatch, {}), 5)
    assert codes == [1]
    last = caplog.records[-1].getMessage()
    assert "has been gone for 180s" in last and named in last
    assert last.endswith("Exiting with code 1.")


@pytest.mark.asyncio
async def test_a_stuck_step_does_not_stop_the_loop(monkeypatch, caplog):
    worker = _worker(_cluster())
    monkeypatch.setattr(worker_module, "_MONITORING_STEP_TIMEOUT_S", 0.05)
    later = []

    async def stuck():
        await asyncio.sleep(60)

    async def applications():
        later.append(1)
        if len(later) == 2:
            worker.is_ready.clear()

    steps = {"cluster": stuck, "applications": applications}
    await asyncio.wait_for(_start_loop(worker, monkeypatch, steps), 5)
    assert len(later) == 2
    assert "did not finish within" in caplog.text


@pytest.mark.asyncio
async def test_a_stop_that_arrives_as_a_step_ends_is_not_lost(monkeypatch):
    """``stop()`` cancels the loop once. A lost cancel means a worker that never stops."""
    worker = _worker(_cluster())
    running = {}

    async def step():
        if not running.get("sent"):
            running["sent"] = True
            asyncio.get_running_loop().call_soon(running["loop"].cancel)

    running["loop"] = _start_loop(worker, monkeypatch, {"cluster": step})
    done, _ = await asyncio.wait({running["loop"]}, timeout=5)

    worker.is_ready.clear()  # ends the loop in any case
    assert running.get("sent") and done
