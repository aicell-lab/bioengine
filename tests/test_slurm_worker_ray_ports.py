"""Each SLURM worker job gets its own Ray ports and its own temp dir.

A GPU node on an HPC site usually runs several jobs at once, and they share one
network namespace and one /tmp. ``ray start`` binds some agent ports at fixed
defaults (the dashboard agent's HTTP port is 52365), so when two of this
worker's 1-GPU jobs landed on one node the second raylet failed with
``bind: Address already in use`` and its job ended within a minute. Without
``--temp-dir`` a worker node also reuses the head's temp dir, so two raylets on
one node shared one session directory.

These run the job-script fragment in a real bash and assert on the generated
script text, which is the artefact that actually runs on the compute node.
"""

import re
import shutil
import subprocess

import pytest

import asyncio
import signal
import sys
import time
from types import SimpleNamespace

from bioengine.cluster import slurm_workers as slurm_workers_module
from bioengine.cluster.slurm_workers import (
    RAY_PORT_SELECTION,
    SCOPED_RAY_STOP,
    SlurmWorkers,
    scoped_ray_stop_argv,
)

PORT_FLAGS = {
    "--node-manager-port": "RAY_NODE_MANAGER_PORT",
    "--object-manager-port": "RAY_OBJECT_MANAGER_PORT",
    "--dashboard-agent-listen-port": "RAY_DASHBOARD_AGENT_LISTEN_PORT",
    "--dashboard-agent-grpc-port": "RAY_DASHBOARD_AGENT_GRPC_PORT",
    "--runtime-env-agent-port": "RAY_RUNTIME_ENV_AGENT_PORT",
    "--metrics-export-port": "RAY_METRICS_EXPORT_PORT",
}


class _RayCluster:
    address = "ray://head.example:10001"


@pytest.fixture
def sbatch_script(tmp_path):
    workers = SlurmWorkers(
        ray_cluster=_RayCluster(),
        worker_workspace_dir=str(tmp_path),
        image="ghcr.io/aicell-lab/bioengine-worker:test",
    )
    path = workers._create_sbatch_script(
        num_gpus=1,
        num_cpus=4,
        mem_in_gb_per_cpu=8,
        time_limit="1:00:00",
        further_slurm_args=[],
    )
    return open(path, encoding="utf-8").read()


def _run_fragment(tmp_path, job_id):
    """Run the fragment as the job script would, and read back what it set."""
    script = (
        RAY_PORT_SELECTION.replace("/tmp/ray-", f"{tmp_path}/ray-")
        + "\n"
        + "".join(f'echo "{v}=${v}"\n' for v in PORT_FLAGS.values())
        + 'echo "RAY_TEMP_DIR=$RAY_TEMP_DIR"\n'
    )
    out = subprocess.run(
        ["bash", "-c", script],
        env={"SLURM_JOB_ID": job_id, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_two_jobs_on_one_node_get_their_own_ports_and_temp_dirs(tmp_path):
    first = _run_fragment(tmp_path, "101")
    second = _run_fragment(tmp_path, "102")
    for env in (first, second):
        ports = [int(env[v]) for v in PORT_FLAGS.values()]
        assert len(set(ports)) == len(ports), ports
        assert all(20000 <= p < 52000 for p in ports), ports
    assert first["RAY_TEMP_DIR"] != second["RAY_TEMP_DIR"]
    assert first["RAY_TEMP_DIR"].endswith("/ray-101")


def test_ray_start_uses_every_port_the_fragment_chooses(sbatch_script):
    """The headline: on main ``ray start`` named none of these, so Ray fell
    back to its fixed defaults and the second job on a node could not bind."""
    ray_start = next(line for line in sbatch_script.splitlines() if "ray start" in line)
    for flag, var in PORT_FLAGS.items():
        assert f'{flag}="${var}"' in ray_start, flag
    assert '--temp-dir="$RAY_TEMP_DIR"' in ray_start


def test_ports_are_chosen_before_the_container_starts(sbatch_script):
    assert RAY_PORT_SELECTION.splitlines()[0] in sbatch_script
    assert sbatch_script.index("RAY_TEMP_DIR=") < sbatch_script.index("ray start")


def test_the_job_removes_its_temp_dir_on_exit_and_on_term(tmp_path):
    """The temp dir holds the job's pip environments. It must go when Ray
    returns and also when the job is terminated mid-run."""
    fragment = RAY_PORT_SELECTION.replace("/tmp/ray-", f"{tmp_path}/ray-")
    env = {"SLURM_JOB_ID": "201", "PATH": "/usr/bin:/bin"}
    subprocess.run(["bash", "-c", fragment + "\ntrue\n"], env=env, check=True)
    assert not (tmp_path / "ray-201").exists()

    env["SLURM_JOB_ID"] = "202"
    job = subprocess.Popen(["bash", "-c", fragment + "\nsleep 30 & wait\n"], env=env)
    for _ in range(100):
        if (tmp_path / "ray-202").is_dir():
            break
        time.sleep(0.05)
    assert (tmp_path / "ray-202").is_dir()
    job.send_signal(signal.SIGTERM)
    job.wait(timeout=10)
    assert not (tmp_path / "ray-202").exists()


# --------------------------------------------------------------------------- #
# Stopping one job must not stop its neighbour on the same node
# --------------------------------------------------------------------------- #


def _fake_ray_process(tmp_path, job_id):
    """A process whose command line names a job's session dir, as Ray's do."""
    return subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time; time.sleep(60)",
            f"--session-dir={tmp_path}/ray-{job_id}/session_2026",
        ]
    )


def _stop(marker):
    subprocess.run(
        [sys.executable, "-c", SCOPED_RAY_STOP, marker, "0"], check=True, timeout=30
    )


def test_stopping_one_job_leaves_the_neighbour_job_running(tmp_path):
    first = _fake_ray_process(tmp_path, "101")
    neighbour = _fake_ray_process(tmp_path, "102")
    try:
        _stop(f"{tmp_path}/ray-101/")
        assert first.wait(timeout=15) is not None
        assert neighbour.poll() is None, "the neighbour job's process was stopped"
    finally:
        for p in (first, neighbour):
            p.kill()
            p.wait()


def test_control_an_unscoped_stop_kills_both(tmp_path):
    """What ``ray stop`` did: matched every Ray process on the node. Shows the
    test above can tell a scoped stop from an unscoped one."""
    first = _fake_ray_process(tmp_path, "101")
    neighbour = _fake_ray_process(tmp_path, "102")
    try:
        _stop(f"{tmp_path}/ray-")
        assert first.wait(timeout=15) is not None
        assert neighbour.wait(timeout=15) is not None
    finally:
        for p in (first, neighbour):
            p.kill()
            p.wait()


def test_the_stop_marker_is_the_job_temp_dir_the_job_script_uses():
    argv = scoped_ray_stop_argv("4242")
    assert argv[3] == "/tmp/ray-4242/"
    assert 'RAY_TEMP_DIR="/tmp/ray-$SLURM_JOB_ID"' in RAY_PORT_SELECTION


async def test_closing_a_worker_runs_the_scoped_stop_not_ray_stop(monkeypatch):
    """Drives the real ``_close_worker``: the command it starts on the node
    must be the scoped stop for that job, never ``ray stop``."""
    started = []

    class _Remote:
        def __init__(self, fn):
            self.fn = fn

        def remote(self, *args):
            self.fn(*args)
            fut = asyncio.get_event_loop().create_future()
            fut.set_result(None)
            return fut

    monkeypatch.setattr(
        slurm_workers_module.ray, "remote", lambda **kw: (lambda fn: _Remote(fn))
    )
    monkeypatch.setattr(
        subprocess, "Popen", lambda argv, **kw: started.append(list(argv))
    )

    w = SlurmWorkers.__new__(SlurmWorkers)
    w.logger = slurm_workers_module.logging.getLogger("test")
    w.grace_period = 1
    w.ray_cluster = SimpleNamespace(status={"nodes": {}})
    w.worker_deletion_tasks = {}

    async def cancel_jobs(ids):
        return ids

    w._cancel_jobs = cancel_jobs
    await SlurmWorkers._close_worker(w, "node-a", "4242")

    assert len(started) == 1
    argv = started[0]
    assert argv[0] == sys.executable
    assert argv[3] == "/tmp/ray-4242/"
    assert "stop" not in argv[:2]
