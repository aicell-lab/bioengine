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

from bioengine.cluster.slurm_workers import RAY_PORT_SELECTION, SlurmWorkers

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
    assert (tmp_path / "ray-101").is_dir()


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


def test_the_job_removes_its_temp_dir(sbatch_script):
    assert re.search(r'^\s*rm -rf "\$RAY_TEMP_DIR"\s*$', sbatch_script, re.M)
    assert sbatch_script.index("ray start") < sbatch_script.index(
        'rm -rf "$RAY_TEMP_DIR"'
    )
