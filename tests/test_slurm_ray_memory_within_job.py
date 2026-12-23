"""On SLURM, Ray plans no more memory than its job may use.

Measured on a head whose job may use 33 GB: Ray booked 985 GB for replicas and planned
200 GB of shared memory for objects, because it looks at the whole machine.
"""

import asyncio
import logging
import re
import tempfile
from types import SimpleNamespace

import pytest

from bioengine.cluster import ray_cluster as ray_cluster_module
from bioengine.cluster.job_memory import job_memory_for, ray_memory_of_job
from bioengine.cluster.ray_cluster import RayCluster
from bioengine.cluster.slurm_workers import SlurmWorkers

GIB = 1024**3


def _planned(command):
    """What a ``ray start`` command gives Ray, as (replicas, object store) in bytes."""
    values = []
    for flag in ("--memory", "--object-store-memory"):
        found = re.findall(rf"(?<!\S){flag}=(\d+)(?!\S)", command)
        assert len(found) <= 1, command
        values.append(int(found[0]) if found else None)
    return tuple(values)


@pytest.mark.parametrize("gib", [4, 31, 256, 1000])
def test_the_shares_leave_room_for_rays_own_processes(gib):
    replicas, object_store = ray_memory_of_job(gib * GIB)
    assert replicas == pytest.approx(0.7 * gib * GIB, rel=1e-6)
    assert object_store == pytest.approx(0.1 * gib * GIB, rel=1e-6)


# --------------------------------------------------------------------------- #
# The head
# --------------------------------------------------------------------------- #


async def _head_command(monkeypatch, mode, limit, **kwargs):
    calls = []

    class _Process:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def fake_exec(program, *args, **_):
        calls.append(" ".join(args))
        return _Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(RayCluster, "_update_symlink", lambda self, path: None)
    monkeypatch.setattr(RayCluster, "_check_slurm_available", lambda self: None)
    monkeypatch.setattr(ray_cluster_module, "cgroup_memory_limit", lambda: limit)
    monkeypatch.setattr(
        ray_cluster_module, "SlurmWorkers", lambda *a, **k: SimpleNamespace()
    )
    with tempfile.TemporaryDirectory(dir="/tmp") as temp_dir:
        cluster = RayCluster(
            mode=mode,
            head_node_address="127.0.0.1",
            head_num_cpus=1,
            ray_temp_dir=temp_dir,
            force_clean_up=False,
            worker_workspace_dir=temp_dir if mode == "slurm" else None,
            **kwargs,
        )
        await cluster._start_cluster()
    return next(call for call in calls if call.startswith("start --head"))


async def test_the_head_plans_within_its_job(monkeypatch):
    limit = 31800 * 1024**2
    command = await _head_command(monkeypatch, "slurm", limit)
    replicas, object_store = _planned(command)
    assert replicas == 21 * GIB
    assert object_store == int(0.1 * limit)
    assert replicas + object_store <= limit


async def test_the_operators_memory_leaves_the_object_store_in_place(monkeypatch):
    command = await _head_command(monkeypatch, "slurm", 30 * GIB, head_memory_in_gb=5)
    assert _planned(command) == (5 * GIB, 3 * GIB)


@pytest.mark.parametrize("mode, limit", [("slurm", None), ("single-machine", 30 * GIB)])
async def test_otherwise_ray_decides_as_before(monkeypatch, mode, limit):
    assert _planned(await _head_command(monkeypatch, mode, limit)) == (None, None)


# --------------------------------------------------------------------------- #
# The GPU jobs
# --------------------------------------------------------------------------- #


def _workers(tmp_path, **kwargs):
    return SlurmWorkers(
        ray_cluster=SimpleNamespace(address="10.0.0.1:6379"),
        worker_workspace_dir=tmp_path,
        image="bioengine-worker.sif",
        log_file=None,
        **kwargs,
    )


def _job(workers, num_gpus, num_cpus, mem_in_gb_per_cpu):
    """The memory SLURM is asked for, and what Ray is told, in the real script."""
    path = workers._create_sbatch_script(
        num_gpus=num_gpus,
        num_cpus=num_cpus,
        mem_in_gb_per_cpu=mem_in_gb_per_cpu,
        time_limit="01:00:00",
        further_slurm_args=[],
    )
    with open(path) as f:
        script = f.read()
    cpus = int(re.search(r"#SBATCH --cpus-per-task=(\d+)", script)[1])
    per_cpu = int(re.search(r"#SBATCH --mem-per-cpu=(\d+)G", script)[1])
    return cpus * per_cpu * GIB, _planned(script)


@pytest.mark.parametrize("shape", [(1, 16, 16), (0, 1, 4), (2, 8, 3)])
def test_a_gpu_job_plans_within_its_job(tmp_path, shape):
    job, (replicas, object_store) = _job(_workers(tmp_path), *shape)
    assert (replicas, object_store) == ray_memory_of_job(job)
    assert replicas + object_store <= job


@pytest.mark.parametrize("cpus", [0.5, 1, 7, 16, 24])
@pytest.mark.parametrize("gib", [0, 1, 40, 179, 179.2, 180, 256, 700])
def test_the_job_for_a_replica_has_room_for_it(tmp_path, cpus, gib):
    """Otherwise the replica never fits, and every turn asks for one more job."""
    workers = _workers(tmp_path, default_num_cpus=16, default_mem_in_gb_per_cpu=16)
    request = {"CPU": cpus, "GPU": 1, "memory": gib * GIB}
    shape = workers._requested_resources(request)
    job, (replicas, _) = _job(workers, *shape)
    assert replicas >= int(gib * GIB)
    # Not more than needed either: one step of 1 GB per CPU above it, or the default.
    assert job <= max(shape[1] * 16 * GIB, job_memory_for(gib * GIB) + shape[1] * GIB)


def test_a_replica_with_one_cpu_does_not_multiply_its_memory(tmp_path):
    """It asked for 40 GB, and the job got 40 GB for each of its 16 CPUs."""
    workers = _workers(tmp_path, default_num_cpus=16, default_mem_in_gb_per_cpu=16)
    request = {"CPU": 1, "GPU": 1, "memory": 40 * GIB}
    assert workers._requested_resources(request) == (1, 16, 16)
