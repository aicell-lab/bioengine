"""On SLURM, Ray plans no more memory than its job may use.

Measured on a head whose job may use 33 GB: Ray booked 985 GB for replicas and planned
200 GB of shared memory for objects, because it looks at the whole machine.
"""

import asyncio
import inspect
import re
import tempfile
from types import SimpleNamespace

import pytest

from bioengine.cluster import ray_cluster as ray_cluster_module
from bioengine.cluster.job_memory import ray_memory_of_job
from bioengine.cluster.ray_cluster import RayCluster
from bioengine.worker.__main__ import create_parser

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


@pytest.mark.parametrize(
    "own, planned",
    [
        ({"head_memory_in_gb": 5}, (5 * GIB, 3 * GIB)),
        ({"head_object_store_memory_in_gb": 1.5}, (21 * GIB, int(1.5 * GIB))),
        (
            {"head_memory_in_gb": 5, "head_object_store_memory_in_gb": 1},
            (5 * GIB, 1 * GIB),
        ),
    ],
    ids=["replicas", "objects", "both"],
)
async def test_the_operators_own_values_win(monkeypatch, own, planned):
    command = await _head_command(monkeypatch, "slurm", 30 * GIB, **own)
    assert _planned(command) == planned


async def test_the_operator_can_set_the_object_store_on_a_single_machine(monkeypatch):
    command = await _head_command(
        monkeypatch, "single-machine", None, head_object_store_memory_in_gb=2
    )
    assert _planned(command) == (None, 2 * GIB)


def test_the_option_reaches_the_cluster():
    options = vars(
        create_parser().parse_args(
            ["--mode", "slurm", "--head-object-store-memory-in-gb", "1.5"]
        )
    )
    assert options["head_object_store_memory_in_gb"] == 1.5
    assert "head_object_store_memory_in_gb" in inspect.signature(RayCluster).parameters


@pytest.mark.parametrize("mode, limit", [("slurm", None), ("single-machine", 30 * GIB)])
async def test_otherwise_ray_decides_as_before(monkeypatch, mode, limit):
    assert _planned(await _head_command(monkeypatch, mode, limit)) == (None, None)
