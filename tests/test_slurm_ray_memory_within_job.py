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
from bioengine.cluster.job_memory import OBJECT_STORE_MINIMUM, ray_memory_of_job
from bioengine.cluster.ray_cluster import RayCluster
from bioengine.cluster.slurm_workers import SlurmWorkers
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


def test_ray_starts_with_the_smallest_object_store():
    """Ray 2.55 refuses less than 75 MiB."""
    assert OBJECT_STORE_MINIMUM >= 75 * 1024**2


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


@pytest.mark.parametrize(
    "mount_gib, own_gib, claimed_gib",
    [(64, None, 64), (64, 2, 2), (1, 2, 1), (None, 2, 2), (None, None, None)],
)
def test_the_claim_on_the_host_counts_what_ray_can_use(
    monkeypatch, mount_gib, own_gib, claimed_gib
):
    """Other workers on the host are warned by this number."""
    in_bytes = lambda gib: None if gib is None else gib * GIB
    monkeypatch.setattr(
        ray_cluster_module.host_census, "shm_size_bytes", lambda: in_bytes(mount_gib)
    )
    config = {
        "head_memory_in_gb": 4,
        "head_object_store_memory_in_gb": own_gib,
        "head_num_cpus": 1,
        "head_num_gpus": 0,
    }
    cluster = SimpleNamespace(ray_cluster_config=config, mode="single-machine")
    claim = RayCluster._own_advertisement(cluster)
    assert claim["shm_size_bytes"] == in_bytes(claimed_gib)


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


# --------------------------------------------------------------------------- #
# The GPU jobs
# --------------------------------------------------------------------------- #

DEFAULT_JOB = 16 * 16  # GB


def _workers(tmp_path):
    return SlurmWorkers(
        ray_cluster=SimpleNamespace(address="10.0.0.1:6379"),
        worker_workspace_dir=tmp_path,
        image="bioengine-worker.sif",
        default_num_cpus=16,
        default_mem_in_gb_per_cpu=16,
        default_num_gpus=1,
    )


def _asked_and_planned(script):
    """The memory SLURM is asked for, and what Ray is told, in bytes."""
    cpus = int(re.search(r"#SBATCH --cpus-per-task=(\d+)", script)[1])
    per_cpu = int(re.search(r"#SBATCH --mem-per-cpu=(\d+)G", script)[1])
    return cpus * per_cpu * GIB, _planned(script)


async def _submit_for(workers, monkeypatch, *requests, expected=None):
    """The scripts that one real scale-up turn submits for these pending replicas."""
    scripts = []

    async def submit(path, delete_script):
        scripts.append(open(path).read())
        return str(len(scripts))

    async def no_jobs(*args):
        return {}

    async def cancel(_):
        return []

    demands = [{"required_resources": request} for request in requests]
    workers.ray_cluster.status = {
        "nodes": {},
        "cluster": {"pending_resources": {"demands": demands, "total": len(demands)}},
    }
    workers.max_workers = workers.max_pending_workers = 8
    monkeypatch.setattr(workers, "_submit_job", submit)
    monkeypatch.setattr(workers, "_get_jobs", no_jobs)
    monkeypatch.setattr(workers, "_cancel_jobs", cancel)
    await workers._check_scale_up()
    tasks = set(workers.worker_creation_tasks)
    while len(scripts) < (len(requests) if expected is None else expected):
        await asyncio.sleep(0.01)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    return scripts


def _request(gib, cpus=1):
    return {"CPU": cpus, "GPU": 1, "memory": gib * GIB}


@pytest.mark.parametrize("cpus", [1, 16, 24])
@pytest.mark.parametrize("gib", [0, 1, 40, 179, 180, 255, 256])
async def test_the_job_for_a_replica_has_room_for_it(tmp_path, monkeypatch, cpus, gib):
    """Otherwise the replica never fits, and every turn asks for one more job."""
    workers = _workers(tmp_path)
    (script,) = await _submit_for(workers, monkeypatch, _request(gib, cpus))
    asked, (replicas, object_store) = _asked_and_planned(script)
    # Never a larger job than before, which might not fit on any node.
    assert asked == max(cpus, 16) * 16 * GIB
    assert replicas == max(int(0.7 * asked), gib * GIB)
    assert OBJECT_STORE_MINIMUM <= object_store <= 0.1 * asked
    # A replica that fills the whole job leaves only what Ray needs to start.
    spare = OBJECT_STORE_MINIMUM if gib * GIB == asked else 0
    assert replicas + object_store <= asked + spare


async def test_any_job_has_room_for_any_of_the_replicas(tmp_path, monkeypatch):
    """Ray decides which replica goes into which job."""
    requests = [_request(200), _request(10), _request(230)]
    scripts = await _submit_for(_workers(tmp_path), monkeypatch, *requests)
    offered = [_asked_and_planned(script)[1][0] for script in scripts]
    assert offered == [230 * GIB] * 3


async def test_a_replica_too_large_for_a_job_does_not_shrink_its_reserve(
    tmp_path, monkeypatch
):
    requests = [_request(10), _request(300)]
    scripts = await _submit_for(_workers(tmp_path), monkeypatch, *requests)
    offered = sorted(_asked_and_planned(script)[1][0] for script in scripts)
    assert offered == [int(0.7 * DEFAULT_JOB * GIB), 300 * GIB]


@pytest.mark.parametrize("first, second", [(10, 200), (200, 10)])
async def test_a_job_on_the_way_for_a_small_replica_costs_no_third_job(
    tmp_path, monkeypatch, first, second
):
    """One job is on the way; the next one has to fit whichever is left."""
    workers = _workers(tmp_path)
    on_the_way = asyncio.create_task(asyncio.sleep(60))
    workers.worker_creation_tasks = {on_the_way}
    workers.creation_shapes[on_the_way] = (1, 16, 16)
    try:
        scripts = await _submit_for(
            workers, monkeypatch, _request(first), _request(second), expected=1
        )
    finally:
        on_the_way.cancel()
    assert [_asked_and_planned(script)[1][0] for script in scripts] == [200 * GIB]


async def test_a_replica_above_a_default_job_gets_a_job_that_holds_it(
    tmp_path, monkeypatch
):
    (script,) = await _submit_for(_workers(tmp_path), monkeypatch, _request(300))
    asked, (replicas, object_store) = _asked_and_planned(script)
    assert asked == 304 * GIB  # 19 GB for each of 16 CPUs
    assert replicas == 300 * GIB and replicas + object_store <= asked


async def test_the_memory_is_not_multiplied_by_the_cpus_of_the_job(
    tmp_path, monkeypatch
):
    """One CPU and 40 GB used to become 40 GB for each of 16 CPUs."""
    (script,) = await _submit_for(_workers(tmp_path), monkeypatch, _request(40))
    assert _asked_and_planned(script)[0] == DEFAULT_JOB * GIB
