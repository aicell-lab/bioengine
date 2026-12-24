"""Scale-up follows Ray's UNPLACED requests, not every pending record.

A Ray Serve replica that has been granted its node stays ``PENDING_CREATION``
for as long as its runtime environment builds (a pip install takes minutes).
The state API shows it with no node id, while its GPU is already reserved on
the node. The SLURM scaler read those state-API lists, so it saw the replica as
still needing a node, and submitted one new GPU job per turn for the whole
build. Measured on a SLURM worker: one 1-GPU replica brought three GPU jobs in
61 s, and five in five minutes, each joining Ray in about 30 s and then
sitting idle.

Measured on Ray 2.55.1 with one GPU, one actor building a pip environment and
a second one waiting for that GPU: the state API listed two actors
``PENDING_CREATION``, and Ray's autoscaler view listed ONE unplaced request.
That second view is what the scaler uses now.

These drive the real ``_check_scale_up`` and the real
``_get_resource_demands`` against stubs: no Ray cluster, no SLURM.
"""

import asyncio
import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest

from bioengine.cluster import proxy_actor
from bioengine.cluster.proxy_actor import BioEngineProxyActor
from bioengine.cluster.slurm_workers import SlurmWorkers

logger = logging.getLogger("test")

_ProxyActor = BioEngineProxyActor.__ray_metadata__.modified_class

GPU = {"CPU": 1.0, "GPU": 1.0}


def _scaler(pending_view):
    """A real ``SlurmWorkers`` with the state ``_check_scale_up`` reads."""
    w = SlurmWorkers.__new__(SlurmWorkers)
    w.logger = logger
    w.worker_creation_tasks = set()
    w.max_pending_workers = 4
    w.slurm_accounts = []
    w.refusals = {}
    w.creation_shapes = {}
    w.last_scale_up_time = 0
    w.scale_up_cooldown = 60
    w.max_workers = 16
    w.default_num_cpus = 16
    w.default_num_gpus = 1
    w.default_mem_in_gb_per_cpu = 16
    w.default_time_limit = "08:00:00"
    w.further_slurm_args = []
    w.enable_gpu_churn_brake = False
    w.shape_backoff_until = {}
    w.shape_unused_releases = {}
    w.shape_backoff_logged = {}
    w.ray_cluster = SimpleNamespace(
        status={"cluster": {"pending_resources": pending_view}}
    )
    w.submitted = []

    async def get_num_worker_jobs():
        return 1

    async def add_worker(**kwargs):
        w.submitted.append(kwargs)

    w.get_num_worker_jobs = get_num_worker_jobs
    w._add_worker = add_worker
    return w


async def _turn(w):
    await SlurmWorkers._check_scale_up(w)
    await asyncio.sleep(0)
    return w.submitted


def _view(actors=(), jobs=(), tasks=(), demands=None):
    view = {
        "actors": [{"required_resources": dict(r)} for r in actors],
        "jobs": list(jobs),
        "tasks": list(tasks),
    }
    view["total"] = len(view["actors"]) + len(view["jobs"]) + len(view["tasks"])
    if demands is not None:
        view["demands"] = [{"required_resources": dict(r)} for r in demands]
    return view


async def test_a_replica_building_on_its_node_brings_no_new_node():
    """The headline case, and the one that fails on main: the state API lists
    the building replica as pending, Ray's view has nothing unplaced."""
    submitted = await _turn(_scaler(_view(actors=[GPU], demands=[])))
    assert submitted == []


async def test_a_pending_record_without_requirements_brings_no_default_node():
    """Main fell back to "scale up with defaults" -- a whole GPU node -- when
    pending records carried no requirements. Measured: a GPU job submitted at
    worker start with nothing deployed."""
    submitted = await _turn(_scaler(_view(jobs=[{"job_id": "x"}], demands=[])))
    assert submitted == []


async def test_an_unplaced_request_still_brings_its_node():
    submitted = await _turn(_scaler(_view(actors=[GPU, GPU], demands=[GPU])))
    assert len(submitted) == 1
    assert submitted[0]["num_gpus"] == 1


async def test_parallel_submission_counts_only_unplaced_requests():
    """Four replicas pending, two of them building on nodes they already have:
    two jobs in one turn, not four."""
    submitted = await _turn(_scaler(_view(actors=[GPU] * 4, demands=[GPU] * 2)))
    assert len(submitted) == 2


async def test_without_the_demand_view_the_lists_still_decide():
    """If Ray's view could not be read the key is absent, and scale-up falls
    back to the lists rather than freezing."""
    submitted = await _turn(_scaler(_view(actors=[GPU])))
    assert len(submitted) == 1


# --------------------------------------------------------------------------- #
# _get_resource_demands
# --------------------------------------------------------------------------- #


def _install_fake_sdk(monkeypatch, summary=None, error=None):
    sdk = ModuleType("ray.autoscaler.v2.sdk")

    def get_cluster_status(gcs_address):
        if error:
            raise error
        return SimpleNamespace(resource_demands=summary)

    sdk.get_cluster_status = get_cluster_status
    monkeypatch.setitem(sys.modules, "ray.autoscaler.v2.sdk", sdk)


def _by_count(bundle, count):
    return SimpleNamespace(bundle=bundle, count=count)


def _actor():
    actor = _ProxyActor.__new__(_ProxyActor)
    actor.gcs_address = "127.0.0.1:6379"
    return actor


def test_each_unplaced_request_is_one_entry(monkeypatch):
    summary = SimpleNamespace(
        ray_task_actor_demand=[
            SimpleNamespace(bundles_by_count=[_by_count({"CPU": 1, "GPU": 1}, 3)])
        ],
        placement_group_demand=[
            SimpleNamespace(bundles_by_count=[_by_count({"CPU": 4}, 2)])
        ],
    )
    _install_fake_sdk(monkeypatch, summary)
    demands = _actor()._get_resource_demands()
    assert demands == [
        {"required_resources": {"CPU": 1, "GPU": 1}},
        {"required_resources": {"CPU": 1, "GPU": 1}},
        {"required_resources": {"CPU": 1, "GPU": 1}},
        {"required_resources": {"CPU": 4}},
        {"required_resources": {"CPU": 4}},
    ]


def test_a_request_for_no_cpu_gpu_or_memory_is_not_demand(monkeypatch):
    """A router actor, or a probe pinned to one node by a custom resource,
    never needs a new worker node."""
    summary = SimpleNamespace(
        ray_task_actor_demand=[
            SimpleNamespace(
                bundles_by_count=[
                    _by_count({"CPU": 0}, 2),
                    _by_count({"slurm_job_id:123": 0.01}, 1),
                ]
            )
        ],
        placement_group_demand=[],
    )
    _install_fake_sdk(monkeypatch, summary)
    assert _actor()._get_resource_demands() == []


def test_an_unreadable_view_is_none_not_empty(monkeypatch):
    """None and [] mean different things to the scaler: "could not tell"
    falls back to the lists, "nothing unplaced" does not scale."""
    _install_fake_sdk(monkeypatch, error=RuntimeError("GCS unreachable"))
    assert _actor()._get_resource_demands() is None


def test_an_outage_is_warned_about_once_and_again_after_a_recovery(monkeypatch):
    """The view is read on every status poll."""
    warnings = []
    monkeypatch.setattr(proxy_actor.logger, "warning", warnings.append)
    actor = _actor()
    empty = SimpleNamespace(ray_task_actor_demand=[], placement_group_demand=[])

    _install_fake_sdk(monkeypatch, error=RuntimeError("GCS unreachable"))
    for _ in range(3):
        actor._get_resource_demands()
    assert len(warnings) == 1

    _install_fake_sdk(monkeypatch, empty)
    actor._get_resource_demands()
    _install_fake_sdk(monkeypatch, error=RuntimeError("GCS unreachable"))
    actor._get_resource_demands()
    assert len(warnings) == 2
