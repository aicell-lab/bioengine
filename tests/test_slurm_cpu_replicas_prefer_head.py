"""Replicas without a GPU stay on the head node of a SLURM cluster.

The other nodes are GPU jobs, given back when their GPU is idle. Measured on a
SLURM site: after a redeploy Ray had put the entry of an application into the job
whose GPU nobody used. Giving that job back took the application off for 12 s, and
the log said the job had "held no replica".
"""

import asyncio
import copy
import importlib
import inspect
import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import ray
from packaging.version import Version

from bioengine._app import bootstrap
from bioengine.apps import builder as builder_module
from bioengine.apps.builder import AppBuilder, BuiltApp
from bioengine.cluster import head_preference as head_preference_module
from bioengine.cluster import ray_cluster as ray_cluster_module
from bioengine.cluster.head_preference import (
    HEAD_LABEL_ARG,
    HEAD_REPLICA_MAX_CPUS,
    head_preference,
    serve_accepts_preference,
)
from bioengine.cluster.ray_cluster import RayCluster
from bioengine.cluster.slurm_workers import SlurmWorkers
from bioengine.utils import cgroup_memory_limit

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3


needs_labels = pytest.mark.skipif(
    not serve_accepts_preference(), reason="this Ray Serve has no label_selector"
)


# --------------------------------------------------------------------------- #
# Which replicas prefer the head
# --------------------------------------------------------------------------- #


@pytest.fixture
def serve_accepts(monkeypatch):
    """Set what the worker finds out about Ray Serve."""

    def set_to(accepts):
        monkeypatch.setattr(builder_module, "serve_accepts_preference", lambda: accepts)

    set_to(True)
    return set_to


def _keep(options, slurm=True):
    spec = {"classes": {"m:C": {"ray_actor_options": options}}}
    proxy = AppBuilder._keep_small_replicas_on_head(
        SimpleNamespace(
            elastic_gpu_cluster=slurm, logger=logging.getLogger("head-preference")
        ),
        spec,
    )
    return spec["classes"]["m:C"]["ray_actor_options"], proxy


@pytest.mark.parametrize("num_cpus", [0, 0.5, HEAD_REPLICA_MAX_CPUS, None])
def test_a_small_replica_without_a_gpu_prefers_the_head(num_cpus, serve_accepts):
    options, _ = _keep({"num_cpus": num_cpus, "num_gpus": 0, "memory": 5})
    assert options == {
        "num_cpus": num_cpus,
        "num_gpus": 0,
        "memory": 5,
        **head_preference(),
    }


@pytest.mark.parametrize(
    "options",
    [
        {"num_cpus": HEAD_REPLICA_MAX_CPUS + 0.1, "num_gpus": 0},
        {"num_cpus": 8, "num_gpus": 0},
        {"num_cpus": 1, "num_gpus": 1.0},
        # Packed by VRAM: the reservation of the GPU itself is almost nothing.
        {"num_cpus": 1, "num_gpus": 0.0001, "resources": {"VRAM_MB": 4000}},
        {"num_cpus": 1, "num_gpus": 0, "label_selector": {"zone": "a"}},
        {"num_cpus": 1, "num_gpus": 0, "fallback_strategy": [{"label_selector": {}}]},
    ],
    ids=["just-over", "compute", "gpu", "vram", "own-label", "own-fallback"],
)
def test_every_other_replica_is_placed_as_before(options, serve_accepts):
    assert _keep(copy.deepcopy(options))[0] == options


def test_the_limit_is_one_cpu():
    """A replica that asks for more competes with Ray's own head processes."""
    assert HEAD_REPLICA_MAX_CPUS == 1


def test_the_preference_lets_a_replica_go_elsewhere():
    """Without the fallback, a full head would keep an application from starting."""
    assert head_preference()["fallback_strategy"] == [{"label_selector": {}}]


def test_the_proxy_prefers_the_head_on_slurm_only(serve_accepts):
    before = {"num_cpus": 1, "num_gpus": 0}
    assert _keep(dict(before), slurm=True)[1] == head_preference()
    assert _keep(dict(before), slurm=False) == (before, {})


def test_an_older_serve_gets_no_preference_and_the_log_says_so(serve_accepts, caplog):
    """It refuses the option, and with it every deploy."""
    serve_accepts(False)
    before = {"num_cpus": 1, "num_gpus": 0}
    with caplog.at_level(logging.WARNING):
        assert _keep(dict(before)) == (before, {})
    assert [ray.__version__ in r.getMessage() for r in caplog.records] == [True]


def test_a_serve_that_refuses_the_options_is_recognised(monkeypatch):
    def refuse(**options):
        raise ValueError("Specifying 'label_selector' in ray_actor_options ...")

    monkeypatch.setattr(head_preference_module.serve, "deployment", refuse)
    assert serve_accepts_preference.__wrapped__() is False


def test_the_worker_finds_out_what_this_serve_accepts():
    assert serve_accepts_preference() == (Version(ray.__version__) >= Version("2.54"))


def test_build_settles_the_gpu_before_the_placement():
    """``num_gpus`` is only known once the GPU reservation is derived."""
    source = inspect.getsource(AppBuilder.build)
    gpu = source.index("self._apply_gpu_memory(")
    placement = source.index("self._keep_small_replicas_on_head(spec)")
    assert gpu < placement < source.index("BuiltApp(")
    assert "proxy_placement=proxy_placement" in source


async def test_submit_hands_the_placement_of_the_proxy_to_the_build_task(monkeypatch):
    calls = []

    def remote(**options):
        return lambda function: SimpleNamespace(remote=lambda *a: calls.append(a))

    monkeypatch.setattr(builder_module.ray, "remote", remote)
    monkeypatch.setattr(builder_module.ray, "get", lambda ref: None)
    built = BuiltApp(
        metadata={},
        spec={},
        translated_kwargs={},
        proxy_args={},
        runtime_env={},
        bioengine_uri="",
        proxy_pip=[],
        user_replica_framework_pip=[],
        replica_env_vars={},
        replica_secret_env_vars={},
        proxy_memory_in_gb=1.0,
        proxy_placement=head_preference(),
    )

    async def no_secrets(*args):
        pass

    await AppBuilder.submit(
        SimpleNamespace(
            _store_replica_secrets=no_secrets,
            logger=logging.getLogger("test"),
            setup_timeout_seconds=3600,
        ),
        built,
        "app",
    )
    names = list(inspect.signature(bootstrap.build_and_run_application).parameters)
    assert dict(zip(names, calls[0]))["proxy_placement"] == head_preference()


# --------------------------------------------------------------------------- #
# The options reach Ray Serve
# --------------------------------------------------------------------------- #

APP = """
import bioengine

@bioengine.app(num_cpus=1)
class Entry:
    @bioengine.method
    async def hi(self) -> str:
        return "hi"
"""


@pytest.mark.parametrize("slurm", [True, False], ids=["slurm", "other"])
def test_what_the_worker_decided_reaches_serve(tmp_path, monkeypatch, slurm):
    """On every Ray the package allows, so nothing is skipped or replaced here."""
    from ray import serve

    (tmp_path / "head_preference_app.py").write_text(APP)
    # Looked up as the code does it: other tests import this module afresh.
    replica_init = importlib.import_module("bioengine._app.replica_init")
    monkeypatch.setattr(replica_init, "_ensure_source", lambda *a, **k: tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    submitted = []
    monkeypatch.setattr(serve, "run", lambda app, **kwargs: submitted.append(app))
    cid = "head_preference_app:Entry"
    options, placement = _keep({"num_cpus": 1, "num_gpus": 0}, slurm)
    assert bool(placement) == (slurm and serve_accepts_preference())
    spec = {
        "entry_id": cid,
        "classes": {
            cid: {
                "qualname": "Entry",
                "init_params": [],
                "method_schemas": [],
                "ray_actor_options": options,
            }
        },
    }
    proxy_args = {
        name: None
        for name in (
            "application_id",
            "application_name",
            "application_description",
            "app_data",
            "server_url",
            "workspace",
            "worker_client_id",
            "proxy_service_token",
            "authorized_users",
            "proxy_actor_name",
        )
    }
    before = dict(os.environ)
    try:
        bootstrap.build_and_run_application(
            spec,
            {},
            proxy_args,
            "app",
            "/app",
            "gcs://bioengine.zip",
            [],
            [],
            {"BIOENGINE_APP_DIR": str(tmp_path)},
            1.0,
            {},
            placement,
        )
    finally:
        os.environ.clear()
        os.environ.update(before)

    proxy = submitted[0]._bound_deployment
    entry = proxy.init_kwargs["entry_deployment_handle"]._bound_deployment
    for deployment in (proxy, entry):
        got = deployment.ray_actor_options
        assert {
            key: got[key]
            for key in ("label_selector", "fallback_strategy")
            if key in got
        } == placement


# --------------------------------------------------------------------------- #
# The head: its label and its memory
# --------------------------------------------------------------------------- #


async def _head_args(monkeypatch, mode, limit, **kwargs):
    calls = []

    class _Process:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def fake_exec(program, *args, **_):
        calls.append(list(args))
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
    return next(args for args in calls if args[:2] == ["start", "--head"])


def _memory(args):
    return [arg for arg in args if arg.startswith("--memory=")]


async def test_a_slurm_head_has_the_label_and_books_a_share_of_its_job(monkeypatch):
    args = await _head_args(monkeypatch, "slurm", 30 * GIB)
    assert HEAD_LABEL_ARG in args
    assert _memory(args) == [f"--memory={21 * GIB}"]


async def test_the_operators_own_head_memory_wins(monkeypatch):
    args = await _head_args(monkeypatch, "slurm", 30 * GIB, head_memory_in_gb=5)
    assert _memory(args) == [f"--memory={5 * GIB}"]


async def test_a_job_without_a_limit_leaves_the_memory_to_ray(monkeypatch):
    assert _memory(await _head_args(monkeypatch, "slurm", None)) == []


async def test_a_single_machine_head_is_started_as_before(monkeypatch):
    args = await _head_args(monkeypatch, "single-machine", 30 * GIB)
    assert not [arg for arg in args if arg.startswith("--labels")]
    assert _memory(args) == []


def _cgroup(tmp_path, own, limits):
    (tmp_path / "self").write_text(own)
    for path, limit in limits.items():
        (tmp_path / "fs" / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "fs" / path).write_text(limit + "\n")
    return cgroup_memory_limit(tmp_path / "self", tmp_path / "fs")


def test_the_limit_of_a_job_is_found_above_the_process(tmp_path):
    """The layout of a SLURM job: no limit on the task, one on the levels above."""
    limits = {
        "slurm/job_1/step_batch/user/task_0/memory.max": "max",
        "slurm/job_1/step_batch/user/memory.max": "33344716800",
        "slurm/job_1/step_batch/memory.max": "max",
        "slurm/job_1/memory.max": "33344716801",
        "slurm/memory.max": "max",
    }
    own = "0::/slurm/job_1/step_batch/user/task_0\n"
    assert _cgroup(tmp_path, own, limits) == 33344716800


def test_the_limit_is_found_on_cgroup_v1(tmp_path):
    limits = {
        "memory/slurm/job_1/step_0/memory.limit_in_bytes": "9223372036854771712",
        "memory/slurm/job_1/memory.limit_in_bytes": "5000",
        "memory/memory.limit_in_bytes": "9223372036854771712",
        "cpu/slurm/job_1/memory.limit_in_bytes": "1",
    }
    own = "3:cpu,cpuacct:/slurm/job_1\n2:memory:/slurm/job_1/step_0\n1:name=x:/\n"
    assert _cgroup(tmp_path, own, limits) == 5000


@pytest.mark.parametrize(
    "own, limits",
    [
        ("0::/user\n", {"user/memory.max": "max"}),
        ("0::/user\n", {}),
        ("2:memory:/u\n", {"memory/u/memory.limit_in_bytes": "9223372036854771712"}),
    ],
    ids=["v2", "unreadable", "v1"],
)
def test_no_limit_is_none(tmp_path, own, limits):
    assert _cgroup(tmp_path, own, limits) is None


# --------------------------------------------------------------------------- #
# The log names what stops with a node
# --------------------------------------------------------------------------- #


def _deployment(num_gpus, *replicas):
    return {
        "deployment_config": {"ray_actor_options": {"num_gpus": num_gpus}},
        "replicas": [{"replica_id": r, "node_id": n} for r, n in replicas],
    }


DETAILS = {
    "applications": {
        "app": {
            "deployments": {
                "Entry": _deployment(0, ("e1", "idle")),
                "Runtime": _deployment(1, ("r1", "busy"), ("r2", None)),
            }
        }
    }
}


async def _release(details, caplog, nodes=("idle",), under_way=()):
    """Run one real scale-down turn that finds ``nodes`` unused."""
    closed = []

    async def read_details():
        return details

    async def unused(*args, **kwargs):
        return set(nodes)

    async def close(node_id, job_id):
        closed.append((node_id, job_id))

    async def jobs():
        return 2

    scaler = SimpleNamespace(
        logger=logging.getLogger("bioengine-test-head-preference"),
        min_workers=0,
        scale_down_check_interval=0,
        scale_down_threshold=300,
        last_scale_down_check=0,
        gpu_min_power_watts=90,
        worker_deletion_tasks={node: None for node in under_way},
        ray_cluster=SimpleNamespace(
            cluster_status_history={},
            status={
                "nodes": {
                    "idle": {"slurm_job_id": "11"},
                    "busy": {"slurm_job_id": "12"},
                }
            },
        ),
        get_num_worker_jobs=jobs,
        _find_power_policy_nodes=unused,
        _close_worker=close,
        _read_serve_details=read_details,
    )
    scaler._log_replicas_that_stop = lambda *args: SlurmWorkers._log_replicas_that_stop(
        scaler, *args
    )
    with caplog.at_level(logging.WARNING):
        await SlurmWorkers._check_scale_down(scaler, probe_gpus=True)
        await asyncio.gather(*filter(None, scaler.worker_deletion_tasks.values()))
    return closed, [record.getMessage() for record in caplog.records]


async def test_a_release_names_the_replica_without_a_gpu(caplog):
    closed, messages = await _release(DETAILS, caplog)
    assert closed == [("idle", "11")]
    assert len(messages) == 1
    assert "'idle' (job_id='11') stops 1 replica(s)" in messages[0]
    assert "app/Entry/e1 (no GPU)" in messages[0]
    assert "r1" not in messages[0] and "r2" not in messages[0]


async def test_a_release_tells_the_two_kinds_apart(caplog):
    _, messages = await _release(DETAILS, caplog, nodes=("idle", "busy"))
    assert sorted("(no GPU)" in message for message in messages) == [False, True]
    assert any("app/Runtime/r1 (GPU)" in message for message in messages)


async def test_an_empty_node_is_released_without_a_warning(caplog):
    assert await _release({"applications": {}}, caplog) == ([("idle", "11")], [])


async def test_a_node_is_released_even_if_serve_does_not_answer(caplog):
    closed, messages = await _release(None, caplog)
    assert closed == [("idle", "11")]
    assert "Could not read which replicas" in messages[0]


async def test_a_release_under_way_is_not_reported_again(caplog):
    assert await _release(DETAILS, caplog, under_way=("idle",)) == ([], [])


# --------------------------------------------------------------------------- #
# On a real Ray cluster
# --------------------------------------------------------------------------- #


@needs_labels
def test_giving_back_an_idle_gpu_job_does_not_interrupt_the_application():
    """Fails without the preference: the entry then sits in the idle job."""
    # Other tests leave variables behind, among them a TMPDIR too long for the
    # sockets of Ray.
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("BIOENGINE_", "RAY_"))
    }
    with tempfile.TemporaryDirectory(dir="/tmp") as temp_dir:
        run = subprocess.run(
            [sys.executable, "-W", "ignore", "tests/_head_preference_cluster.py"],
            cwd=ROOT,
            env={**env, "PYTHONPATH": str(ROOT), "TMPDIR": temp_dir},
            capture_output=True,
            text=True,
            timeout=180,
        )
    assert run.returncode == 0, run.stderr[-3000:]
    result = json.loads(run.stdout.strip().splitlines()[-1])
    # The control: with Ray's own placement the release does interrupt it.
    assert result["plain"]["placed"]["Entry"] != "head", result
    assert result["plain"]["failed_calls"] > 0, result
    preferred = result["preferred"]
    assert {places["Entry"] for places in preferred["placed"]} == {"head"}, result
    assert preferred["same_entry"] and preferred["failed_calls"] == 0, result
