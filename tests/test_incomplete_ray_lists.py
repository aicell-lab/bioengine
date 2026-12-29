"""Ray drops records after very many tasks. The worker goes on with those that are left."""

import json
import logging
import os
import subprocess
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from ray.util.state.common import ActorState, StateResource
from ray.util.state.exception import RayStateApiException, ServerUnavailable

from bioengine.cluster import proxy_actor as module
from bioengine.cluster.ray_cluster import RayCluster
from bioengine.utils.network import CLUSTER_STATE_TIMEOUT_S

ProxyActor = module.BioEngineProxyActor.__ray_metadata__.modified_class
MISSING = RayStateApiException("Failed to retrieve all 44 tasks from the cluster")


def _record(name="SERVE_REPLICA::app#Entry#r1"):
    record = MagicMock(spec=ActorState)
    record.name, record.actor_id = name, "id"
    return record


class _Ray:
    """The state API. Lists in ``dropped`` lack records, those in ``down`` fail."""

    def __init__(self, dropped=(), down=None, records=()):
        self.dropped, self.down, self.records = set(dropped), down or {}, list(records)

    def list(self, resource, options, raise_on_missing_output):
        if resource in self.down:
            raise self.down[resource]
        if resource in self.dropped and raise_on_missing_output:
            raise MISSING
        return self.records


def _actor(ray_api):
    actor = object.__new__(ProxyActor)
    actor.state_api_client = ray_api
    return actor


@pytest.mark.parametrize(
    "ray_api",
    [
        _Ray(dropped=[StateResource.TASKS]),
        _Ray(down={StateResource.TASKS: ServerUnavailable()}),
        _Ray(down={StateResource.TASKS: TimeoutError()}),
    ],
)
def test_the_state_goes_on_without_the_missing_records(ray_api, caplog):
    actor = _actor(ray_api)
    with caplog.at_level(logging.INFO, logger=module.logger.name):
        for _ in range(3):
            assert actor._get_pending_tasks() == []
            assert actor._get_pending_jobs() == []
    assert actor._incomplete_lists == {"tasks"}
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 1 and "pending tasks is not complete" in said[0]

    actor.state_api_client = _Ray()
    with caplog.at_level(logging.INFO, logger=module.logger.name):
        actor._get_pending_tasks()
    assert actor._incomplete_lists == set()
    assert "complete again" in caplog.records[-1].getMessage()


def test_what_is_left_is_used():
    actor = _actor(_Ray(dropped=[StateResource.ACTORS], records=[_record()]))
    assert actor.get_deployment_replicas("app", "Entry") == {"r1": "id"}


def test_no_replica_in_an_incomplete_list_is_not_a_missing_replica():
    actor = _actor(_Ray(dropped=[StateResource.ACTORS]))
    with pytest.raises(RuntimeError, match="cannot say"):
        actor.get_deployment_replicas("app", "Entry")
    actor.state_api_client = _Ray()
    assert actor.get_deployment_replicas("app", "Entry") == {}


def _cluster(**slurm):
    cluster = object.__new__(RayCluster)
    cluster.logger = logging.getLogger("test.incomplete")
    cluster.census_stale_after_seconds = 1
    cluster._publish_host_census = MagicMock()
    cluster._check_host_co_tenancy = MagicMock(return_value=[])
    state = {"cluster": {"pending_resources": {"total": 0}}, "nodes": {}}
    cluster._get_cluster_state_with_reconnect = AsyncMock(return_value=state)
    cluster.cluster_status_history = OrderedDict()
    cluster.max_status_history_length = 10
    cluster.head_geo_location = {"country_name": "x"}
    cluster.location_lookup = True
    cluster.slurm_workers = SimpleNamespace(
        get_job_status=AsyncMock(), check_scaling=AsyncMock(), **slurm
    )
    return cluster


async def test_a_failed_look_for_other_workers_does_not_stop_scaling(caplog):
    cluster = _cluster()
    cluster._publish_host_census.side_effect = OSError("disk full")
    with caplog.at_level(logging.WARNING, logger="test.incomplete"):
        for _ in range(3):
            await cluster.monitor_cluster()
    assert cluster.slurm_workers.check_scaling.await_count == 3
    assert len(caplog.records) == 1


def test_a_worker_with_a_real_ray_that_has_dropped_tasks_goes_on_scaling():
    """The whole way: from Ray's records over the state of the cluster and the monitoring
    step to the decision. Then the same with a dashboard that does not answer."""
    root = Path(__file__).parents[1]
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("BIOENGINE_", "RAY_"))
    }
    # Short, because the paths of Ray's sockets may not be long.
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        run = subprocess.run(
            [sys.executable, "-W", "ignore", "tests/_a_ray_that_has_dropped_tasks.py"],
            cwd=root,
            env={**env, "PYTHONPATH": str(root), "TMPDIR": folder},
            capture_output=True,
            text=True,
            timeout=180,
        )
    answer = [x for x in run.stdout.splitlines() if x.startswith("ANSWER ")]
    assert answer, run.stderr[-3000:]
    answer = json.loads(answer[0][7:])
    assert "data truncation" in answer["ray says"]
    dropped, silent = answer["dropped"], answer["silent"]
    assert dropped["failed"] is None
    assert "tasks" in dropped["incomplete"]
    assert dropped["demands"] == 3  # Tasks that wait for a GPU are not lost.
    assert dropped["decided"] == ["up", ["down", False]]

    # Its own dashboard was stopped, another process of that name was not.
    assert answer["states"][0] == "T" and answer["states"][1] != "T"
    assert silent["failed"] is None
    assert silent["incomplete"] == ["actors", "jobs", "tasks"]
    assert silent["decided"] == ["up", ["down", False]]
    # Below CLUSTER_STATE_TIMEOUT_S, with some room for a busy computer.
    assert silent["seconds"] < CLUSTER_STATE_TIMEOUT_S + 10
