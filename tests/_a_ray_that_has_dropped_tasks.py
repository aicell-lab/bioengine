"""Run by ``test_incomplete_ray_lists.py`` in a process of its own: a real Ray that keeps
few records of tasks, after more tasks than that."""

import json
import os

os.environ["RAY_task_events_max_num_task_in_gcs"] = "20"

import asyncio
import contextlib
import logging
import signal
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

import ray
from ray.util.state import StateApiClient
from ray.util.state.common import ListApiOptions, StateResource

from bioengine.cluster.proxy_actor import BioEngineProxyActor
from bioengine.cluster.ray_cluster import RayCluster
from bioengine.cluster.slurm_workers import SlurmWorkers

ray.init(num_cpus=2, include_dashboard=True, log_to_driver=False)
# As RayCluster starts it, only without its name.
actor = BioEngineProxyActor.options(num_cpus=0).remote(
    bioengine_version="0", check_pending_resources=True
)
ray.get(actor.get_cluster_state.remote())


@ray.remote(num_cpus=0.5)
def task():
    return 1


ray.get([task.remote() for _ in range(200)])
waiting = [task.options(num_gpus=1).remote() for _ in range(3)]
client = StateApiClient()
options = ListApiOptions(filters=[("state", "=", "PENDING_NODE_ASSIGNMENT")])
error = None
for _ in range(60):  # Ray takes a moment to drop them.
    try:
        client.list(StateResource.TASKS, options, raise_on_missing_output=True)
    except Exception as exc:
        error = str(exc)
        break
    time.sleep(0.5)
time.sleep(2)


class Slurm(SlurmWorkers):
    """Only the decision, not what follows from it."""

    def __init__(self, ray_cluster):
        self.ray_cluster, self.decided = ray_cluster, []

    async def get_job_status(self):
        return {}

    async def _check_scale_up(self):
        self.decided.append("up")

    async def _check_scale_down(self, probe_gpus=True):
        self.decided.append(["down", probe_gpus])


class Cluster(RayCluster):
    """The monitoring step of a worker, with the actor above."""

    def __init__(self):
        self.logger = logging.getLogger("cluster")
        self.census_stale_after_seconds, self.max_status_history_length = 1, 10
        self.cluster_status_history = OrderedDict()
        self.head_geo_location = {"country_name": "x"}
        self.location_lookup = True
        self.slurm_workers = Slurm(self)

    @property
    def status(self):  # The part that scaling reads.
        return list(self.cluster_status_history.values())[-1]

    def _publish_host_census(self, stale_after_seconds):
        pass

    def _check_host_co_tenancy(self):
        return []

    async def _get_cluster_state_with_reconnect(self):
        return await actor.get_cluster_state.remote()


def step(cluster):
    started = time.time()
    try:
        asyncio.run(cluster.monitor_cluster())
        failed = None
    except Exception as exc:
        failed = str(exc)[-300:]
    view = {}
    if cluster.cluster_status_history:
        view = list(cluster.cluster_status_history.values())[-1]["cluster"][
            "pending_resources"
        ]
    return {
        "failed": failed,
        "decided": cluster.slurm_workers.decided,
        "incomplete": view.get("incomplete"),
        "demands": len(view.get("demands") or []),
        "seconds": time.time() - started,
    }


answer = {"ray says": error, "dropped": step(Cluster())}


# A dashboard that does not answer: it takes the question and is silent. Only that of the
# Ray started above, by the folder of its session. Other people's workers may run here.
def state_of(pid):
    return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0]


name = "dashboard/dashboard.py"
bystander = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(99)", name]
)
session = ray._private.worker.global_worker.node.get_session_dir_path().encode()
own = []
for path in Path("/proc").glob("[0-9]*/cmdline"):
    with contextlib.suppress(OSError):  # It has ended since, or is somebody else's.
        command = path.read_bytes()
        if name.encode() in command and session in command:
            own.append(int(path.parent.name))
assert len(own) == 1, own
try:
    os.kill(own[0], signal.SIGSTOP)
    answer["silent"] = step(Cluster())
    answer["states"] = [state_of(own[0]), state_of(bystander.pid)]
finally:
    os.kill(own[0], signal.SIGCONT)
    bystander.kill()
print("ANSWER " + json.dumps(answer))
ray.shutdown()
