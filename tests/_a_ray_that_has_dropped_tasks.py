"""Run by ``test_incomplete_ray_lists.py`` in a process of its own: a real Ray that keeps
few records of tasks, after more tasks than that."""

import json
import os

os.environ["RAY_task_events_max_num_task_in_gcs"] = "20"

import time

import ray
from ray.util.state import StateApiClient
from ray.util.state.common import ListApiOptions, StateResource

from bioengine.cluster.proxy_actor import BioEngineProxyActor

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
view = ray.get(actor.get_cluster_state.remote())["cluster"]["pending_resources"]
print(
    "ANSWER "
    + json.dumps([error, view.get("incomplete"), len(view.get("demands") or [])])
)

ray.shutdown()
