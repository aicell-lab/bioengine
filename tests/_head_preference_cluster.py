"""Run by ``test_slurm_cpu_replicas_prefer_head.py`` in a process of its own.

A real Ray cluster with a labelled head and two GPU nodes, as two SLURM jobs make
one. An application (an entry with 1 CPU, a replica with a GPU) is deployed a few
times, then the GPU node that no GPU replica uses is taken away, as the scaler does
with an idle job, while calls go through the entry. Once with Ray's own placement
and once with the worker's.

Prints one JSON object.
"""

import json
import sys
import time
from types import SimpleNamespace

import ray
from ray import serve
from ray.cluster_utils import Cluster
from ray.util.state import list_actors

from bioengine.apps.builder import AppBuilder
from bioengine.cluster import ray_cluster as ray_cluster_module

GIB = 1024**3
STORE = {"object_store_memory": 80 * 1024**2}
# Read by name, so that this also runs, and fails, on a tree without the change.
LABEL_ARG = getattr(ray_cluster_module, "HEAD_LABEL_ARG", "")
LABELS = dict([LABEL_ARG.split("=", 1)[1].split("=")]) if LABEL_ARG else {}


def keep_on_head(spec):
    keep = getattr(AppBuilder, "_keep_small_replicas_on_head", None)
    return keep(SimpleNamespace(elastic_gpu_cluster=True), spec) if keep else {}


def application(prefer: bool):
    entry_options = {"num_cpus": 1, "num_gpus": 0}
    if prefer:
        keep_on_head({"classes": {"m:Entry": {"ray_actor_options": entry_options}}})

    @serve.deployment(
        ray_actor_options={"num_cpus": 1, "num_gpus": 1}, graceful_shutdown_timeout_s=0
    )
    class Runtime:
        def hi(self):
            return "hi"

    @serve.deployment(ray_actor_options=entry_options, graceful_shutdown_timeout_s=0)
    class Entry:
        def __init__(self, runtime):
            self.runtime = runtime
            self.started = time.time()

        async def hi(self):
            await self.runtime.hi.remote()
            return self.started

    return Entry.bind(Runtime.bind())


def main():
    cluster = Cluster(
        initialize_head=True,
        head_node_args=dict(
            num_cpus=2, num_gpus=0, memory=4 * GIB, labels=LABELS, **STORE
        ),
    )
    jobs, names = {}, {}

    def add_job(name):
        jobs[name] = cluster.add_node(num_cpus=16, num_gpus=1, memory=8 * GIB, **STORE)
        names[jobs[name].node_id] = name

    add_job("job-1")
    add_job("job-2")
    ray.init(address=cluster.address, log_to_driver=False)
    names[ray.get_runtime_context().get_node_id()] = "head"
    serve.start(proxy_location="Disabled")

    def places(app):
        prefix = f"ServeReplica:{app}:"
        return {
            actor.class_name.split(":")[-1]: names.get(actor.node_id)
            for actor in list_actors(filters=[("state", "=", "ALIVE")])
            if actor.class_name.startswith(prefix)
        }

    def deploy(app, **kwargs):
        serve.run(application(**kwargs), name=app, route_prefix=None)
        return places(app)

    def release_idle_job(app):
        """Take the job without a GPU replica away while calls go through ``app``."""
        handle = serve.get_app_handle(app)
        entry = handle.hi.remote().result(timeout_s=20)
        idle = (set(jobs) - {places(app)["Runtime"]}).pop()
        cluster.remove_node(jobs.pop(idle))
        answers, failures, deadline = set(), 0, time.time() + 5
        while time.time() < deadline:
            try:
                answers.add(handle.hi.remote().result(timeout_s=1))
            except Exception:
                failures += 1
            time.sleep(0.1)
        return {"same_entry": answers == {entry}, "failed_calls": failures}

    result = {"label": LABELS}

    # Serve spreads replicas, so a few deploys show where the entry can end up.
    for _ in range(6):
        placed = deploy("plain", prefer=False)
        if placed["Entry"] not in ("head", placed["Runtime"]):
            break
    result["plain"] = {"placed": placed, **release_idle_job("plain")}
    serve.delete("plain")

    add_job("job-3")
    placed = [deploy("preferred", prefer=True) for _ in range(3)]
    result["preferred"] = {"placed": placed, **release_idle_job("preferred")}
    print(json.dumps(result), flush=True)

    # Left to the interpreter, this can end in exit code 1 after a good result: seen
    # where /dev/shm is small, as in a container started without --shm-size.
    ray.shutdown()
    cluster.shutdown()


if __name__ == "__main__":
    main()
    sys.stdout.flush()
