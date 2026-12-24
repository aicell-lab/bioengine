"""Run by ``test_unchanged_pins_are_left_alone.py`` in a process of its own, with a Ray.

Asks a replica of Ray Serve for its secrets while a job blocks it, and prints the answers.
"""

import json
import os
import time

import ray
from ray import serve

from bioengine.apps.unchanged import what_differs_in_the_secrets


@serve.deployment(max_ongoing_requests=1, ray_actor_options={"num_cpus": 0})
class App:
    def __init__(self):
        os.environ["HF_READ_TOKEN"] = "right"  # as bioengine._app.mixin does it

    async def job(self):
        time.sleep(6)
        return os.getpid()

    async def ping(self):
        return os.getpid()


def ask(value, name="HF_READ_TOKEN"):
    started = time.time()
    answer = what_differs_in_the_secrets(replicas, {name: value})
    assert time.time() - started < 5
    return answer


ray.init(num_cpus=1, log_to_driver=False, include_dashboard=False)
handle = serve.run(App.bind(), name="app", route_prefix=None)
process = handle.ping.remote().result(timeout_s=30)
actors = ray.util.list_named_actors(all_namespaces=True)
replicas = [a["name"] for a in actors if a["name"].startswith("SERVE_REPLICA::app#")]
ask("right")  # starts a process for the question
job = handle.job.remote()
time.sleep(1)
answers = [ask("right"), ask("wrong"), ask("right", "OTHER_TOKEN")]
answers.append(len(replicas))
answers.append(job.result(timeout_s=30) == process)
print("ANSWERS", json.dumps(answers))
ray.shutdown()
