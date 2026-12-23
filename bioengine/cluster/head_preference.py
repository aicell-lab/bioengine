"""Keep small replicas without a GPU on the head node of a SLURM cluster.

On SLURM the only other nodes are GPU jobs, which are given back when their GPU
is idle, whatever else runs there. Ray places a replica without a GPU on any node
with room, so the part of an application that clients talk to could stop with a
job that was given back.

The head carries a label, and such a replica asks for that label first. It is a
preference and not a rule: a head without room must not keep an application from
starting, so the replica then takes any node, as it would without this.
"""

from functools import lru_cache
from typing import Any, Dict

from ray import serve

HEAD_LABEL_KEY = "bioengine-role"
HEAD_LABEL_VALUE = "head"
HEAD_LABEL_ARG = f"--labels={HEAD_LABEL_KEY}={HEAD_LABEL_VALUE}"

# A replica that asks for more is there to compute. On the head it would take the
# cores that Ray's own head processes need, so it is placed like any other.
HEAD_REPLICA_MAX_CPUS = 1

_PLACEMENT_OPTIONS = ("label_selector", "fallback_strategy")


def head_preference() -> Dict[str, Any]:
    """The ``ray_actor_options`` that ask for the head first, then for any node."""
    return {
        "label_selector": {HEAD_LABEL_KEY: HEAD_LABEL_VALUE},
        "fallback_strategy": [{"label_selector": {}}],
    }


@lru_cache(maxsize=None)
def serve_accepts_preference() -> bool:
    """Whether this Ray Serve knows the options; the ones before Ray 2.54 refuse them.

    A refusal there would fail every deploy, so the caller leaves them out instead.
    """

    class Probe:
        pass

    try:
        serve.deployment(ray_actor_options=head_preference())(Probe)
    except ValueError:
        return False
    return True


def prefer_head(ray_actor_options: Dict[str, Any]) -> bool:
    """Add the preference to a replica that belongs on the head.

    Expects ``num_gpus`` to be settled. Changes ``ray_actor_options`` in place and
    returns whether it did. An application that chose its own placement keeps it.
    """
    if any(ray_actor_options.get(option) for option in _PLACEMENT_OPTIONS):
        return False
    if ray_actor_options.get("num_gpus"):
        return False
    # Ray Serve gives a replica that names no CPUs one.
    num_cpus = ray_actor_options.get("num_cpus")
    if (1 if num_cpus is None else num_cpus) > HEAD_REPLICA_MAX_CPUS:
        return False
    ray_actor_options.update(head_preference())
    return True
