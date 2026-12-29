"""Is a GPU part of this app there, busy, or not running? A caller has to do another thing
in each case, and one quick question to the part cannot tell the last two apart.

The part takes ten calls at a time, and a call that waits for the card behind a training
holds one of them for minutes. The next question then gets no answer in time, exactly as
from a part that has not started. It was called "not available yet", and a user was told
of an outage while the own trainings ran.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Dict, Optional

import trainers

_log = logging.getLogger("ray.serve")

#: A part that is idle answers in milliseconds.
QUICK_S = 2.0
#: How long a call waits for a place in a part that runs but is full.
PATIENCE_S = 60.0
#: The worker lets ten callers into an app at once, unless it was deployed with another
#: number. When more calls than this one are here for the GPU, the next is not kept
#: waiting: it would take the last places, and the question how far a training is then
#: waited 73 seconds for one.
CROWD = 8


def replica_states(runtime: Any) -> Optional[Dict[str, int]]:
    """``{"RUNNING": 1}`` as Ray Serve counts the replicas of *runtime*, or None if that
    cannot be known. Asks Serve and not the part, so a full part does not matter. Blocks.
    """
    from ray import serve

    try:
        # The entry holds a trainer, the trainer BioEngine's handle, and that Serve's.
        name = getattr(runtime, "handle", runtime)._raw.deployment_name
        app = serve.status().applications[serve.get_replica_context().app_name]
        states = app.deployments[name].replica_states
        return {str(getattr(k, "value", k)): int(v) for k, v in states.items()}
    except Exception as e:
        _log.warning(f"The state of a GPU part is not known ({type(e).__name__}: {e})")
        return None


def busy_text(trainings: Dict[str, int]) -> str:
    running, waiting = trainings.get("running", 0), trainings.get("waiting", 0)
    what = (
        f"{running} training{'' if running == 1 else 's'} running and {waiting} waiting"
        if running or waiting
        else "other calls are at work"
    )
    return (
        f"The GPU is busy, not gone: {what}, and there is no place for this call now. "
        "Nothing has failed. Try again in a few minutes; list_training_sessions shows "
        "how far the trainings are."
    )


ABSENT = (
    "The GPU runtime is not available yet. Inference, embedding, ONNX export and training "
    "are unavailable until it has started."
)


async def check(
    runtime: Any,
    trainings: Callable[[], Dict[str, int]],
    calls: Callable[[], int],
    states: Callable[[Any], Optional[Dict[str, int]]] = replica_states,
) -> None:
    """Returns when *runtime* can take a call; else TrainerUnavailable says which it is.
    *calls* counts the calls that are here for the GPU, this one with them."""

    async def ask() -> Any:
        return await runtime.ping()

    question = asyncio.ensure_future(ask())
    try:
        done, _ = await asyncio.wait({question}, timeout=QUICK_S)
        if done and question.exception() is None:
            return
        cause = question.exception() if done else None
        if cause is None:
            seen = await asyncio.to_thread(states, runtime)
            if seen is not None and seen.get("RUNNING"):
                patience = PATIENCE_S if calls() <= CROWD else 0
                done, _ = await asyncio.wait({question}, timeout=patience)
                if done and question.exception() is None:
                    return
                cause = question.exception() if done else None
                if cause is None:
                    raise trainers.TrainerUnavailable(busy_text(trainings()))
        raise trainers.TrainerUnavailable(ABSENT) from cause
    finally:
        question.cancel()
