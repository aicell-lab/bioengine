"""Is a GPU part of this app there, busy, or not running? A caller has to do another thing
in each case.

A call that waits for the card behind a training stays in the GPU part for minutes. The
part had ten places. When they were taken, the quick question "are you there?" got no
answer in time, exactly as from a part that has not started. It was called "not available
yet", and a user was told of an outage while the own trainings ran.

So the parts have more places (``PLACES``) than callers can ever come in, and a part that
runs answers. Calls wait inside it for the card, as long as the worker lets them. What is
short instead is the door: the worker lets ten callers into an app at once. If all ten wait
for the card behind a training, nobody can ask how far that training is. The tenth is
therefore only kept for a moment.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable, Dict, Optional

import carry_on
import trainers

_log = logging.getLogger("ray.serve")

#: Places in the entry and in each GPU part: ten callers, the app's own calls, and work
#: that goes on after its call.
PLACES = 40
#: Callers that may wait for the card at once. The worker's door lets ten in, unless the
#: app was deployed with another number; one place stays for questions.
CROWD = 9
#: How long a caller over that number is kept, in case the training is about to end.
SHORT_S = 5.0
#: After one caller was told "busy", the next hear it at once for so long. Else five of
#: them would stand at the door for five seconds each, and a question behind them all.
AGAIN_S = 30.0
#: A part that is not at work on something else answers in milliseconds.
QUICK_S = 2.0
#: How long to wait for a part that Serve calls running and that does not answer.
PATIENCE_S = 60.0
#: How long Ray Serve may take to say what it knows.
LOOK_S = 5.0


def replica_states(runtime: Any) -> Dict[str, int]:
    """``{"RUNNING": 1}`` as Ray Serve counts the replicas of *runtime*. Blocks, and has
    no end of its own when the controller of Serve does not answer."""
    from ray import serve

    # The entry holds a trainer, the trainer BioEngine's handle, and that Serve's.
    name = getattr(runtime, "handle", runtime)._raw.deployment_name
    app = serve.status().applications[serve.get_replica_context().app_name]
    states = app.deployments[name].replica_states
    return {str(getattr(k, "value", k)): int(v) for k, v in states.items()}


async def _is_running(
    runtime: Any, states: Callable[[Any], Dict[str, int]]
) -> Optional[bool]:
    """What Serve says, or None if it does not say it in time. The question has a thread
    of its own: one that hangs must not take one of the few that the replica has."""
    try:
        look = carry_on.long_wait(states, runtime)
        seen = await asyncio.wait_for(look, LOOK_S)
        return bool(seen.get("RUNNING"))
    except Exception as e:
        _log.warning(f"The state of a GPU part is not known ({type(e).__name__}: {e})")
        return None


def _holds_the_card(trainings: Dict[str, int]) -> bool:
    return bool(trainings.get("running") or trainings.get("averaging"))


def busy_text(trainings: Dict[str, int]) -> str:
    running, waiting = trainings.get("running", 0), trainings.get("waiting", 0)
    averaging = trainings.get("averaging", 0)
    what = (
        f"{running} training{'' if running == 1 else 's'} running and {waiting} waiting"
        if running or waiting
        else "" if averaging else "other calls are at work"
    )
    if averaging:
        what += " and " * bool(what) + "models are being averaged"
    return (
        f"The GPU is busy, not gone: {what}, and there is no place for this call now. "
        "Nothing has failed. Try again in a few minutes; list_training_sessions shows "
        "how far the trainings are."
    )


ABSENT = (
    "The GPU runtime is not available yet. Inference, embedding, ONNX export and training "
    "are unavailable until it has started."
)


#: When the last caller over the number was told "busy", in this replica.
_told: Dict[str, float] = {}


async def check(
    runtime: Any,
    trainings: Callable[[], Dict[str, int]],
    place: Callable[[], int] = lambda: 1,
    states: Callable[[Any], Dict[str, int]] = replica_states,
) -> None:
    """Returns when *runtime* answers; else TrainerUnavailable says busy or not there. A
    caller in the worker's last *place* waits only shortly for a part that is slow."""

    async def ask() -> Any:
        return await runtime.ping()

    question = asyncio.ensure_future(ask())
    try:
        done, _ = await asyncio.wait({question}, timeout=QUICK_S)
        if not done and await _is_running(runtime, states):
            patience = PATIENCE_S if place() <= CROWD else SHORT_S
            done, _ = await asyncio.wait({question}, timeout=patience)
            if not done:
                raise trainers.TrainerUnavailable(busy_text(trainings()))
        if not done or question.exception() is not None:
            cause = question.exception() if done else None
            raise trainers.TrainerUnavailable(ABSENT) from cause
    finally:
        question.cancel()


async def door(
    place: Callable[[], int], trainings: Callable[[], Dict[str, int]]
) -> None:
    """Keeps the worker's last place at the door free while a training holds the card.
    *place* is this caller's own, by order of arrival: 1 for the first. With the number of
    all callers instead, ten that come in the same moment would all count ten and all be
    refused."""
    now = time.monotonic()
    until = now + (0 if now - _told.get("at", -AGAIN_S) < AGAIN_S else SHORT_S)
    while place() > CROWD and _holds_the_card(trainings()):
        if time.monotonic() >= until:
            _told["at"] = time.monotonic()
            raise trainers.TrainerUnavailable(busy_text(trainings()))
        await asyncio.sleep(min(0.25, SHORT_S / 4))
