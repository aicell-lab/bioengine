"""Work that goes on when the call that asked for it is over.

A BioEngine worker ends every call after ten minutes, and with it the work of the call. A
contribution is 1.2 GB: on a line slower than 2 MB/s it never arrived, and each new try
began at the first byte. So the work is a task of the replica. A call waits for it as long
as it may, and the same call made again waits for the same work.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
import threading
from typing import Any, Awaitable, Callable, Dict

import numpy as np

_log = logging.getLogger("ray.serve")


async def long_wait(work: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """*work* in a thread of its own, for waits of minutes: an upload, a subprocess.

    `asyncio.to_thread` takes one of the few threads that Ray Serve gives a replica, its
    CPUs plus four. Six uploads at once held all six of them, the health check of the
    worker got none for 90 seconds, and Serve ended the replica with the uploads in it.
    """
    loop, answer = asyncio.get_running_loop(), asyncio.Future()

    def tell(set_it: Callable[[Any], None], what: Any) -> None:
        if not answer.done():  # nobody waits any more
            set_it(what)

    def run() -> None:
        try:
            set_it, what = answer.set_result, work(*args, **kwargs)
        except BaseException as e:  # noqa: BLE001 - it belongs to who waits
            set_it, what = answer.set_exception, e
        try:
            loop.call_soon_threadsafe(tell, set_it, what)
        except RuntimeError:
            pass  # the replica is gone

    name = getattr(work, "__name__", "work")
    threading.Thread(target=run, name=f"long-{name}", daemon=True).start()
    return await answer


def key_of(*parts: Any) -> str:
    """One name for the same question by the same caller. Tokens and images do not stay
    in memory for it."""

    def plain(value: Any) -> Any:
        if isinstance(value, (np.ndarray, np.generic)):
            data = np.ascontiguousarray(value)
            return [str(data.dtype), list(data.shape), hashlib.sha256(data).hexdigest()]
        return repr(value)

    return hashlib.sha256(json.dumps(parts, default=plain).encode()).hexdigest()


async def carry_on(app: Any, key: str, work: Callable[[], Awaitable[Any]]) -> Any:
    """The answer of *work*, which nobody else is doing under *key* or which is joined."""
    tasks: Dict[str, asyncio.Task] = vars(app).setdefault("_carry_on_tasks", {})
    task = tasks.get(key)
    if task is None:
        # In a context of its own. Ray Serve notes in the context which request a call
        # to another deployment belongs to, and cancels those calls together with it: a
        # plain task was ended at the same moment as its caller.
        task = asyncio.create_task(_run(work), context=contextvars.Context())
        tasks[key] = task
        task.add_done_callback(lambda done: _over(tasks, key, done))
    return await asyncio.shield(task)


#: No upload or merge takes this long. Without an end, work that hangs would be joined
#: by every new call and never begin again.
LONGEST_S = 12 * 3600.0


#: The name of a task whose work no longer belongs to a call. A name and not a context
#: variable: the worker ships these modules by value, and such a variable cannot be
#: packed, so the app did not start.
CARRIED = "carried-on"


def is_carried() -> bool:
    task = asyncio.current_task()
    return task is not None and task.get_name() == CARRIED


async def _run(work: Callable[[], Awaitable[Any]]) -> Any:

    async def alone() -> Any:
        return await work()

    # wait_for puts what it is given into a task; the name belongs to that one.
    named = asyncio.create_task(alone(), name=CARRIED)
    return await asyncio.wait_for(named, LONGEST_S)


def _over(tasks: Dict[str, asyncio.Task], key: str, task: asyncio.Task) -> None:
    # A finished answer is not kept: asked again, the pool itself says what it has.
    tasks.pop(key, None)
    if not task.cancelled() and task.exception() is not None:
        _log.warning(f"Work in the background failed: {type(task.exception())}")
