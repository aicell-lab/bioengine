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
from typing import Any, Awaitable, Callable, Dict

import numpy as np

_log = logging.getLogger("ray.serve")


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


async def _run(work: Callable[[], Awaitable[Any]]) -> Any:
    return await work()


def _over(tasks: Dict[str, asyncio.Task], key: str, task: asyncio.Task) -> None:
    # A finished answer is not kept: asked again, the pool itself says what it has.
    tasks.pop(key, None)
    if not task.cancelled() and task.exception() is not None:
        _log.warning(f"Work in the background failed: {type(task.exception())}")
