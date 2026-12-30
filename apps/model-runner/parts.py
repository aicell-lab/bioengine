"""Which GPU replica runs a call, and in which order: a model stays loaded while it is
in use.

A GPU replica ("part") keeps one model in memory, and to change it takes 10 to 30 s and
more, where a run takes one second. Two rules avoid most changes:

* The entry sends a call to the part that has its model (``choose``).
* A part runs waiting calls for its loaded model first (``Turns``), and no call waits
  behind them for longer than ``LIMIT_S``.

Each part writes on the shared folder which model it has (``Board``), so the entry
knows it also after its own restart.
"""

import asyncio
import hashlib
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

# No call for another model waits longer than this behind calls for the loaded one.
# Counted from its arrival at the part.
LIMIT_S = 60.0
# So long a part waits for the next call for its model before it loads another one. A
# caller who sends one image after the other needs a moment to fetch his result.
PAUSE_S = 3.0
# A call goes to a part without its model when the parts with it have more than this
# many calls more than that one.
MORE_CALLS = 4
# When that part's own model is in use, a call goes there only if the parts with its
# model are full: the change is paid twice, because the other caller needs his model
# back. A part takes so many calls (``max_ongoing_requests``), Ray Serve gives the rest
# to another one.
MAX_CALLS = 10
# After an error of the GPU a part counts as if it had this many calls more, for so
# long or until a model runs there: every load may fail on it, and a part where nothing
# is loaded would otherwise be the first to be chosen.
FAILED_CALLS = 4
FAILED_S = 300.0
# A model counts as in use for so long after its last call.
IN_USE_S = 10.0
# A part that has not written for this long is gone. It writes at each health check.
SILENT_S = 120.0
# The answer of a part to a call that was meant for another one. When many calls come at
# once, Ray Serve gives some of them to a part that was not named.
ELSEWHERE = "this call was meant for another replica"
# How long the entry waits before it asks again. After the last one any part may take it.
ASK_AGAIN_S = (0.05, 0.2, 0.5, 1.0)
# A model that is loaded nowhere goes back to the part that had it last, also when that
# part has so many more calls. Otherwise three models on two parts push each other out
# in turn, and every call pays for a change.
HOME_CALLS = 2


# What has to be equal in two calls of ``predict_from_disk`` to use one loaded model.
_SAME = (
    "rdf_path",
    "remote_modified",
    "weights_format",
    "default_blocksize_parameter",
    "overrides",
    "python_env",
)


def identity(call: Dict[str, Any]) -> str:
    """The same text for calls that can use the same loaded model."""
    text = json.dumps(
        [call.get(name) or None for name in _SAME], sort_keys=True, default=str
    )
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def model_name(rdf_path: str) -> str:
    """The name of a model for people, from the folder it is cached in."""
    name = Path(rdf_path).parent.name
    return "not a public model" if name.startswith(".") else name


class Turns:
    """One call at a time on the GPU. ``loaded`` is what the last call has left there."""

    def __init__(self, limit_s: float = LIMIT_S, pause_s: float = PAUSE_S) -> None:
        self._limit, self._pause = limit_s, pause_s
        self.loaded: Optional[str] = None
        self._busy = False
        self._waiting: List[dict] = []
        self._timer: Optional[asyncio.TimerHandle] = None
        self._released = float("-inf")

    def locked(self) -> bool:
        return self._busy

    @asynccontextmanager
    async def turn(self, model: Optional[str] = None):
        """Hold the GPU. ``model`` is the identity that the call can use, if any."""
        loop = asyncio.get_running_loop()
        call = {"model": model, "since": loop.time(), "go": loop.create_future()}
        self._waiting.append(call)
        self._next()
        try:
            await call["go"]
            yield
        finally:
            if call in self._waiting:  # cancelled before its turn
                self._waiting.remove(call)
            elif call["go"].done():
                self._busy = False
                self._released = loop.time()
            self._next()

    def _next(self) -> None:
        if self._timer:
            self._timer.cancel()
            self._timer = None
        if self._busy or not self._waiting:
            return
        loop = asyncio.get_running_loop()
        now = loop.time()
        waiting = [c for c in self._waiting if not c["go"].done()]
        if not waiting:  # all cancelled
            return
        first = waiting[0]
        same = [c for c in waiting if c["model"] and c["model"] == self.loaded]
        overdue = now - first["since"] >= self._limit
        if same and not overdue:
            first = same[0]
        elif self.loaded and not same and not overdue:
            # Perhaps the caller of the loaded model sends his next image.
            pause = min(
                self._released + self._pause - now,
                first["since"] + self._limit - now,
            )
            if pause > 0:
                self._timer = loop.call_later(pause, self._next)
                return
        self._waiting.remove(first)
        self._busy = True
        first["go"].set_result(None)


class At:
    """The handle of the runtime, whose calls go to one replica."""

    def __init__(self, runtime: Any, part: str) -> None:
        self._runtime, self._part = runtime, part

    def __getattr__(self, method: str) -> Any:
        return getattr(self._runtime, method).options(multiplexed_model_id=self._part)


class Board:
    """One small file for each part: which model it has, and when it wrote last."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)

    def write(self, part: str, **state: Any) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        file = self.folder / f"{part}.json"
        new = file.with_suffix(f".{os.getpid()}.tmp")
        new.write_text(json.dumps({"seen": time.time(), **state}))
        new.replace(file)

    def remove(self, part: str) -> None:
        (self.folder / f"{part}.json").unlink(missing_ok=True)

    def read(self) -> Dict[str, dict]:
        """The parts that are there. A file that cannot be read is no part."""
        parts = {}
        for file in self.folder.glob("*.json"):
            try:
                state = json.loads(file.read_text())
                silent = time.time() - state["seen"]
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if silent < SILENT_S:
                parts[file.stem] = state
            elif silent > 3600:
                file.unlink(missing_ok=True)
        return parts


class Calls:
    """The entry's own count of the calls that it has given to each part.

    ``model`` is ``None`` for the test of a model: it needs an empty GPU, leaves it
    empty, and may take minutes.
    """

    def __init__(self) -> None:
        # The models of the open calls of each part, in the order they were given.
        self._open: Dict[str, List[Optional[str]]] = {}
        self._gone: Dict[str, float] = {}
        self._home: Dict[str, str] = {}

    def choose(self, parts: Dict[str, dict], model: Optional[str]) -> Optional[str]:
        """The part for a call, or None when no part is known."""
        parts = {
            part: state
            for part, state in parts.items()
            if state["seen"] > self._gone.get(part, 0)
        }
        if not parts:
            return None

        def used(part: str) -> float:
            return parts[part].get("used") or 0

        def calls_of(part: str) -> int:
            failed = time.time() - (parts[part].get("failed_at") or 0) < FAILED_S
            return self.open(part) + (FAILED_CALLS if failed else 0)

        def order(part: str) -> tuple:
            # The fewest calls, then an empty one, then the one whose model was used
            # longest ago.
            return calls_of(part), bool(parts[part].get("model_key")), used(part)

        def has(part: str) -> Optional[str]:
            # With calls under way it is the model of the last one.
            calls = self._open.get(part)
            return calls[-1] if calls else parts[part].get("model_key")

        # A test may take minutes, and what waits behind it is not loaded yet.
        parts = {
            p: s for p, s in parts.items() if None not in self._open.get(p, ())
        } or (parts)
        free = min(parts, key=order)
        with_it = [part for part in parts if has(part) == model]
        home = self._home.get(model)
        if with_it:
            best, allowed = min(with_it, key=order), MORE_CALLS
            in_use = self.open(free) or time.time() - used(free) < IN_USE_S
            if has(free) and in_use:
                allowed = MAX_CALLS
        elif home in parts:
            best, allowed = home, HOME_CALLS
        else:
            return free
        full = self.open(best) >= MAX_CALLS > self.open(free)
        more = calls_of(best) - calls_of(free)
        return free if full or more > allowed else best

    def open(self, part: str) -> int:
        return len(self._open.get(part, ()))

    def given(self, part: Optional[str], model: Optional[str]) -> None:
        if not part:
            return
        self._open.setdefault(part, []).append(model)
        if model:
            self._home.pop(model, None)
            self._home[model] = part
            while len(self._home) > 100:
                del self._home[next(iter(self._home))]

    def moved(self, chosen: str, part: str, model: Optional[str]) -> None:
        """The call has come to another part than the chosen one."""
        self.done(chosen, model)
        self.given(part, model)
        # Believed again when it has written a new line.
        self._gone[chosen] = time.time()

    def done(self, part: str, model: Optional[str]) -> None:
        self._open[part].remove(model)
        if not self._open[part]:
            del self._open[part]
