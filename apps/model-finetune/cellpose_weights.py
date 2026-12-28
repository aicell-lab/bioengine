"""Cellpose's own starting weights, checked, from the site that publishes them.

Cellpose fetches them from Hugging Face at the first use, with one try, no checksum and
the certificate check switched off. Hugging Face refuses some sites (429), and then the
user gets "HTTP Error 429" with no word on who refused or what to do. Here the file is put
in place BEFORE Cellpose looks for it, so its own download never runs for these names.

There is no copy of ours to fall back to: `cpdino` and `cpdino-vitb` are derived from
DINOv3, whose licence has terms for passing them on. Where a site is refused, its operator
puts the file into the folder by hand.

NO `import bioengine` here, nor in anything imported here: the training subprocess uses this
module, and in a process of the app that import can replace the app's source folder while the
app runs (its start-up hook takes the process for a new replica).
"""

import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlsplit

import base_checkpoint_mirror as bcm

#: name -> (None, sha256, size), the form of ``bcm.MIRROR_CHECKPOINTS``. The digests are
#: the ones Hugging Face states for mouseland/cellpose-sam.
PINS: Dict[str, Tuple[Optional[str], str, int]] = {
    "cpsam_v2": (
        None,
        "0f1cc3f7ecdd8a037a57c6c48d9d8921391be4cbce3fa9f13c3e3a2e1253c667",
        1233586851,
    ),
    "cpdino": (
        None,
        "fad0dda262554922da1c5ab0e0004b00c1b14b8a48bea6781b89222567577573",
        1213987717,
    ),
    "cpdino-vitb": (
        None,
        "3ed4c06a3963ab13ff377d4e2957174aaaf637434eb031ae9931fcbfaf9a217f",
        343599997,
    ),
}

ORIGIN = "https://huggingface.co/mouseland/cellpose-sam/resolve/main/{name}"

TRIES = 2
#: The longest pause between two tries, whatever the server asks for.
MAX_PAUSE_S = 15.0
PROBE_TIMEOUT_S = 3.0
PROBE_PAUSE_S = 3.0
#: The question before a training has 12 seconds. The time of a probe counts for EACH
#: address of a host, so a network that drops packets in silence can take a minute: the
#: caller stops waiting after this, and `no_answer` names the site.
STATUS_BUDGET_S = 10.0


class BaseWeightsUnavailable(RuntimeError):
    """The starting weights are not here and cannot be fetched."""


def folder() -> Path:
    from cellpose import models

    return Path(models.MODEL_DIR)


def here(name: str) -> bool:
    """Is the whole file on the disk? By its size: reading 1.2 GB for each question would
    cost more than it tells, and a download is checked before it gets its name."""
    path = folder() / name
    return path.is_file() and path.stat().st_size == PINS[name][2]


def _host(url: str) -> str:
    return urlsplit(url).netloc


def _why(url: str, error: BaseException) -> str:
    if isinstance(error, bcm.MirrorVerificationError):
        return f"{_host(url)} gave other bytes than expected, so they were not used"
    if isinstance(error, urllib.error.HTTPError):
        return f"{_host(url)} answered {error.code} ({error.reason})"
    reason = getattr(error, "reason", None) or error
    return f"{_host(url)}: {type(error).__name__}: {reason}"


class _Whole:
    """The body of a download, which must not end early. ``HTTPResponse.read`` gives a
    short file without an error, and that is worth a second try; wrong bytes are not."""

    def __init__(self, body: Any, size: int):
        self.body, self.size, self.got = body, size, 0

    def read(self, n: int) -> bytes:
        chunk = self.body.read(n)
        self.got += len(chunk)
        if not chunk and self.got < self.size:
            raise OSError(
                f"the download broke off after {self.got} of {self.size} bytes"
            )
        return chunk


def _pause(error: BaseException) -> Optional[float]:
    """Seconds to the next try, or None if another try cannot help."""
    if isinstance(error, bcm.MirrorVerificationError):
        return None
    if isinstance(error, urllib.error.HTTPError):
        if error.code not in (408, 429) and error.code < 500:
            return None
        try:
            asked = float((error.headers or {}).get("Retry-After") or 5)
        except ValueError:  # a date
            asked = MAX_PAUSE_S
        return min(max(asked, 0.0), MAX_PAUSE_S)
    return 2.0


def ensure(name: str) -> Optional[str]:
    """Put the weights *name* where Cellpose looks for them. Blocking. A name that is not
    one of Cellpose's own is left alone. Returns a line for the log if it fetched them.
    """
    if name not in PINS or here(name):
        return None
    url = ORIGIN.format(name=name)
    for attempt in range(TRIES):
        try:
            with urllib.request.urlopen(url, timeout=60) as body:
                whole = _Whole(body, PINS[name][2])
                bcm.install_verified(str(folder()), name, whole, pins=PINS)
            return f"Cellpose weights '{name}' fetched from {_host(url)} and checked"
        except Exception as error:
            pause = _pause(error)
            if pause is None or attempt == TRIES - 1:
                raise BaseWeightsUnavailable(
                    f"The starting weights '{name}' are not on this server and cannot be "
                    f"fetched: {_why(url, error)}. Choose another model, or ask the "
                    "operator of this server to put the file there."
                ) from None
            time.sleep(pause)


def _refuses(url: str) -> Optional[str]:
    """Why *url* cannot be fetched from here, or None. Asks for one byte, and a second time
    where `ensure` would: one slow answer must not refuse a training."""
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    for attempt in range(TRIES):
        try:
            urllib.request.urlopen(request, timeout=PROBE_TIMEOUT_S).close()
            return None
        except Exception as error:
            why, pause = _why(url, error), _pause(error)
        if pause is None:
            break
        if attempt < TRIES - 1:
            time.sleep(min(pause, PROBE_PAUSE_S))
    return why


def no_answer(name: str) -> Dict[str, Any]:
    """The status of *name* when `status` itself takes too long."""
    url = ORIGIN.format(name=name)
    reason = f"{_host(url)} gave no answer within {STATUS_BUDGET_S:.0f} seconds"
    return {"cached": False, "reachable": False, "url": url, "reason": reason}


def status(name: str) -> Dict[str, Any]:
    """``{cached, reachable, url, reason}``, the form of the preflight for micro-SAM."""
    out: Dict[str, Any] = {"cached": here(name), "reachable": None, "url": None}
    if out["cached"]:
        return out
    url = ORIGIN.format(name=name)
    why = _refuses(url)
    if why is None:
        return {**out, "reachable": True, "url": url}
    return {**out, "reachable": False, "url": url, "reason": why}
