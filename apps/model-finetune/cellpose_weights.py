"""Cellpose's own starting weights: checked, from the site that publishes them or from
our copy.

Cellpose fetches them from Hugging Face at the first use, with one try, no checksum and
the certificate check switched off. Hugging Face refuses some sites (429), and then the
user gets "HTTP Error 429" with no word on who refused or what to do. Here the file is put
in place BEFORE Cellpose looks for it, so its own download never runs for these names.
"""

import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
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
#: World-readable and pinned to one version, so it needs no token: an app that the worker
#: adopted after a restart has none.
MIRROR = (
    "https://hypha.aicell.io/bioimage-io/artifacts/cellpose-checkpoint-mirror/"
    "files/{name}?version=v0"
)
SOURCES = (ORIGIN, MIRROR)

TRIES = 2
#: The longest pause between two tries, whatever the server asks for.
MAX_PAUSE_S = 15.0
PROBE_TIMEOUT_S = 3.0


class BaseWeightsUnavailable(RuntimeError):
    """The starting weights are not here and no source gives them."""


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
    if isinstance(error, urllib.error.HTTPError):
        return f"{_host(url)} answered {error.code} ({error.reason})"
    reason = getattr(error, "reason", None) or error
    return f"{_host(url)}: {type(error).__name__}: {reason}"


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


def ensure(name: str) -> None:
    """Put the weights *name* where Cellpose looks for them. Blocking. A name that is not
    one of Cellpose's own is left alone."""
    import bioengine

    if name not in PINS or here(name):
        return
    reasons: List[str] = []
    for source in SOURCES:
        url = source.format(name=name)
        for attempt in range(TRIES):
            try:
                with urllib.request.urlopen(url, timeout=60) as body:
                    bcm.install_verified(str(folder()), name, body, pins=PINS)
                bioengine.logger.info(
                    f"Cellpose weights '{name}' fetched from {_host(url)} and checked"
                )
                return
            except Exception as error:
                pause = _pause(error)
                if pause is None or attempt == TRIES - 1:
                    reasons.append(_why(url, error))
                    break
                time.sleep(pause)
    raise BaseWeightsUnavailable(unavailable(name, reasons))


def unavailable(name: str, reasons: List[str]) -> str:
    return (
        f"The starting weights '{name}' are not on this server and cannot be fetched: "
        f"{'; '.join(reasons)}. Choose another model, or ask the operator of this server "
        "to put the file there."
    )


def _refuses(url: str) -> Optional[str]:
    """Why *url* cannot be fetched from here, or None. Asks for one byte."""
    try:
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        urllib.request.urlopen(request, timeout=PROBE_TIMEOUT_S).close()
        return None
    except Exception as error:
        return _why(url, error)


def status(name: str) -> Dict[str, Any]:
    """``{cached, reachable, url, reason}``, the form of the preflight for micro-SAM."""
    out: Dict[str, Any] = {"cached": here(name), "reachable": None, "url": None}
    if out["cached"]:
        return out
    reasons = []
    for source in SOURCES:
        url = source.format(name=name)
        why = _refuses(url)
        if why is None:
            return {**out, "reachable": True, "url": url}
        reasons.append(why)
    return {
        **out,
        "reachable": False,
        "url": SOURCES[0].format(name=name),
        "reason": "; ".join(reasons),
    }
