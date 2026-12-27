"""Send a large weights file to S3 as a multipart upload of small parts.

A Cellpose-SAM checkpoint is about 1.2 GB. Sent as ONE presigned PUT through the
Hypha gateway, it has to finish inside the gateway's request timeout, which was
measured at about 90 s: a 1,218,599,439-byte PUT got HTTP 504 at 90.3 s, so any
uploader slower than about 13.5 MB/s fails. 100 MiB parts from the same machine
still got 504 and 503 on some parts; 20 MiB parts went through, 59 of 59 with no
retry. So a large file goes in ``PART_BYTES`` parts, each its own short request
that is retried on its own, and a file that fits in one part keeps the single PUT.

Both halves of a multipart upload are Hypha calls (``put_file_start_multipart``
and ``put_file_complete_multipart``, on the artifact manager and on
``public/s3-storage`` alike), and the bytes are sent by whoever holds the file.
That is often a different process from the one holding the Hypha connection, so
the upload is passed between them as a plain dict, a *target*:

* a ``str`` is a presigned single-PUT URL, as before;
* a dict made by :func:`multipart_target` carries the upload id, the part size
  and one presigned URL per part.

Only the standard library is used, so the torch-side runtime and the torch-free
entry can both import it.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

# Measured safe through the gateway (see the module docstring). S3 needs every
# part but the last to be at least 5 MiB, which this satisfies.
PART_BYTES = 20 * 1024 * 1024

# How many part URLs to mint when the file's size is not known where the upload
# is minted. Contributions and merged soups are written on the GPU runtime, after
# the entry has minted their target, so the entry mints room for this many bytes
# and the uploader sends only the parts its file needs. S3 completes an upload
# from the parts it is given, so unused URLs cost nothing but their signature.
MAX_UNSIZED_BYTES = 4 * 1024**3

PART_ATTEMPTS = 4
PART_BACKOFF_S = 2.0
PART_TIMEOUT_S = 120.0
# Seconds between two parts. The parts pass the one CPU of the Hypha server: 1.2 GB without
# a pause kept it busy for four minutes, and calls of others timed out.
PART_PAUSE_S = 3.0

Target = Union[str, Dict[str, Any]]


def part_count(n_bytes: int, part_bytes: Optional[int] = None) -> int:
    """Number of parts a file of ``n_bytes`` is sent in (at least one)."""
    part_bytes = PART_BYTES if part_bytes is None else part_bytes
    if n_bytes < 0:
        raise ValueError(f"n_bytes must be >= 0, got {n_bytes}")
    return max(1, math.ceil(n_bytes / part_bytes))


def multipart_target(
    started: Dict[str, Any], part_bytes: Optional[int] = None
) -> Dict[str, Any]:
    """The target for an upload that ``put_file_start_multipart`` started."""
    part_bytes = PART_BYTES if part_bytes is None else part_bytes
    return {
        "multipart": True,
        "upload_id": started["upload_id"],
        "part_bytes": int(part_bytes),
        "parts": [
            {"part_number": int(p["part_number"]), "url": p["url"]}
            for p in started["parts"]
        ],
    }


def is_multipart(target: Any) -> bool:
    return isinstance(target, dict) and target.get("multipart") is True


def _put(url: str, data: bytes, timeout: float) -> Optional[str]:
    """One PUT; returns the response's ETag header (None if it sent none)."""
    from urllib.request import Request, urlopen

    with urlopen(Request(url, data=data, method="PUT"), timeout=timeout) as r:
        r.read()
        return r.headers.get("ETag")


def _retryable(exc: BaseException) -> bool:
    from urllib.error import HTTPError, URLError

    if isinstance(exc, HTTPError):
        return exc.code in (408, 429) or exc.code >= 500
    return isinstance(exc, (URLError, OSError))


def put_parts(
    path: Path,
    target: Dict[str, Any],
    *,
    attempts: int = PART_ATTEMPTS,
    backoff_s: float = PART_BACKOFF_S,
    pause_s: Optional[float] = None,
    timeout: float = PART_TIMEOUT_S,
    put: Callable[[str, bytes, float], Optional[str]] = _put,
    sleep: Callable[[float], None] = time.sleep,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Send ``path`` to a multipart ``target``, one part at a time.

    Returns ``{"upload_id", "parts": [{"part_number", "etag"}, ...]}`` for exactly
    the parts this file needed, ready for ``put_file_complete_multipart``. Each part
    is retried on its own, so one slow or refused request costs one part, not the
    file. Between two parts it pauses. Blocks; callers run it in a thread.
    """
    path = Path(path)
    pause_s = PART_PAUSE_S if pause_s is None else pause_s
    size = path.stat().st_size
    part_bytes = int(target["part_bytes"])
    needed = part_count(size, part_bytes)
    urls = {int(p["part_number"]): p["url"] for p in target["parts"]}
    missing = [n for n in range(1, needed + 1) if n not in urls]
    if missing:
        raise ValueError(
            f"{path.name} is {size} bytes, which needs {needed} parts of "
            f"{part_bytes} bytes, but only {len(urls)} part URLs were minted "
            f"(missing part {missing[0]})"
        )
    done: List[Dict[str, Any]] = []
    with path.open("rb") as fh:
        for n in range(1, needed + 1):
            fh.seek((n - 1) * part_bytes)
            chunk = fh.read(part_bytes)
            for attempt in range(attempts):
                try:
                    etag = put(urls[n], chunk, timeout)
                    break
                except Exception as e:  # noqa: BLE001 - classified just below
                    if not _retryable(e) or attempt == attempts - 1:
                        raise
                    if log:
                        log(
                            f"part {n}/{needed} attempt {attempt + 1}/{attempts} "
                            f"failed ({type(e).__name__}: {e}); retrying"
                        )
                    sleep(backoff_s * 2**attempt)
            if not etag:
                # complete_multipart_upload refuses a part without its ETag, and
                # it would say so only after every other part had been sent.
                raise RuntimeError(
                    f"part {n}/{needed} of {path.name} was accepted without an ETag "
                    f"header, so the upload cannot be completed"
                )
            done.append({"part_number": n, "etag": etag})
            if n < needed:
                sleep(pause_s)
    return {"upload_id": target["upload_id"], "parts": done}
