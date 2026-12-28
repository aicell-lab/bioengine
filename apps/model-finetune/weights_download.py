"""Fetch a large weights file through the Hypha server in small pieces.

The server ends a request on one of its links after 60 seconds in all. A shared model is
1.2 GB, so in one piece it needs more than 20 MB/s, and a site that is slower and cannot
reach the store behind the server could never start from it. So through the server a file
comes in pieces of ``PART_BYTES``, one at a time, each its own short request that is tried
again by itself, with a pause between them. A range over a large part of a file is never
asked for: the server holds about three times its size in memory for one.

Straight from the store it is one request, as before. The counterpart of
``weights_upload``; only the standard library, for the entry and the runtime alike.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Optional

from weights_upload import (
    PART_ATTEMPTS,
    PART_BACKOFF_S,
    PART_BYTES,
    PART_PAUSE_S,
    PART_TIMEOUT_S,
    _retryable,
)


class Incomplete(OSError):
    """A piece that is not the piece asked for."""


def _open(url: str, headers: dict, timeout: float):
    from urllib.request import Request, urlopen

    return urlopen(Request(url, headers=headers), timeout=timeout)


def _piece(opened: Callable[[], Any], first: int, last: int):
    """``(body, size of the whole file, etag)`` of one request for bytes *first* to
    *last*. The size is None if the server sent the whole file instead."""
    with opened() as answer:
        body = answer.read()
        if getattr(answer, "status", 200) != 206:
            declared = answer.headers.get("Content-Length")
            if declared is not None and len(body) != int(declared):
                raise Incomplete(f"{len(body)} of {declared} bytes")
            return body, None, None
        said = answer.headers.get("Content-Range") or ""
        found = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", said.strip())
        if not found:
            raise Incomplete(f"no usable Content-Range: {said[:60]!r}")
        a, b, size = map(int, found.groups())
        if a != first or b != min(last, size - 1) or len(body) != b - a + 1:
            raise Incomplete(f"asked for {first}-{last}, got {said} of {len(body)}")
        return body, size, answer.headers.get("ETag")


def in_pieces(
    url: str,
    *,
    part_bytes: int = PART_BYTES,
    attempts: int = PART_ATTEMPTS,
    backoff_s: float = PART_BACKOFF_S,
    pause_s: Optional[float] = None,
    timeout: float = PART_TIMEOUT_S,
    opener: Callable[[str, dict, float], Any] = _open,
    sleep: Callable[[float], None] = time.sleep,
    log: Optional[Callable[[str], None]] = None,
) -> bytes:
    """The whole file at *url*, one piece after the other. Blocks; run it in a thread.

    403 and 404 are tried again as well: a store can need some seconds to show a file that
    was just written. A server that does not know ranges sends the whole file, and that is
    taken as it is."""
    from http.client import HTTPException

    pause_s = PART_PAUSE_S if pause_s is None else pause_s
    whole: Optional[bytearray] = None
    size = etag = None
    first = 0
    while size is None or first < size:
        last = first + part_bytes - 1
        headers = {"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"}
        for attempt in range(attempts):
            try:
                body, total, tag = _piece(
                    lambda: opener(url, headers, timeout), first, last
                )
                break
            except Exception as e:  # noqa: BLE001 - classified just below
                again = (
                    _retryable(e)
                    or isinstance(e, HTTPException)
                    or getattr(e, "code", None) in (403, 404)
                )
                if not again or attempt == attempts - 1:
                    raise
                if log:
                    log(
                        f"bytes {first}-{last}, attempt {attempt + 1}/{attempts} "
                        f"failed ({type(e).__name__}); trying again"
                    )
                sleep(backoff_s * 2**attempt)
        if total is None:
            if first:
                raise Incomplete("the server stopped answering with pieces")
            return body
        if whole is None:
            whole, size, etag = bytearray(total), total, tag
        elif (total, tag) != (size, etag):
            raise Incomplete("the file changed while it was fetched")
        whole[first : first + len(body)] = body
        first += len(body)
        if first < size:
            sleep(pause_s)
    return bytes(whole)
