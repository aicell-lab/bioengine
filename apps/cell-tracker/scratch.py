"""Frames and masks on the computer's own disk instead of in memory.

``put(array)`` returns the same array backed by a file. The operating system loads the
parts that are read and drops them again when memory is short, so a film of a gigabyte
costs the app almost no memory of its own. Everything that reads frames one by one works
on such an array as on any other; it cannot be written to.

The file loses its name before ``put`` returns. So nobody else on the computer can open
it, and its room is given back when the last use of the array ends: when a run ends or is
cancelled, and also when the app is killed. There is nothing to clean up at a start.
"""

import mmap
import os
import tempfile
from typing import Optional

import numpy as np

KEEP_FREE_BYTES = 5 * 2**30  # never fill the disk further than this

_dir: Optional[str] = None


class ScratchFull(RuntimeError):
    """The disk has no room; the message is written for the user."""


def _is_unsuited(path: str) -> bool:
    """True when ``path`` is not the computer's own disk: a network file system (a file
    without a name stays visible there, and reading is slower) or memory (tmpfs)."""
    path, best = os.path.realpath(path), ("", "")
    try:
        with open("/proc/mounts") as fh:
            for line in fh:
                _, at, kind = line.split()[:3]
                at = at.replace("\\040", " ")
                if (path + "/").startswith(at.rstrip("/") + "/"):
                    if len(at) >= len(best[0]):
                        best = (at, kind)
    except OSError:
        return False
    kinds = ("nfs", "cifs", "smb", "fuse", "lustre", "ceph", "gpfs", "tmpfs", "ramfs")
    return best[1].startswith(kinds)


def folder() -> str:
    """Where the files go: CELL_TRACKER_SCRATCH, else the computer's own /tmp, else the
    app's folder for temporary files (which can be shared storage)."""
    global _dir
    if _dir is None:
        given = os.getenv("CELL_TRACKER_SCRATCH")
        local = [p for p in ("/tmp", "/var/tmp") if os.access(p, os.W_OK | os.X_OK)]
        local = [p for p in local if not _is_unsuited(p)]
        _dir = given or (local + [tempfile.gettempdir()])[0]
    return _dir


def free_bytes() -> int:
    s = os.statvfs(folder())
    return s.f_bavail * s.f_frsize


def put(array) -> np.ndarray:
    """The same array, read-only, in a file without a name."""
    a = np.ascontiguousarray(array)
    if a.size == 0:
        return a
    if free_bytes() - a.nbytes < KEEP_FREE_BYTES:
        raise ScratchFull(
            "Cell Tracker's disk has no room for this film right now. Try again in a "
            "few minutes, or track a shorter part of it."
        )
    fd, path = tempfile.mkstemp(prefix="cell-tracker-", dir=folder())  # mode 0600
    try:
        os.unlink(path)
        with os.fdopen(os.dup(fd), "wb") as fh:
            fh.write(memoryview(a).cast("B"))
        buf = mmap.mmap(fd, a.nbytes, access=mmap.ACCESS_READ)
    except OSError as e:
        raise ScratchFull(f"Cell Tracker could not write a frame to its disk: {e}")
    finally:
        os.close(fd)
    return np.frombuffer(buf, dtype=a.dtype).reshape(a.shape)
