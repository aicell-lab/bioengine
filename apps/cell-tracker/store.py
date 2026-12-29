"""Durable storage of Cell Tracker jobs, so results outlive the replica.

A job lives under ``<root>/jobs/<owner hash>/<job id>/``:

- ``meta.json``: the job record (state, progress, parameters, summary, stats).
- ``input_NNNN.npy``: the uploaded frames, in chunks of a few frames each.
- ``result_NNNN.npz``: the label masks and Cell Tracking Challenge masks per chunk.
- ``tables.json.gz``: cells, tracks, segments, CTC segments and res_track.txt.

``<root>/pending/<job id>.json`` marks a job that has not finished, so a new replica
can resume it after a restart without listing every user's jobs.

The owner hash is derived from the user id, and every read goes through it, so one
user's request can never name another user's job. The backend is any object with
four coroutines (``put``, ``get``, ``list``, ``remove``); see ``S3Backend`` for the
real one and the tests for an in-memory one.
"""

import gzip
import hashlib
import io
import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

CHUNK_BYTES = 16 * 1024 * 1024  # keeps each object well inside one upload request


def owner_hash(uid: str) -> str:
    return hashlib.sha256(uid.encode("utf-8")).hexdigest()[:20]


JOB_ID_RE = re.compile(r"^job-[0-9a-f]{12}$")
OWNER_HASH_RE = re.compile(r"^[0-9a-f]{20}$")
FINISHED = ("completed", "failed", "cancelled")
KEPT_RECORDS = 1000  # records of completed jobs held in memory, a few kB each


def check_job_id(job_id: Any) -> str:
    """A job id exactly as start_tracking makes it; anything else is refused."""
    if not isinstance(job_id, str) or not JOB_ID_RE.match(job_id):
        raise KeyError(f"Unknown job_id {str(job_id)[:40]!r}.")
    return job_id


def check_owner_hash(oh: Any) -> str:
    if not isinstance(oh, str) or not OWNER_HASH_RE.match(oh):
        raise ValueError("bad owner hash")
    return oh


def _same(array: np.ndarray) -> np.ndarray:
    return array


def frames_per_chunk(frame: np.ndarray) -> int:
    return max(1, CHUNK_BYTES // max(1, frame.nbytes))


def _npy(arr: np.ndarray) -> bytes:
    b = io.BytesIO()
    np.save(b, arr, allow_pickle=False)
    return b.getvalue()


def _npz(**arrays) -> bytes:
    b = io.BytesIO()
    np.savez_compressed(b, **arrays)
    return b.getvalue()


class JobStore:
    def __init__(self, backend, root: str = "apps/cell-tracker") -> None:
        self.b = backend
        self.root = root.rstrip("/")
        self._completed: Dict[Tuple[str, str], Dict[str, Any]] = {}  # see list_metas

    # ---------------------------------------------------------------- paths
    def _dir(self, oh: str, job_id: str) -> str:
        # Both parts are checked, so no request can climb out of its own folder
        # (the storage service normalises "a/../b" before it looks anything up).
        return f"{self.root}/jobs/{check_owner_hash(oh)}/{check_job_id(job_id)}"

    def _pending(self, job_id: str) -> str:
        return f"{self.root}/pending/{check_job_id(job_id)}.json"

    # ---------------------------------------------------------------- meta
    async def put_meta(self, oh: str, meta: Dict[str, Any]) -> None:
        try:
            await self.b.put(
                f"{self._dir(oh, meta['job_id'])}/meta.json",
                json.dumps(meta, default=float).encode(),
            )
        finally:  # after the write: a list during it may have read the old record
            self._completed.pop((oh, meta["job_id"]), None)

    async def get_meta(self, oh: str, job_id: str) -> Optional[Dict[str, Any]]:
        raw = await self.b.get(f"{self._dir(oh, job_id)}/meta.json")
        return None if raw is None else json.loads(raw)

    async def list_metas(self, oh: str) -> List[Dict[str, Any]]:
        """The records of this user's stored jobs. The record of a completed job does not
        change, so it is fetched once and then kept; the folder is listed every time,
        so a job added or removed by another instance is seen. A cancelled or failed
        record is never kept: a job cancelled here can still be running in another
        instance and end as completed, and only completed jobs are asked about before
        they are removed."""
        out = []
        for name in await self.b.list(f"{self.root}/jobs/{check_owner_hash(oh)}"):
            name = name.rstrip("/")
            if not JOB_ID_RE.match(name):
                continue
            m = self._completed.get((oh, name))
            if m is None:
                m = await self.get_meta(oh, name)
                if m is None or m.get("job_id") != name:
                    continue
                if m.get("state") == "completed":
                    while len(self._completed) >= KEPT_RECORDS:
                        self._completed.pop(next(iter(self._completed)))
                    self._completed[oh, name] = m
            out.append(dict(m))
        return out

    # ---------------------------------------------------------------- pending
    async def mark_pending(self, oh: str, job_id: str) -> None:
        await self.b.put(
            self._pending(job_id),
            json.dumps({"owner_hash": oh, "job_id": job_id, "t": time.time()}).encode(),
        )

    async def clear_pending(self, job_id: str) -> None:
        await self.b.remove(self._pending(job_id))

    async def list_pending(self) -> List[Dict[str, Any]]:
        out = []
        for name in await self.b.list(f"{self.root}/pending"):
            raw = await self.b.get(f"{self.root}/pending/{name}")
            if raw is None:
                continue
            p = json.loads(raw)
            if JOB_ID_RE.match(str(p.get("job_id"))) and OWNER_HASH_RE.match(
                str(p.get("owner_hash"))
            ):
                out.append(p)
        return out

    # ---------------------------------------------------------------- arrays
    async def put_inputs(self, oh: str, job_id: str, images: List[np.ndarray]) -> int:
        k = frames_per_chunk(np.asarray(images[0]))
        d = self._dir(oh, job_id)
        n = 0
        for c, i in enumerate(range(0, len(images), k)):
            await self.b.put(
                f"{d}/input_{c:04d}.npy", _npy(np.stack(images[i : i + k]))
            )
            n += 1
        return n

    async def get_inputs(
        self, oh: str, job_id: str, keep: Callable = _same
    ) -> List[np.ndarray]:
        """The frames; ``keep`` is applied to each as it arrives (e.g. scratch.put)."""
        d = self._dir(oh, job_id)
        names = sorted(n for n in await self.b.list(d) if n.startswith("input_"))
        frames: List[np.ndarray] = []
        for n in names:
            raw = await self.b.get(f"{d}/{n}")
            if raw is None:
                raise FileNotFoundError(f"{d}/{n}")
            stack = np.load(io.BytesIO(raw), allow_pickle=False)
            frames.extend(keep(a) for a in stack)
        return frames

    async def put_results(
        self,
        oh: str,
        job_id: str,
        masks: List[np.ndarray],
        ctc: List[np.ndarray],
        tables: Dict[str, Any],
    ) -> None:
        d = self._dir(oh, job_id)
        k = frames_per_chunk(np.asarray(masks[0]).astype(np.uint16))
        for c, i in enumerate(range(0, len(masks), k)):
            await self.b.put(
                f"{d}/result_{c:04d}.npz",
                _npz(
                    masks=np.stack(
                        [np.asarray(m, np.uint16) for m in masks[i : i + k]]
                    ),
                    ctc=np.stack([np.asarray(m, np.uint16) for m in ctc[i : i + k]]),
                ),
            )
        await self.b.put(
            f"{d}/tables.json.gz",
            gzip.compress(json.dumps(tables, default=float).encode()),
        )

    async def get_results(
        self, oh: str, job_id: str, keep: Callable = _same
    ) -> Dict[str, Any]:
        d = self._dir(oh, job_id)
        names = sorted(n for n in await self.b.list(d) if n.startswith("result_"))
        masks: List[np.ndarray] = []
        ctc: List[np.ndarray] = []
        for n in names:
            raw = await self.b.get(f"{d}/{n}")
            if raw is None:
                raise FileNotFoundError(f"{d}/{n}")
            z = np.load(io.BytesIO(raw), allow_pickle=False)
            masks.extend(keep(a) for a in z["masks"])
            ctc.extend(keep(a) for a in z["ctc"])
        raw = await self.b.get(f"{d}/tables.json.gz")
        if raw is None:
            raise FileNotFoundError(f"{d}/tables.json.gz")
        return {"masks": masks, "ctc": ctc, "tables": json.loads(gzip.decompress(raw))}

    async def delete_job(self, oh: str, job_id: str) -> None:
        self._completed.pop((oh, job_id), None)
        await self.b.remove(self._dir(oh, job_id))

    # ---------------------------------------------------------------- retention
    async def to_drop(
        self,
        oh: str,
        keep: int,
        max_age_s: float,
        now: Optional[float] = None,
        metas: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """This user's finished jobs that go: those older than ``max_age_s``, and those
        beyond the newest ``keep``, ordered by completion (not submission) time.
        Returns their records as (too old, one too many); unfinished jobs are in neither.
        ``metas``: the user's records, when the caller has just listed them.
        """
        now = time.time() if now is None else now
        done = [
            m
            for m in (await self.list_metas(oh) if metas is None else metas)
            if m.get("state") in FINISHED
        ]

        def finished(m):
            t = m.get("completed_at")
            if t is None:
                t = m.get("submitted_at")
            return float(t) if t is not None else None

        done.sort(key=lambda m: finished(m) or 0.0)
        old = [
            m for m in done if finished(m) is not None and now - finished(m) > max_age_s
        ]
        gone = {m["job_id"] for m in old}
        many = done[:-keep] if keep > 0 else done
        return old, [m for m in many if m["job_id"] not in gone]

    async def prune(
        self, oh: str, keep: int, max_age_s: float, now: Optional[float] = None
    ) -> List[str]:
        """Delete what ``to_drop`` names. Returns the deleted job ids."""
        old, many = await self.to_drop(oh, keep, max_age_s, now)
        drop = sorted(m["job_id"] for m in old + many)
        for job_id in drop:
            await self.delete_job(oh, job_id)
        return drop


class S3Backend:
    """JobStore backend on Hypha's ``public/s3-storage`` (presigned URLs)."""

    def __init__(self, s3) -> None:
        self.s3 = s3

    @staticmethod
    def _http(method: str, url: str, body: Optional[bytes] = None) -> Optional[bytes]:
        import urllib.error
        import urllib.request

        req = urllib.request.Request(url, data=body, method=method)
        if body is not None:
            req.add_header("Content-Type", "application/octet-stream")
        req.add_header("Accept-Encoding", "identity")
        try:
            with urllib.request.urlopen(req, timeout=300) as fh:
                return fh.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise

    async def _retry(self, fn, *a):
        import asyncio

        last = None
        for attempt in range(4):
            try:
                return await fn(*a)
            except Exception as e:  # transient transport failures
                last = e
                await asyncio.sleep(2 * (attempt + 1))
        raise last

    async def put(self, path: str, data: bytes) -> None:
        import asyncio

        async def go():
            url = await self.s3.put_file(file_path=path)
            await asyncio.to_thread(self._http, "PUT", url, data)

        await self._retry(go)

    async def get(self, path: str) -> Optional[bytes]:
        import asyncio

        async def go():
            try:
                url = await self.s3.get_file(file_path=path, use_proxy=True)
            except Exception as e:
                if "not" in str(e).lower() and "exist" in str(e).lower():
                    return None
                if "404" in str(e) or "NoSuchKey" in str(e):
                    return None
                raise
            return await asyncio.to_thread(self._http, "GET", url)

        return await self._retry(go)

    async def list(self, path: str) -> List[str]:
        try:
            items = await self.s3.list_files(path=path)
        except Exception as e:
            if "not" in str(e).lower() and (
                "exist" in str(e).lower() or "found" in str(e).lower()
            ):
                return []
            raise
        return [i["name"].rstrip("/") for i in items]

    async def remove(self, path: str) -> None:
        try:
            await self.s3.remove_file(path=path)
        except Exception as e:
            if "not" in str(e).lower() and (
                "exist" in str(e).lower() or "found" in str(e).lower()
            ):
                return
            raise
