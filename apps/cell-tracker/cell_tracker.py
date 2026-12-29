"""Cell Tracker — BioEngine app.

Segments every frame of a 2D time-lapse with a BioImage Model Zoo model run by
Model Runner (bioimage-io/model-runner), links the cells over time in this
app with TrackMate's LAP and Kalman trackers (tracking.py; the LAP solve is
laptrack's), and serves dataset statistics, per-cell measurements and per-frame views to its
web page. The pure logic lives in core.py.
"""

import asyncio
import base64
import io
import json
import os
import sys
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import bioengine
from pydantic import Field

SERVER_URL = "https://hypha.aicell.io"
MODEL_RUNNER_ID = "bioimage-io/model-runner"
# Result URLs are only downloaded from the server this app is connected to.
_SERVER_HOST = SERVER_URL.split("://", 1)[1].split("/", 1)[0]
SEG_CONCURRENCY = 2  # frames in flight at Model Runner
# Limits. Every one is per user unless named TOTAL, so one user's activity never
# removes another user's data. Finished results live in storage (store.py); memory
# only caches a few of them, so dropping one from memory loses nothing.
MAX_DATASETS_PER_USER = 8  # open (not yet started) uploads per user; memory is
# bounded by MAX_UPLOAD_BYTES_PER_USER, so this only stops ids piling up
MAX_ACTIVE_PER_USER = 2  # queued or running jobs per user
# Disk. Every decoded frame and every label mask is a file on the computer's own disk
# (scratch.py), counted against DISK_BUDGET: open uploads, plus, for each job held
# (running, or a finished one cached for viewing), its images and its two uint16 label
# stacks (masks and CTC masks). Each check runs BEFORE the allocation: an upload's
# decoded size is read from its header, a job reserves its full size when it starts,
# and a stored job reserves it (_reserved) from the room check until its arrays are in
# _jobs, so a concurrent upload cannot take the same room. Cached finished jobs are
# dropped (they are in storage) to make room; otherwise the call is refused.
DISK_BUDGET = 12 * 2**30
MAX_JOB_BYTES = 3328 * 2**20  # one job: images + 2 uint16 label stacks
MAX_ACTIVE_TOTAL = 3  # queued or running jobs on this replica
MAX_UPLOAD_BYTES_PER_USER = 1024 * 2**20  # decoded, one user's open uploads
# Memory (4096 MiB) holds only what is being worked on:
#   PARTS_BUDGET, chunks of files still arriving    768 MiB
#   one file being joined and decoded         256 + 300 MiB
#   building one results zip (_zip_lock: one), linking one run (_link_lock: one)
#   interpreter, numpy, laptrack, hypha-rpc        ~800 MiB
PARTS_BUDGET = 768 * 2**20  # chunks of files still arriving, everybody's
PARTS_PER_USER = 256 * 2**20  # the same, one user's
PARTS_IDLE_S = 600  # a file whose next chunk does not come for so long is dropped
MAX_FILE_BYTES = 256 * 2**20  # one uploaded file (a stack is sent in chunks)
MAX_DECODED_BYTES = 300 * 2**20  # one file's frames, decoded in memory at once
MEM_CACHE_JOBS = 2  # finished jobs cached in memory (least recently used dropped)
KEEP_JOBS_PER_USER = 20  # finished jobs kept in storage per user
KEEP_DAYS = 14  # finished jobs older than this are deleted from storage
HEARTBEAT_S = 30  # a running job refreshes its stored record this often
UPLOAD_IDLE_S = 6 * 3600  # an upload that is not started for so long is dropped
OUTAGE_S = 900  # a run waits so long for a server or a Model Runner that is away
STALE_S = 180  # an unfinished job not refreshed for this long is resumed by any replica


def _read_pip(name: str) -> List[str]:
    text = (Path(__file__).parent / name).read_text()
    return [
        l.strip()
        for l in text.splitlines()
        if l.strip() and not l.lstrip().startswith("#")
    ]


def _to_disk(array):
    """The array in a file without a name on this computer's disk (scratch.py)."""
    import scratch

    return scratch.put(array)


def _log(*a):
    print("[cell-tracker]", *a, file=sys.stderr, flush=True)


# Errors a user can act on keep their own one-line message; anything else is
# logged in full under an id, and the caller sees only that id.
_USER_ERRORS = (ValueError, KeyError, PermissionError, RuntimeError, TimeoutError)


def _user_errors(f):
    import functools

    @functools.wraps(f)
    async def wrapper(*args, **kwargs):
        try:
            return await f(*args, **kwargs)
        except _USER_ERRORS as e:
            msg = e.args[0] if isinstance(e, KeyError) and e.args else e
            try:
                clean = type(e)(_user_error(Exception(str(msg))))
            except Exception:  # an exception type that takes other arguments
                clean = RuntimeError(_user_error(Exception(str(msg))))
            raise clean from None
        except Exception:  # noqa: BLE001 — reported by id, logged in full
            import traceback

            eid = uuid.uuid4().hex[:8]
            _log(f"error {eid} in {f.__name__}: {traceback.format_exc()}")
            raise RuntimeError(
                f"Internal error (id {eid}). Please try again; if it keeps "
                "happening, report this id."
            ) from None

    return wrapper


_NO_STORAGE = (
    "Stored runs cannot be read at the moment: the storage service does not answer. "
    "They are not lost. Cell Tracker tries again every minute; please try again soon."
)


def _caller(context: Optional[Dict[str, Any]]) -> str:
    """The calling user's id, from the context Hypha injects at the service boundary
    (a client cannot set it). Anonymous callers are refused, and so is a call that
    arrives without a usable context: the check fails closed. A run uses shared
    compute, and every dataset and job belongs to the user who created it."""
    user = context.get("user") if isinstance(context, dict) else None
    uid = user.get("id") if isinstance(user, dict) else None
    if (
        not isinstance(uid, str)
        or not uid
        or uid == "anonymous"
        or user.get("is_anonymous") is not False
    ):
        raise PermissionError(
            "Log in to use Cell Tracker: anonymous calls are not accepted."
        )
    return uid


@bioengine.app(
    num_cpus=2,
    memory_mb=4 * 1024,
    pip=_read_pip("requirements-cell_tracker.txt"),
    max_ongoing_requests=20,
)
class CellTracker:
    def __init__(self) -> None:
        self.start_time = time.time()
        self._token = os.getenv("HYPHA_TOKEN")
        self._hypha = None
        self._datasets: Dict[str, Dict[str, Any]] = {}
        self._jobs: Dict[str, Dict[str, Any]] = (
            {}
        )  # running jobs + a cache of finished ones
        self._job_tasks: Dict[str, asyncio.Task] = {}
        self._tasks: set = set()
        self._store = None  # store.JobStore once storage is reachable
        self._lock = asyncio.Lock()
        # Bytes promised to arrays still being loaded from storage (_done, resume):
        # counted in _mem_total from the room check until the arrays are in _jobs,
        # so an upload during the slow load cannot take the same room.
        self._reserved = 0
        self._zip_lock = asyncio.Lock()  # one results zip is built at a time
        self._svc_lock = asyncio.Lock()  # one frame asks for a new Model Runner handle
        self._link_up = asyncio.Lock()  # one call replaces a dead connection
        self._retired: List[Any] = []  # replaced, but the storage may still use them
        self._runners: Dict[str, Any] = {}  # Model Runner id -> the newest handle
        self._link_lock = asyncio.Lock()  # one run links at a time (memory budget)
        here = Path(__file__).parent
        # reported by ping, so a page can show which service version it talks to: the
        # worker sets the deployed version; the manifest is the fallback outside a worker
        self._version = os.environ.get("BIOENGINE_ARTIFACT_VERSION") or None
        try:
            m = re.search(
                r"^version:\s*(\S+)", (here / "manifest.yaml").read_text(), re.M
            )
            if not self._version and m:
                self._version = m.group(1).strip("'\"")
        except Exception:
            pass
        try:
            self._screen = json.loads((here / "screen_ranking.json").read_text())
        except Exception:
            self._screen = None

    # ------------------------------------------------------------------ setup
    @bioengine.async_init
    async def _connect(self) -> None:
        from hypha_rpc import connect_to_server

        if not self._token:
            raise RuntimeError("HYPHA_TOKEN environment variable is not set")
        self._hypha = await connect_to_server(
            {"server_url": SERVER_URL, "token": self._token}
        )
        _log("connected to", SERVER_URL)
        await self._open_store()
        self._spawn(self._resume_loop())

    async def _open_store(self) -> bool:
        """Reach the job storage. Called at the start and, until it answers, again by
        the resume loop: a storage service that is away for a moment at the start must
        not hide the stored runs until the next restart."""
        import store

        used = self._hypha
        try:
            s3 = await self._s3()
            # A test deployment sets CELL_TRACKER_STORE to its own prefix, so it never
            # resumes or prunes the production instance's jobs.
            root = os.getenv("CELL_TRACKER_STORE") or "apps/cell-tracker"
            st = store.JobStore(store.S3Backend(s3), root=root)
            await st.list_pending()  # fail here, not on a user's first call
        except Exception as e:
            _log(f"job storage UNAVAILABLE, results are held in memory only: {e}")
            return False
        if self._hypha is not used:
            return False  # replaced meanwhile, and closed: the next scan opens it
        self._store = st
        _log(f"job storage: public/s3-storage, prefix {root}")
        return True

    async def _store_held_jobs(self) -> None:
        """Save the runs that finished while the storage was away or refused them. Runs
        on every scan, so one failed write does not lose a run. A failed or cancelled
        run has only its record."""
        for j in list(self._jobs.values()):
            if j["state"] not in ("completed", "failed", "cancelled"):
                continue
            if j.get("_stored") or (j["state"] == "completed" and "_masks" not in j):
                continue
            try:
                if j["state"] == "completed":
                    if not j.get("_stored_inputs"):
                        await self._store.put_inputs(
                            j["owner_hash"], j["job_id"], j["_images"]
                        )
                        j["_stored_inputs"] = True
                    await self._put_results(j)
                await self._store.put_meta(j["owner_hash"], _public(j, keep_owner=True))
                j["_stored"] = True
                j.pop("storage_error", None)
            except Exception as e:
                _log(
                    f"could not store {j['job_id']} now, the next scan tries again: {e}"
                )

    async def _put_results(self, j: Dict[str, Any]) -> None:
        await self._store.put_results(
            j["owner_hash"],
            j["job_id"],
            j["_masks"],
            j["_ctc"],
            {
                "cells": j["_cells"],
                "tracks": j["_tracks"],
                "segments": j["_segments"],
                "ctc_tracks": j["_ctc_tracks"],
                "res_track": j["_res_track"],
            },
        )

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _svc(self, sid: str):
        """A service of the server. When the connection itself is gone, a new one takes
        its place, for the job storage too, and the old one is closed."""
        import core

        used = self._hypha
        try:
            return await asyncio.wait_for(used.get_service(sid), 40)
        except Exception as e:
            if core.answered(e):
                raise
            async with self._link_up:  # whoever finds it dead first replaces it
                if self._hypha is used:
                    if await self._server_answers(used):
                        raise  # only this service hangs; all runs share the connection
                    await self._reconnect()
            return await asyncio.wait_for(self._hypha.get_service(sid), 40)

    @staticmethod
    async def _server_answers(connection) -> bool:
        try:
            await asyncio.wait_for(connection.echo("cell-tracker"), 10)
            return True
        except Exception:
            return False

    async def _reconnect(self) -> None:
        from hypha_rpc import connect_to_server

        _log("reconnecting to Hypha")
        new = await connect_to_server({"server_url": SERVER_URL, "token": self._token})
        self._retired.append(self._hypha)
        self._hypha = new
        try:
            await self._retire()
        except Exception as e:  # the resume loop tries it again
            _log(f"the job storage is not back yet: {type(e).__name__}")

    async def _retire(self) -> None:
        """Move the job storage off the connections that were replaced; close them.
        A further connection may be lost while this waits. It is then left to the next
        call: what is closed here was replaced before the storage was moved."""
        replaced, now = list(self._retired), self._hypha
        if not replaced:
            return
        if self._store is not None:
            s3 = await self._s3()
            if self._hypha is not now:
                return  # this handle belongs to a connection that is gone as well
            self._store.b.s3 = s3
        for old in replaced:
            if old not in self._retired:
                continue  # another call closes it
            self._retired.remove(old)
            try:
                await asyncio.wait_for(old.disconnect(), 30)
            except Exception as e:
                _log(f"an old connection did not close: {type(e).__name__}")

    async def _s3(self):
        return await bioengine.reconnecting_service(
            self._hypha,
            "public/s3-storage",
            repeatable=("put_file", "get_file", "list_files"),
        )

    @bioengine.smoke_test
    async def _smoke(self) -> None:
        import numpy as np
        import core

        m = np.zeros((20, 20), np.uint16)
        m[2:8, 2:8] = 1
        m[10:18, 10:18] = 2
        assert core.instance_f1(m, m)["f1"] == 1.0
        assert len(core.measure_frame(m, m, 0)) == 2

    # ------------------------------------------------------------------ info
    @bioengine.method(context=True)
    @_user_errors
    async def ping(self, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Service status: version, storage and limits. Needs no login, and says
        nothing about a user."""
        return {
            "status": "ok",
            "version": getattr(self, "_version", None),
            "uptime": time.time() - self.start_time,
            "model_runner": MODEL_RUNNER_ID,
            "linking": "in this app (TrackMate LAP and Kalman trackers)",
            "storage": self._store is not None,
            "keep_days": KEEP_DAYS,
            "keep_runs": KEEP_JOBS_PER_USER,
            "max_file_bytes": MAX_FILE_BYTES,
        }

    @bioengine.method(context=True)
    @_user_errors
    async def list_models(
        self, context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Segmentation models this app can run, the default, and the screening result.
        Needs no login."""
        import core

        rec = (self._screen or {}).get("winner") or core.DEFAULT_MODEL
        return {
            "models": [
                {"model_id": k, "label": v["label"], "kind": v["kind"]}
                for k, v in core.MODEL_SPECS.items()
            ],
            "any_zoo_model": True,
            "note": (
                "These models are tested with Cell Tracker. start_tracking also takes "
                "any other BioImage Model Zoo model id that a Model Runner service can "
                "run on 2D images; its input and output are read from the model's RDF."
            ),
            "model_runner": MODEL_RUNNER_ID,
            "default": core.DEFAULT_MODEL,
            "recommended": rec,
            "screening": self._screen,
        }

    # ------------------------------------------------------------------ data
    @bioengine.method(context=True)
    @_user_errors
    async def create_dataset(
        self,
        name: str = Field("time-lapse", description="A name for the dataset."),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Open an empty dataset; then send frames with add_frames. Returns
        {dataset_id}. Needs a signed-in user, like every method except ping and
        list_models."""
        uid = _caller(context)
        did = "ds-" + uuid.uuid4().hex[:12]
        # Only this user's own least recently used open uploads make room; nobody
        # else's. "Used" moves on every add, so an upload still in progress (in
        # another tab, or while a refused file is retried) is never the one evicted.
        mine = sorted(
            (k for k, d in self._datasets.items() if d["owner"] == uid),
            # Empty ones (e.g. left by a refused file) go first, then the least
            # recently used.
            key=lambda k: (
                bool(self._datasets[k]["frames"] or self._datasets[k]["parts"]),
                self._datasets[k]["used"],
            ),
        )
        for k in mine[: max(0, len(mine) - (MAX_DATASETS_PER_USER - 1))]:
            self._datasets.pop(k, None)
        self._datasets[did] = {
            "name": str(name),
            "frames": {},
            "parts": {},
            "dropped": {},  # files that began to arrive and never came whole: why
            "whole": {},  # files that arrived in chunks: their number of chunks
            "created": time.time(),
            "used": time.time(),
            "owner": uid,
        }
        return {"dataset_id": did}

    @bioengine.method(context=True)
    @_user_errors
    async def add_frames(
        self,
        dataset_id: str = Field(..., description="From create_dataset."),
        files: List[Dict[str, Any]] = Field(
            ...,
            description="[{name, data}] — data is the raw bytes of a TIFF/PNG/NPY frame, or a (T,Y,X) TIFF stack.",
        ),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Add frames (files are ordered by name when tracking starts, so number them
        with leading zeros: t2 comes after t10). Returns {n_frames, added, shapes};
        all frames must have the same size. Send files above a few MB with
        add_file_chunk."""
        uid = _caller(context)
        ds = self._own_dataset(dataset_id, uid)
        added = []
        for f in files:
            added += self._add_file(ds, uid, str(f["name"]), bytes(f["data"]))
        return self._dataset_summary(ds, len(added))

    @bioengine.method(context=True)
    @_user_errors
    async def add_file_chunk(
        self,
        dataset_id: str = Field(..., description="From create_dataset."),
        name: str = Field(..., description="The file name."),
        index: int = Field(..., description="0-based chunk index."),
        total: int = Field(..., description="Number of chunks of this file."),
        data: bytes = Field(..., description="This chunk's bytes."),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Send one large file in chunks (the page uses this above a few MB). The file is
        decoded when its last chunk arrives; chunks may be re-sent safely."""
        uid = _caller(context)
        ds = self._own_dataset(dataset_id, uid)
        name, index, total = str(name), int(index), int(total)
        if not 0 <= index < total:
            raise ValueError(f"chunk {index} outside 0..{total - 1}")
        if index > 0 and ds["whole"].get(name) == total:
            # its answer was lost and the chunk is sent again; the file is in place
            return {
                "received": total,
                "total": total,
                **self._dataset_summary(ds, 0),
            }
        old = len(ds["parts"].get(name, {}).get("chunks", {}).get(index, b""))
        self._check_room(uid, name, len(data) - old)
        self._drop_idle_parts()
        if index == 0:  # the file is sent (again) from its start
            ds["dropped"].pop(name, None)
            ds["whole"].pop(name, None)
            for d in self._datasets.values():  # a new try replaces one that broke off
                if d is not ds and d["owner"] == uid and d["parts"].pop(name, None):
                    d["dropped"][name] = "a newer upload of a file of this name began"
        if name in ds["dropped"]:
            raise ValueError(
                f"{name}: {ds['dropped'][name]}, so the part that had arrived is gone. "
                "Upload the film again, one film at a time."
            )
        old = len(ds["parts"].get(name, {}).get("chunks", {}).get(index, b""))
        more = len(data) - old
        if self._parts_bytes(uid) + more > max(PARTS_PER_USER, MAX_FILE_BYTES):
            raise ValueError(
                f"{name}: other files of yours are still arriving in chunks. Send one "
                "large file after the other."
            )
        if self._parts_bytes() + more > PARTS_BUDGET:
            raise ValueError(
                f"{name}: Cell Tracker is receiving too many large files at once. Try "
                "again in a few minutes."
            )
        part = ds["parts"].setdefault(name, {"total": total, "chunks": {}})
        if part["total"] != total:
            raise ValueError(
                f"{name}: chunk {index} says the file has {total} chunks, earlier "
                f"chunks said {part['total']}. Start the upload of this file again."
            )
        part["chunks"][index] = bytes(data)
        part["at"] = time.time()
        size = sum(len(c) for c in part["chunks"].values())
        if size > MAX_FILE_BYTES:
            ds["parts"].pop(name, None)
            raise ValueError(
                f"{name} is larger than {MAX_FILE_BYTES // 2**20} MB. Split it into "
                "several files of consecutive frames, named in order, and upload them "
                "together: they are one film."
            )
        if len(part["chunks"]) < part["total"]:
            return {"received": len(part["chunks"]), "total": part["total"]}
        ds["parts"].pop(name, None)
        blob = bytearray()
        for i in range(part["total"]):  # free each chunk as it is copied
            blob += part["chunks"].pop(i)
        blob = bytes(blob)
        added = self._add_file(ds, uid, name, blob)
        ds["whole"][name] = total
        return {
            "received": total,
            "total": total,
            **self._dataset_summary(ds, len(added)),
        }

    @staticmethod
    def _check_whole(ds) -> None:
        """A film with a hole in it must not be tracked as if it were whole."""
        missing = sorted(set(ds["parts"]) | set(ds["dropped"]))
        if missing:
            raise ValueError(
                f"The film is not complete: {', '.join(missing[:3])}"
                f"{' and more' if len(missing) > 3 else ''} did not arrive whole. "
                "Upload the film again."
            )

    def _drop_idle_parts(self) -> None:
        """Forget files that stopped arriving, so a broken upload blocks nobody."""
        now = time.time()
        for d in self._datasets.values():
            for name in [
                k
                for k, p in d["parts"].items()
                if now - p.get("at", now) > PARTS_IDLE_S
            ]:
                d["parts"].pop(name)
                d["dropped"][name] = "its upload stood still for too long"

    def _add_file(self, ds, uid: str, name: str, data: bytes) -> List[str]:
        import core

        if len(data) > MAX_FILE_BYTES:
            raise ValueError(
                f"{name} is larger than {MAX_FILE_BYTES // 2**20} MB. Split it into "
                "several files of consecutive frames, named in order, and upload them "
                "together: they are one film."
            )
        mine = MAX_UPLOAD_BYTES_PER_USER - self._held_bytes(uid)
        limit = min(MAX_DECODED_BYTES, mine, self._room_left())
        # refused from the header, before any pixel is decoded; InputError names the file
        try:
            arr = core.decode_frames(name, data, max_bytes=limit)
        except core.TooLarge as e:
            if (e.nbytes or limit + 1) > min(mine, self._room_left()):
                # not this one file: the film or the app is full, and that is another
                # message with other advice (never returns)
                self._check_room(uid, name, e.nbytes or limit + 1)
            raise
        self._check_room(uid, name, arr.nbytes)
        stack = arr.ndim != 2
        new = {  # all of them or, on a full disk, none
            f"{name}#{i:05d}" if stack else name: _to_disk(a)
            for i, a in enumerate(arr if stack else [arr])
        }
        ds["frames"].update(new)
        ds["parts"].pop(name, None)  # what had arrived of it in chunks is replaced
        ds["dropped"].pop(name, None)
        return list(new)

    @staticmethod
    def _dataset_summary(ds, added: int) -> Dict[str, Any]:
        shapes = {tuple(v.shape) for v in ds["frames"].values()}
        return {
            "n_frames": len(ds["frames"]),
            "added": added,
            "shapes": [list(s) for s in shapes],
        }

    # ------------------------------------------------------------------ jobs
    @bioengine.method(context=True)
    @_user_errors
    async def start_tracking(
        self,
        dataset_id: str = Field(..., description="From create_dataset."),
        model_id: str = Field(
            "passionate-bug",
            description="Segmentation model: a BioImage Model Zoo model id, e.g. "
            "'passionate-bug' (see list_models for the tested ones; any 2D zoo model "
            "the Model Runner service can run is accepted).",
        ),
        model_runner: str = Field(
            MODEL_RUNNER_ID,
            description="Service id of the Model Runner that runs the model, "
            "'<workspace>/<service>'. It must be a public service.",
        ),
        tracker: str = Field("lap", description="'lap', 'simple_lap' or 'kalman'."),
        max_link_distance: float = Field(
            25.0,
            description="Largest frame-to-frame displacement, pixels. Set it from your "
            "images: too small breaks tracks, too large links different cells.",
        ),
        max_frame_gap: int = Field(
            2, description="TrackMate Max frame gap (2 bridges one missed frame)."
        ),
        allow_splitting: bool = Field(True, description="Detect divisions (LAP only)."),
        division_search: bool = Field(
            False,
            description="Search divisions separately from frame-to-frame links "
            "(LAP with allow_splitting only). The app measures the median cell "
            "diameter D on its own masks; a daughter may start up to D from its mother. "
            "Divisions that come from the outlines are taken out: when the mother's "
            "outline had swallowed another cell within the 10 frames before, and when a "
            "daughter vanishes again within 2 frames. Tested at a max_link_distance of "
            "25; at 40 it found fewer true divisions than linking alone. The run's record "
            "(get_job: division_search) gives D, the limits and how many were taken out. "
            "Off: linking is exactly as without this option.",
        ),
        pixel_size_um: Optional[float] = Field(
            None,
            description="Optional: micrometres per pixel. Given, the page and the "
            "calibrated tables (get_table units='calibrated', the zip's calibrated/ "
            "folder) also show distances in um. Linking always works in pixels, so "
            "max_link_distance stays in pixels.",
        ),
        frame_interval_min: Optional[float] = Field(
            None,
            description="Optional: minutes between frames. Given, times are also "
            "shown in min and speeds per min.",
        ),
        remove_runs: Optional[List[str]] = Field(
            None,
            description="Storage keeps your 20 newest finished runs. If this run would "
            "push out a completed one that is not named here, the call is refused with "
            "its job_id, so you can download it first (get_results_zip); call again with "
            "that job_id in this list to let it go. No other completed run is removed.",
        ),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Segment every frame and link the cells. Returns {job_id, n_frames} at once;
        poll get_job until its state is completed, failed or cancelled. The dataset
        is used up: a second run needs a new create_dataset and add_frames. Divisions
        are detected, not checked: compare some with the images before you use their
        number."""
        import core

        uid = _caller(context)
        from pydantic.fields import FieldInfo

        # an unresolved Field(None) default (a caller without the app decorator) is None
        if isinstance(pixel_size_um, FieldInfo):
            pixel_size_um = None
        if isinstance(frame_interval_min, FieldInfo):
            frame_interval_min = None
        calibration = core.check_calibration(pixel_size_um, frame_interval_min)
        ds = self._own_dataset(dataset_id, uid)
        if not ds["frames"]:
            raise ValueError("The dataset has no frames.")
        self._check_whole(ds)
        if tracker not in ("lap", "simple_lap", "kalman"):
            raise ValueError("tracker must be lap, simple_lap or kalman")
        if not isinstance(division_search, bool):
            # Off unless a real True arrives: an unresolved Field(False) default
            # (a caller without the app decorator) is truthy, and so is "no".
            from pydantic.fields import FieldInfo

            if not isinstance(division_search, FieldInfo):
                raise ValueError("division_search must be true or false")
            division_search = False
        if division_search and (tracker != "lap" or not allow_splitting):
            raise ValueError(
                "division_search needs tracker 'lap' with allow_splitting on"
            )
        if remove_runs is None or isinstance(remove_runs, FieldInfo):
            remove_runs = []
        if not isinstance(remove_runs, (list, tuple)):
            raise ValueError("remove_runs must be a list of job ids")
        many = await self._runs_that_go(_ohash(uid), remove_runs)
        # The last await before the job is inserted: everything after it, from the
        # dataset look-up to self._jobs[job_id] = j, runs without yielding, so the
        # memory checks below still hold when the job is counted.
        spec = await self._resolve_model(model_runner, model_id)
        ds = self._own_dataset(dataset_id, uid)  # it may have changed meanwhile
        self._check_whole(ds)
        if not ds["frames"]:
            raise ValueError("The dataset has no frames.")
        shapes = {tuple(v.shape) for v in ds["frames"].values()}
        if len(shapes) != 1:
            raise ValueError(
                f"All frames must have the same size; got {sorted(shapes)}"
            )
        active = [j for j in self._jobs.values() if j["state"] in ("queued", "running")]
        if sum(1 for j in active if j["owner"] == uid) >= MAX_ACTIVE_PER_USER:
            raise RuntimeError(
                f"You already have {MAX_ACTIVE_PER_USER} runs in progress; wait for one "
                "to finish or cancel it."
            )
        if len(active) >= MAX_ACTIVE_TOTAL:
            raise RuntimeError(
                "Cell Tracker is busy with other users' runs right now; try again in a "
                "few minutes."
            )
        names = sorted(ds["frames"])
        images = [ds["frames"][n] for n in names]
        need = self._job_bytes(images)
        if need > MAX_JOB_BYTES:
            raise ValueError(
                f"This time-lapse needs {need / 2**20:.0f} MB with its results; one run "
                f"may use {MAX_JOB_BYTES / 2**20:.0f} MB. Split it into shorter parts."
            )
        # its images are already counted as an upload; the label stacks are new
        if not self._make_room(need - sum(im.nbytes for im in images)):
            raise RuntimeError(
                "Cell Tracker is holding too much data for other runs right now; try "
                "again in a few minutes."
            )
        job_id = "job-" + uuid.uuid4().hex[:12]
        j = {
            "job_id": job_id,
            "owner": uid,
            "owner_hash": _ohash(uid),
            "state": "queued",
            "phase": "queued",
            "error": None,
            "dataset": ds["name"],
            "model_id": model_id,
            "model_runner": model_runner,
            "model_spec": spec,
            "n_frames": len(names),
            "frames_segmented": 0,
            "frames_linked": 0,
            "submitted_at": time.time(),
            "params": {
                "tracker": tracker,
                "max_link_distance": float(max_link_distance),
                "max_frame_gap": int(max_frame_gap),
                "allow_splitting": bool(allow_splitting),
            },
            "frame_names": names,
            "mem_bytes": need,
            "_images": images,
            "_removes": many,
        }
        if division_search:  # only when on, so an off run's record is 1.3.0's
            j["params"]["division_search"] = True
        if calibration:  # only when given, so a run without one has 1.4.0's record
            j["calibration"] = calibration
        self._jobs[job_id] = j
        self._datasets.pop(dataset_id, None)  # the job now holds the frames
        self._job_tasks[job_id] = self._spawn(self._run(job_id, save_inputs=True))
        return {"job_id": job_id, "n_frames": len(names)}

    async def _runs_that_go(self, oh: str, agreed: List[str]) -> List[str]:
        """The stored runs a new run pushes out. A completed one goes only when the user
        has named it in ``agreed``; failed and cancelled ones hold no result and go without a question.
        """
        if self._store is None:
            return []
        try:
            _, many = await self._store.to_drop(
                oh, KEEP_JOBS_PER_USER, KEEP_DAYS * 86400
            )
        except Exception as e:  # nothing is removed then, and the run may start
            _log(f"could not read which runs go: {e}")
            return []
        lost = [m for m in many if m.get("state") == "completed"]
        ask = [m for m in lost if m["job_id"] not in agreed]
        if ask:
            # an error is cut at 500 characters: three runs with short names fit, the
            # others are named by the next refusal
            names = "; ".join(
                f"{m['job_id']} ({str(m.get('dataset'))[:30]}, {m.get('n_frames')} frames, "
                f"{time.strftime('%Y-%m-%d', time.gmtime(m.get('submitted_at') or 0))})"
                for m in ask[:3]
            )
            if len(ask) > 3:
                names += f" and {len(ask) - 3} more"
            raise ValueError(
                f"Storage keeps your {KEEP_JOBS_PER_USER} newest finished runs. This "
                f"run would remove: {names}. Download what you need with "
                "get_results_zip, then call start_tracking again with these ids added "
                "to remove_runs."
            )
        return [m["job_id"] for m in many]

    @bioengine.method(context=True)
    @_user_errors
    async def cancel_job(
        self,
        job_id: str = Field(..., description="A queued or running job."),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Stop a run. Its partial results are discarded."""
        uid = _caller(context)
        j = await self._own_job(job_id, uid)
        if j["state"] not in ("queued", "running"):
            return {"job_id": job_id, "state": j["state"]}
        task = self._job_tasks.get(job_id)
        if task is not None:
            task.cancel()
        j["state"], j["phase"], j["completed_at"] = (
            "cancelled",
            "cancelled",
            time.time(),
        )
        await self._save_meta(j)
        if self._store is not None:
            await self._store.clear_pending(job_id)
        return {"job_id": job_id, "state": "cancelled"}

    @bioengine.method(context=True)
    @_user_errors
    async def get_job(
        self,
        job_id: str = Field(..., description="From start_tracking."),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """State of a job and its progress. ``state`` is queued, running, completed,
        failed or cancelled; the last three are final. ``error`` gives the reason of
        a failure, ``phase`` the current step, and ``frames_segmented`` and
        ``frames_linked`` count towards ``n_frames``. A completed run can hold
        ``suggested_link_distance``: ``px``, a max_link_distance read from how far the
        cells moved and how large they are. Nothing uses it by itself. The results are
        fetched with the get_* methods, only when ``state`` is completed."""
        uid = _caller(context)
        j = await self._own_job(job_id, uid)
        out = _public(j)
        hb = float(j.get("heartbeat") or j.get("submitted_at") or 0)
        if (
            j["state"] in ("queued", "running")
            and job_id not in self._jobs
            and time.time() - hb > 2 * HEARTBEAT_S
        ):
            # No replica has refreshed it lately: the one that ran it went away.
            # Say so, instead of echoing the phase it was in at that moment.
            out["phase"] = (
                "interrupted by a restart; it resumes automatically within a few minutes"
            )
        return out

    @bioengine.method(context=True)
    @_user_errors
    async def list_jobs(
        self, context: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """The caller's own jobs: running ones and those kept in storage. Storage keeps
        the 20 newest finished runs for 14 days; `removed_by_next_run` marks a completed
        run that start_tracking would remove. While the storage cannot be reached, only
        the runs in memory are listed, each with a `note` that says so."""
        uid = _caller(context)
        oh = _ohash(uid)
        keys = ("job_id", "state", "dataset", "model_id", "n_frames", "submitted_at")
        jobs = {k: j for k, j in self._jobs.items() if j.get("owner_hash") == oh}
        if self._store is None:
            if not jobs:  # an empty list would read as "your runs are gone"
                raise RuntimeError(_NO_STORAGE)
            return [
                {k: j.get(k) for k in keys}
                | {"removed_by_next_run": False, "note": _NO_STORAGE}
                for j in jobs.values()
            ]
        metas = await self._store.list_metas(oh)
        for m in metas:
            jobs.setdefault(m["job_id"], m)
        _, many = await self._store.to_drop(
            oh, KEEP_JOBS_PER_USER, KEEP_DAYS * 86400, metas=metas
        )
        goes = {m["job_id"] for m in many if m.get("state") == "completed"}
        return [
            {k: j.get(k) for k in keys} | {"removed_by_next_run": jid in goes}
            for jid, j in jobs.items()
        ]

    def _held_bytes(self, uid: Optional[str]) -> int:
        """Bytes held for open uploads, decoded frames plus partial files: one
        user's, or everyone's when uid is None."""
        n = self._parts_bytes(uid)
        for d in self._datasets.values():
            if uid is not None and d["owner"] != uid:
                continue
            n += sum(v.nbytes for v in d["frames"].values())
        return n

    def _parts_bytes(self, uid: Optional[str] = None) -> int:
        """Bytes of files that are still arriving; these are in memory."""
        return sum(
            len(c)
            for d in self._datasets.values()
            if uid is None or d["owner"] == uid
            for p in d["parts"].values()
            for c in p["chunks"].values()
        )

    def _check_room(self, uid: str, name: str, extra: int) -> None:
        if self._held_bytes(uid) + extra > MAX_UPLOAD_BYTES_PER_USER:
            held = self._held_bytes(uid)
            raise ValueError(
                f"{name}: Cell Tracker takes {MAX_UPLOAD_BYTES_PER_USER // 2**20} MB of "
                "uncompressed frames from one user at a time. This upload would make it "
                f"{(held + extra) / 2**20:.0f} MB. Track a long time-lapse in shorter "
                "parts of consecutive frames (tracks do not continue from one part to the "
                "next), crop the frames, or start the run of another open upload first."
            )
        if not self._make_room(extra):
            raise ValueError(
                f"{name}: Cell Tracker is holding too much data for other uploads and "
                "runs right now. Try again in a few minutes."
            )

    # ---------------------------------------------------------------- memory
    @staticmethod
    def _job_bytes(images: List[Any]) -> int:
        """A job's arrays: its images plus two uint16 label stacks of the same size."""
        n = len(images)
        y, x = images[0].shape[-2:]
        return int(sum(im.nbytes for im in images) + 2 * n * y * x * 2)

    def _jobs_bytes(self) -> int:
        return sum(
            int(j.get("mem_bytes") or 0)
            for j in self._jobs.values()
            if "_images" in j or "_masks" in j
        )

    def _mem_total(self) -> int:
        return self._held_bytes(None) + self._jobs_bytes() + self._reserved

    def _droppable(self) -> List[str]:
        """Finished jobs cached in memory whose results are in storage, least
        recently used first: dropping one loses nothing."""
        ks = [
            k
            for k, j in self._jobs.items()
            if j["state"] in ("completed", "failed", "cancelled")
            and j.get("_stored")
            and ("_images" in j or "_masks" in j)
        ]
        return sorted(ks, key=lambda k: self._jobs[k].get("_used", 0))

    def _disk_left(self) -> int:
        """Bytes the disk itself can still take, less what running jobs will write."""
        import scratch

        coming = sum(
            int(j.get("mem_bytes") or 0) - sum(im.nbytes for im in j["_images"])
            for j in self._jobs.values()
            if j["state"] in ("queued", "running") and "_images" in j
        )
        free = scratch.free_bytes() - scratch.KEEP_FREE_BYTES
        return free - coming - self._reserved

    def _fits(self) -> int:
        """Bytes that fit now, by DISK_BUDGET and by the disk itself."""
        return min(DISK_BUDGET - self._mem_total(), self._disk_left())

    def _drop_forgotten(self) -> None:
        """Uploads that nobody started for hours give their room back."""
        now = time.time()
        for k, d in list(self._datasets.items()):
            if now - float(d.get("used") or now) > UPLOAD_IDLE_S:
                self._datasets.pop(k)

    def _room_left(self) -> int:
        """Bytes that could be made free now, counting droppable cached jobs."""
        self._drop_forgotten()
        cached = sum(
            int(self._jobs[k].get("mem_bytes") or 0) for k in self._droppable()
        )
        return self._fits() + cached

    def _make_room(self, extra: int) -> bool:
        """Drop cached finished jobs until `extra` more bytes fit."""
        self._drop_forgotten()
        for k in self._droppable():
            if extra <= self._fits():
                break
            self._jobs.pop(k, None)
        return extra <= self._fits()

    def _own_dataset(self, dataset_id: str, uid: str) -> Dict[str, Any]:
        """The caller's dataset. Another user's dataset reads exactly like a missing one."""
        ds = None
        if isinstance(dataset_id, str) and _DS_RE.match(dataset_id):
            ds = self._datasets.get(dataset_id)
        if ds is None or ds.get("owner") != uid:
            raise KeyError(
                f"Unknown dataset_id {dataset_id!r}: it was never created, already "
                f"started, left alone for {UPLOAD_IDLE_S // 3600} hours, or replaced by "
                f"newer uploads of yours (at most {MAX_DATASETS_PER_USER} open at once)."
            )
        ds["used"] = time.time()
        return ds

    async def _own_job(self, job_id: str, uid: str) -> Dict[str, Any]:
        """The caller's job, from memory or from storage. Another user's job reads
        exactly like a missing one: storage is looked up under the caller's own hash."""
        import store

        oh = _ohash(uid)
        if not isinstance(job_id, str) or not store.JOB_ID_RE.match(job_id):
            # Only ids exactly as start_tracking makes them: no path can be smuggled
            # into a storage key (e.g. "../<another user>/job-...").
            raise KeyError(f"Unknown job_id {str(job_id)[:40]!r}.")
        j = self._jobs.get(job_id)
        if j is not None and j.get("owner_hash") == oh:
            j["_used"] = time.time()
            return j
        m = None
        if self._store is not None and j is None:
            m = await self._store.get_meta(oh, job_id)
            if m is not None and (
                m.get("job_id") != job_id or m.get("owner_hash") != oh
            ):
                m = None
        if m is None and self._store is None:
            raise RuntimeError(_NO_STORAGE)
        if m is None:
            raise KeyError(
                f"Unknown job_id {job_id!r}. Finished runs are kept for {KEEP_DAYS} days."
            )
        m["owner"] = uid
        return m

    async def _done(self, job_id: str, uid: str) -> Dict[str, Any]:
        """A completed job with its arrays and tables, loaded from storage if needed."""
        j = await self._own_job(job_id, uid)
        if j["state"] != "completed":
            raise RuntimeError(f"Run {job_id} is {j['state']}, not completed.")
        if "_masks" in j:
            return j
        async with self._lock:
            if job_id in self._jobs and "_masks" in self._jobs[job_id]:
                return self._jobs[job_id]
            need = int(j.get("mem_bytes") or MAX_JOB_BYTES)
            if not self._make_room(need):
                raise RuntimeError(
                    "Cell Tracker is holding too much data for other runs right now; "
                    "try opening this run again in a few minutes."
                )
            self._reserved += need  # same step as the check: nothing else can take it
            try:
                oh = _ohash(uid)  # the CALLER's folder, never a hash read from storage
                r = await self._store.get_results(oh, job_id, _to_disk)
                images = await self._store.get_inputs(oh, job_id, _to_disk)
                t = r["tables"]
                j.update(
                    _images=images,
                    _masks=r["masks"],
                    _ctc=r["ctc"],
                    _cells=t["cells"],
                    _tracks=t["tracks"],
                    _segments=t["segments"],
                    _ctc_tracks=t["ctc_tracks"],
                    _res_track=t["res_track"],
                    _display=tuple(j["display"]),
                    _used=time.time(),
                    mem_bytes=self._job_bytes(images),
                )
                self._jobs[job_id] = j  # now counted through _jobs_bytes ...
            finally:
                self._reserved -= need  # ... so the reservation ends here
            self._trim_cache()
        return j

    def _trim_cache(self) -> None:
        """Drop the least recently used FINISHED jobs from memory (never a running one,
        never one that is not yet in storage)."""
        if self._store is None:  # memory only: keep each user's 3 newest finished runs
            by_user: Dict[str, List[str]] = {}
            for k, j in self._jobs.items():
                if j["state"] in ("completed", "failed", "cancelled"):
                    by_user.setdefault(j["owner_hash"], []).append(k)
            for ks in by_user.values():
                ks.sort(key=lambda k: self._jobs[k].get("completed_at") or 0)
                for k in ks[:-3]:
                    self._jobs.pop(k, None)
            return
        done = [
            k
            for k, j in self._jobs.items()
            if j["state"] in ("completed", "failed", "cancelled") and j.get("_stored")
        ]
        done.sort(key=lambda k: self._jobs[k].get("_used", 0))
        for k in done[: max(0, len(done) - MEM_CACHE_JOBS)]:
            self._jobs.pop(k, None)

    async def _remove_runs(self, j: Dict[str, Any]) -> None:
        """Remove the runs named when this one was started, and those past their time.
        Never one that finished in between: the user was not told about it."""
        oh = j["owner_hash"]
        old, _ = await self._store.to_drop(oh, KEEP_JOBS_PER_USER, KEEP_DAYS * 86400)
        gone = {m["job_id"] for m in old} | set(j.pop("_removes", None) or ())
        for job_id in sorted(gone):
            await self._store.delete_job(oh, job_id)
            self._jobs.pop(job_id, None)

    async def _save_meta(self, j: Dict[str, Any]) -> None:
        if self._store is None:
            return
        try:
            await self._store.put_meta(j["owner_hash"], _public(j, keep_owner=True))
        except Exception as e:
            _log(f"could not save the record of {j['job_id']}: {e}")

    async def _resolve_model(self, model_runner: str, model_id: str) -> Dict[str, Any]:
        """The spec for running ``model_id`` on ``model_runner``, or a one-line refusal.

        A service other than the default must be PUBLIC and unrestricted: the app
        calls it with its own credential, so a restricted service would let a user
        reach what they could not call themselves. Curated models keep their tested
        specs; any other model's spec is read from its RDF on that service."""
        import core

        if not isinstance(model_runner, str) or not _SVC_RE.match(model_runner):
            raise ValueError(
                f"model_runner must be a service id like 'bioimage-io/model-runner', "
                f"not {str(model_runner)[:60]!r}."
            )
        if not isinstance(model_id, str) or not _MODEL_RE.match(model_id):
            raise ValueError(
                f"model_id must be a BioImage Model Zoo id like 'passionate-bug', "
                f"not {str(model_id)[:60]!r}."
            )
        if model_runner != MODEL_RUNNER_ID:
            try:
                info = await asyncio.wait_for(
                    self._hypha.get_service_info(model_runner), 30
                )
            except Exception:
                raise ValueError(
                    f"Model Runner service {model_runner!r} was not found or is not "
                    "running."
                ) from None
            cfg = (info or {}).get("config") or {}
            if cfg.get("visibility") != "public" or cfg.get("authorized_workspaces"):
                raise ValueError(
                    f"Model Runner service {model_runner!r} is not public; Cell Tracker "
                    "only calls public Model Runner services."
                )
        if model_id in core.MODEL_SPECS and model_runner == MODEL_RUNNER_ID:
            return dict(core.MODEL_SPECS[model_id], name=model_id)
        try:
            mr = await self._svc(model_runner)
        except Exception:
            raise ValueError(
                f"Model Runner service {model_runner!r} was not found or is not running."
            ) from None
        missing = [
            m
            for m in ("infer", "get_infer_status", "get_model_rdf")
            if not hasattr(mr, m)
        ]
        if missing:
            raise ValueError(
                f"{model_runner!r} is not a Model Runner service (it has no "
                f"{', '.join(missing)})."
            )
        if model_id in core.MODEL_SPECS:
            return dict(core.MODEL_SPECS[model_id], name=model_id)
        try:
            rdf = await asyncio.wait_for(mr.get_model_rdf(model_id=model_id), 60)
        except Exception as e:
            msg = (
                str(e).strip().splitlines()[-1][:200]
                if str(e).strip()
                else type(e).__name__
            )
            raise ValueError(
                f"Model {model_id!r} could not be read from {model_runner!r}: {msg}"
            ) from None
        if not isinstance(rdf, dict):
            raise ValueError(f"Model {model_id!r}: {model_runner!r} returned no RDF.")
        return dict(core.spec_from_rdf(model_id, rdf), name=model_id)

    async def _gray_way(self, mr, model_id: str, spec) -> Any:
        """The spec with "gray": how the frames of this run are put into the channels.
        Decided before the first frame and kept in the run's record. A run resumed after
        a restart decides again and segments every frame anew, so a film is never fed
        in two ways. "copies" when the description cannot be read:
        that works with every version of the package."""
        import core

        if model_id not in core.ONE_CHANNEL_IF_REPAIRED:
            return spec
        way = "copies"
        try:
            rdf = await asyncio.wait_for(mr.get_model_rdf(model_id=model_id), 60)
            if core.clips_after_scaling(rdf):
                way = "first"
        except Exception as e:
            _log(f"{model_id}: description not read ({type(e).__name__}); copies")
        return dict(spec or core.MODEL_SPECS[model_id], name=model_id, gray=way)

    async def _segment_frame(
        self, mr, model_id: str, image, spec=None, runner: Optional[str] = None
    ) -> Any:
        import core

        last, attempt, away_since = None, 0, None
        rid = runner or MODEL_RUNNER_ID
        while attempt < 3:
            mr = self._runners.get(rid, mr)  # a newer one, after an outage
            try:
                return await core.segment_frame(
                    mr,
                    model_id,
                    image,
                    spec=spec,
                    allowed_host=_SERVER_HOST,
                    runner=runner if runner and runner != MODEL_RUNNER_ID else None,
                )
            except core.ResultRefused:
                raise  # a refused result (host, redirect, inline, size) is not transient
            except Exception as e:  # transient transport/queue failures: retry
                last = e
                _log(f"segment attempt failed: {type(e).__name__}: {str(e)[:300]}")
            if core.connection_lost(last):
                # The server or the Model Runner is being restarted. A film of hours
                # must not end with it: wait, and ask for the service anew.
                away_since = away_since or time.time()
                if time.time() - away_since > OUTAGE_S:
                    break
                await asyncio.sleep(15)
                try:
                    async with self._svc_lock:
                        if self._runners.get(rid, mr) is mr:  # not renewed meanwhile
                            self._runners[rid] = await self._svc(rid)
                except Exception as e:
                    _log(f"Model Runner is still away: {type(e).__name__}")
                continue
            away_since, attempt = None, attempt + 1
            await asyncio.sleep(5 * attempt)
        if away_since:
            raise RuntimeError(
                f"Model Runner could not be reached for {OUTAGE_S // 60} minutes. "
                f"Start the run again. (Last: {type(last).__name__}: {str(last)[:200]})"
            )
        raise RuntimeError(
            f"Model Runner failed 3 times: {type(last).__name__}: {last}"
        )

    async def _heartbeat(self, j: Dict[str, Any], stop: asyncio.Event) -> None:
        # Stopped by the event, never cancelled: a cancel cannot stop a storage
        # write already running in its thread, which could then land AFTER the
        # final record and leave a finished job looking unfinished.
        while j["state"] in ("queued", "running") and not stop.is_set():
            j["heartbeat"] = time.time()
            await self._save_meta(j)
            try:
                await asyncio.wait_for(stop.wait(), HEARTBEAT_S)
            except asyncio.TimeoutError:
                pass

    async def _resume_loop(self) -> None:
        """Pick up runs that no replica is working on (after a restart or a redeploy):
        their record has not been refreshed for STALE_S seconds."""
        await asyncio.sleep(10)
        while True:
            try:
                await self._retire()
                if self._store is not None or await self._open_store():
                    await self._store_held_jobs()
                    await self._resume_stale()
            except Exception as e:
                _log(f"resume scan failed: {e}")
            await asyncio.sleep(60)

    async def _resume_stale(self) -> None:
        import scratch

        now = time.time()
        for p in await self._store.list_pending():
            job_id, oh = p.get("job_id"), p.get("owner_hash")
            if not job_id or not oh or job_id in self._jobs:
                continue
            m = await self._store.get_meta(oh, job_id)
            if m is not None and (
                m.get("job_id") != job_id or m.get("owner_hash") != oh
            ):
                m = None
            if m is None or m.get("state") not in ("queued", "running"):
                await self._store.clear_pending(job_id)
                continue
            if now - float(m.get("heartbeat") or m.get("submitted_at") or 0) < STALE_S:
                continue
            active = [
                j for j in self._jobs.values() if j["state"] in ("queued", "running")
            ]
            if len(active) >= MAX_ACTIVE_TOTAL:
                return
            need = int(m.get("mem_bytes") or MAX_JOB_BYTES)
            if not self._make_room(need):
                return  # no room now; the next scan tries again
            self._reserved += need  # same step as the check: nothing else can take it
            try:
                m["heartbeat"] = now  # claim it before the slow input download
                await self._store.put_meta(oh, m)
                try:
                    images = await self._store.get_inputs(oh, job_id, _to_disk)
                except scratch.ScratchFull as e:  # a shortage passes: stays pending
                    _log(f"{job_id} waits for room on the disk: {e}")
                    return
                except Exception as e:
                    m.update(
                        state="failed",
                        error=f"Could not reload the uploaded frames: {e}",
                    )
                    await self._store.put_meta(oh, m)
                    await self._store.clear_pending(job_id)
                    continue
                m.update(
                    _images=images,
                    _stored_inputs=True,
                    state="queued",
                    phase="resumed after a restart",
                    frames_segmented=0,
                    frames_linked=0,
                    resumed=int(m.get("resumed") or 0) + 1,
                    mem_bytes=self._job_bytes(images),
                )
                self._jobs[job_id] = m  # now counted through _jobs_bytes ...
            finally:
                self._reserved -= need  # ... so the reservation ends here
            _log(f"resuming {job_id} (resume #{m['resumed']})")
            self._job_tasks[job_id] = self._spawn(self._run(job_id, save_inputs=False))

    async def _run(self, job_id: str, save_inputs: bool) -> None:
        import numpy as np

        j = self._jobs[job_id]
        hb = None
        hb_stop = asyncio.Event()
        try:
            if self._store is not None:
                j["phase"] = "saving the frames"
                try:
                    if save_inputs:
                        await self._store.put_inputs(
                            j["owner_hash"], job_id, j["_images"]
                        )
                        j["_stored_inputs"] = True
                    j["heartbeat"] = time.time()
                    await self._save_meta(j)  # the record exists before the mark
                    await self._store.mark_pending(j["owner_hash"], job_id)
                    await self._remove_runs(j)
                    hb = self._spawn(self._heartbeat(j, hb_stop))
                except Exception as e:  # run anyway; only a restart could lose it
                    _log(f"could not store the frames of {job_id}: {e}")
            j["state"], j["phase"] = "running", "segmenting"
            j["started_at"] = time.time()
            imgs = j["_images"]
            n = len(imgs)
            runner = j.get("model_runner") or MODEL_RUNNER_ID
            mr = self._runners[runner] = await self._svc(runner)
            spec = j.get("model_spec")  # absent on runs from before 1.3.0: curated
            if spec and spec.get("derived") and "output_axes" not in spec:
                # stored by a version before 1.5.1, resumed by this one
                spec = await self._resolve_model(runner, j["model_id"])
                j["model_spec"] = spec
            spec = j["model_spec"] = await self._gray_way(mr, j["model_id"], spec)
            masks: List[Optional[Any]] = [None] * n
            sem = asyncio.Semaphore(SEG_CONCURRENCY)

            async def one(i):
                async with sem:
                    masks[i] = _to_disk(
                        await self._segment_frame(
                            mr, j["model_id"], imgs[i], spec, runner
                        )
                    )
                    j["frames_segmented"] += 1

            frames = [asyncio.ensure_future(one(i)) for i in range(n)]
            try:
                await asyncio.gather(*frames)
            finally:
                # gather leaves the other frames running when one fails; a failed run
                # must stop calling the Model Runner
                for f in frames:
                    f.cancel()
                await asyncio.gather(*frames, return_exceptions=True)

            # ---- link the cells over time (TrackMate's LAP / Kalman trackers),
            # in this replica: a worker thread, so the event loop stays free
            j["phase"] = "linking"
            p = j["params"]
            session_kw = dict(
                tracker=p["tracker"],
                max_link_distance=p["max_link_distance"],
                max_frame_gap=p["max_frame_gap"],
                allow_splitting=p["allow_splitting"],
            )
            div = None
            if p.get("division_search"):
                import core

                div = core.division_limits(masks)
                session_kw["splitting_max_distance"] = div["division_radius_px"]
            loop = asyncio.get_running_loop()
            async with self._link_lock:  # one run links at a time (memory, above)
                tables = await loop.run_in_executor(
                    None, _link_tables, masks, imgs, session_kw, j
                )

            if div is not None:
                import core

                found = int(
                    sum(int(t.get("NUMBER_SPLITS", 0) or 0) for t in tables["tracks"])
                )
                kept, cut = await loop.run_in_executor(
                    None, core.filter_divisions, tables["spots"], tables["edges"], masks
                )
                if cut:
                    tables = core.reassemble(tables["spots"], kept)
                div.update(
                    divisions_found=found,
                    divisions_cut=len(cut),
                    division_factor=core.DIVISION_RADIUS_PER_DIAMETER,
                    swallow_frames=core.SWALLOW_FRAMES,
                    min_daughter_frames=core.MIN_DAUGHTER_FRAMES,
                )
                j["division_search"] = div
            j["phase"] = "measuring"
            await loop.run_in_executor(None, self._finish, j, masks, tables)
            if self._store is not None:
                j["phase"] = "saving the results"
                try:
                    if not j.get("_stored_inputs"):  # storage was away at the start
                        await self._store.put_inputs(
                            j["owner_hash"], job_id, j["_images"]
                        )
                        j["_stored_inputs"] = True
                    await self._put_results(j)
                    j["_stored"] = True
                except (
                    Exception
                ) as e:  # keep the result in memory rather than fail the run
                    _log(f"could not store the results of {job_id}: {e}")
                    j["storage_error"] = f"{type(e).__name__}: {e}"[:300]
            j["state"], j["phase"] = "completed", "done"
            j["completed_at"] = time.time()
            j["_used"] = time.time()
            _log(f"{job_id} completed: {j['summary']}")
        except asyncio.CancelledError:
            j["state"], j["phase"] = "cancelled", "cancelled"
            j["completed_at"] = time.time()
        except Exception as e:
            import traceback

            _log(traceback.format_exc())
            j["error"] = _user_error(e)
            j["state"], j["phase"] = "failed", "failed"
            j["completed_at"] = time.time()
        finally:
            if hb is not None:
                hb_stop.set()
                try:
                    await hb  # its last write lands before the final one below
                except Exception as e:
                    _log(f"heartbeat of {job_id} ended with {e}")
            self._job_tasks.pop(job_id, None)
            if j["state"] in ("failed", "cancelled"):  # no result: free its frames
                j.pop("_images", None)
            if j["state"] in ("completed", "failed", "cancelled"):
                await self._save_meta(j)
                if self._store is not None:
                    try:
                        await self._store.clear_pending(job_id)
                    except Exception as e:
                        _log(f"could not clear the pending mark of {job_id}: {e}")
                    if j["state"] != "completed":
                        j["_stored"] = True
                self._trim_cache()

    def _finish(self, j, masks, tables) -> None:
        import numpy as np
        import core

        spots = tables["spots"]
        seg_of = {
            (int(s["FRAME"]), int(s["LABEL_ID"])): (
                int(s["TRACK_ID"]) if s.get("TRACK_ID") is not None else 0,
                int(s.get("SEGMENT_ID") or 0),
            )
            for s in spots
        }
        segments = tables["segments"]
        seg_parent = {
            int(s["SEGMENT_ID"]): int(s.get("PARENT_SEGMENT_ID") or 0) for s in segments
        }
        ctc, res_track, ctc_label = core.ctc_export(
            masks, {k: v[1] for k, v in seg_of.items()}, seg_parent, _to_disk
        )
        allseg = []
        for line in res_track.splitlines():
            L, B, E, P = map(int, line.split())
            allseg.append(
                {"CTC_LABEL": L, "START_FRAME": B, "END_FRAME": E, "PARENT": P}
            )
        # per-cell measurements
        cells = []
        imgs = j["_images"]
        for t, m in enumerate(masks):
            for r in core.measure_frame(m, imgs[t], t):
                tr, sg = seg_of.get((t, r["label"]), (0, 0))
                r = {
                    "frame": t,
                    "label": r["label"],
                    "track_id": tr,
                    "segment_id": sg,
                    "ctc_label": ctc_label.get((t, r["label"]), 0),
                    **{k: v for k, v in r.items() if k not in ("frame", "label")},
                }
                cells.append(r)
        tracks = tables["tracks"]
        branches = [
            {
                "id": s["CTC_LABEL"],
                "start": s["START_FRAME"],
                "end": s["END_FRAME"],
                "parent": s["PARENT"],
            }
            for s in allseg
        ]
        stats = core.dataset_stats(cells, tracks, len(masks), branches)
        hint = core.suggest_link_distance(cells)
        if hint:  # a hint for the next run; it changes nothing in this one
            j["suggested_link_distance"] = hint
        # intensity display range from the whole stack
        allpix = np.concatenate([np.asarray(im).ravel()[::97] for im in imgs])
        lo, hi = np.percentile(allpix, [0.5, 99.99])
        j["_masks"] = masks
        j["_ctc"] = ctc
        j["_cells"] = cells
        j["_tracks"] = tracks
        j["_segments"] = [_plain(x) for x in segments]
        j["_ctc_tracks"] = allseg
        j["_res_track"] = res_track
        j["_display"] = (float(lo), float(hi))
        j["display"] = [float(lo), float(hi)]
        j["shape"] = list(masks[0].shape)
        j["stats"] = stats
        j["seg_parent"] = {str(k): v for k, v in seg_parent.items()}
        j["summary"] = {
            "n_cells_total": stats["n_cells_total"],
            "n_tracks": stats["n_tracks"],
            "n_divisions": stats["n_divisions"],
            "n_frames": stats["n_frames"],
        }

    # ------------------------------------------------------------------ results
    @bioengine.method(context=True)
    @_user_errors
    async def get_cells(
        self,
        job_id: str = Field(..., description="A completed job."),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Every cell in every frame, column-oriented: {columns: [...], data: {col: [...]}}."""
        uid = _caller(context)
        j = await self._done(job_id, uid)
        rows = j["_cells"]
        cols = list(rows[0].keys()) if rows else []
        return {"columns": cols, "data": {c: [r.get(c) for r in rows] for c in cols}}

    @bioengine.method(context=True)
    @_user_errors
    async def get_tracks_table(
        self,
        job_id: str = Field(..., description="A completed job."),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """TrackMate track features (one row per track) and the CTC segments."""
        uid = _caller(context)
        j = await self._done(job_id, uid)
        return {
            "tracks": [_plain(r) for r in j["_tracks"]],
            "segments": [_plain(r) for r in j["_segments"]],
        }

    @bioengine.method(context=True)
    @_user_errors
    async def get_frame(
        self,
        job_id: str = Field(..., description="A completed job."),
        frame: int = Field(0, description="Frame index."),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """One frame for display: the image as an 8-bit PNG and the label mask packed into an RGB PNG
        (label = R*65536 + G*256 + B). Map labels to tracks with get_cells."""
        uid = _caller(context)
        j = await self._done(job_id, uid)
        t = int(frame)
        if not 0 <= t < j["n_frames"]:
            raise IndexError(f"frame {t} out of range 0..{j['n_frames'] - 1}")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, _frame_pngs, j["_images"][t], j["_masks"][t], j["_display"]
        )

    @bioengine.method(context=True)
    @_user_errors
    async def get_ctc_mask(
        self,
        job_id: str = Field(..., description="A completed job."),
        frame: int = Field(0, description="Frame index."),
        context: Optional[Dict[str, Any]] = None,
    ) -> bytes:
        """Cell Tracking Challenge result mask for one frame (uint16 TIFF bytes, label = track segment id)."""
        uid = _caller(context)
        import tifffile

        j = await self._done(job_id, uid)
        buf = io.BytesIO()
        tifffile.imwrite(
            buf, j["_ctc"][int(frame)].astype("uint16"), compression="zlib"
        )
        return buf.getvalue()

    @bioengine.method(context=True)
    @_user_errors
    async def get_text_results(
        self,
        job_id: str = Field(..., description="A completed job."),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """All four result tables as text in one dict: res_track.txt, tracks.csv,
        cells.csv and segments.csv, in pixels and frames. get_table returns one of
        them, also in um and minutes; get_results_zip adds the masks."""
        uid = _caller(context)
        import core

        j = await self._done(job_id, uid)
        return {
            "res_track.txt": j["_res_track"],
            "tracks.csv": core.to_csv([_plain(r) for r in j["_tracks"]]),
            "cells.csv": core.to_csv(j["_cells"]),
            "segments.csv": core.to_csv([_plain(r) for r in j["_segments"]]),
        }

    @bioengine.method(context=True)
    @_user_errors
    async def get_table(
        self,
        job_id: str = Field(..., description="A completed job."),
        name: str = Field(
            "tracks.csv",
            description="tracks.csv, cells.csv, segments.csv or res_track.txt.",
        ),
        units: str = Field(
            "px",
            description="'px' (pixels and frames, always available) or 'calibrated' "
            "(tracks.csv and cells.csv in the run's pixel_size_um / "
            "frame_interval_min; converted columns carry their unit in the name).",
        ),
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """One result table as text (the page downloads only the table asked for)."""
        uid = _caller(context)
        import core

        j = await self._done(job_id, uid)
        if not isinstance(units, str):  # an unresolved Field default
            units = "px"
        if units not in ("px", "calibrated"):
            raise ValueError("units must be 'px' or 'calibrated'")
        if units == "calibrated":
            cal = j.get("calibration")
            if not cal:
                raise ValueError(
                    "This run has no calibration; start it with pixel_size_um "
                    "or frame_interval_min to get calibrated tables."
                )
            if name == "tracks.csv":
                return core.to_csv(
                    core.calibrate_rows(
                        [_plain(r) for r in j["_tracks"]], "tracks", cal
                    )
                )
            if name == "cells.csv":
                return core.to_csv(core.calibrate_rows(j["_cells"], "cells", cal))
            raise ValueError("calibrated units exist for tracks.csv and cells.csv only")
        if name == "tracks.csv":
            return core.to_csv([_plain(r) for r in j["_tracks"]])
        if name == "cells.csv":
            return core.to_csv(j["_cells"])
        if name == "segments.csv":
            return core.to_csv([_plain(r) for r in j["_segments"]])
        if name == "res_track.txt":
            return j["_res_track"]
        raise ValueError(
            "name must be tracks.csv, cells.csv, segments.csv or res_track.txt"
        )

    @bioengine.method(context=True)
    @_user_errors
    async def get_results_zip(
        self,
        job_id: str = Field(..., description="A completed job."),
        context: Optional[Dict[str, Any]] = None,
    ) -> bytes:
        """Everything in one zip (bytes): CTC folder (maskNNN.tif + res_track.txt),
        tracks.csv, cells.csv. Use this to save a finished run."""
        uid = _caller(context)
        j = await self._done(job_id, uid)
        loop = asyncio.get_running_loop()
        async with self._zip_lock:  # the memory budget counts ONE zip being built
            return await loop.run_in_executor(None, _zip_results, j)


# ---------------------------------------------------------------------- helpers
_DS_RE = re.compile(r"^ds-[0-9a-f]{12}$")
# "<workspace>/<service>" or "<workspace>/<client>:<service>"
_SVC_RE = re.compile(
    r"^[a-z0-9][a-z0-9-]*/(?:[A-Za-z0-9_-]+:)?[A-Za-z0-9][A-Za-z0-9_.-]*$"
)
# a zoo id, bare ("affable-shark") or with its collection ("bioimage-io/affable-shark")
_MODEL_RE = re.compile(r"^(?:[a-z0-9][a-z0-9-]*/)?[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_HIDDEN = ("owner", "owner_hash", "frame_names", "heartbeat")


def _link_tables(masks, imgs, session_kw, j=None) -> Dict[str, List[Dict[str, Any]]]:
    """Link the label masks over time and return the tracker's tables.

    Spots, edges, tracks and segments in pixels and frames, exactly as the
    separate tracker app returned them up to 1.4.0: the same TrackerParams,
    one add_frame per frame, then the global solve. The tables go through a
    JSON round trip, which is what the large tables did on their way back
    from that app, so every value has the type it had then.
    """
    import numpy as np
    import export
    from tracking import TrackerParams, TrackingSession

    params = TrackerParams(
        tracker=session_kw["tracker"],
        max_link_distance=session_kw["max_link_distance"],
        max_frame_gap=session_kw["max_frame_gap"],
        gap_closing_max_distance=None,
        allow_splitting=session_kw["allow_splitting"],
        splitting_max_distance=session_kw.get("splitting_max_distance"),
        allow_merging=False,
        merging_max_distance=None,
        kalman_initial_search_radius=None,
    )
    sess = TrackingSession(params)
    for t in range(len(masks)):
        sess.add_frame(
            np.squeeze(masks[t].astype(np.uint16)),
            t,
            np.squeeze(np.asarray(imgs[t])),
        )
        if j is not None:
            j["frames_linked"] = t + 1
    if j is not None:
        j["phase"] = "solving tracks"
    tabs = export.tables(sess, 1.0, 1.0)
    tabs = json.loads(json.dumps(tabs))
    return {
        k: [_plain(r) for r in _records(tabs.get(k))]
        for k in ("tracks", "segments", "spots", "edges")
    }


def _records(v) -> List[Dict[str, Any]]:
    import core

    return core._as_records(v) if v else []


def _ohash(uid: str) -> str:
    import store

    return store.owner_hash(uid)


def _public(j: Dict[str, Any], keep_owner: bool = False) -> Dict[str, Any]:
    """The job record without arrays; for storage (keep_owner) or for the caller.
    The raw user id is never written to storage, only its hash."""
    out = {}
    for k, v in j.items():
        if k.startswith("_") or k == "owner":
            continue
        if not keep_owner and k in _HIDDEN:
            continue
        out[k] = v
    return out


def _user_error(e: BaseException) -> str:
    import core

    return core.user_error(e)


def _plain(r: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in dict(r).items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[str(k)] = v
        else:
            try:
                out[str(k)] = float(v)
            except Exception:
                out[str(k)] = str(v)
    return out


def _fetch_npy(url: str):
    import numpy as np
    import urllib.request

    with urllib.request.urlopen(url, timeout=300) as fh:
        return np.load(io.BytesIO(fh.read()), allow_pickle=False)


def _frame_pngs(image, mask, display) -> Dict[str, Any]:
    import numpy as np
    from PIL import Image

    lo, hi = display
    img = np.clip((np.asarray(image, dtype=np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
    g = (img * 255).astype(np.uint8)
    b1 = io.BytesIO()
    Image.fromarray(g, mode="L").save(b1, format="PNG")
    m = np.asarray(mask).astype(np.uint32)
    rgb = np.stack([(m >> 16) & 255, (m >> 8) & 255, m & 255], -1).astype(np.uint8)
    b2 = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(b2, format="PNG")
    return {
        "image_png": base64.b64encode(b1.getvalue()).decode(),
        "labels_png": base64.b64encode(b2.getvalue()).decode(),
        "shape": [int(s) for s in m.shape],
    }


def _zip_results(j) -> bytes:
    import zipfile
    import tifffile
    import core

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for t, m in enumerate(j["_ctc"]):
            b = io.BytesIO()
            tifffile.imwrite(b, m.astype("uint16"))
            z.writestr(f"ctc/mask{t:03d}.tif", b.getvalue())
        z.writestr("ctc/res_track.txt", j["_res_track"])
        z.writestr("tracks.csv", core.to_csv([_plain(r) for r in j["_tracks"]]))
        z.writestr("cells.csv", core.to_csv(j["_cells"]))
        z.writestr("segments.csv", core.to_csv([_plain(r) for r in j["_segments"]]))
        cal = j.get("calibration")
        if cal:  # the pixel tables above are unchanged; these are extra
            z.writestr(
                "calibrated/tracks.csv",
                core.to_csv(
                    core.calibrate_rows(
                        [_plain(r) for r in j["_tracks"]], "tracks", cal
                    )
                ),
            )
            z.writestr(
                "calibrated/cells.csv",
                core.to_csv(core.calibrate_rows(j["_cells"], "cells", cal)),
            )
        z.writestr(
            "run.json",
            json.dumps(
                {
                    "model_id": j["model_id"],
                    "params": j["params"],
                    "frames": j["frame_names"],
                    "stats": j["stats"],
                    # D, both limits and the found/cut counts of an "on" run
                    **(
                        {"division_search": j["division_search"]}
                        if j.get("division_search")
                        else {}
                    ),
                    **({"calibration": cal} if cal else {}),
                },
                indent=1,
            ),
        )
    return buf.getvalue()
