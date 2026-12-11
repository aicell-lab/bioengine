"""Cell Tracker — BioEngine app.

Segments every frame of a 2D time-lapse with a BioImage Model Zoo model run by
Model Runner (bioimage-io/model-runner), links the cells over time
with the TrackMate-compatible tracker (bioimage-io/trackmate-tracker), and
serves dataset statistics, per-cell measurements and per-frame views to its
web page. The pure logic lives in core.py.
"""

import asyncio
import base64
import io
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import bioengine
from pydantic import Field

SERVER_URL = "https://hypha.aicell.io"
MODEL_RUNNER_ID = "bioimage-io/model-runner"
TRACKER_ID = "bioimage-io/trackmate-tracker"
MAX_JOBS = 3  # finished jobs kept in memory (oldest evicted)
SEG_CONCURRENCY = 2  # frames in flight at Model Runner


def _read_pip(name: str) -> List[str]:
    text = (Path(__file__).parent / name).read_text()
    return [
        l.strip()
        for l in text.splitlines()
        if l.strip() and not l.lstrip().startswith("#")
    ]


def _log(*a):
    print("[cell-tracker]", *a, file=sys.stderr, flush=True)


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
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._tasks: set = set()
        here = Path(__file__).parent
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

    async def _svc(self, sid: str):
        try:
            return await self._hypha.get_service(sid)
        except Exception:
            from hypha_rpc import connect_to_server

            _log("reconnecting to Hypha")
            self._hypha = await connect_to_server(
                {"server_url": SERVER_URL, "token": self._token}
            )
            return await self._hypha.get_service(sid)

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
    async def ping(self, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Service status."""
        _caller(context)
        return {
            "status": "ok",
            "uptime": time.time() - self.start_time,
            "model_runner": MODEL_RUNNER_ID,
            "tracker": TRACKER_ID,
        }

    @bioengine.method(context=True)
    async def list_models(
        self, context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Segmentation models this app can run, the default, and the screening result."""
        _caller(context)
        import core

        rec = (self._screen or {}).get("winner") or core.DEFAULT_MODEL
        return {
            "models": [
                {"model_id": k, "label": v["label"], "kind": v["kind"]}
                for k, v in core.MODEL_SPECS.items()
            ],
            "default": core.DEFAULT_MODEL,
            "recommended": rec,
            "screening": self._screen,
        }

    # ------------------------------------------------------------------ data
    @bioengine.method(context=True)
    async def create_dataset(
        self,
        name: str = Field("time-lapse", description="A name for the dataset."),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Open an empty dataset; then send frames with add_frames."""
        uid = _caller(context)
        did = "ds-" + uuid.uuid4().hex[:12]
        self._datasets[did] = {
            "name": str(name),
            "frames": {},
            "created": time.time(),
            "owner": uid,
        }
        # keep memory bounded: drop datasets older than the newest 4
        for k in sorted(self._datasets, key=lambda k: self._datasets[k]["created"])[
            :-3
        ]:
            self._datasets.pop(k, None)
        return {"dataset_id": did}

    @bioengine.method(context=True)
    async def add_frames(
        self,
        dataset_id: str = Field(..., description="From create_dataset."),
        files: List[Dict[str, Any]] = Field(
            ...,
            description="[{name, data}] — data is the raw bytes of a TIFF/PNG/NPY frame, or a (T,Y,X) TIFF stack.",
        ),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Add frames (files are ordered by name when tracking starts)."""
        uid = _caller(context)
        import numpy as np
        import core

        ds = self._own_dataset(dataset_id, uid)
        added = []
        for f in files:
            name = str(f["name"])
            arr = core.read_image_bytes(bytes(f["data"]))
            arr = np.squeeze(arr)
            if arr.ndim == 3 and arr.shape[-1] in (3, 4) and arr.shape[0] > 4:
                arr = arr[..., :3].mean(-1)  # RGB -> gray
            if arr.ndim == 2:
                ds["frames"][name] = arr
                added.append(name)
            elif arr.ndim == 3:
                for i in range(arr.shape[0]):
                    ds["frames"][f"{name}#{i:05d}"] = arr[i]
                    added.append(f"{name}#{i:05d}")
            else:
                raise ValueError(
                    f"{name}: expected a 2D frame or a (T,Y,X) stack, got {arr.shape}"
                )
        shapes = {tuple(v.shape) for v in ds["frames"].values()}
        return {
            "n_frames": len(ds["frames"]),
            "added": len(added),
            "shapes": [list(s) for s in shapes],
        }

    # ------------------------------------------------------------------ jobs
    @bioengine.method(context=True)
    async def start_tracking(
        self,
        dataset_id: str = Field(..., description="From create_dataset."),
        model_id: str = Field(
            "passionate-bug", description="Segmentation model (see list_models)."
        ),
        tracker: str = Field("lap", description="'lap', 'simple_lap' or 'kalman'."),
        max_link_distance: float = Field(
            25.0, description="Largest frame-to-frame displacement, pixels."
        ),
        max_frame_gap: int = Field(
            2, description="TrackMate Max frame gap (2 bridges one missed frame)."
        ),
        allow_splitting: bool = Field(True, description="Detect divisions (LAP only)."),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Segment every frame and link the cells. Returns a job id; poll get_job."""
        uid = _caller(context)
        import core

        ds = self._own_dataset(dataset_id, uid)
        if not ds["frames"]:
            raise ValueError("The dataset has no frames.")
        if model_id not in core.MODEL_SPECS:
            raise ValueError(
                f"Unsupported model {model_id!r}; choose one of {list(core.MODEL_SPECS)}"
            )
        if tracker not in ("lap", "simple_lap", "kalman"):
            raise ValueError("tracker must be lap, simple_lap or kalman")
        shapes = {tuple(v.shape) for v in ds["frames"].values()}
        if len(shapes) != 1:
            raise ValueError(
                f"All frames must have the same size; got {sorted(shapes)}"
            )
        names = sorted(ds["frames"])
        job_id = "job-" + uuid.uuid4().hex[:12]
        self._jobs[job_id] = {
            "job_id": job_id,
            "owner": uid,
            "state": "queued",
            "phase": "queued",
            "error": None,
            "dataset": ds["name"],
            "model_id": model_id,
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
            "_images": [ds["frames"][n] for n in names],
        }
        done = [
            k for k, j in self._jobs.items() if j["state"] in ("completed", "failed")
        ]
        for k in sorted(done, key=lambda k: self._jobs[k]["submitted_at"])[:-MAX_JOBS]:
            self._jobs.pop(k, None)
        task = asyncio.create_task(self._run(job_id))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return {"job_id": job_id, "n_frames": len(names)}

    @bioengine.method(context=True)
    async def get_job(
        self,
        job_id: str = Field(..., description="From start_tracking."),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """State of a job (queued / running / completed / failed) and its progress."""
        uid = _caller(context)
        j = self._own_job(job_id, uid)
        out = {
            k: v
            for k, v in j.items()
            if not k.startswith("_") and k not in ("frame_names", "owner")
        }
        return out

    @bioengine.method(context=True)
    async def list_jobs(
        self, context: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """The caller's own jobs held by this replica."""
        uid = _caller(context)
        return [
            {
                k: j[k]
                for k in (
                    "job_id",
                    "state",
                    "dataset",
                    "model_id",
                    "n_frames",
                    "submitted_at",
                )
            }
            for j in self._jobs.values()
            if j.get("owner") == uid
        ]

    def _own_dataset(self, dataset_id: str, uid: str) -> Dict[str, Any]:
        """The caller's dataset. Another user's dataset reads exactly like a missing one."""
        ds = self._datasets.get(dataset_id)
        if ds is None or ds.get("owner") != uid:
            raise KeyError(f"Unknown dataset_id {dataset_id!r}; create one first.")
        return ds

    def _own_job(self, job_id: str, uid: str) -> Dict[str, Any]:
        """The caller's job. Another user's job reads exactly like a missing one."""
        j = self._jobs.get(job_id)
        if j is None or j.get("owner") != uid:
            raise KeyError(
                f"Unknown job_id {job_id!r} (jobs live in memory; it may have been evicted)."
            )
        return j

    def _done(self, job_id: str, uid: str) -> Dict[str, Any]:
        j = self._own_job(job_id, uid)
        if j["state"] != "completed":
            raise RuntimeError(f"Job {job_id} is {j['state']}, not completed.")
        return j

    async def _segment_frame(self, mr, model_id: str, image) -> Any:
        import core

        last = None
        for attempt in range(3):
            try:
                return await core.segment_frame(mr, model_id, image)
            except Exception as e:  # transient transport/queue failures: retry
                last = e
                _log(
                    f"segment attempt {attempt + 1} failed: {type(e).__name__}: {str(e)[:300]}"
                )
                await asyncio.sleep(5 * (attempt + 1))
        raise RuntimeError(
            f"Model Runner failed 3 times: {type(last).__name__}: {last}"
        )

    async def _run(self, job_id: str) -> None:
        import numpy as np
        import core

        j = self._jobs[job_id]
        try:
            j["state"], j["phase"] = "running", "segmenting"
            imgs = j["_images"]
            n = len(imgs)
            mr = await self._svc(MODEL_RUNNER_ID)
            masks: List[Optional[Any]] = [None] * n
            sem = asyncio.Semaphore(SEG_CONCURRENCY)

            async def one(i):
                async with sem:
                    masks[i] = await self._segment_frame(mr, j["model_id"], imgs[i])
                    j["frames_segmented"] += 1

            await asyncio.gather(*(one(i) for i in range(n)))

            # ---- link with the TrackMate-compatible tracker (precomputed masks)
            j["phase"] = "linking"
            trk = await self._svc(TRACKER_ID)
            p = j["params"]
            s = await trk.start_session(
                tracker=p["tracker"],
                max_link_distance=p["max_link_distance"],
                max_frame_gap=p["max_frame_gap"],
                allow_splitting=p["allow_splitting"],
            )
            sid = s["session_id"]
            try:
                for t in range(n):
                    for attempt in range(3):
                        try:
                            await trk.add_frame(
                                session_id=sid,
                                mask=masks[t].astype(np.uint16),
                                image=np.asarray(imgs[t]),
                                frame=t,
                            )
                            break
                        except Exception:
                            if attempt == 2:
                                raise
                            await asyncio.sleep(3)
                    j["frames_linked"] = t + 1
                j["phase"] = "solving tracks"
                g = dict(
                    await trk.get_tracks(
                        session_id=sid,
                        include=["tracks", "segments", "spots", "edges"],
                        export="ctc",
                    )
                )
            finally:
                try:
                    await trk.end_session(session_id=sid, export=None)
                except Exception:
                    pass
            loop = asyncio.get_running_loop()
            tables = {}
            for k in ("tracks", "segments", "spots", "edges"):
                tables[k] = await loop.run_in_executor(None, _resolve_table, g.get(k))
            export = g.get("export") or {}
            res_track = None
            rt = export.get("res_track.txt") if hasattr(export, "get") else None
            if rt is not None:
                res_track = rt.get("text") if hasattr(rt, "get") else str(rt)
                if res_track is None and hasattr(rt, "get") and rt.get("url"):
                    res_track = await loop.run_in_executor(None, _fetch_text, rt["url"])

            j["phase"] = "measuring"
            await loop.run_in_executor(None, self._finish, j, masks, tables, res_track)
            j["state"], j["phase"] = "completed", "done"
            j["completed_at"] = time.time()
            _log(f"{job_id} completed: {j['summary']}")
        except Exception as e:
            import traceback

            _log(traceback.format_exc())
            j["error"] = f"{type(e).__name__}: {e}"
            j["state"] = "failed"

    def _finish(self, j, masks, tables, _tracker_res_track) -> None:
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
            masks, {k: v[1] for k, v in seg_of.items()}, seg_parent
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
            {"start": int(s["START_FRAME"]), "end": int(s["END_FRAME"])} for s in allseg
        ]
        stats = core.dataset_stats(cells, tracks, len(masks), branches)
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
    async def get_cells(
        self,
        job_id: str = Field(..., description="A completed job."),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Every cell in every frame, column-oriented: {columns: [...], data: {col: [...]}}."""
        uid = _caller(context)
        j = self._done(job_id, uid)
        rows = j["_cells"]
        cols = list(rows[0].keys()) if rows else []
        return {"columns": cols, "data": {c: [r.get(c) for r in rows] for c in cols}}

    @bioengine.method(context=True)
    async def get_tracks_table(
        self,
        job_id: str = Field(..., description="A completed job."),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """TrackMate track features (one row per track) and the CTC segments."""
        uid = _caller(context)
        j = self._done(job_id, uid)
        return {
            "tracks": [_plain(r) for r in j["_tracks"]],
            "segments": [_plain(r) for r in j["_segments"]],
        }

    @bioengine.method(context=True)
    async def get_frame(
        self,
        job_id: str = Field(..., description="A completed job."),
        frame: int = Field(0, description="Frame index."),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """One frame for display: the image as an 8-bit PNG and the label mask packed into an RGB PNG
        (label = R*65536 + G*256 + B). Map labels to tracks with get_cells."""
        uid = _caller(context)
        j = self._done(job_id, uid)
        t = int(frame)
        if not 0 <= t < j["n_frames"]:
            raise IndexError(f"frame {t} out of range 0..{j['n_frames'] - 1}")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, _frame_pngs, j["_images"][t], j["_masks"][t], j["_display"]
        )

    @bioengine.method(context=True)
    async def get_ctc_mask(
        self,
        job_id: str = Field(..., description="A completed job."),
        frame: int = Field(0, description="Frame index."),
        context: Optional[Dict[str, Any]] = None,
    ) -> bytes:
        """Cell Tracking Challenge result mask for one frame (uint16 TIFF bytes, label = track segment id)."""
        uid = _caller(context)
        import tifffile

        j = self._done(job_id, uid)
        buf = io.BytesIO()
        tifffile.imwrite(
            buf, j["_ctc"][int(frame)].astype("uint16"), compression="zlib"
        )
        return buf.getvalue()

    @bioengine.method(context=True)
    async def get_text_results(
        self,
        job_id: str = Field(..., description="A completed job."),
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """res_track.txt, tracks.csv and cells.csv as text."""
        uid = _caller(context)
        import core

        j = self._done(job_id, uid)
        return {
            "res_track.txt": j["_res_track"],
            "tracks.csv": core.to_csv([_plain(r) for r in j["_tracks"]]),
            "cells.csv": core.to_csv(j["_cells"]),
            "segments.csv": core.to_csv([_plain(r) for r in j["_segments"]]),
        }

    @bioengine.method(context=True)
    async def get_results_zip(
        self,
        job_id: str = Field(..., description="A completed job."),
        context: Optional[Dict[str, Any]] = None,
    ) -> bytes:
        """Everything in one zip: CTC folder (maskNNN.tif + res_track.txt), tracks.csv, cells.csv."""
        uid = _caller(context)
        j = self._done(job_id, uid)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _zip_results, j)


# ---------------------------------------------------------------------- helpers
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


def _fetch_text(url: str) -> str:
    import urllib.request

    with urllib.request.urlopen(url, timeout=300) as fh:
        return fh.read().decode()


def _resolve_table(v) -> List[Dict[str, Any]]:
    import urllib.request
    import core

    if v is None:
        return []
    if hasattr(v, "get") and not isinstance(v, list) and v.get("url"):
        with urllib.request.urlopen(v["url"], timeout=300) as fh:
            v = json.loads(fh.read())
    if not isinstance(v, (list, dict)):
        v = list(v)
    if isinstance(v, dict):
        v = dict(v)
    return [
        _plain(r)
        for r in core._as_records(v if isinstance(v, (list, dict)) else list(v))
    ]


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
        z.writestr(
            "run.json",
            json.dumps(
                {
                    "model_id": j["model_id"],
                    "params": j["params"],
                    "frames": j["frame_names"],
                    "stats": j["stats"],
                },
                indent=1,
            ),
        )
    return buf.getvalue()
