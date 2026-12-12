"""TrackMate-compatible cell tracking for smart microscopy.

TrackMate's LAP and Kalman trackers, re-implemented in Python (the LAP
tracker via ``laptrack``), served as a BioEngine app. This app does not run
TrackMate itself. It adds tracking over time on top of any segmentation
service: label masks come from model-runner (any bioimage.io
instance-segmentation model), model-finetune (a built-in, fine-tuned or
exported model), another Hypha service, or the caller (precomputed masks).

Two ways in:

- **Streaming**, for a microscope controller: ``start_session`` →
  ``add_frame`` once per acquired frame (returns the live track id of every
  object in that frame) → ``get_tracks`` → ``end_session``.
- **Batch**, for a whole 2D+t stack: ``submit_stack`` → poll
  ``get_job``.

Sessions live in the memory of ONE replica, so this app runs exactly one
replica; scaling it out would route a session's frames to replicas that do
not hold it.

Import rule: this module is introspected by the worker with only
``bioengine[worker]`` and the standard library, so ``laptrack``/``scipy``
are imported inside the modules this one imports lazily.
"""

import asyncio
import io
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

import bioengine
import numpy as np
from pydantic import Field

logger = bioengine.logger

SERVER_URL = os.environ.get("HYPHA_SERVER_URL", "https://hypha.aicell.io")
TrackerName = Literal["lap", "simple_lap", "kalman"]
ExportFormat = Literal["trackmate_xml", "csv", "ctc"]
SUPPORTED_FILE_TYPES = (".npy", ".tif", ".tiff", ".png")

SESSION_TTL_S = 6 * 3600  # an idle session is dropped after this long
JOB_TTL_S = 3600  # a finished batch job is kept this long
MAX_SESSIONS = 64
MAX_INLINE_ROWS = 5000  # rows per table returned inline by get_tracks
MAX_INLINE_EXPORT_BYTES = 200_000  # larger exports go to a download URL
# hypha_rpc sends a result whole only up to ~263 kB; a larger one does not
# come back. Tables that would push a result past this go to a URL instead.
MAX_RESULT_BYTES = 200_000


def _read_pip(name: str) -> List[str]:
    text = (Path(__file__).parent / name).read_text()
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _params_from(**kw):
    from tracking import TrackerParams

    return TrackerParams(**kw)


@bioengine.app(
    num_cpus=1,
    memory_mb=4 * 1024,
    pip=_read_pip("requirements-entry.txt"),
    max_ongoing_requests=32,
    # Sessions are in-process state: exactly one replica.
    num_replicas=1,
    health_check_period_s=30.0,
    health_check_timeout_s=30.0,
)
class TrackmateTracker:
    """TrackMate-compatible tracking over any BioEngine segmentation service."""

    def __init__(self) -> None:
        self._token = os.getenv("HYPHA_TOKEN") or None
        self._sessions: Dict[str, dict] = {}
        self._jobs: Dict[str, dict] = {}
        self._tasks: set = set()
        self._server = None
        self._s3 = None
        self._http = None
        self._seg = None
        self._started = time.time()

    @bioengine.async_init
    async def _connect(self) -> None:
        import httpx
        from hypha_rpc import connect_to_server

        from providers import SegmentationClient

        cfg = {"server_url": SERVER_URL}
        if self._token:
            cfg["token"] = self._token
        self._server = await connect_to_server(cfg)
        self._http = httpx.AsyncClient(timeout=120.0)
        self._seg = SegmentationClient(self._server, self._http)
        if self._token:
            try:
                self._s3 = await bioengine.reconnecting_service(
                    self._server,
                    "public/s3-storage",
                    repeatable=("put_file", "get_file"),
                    logger=logger,
                )
            except Exception as e:  # exports then come back inline only
                logger.warning(f"S3 storage unavailable, exports are inline only: {e}")
        logger.info(
            f"Connected to {SERVER_URL} (token: {'yes' if self._token else 'no'})"
        )

    @bioengine.health_check
    async def _health(self) -> None:
        if self._server is None:
            raise RuntimeError("Hypha connection not established")
        self._sweep()

    # ------------------------------------------------------------------ utils

    def _sweep(self) -> None:
        now = time.time()
        for sid in [
            s for s, v in self._sessions.items() if now - v["last_used"] > SESSION_TTL_S
        ]:
            del self._sessions[sid]
        for jid in [
            j
            for j, v in self._jobs.items()
            if v.get("completed_at") and now - v["completed_at"] > JOB_TTL_S
        ]:
            del self._jobs[jid]

    def _get_session(self, session_id: str) -> dict:
        s = self._sessions.get(session_id)
        if s is None:
            raise KeyError(
                f"unknown session_id {session_id!r}: it never existed, was ended, or idled out "
                f"after {SESSION_TTL_S} s"
            )
        s["last_used"] = time.time()
        return s

    async def _resolve_array(self, value: Any, what: str) -> np.ndarray:
        """An ndarray, nested list, http(s) URL, or get_upload_url file path -> ndarray."""
        if value is None:
            raise ValueError(f"{what} is required")
        if isinstance(value, np.ndarray):
            return value
        if isinstance(value, list):
            return np.asarray(value)
        if not isinstance(value, str):
            raise TypeError(
                f"{what} must be a numpy array, a URL or an uploaded file path, got {type(value).__name__}"
            )
        ext = Path(value.split("?")[0]).suffix.lower()
        if ext not in SUPPORTED_FILE_TYPES:
            raise ValueError(
                f"{what}: unsupported file type {ext!r}; use one of {SUPPORTED_FILE_TYPES}"
            )
        if value.startswith(("http://", "https://")):
            url = value
        else:
            if self._s3 is None:
                raise RuntimeError(
                    "uploaded file paths need the S3 service, which this deployment has no token for"
                )
            url = await self._s3.get_file(file_path=value, use_proxy=True)
        resp = await self._http.get(url)
        if resp.status_code == 404:
            raise FileNotFoundError(f"{what}: {value!r} does not exist or has expired")
        resp.raise_for_status()
        buf = io.BytesIO(resp.content)
        if ext == ".npy":
            return await asyncio.to_thread(np.load, buf, allow_pickle=False)
        import tifffile

        if ext in (".tif", ".tiff"):
            return await asyncio.to_thread(tifffile.imread, buf)
        import imageio.v3 as iio

        return await asyncio.to_thread(iio.imread, buf)

    async def _store_text(self, text: str, suffix: str) -> Optional[str]:
        if self._s3 is None:
            return None
        path = f"temp/trackmate-tracker/{uuid.uuid4().hex}{suffix}"
        put = await self._s3.put_file(file_path=path, ttl=3600)
        resp = await self._http.put(put, content=text.encode())
        resp.raise_for_status()
        return await self._s3.get_file(file_path=path, use_proxy=True)

    async def _frame_mask(self, s: dict, image, mask) -> tuple:
        """Return (mask, image or None, segmentation ms)."""
        if mask is not None:
            m = await self._resolve_array(mask, "mask")
            img = None if image is None else await self._resolve_array(image, "image")
            return np.squeeze(m), (None if img is None else np.squeeze(img)), 0.0
        if s["segmentation"] is None:
            raise ValueError(
                "this session has no segmentation provider, so add_frame needs mask=; "
                "or start the session with segmentation={'type': 'model-runner', 'model_id': ...}"
            )
        img = await self._resolve_array(image, "image")
        t = time.perf_counter()
        m = await self._seg.segment(s["segmentation"], img)
        seg_ms = (time.perf_counter() - t) * 1e3
        img2 = np.squeeze(img)
        return m, (img2 if img2.shape == m.shape else None), seg_ms

    # ------------------------------------------------------------- streaming

    @bioengine.method
    async def start_session(
        self,
        tracker: TrackerName = Field(
            "lap",
            description="'lap' = TrackMate's LAP tracker (linking, gap closing, splitting, merging). "
            "'simple_lap' = TrackMate's Simple LAP tracker (linking and gap closing only). "
            "'kalman' = TrackMate's Kalman tracker (constant-velocity prediction; ids are final at once).",
        ),
        segmentation: Optional[Dict[str, Any]] = Field(
            None,
            description="Segmentation provider, used when add_frame gets image= instead of mask=. "
            "{'type': 'model-runner', 'model_id': '<bioimage.io id>', 'kwargs': {...}, 'output_key': None}; "
            "{'type': 'model-finetune', 'model_type': 'cpsam', 'session_id': None, 'model_id': None}; "
            "{'type': 'service', 'service_id': 'ws/svc', 'method': 'segment', 'kwargs': {...}}. "
            "Optional keys for all: 'service_id' (defaults to bioimage-io/model-runner or "
            "bioimage-io/model-finetune), 'threshold' (label a probability map by connected components), "
            "'timeout_s' (default 300). None = the caller passes precomputed masks.",
        ),
        max_link_distance: float = Field(
            15.0, description="Largest frame-to-frame displacement linked, in pixels."
        ),
        max_frame_gap: int = Field(
            2,
            description="TrackMate's Max frame gap: the largest frame difference a link may span. 2 bridges one missing frame; 1 disables gap closing.",
        ),
        gap_closing_max_distance: Optional[float] = Field(
            None,
            description="Largest displacement across a gap, pixels. Default: max_link_distance.",
        ),
        allow_splitting: bool = Field(
            True, description="LAP only: detect divisions (one spot linked to two)."
        ),
        splitting_max_distance: Optional[float] = Field(
            None,
            description="Largest mother-daughter distance, pixels. Default: max_link_distance.",
        ),
        allow_merging: bool = Field(
            False, description="LAP only: allow two tracks to merge into one."
        ),
        merging_max_distance: Optional[float] = Field(
            None,
            description="Largest merge distance, pixels. Default: max_link_distance.",
        ),
        kalman_initial_search_radius: Optional[float] = Field(
            None,
            description="Kalman only: search radius for a track's second spot. Default: max_link_distance.",
        ),
        pixel_size: float = Field(
            1.0, description="Physical size of a pixel, for the exported features."
        ),
        frame_interval: float = Field(
            1.0, description="Time between frames, for the exported features."
        ),
        space_unit: str = Field(
            "pixel", description="Unit of pixel_size, written into the TrackMate XML."
        ),
        time_unit: str = Field(
            "frame",
            description="Unit of frame_interval, written into the TrackMate XML.",
        ),
    ) -> Dict[str, Any]:
        """Open a tracking session and return its ``session_id``.

        Then call ``add_frame`` once per frame, in acquisition order. The
        session is kept in memory until ``end_session`` or 6 h without a call.
        """
        from providers import normalize_provider
        from tracking import TrackingSession

        self._sweep()
        if len(self._sessions) >= MAX_SESSIONS:
            raise RuntimeError(
                f"{MAX_SESSIONS} sessions are open; end one with end_session first"
            )
        params = _params_from(
            tracker=tracker,
            max_link_distance=max_link_distance,
            max_frame_gap=max_frame_gap,
            gap_closing_max_distance=gap_closing_max_distance,
            allow_splitting=allow_splitting,
            splitting_max_distance=splitting_max_distance,
            allow_merging=allow_merging,
            merging_max_distance=merging_max_distance,
            kalman_initial_search_radius=kalman_initial_search_radius,
        )
        seg = normalize_provider(segmentation)
        sid = f"tm-{uuid.uuid4().hex[:12]}"
        self._sessions[sid] = {
            "session": TrackingSession(params),
            "segmentation": seg,
            "lock": asyncio.Lock(),
            "units": {
                "pixel_size": float(pixel_size),
                "frame_interval": float(frame_interval),
                "space_unit": str(space_unit),
                "time_unit": str(time_unit),
            },
            "shape": None,
            "created": time.time(),
            "last_used": time.time(),
        }
        return {"session_id": sid, "params": dict(vars(params)), "segmentation": seg}

    @bioengine.method
    async def add_frame(
        self,
        session_id: str = Field(..., description="From start_session."),
        image: Optional[Union[np.ndarray, str]] = Field(
            None,
            description="2D image (Y, X) to segment with the session's provider: an array, an http(s) URL, "
            "or a get_upload_url file path (.npy/.tif/.png). With mask=, it is only used for MEAN_INTENSITY.",
        ),
        mask: Optional[Union[np.ndarray, str]] = Field(
            None,
            description="Precomputed 2D instance label mask (0 = background). Skips segmentation.",
        ),
        frame: Optional[int] = Field(
            None, description="Frame number. Default: one after the last frame."
        ),
    ) -> Dict[str, Any]:
        """Add one frame and return the live track id of every object in it.

        Returns ``{"frame", "n_spots", "label_to_track": {mask_label: track_id},
        "final", "n_active_tracks", "timing_ms": {"segment", "spots", "link",
        "total"}}``. Keys of ``label_to_track`` are the labels of THIS frame's
        mask. With ``tracker='kalman'`` the ids are final (``final: true``).
        With the LAP trackers they are provisional: ``get_tracks`` re-solves
        globally (gap closing, divisions) and may replace or split a live id;
        it then reports it in ``id_changes``. A label mask is returned
        in ``mask_labels`` only when the provider produced it, so the caller
        can map ids to pixels.

        Safe to retry only with an explicit ``frame``: calling again with the
        same ``frame`` as the last added frame returns that frame's answer
        again (``replayed: true``) instead of adding it twice. Without
        ``frame`` a retry adds a second frame.
        """
        t0 = time.perf_counter()
        s = self._get_session(session_id)
        async with s["lock"]:
            last = s.get("last_response")
            if frame is not None and last is not None and last["frame"] == int(frame):
                # A retry of the call that added this frame (its reply was lost
                # on the way back): answer it again instead of refusing.
                return {**last, "replayed": True}
            m, img, seg_ms = await self._frame_mask(s, image, mask)
            if s["shape"] is None:
                s["shape"] = tuple(int(x) for x in m.shape)
            elif tuple(m.shape) != s["shape"]:
                raise ValueError(
                    f"frame shape {tuple(m.shape)} differs from the session's {s['shape']}"
                )
            out = await asyncio.to_thread(s["session"].add_frame, m, frame, img)
        out["timing_ms"]["segment"] = round(seg_ms, 3)
        out["timing_ms"]["total"] = round((time.perf_counter() - t0) * 1e3, 3)
        out["label_to_track"] = {str(k): v for k, v in out["label_to_track"].items()}
        if mask is None:
            m32 = m.astype(np.int32)
            out["mask_labels"] = (
                m32 if m32.nbytes <= 200_000 else await self._store_npy(m32)
            )
        out["replayed"] = False
        s["last_response"] = out
        return out

    async def _store_npy(self, arr: np.ndarray) -> Optional[str]:
        if self._s3 is None:
            return None
        path = f"temp/trackmate-tracker/{uuid.uuid4().hex}.npy"
        put = await self._s3.put_file(file_path=path, ttl=3600)
        buf = io.BytesIO()
        np.save(buf, arr)
        (await self._http.put(put, content=buf.getvalue())).raise_for_status()
        return await self._s3.get_file(file_path=path, use_proxy=True)

    @bioengine.method
    async def get_tracks(
        self,
        session_id: str = Field(..., description="From start_session."),
        include: Optional[List[str]] = Field(
            None,
            description="Tables to return: any of 'tracks', 'segments', 'spots', 'edges', 'label_to_track'. "
            "Default: ['tracks', 'segments'].",
        ),
        export: Optional[ExportFormat] = Field(
            None,
            description="Also export the result: 'trackmate_xml', 'csv' (spots/edges/tracks/segments) or 'ctc' (res_track.txt).",
        ),
    ) -> Dict[str, Any]:
        """Solve the session so far and return TrackMate-style tables.

        For the LAP trackers this runs the global solve (gap closing,
        splitting, merging) over every frame added so far. A table too large
        for one RPC message comes back complete as ``{"url": ..., "format":
        "json"}`` (valid 1 h). ``truncated`` is true only for a table that was
        cut short, which happens only on a deployment without S3 access.
        ``id_changes`` maps every live id returned by add_frame whose spots
        did not all keep it to the final ids they ended up with,
        ``{live_id: [final ids]}``. Final ids are unique per track.
        """
        s = self._get_session(session_id)
        async with s["lock"]:
            return await self._result(s, include or ["tracks", "segments"], export)

    async def _result(
        self, s: dict, include: List[str], export: Optional[str]
    ) -> Dict[str, Any]:
        import export as ex

        sess = s["session"]
        t = time.perf_counter()
        fin = await asyncio.to_thread(sess.finalize)
        tabs = await asyncio.to_thread(
            ex.tables, sess, s["units"]["pixel_size"], s["units"]["frame_interval"]
        )
        n_tracks_with_edges = sum(1 for tr in tabs["tracks"] if tr["NUMBER_SPOTS"] > 1)
        out: Dict[str, Any] = {
            "tracker": sess.params.tracker,
            "n_frames": len(sess.frames),
            "n_spots": len(tabs["spots"]),
            "n_edges": len(tabs["edges"]),
            "n_tracks": n_tracks_with_edges,
            "n_single_spot_tracks": len(tabs["tracks"]) - n_tracks_with_edges,
            "n_segments": len(tabs["segments"]),
            "n_splits": int(sum(tr["NUMBER_SPLITS"] for tr in tabs["tracks"])),
            "id_changes": {
                str(k): [int(x) for x in v] for k, v in fin["id_changes"].items()
            },
            "truncated": {},
        }
        full: Dict[str, Any] = {}
        for name in include:
            if name == "label_to_track":
                maps = {
                    str(sess.frame_numbers[i]): {
                        str(k): v for k, v in sess.label_to_track(i).items()
                    }
                    for i in range(len(sess.frames))
                }
                out["label_to_track"] = full["label_to_track"] = maps
                continue
            if name not in tabs:
                raise ValueError(
                    f"unknown table {name!r}; choose from {sorted(tabs) + ['label_to_track']}"
                )
            full[name] = tabs[name]
            out[name] = tabs[name]
            out["truncated"][name] = False
        if export:
            out["export"] = await self._export(s, tabs, export)
        await self._fit(out, full)
        out["timing_ms"] = round((time.perf_counter() - t) * 1e3, 3)
        return out

    async def _fit(self, out: Dict[str, Any], full: Dict[str, Any]) -> None:
        """Keep the result within one RPC message.

        The largest tables move, complete, to download URLs (JSON) until the
        result fits. Without S3 access a table is cut to its first
        MAX_INLINE_ROWS rows instead, and ``truncated`` says so.
        """
        import msgpack

        def size(o):
            return len(msgpack.packb(o, default=str))

        for name in sorted(full, key=lambda n: -size(full[n])):
            if size(out) <= MAX_RESULT_BYTES:
                return
            text = json.dumps(full[name])
            url = await self._store_text(text, ".json")
            if url is not None:
                out[name] = {"url": url, "bytes": len(text), "format": "json"}
            elif isinstance(full[name], list):
                out[name] = full[name][:MAX_INLINE_ROWS]
                out["truncated"][name] = len(full[name]) > MAX_INLINE_ROWS
        if size(out) > MAX_RESULT_BYTES:
            raise RuntimeError(
                "the result is too large to return inline and this deployment has no S3 access; "
                "request fewer tables or use export="
            )

    async def _export(self, s: dict, tabs: dict, fmt: str) -> Dict[str, Any]:
        import export as ex

        sess = s["session"]
        h, w = s["shape"] or (0, 0)
        if fmt == "trackmate_xml":
            files = {
                "tracks.xml": ex.to_trackmate_xml(
                    tabs,
                    width=w,
                    height=h,
                    n_frames=len(sess.frames),
                    pixel_size=s["units"]["pixel_size"],
                    frame_interval=s["units"]["frame_interval"],
                    space_unit=s["units"]["space_unit"],
                    time_unit=s["units"]["time_unit"],
                )
            }
        elif fmt == "csv":
            files = {f"{k}.csv": v for k, v in ex.to_csv(tabs).items()}
        else:
            text, maps = ex.to_ctc(sess, "maps")
            files = {
                "res_track.txt": text,
                # {frame: {mask label: CTC label}}, to relabel the masks the
                # caller holds into CTC result masks (maskTTT.tif).
                "label_maps.json": json.dumps(
                    {str(k): {str(a): b for a, b in v.items()} for k, v in maps.items()}
                ),
            }
        out = {}
        for name, text in files.items():
            if len(text) <= MAX_INLINE_EXPORT_BYTES:
                out[name] = {"text": text}
            else:
                url = await self._store_text(text, Path(name).suffix)
                if url is None:
                    raise RuntimeError(
                        f"{name} is {len(text)} bytes, too large inline, and this deployment has no S3 access"
                    )
                out[name] = {"url": url, "bytes": len(text)}
        return out

    @bioengine.method
    async def end_session(
        self,
        session_id: str = Field(..., description="From start_session."),
        export: Optional[ExportFormat] = Field(
            None, description="Export the final result before the session is dropped."
        ),
    ) -> Dict[str, Any]:
        """Finish a session: return the final summary (and export), then free it."""
        s = self._get_session(session_id)
        async with s["lock"]:
            out = await self._result(s, [], export)
        self._sessions.pop(session_id, None)
        out["ended"] = True
        return out

    @bioengine.method
    async def list_sessions(self) -> List[Dict[str, Any]]:
        """Open sessions with their tracker, frame count and idle time."""
        now = time.time()
        return [
            {
                "session_id": sid,
                "tracker": v["session"].params.tracker,
                "n_frames": len(v["session"].frames),
                "idle_s": round(now - v["last_used"], 1),
                "segmentation": (v["segmentation"] or {}).get("type", "masks"),
            }
            for sid, v in self._sessions.items()
        ]

    # ------------------------------------------------------------------ batch

    @bioengine.method
    async def submit_stack(
        self,
        masks: Optional[Union[np.ndarray, str, List[Any]]] = Field(
            None,
            description="Precomputed label masks: a (T, Y, X) array, a list of 2D arrays/URLs, "
            "or one URL / uploaded path to a (T, Y, X) .npy or .tif.",
        ),
        images: Optional[Union[np.ndarray, str, List[Any]]] = Field(
            None,
            description="Images to segment with `segmentation` (same forms as masks). With masks, used for MEAN_INTENSITY only.",
        ),
        segmentation: Optional[Dict[str, Any]] = Field(
            None, description="Provider spec, as in start_session."
        ),
        tracker: TrackerName = Field("lap", description="As in start_session."),
        max_link_distance: float = Field(15.0, description="As in start_session."),
        max_frame_gap: int = Field(2, description="As in start_session."),
        allow_splitting: bool = Field(True, description="As in start_session."),
        allow_merging: bool = Field(False, description="As in start_session."),
        pixel_size: float = Field(1.0, description="As in start_session."),
        frame_interval: float = Field(1.0, description="As in start_session."),
        export: Optional[ExportFormat] = Field(
            "trackmate_xml", description="Export to produce with the result."
        ),
        include: Optional[List[str]] = Field(
            None,
            description="Tables to return, as in get_tracks. Default: ['tracks', 'segments', 'label_to_track'].",
        ),
    ) -> str:
        """Track a whole 2D+t stack in the background; returns a ``job_id``.

        Poll ``get_job(job_id)``. Segmentation through a provider takes one
        provider call per frame, so a long stack can take minutes; this is
        why the call returns at once instead of blocking.
        """
        if masks is None and images is None:
            raise ValueError("pass masks= (precomputed) or images= with segmentation=")
        if masks is None and segmentation is None:
            raise ValueError("images= needs a segmentation provider")
        start = await self.start_session(
            tracker=tracker,
            segmentation=segmentation,
            max_link_distance=max_link_distance,
            max_frame_gap=max_frame_gap,
            gap_closing_max_distance=None,
            allow_splitting=allow_splitting,
            splitting_max_distance=None,
            allow_merging=allow_merging,
            merging_max_distance=None,
            kalman_initial_search_radius=None,
            pixel_size=pixel_size,
            frame_interval=frame_interval,
            space_unit="pixel" if pixel_size == 1.0 else "unit",
            time_unit="frame" if frame_interval == 1.0 else "unit",
        )
        jid = f"tj-{uuid.uuid4().hex[:12]}"
        self._jobs[jid] = {
            "state": "queued",
            "session_id": start["session_id"],
            "frames_done": 0,
            "n_frames": None,
            "submitted_at": time.time(),
            "completed_at": None,
            "result": None,
            "error": None,
        }
        include = include or ["tracks", "segments", "label_to_track"]
        task = asyncio.create_task(
            self._run_stack(jid, start["session_id"], masks, images, include, export)
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return jid

    async def _as_frames(self, value, what: str) -> Optional[list]:
        if value is None:
            return None
        if isinstance(value, list) and value and not isinstance(value[0], (int, float)):
            return list(value)
        arr = await self._resolve_array(value, what)
        if arr.ndim == 2:
            arr = arr[None]
        if arr.ndim != 3:
            raise ValueError(f"{what} must be (T, Y, X); got shape {arr.shape}")
        return [arr[t] for t in range(arr.shape[0])]

    async def _run_stack(
        self, jid: str, sid: str, masks, images, include, export
    ) -> None:
        job = self._jobs[jid]
        try:
            job["state"] = "running"
            mlist = await self._as_frames(masks, "masks")
            ilist = await self._as_frames(images, "images")
            n = len(mlist) if mlist is not None else len(ilist)
            if mlist is not None and ilist is not None and len(ilist) != n:
                raise ValueError(f"{len(ilist)} images for {n} masks")
            job["n_frames"] = n
            seg_ms = []
            for t in range(n):
                r = await self.add_frame(
                    session_id=sid,
                    image=None if ilist is None else ilist[t],
                    mask=None if mlist is None else mlist[t],
                    frame=t,
                )
                seg_ms.append(r["timing_ms"]["segment"])
                job["frames_done"] = t + 1
            s = self._get_session(sid)
            async with s["lock"]:
                res = await self._result(s, include, export)
            res["segment_ms_total"] = round(float(sum(seg_ms)), 3)
            job["result"] = res
            job["state"] = "completed"
        except Exception as e:
            logger.exception(f"stack job {jid} failed")
            job["error"] = f"{type(e).__name__}: {e}"
            job["state"] = "failed"
        finally:
            job["completed_at"] = time.time()
            self._sessions.pop(sid, None)

    @bioengine.method
    async def get_job(
        self, job_id: str = Field(..., description="From submit_stack.")
    ) -> Dict[str, Any]:
        """State of a batch job: queued / running / completed / failed, with the result when done."""
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(
                f"unknown job_id {job_id!r} (finished jobs are kept {JOB_TTL_S} s)"
            )
        return {k: v for k, v in job.items() if k != "session_id"}

    # ------------------------------------------------------------------ misc

    @bioengine.method
    async def get_upload_url(
        self,
        file_type: Literal[".npy", ".tif", ".tiff", ".png"] = Field(
            ".npy", description="File type of the upload."
        ),
    ) -> Dict[str, str]:
        """Presigned PUT URL (1 h) for a frame or stack; pass ``file_path`` as image=/mask=/masks=/images=."""
        if self._s3 is None:
            raise RuntimeError(
                "this deployment has no S3 access (it was deployed without a token)"
            )
        file_path = f"temp/trackmate-tracker/{uuid.uuid4()}{file_type}"
        return {
            "upload_url": await self._s3.put_file(file_path=file_path, ttl=3600),
            "file_path": file_path,
        }

    @bioengine.method
    async def get_status(self) -> Dict[str, Any]:
        """Open sessions, jobs, and the library versions doing the tracking."""
        from importlib.metadata import version

        return {
            "engine": "TrackMate-compatible re-implementation in Python (LAP via laptrack); not TrackMate itself",
            "laptrack_version": version("laptrack"),
            "trackers": ["lap", "simple_lap", "kalman"],
            "providers": ["masks", "model-runner", "model-finetune", "service"],
            "open_sessions": len(self._sessions),
            "jobs": {
                st: sum(1 for j in self._jobs.values() if j["state"] == st)
                for st in ("queued", "running", "completed", "failed")
            },
            "s3_available": self._s3 is not None,
            "uptime_s": round(time.time() - self._started, 1),
        }
