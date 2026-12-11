"""TrackMate-compatible tracking core: spot extraction, streaming linking, final solve.

This module re-implements TrackMate's trackers in Python. It does not run
TrackMate. The LAP tracker (Jaqaman et al. 2008, as implemented in TrackMate's
"LAP tracker") is delegated to ``laptrack`` (BSD-3-Clause), a Python
re-implementation of the same algorithm. The streaming frame-to-frame linker
and the Kalman tracker are written here from the published algorithm
descriptions (Jaqaman et al., Nat Methods 2008; Ershov et al., Nat Methods
2022) and are validated against TrackMate's own output, outside this app.

The module has no BioEngine or Hypha imports, so it can be tested on its own.

Vocabulary, following TrackMate:

- **spot**: one segmented object in one frame (one label of a label mask).
- **edge**: a link between two spots in different frames.
- **track**: a connected component of spots and edges. A dividing cell and
  its daughters are ONE track, as in TrackMate.
- **segment** (branch): a run of spots without a split or merge. This is the
  unit the Cell Tracking Challenge format calls a track, and a segment's
  ``parent`` is the segment it split from.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

TRACKERS = ("lap", "simple_lap", "kalman")

# TrackMate's default alternative-cost factor and the percentile laptrack uses
# to derive the alternative (birth/death) cost from the linking costs.
ALTERNATIVE_COST_FACTOR = 1.05
ALTERNATIVE_COST_PERCENTILE = 90
# Frame-to-frame linking (streaming LAP and Kalman) derives the alternative
# cost from the LARGEST linking cost. Chosen by measured agreement with
# TrackMate's Kalman tracker output (see the app README, "Validation").
FRAME_TO_FRAME_ALT_PERCENTILE = 100


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------


@dataclass
class TrackerParams:
    """Tracker settings. Distances are in pixels, gaps in frames."""

    tracker: str = "lap"
    max_link_distance: float = 15.0
    # TrackMate's "Max frame gap": the largest FRAME DIFFERENCE a gap-closing
    # link may span. 2 bridges one missing frame; 1 disables gap closing.
    max_frame_gap: int = 2
    gap_closing_max_distance: Optional[float] = None  # default: max_link_distance
    allow_splitting: bool = True
    splitting_max_distance: Optional[float] = None  # default: max_link_distance
    allow_merging: bool = False
    merging_max_distance: Optional[float] = None  # default: max_link_distance
    kalman_initial_search_radius: Optional[float] = None  # default: max_link_distance

    def __post_init__(self) -> None:
        if self.tracker not in TRACKERS:
            raise ValueError(f"tracker must be one of {TRACKERS}, got {self.tracker!r}")
        if not self.max_link_distance > 0:
            raise ValueError("max_link_distance must be > 0")
        if self.max_frame_gap < 1:
            raise ValueError("max_frame_gap must be >= 1 (1 = no gap closing)")
        d = float(self.max_link_distance)
        self.gap_closing_max_distance = float(self.gap_closing_max_distance or d)
        self.splitting_max_distance = float(self.splitting_max_distance or d)
        self.merging_max_distance = float(self.merging_max_distance or d)
        self.kalman_initial_search_radius = float(
            self.kalman_initial_search_radius or d
        )
        if self.tracker == "simple_lap":
            # TrackMate's "Simple LAP tracker": linking + gap closing, no split/merge.
            self.allow_splitting = False
            self.allow_merging = False
        if self.tracker == "kalman":
            # TrackMate's Kalman tracker never splits or merges.
            self.allow_splitting = False
            self.allow_merging = False


# --------------------------------------------------------------------------
# Spots from a label mask
# --------------------------------------------------------------------------


@dataclass
class FrameSpots:
    """Spots of one frame, one row per label."""

    frame: int
    labels: np.ndarray  # (n,) int64 mask labels
    yx: np.ndarray  # (n, 2) float64 centroid, pixel units
    area: np.ndarray  # (n,) float64 pixel count
    mean_intensity: Optional[np.ndarray] = None  # (n,) float64
    ids: np.ndarray = field(
        default_factory=lambda: np.zeros(0, np.int64)
    )  # global spot ids

    def __len__(self) -> int:
        return len(self.labels)


def extract_spots(
    mask: np.ndarray, frame: int, image: Optional[np.ndarray] = None
) -> FrameSpots:
    """One spot per non-zero label of a 2D instance mask (centroid, area, intensity)."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(
            f"label mask for frame {frame} must be 2D (Y, X), got shape {mask.shape}"
        )
    if not np.issubdtype(mask.dtype, np.integer):
        if mask.dtype == bool:
            mask = mask.astype(np.int64)
        elif np.issubdtype(mask.dtype, np.floating) and np.all(np.mod(mask, 1) == 0):
            mask = mask.astype(np.int64)
        else:
            raise ValueError(
                f"label mask for frame {frame} must hold integer instance labels, got dtype {mask.dtype}"
            )
    if mask.size and int(mask.min()) < 0:
        raise ValueError(f"label mask for frame {frame} has negative labels")
    flat = mask.ravel().astype(np.int64, copy=False)
    # One bincount over the flat mask per moment (count, sum y, sum x).
    nbins = int(flat.max()) + 1 if flat.size else 1
    count = np.bincount(flat, minlength=nbins)
    labels = np.nonzero(count)[0]
    labels = labels[labels > 0].astype(np.int64)
    if len(labels) == 0:
        return FrameSpots(
            frame,
            labels,
            np.zeros((0, 2)),
            np.zeros(0),
            None if image is None else np.zeros(0),
        )
    h, w = mask.shape
    ys = np.repeat(np.arange(h, dtype=np.float64), w)
    xs = np.tile(np.arange(w, dtype=np.float64), h)
    area = count[labels].astype(np.float64)
    cy = np.bincount(flat, weights=ys, minlength=nbins)[labels] / area
    cx = np.bincount(flat, weights=xs, minlength=nbins)[labels] / area
    mean_int = None
    if image is not None:
        image = np.asarray(image)
        if image.shape != mask.shape:
            raise ValueError(
                f"image shape {image.shape} != mask shape {mask.shape} at frame {frame}"
            )
        mean_int = (
            np.bincount(
                flat, weights=image.ravel().astype(np.float64), minlength=nbins
            )[labels]
            / area
        )
    return FrameSpots(frame, labels, np.stack([cy, cx], axis=1), area, mean_int)


# --------------------------------------------------------------------------
# Linear assignment with Jaqaman alternative costs
# --------------------------------------------------------------------------


def _alternative_cost(costs: np.ndarray, percentile: float) -> float:
    if costs.size == 0:
        return 1.0
    return float(
        ALTERNATIVE_COST_FACTOR * np.percentile(costs, percentile, method="lower")
    )


def solve_lap(
    cost: np.ndarray, cutoff: float, percentile: float = FRAME_TO_FRAME_ALT_PERCENTILE
) -> List[Tuple[int, int]]:
    """Link rows to columns of ``cost`` (squared distances) under ``cutoff``.

    Builds the Jaqaman (n+m) x (m+n) matrix: the linking block, a diagonal
    "no link" alternative for each row and each column, and the transposed
    linking block in the lower-right corner. Returns the (row, col) links.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching

    n, m = cost.shape
    if n == 0 or m == 0:
        return []
    r, c = np.nonzero(cost <= cutoff)
    if len(r) == 0:
        return []
    w = cost[r, c].astype(np.float64)
    # When every candidate costs 0 (a perfect prediction, a static object),
    # factor * max is 0 too and "no link" ties with "link"; keep it positive.
    alt = max(_alternative_cost(w, percentile), 1e-6 * max(cutoff, 1.0))
    # min_weight_full_bipartite_matching drops explicit zeros, so shift all
    # weights by a constant; every full matching has the same size n+m, so a
    # constant shift does not change which matching is optimal.
    eps = 1.0
    rows = np.concatenate([r, np.arange(n), n + np.arange(m), n + c])
    cols = np.concatenate([c, m + np.arange(n), np.arange(m), m + r])
    lr_cost = w.min() if len(w) else 0.0
    data = (
        np.concatenate([w, np.full(n, alt), np.full(m, alt), np.full(len(r), lr_cost)])
        + eps
    )
    mat = coo_matrix((data, (rows, cols)), shape=(n + m, m + n)).tocsr()
    row_ind, col_ind = min_weight_full_bipartite_matching(mat)
    return [(int(i), int(j)) for i, j in zip(row_ind, col_ind) if i < n and j < m]


def _sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    from scipy.spatial.distance import cdist

    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    return cdist(a, b, "sqeuclidean")


# --------------------------------------------------------------------------
# Kalman filter (constant velocity, 2D)
# --------------------------------------------------------------------------


class _Kalman:
    """Constant-velocity Kalman filter over state (y, x, vy, vx), one step per frame."""

    F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float64)
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float64)

    def __init__(
        self,
        yx: np.ndarray,
        velocity: np.ndarray,
        process_std: float,
        measurement_std: float,
    ):
        self.x = np.concatenate([yx, velocity]).astype(np.float64)
        self.P = np.eye(4) * (process_std**2)
        self.Q = np.eye(4) * (process_std**2)
        self.R = np.eye(2) * (measurement_std**2)

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2].copy()

    def update(self, yx: np.ndarray) -> None:
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (yx - self.H @ self.x)
        self.P = (np.eye(4) - K @ self.H) @ self.P


# --------------------------------------------------------------------------
# Streaming session
# --------------------------------------------------------------------------


@dataclass
class _LiveTrack:
    track_id: int
    last_frame_index: int  # index into session.frames
    last_spot: int  # index within that frame
    kalman: Optional[_Kalman] = None
    occluded: int = 0


class TrackingSession:
    """Incremental tracker: feed one label mask per frame, read track ids back.

    ``add_frame`` links the new frame against tracks whose last spot is at
    most ``max_frame_gap`` frames earlier and returns LIVE track ids at once. For the
    LAP trackers the live ids are provisional: ``finalize`` re-solves the
    whole sequence globally (gap closing, splitting, merging), which can join
    two live tracks or attach a daughter to its mother. Live ids are kept
    wherever the final solve agrees, so most ids survive; a revised id is
    reported in ``finalize``'s ``id_changes`` as ``{live id: [final ids]}``. Kalman results are final as
    they are returned.
    """

    def __init__(self, params: TrackerParams):
        self.params = params
        self.frames: List[FrameSpots] = []
        self.frame_numbers: List[int] = []
        self.live_ids: List[np.ndarray] = []  # per frame, per spot live track id
        self.live_edges: List[Tuple[int, int, int, int, float]] = (
            []
        )  # (fi, si, fj, sj, cost)
        self._tracks: Dict[int, _LiveTrack] = {}
        self._next_track = 1
        self._next_spot = 0
        self._orphans: List[int] = (
            []
        )  # Kalman: spot indices of the previous frame without a track
        self._fresh_ids: Dict[Tuple[int, int], int] = (
            {}
        )  # (frame index, spot) -> id given by finalize
        self.final: Optional[dict] = None

    # ---- streaming ----

    def add_frame(
        self,
        mask: np.ndarray,
        frame: Optional[int] = None,
        image: Optional[np.ndarray] = None,
    ) -> dict:
        t0 = time.perf_counter()
        frame = len(self.frames) if frame is None else int(frame)
        if self.frame_numbers and frame <= self.frame_numbers[-1]:
            raise ValueError(
                f"frame {frame} is not after the last frame {self.frame_numbers[-1]}"
            )
        spots = extract_spots(mask, frame, image)
        spots.ids = np.arange(
            self._next_spot, self._next_spot + len(spots), dtype=np.int64
        )
        self._next_spot += len(spots)
        fi = len(self.frames)
        self.frames.append(spots)
        self.frame_numbers.append(frame)
        t1 = time.perf_counter()
        if self.params.tracker == "kalman":
            ids = self._link_kalman(fi)
        else:
            ids = self._link_lap(fi)
        self.live_ids.append(ids)
        self.final = None
        t2 = time.perf_counter()
        return {
            "frame": frame,
            "n_spots": len(spots),
            "label_to_track": {int(l): int(i) for l, i in zip(spots.labels, ids)},
            "n_active_tracks": len(self._tracks),
            "final": self.params.tracker == "kalman",
            "timing_ms": {
                "spots": round((t1 - t0) * 1e3, 3),
                "link": round((t2 - t1) * 1e3, 3),
            },
        }

    def _new_track(self, fi: int, si: int, kalman: Optional[_Kalman] = None) -> int:
        tid = self._next_track
        self._next_track += 1
        self._tracks[tid] = _LiveTrack(tid, fi, si, kalman)
        return tid

    def _dframe(self, fi_a: int, fi_b: int) -> int:
        return int(self.frame_numbers[fi_b] - self.frame_numbers[fi_a])

    def _link_lap(self, fi: int) -> np.ndarray:
        p = self.params
        cur = self.frames[fi]
        ids = np.zeros(len(cur), np.int64)
        # Candidate sources: tracks whose last spot is within max_frame_gap frames.
        cand = [
            tr
            for tr in self._tracks.values()
            if self._dframe(tr.last_frame_index, fi) <= p.max_frame_gap
        ]
        if cand and len(cur):
            src = np.array(
                [self.frames[tr.last_frame_index].yx[tr.last_spot] for tr in cand]
            )
            gaps = np.array([self._dframe(tr.last_frame_index, fi) for tr in cand])
            cost = _sqdist(src, cur.yx)
            # Direct links use max_link_distance; gap closings their own cutoff.
            lim = np.where(
                gaps == 1, p.max_link_distance**2, p.gap_closing_max_distance**2
            )
            cost = np.where(cost <= lim[:, None], cost, np.inf)
            cutoff = max(p.max_link_distance, p.gap_closing_max_distance) ** 2
            for i, j in solve_lap(cost, cutoff):
                tr = cand[i]
                ids[j] = tr.track_id
                self.live_edges.append(
                    (tr.last_frame_index, tr.last_spot, fi, j, float(cost[i, j]))
                )
                tr.last_frame_index, tr.last_spot = fi, j
        for j in np.nonzero(ids == 0)[0]:
            ids[j] = self._new_track(fi, int(j))
        # Retire tracks that no later frame can continue.
        for tid in [
            t
            for t, tr in self._tracks.items()
            if self._dframe(tr.last_frame_index, fi) >= p.max_frame_gap
        ]:
            del self._tracks[tid]
        return ids

    def _link_kalman(self, fi: int) -> np.ndarray:
        p = self.params
        cur = self.frames[fi]
        ids = np.zeros(len(cur), np.int64)
        free = np.ones(len(cur), bool)
        radius = math.sqrt(float(np.median(cur.area)) / math.pi) if len(cur) else 1.0
        process_std = p.max_link_distance / 3.0
        measurement_std = max(radius / 10.0, 1e-3)
        # 1. Existing tracks: predict, then link predictions to spots.
        # Tracks too long unseen for this frame cannot continue: retire them.
        for tid in [
            t
            for t, tr in self._tracks.items()
            if self._dframe(tr.last_frame_index, fi) > p.max_frame_gap
        ]:
            del self._tracks[tid]
        active = list(self._tracks.values())
        steps = self._dframe(fi - 1, fi) if fi > 0 else 1
        if active:
            pred = np.array(
                [[tr.kalman.predict() for _ in range(steps)][-1] for tr in active]
            )
            if len(cur):
                cost = _sqdist(pred, cur.yx)
                for i, j in solve_lap(cost, p.max_link_distance**2):
                    tr = active[i]
                    tr.kalman.update(cur.yx[j])
                    ids[j] = tr.track_id
                    free[j] = False
                    self.live_edges.append(
                        (tr.last_frame_index, tr.last_spot, fi, j, float(cost[i, j]))
                    )
                    tr.last_frame_index, tr.last_spot, tr.occluded = fi, j, 0
            for tr in active:
                if (
                    tr.last_frame_index != fi
                    and self._dframe(tr.last_frame_index, fi) >= p.max_frame_gap
                ):
                    del self._tracks[tr.track_id]
        # 2. Orphans of the previous frame: link to the remaining spots and seed a filter.
        if (
            fi > 0
            and self._orphans
            and free.any()
            and self._dframe(fi - 1, fi) <= p.max_frame_gap
        ):
            prev = self.frames[fi - 1]
            js = np.nonzero(free)[0]
            cost = _sqdist(prev.yx[self._orphans], cur.yx[js])
            for a, b in solve_lap(cost, p.kalman_initial_search_radius**2):
                si, j = self._orphans[a], int(js[b])
                # The seed velocity is per frame: a link across skipped frame
                # numbers spans `steps` frames, so divide by it and predict
                # that many steps.
                vel = (cur.yx[j] - prev.yx[si]) / steps
                kf = _Kalman(prev.yx[si], vel, process_std, measurement_std)
                for _ in range(steps):
                    kf.predict()
                kf.update(cur.yx[j])
                tid = int(self.live_ids[fi - 1][si])
                ids[j] = tid
                free[j] = False
                self._tracks[tid] = _LiveTrack(tid, fi, j, kf)
                self.live_edges.append((fi - 1, si, fi, j, float(cost[a, b])))
        # 3. Spots left over start a provisional track and become next frame's orphans.
        self._orphans = [int(j) for j in np.nonzero(free)[0]]
        for j in self._orphans:
            ids[j] = self._next_track
            self._next_track += 1
        return ids

    # ---- final solve ----

    def finalize(self) -> dict:
        """Solve the whole sequence and return spots, edges and tracks.

        For ``lap``/``simple_lap`` this is the global LAP (gap closing,
        splitting, merging) over every frame so far. For ``kalman`` the live
        links are the result.
        """
        if self.final is not None:
            return self.final
        t0 = time.perf_counter()
        if self.params.tracker == "kalman":
            edges = [(a, b, c, d) for a, b, c, d, _ in self.live_edges]
        else:
            edges = self._global_lap()
        self.final = self._assemble(edges)
        self.final["timing_ms"] = {"solve": round((time.perf_counter() - t0) * 1e3, 3)}
        return self.final

    def _global_lap(self) -> List[Tuple[int, int, int, int]]:
        from laptrack import LapTrack

        p = self.params
        if sum(len(f) for f in self.frames) == 0:
            return []
        # laptrack counts frames by list position, so lay the frames out by
        # frame NUMBER, with empty frames where the caller skipped numbers.
        first = self.frame_numbers[0]
        slot = [fn - first for fn in self.frame_numbers]
        coords = [np.zeros((0, 2))] * (slot[-1] + 1)
        for k, f in zip(slot, self.frames):
            coords[k] = f.yx
        back = {k: fi for fi, k in enumerate(slot)}
        lt = LapTrack(
            metric="sqeuclidean",
            cutoff=p.max_link_distance**2,
            gap_closing_metric="sqeuclidean",
            gap_closing_cutoff=(
                (p.gap_closing_max_distance**2) if p.max_frame_gap >= 2 else False
            ),
            gap_closing_max_frame_count=p.max_frame_gap,
            splitting_metric="sqeuclidean",
            splitting_cutoff=(
                (p.splitting_max_distance**2) if p.allow_splitting else False
            ),
            merging_metric="sqeuclidean",
            merging_cutoff=(p.merging_max_distance**2) if p.allow_merging else False,
            alternative_cost_factor=ALTERNATIVE_COST_FACTOR,
            alternative_cost_percentile=ALTERNATIVE_COST_PERCENTILE,
        )
        g = lt.predict(coords)
        out = []
        for (fa, sa), (fb, sb) in g.edges():
            if fa > fb:
                fa, sa, fb, sb = fb, sb, fa, sa
            out.append((back[int(fa)], int(sa), back[int(fb)], int(sb)))
        return out

    def _assemble(self, edges: List[Tuple[int, int, int, int]]) -> dict:
        """Turn edges into TrackMate-style spot/edge/track tables and segments."""
        nf = len(self.frames)
        offs = np.cumsum([0] + [len(f) for f in self.frames])
        n = int(offs[-1])
        gid = lambda fi, si: int(offs[fi] + si)  # noqa: E731
        succ: Dict[int, List[int]] = {}
        pred: Dict[int, List[int]] = {}
        for fa, sa, fb, sb in edges:
            a, b = gid(fa, sa), gid(fb, sb)
            succ.setdefault(a, []).append(b)
            pred.setdefault(b, []).append(a)
        frame_of = (
            np.repeat(np.arange(nf), [len(f) for f in self.frames])
            if n
            else np.zeros(0, int)
        )
        local_of = (
            np.concatenate([np.arange(len(f)) for f in self.frames])
            if n
            else np.zeros(0, int)
        )
        yx = np.concatenate([f.yx for f in self.frames]) if n else np.zeros((0, 2))
        live = np.concatenate(self.live_ids) if n else np.zeros(0, np.int64)

        # Connected components -> tracks (union-find).
        parent = np.arange(n)

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, bs in succ.items():
            for b in bs:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
        roots = np.array([find(i) for i in range(n)], np.int64)

        # Segments: a spot starts a new segment unless it has exactly one
        # predecessor and that predecessor has exactly one successor.
        seg = np.full(n, -1, np.int64)
        seg_parent: Dict[int, int] = {}
        order = np.argsort(frame_of, kind="stable")
        nseg = 0
        for i in order:
            ps = pred.get(i, [])
            if len(ps) == 1 and len(succ.get(ps[0], [])) == 1:
                seg[i] = seg[ps[0]]
            else:
                nseg += 1
                seg[i] = nseg
                if len(ps) == 1:  # daughter after a split
                    seg_parent[nseg] = int(seg[ps[0]])
                elif len(ps) > 1:  # merge: CTC allows one parent; take the closest
                    d = [float(np.sum((yx[p_] - yx[i]) ** 2)) for p_ in ps]
                    seg_parent[nseg] = int(seg[ps[int(np.argmin(d))]])

        # Track ids. A component keeps the live id of its earliest spot, so
        # ids a controller already saw survive the final solve -- unless an
        # earlier component already holds that id. That happens when the
        # global solve breaks a live link: both halves start with spots that
        # carry the same live id. The later half then gets a fresh id from the
        # same counter the live linker uses, so it can never collide with a
        # live id, and it is cached per earliest spot so repeated finalize
        # calls hand out the same fresh id.
        track_of_root: Dict[int, int] = {}
        claimed: set = set()
        for i in order:
            r = int(roots[i])
            if r in track_of_root:
                continue
            tid = int(live[i])
            if tid in claimed:
                key = (int(frame_of[i]), int(local_of[i]))
                if key not in self._fresh_ids:
                    self._fresh_ids[key] = self._next_track
                    self._next_track += 1
                tid = self._fresh_ids[key]
            claimed.add(tid)
            track_of_root[r] = tid
        track = (
            np.array([track_of_root[int(r)] for r in roots], np.int64)
            if n
            else np.zeros(0, np.int64)
        )
        # Every live id whose spots did not all keep it: {live id: [final ids]}.
        finals: Dict[int, set] = {}
        for i in range(n):
            finals.setdefault(int(live[i]), set()).add(int(track[i]))
        changed = {lid: sorted(f) for lid, f in finals.items() if f != {lid}}
        self._final_index = (offs, track, seg)
        return {
            "edges": [(gid(a, b), gid(c, d)) for a, b, c, d in edges],
            "spot_frame_index": frame_of,
            "spot_local": local_of,
            "track": track,
            "segment": seg,
            "segment_parent": seg_parent,
            "id_changes": changed,
        }

    # ---- read-outs ----

    def label_to_track(self, frame_index: int, use: str = "track") -> Dict[int, int]:
        """Final label -> id map for one frame (``use`` = 'track' or 'segment')."""
        final = self.finalize()
        offs = np.cumsum([0] + [len(f) for f in self.frames])
        sl = slice(int(offs[frame_index]), int(offs[frame_index + 1]))
        arr = final["track"][sl] if use == "track" else final["segment"][sl]
        return {int(l): int(t) for l, t in zip(self.frames[frame_index].labels, arr)}
