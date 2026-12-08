"""TrackMate-style tables and file exports for a finished ``TrackingSession``.

Feature names follow TrackMate's (``POSITION_X``, ``TRACK_ID``,
``TRACK_MEAN_SPEED``, ...), so code written against TrackMate's CSV or XML
exports can read these. Positions are in physical units when the caller gives
``pixel_size`` (units per pixel) and ``frame_interval`` (time per frame);
otherwise they are pixels and frames.

Exports:

- ``tables``: spots, edges, tracks and segments as lists of dicts.
- ``to_csv``: the same four tables as CSV text.
- ``to_trackmate_xml``: a TrackMate XML file (model only, no image), which
  TrackMate's own reader opens; checked against TrackMate 8.1.6.
- ``to_ctc``: Cell Tracking Challenge ``res_track.txt`` text plus the
  relabelled masks, for scoring with the CTC TRA measure.
"""

from __future__ import annotations

import csv
import io
import math
from typing import Dict, List, Optional
from xml.sax.saxutils import quoteattr

import numpy as np

from tracking import TrackingSession

SPOT_FEATURES = [
    # (key, name, shortname, dimension, isint)
    ("QUALITY", "Quality", "Quality", "QUALITY", False),
    ("POSITION_X", "X", "X", "POSITION", False),
    ("POSITION_Y", "Y", "Y", "POSITION", False),
    ("POSITION_Z", "Z", "Z", "POSITION", False),
    ("POSITION_T", "T", "T", "TIME", False),
    ("FRAME", "Frame", "Frame", "NONE", True),
    ("RADIUS", "Radius", "R", "LENGTH", False),
    ("VISIBILITY", "Visibility", "Visibility", "NONE", True),
    ("AREA", "Area", "Area", "AREA", False),
    ("MEAN_INTENSITY", "Mean intensity", "Mean", "INTENSITY", False),
    ("LABEL_ID", "Mask label", "Label", "NONE", True),
]
EDGE_FEATURES = [
    ("SPOT_SOURCE_ID", "Source spot ID", "Source ID", "NONE", True),
    ("SPOT_TARGET_ID", "Target spot ID", "Target ID", "NONE", True),
    ("LINK_COST", "Edge cost", "Cost", "COST", False),
    ("EDGE_TIME", "Edge time", "Edge T", "TIME", False),
    ("EDGE_X_LOCATION", "Edge X", "Edge X", "POSITION", False),
    ("EDGE_Y_LOCATION", "Edge Y", "Edge Y", "POSITION", False),
    ("DISPLACEMENT", "Displacement", "Disp.", "LENGTH", False),
    ("SPEED", "Speed", "Speed", "VELOCITY", False),
]
TRACK_FEATURES = [
    ("TRACK_ID", "Track ID", "ID", "NONE", True),
    ("TRACK_INDEX", "Track index", "Index", "NONE", True),
    ("NUMBER_SPOTS", "Number of spots in track", "N spots", "NONE", True),
    ("NUMBER_GAPS", "Number of gaps", "N gaps", "NONE", True),
    ("LONGEST_GAP", "Longest gap", "Lgst gap", "NONE", True),
    ("NUMBER_SPLITS", "Number of split events", "N splits", "NONE", True),
    ("NUMBER_MERGES", "Number of merge events", "N merges", "NONE", True),
    ("TRACK_DURATION", "Track duration", "Duration", "TIME", False),
    ("TRACK_START", "Track start", "Track start", "TIME", False),
    ("TRACK_STOP", "Track stop", "Track stop", "TIME", False),
    ("TRACK_DISPLACEMENT", "Track displacement", "Track disp.", "LENGTH", False),
    ("TRACK_X_LOCATION", "Track mean X", "Track X", "POSITION", False),
    ("TRACK_Y_LOCATION", "Track mean Y", "Track Y", "POSITION", False),
    ("TRACK_MEAN_SPEED", "Track mean speed", "Mean sp.", "VELOCITY", False),
    ("TRACK_MAX_SPEED", "Track max speed", "Max speed", "VELOCITY", False),
    ("TRACK_MIN_SPEED", "Track min speed", "Min speed", "VELOCITY", False),
    ("TRACK_MEDIAN_SPEED", "Track median speed", "Med. speed", "VELOCITY", False),
    (
        "TOTAL_DISTANCE_TRAVELED",
        "Total distance traveled",
        "Total dist.",
        "LENGTH",
        False,
    ),
    ("CONFINEMENT_RATIO", "Confinement ratio", "Cfn. ratio", "NONE", False),
]


def tables(
    session: TrackingSession, pixel_size: float = 1.0, frame_interval: float = 1.0
) -> Dict[str, List[dict]]:
    """Spots, edges, tracks and segments of the final solution."""
    fin = session.finalize()
    frames = session.frames
    n = int(sum(len(f) for f in frames))
    fidx, local = fin["spot_frame_index"], fin["spot_local"]
    track, seg = fin["track"], fin["segment"]
    live = np.concatenate(session.live_ids) if n else np.zeros(0, np.int64)
    fnum = np.asarray(session.frame_numbers)

    spots = []
    xs = np.zeros(n)
    ys = np.zeros(n)
    ts = np.zeros(n)
    for g in range(n):
        f = frames[fidx[g]]
        i = local[g]
        y, x = f.yx[i]
        xs[g], ys[g], ts[g] = (
            x * pixel_size,
            y * pixel_size,
            fnum[fidx[g]] * frame_interval,
        )
        spots.append(
            {
                "ID": g,
                "name": f"ID{g}",
                "LABEL_ID": int(f.labels[i]),
                "FRAME": int(fnum[fidx[g]]),
                "POSITION_X": float(xs[g]),
                "POSITION_Y": float(ys[g]),
                "POSITION_Z": 0.0,
                "POSITION_T": float(ts[g]),
                "RADIUS": float(math.sqrt(f.area[i] / math.pi) * pixel_size),
                "AREA": float(f.area[i] * pixel_size**2),
                "MEAN_INTENSITY": (
                    None if f.mean_intensity is None else float(f.mean_intensity[i])
                ),
                "QUALITY": 1.0,
                "VISIBILITY": 1,
                "TRACK_ID": int(track[g]),
                "SEGMENT_ID": int(seg[g]),
                "LIVE_TRACK_ID": int(live[g]),
            }
        )

    edges = []
    for a, b in fin["edges"]:
        if ts[a] > ts[b]:
            a, b = b, a
        disp = float(math.hypot(xs[b] - xs[a], ys[b] - ys[a]))
        dt = float(ts[b] - ts[a]) or 1.0
        cost = ((xs[b] - xs[a]) ** 2 + (ys[b] - ys[a]) ** 2) / pixel_size**2
        edges.append(
            {
                "SPOT_SOURCE_ID": int(a),
                "SPOT_TARGET_ID": int(b),
                "TRACK_ID": int(track[a]),
                "LINK_COST": float(cost),
                "EDGE_TIME": float((ts[a] + ts[b]) / 2),
                "EDGE_X_LOCATION": float((xs[a] + xs[b]) / 2),
                "EDGE_Y_LOCATION": float((ys[a] + ys[b]) / 2),
                "DISPLACEMENT": disp,
                "SPEED": disp / dt,
            }
        )

    by_track: Dict[int, List[int]] = {}
    for g in range(n):
        by_track.setdefault(int(track[g]), []).append(g)
    e_by_track: Dict[int, List[dict]] = {}
    out_deg: Dict[int, int] = {}
    in_deg: Dict[int, int] = {}
    for e in edges:
        e_by_track.setdefault(e["TRACK_ID"], []).append(e)
        out_deg[e["SPOT_SOURCE_ID"]] = out_deg.get(e["SPOT_SOURCE_ID"], 0) + 1
        in_deg[e["SPOT_TARGET_ID"]] = in_deg.get(e["SPOT_TARGET_ID"], 0) + 1
    tracks = []
    for idx, (tid, members) in enumerate(sorted(by_track.items())):
        es = e_by_track.get(tid, [])
        fr = [int(fnum[fidx[g]]) for g in members]
        gaps = [
            int(
                round(
                    (ts[e["SPOT_TARGET_ID"]] - ts[e["SPOT_SOURCE_ID"]]) / frame_interval
                )
            )
            - 1
            for e in es
        ]
        speeds = [e["SPEED"] for e in es]
        first = min(members, key=lambda g: ts[g])
        last = max(members, key=lambda g: ts[g])
        total = float(sum(e["DISPLACEMENT"] for e in es))
        disp = float(math.hypot(xs[last] - xs[first], ys[last] - ys[first]))
        tracks.append(
            {
                "TRACK_ID": tid,
                "TRACK_INDEX": idx,
                "NUMBER_SPOTS": len(members),
                "NUMBER_GAPS": int(sum(1 for g in gaps if g > 0)),
                "LONGEST_GAP": int(max([0] + gaps)),
                "NUMBER_SPLITS": int(sum(1 for g in members if out_deg.get(g, 0) > 1)),
                "NUMBER_MERGES": int(sum(1 for g in members if in_deg.get(g, 0) > 1)),
                "TRACK_DURATION": float((max(fr) - min(fr)) * frame_interval),
                "TRACK_START": float(min(fr) * frame_interval),
                "TRACK_STOP": float(max(fr) * frame_interval),
                "TRACK_DISPLACEMENT": disp,
                "TRACK_X_LOCATION": float(np.mean(xs[members])),
                "TRACK_Y_LOCATION": float(np.mean(ys[members])),
                "TRACK_MEAN_SPEED": float(np.mean(speeds)) if speeds else 0.0,
                "TRACK_MAX_SPEED": float(np.max(speeds)) if speeds else 0.0,
                "TRACK_MIN_SPEED": float(np.min(speeds)) if speeds else 0.0,
                "TRACK_MEDIAN_SPEED": float(np.median(speeds)) if speeds else 0.0,
                "TOTAL_DISTANCE_TRAVELED": total,
                "CONFINEMENT_RATIO": disp / total if total > 0 else 0.0,
            }
        )

    segments = []
    seg_members: Dict[int, List[int]] = {}
    for g in range(n):
        seg_members.setdefault(int(seg[g]), []).append(g)
    for sid, members in sorted(seg_members.items()):
        fr = [int(fnum[fidx[g]]) for g in members]
        segments.append(
            {
                "SEGMENT_ID": sid,
                "TRACK_ID": int(track[members[0]]),
                "START_FRAME": min(fr),
                "END_FRAME": max(fr),
                "PARENT_SEGMENT_ID": int(fin["segment_parent"].get(sid, 0)),
            }
        )
    return {"spots": spots, "edges": edges, "tracks": tracks, "segments": segments}


def _csv(rows: List[dict]) -> str:
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return buf.getvalue()


def to_csv(tabs: Dict[str, List[dict]]) -> Dict[str, str]:
    return {name: _csv(rows) for name, rows in tabs.items()}


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return repr(float(v))


def _decl(tag: str, feats) -> str:
    rows = "".join(
        f'        <Feature feature="{k}" name="{n}" shortname="{s}" dimension="{d}" isint="{str(i).lower()}" />\n'
        for k, n, s, d, i in feats
    )
    return f"      <{tag}>\n{rows}      </{tag}>\n"


def to_trackmate_xml(
    tabs: Dict[str, List[dict]],
    width: int,
    height: int,
    n_frames: int,
    pixel_size: float = 1.0,
    frame_interval: float = 1.0,
    space_unit: str = "pixel",
    time_unit: str = "frame",
    source: str = "",
) -> str:
    """A TrackMate XML document holding the model (spots, edges, tracks)."""
    spot_keys = [k for k, *_ in SPOT_FEATURES]
    by_frame: Dict[int, List[dict]] = {}
    for s in tabs["spots"]:
        by_frame.setdefault(s["FRAME"], []).append(s)
    out = io.StringIO()
    w = out.write
    w('<?xml version="1.0" encoding="UTF-8"?>\n')
    w('<TrackMate version="8.1.6">\n')
    w(
        f"  <Log>{_esc('Written by the BioEngine trackmate-tracker app (TrackMate-compatible re-implementation). ' + source)}</Log>\n"
    )
    w(f'  <Model spatialunits="{_esc(space_unit)}" timeunits="{_esc(time_unit)}">\n')
    w("    <FeatureDeclarations>\n")
    w(_decl("SpotFeatures", SPOT_FEATURES))
    w(_decl("EdgeFeatures", EDGE_FEATURES))
    w(_decl("TrackFeatures", TRACK_FEATURES))
    w("    </FeatureDeclarations>\n")
    w(f'    <AllSpots nspots="{len(tabs["spots"])}">\n')
    for fr in sorted(by_frame):
        w(f'      <SpotsInFrame frame="{fr}">\n')
        for s in by_frame[fr]:
            attrs = " ".join(
                f"{k}={quoteattr(_fmt(s[k]))}"
                for k in spot_keys
                if s.get(k) is not None
            )
            w(f'        <Spot ID="{s["ID"]}" name="{s["name"]}" {attrs} />\n')
        w("      </SpotsInFrame>\n")
    w("    </AllSpots>\n")
    w("    <AllTracks>\n")
    edges_by_track: Dict[int, List[dict]] = {}
    for e in tabs["edges"]:
        edges_by_track.setdefault(e["TRACK_ID"], []).append(e)
    kept = []
    for t in tabs["tracks"]:
        es = edges_by_track.get(t["TRACK_ID"])
        if not es:  # TrackMate tracks have at least one edge; lone spots stay spots
            continue
        kept.append(t["TRACK_ID"])
        attrs = " ".join(f"{k}={quoteattr(_fmt(t[k]))}" for k, *_ in TRACK_FEATURES)
        w(f'      <Track name="Track_{t["TRACK_ID"]}" {attrs}>\n')
        for e in es:
            eattrs = " ".join(f"{k}={quoteattr(_fmt(e[k]))}" for k, *_ in EDGE_FEATURES)
            w(f"        <Edge {eattrs} />\n")
        w("      </Track>\n")
    w("    </AllTracks>\n")
    w("    <FilteredTracks>\n")
    for tid in kept:
        w(f'      <TrackID TRACK_ID="{tid}" />\n')
    w("    </FilteredTracks>\n")
    w("  </Model>\n")
    w("  <Settings>\n")
    w(
        f'    <ImageData filename="" folder="" width="{width}" height="{height}" nslices="1" '
        f'nframes="{n_frames}" pixelwidth="{_fmt(pixel_size)}" pixelheight="{_fmt(pixel_size)}" '
        f'voxeldepth="1.0" timeinterval="{_fmt(frame_interval)}" />\n'
    )
    w(
        f'    <BasicSettings xstart="0" xend="{width - 1}" ystart="0" yend="{height - 1}" '
        f'zstart="0" zend="0" tstart="0" tend="{max(n_frames - 1, 0)}" />\n'
    )
    w("  </Settings>\n")
    w("</TrackMate>\n")
    return out.getvalue()


def _esc(s: str) -> str:
    return quoteattr(s)[1:-1]


def ctc_segments(frame_of: np.ndarray, edges: List[tuple]) -> tuple:
    """CTC labels for spots linked by ``edges`` (pairs of spot indices).

    A CTC track must be present in every frame from its begin to its end and
    may have one parent that ends before it begins. So a new label starts at
    every split, every merge and every gap; the label after a gap or split
    names the label before it as parent (for a merge, the nearest in time,
    ties to the first). Returns ``(label_per_spot, [(L, B, E, P), ...])``.
    """
    n = len(frame_of)
    succ: Dict[int, List[int]] = {}
    pred: Dict[int, List[int]] = {}
    for a, b in edges:
        if frame_of[a] == frame_of[b]:
            continue
        if frame_of[a] > frame_of[b]:
            a, b = b, a
        succ.setdefault(a, []).append(b)
        pred.setdefault(b, []).append(a)
    lab = np.zeros(n, np.int64)
    span: Dict[int, List[int]] = {}
    parent: Dict[int, int] = {}
    nxt = 0
    for i in np.argsort(frame_of, kind="stable"):
        ps = pred.get(int(i), [])
        if (
            len(ps) == 1
            and len(succ[ps[0]]) == 1
            and frame_of[i] - frame_of[ps[0]] == 1
        ):
            lab[i] = lab[ps[0]]
            span[int(lab[i])][1] = int(frame_of[i])
            continue
        nxt += 1
        lab[i] = nxt
        span[nxt] = [int(frame_of[i]), int(frame_of[i])]
        if ps:
            best = max(ps, key=lambda p_: frame_of[p_])
            parent[nxt] = int(lab[best])
    rows = [(l, b, e, parent.get(l, 0)) for l, (b, e) in sorted(span.items())]
    return lab, rows


def to_ctc(session: TrackingSession, masks: Optional[List[np.ndarray]] = None):
    """Cell Tracking Challenge result: ``res_track.txt`` text and relabelled masks.

    If ``masks`` are given (one per frame, in order), they are relabelled so
    that each pixel carries its CTC label. ``masks="maps"`` returns, instead,
    ``{frame: {mask label: CTC label}}`` for relabelling on the caller's side.
    """
    fin = session.finalize()
    offs = np.cumsum([0] + [len(f) for f in session.frames])
    frame_of = (
        np.asarray(session.frame_numbers)[fin["spot_frame_index"]]
        if offs[-1]
        else np.zeros(0, int)
    )
    lab, rows = ctc_segments(frame_of, fin["edges"])
    text = "".join(f"{l} {b} {e} {p}\n" for l, b, e, p in rows)
    if masks == "maps":
        maps = {}
        for fi, f in enumerate(session.frames):
            maps[int(session.frame_numbers[fi])] = {
                int(l): int(c) for l, c in zip(f.labels, lab[offs[fi] : offs[fi + 1]])
            }
        return text, maps
    out_masks = None
    if masks is not None:
        out_masks = []
        for fi, m in enumerate(masks):
            f = session.frames[fi]
            lut = np.zeros(int(m.max()) + 1 if m.size else 1, np.uint32)
            lut[f.labels] = lab[offs[fi] : offs[fi + 1]]
            out_masks.append(lut[m])
    return text, out_masks
