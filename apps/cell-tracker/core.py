"""Pure logic for the cell-tracking app. Imports nothing from bioengine.

Everything here is importable and testable locally (numpy + scipy + tifffile):
model-input preparation, turning a model output into an instance label mask,
instance F1 scoring, per-cell measurements, Cell Tracking Challenge export,
and dataset statistics.
"""

from __future__ import annotations

import io
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

# How each supported BioImage Model Zoo model is fed and how its output becomes
# instance labels. "labels" = the model already returns an instance mask;
# "fg_boundary" = a 2-channel (foreground, boundary) probability map that we
# split into instances ourselves (seeds = fg & ~boundary, grown back into fg).
MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "passionate-bug": {
        "input": "input",
        "channels": 3,
        "step": 8,
        "min": 64,
        "output": "labels",
        "kind": "labels",
        "label": "CellposeDINO ViT-B (default)",
    },
    "famous-sheep": {
        "input": "input",
        "channels": 3,
        "step": 8,
        "min": 64,
        "output": "labels",
        "kind": "labels",
        "label": "CellposeDINO ViT-L",
    },
    "idealistic-eagle": {
        "input": "input",
        "channels": 3,
        "step": 8,
        "min": 256,
        "output": "labels",
        "kind": "labels",
        "label": "Cellpose-SAM",
    },
    "famous-fish": {
        "input": "input",
        "channels": 1,
        "step": 1,
        "min": 0,
        "tile": (565, 807),
        "output": "masks",
        "kind": "labels",
        "label": "Cellpose cyto3",
    },
    "affable-shark": {
        "input": "input0",
        "channels": 1,
        "step": 16,
        "min": 64,
        "output": "output0",
        "kind": "fg_boundary",
        "label": "U-Net nuclei (foreground + boundary)",
    },
}

DEFAULT_MODEL = "passionate-bug"

# Cellpose reads a grayscale image from the first channel. These two packages lost cells
# on frames with a bright background when the other channels were empty, because they put
# a border of 0 around the frame before they scale it. A package that clips after the
# scaling has the repair. On three films (291 frames) one filled channel was then as good
# as three copies (detection and links within 0.003, or better), and on 13 unstained image
# sets better on average. Cellpose-SAM keeps the copies: its package has no repair, and
# one channel cost it 0.013 of the links on a nuclei film.
ONE_CHANNEL_IF_REPAIRED = ("famous-sheep", "passionate-bug")


class UnsupportedModel(ValueError):
    """A zoo model whose inputs or outputs Cell Tracker cannot feed or read."""


_AXIS_04 = {"b": "batch", "c": "channel", "y": "y", "x": "x"}
_DTYPES = ("float32", "float64", "uint8", "uint16", "int16", "int32")


def _axes(
    t: Dict[str, Any], ref: Optional[List[Dict[str, Any]]] = None
) -> List[Dict[str, Any]]:
    """A tensor's axes as [{"name": batch|channel|y|x|<other>, "size": ..., "channels": n}],
    from an RDF in format 0.5 (list of axis dicts) or 0.4 (an axes string + shape).
    `ref` is the axes of the tensor a 0.4 output's shape refers to."""
    axes = t.get("axes")
    out: List[Dict[str, Any]] = []
    if isinstance(
        axes, str
    ):  # format 0.4: "bcyx" with a shape list, {min, step} or a reference
        shape = t.get("shape")
        for i, a in enumerate(axes):
            name = _AXIS_04.get(a, a)
            size: Any = None
            if isinstance(shape, list):
                size = shape[i]
            elif isinstance(shape, dict) and "min" in shape:
                mn = int(shape["min"][i])
                st = int((shape.get("step") or [0] * len(axes))[i] or 0)
                size = mn if st == 0 else {"min": mn, "step": st}  # step 0 = fixed
            elif isinstance(shape, dict) and "scale" in shape:
                # output size = reference size * scale + 2 * offset
                sc = float(shape["scale"][i] or 0)
                off = float((shape.get("offset") or [0] * len(axes))[i] or 0)
                r = ref[i]["size"] if ref and i < len(ref) else None
                if sc == 0:
                    size = int(round(2 * off))
                elif isinstance(r, int):
                    size = int(round(r * sc + 2 * off))
            n = None
            if name == "channel":
                n = size if isinstance(size, int) else (size or {}).get("min")
            out.append({"name": name, "size": size, "channels": n})
        return out
    for a in axes or []:
        typ = a.get("type")
        if typ == "space":
            name = a.get("id") or "?"
        elif typ in ("batch", "channel"):
            name = typ
        else:
            name = typ or a.get("id") or "?"
        n = (
            len(a["channel_names"])
            if typ == "channel" and a.get("channel_names")
            else None
        )
        out.append({"name": name, "size": a.get("size"), "channels": n})
    return out


def spec_from_rdf(model_id: str, rdf: Dict[str, Any]) -> Dict[str, Any]:
    """How to feed one 2D frame to a zoo model and read its output, from the model's own
    RDF. Raises UnsupportedModel, naming what does not fit, for anything else."""
    if rdf.get("type") not in (None, "model"):
        raise UnsupportedModel(f"{model_id} is a {rdf.get('type')}, not a model.")
    ins, outs = rdf.get("inputs") or [], rdf.get("outputs") or []
    if len(ins) != 1 or not outs:
        raise UnsupportedModel(
            f"{model_id} has {len(ins)} inputs and {len(outs)} outputs; Cell Tracker "
            "runs models with one image input."
        )
    tin, tout = ins[0], outs[0]
    ia = _axes(tin)
    oa = _axes(tout, ia)
    for side, axes in (("input", ia), ("output", oa)):
        extra = [
            a["name"] for a in axes if a["name"] not in ("batch", "channel", "y", "x")
        ]
        if extra:
            raise UnsupportedModel(
                f"{model_id}: its {side} has a {extra[0]!r} axis; Cell Tracker needs "
                "a 2D (y, x) image model."
            )
        if not {"y", "x"} <= {a["name"] for a in axes}:
            raise UnsupportedModel(f"{model_id}: its {side} has no y and x axes.")
    ch = next((a for a in ia if a["name"] == "channel"), None)
    channels = (ch["channels"] or 1) if ch else 1
    if channels > 3:
        raise UnsupportedModel(
            f"{model_id} expects {channels} input channels; Cell Tracker feeds one "
            "grayscale channel (copied to at most 3)."
        )
    size = {a["name"]: a["size"] for a in ia}
    step, mins, tile = [], [], None
    fixed = all(isinstance(size[k], int) for k in ("y", "x"))
    for k in ("y", "x"):
        v = size[k]
        if isinstance(v, int):
            step.append(1)
            mins.append(v)
        elif isinstance(v, dict) and ("min" in v or "step" in v):
            step.append(int(v.get("step") or 1))
            mins.append(int(v.get("min") or 1))
        elif v is None:
            step.append(1)
            mins.append(1)
        else:
            raise UnsupportedModel(f"{model_id}: input axis {k} has size {v!r}.")
    if fixed:
        tile = (mins[0], mins[1])  # a fixed-size model sees the frame in tiles
    och = next((a for a in oa if a["name"] == "channel"), None)
    if och and not och["channels"]:
        raise UnsupportedModel(
            f"{model_id}: the number of output channels could not be read from its "
            "description."
        )
    out_ch = och["channels"] if och else 1
    data = tout.get("data") if isinstance(tout.get("data"), dict) else {}
    odtype = str(data.get("type") or tout.get("data_type") or "float32")
    words = " ".join(
        str(x)
        for x in [tout.get("id"), tout.get("name"), tout.get("description")]
        + [
            n
            for a in (tout.get("axes") or [])
            if isinstance(a, dict)
            for n in (a.get("channel_names") or [])
        ]
        + [
            a.get("description")
            for a in (tout.get("axes") or [])
            if isinstance(a, dict)
        ]
    ).lower()
    if out_ch == 2:
        kind = "fg_boundary"
    elif out_ch == 1 and (
        "int" in odtype or "label" in words or "mask" in words or "instance" in words
    ):
        kind = "labels"
    elif out_ch == 1:
        kind = "probability"
    else:
        raise UnsupportedModel(
            f"{model_id} returns {out_ch} output channels; Cell Tracker reads instance "
            "labels, one probability map, or foreground + boundary."
        )
    data_in = tin.get("data") if isinstance(tin.get("data"), dict) else {}
    idtype = str(data_in.get("type") or tin.get("data_type") or "float32")
    if idtype not in _DTYPES:
        raise UnsupportedModel(f"{model_id} expects {idtype} input.")
    spec: Dict[str, Any] = {
        "input": tin.get("id") or tin.get("name") or "input",
        "channels": channels,
        "step": step,
        "min": mins,
        "output": tout.get("id") or tout.get("name") or "output",
        "kind": kind,
        "label": str(rdf.get("name") or model_id)[:80],
        "axes": [a["name"] for a in ia],
        "output_axes": [a["name"] for a in oa],
        "dtype": idtype,
        "derived": True,
    }
    if tile:
        spec["tile"] = list(tile)
    return spec


def clips_after_scaling(rdf: Any) -> bool:
    """Whether a model's description clips the scaled image from below, which is the
    repair that ONE_CHANNEL_IF_REPAIRED speaks of."""
    try:
        steps = rdf["inputs"][0].get("preprocessing") or []
        names = [str(p.get("id") or p.get("name") or "") for p in steps]
        for i, p in enumerate(steps):
            if names[i] == "clip" and "scale_range" in names[:i]:
                return (p.get("kwargs") or {}).get("min") is not None
    except (KeyError, IndexError, TypeError, AttributeError):
        pass
    return False


def _pair(v: Any) -> Tuple[int, int]:
    return (int(v[0]), int(v[1])) if isinstance(v, (list, tuple)) else (int(v), int(v))


def _spec(model: Any) -> Dict[str, Any]:
    """A model spec, given either the spec itself or a curated model id."""
    return model if isinstance(model, dict) else MODEL_SPECS[model]


def _pad_to(n: int, step: int, minimum: int) -> int:
    n2 = max(n, minimum)
    if step > 1:
        n2 = int(math.ceil(n2 / step) * step)
    return n2


def prepare_input(
    image: np.ndarray, model_id: str
) -> Tuple[Dict[str, np.ndarray], Tuple[int, int]]:
    """Return ({input_id: (1, C, Y', X') float32}, (Y, X)) for one 2D frame.

    The frame is reflect-padded up to the model's size grid; the original
    shape is returned so the output can be cropped back.
    """
    spec = _spec(model_id)
    img = np.asarray(image)
    if img.ndim != 2:
        img = np.squeeze(img)
    if img.ndim != 2:
        raise ValueError(f"expected a 2D frame, got shape {image.shape}")
    h, w = img.shape
    (sy, sx), (my, mx) = _pair(spec["step"]), _pair(spec["min"])
    H, W = _pad_to(h, sy, my), _pad_to(w, sx, mx)
    img = img.astype(np.float32)
    if (H, W) != (h, w):
        img = np.pad(img, ((0, H - h), (0, W - w)), mode="reflect")
    arr = np.repeat(img[None, None], spec["channels"], axis=1)  # (b, c, y, x)
    if spec.get("gray") == "first":
        arr[:, 1:] = 0
    axes = spec.get("axes")
    if axes and list(axes) != ["batch", "channel", "y", "x"]:
        have = ["batch", "channel", "y", "x"]
        for a in ("batch", "channel"):
            if a not in axes:
                arr = arr[(slice(None),) * have.index(a) + (0,)]
                have.remove(a)
        arr = np.transpose(arr, [have.index(a) for a in axes])
    dt = np.dtype(spec.get("dtype", "float32"))
    if dt.kind in "iu":
        info = np.iinfo(dt)
        arr = np.clip(np.rint(arr), info.min, info.max)
    return {spec["input"]: np.ascontiguousarray(arr.astype(dt))}, (h, w)


def tile_plan(shape: Tuple[int, int], tile: Tuple[int, int]) -> List[Dict[str, Any]]:
    """Overlapping tiles of a fixed size covering the frame. Each tile OWNS the part of
    the frame closest to it (split at the middle of each overlap); an object is kept
    from the tile that owns its centroid, so objects are never cut at a seam as long as
    the overlap is larger than an object."""

    def starts(n, t):
        if n <= t:
            return [0]
        k = int(math.ceil((n - t) / (t * 0.75))) + 1
        return [round(i * (n - t) / (k - 1)) for i in range(k)]

    H, W = shape
    th, tw = min(tile[0], H), min(tile[1], W)
    ys, xs = starts(H, tile[0]), starts(W, tile[1])

    def owned(st, n, t):
        out = []
        for i, a in enumerate(st):
            lo = 0 if i == 0 else (st[i - 1] + t + a) // 2
            hi = n if i == len(st) - 1 else (a + t + st[i + 1]) // 2
            out.append((lo, hi))
        return out

    oy, ox = owned(ys, H, tile[0]), owned(xs, W, tile[1])
    return [
        {"y0": y, "x0": x, "h": th, "w": tw, "own_y": oy[i], "own_x": ox[j]}
        for i, y in enumerate(ys)
        for j, x in enumerate(xs)
    ]


def stitch_tiles(
    parts: List[np.ndarray], plan: List[Dict[str, Any]], shape: Tuple[int, int]
) -> np.ndarray:
    from scipy import ndimage as ndi

    out = np.zeros(shape, np.int64)
    nxt = 1
    for lab, p in zip(parts, plan):
        lab = np.asarray(lab).astype(np.int64)
        ids = np.unique(lab)
        ids = ids[ids != 0]
        if not len(ids):
            continue
        com = ndi.center_of_mass(np.ones_like(lab), lab, ids)
        for i, (cy, cx) in zip(ids, com):
            gy, gx = cy + p["y0"], cx + p["x0"]
            if not (
                p["own_y"][0] <= gy < p["own_y"][1]
                and p["own_x"][0] <= gx < p["own_x"][1]
            ):
                continue
            m = lab == i
            region = out[p["y0"] : p["y0"] + p["h"], p["x0"] : p["x0"] + p["w"]]
            region[m & (region == 0)] = nxt
            nxt += 1
    return relabel_sequential(out)


def relabel_sequential(lab: np.ndarray) -> np.ndarray:
    lab = np.asarray(lab)
    ids = np.unique(lab)
    ids = ids[ids != 0]
    out = np.zeros(lab.shape, dtype=np.uint16 if len(ids) < 65535 else np.uint32)
    if len(ids):
        lut = np.zeros(int(ids.max()) + 1, dtype=out.dtype)
        lut[ids] = np.arange(1, len(ids) + 1, dtype=out.dtype)
        out = lut[lab]
    return out


def _fg_boundary_to_labels(out: np.ndarray, min_size: int = 15) -> np.ndarray:
    from scipy import ndimage as ndi

    fg, bd = out[0], out[1]
    if fg.min() < 0 or fg.max() > 1:  # logits, not probabilities
        fg, bd = 1 / (1 + np.exp(-fg)), 1 / (1 + np.exp(-bd))
    fgm = fg > 0.5
    seeds, n = ndi.label(fgm & (bd < 0.5))
    if n == 0:
        return np.zeros(fg.shape, np.uint16)
    # grow seeds back into the foreground: every fg pixel takes its nearest seed
    _, (iy, ix) = ndi.distance_transform_edt(seeds == 0, return_indices=True)
    lab = seeds[iy, ix]
    lab[~fgm] = 0
    sizes = np.bincount(lab.ravel())
    small = np.where(sizes < min_size)[0]
    lab[np.isin(lab, small)] = 0
    return relabel_sequential(lab)


def _probability_to_labels(p: np.ndarray, min_size: int = 15) -> np.ndarray:
    """One probability (or logit) map -> instances: threshold at 0.5, connected
    components. Touching cells can merge; a model that returns labels is better."""
    from scipy import ndimage as ndi

    if p.min() < 0 or p.max() > 1:
        p = 1 / (1 + np.exp(-p))
    lab, n = ndi.label(p > 0.5)
    if n == 0:
        return np.zeros(p.shape, np.uint16)
    sizes = np.bincount(lab.ravel())
    lab[np.isin(lab, np.where(sizes < min_size)[0])] = 0
    return relabel_sequential(lab)


def _derived_labels(a: np.ndarray, model_id: str) -> Optional[np.ndarray]:
    """Checks for a "labels" output of a model that is not in the tested list.
    Non-integer values are refused (a probability map under a label-like name would
    be counted wrongly); exactly two values are a binary mask, split into cells by
    connected components. None means: a real instance image, relabel it as usual."""
    from scipy import ndimage as ndi

    if not np.issubdtype(a.dtype, np.integer) and not np.all(np.mod(a, 1) == 0):
        raise ResultRefused(
            f"{model_id} returns a non-integer output named as labels; not supported."
        )
    vals = np.unique(a)
    if len(vals) == 2:
        lab, _ = ndi.label(a == vals[1])
        return relabel_sequential(lab)
    return None


def output_to_labels(
    value: np.ndarray, model_id: str, shape: Tuple[int, int]
) -> np.ndarray:
    """Model output (any leading singleton axes) -> 2D uint16 instance mask cropped to shape."""
    spec = _spec(model_id)
    if isinstance(model_id, dict):
        model_id = spec.get("name") or spec.get("label") or "model"
    a = np.asarray(value)
    axes = spec.get("output_axes")
    if axes and a.ndim == len(axes):  # the model's own axis order -> (..., y, x)
        yx = [axes.index("y"), axes.index("x")]
        a = a.transpose([i for i in range(a.ndim) if i not in yx] + yx)
    elif axes and axes.index("x") < axes.index("y"):
        raise ResultRefused(
            f"{model_id}: the output has shape {a.shape}, but the model describes the "
            f"axes {', '.join(axes)}; it could come back transposed."
        )
    h, w = shape
    if spec["kind"] == "probability":
        a = np.squeeze(a)
        if a.ndim != 2:
            raise ValueError(
                f"{model_id}: expected a 2D probability map, got {np.asarray(value).shape}"
            )
        if a.shape[0] < h or a.shape[1] < w:
            raise ValueError(
                f"{model_id}: output {a.shape} is smaller than the frame {shape}"
            )
        return _probability_to_labels(a[:h, :w].astype(np.float32))
    if spec["kind"] == "labels":
        a = np.squeeze(a)
        if a.ndim != 2:
            raise ValueError(
                f"{model_id}: expected a 2D label image, got {np.asarray(value).shape}"
            )
        if a.shape[0] < h or a.shape[1] < w:
            raise ValueError(
                f"{model_id}: output {a.shape} is smaller than the frame {shape}"
            )
        a = a[:h, :w]
        if spec.get("derived"):  # read from the model's RDF, not tested with this app
            lab = _derived_labels(a, model_id)
            if lab is not None:
                return lab
        return relabel_sequential(np.rint(a).astype(np.int64))
    # fg_boundary: (1, 2, Y, X)
    a = a.reshape((-1,) + a.shape[-2:])
    if a.shape[0] != 2:
        raise ValueError(f"{model_id}: expected 2 channels, got {a.shape}")
    if a.shape[1] < h or a.shape[2] < w:
        raise ValueError(
            f"{model_id}: output {a.shape} is smaller than the frame {shape}"
        )
    return _fg_boundary_to_labels(a[:, :h, :w])


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


def instance_f1(
    pred: np.ndarray, gt: np.ndarray, iou_thr: float = 0.5
) -> Dict[str, Any]:
    """Instance F1 at an IoU threshold for a PARTIALLY annotated ground truth.

    A predicted object matched to a GT object with IoU > thr is a TP (at
    thr >= 0.5 a match is unique). An unmatched GT object is a FN. An
    unmatched predicted object is a FP only if it overlaps some annotated GT
    object; one that touches no annotation is not counted, because the
    annotation covers only some cells.
    """
    pred = np.asarray(pred).astype(np.int64)
    gt = np.asarray(gt).astype(np.int64)
    np_, ng = int(pred.max()), int(gt.max())
    # contingency table
    idx = pred.ravel() * (ng + 1) + gt.ravel()
    cont = np.bincount(idx, minlength=(np_ + 1) * (ng + 1)).reshape(np_ + 1, ng + 1)
    area_p = cont.sum(1)
    area_g = cont.sum(0)
    inter = cont[1:, 1:].astype(np.float64)
    union = area_p[1:, None] + area_g[None, 1:] - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    gt_ids = np.unique(gt)
    gt_ids = gt_ids[gt_ids != 0] - 1  # columns that are real annotations
    pred_ids = np.unique(pred)
    pred_ids = pred_ids[pred_ids != 0] - 1
    match = iou > iou_thr
    tp = int(match[:, gt_ids].any(axis=0).sum()) if len(gt_ids) else 0
    fn = len(gt_ids) - tp
    matched_pred = match.any(axis=1)
    overlaps_gt = (
        inter[:, gt_ids].sum(axis=1) > 0 if len(gt_ids) else np.zeros(np_, bool)
    )
    fp = int(np.sum(~matched_pred[pred_ids] & overlaps_gt[pred_ids]))
    ignored = int(np.sum(~matched_pred[pred_ids] & ~overlaps_gt[pred_ids]))
    denom = 2 * tp + fp + fn
    f1 = (2 * tp / denom) if denom else 0.0
    return {
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "n_gt": int(len(gt_ids)),
        "n_pred": int(len(pred_ids)),
        "unannotated_pred": ignored,
    }


# --------------------------------------------------------------------------
# Measurements
# --------------------------------------------------------------------------


def measure_frame(
    mask: np.ndarray, image: Optional[np.ndarray], frame: int
) -> List[Dict[str, Any]]:
    """One row per object: label, area, centroid, intensity stats, bbox, perimeter-free shape."""
    from scipy import ndimage as ndi

    m = np.asarray(mask).astype(np.int64)
    n = int(m.max())
    if n == 0:
        return []
    labels = np.arange(1, n + 1)
    area = np.bincount(m.ravel(), minlength=n + 1)[1:]
    present = labels[area > 0]
    yy, xx = np.indices(m.shape)
    cy = ndi.mean(yy, m, present)
    cx = ndi.mean(xx, m, present)
    if image is not None:
        img = np.asarray(image).astype(np.float64)
        mean_i = ndi.mean(img, m, present)
        tot_i = ndi.sum(img, m, present)
        max_i = ndi.maximum(img, m, present)
        min_i = ndi.minimum(img, m, present)
        std_i = ndi.standard_deviation(img, m, present)
    objs = ndi.find_objects(m)
    rows = []
    for k, lab in enumerate(present):
        sl = objs[lab - 1]
        a = int(area[lab - 1])
        # equivalent diameter and a moment-based eccentricity
        sub = m[sl] == lab
        ys, xs = np.nonzero(sub)
        if len(ys) > 2:
            cov = np.cov(np.vstack([ys, xs]))
            ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
            major = 4 * math.sqrt(max(ev[0], 0))
            minor = 4 * math.sqrt(max(ev[1], 0))
            ecc = math.sqrt(1 - ev[1] / ev[0]) if ev[0] > 0 else 0.0
        else:
            major = minor = ecc = 0.0
        row = {
            "frame": int(frame),
            "label": int(lab),
            "area": a,
            "centroid_y": round(float(cy[k]), 2),
            "centroid_x": round(float(cx[k]), 2),
            "bbox_y0": int(sl[0].start),
            "bbox_x0": int(sl[1].start),
            "bbox_y1": int(sl[0].stop),
            "bbox_x1": int(sl[1].stop),
            "equivalent_diameter": round(2 * math.sqrt(a / math.pi), 2),
            "major_axis_length": round(major, 2),
            "minor_axis_length": round(minor, 2),
            "eccentricity": round(ecc, 4),
        }
        if image is not None:
            row.update(
                {
                    "mean_intensity": round(float(mean_i[k]), 3),
                    "total_intensity": round(float(tot_i[k]), 1),
                    "min_intensity": float(min_i[k]),
                    "max_intensity": float(max_i[k]),
                    "std_intensity": round(float(std_i[k]), 3),
                }
            )
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# Tracking result -> CTC + tables
# --------------------------------------------------------------------------


def _as_records(table: Any) -> List[Dict[str, Any]]:
    """The tracker returns a table either as a list of dicts or as {col: [..]}."""
    if table is None:
        return []
    if isinstance(table, list):
        return [dict(r) for r in table]
    if isinstance(table, dict):
        if "columns" in table and "data" in table:
            cols = list(table["columns"])
            return [dict(zip(cols, r)) for r in table["data"]]
        cols = list(table.keys())
        if cols and isinstance(table[cols[0]], list):
            n = len(table[cols[0]])
            return [{c: table[c][i] for c in cols} for i in range(n)]
    raise ValueError(f"unrecognised table form: {type(table)}")


def build_lineage(
    spots: List[Dict[str, Any]], edges: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """CTC-style branches (one per cell between divisions) from spot/edge tables.

    Returns {"branches": [{id, track_id, start, end, parent, spots: [(frame,label)]}],
             "spot_branch": {(frame,label): branch_id}}.
    A branch starts at a spot with no incoming edge or whose predecessor has
    more than one successor (a division), and continues while the spot has
    exactly one successor whose predecessor count is one.
    """
    sid = {}
    for s in spots:
        sid[s["ID"]] = (int(s["FRAME"]), int(s["LABEL_ID"]), s.get("TRACK_ID"))
    succ: Dict[Any, List[Any]] = {}
    pred: Dict[Any, List[Any]] = {}
    for e in edges:
        a, b = e["SPOT_SOURCE_ID"], e["SPOT_TARGET_ID"]
        if a not in sid or b not in sid:
            continue
        if sid[a][0] > sid[b][0]:
            a, b = b, a
        succ.setdefault(a, []).append(b)
        pred.setdefault(b, []).append(a)

    def starts_branch(s):
        p = pred.get(s, [])
        if len(p) != 1:
            return True
        return len(succ.get(p[0], [])) != 1

    branches = []
    spot_branch = {}
    for s in sorted(sid, key=lambda k: sid[k][0]):
        if s in spot_branch or not starts_branch(s):
            continue
        bid = len(branches) + 1
        chain = [s]
        cur = s
        while True:
            nx = succ.get(cur, [])
            if len(nx) != 1 or len(pred.get(nx[0], [])) != 1:
                break
            cur = nx[0]
            chain.append(cur)
        for c in chain:
            spot_branch[c] = bid
        p = pred.get(s, [])
        branches.append(
            {
                "id": bid,
                "spots": chain,
                "parent_spot": p[0] if len(p) == 1 else None,
                "track_id": sid[s][2],
            }
        )
    for b in branches:
        ps = b.pop("parent_spot")
        b["parent"] = spot_branch.get(ps, 0) if ps is not None else 0
        frames = [sid[c][0] for c in b["spots"]]
        b["start"], b["end"] = min(frames), max(frames)
        b["spots"] = [(sid[c][0], sid[c][1]) for c in b["spots"]]
    return {
        "branches": branches,
        "spot_branch": {(sid[k][0], sid[k][1]): v for k, v in spot_branch.items()},
    }


# --------------------------------------------------------------------------
# Division search (opt-in): limits from a cell-size rule
# --------------------------------------------------------------------------
# One distance limit cannot serve both a cell's step between frames and a daughter's
# larger jump at division. With the division search on, the tracker's
# splitting_max_distance is DIVISION_RADIUS_PER_DIAMETER x D, D being the median
# equivalent diameter of the run's OWN segmented cells. The factor keeps every one-frame
# mother-to-daughter jump of a tuning sequence that is never used to score the app
# (pcnaDeep MCF10A: the largest is 0.96 D, rounded up).
#
# A larger radius also finds more false divisions. Nearly all come from outlines, not
# from cells: one outline swallows a neighbour and falls apart again some frames later,
# or a cell is cut in two for a moment. Two rules take those out (filter_divisions):
#   swallowed   another track ended within SWALLOW_FRAMES before the division, at a
#               place that the mother's outline covers
#   short-lived a daughter's track ends within MIN_DAUGHTER_FRAMES, before the movie does
# Until 1.5.1 there was a minimum distance between the daughters instead, 0.8 D, taken
# from seven pairs of nuclei. In masks of whole cells fresh daughters lie closer: with
# it, 1 of 105 true divisions was found in 13 phase-contrast movies of four cell lines
# (LFCT). Division F1 on these movies and on HeLa nuclei (Fluo-N2DL-HeLa 01):
#   link distance 25 px: LFCT 0.169 with the two rules, 0.008 with the old one, 0.125
#     with the search off; HeLa 0.577, 0.544, 0.500.
#   link distance 40 px: LFCT 0.161 with the two rules, 0.203 with the search OFF (23
#     against 28 true divisions of 105); HeLa 0.585 against 0.530, but 43 against 57
#     true ones of 94. A wide link distance finds them by itself, and the rules cost some.
# The settings were chosen on these movies. A true division is also taken out when the
# mother's own track broke within SWALLOW_FRAMES before it.
DIVISION_RADIUS_PER_DIAMETER = 1.0
SWALLOW_FRAMES = 10
MIN_DAUGHTER_FRAMES = 2


def median_cell_diameter(masks: List[np.ndarray]) -> float:
    """Median equivalent diameter (pixels) over every object in every frame."""
    areas = []
    for m in masks:
        a = np.bincount(np.asarray(m).ravel().astype(np.int64))
        areas.append(a[1:][a[1:] > 0])
    a = np.concatenate(areas) if areas else np.zeros(0)
    if a.size == 0:
        raise ValueError("no cells were segmented, so no cell size can be measured")
    return float(np.median(2.0 * np.sqrt(a / np.pi)))


def division_limits(masks: List[np.ndarray]) -> Dict[str, float]:
    d = median_cell_diameter(masks)
    return {
        "cell_diameter_px": d,
        "division_radius_px": DIVISION_RADIUS_PER_DIAMETER * d,
    }


def suggest_link_distance(cells: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """A link distance read from the cells themselves, or None when nothing can be said.

    A step is the way from a cell to its nearest neighbour in the next frame, counted
    only when each is the other's nearest and the second nearest is at least twice as
    far. The suggestion is three times the 95 % step, or 1.5 cell diameters when that is
    more (daughters appear about a cell length from the mother), to the nearest 5 px,
    within 10 to 100. Tried on the reference tracks of seven kinds of movies (HeLa
    nuclei, three bacteria, three cell lines): it lies within one step of the best of
    15, 25, 40 and 60 px on each.
    """
    from scipy.spatial import cKDTree

    by_frame: Dict[int, List[Tuple[float, float]]] = {}
    for c in cells:
        by_frame.setdefault(int(c["frame"]), []).append(
            (float(c["centroid_y"]), float(c["centroid_x"]))
        )
    steps: List[float] = []
    for t in sorted(by_frame):
        if t + 1 not in by_frame:
            continue
        a, b = np.array(by_frame[t]), np.array(by_frame[t + 1])
        d, k = cKDTree(b).query(a, k=2)  # one cell only: the second is at infinity
        _, back = cKDTree(a).query(b, k=1)
        near = np.minimum(k[:, 0], len(b) - 1)
        clear = (back[near] == np.arange(len(a))) & (d[:, 0] < 0.5 * d[:, 1])
        steps += d[clear, 0].tolist()
    if len(steps) < 20:
        return None
    step = float(np.quantile(steps, 0.95))
    area = np.median([float(c["area"]) for c in cells])
    diameter = float(2 * np.sqrt(area / np.pi))
    px = 5 * round(max(3 * step, 1.5 * diameter) / 5)
    return {
        "px": int(min(100, max(10, px))),
        "step_95_px": round(step, 1),
        "cell_diameter_px": round(diameter, 1),
        "steps": len(steps),
    }


def filter_divisions(
    spots: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    masks: List[np.ndarray],
    swallow_frames: int = SWALLOW_FRAMES,
    min_daughter_frames: int = MIN_DAUGHTER_FRAMES,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Take out divisions that come from the outlines and not from a cell.

    A spot with two or more successors is a division; its daughters are the successors.
    One with more than two keeps the two closest to the mother. A division is taken out
    when another track ended at most ``swallow_frames`` before it at a place that the
    mother's outline covers (the outline had swallowed a neighbour and falls apart
    again), or when a daughter is followed for fewer than ``min_daughter_frames`` more
    frames although the movie goes on. The daughter that is cut off starts a new track:
    the short-lived one, or else the one farther from the mother. ``masks`` are the label
    images of the run. Returns (kept edges, one record per edge that was cut).
    """
    pos = {s["ID"]: (float(s["POSITION_X"]), float(s["POSITION_Y"])) for s in spots}
    frame = {s["ID"]: int(s["FRAME"]) for s in spots}
    label = {s["ID"]: int(s["LABEL_ID"]) for s in spots}
    succ: Dict[Any, List[int]] = {}
    norm = []
    for k, e in enumerate(edges):
        a, b = e["SPOT_SOURCE_ID"], e["SPOT_TARGET_ID"]
        if a not in pos or b not in pos:
            norm.append(None)
            continue
        if frame[a] > frame[b]:
            a, b = b, a
        norm.append((a, b))
        succ.setdefault(a, []).append(k)
    ends: Dict[int, List[Any]] = {}
    for i in pos:
        if i not in succ:
            ends.setdefault(frame[i], []).append(i)

    def dist(u, v):
        return float(np.hypot(pos[u][0] - pos[v][0], pos[u][1] - pos[v][1]))

    def short_lived(i):
        n = 0
        while len(succ.get(i, ())) == 1:
            i = norm[succ[i][0]][1]
            n += 1
        ended = i not in succ and frame[i] < len(masks) - 3
        return ended and n < min_daughter_frames

    def swallowed(mother):
        t, outline = frame[mother], label[mother]
        m = np.squeeze(np.asarray(masks[t]))
        for back in range(1, swallow_frames + 1):
            for i in ends.get(t - back, ()):
                x, y = int(round(pos[i][0])), int(round(pos[i][1]))
                near = m[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4]
                if (near == outline).any():
                    return i
        return None

    cut = set()
    rejected = []
    for a, ks in succ.items():
        if len(ks) < 2:
            continue
        ks = sorted(ks, key=lambda k: (dist(a, norm[k][1]), norm[k][1]))
        for k in ks[2:]:
            cut.add(k)
            rejected.append(
                {"mother": a, "daughter": norm[k][1], "reason": "third daughter"}
            )
        near, far = ks[0], ks[1]
        brief = [k for k in (far, near) if short_lived(norm[k][1])]
        lost = None if brief else swallowed(a)
        if brief:
            cut.add(brief[0])
            rejected.append(
                {
                    "mother": a,
                    "daughter": norm[brief[0]][1],
                    "reason": "a daughter vanishes again",
                }
            )
        elif lost is not None:
            cut.add(far)
            rejected.append(
                {
                    "mother": a,
                    "daughter": norm[far][1],
                    "reason": "the mother's outline had swallowed another cell",
                    "swallowed": lost,
                }
            )
    kept = [e for k, e in enumerate(edges) if k not in cut]
    return kept, rejected


def reassemble(
    spots: List[Dict[str, Any]], edges: List[Dict[str, Any]]
) -> Dict[str, List[Dict[str, Any]]]:
    """Rebuild TRACK_ID, SEGMENT_ID and the track and segment tables from edges.

    The same rules as the tracker (tracking.py, export.tables): a track is a connected
    component, and keeps the track id of its earliest spot unless an earlier
    component already holds it, in which case it gets a new id; a spot starts
    a new segment unless it has exactly one predecessor with exactly one
    successor; a merged segment takes the closest predecessor as its parent.
    Given the tracker's own edges it returns the tracker's own tables.
    """
    import math

    order = sorted(spots, key=lambda s: (int(s["FRAME"]), s["ID"]))
    ids = [s["ID"] for s in order]
    idx = {i: k for k, i in enumerate(ids)}
    by_id = {s["ID"]: s for s in spots}
    xs = {i: float(by_id[i]["POSITION_X"]) for i in ids}
    ys = {i: float(by_id[i]["POSITION_Y"]) for i in ids}
    ts = {i: float(by_id[i]["POSITION_T"]) for i in ids}
    fi = (
        next(
            (ts[i] / int(by_id[i]["FRAME"]) for i in ids if int(by_id[i]["FRAME"]) > 0),
            1.0,
        )
        or 1.0
    )
    pairs = []
    for e in edges:
        a, b = e["SPOT_SOURCE_ID"], e["SPOT_TARGET_ID"]
        if a not in idx or b not in idx:
            continue
        if ts[a] > ts[b]:
            a, b = b, a
        pairs.append((a, b))
    succ: Dict[Any, List[Any]] = {}
    pred: Dict[Any, List[Any]] = {}
    for a, b in pairs:
        succ.setdefault(a, []).append(b)
        pred.setdefault(b, []).append(a)

    parent = list(range(len(ids)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = find(idx[a]), find(idx[b])
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    seg: Dict[Any, int] = {}
    seg_parent: Dict[int, int] = {}
    nseg = 0
    for i in ids:
        ps = pred.get(i, [])
        if len(ps) == 1 and len(succ.get(ps[0], [])) == 1:
            seg[i] = seg[ps[0]]
        else:
            nseg += 1
            seg[i] = nseg
            if len(ps) == 1:
                seg_parent[nseg] = seg[ps[0]]
            elif len(ps) > 1:
                d = [(xs[p] - xs[i]) ** 2 + (ys[p] - ys[i]) ** 2 for p in ps]
                seg_parent[nseg] = seg[ps[int(np.argmin(d))]]

    old_ids = [int(by_id[i]["TRACK_ID"]) for i in ids]
    next_id = (max(old_ids) + 1) if old_ids else 1
    track_of_root: Dict[int, int] = {}
    claimed = set()
    track: Dict[Any, int] = {}
    for i in ids:
        r = find(idx[i])
        if r not in track_of_root:
            tid = int(by_id[i]["TRACK_ID"])
            if tid in claimed:
                tid, next_id = next_id, next_id + 1
            claimed.add(tid)
            track_of_root[r] = tid
        track[i] = track_of_root[r]

    new_spots = []
    for s in spots:
        s2 = dict(s)
        s2["TRACK_ID"] = track[s["ID"]]
        s2["SEGMENT_ID"] = seg[s["ID"]]
        new_spots.append(s2)
    kept_pairs = set(pairs)
    new_edges = []
    for e in edges:
        a, b = e["SPOT_SOURCE_ID"], e["SPOT_TARGET_ID"]
        if (a, b) in kept_pairs or (b, a) in kept_pairs:
            e2 = dict(e)
            e2["TRACK_ID"] = track[a if ts[a] <= ts[b] else b]
            new_edges.append(e2)

    by_track: Dict[int, List[Any]] = {}
    for i in sorted(ids):
        by_track.setdefault(track[i], []).append(i)
    e_by_track: Dict[int, List[Dict[str, Any]]] = {}
    out_deg: Dict[Any, int] = {}
    in_deg: Dict[Any, int] = {}
    for e in new_edges:
        e_by_track.setdefault(e["TRACK_ID"], []).append(e)
        out_deg[e["SPOT_SOURCE_ID"]] = out_deg.get(e["SPOT_SOURCE_ID"], 0) + 1
        in_deg[e["SPOT_TARGET_ID"]] = in_deg.get(e["SPOT_TARGET_ID"], 0) + 1
    tracks = []
    for tix, (tid, members) in enumerate(sorted(by_track.items())):
        es = e_by_track.get(tid, [])
        fr = [int(by_id[g]["FRAME"]) for g in members]
        gaps = [
            int(round((ts[e["SPOT_TARGET_ID"]] - ts[e["SPOT_SOURCE_ID"]]) / fi)) - 1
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
                "TRACK_INDEX": tix,
                "NUMBER_SPOTS": len(members),
                "NUMBER_GAPS": int(sum(1 for g in gaps if g > 0)),
                "LONGEST_GAP": int(max([0] + gaps)),
                "NUMBER_SPLITS": int(sum(1 for g in members if out_deg.get(g, 0) > 1)),
                "NUMBER_MERGES": int(sum(1 for g in members if in_deg.get(g, 0) > 1)),
                "TRACK_DURATION": float((max(fr) - min(fr)) * fi),
                "TRACK_START": float(min(fr) * fi),
                "TRACK_STOP": float(max(fr) * fi),
                "TRACK_DISPLACEMENT": disp,
                "TRACK_X_LOCATION": float(np.mean([xs[g] for g in members])),
                "TRACK_Y_LOCATION": float(np.mean([ys[g] for g in members])),
                "TRACK_MEAN_SPEED": float(np.mean(speeds)) if speeds else 0.0,
                "TRACK_MAX_SPEED": float(np.max(speeds)) if speeds else 0.0,
                "TRACK_MIN_SPEED": float(np.min(speeds)) if speeds else 0.0,
                "TRACK_MEDIAN_SPEED": float(np.median(speeds)) if speeds else 0.0,
                "TOTAL_DISTANCE_TRAVELED": total,
                "CONFINEMENT_RATIO": disp / total if total > 0 else 0.0,
            }
        )
    seg_members: Dict[int, List[Any]] = {}
    for i in sorted(ids):
        seg_members.setdefault(seg[i], []).append(i)
    segments = []
    for sid, members in sorted(seg_members.items()):
        fr = [int(by_id[g]["FRAME"]) for g in members]
        segments.append(
            {
                "SEGMENT_ID": sid,
                "TRACK_ID": track[members[0]],
                "START_FRAME": min(fr),
                "END_FRAME": max(fr),
                "PARENT_SEGMENT_ID": int(seg_parent.get(sid, 0)),
            }
        )
    return {
        "spots": new_spots,
        "edges": new_edges,
        "tracks": tracks,
        "segments": segments,
    }


def ctc_masks_and_track_file(
    masks: List[np.ndarray], lineage: Dict[str, Any]
) -> Tuple[List[np.ndarray], str]:
    """Relabel each frame so a pixel's value is its CTC branch id; build res_track.txt.

    Objects the tracker did not place in any branch (should not happen) get a
    fresh single-frame branch so every object in the masks is accounted for.
    """
    sb = dict(lineage["spot_branch"])
    branches = {b["id"]: dict(b) for b in lineage["branches"]}
    next_id = max(branches) + 1 if branches else 1
    out = []
    for t, m in enumerate(masks):
        m = np.asarray(m)
        n = int(m.max())
        lut = np.zeros(n + 1, dtype=np.uint16)
        for lab in np.unique(m):
            if lab == 0:
                continue
            key = (t, int(lab))
            if key not in sb:
                sb[key] = next_id
                branches[next_id] = {
                    "id": next_id,
                    "start": t,
                    "end": t,
                    "parent": 0,
                    "spots": [key],
                }
                next_id += 1
            lut[lab] = sb[key]
        out.append(lut[m])
    lines = [
        f"{b['id']} {b['start']} {b['end']} {b['parent']}"
        for b in sorted(branches.values(), key=lambda b: b["id"])
    ]
    return out, "\n".join(lines) + "\n"


def dataset_stats(
    cells: List[Dict[str, Any]],
    tracks: List[Dict[str, Any]],
    n_frames: int,
    branches: List[Dict[str, Any]],
) -> Dict[str, Any]:
    per_frame = [0] * n_frames
    for c in cells:
        per_frame[c["frame"]] += 1
    lengths = [int(t.get("NUMBER_SPOTS", 0)) for t in tracks]
    durations = [int(round(float(t.get("TRACK_DURATION", 0)))) + 1 for t in tracks]
    divisions = int(sum(int(t.get("NUMBER_SPLITS", 0) or 0) for t in tracks))
    blen = [b["end"] - b["start"] + 1 for b in branches]
    # A division is a branch with two or more daughter branches; it is counted in the
    # frame where its daughters first appear. (A gap or a merge never gives one
    # branch two daughters, so those are not counted.)
    daughters: Dict[Any, List[int]] = {}
    for b in branches:
        if b.get("parent"):
            daughters.setdefault(b["parent"], []).append(int(b["start"]))
    div_per_frame = [0] * n_frames
    for starts in daughters.values():
        if len(starts) >= 2 and 0 <= min(starts) < n_frames:
            div_per_frame[min(starts)] += 1
    return {
        "n_frames": n_frames,
        "cells_per_frame": per_frame,
        "divisions_per_frame": div_per_frame,
        "n_cells_total": len(cells),
        "n_tracks": len(tracks),
        "n_branches": len(branches),
        "n_divisions": divisions,
        "track_lengths_spots": lengths,
        "track_durations_frames": durations,
        "branch_lengths_frames": blen,
        "mean_track_length": float(np.mean(lengths)) if lengths else 0.0,
        "median_track_length": float(np.median(lengths)) if lengths else 0.0,
        "full_length_tracks": int(sum(1 for d in durations if d >= n_frames)),
    }


# --------------------------------------------------------------------------
# Optional physical calibration (1.5.0)
# --------------------------------------------------------------------------

# Columns that change with a calibration, by what they measure. Everything else
# (ids, frames, counts, ratios, intensities, bounding boxes in pixel indices)
# is the same with and without one.
TRACK_LENGTH_COLS = (
    "TRACK_DISPLACEMENT",
    "TRACK_X_LOCATION",
    "TRACK_Y_LOCATION",
    "TOTAL_DISTANCE_TRAVELED",
)
TRACK_TIME_COLS = ("TRACK_DURATION", "TRACK_START", "TRACK_STOP")
TRACK_SPEED_COLS = (
    "TRACK_MEAN_SPEED",
    "TRACK_MAX_SPEED",
    "TRACK_MIN_SPEED",
    "TRACK_MEDIAN_SPEED",
)
CELL_LENGTH_COLS = (
    "centroid_y",
    "centroid_x",
    "equivalent_diameter",
    "major_axis_length",
    "minor_axis_length",
)
CELL_AREA_COLS = ("area",)


def check_calibration(
    pixel_size_um: Any, frame_interval_min: Any
) -> Optional[Dict[str, float]]:
    """The run's calibration: only the values given, or None for none at all."""
    out: Dict[str, float] = {}
    for key, v in (
        ("pixel_size_um", pixel_size_um),
        ("frame_interval_min", frame_interval_min),
    ):
        if v is None or v == "":
            continue
        if isinstance(v, bool):
            raise ValueError(f"{key} must be a positive number")
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a positive number, got {v!r}") from None
        if not math.isfinite(f) or f <= 0:
            raise ValueError(f"{key} must be a positive number, got {v!r}")
        out[key] = f
    return out or None


def units(cal: Optional[Dict[str, float]]) -> Dict[str, str]:
    """Unit names of a calibration: pixels and frames for what it does not give."""
    cal = cal or {}
    sp = "um" if cal.get("pixel_size_um") else "px"
    tm = "min" if cal.get("frame_interval_min") else "frame"
    return {"space": sp, "time": tm, "speed": f"{sp}_per_{tm}", "area": f"{sp}2"}


def calibrate_rows(
    rows: List[Dict[str, Any]], kind: str, cal: Optional[Dict[str, float]]
) -> List[Dict[str, Any]]:
    """A copy of tracks or cells in physical units, each converted column renamed
    with its unit (TRACK_MEAN_SPEED -> TRACK_MEAN_SPEED_um_per_min). The pixel
    tables themselves are never changed."""
    cal = cal or {}
    px = cal.get("pixel_size_um")
    dt = cal.get("frame_interval_min")
    u = units(cal)
    conv: Dict[str, Tuple[str, float]] = {}
    if kind == "tracks":
        if px:
            for c in TRACK_LENGTH_COLS:
                conv[c] = (f"{c}_{u['space']}", px)
        if dt:
            for c in TRACK_TIME_COLS:
                conv[c] = (f"{c}_{u['time']}", dt)
        if px or dt:
            for c in TRACK_SPEED_COLS:
                conv[c] = (f"{c}_{u['speed']}", (px or 1.0) / (dt or 1.0))
    elif kind == "cells":
        if px:
            for c in CELL_LENGTH_COLS:
                conv[c] = (f"{c}_{u['space']}", px)
            for c in CELL_AREA_COLS:
                conv[c] = (f"{c}_{u['area']}", px * px)
    else:
        raise ValueError(f"no calibrated form of {kind!r}")
    out = []
    for r in rows:
        o: Dict[str, Any] = {}
        for k, v in r.items():
            if k in conv and isinstance(v, (int, float)) and not isinstance(v, bool):
                name, f = conv[k]
                o[name] = v * f
            else:
                o[k] = v
            if kind == "cells" and k == "frame" and dt:
                o["time_min"] = v * dt
        out.append(o)
    return out


def to_csv(rows: List[Dict[str, Any]], columns: Optional[List[str]] = None) -> str:
    import csv

    if not rows:
        return ""
    if columns is None:
        columns = []
        for r in rows:
            for k in r:
                if k not in columns:
                    columns.append(k)
    buf = io.StringIO()
    w = csv.DictWriter(
        buf, fieldnames=columns, extrasaction="ignore", lineterminator="\n"
    )
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue()


def user_error(e: BaseException) -> str:
    """One readable line for the user; the full traceback goes to the replica log."""
    text = str(e).strip()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for l in reversed(lines):  # a remote traceback ends with "SomeError: message"
        head = l.split(":", 1)[0]
        if head.endswith(("Error", "Exception")) and ":" in l:
            text = l
            break
    else:
        text = lines[-1] if lines else type(e).__name__
    return text[:500]


class InputError(ValueError):
    """A user's file cannot be used; the message is written for the user."""


_TIFF_MAGIC = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
# TIFF series axes that can stand for time. Q and I are what tifffile reports for a
# plain 3D stack without ImageJ/OME metadata; such a stack is taken as (T,Y,X).
_TIME_AXES = ("T", "Q", "I")


def _to_gray(arr: np.ndarray) -> np.ndarray:
    return arr[..., :3].astype(np.float32).mean(-1)


class TooLarge(InputError):
    """The file would decode to more pixels than there is room for. ``nbytes``: how
    many, where the file says so."""

    def __init__(self, text: str, nbytes: Optional[int] = None):
        super().__init__(text)
        self.nbytes = nbytes


def _check_size(name: str, shape, dtype, max_bytes: Optional[int]) -> None:
    """Refuse BEFORE decoding: a small compressed file can declare gigabytes."""
    if max_bytes is None:
        return
    n = (
        int(np.prod([int(x) for x in shape], dtype=np.float64))
        * np.dtype(dtype).itemsize
    )
    if len(shape) >= 3 and int(shape[-1]) in (3, 4):
        n *= 2  # RGB is also turned into a float32 gray copy
    if n > max_bytes:
        raise TooLarge(
            f"{name} decodes to {n / 2**20:.0f} MB of pixels; at most "
            f"{max(0, max_bytes) / 2**20:.0f} MB fits right now. Split it "
            "into several files of consecutive frames, named in order, and upload them "
            "together, or start a run with what is already uploaded.",
            nbytes=n,
        )


def decode_frames(
    name: str, data: bytes, max_bytes: Optional[int] = None
) -> np.ndarray:
    """Decode one uploaded file into a (Y,X) frame or a (T,Y,X) time-lapse.

    Refuses what Cell Tracker cannot track correctly instead of guessing: a TIFF whose
    axes say Z (a z-stack) or C (several channels), anything with more than one
    non-spatial axis, and a file that is not a TIFF, PNG or NPY image. Raises
    InputError with a message that names the file.
    """
    if len(data) == 0:
        raise InputError(f"{name} is empty.")
    if data[:6] == b"\x93NUMPY":
        try:
            f = io.BytesIO(data)
            version = np.lib.format.read_magic(f)
            read = (
                np.lib.format.read_array_header_1_0
                if version == (1, 0)
                else np.lib.format.read_array_header_2_0
            )
            shape, _, dtype = read(f)
        except Exception as e:
            raise InputError(f"{name} is not a readable NPY array ({e}).") from None
        _check_size(name, shape, dtype, max_bytes)
        try:
            arr = np.squeeze(np.load(io.BytesIO(data), allow_pickle=False))
        except Exception as e:
            raise InputError(f"{name} is not a readable NPY array ({e}).") from None
        if arr.ndim == 3 and arr.shape[-1] in (3, 4) and arr.shape[0] > 4:
            arr = _to_gray(arr)
        if arr.ndim not in (2, 3):
            raise InputError(
                f"{name}: expected a 2D frame or a (T,Y,X) array, got shape {list(arr.shape)}."
            )
        return _check_frame_shape(name, arr)
    if data[:4] in _TIFF_MAGIC:
        import tifffile

        try:
            with tifffile.TiffFile(io.BytesIO(data)) as tf:
                series = tf.series[0]
                axes = series.axes
                _check_size(name, series.shape, series.dtype, max_bytes)
                arr = series.asarray()
        except TooLarge:
            raise
        except Exception as e:
            raise InputError(f"{name} is not a readable TIFF ({e}).") from None
        return _check_frame_shape(name, _check_axes(name, arr, axes))
    from PIL import Image, UnidentifiedImageError

    try:
        im = Image.open(io.BytesIO(data))  # reads the header only
        bands = len(im.getbands())
        _check_size(name, (im.size[1], im.size[0], bands), np.float32, max_bytes)
        arr = np.asarray(im)
    except TooLarge:
        raise
    except Image.DecompressionBombError:  # PIL's own pixel limit, hit at open
        raise TooLarge(
            f"{name} has too many pixels to decode safely. Upload smaller frames."
        ) from None
    except (UnidentifiedImageError, OSError, ValueError):
        raise InputError(f"{name} is not a TIFF, PNG or NPY image.") from None
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        arr = _to_gray(arr)
    if arr.ndim != 2:
        raise InputError(f"{name}: expected a 2D image, got shape {list(arr.shape)}.")
    return _check_frame_shape(name, arr)


MIN_SIDE = 16  # px; a "frame" narrower than this is a channel or a mis-read axis


def _check_frame_shape(name: str, arr: np.ndarray) -> np.ndarray:
    """Last guard for layouts no metadata names: a trailing axis of 2-4 is channels
    (Y,X,C), not image width, and a frame a few pixels wide is never a real one."""
    if arr.ndim == 3 and arr.shape[-1] <= 4:
        raise InputError(
            f"{name} has {arr.shape[-1]} channels (shape {list(arr.shape)}, channels last), "
            "not time points. Upload a single channel: one 2D frame per time point."
        )
    if min(arr.shape[-2:]) < MIN_SIDE:
        raise InputError(
            f"{name}: frames of {arr.shape[-2]} x {arr.shape[-1]} px are too small to "
            "be a microscopy image; check the axis order (expected (T,Y,X) or (Y,X))."
        )
    return arr


def _check_axes(name: str, arr: np.ndarray, axes: str) -> np.ndarray:
    axes = str(axes).upper()
    if len(axes) != arr.ndim:  # unknown layout: fall back to the plain shape rules
        axes = ("Q" * (arr.ndim - 2)) + "YX"
    # samples (RGB) collapse to gray first; then singleton axes are dropped
    if "S" in axes and arr.shape[axes.index("S")] in (3, 4):
        arr = np.moveaxis(arr, axes.index("S"), -1)
        axes = axes.replace("S", "") + "S"
        arr = _to_gray(arr)
        axes = axes[:-1]
    keep = [i for i, a in enumerate(axes) if arr.shape[i] > 1 or a in "YX"]
    arr = arr.reshape([arr.shape[i] for i in keep])
    axes = "".join(axes[i] for i in keep)
    extra = axes.replace("Y", "").replace("X", "")
    if axes[-2:] != "YX" or len(extra) > 1:
        raise InputError(
            f"{name} has axes {axes} (shape {list(arr.shape)}). Cell Tracker needs a 2D "
            "time-lapse: one 2D frame per file, or one (T,Y,X) stack."
        )
    if extra == "Z":
        raise InputError(
            f"{name} is a 3D z-stack ({arr.shape[0]} slices, axes ZYX), not a time-lapse. "
            "Cell Tracker tracks 2D images over time; save one 2D frame per time point "
            "(for example a maximum projection) and upload those."
        )
    if extra == "C":
        raise InputError(
            f"{name} has {arr.shape[0]} channels (axes CYX), not time points. "
            "Upload a single channel: one 2D frame per time point."
        )
    if extra and extra not in _TIME_AXES:
        raise InputError(
            f"{name} has a {extra} axis of length {arr.shape[0]} (axes {axes}); "
            "Cell Tracker reads only a time axis. Upload a (T,Y,X) stack or 2D frames."
        )
    return arr


def read_image_bytes(data: bytes) -> np.ndarray:
    """Decode a TIFF / NPY / PNG frame (or a T,Y,X stack) from bytes."""
    return decode_frames("image", data)


# --------------------------------------------------------------------------
# One frame through Model Runner (shared by the app and the screening script)
# --------------------------------------------------------------------------


class ResultRefused(ValueError):
    """A Model Runner result Cell Tracker will not read (wrong host, redirect, inline
    from a non-default service, too large). Not transient, so it is never retried."""


class _NoRedirect(ResultRefused):
    pass


def fetch_npy(
    url: str, allowed_host: Optional[str] = None, max_bytes: Optional[int] = None
) -> np.ndarray:
    """Download one result array. With ``allowed_host``, only https on exactly that
    host is fetched and redirects are refused, so a Model Runner service chosen by
    a user cannot make the app read local files or internal addresses. With
    ``max_bytes``, a longer body is refused instead of read."""
    import urllib.parse
    import urllib.request

    if allowed_host is not None:
        u = urllib.parse.urlsplit(str(url))
        if u.scheme != "https" or u.netloc != allowed_host:
            raise ResultRefused(
                f"Model Runner returned a result URL on {u.scheme}://{u.netloc}; only "
                f"https://{allowed_host} is accepted."
            )

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            raise _NoRedirect("the result URL redirected; refused")

    opener = urllib.request.build_opener(NoRedirect)
    with opener.open(url, timeout=300) as fh:
        data = fh.read() if max_bytes is None else fh.read(max_bytes + 1)
    if max_bytes is not None and len(data) > max_bytes:
        raise ResultRefused(
            f"Model Runner's result is larger than {max_bytes / 2**20:.0f} MB; refused."
        )
    return np.load(io.BytesIO(data), allow_pickle=False)


# An array above this size is uploaded first and the call to the Model Runner holds only
# its path. Inside the call it passes through the Hypha server's message queue, which
# costs that server more than twice the work (measured: 3.2 s against 1.4 s of CPU for
# one 17 MB frame).
UPLOAD_ABOVE_BYTES = 2 * 2**20


def _put_npy(url: str, array: np.ndarray, allowed_host: Optional[str] = None) -> None:
    """Upload one input array as .npy with a PUT. The address comes from the Model Runner
    service, which a user may choose, so it is held to the rules of fetch_npy: https on
    exactly ``allowed_host``, no redirect."""
    import urllib.parse
    import urllib.request

    if allowed_host is not None:
        u = urllib.parse.urlsplit(str(url))
        if u.scheme != "https" or u.netloc != allowed_host:
            raise ResultRefused(
                f"Model Runner returned an upload URL on {u.scheme}://{u.netloc}; only "
                f"https://{allowed_host} is accepted."
            )

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            raise _NoRedirect("the upload URL redirected; refused")

    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    req = urllib.request.Request(url, data=buf.getbuffer(), method="PUT")
    req.add_header("Content-Type", "")  # the signed URL was made without a type
    req.add_header("Content-Length", str(buf.getbuffer().nbytes))
    with urllib.request.build_opener(NoRedirect).open(req, timeout=300) as r:
        r.read(1024)


async def _upload_large(
    mr, inputs: Dict[str, np.ndarray], allowed_host: Optional[str] = None
) -> Dict[str, Any]:
    """``inputs`` with every large array replaced by the path of its upload. The path is
    made for one call and used at once: it dies about an hour after it was made. A
    Model Runner without ``get_upload_url`` gets the arrays in the call, as before.
    A failed upload is an error like any other of a frame: the caller tries it again."""
    import asyncio

    out: Dict[str, Any] = dict(inputs)
    if not hasattr(mr, "get_upload_url"):
        return out
    loop = asyncio.get_running_loop()
    for name, a in inputs.items():
        if a.nbytes <= UPLOAD_ABOVE_BYTES:
            continue
        try:
            slot = dict(await asyncio.wait_for(mr.get_upload_url(file_type=".npy"), 60))
            await loop.run_in_executor(
                None, _put_npy, slot["upload_url"], a, allowed_host
            )
        except ResultRefused:
            raise
        except Exception as e:
            raise RuntimeError(
                "a frame could not be uploaded to the Model Runner: "
                f"{type(e).__name__}: {str(e)[:200] or 'no answer in time'}"
            ) from e
        out[name] = slot["file_path"]
    return out


# What a lost connection looks like; it comes as different types, also from the far side.
_AWAY = (
    "failed to send the request",
    "method call timed out",
    "no answer in time",  # _upload_large
    "websocket",
    "connection closed",
    "connection lost",
    "connection is closed",
    "not connected",
    "service not found",
    "client not found",
    "client disconnected",
    "http 502",
    "http 503",
    "error 502",
    "error 503",
)


def connection_lost(e: BaseException) -> bool:
    """True when the server or the service at its other end is away, not when a call
    was answered with an error."""
    text = str(e).lower()
    if isinstance(e, TimeoutError) and not text:
        return True  # one of the short calls hung; a slow model has a text of its own
    return isinstance(e, ConnectionError) or any(k in text for k in _AWAY)


def answered(e: BaseException) -> bool:
    """True when the server itself answered: the connection to it is well, only the
    service that was asked for is not there or not allowed."""
    text = str(e).lower()
    return any(
        k in text
        for k in (
            "service not found",
            "client not found",
            "not connected",
            "client disconnected",
            "permission",
            "not authorized",
        )
    )


def _next_look(waited: float) -> float:
    """Seconds until the next question for a result. A warm model has a frame ready after
    about 3 s, so the first questions come every second; a cold start takes minutes."""
    return 1.0 if waited < 10 else 2.0 if waited < 40 else 5.0


async def _infer_once(
    mr,
    model_id: str,
    inputs: Dict[str, np.ndarray],
    timeout: float = 1800,
    allowed_host: Optional[str] = None,
) -> Dict[str, Any]:
    import asyncio
    import time

    sent = await _upload_large(mr, inputs, allowed_host)
    rid = await mr.infer(model_id=model_id, inputs=sent, return_download_url=True)
    t0 = time.time()
    while True:
        await asyncio.sleep(_next_look(time.time() - t0))
        st = await asyncio.wait_for(mr.get_infer_status(request_id=rid), 60)
        if st.get("completed_at") is not None or st["state"] in (
            "completed",
            "failed",
            "cancelled",
        ):
            res = dict(st.get("result") or {})
            if st["state"] != "completed" or "error" in res:
                raise RuntimeError(
                    f"{model_id}: {st['state']}: {str(res.get('error'))[:500]}"
                )
            return res
        if time.time() - t0 > timeout:
            try:
                await mr.cancel_request(request_id=rid)
            except Exception:
                pass
            raise TimeoutError(f"{model_id}: no result after {timeout}s")


async def segment_frame(
    mr,
    model_id: str,
    image: np.ndarray,
    spec: Optional[Dict[str, Any]] = None,
    allowed_host: Optional[str] = None,
    runner: Optional[str] = None,
) -> np.ndarray:
    """Segment one 2D frame with a Model Runner service handle; returns uint16 labels.
    ``spec`` defaults to the curated one for ``model_id``; ``allowed_host`` restricts
    which result URLs are downloaded (see fetch_npy). ``runner`` names a non-default
    Model Runner service: its results are accepted only as URLs. Either way a result
    larger than the frame can need is refused before it is converted."""
    import asyncio

    spec = dict(spec or MODEL_SPECS[model_id])
    spec.setdefault("name", model_id)
    image = np.asarray(image)
    loop = asyncio.get_running_loop()

    async def run(img):
        inputs, shape = prepare_input(img, spec)
        res = await _infer_once(mr, model_id, inputs, allowed_host=allowed_host)
        if not res:
            raise ValueError(f"{model_id}: Model Runner returned no output.")
        key = spec["output"] if spec["output"] in res else next(iter(res))
        val = res[key]
        res = None
        sent = next(iter(inputs.values()))
        axes = list(spec.get("axes") or ["batch", "channel", "y", "x"])
        n = int(sent.shape[axes.index("y")] * sent.shape[axes.index("x")])
        cap = 2 * n * 8 + 2**20  # two float64 channels of the padded frame + header
        if isinstance(val, str):
            val = await loop.run_in_executor(None, fetch_npy, val, allowed_host, cap)
        elif runner is not None:
            raise ResultRefused(
                f"{runner} returned an inline result; only URL results are accepted "
                "from a non-default Model Runner."
            )
        elif not isinstance(val, np.ndarray):
            raise ResultRefused(
                f"{model_id}: Model Runner returned a {type(val).__name__}, not an array."
            )
        elif val.nbytes > cap:
            raise ResultRefused(
                f"{model_id}: the result is {val.nbytes} bytes, larger than the "
                f"{cap} bytes one frame can need; refused."
            )
        return output_to_labels(val, spec, shape)

    if "tile" not in spec:
        return await run(image)
    plan = tile_plan(image.shape, tuple(spec["tile"]))
    parts = []
    for p in plan:
        parts.append(
            await run(image[p["y0"] : p["y0"] + p["h"], p["x0"] : p["x0"] + p["w"]])
        )
    return stitch_tiles(parts, plan, image.shape)


def ctc_export(
    masks: List[np.ndarray],
    seg_of: Dict[Tuple[int, int], int],
    seg_parent: Dict[int, int],
    keep: Callable = lambda a: a,
) -> Tuple[List[np.ndarray], str, Dict[Tuple[int, int], int]]:
    """Cell Tracking Challenge result from per-object segment ids.

    seg_of maps (frame, mask label) -> tracker SEGMENT_ID (0 = none); seg_parent
    maps SEGMENT_ID -> parent SEGMENT_ID (0 = none). A segment that skips frames
    (gap closing) is split at each gap, the later piece taking the earlier one as
    parent, which is how the CTC format encodes a gap. Objects with no segment
    become single-frame tracks. Returns (relabelled masks, res_track.txt text,
    {(frame, label): CTC label}). ``keep`` is applied to each relabelled mask as it is
    made (e.g. scratch.put).
    """
    frames_of: Dict[int, List[int]] = {}
    nxt = max([s for s in seg_of.values()] + list(seg_parent) + [0]) + 1
    seg_of = dict(seg_of)
    for t, m in enumerate(masks):
        for lab in np.unique(m):
            if lab == 0:
                continue
            s = seg_of.get((t, int(lab)), 0)
            if not s:
                s = nxt
                nxt += 1
                seg_of[(t, int(lab))] = s
            frames_of.setdefault(s, []).append(t)
    # split each segment into runs of consecutive frames
    ctc_id: Dict[Tuple[int, int], int] = {}  # (segment, frame) -> ctc label
    first_id, last_id, rows = {}, {}, {}
    for s in sorted(frames_of):
        fr = sorted(set(frames_of[s]))
        runs = [[fr[0]]]
        for f in fr[1:]:
            (runs[-1].append(f) if f == runs[-1][-1] + 1 else runs.append([f]))
        prev = None
        for k, run in enumerate(runs):
            lid = s if k == 0 else nxt
            if k:
                nxt += 1
            for f in run:
                ctc_id[(s, f)] = lid
            rows[lid] = [
                run[0],
                run[-1],
                prev,
            ]  # parent of the first run is filled below
            prev = lid
            if k == 0:
                first_id[s] = lid
        last_id[s] = prev
    for s, fid in first_id.items():
        p = seg_parent.get(s, 0)
        rows[fid][2] = last_id.get(p, 0) if p else 0
    out = []
    label_map = {}
    for t, m in enumerate(masks):
        lut = np.zeros(int(m.max()) + 1, dtype=np.uint16)
        for lab in np.unique(m):
            if lab == 0:
                continue
            L = ctc_id[(seg_of[(t, int(lab))], t)]
            lut[lab] = L
            label_map[(t, int(lab))] = L
        out.append(keep(lut[m]))
    text = "".join(f"{L} {b} {e} {p or 0}\n" for L, (b, e, p) in sorted(rows.items()))
    return out, text, label_map
