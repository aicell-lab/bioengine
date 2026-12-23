"""Per-epoch validation scoring and best-checkpoint selection.

``start_training(select_best_by="instance_f1")`` asks a run to score its
validation split after EVERY epoch and to serve the epoch that scored best,
rather than the last epoch (Cellpose-SAM) or the lowest validation loss
(micro-SAM). Both backends use the pieces in this module, so the two cannot
disagree about what "the score" is.

THE SCORE IS WHAT ``infer`` WOULD RETURN. A best checkpoint chosen by one
pipeline and served by another is a checkpoint chosen for the wrong reason, so
the per-epoch scorer runs the serving path's own input coercion and inference
settings. Those are defined HERE and imported by the two runtimes, which is
what keeps them from drifting apart:

* micro-SAM: :func:`sam_image_format`, then micro-sam's
  ``automatic_instance_segmentation`` with default generate kwargs -- exactly
  ``RuntimeApp._auto_segment``.
* Cellpose: :func:`cellpose_hwc3` and :func:`cellpose_serve_eval_kwargs` --
  exactly ``CellposeRuntime._segment`` with no caller overrides.

THE METRIC is F1 at IoU >= 0.5, micro-averaged: true positives, false positives
and false negatives are pooled over the validation images before F1 is formed,
so one sparse image cannot outweigh a crowded one. That is the same pooling as
the cellpose worker's end-of-run ``instance_metrics``. At IoU >= 0.5 a match is
one-to-one (two predictions cannot both cover more than half of one object), so
counting the pairs above the threshold needs no assignment step.

This module imports numpy only; torch, cellpose and micro-sam are imported by
the callers that already need them.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

#: The values ``select_best_by`` accepts. ``None`` (the default) keeps each
#: backend's own checkpoint rule unchanged.
SELECT_BEST_BY_CHOICES = ("instance_f1",)

#: The IoU threshold of the per-epoch score.
SCORE_IOU = 0.5

#: The status fields a run with ``select_best_by`` writes. Named so a reader
#: (and a test) can check for them without repeating string literals.
FIELD_VAL_SCORES = "val_scores"
FIELD_BEST_EPOCH = "best_epoch"
FIELD_BEST_SCORE = "best_val_score"
FIELD_SELECT_BEST_BY = "select_best_by"


def validate_select_best_by(
    value: Optional[str], has_validation: bool
) -> Optional[str]:
    """Normalise the option, refusing what cannot be honoured.

    Refused rather than ignored, because a run that silently fell back to the
    last epoch would be indistinguishable in its status from one that selected.
    """
    if value is None:
        return None
    if value not in SELECT_BEST_BY_CHOICES:
        raise ValueError(
            f"Unknown select_best_by {value!r}. Choose from "
            f"{list(SELECT_BEST_BY_CHOICES)}, or leave it unset."
        )
    if not has_validation:
        raise ValueError(
            "select_best_by needs a validation split to score: pass val_images and "
            "val_labels, or a val_fraction that leaves at least one validation image."
        )
    return value


# --- the serving paths' input handling, shared ------------------------------


def sam_image_format(array: Any) -> np.ndarray:
    """Coerce input to HxWx3 uint8 RGB, as the SAM image encoder expects."""
    if not isinstance(array, np.ndarray):
        array = np.asarray(array)
    if array.ndim == 2:
        array = np.concatenate([array[..., None]] * 3, axis=-1)
    elif array.ndim == 3 and array.shape[0] == 3:
        array = np.transpose(array, [1, 2, 0])
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(
            f"Invalid input image of shape {array.shape}. Expected 2D (HxW) "
            "grayscale or 3-channel (HxWx3 / 3xHxW) RGB."
        )
    if array.dtype != np.uint8:
        array = array.astype("float32") - array.min(axis=(0, 1))
        denom = array.max(axis=(0, 1))
        denom[denom == 0] = 1.0
        array = (array / denom * 255).astype("uint8")
    return array


def cellpose_hwc3(array: Any) -> np.ndarray:
    """Coerce input to HxWx3 float32 (cellpose normalizes internally)."""
    if not isinstance(array, np.ndarray):
        array = np.asarray(array)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    elif array.ndim == 3:
        if array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3):
            array = np.transpose(array, (1, 2, 0))  # CHW -> HWC
        if array.shape[-1] == 1:
            array = np.concatenate([array, array, array], axis=-1)
        elif array.shape[-1] == 2:
            array = np.concatenate([array, array[..., :1]], axis=-1)
        array = array[..., :3]
    else:
        raise ValueError(
            f"Invalid input image of shape {array.shape}. Expected 2D (HxW) or "
            "3-channel (HxWx3 / 3xHxW)."
        )
    return array.astype(np.float32)


#: ``infer`` runs Cellpose in bfloat16 weights (cellpose 4's ``CellposeModel``
#: default, passed explicitly by the runtime), while training casts the net to
#: float32. The per-epoch scorer therefore scores a bfloat16 COPY of the net, so
#: its number is the one ``infer`` reproduces -- measured on a live run, scoring
#: the float32 net instead put the score 0.005 F1 away from what ``infer`` returned.
CELLPOSE_SERVE_BFLOAT16 = True

#: Match CellposeSAMWrapper's eval kwargs so served masks reproduce the exported
#: package's self-test output; diameter is cpsam's mean-diameter prior.
CELLPOSE_SERVE_DIAMETER = 30.0


def cellpose_serve_eval_kwargs() -> Dict[str, Any]:
    """The ``CellposeModel.eval`` kwargs ``infer`` uses when the caller overrides
    nothing. A fresh dict each call, so a caller's overrides cannot leak."""
    return dict(
        channels=[0, 0],
        channel_axis=None,
        diameter=CELLPOSE_SERVE_DIAMETER,
        flow_threshold=0.4,
        cellprob_threshold=0.0,
        stitch_threshold=0.0,
        batch_size=8,
        normalize=True,
        do_3D=False,
    )


# --- the score ---------------------------------------------------------------


def match_counts(gt: np.ndarray, pred: np.ndarray, iou: float = SCORE_IOU):
    """``(tp, fp, fn)`` for one image at IoU >= *iou* (one-to-one for iou >= 0.5)."""
    if iou < 0.5:
        raise ValueError("match_counts is only one-to-one for iou >= 0.5")
    gt = np.asarray(gt).astype(np.int64).ravel()
    pred = np.asarray(pred).astype(np.int64).ravel()
    if gt.shape != pred.shape:
        raise ValueError(f"label shapes differ: {gt.shape} vs {pred.shape}")
    gt_ids = np.unique(gt[gt > 0])
    pred_ids = np.unique(pred[pred > 0])
    if gt_ids.size == 0 or pred_ids.size == 0:
        return 0, int(pred_ids.size), int(gt_ids.size)
    both = (gt > 0) & (pred > 0)
    pairs, inter = np.unique(
        np.stack([gt[both], pred[both]]), axis=1, return_counts=True
    )
    g_area = dict(zip(*np.unique(gt[gt > 0], return_counts=True)))
    p_area = dict(zip(*np.unique(pred[pred > 0], return_counts=True)))
    tp = 0
    for (g, p), n in zip(pairs.T, inter):
        union = g_area[g] + p_area[p] - n
        if union > 0 and n / union >= iou:
            tp += 1
    return tp, int(pred_ids.size) - tp, int(gt_ids.size) - tp


def pooled_f1(
    gts: Sequence[np.ndarray], preds: Sequence[np.ndarray], iou: float = SCORE_IOU
) -> float:
    """Micro-averaged F1 over images (tp/fp/fn pooled first)."""
    if len(gts) != len(preds):
        raise ValueError(f"{len(gts)} ground truths but {len(preds)} predictions")
    tp = fp = fn = 0
    for g, p in zip(gts, preds):
        a, b, c = match_counts(g, p, iou)
        tp, fp, fn = tp + a, fp + b, fn + c
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom else 0.0


class BestTracker:
    """One score per epoch, and which epoch is best so far.

    Ties keep the EARLIER epoch: an equal score later on is not an improvement,
    and keeping the earlier one means a flat curve never rewrites the best
    checkpoint for nothing.
    """

    def __init__(self) -> None:
        self.scores: List[Optional[float]] = []
        self.best_epoch: Optional[int] = None
        self.best_score: Optional[float] = None

    def observe(self, score: Optional[float]) -> bool:
        """Record the next epoch's score; True when it is the new best."""
        self.scores.append(None if score is None else float(score))
        if score is None:
            return False
        if self.best_score is None or score > self.best_score:
            self.best_score = float(score)
            self.best_epoch = len(self.scores) - 1
            return True
        return False

    def status_fields(self, select_best_by: str) -> Dict[str, Any]:
        return {
            FIELD_SELECT_BEST_BY: select_best_by,
            FIELD_VAL_SCORES: list(self.scores),
            FIELD_BEST_EPOCH: self.best_epoch,
            FIELD_BEST_SCORE: self.best_score,
        }


def read_pairs(image_files: Iterable[str], label_files: Iterable[str], reader):
    """Load validation images and squeezed int32 labels with *reader*."""
    imgs = [np.asarray(reader(f)) for f in image_files]
    gts = [np.squeeze(np.asarray(reader(f))).astype(np.int32) for f in label_files]
    return imgs, gts
