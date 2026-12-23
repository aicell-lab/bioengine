"""Cellpose (cpsam / cpdino) fine-tuning subprocess.

Launched by ``CellposeRuntime.train`` as ``python train_worker_cellpose.py
<session_id>`` so training runs in a child process — the OS reclaims all
training VRAM when it exits, keeping the runtime replica's serving state clean.
Reads the materialized TIFF-pair paths + hyperparameters from the session dir
(written by the entry via ``training.materialize_pairs``), runs
``cellpose.train.train_seg`` on the raw Cellpose Transformer (``model.net``) —
the base is picked from the session's ``model_type`` (cpsam or a cpdino variant) —
and writes the terminal status. Runs in the CellposeRuntime pip env (cellpose /
numpy-1.x installed).

``train_seg`` with ``save_path=<session_dir>, model_name='model'`` writes the
fine-tuned net to ``<session_dir>/models/model`` — the cellpose checkpoint layout
``training.checkpoint_path`` expects for a 'cellpose'-backend session.
"""

import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path

import epoch_progress
import training
import val_select


def _measure_diameters(label_files):
    """Min/max/median cell diameter over the training label masks, using cellpose's
    own per-ROI definition (equivalent-circle diameter 2*sqrt(area/pi), area = pixel
    count) — so the median equals what ``cellpose.utils.diameters`` would report and
    is the right value to rescale inference to. Returns None if no labelled objects
    are found. Rescaling stays OFF during training (Cellpose-SAM paper); this only
    records the size the model was trained at."""
    import numpy as np
    from cellpose import io as cpio

    diams = []
    for lf in label_files:
        lbl = np.squeeze(np.asarray(cpio.imread(lf)))
        if lbl.ndim != 2:
            continue
        _ids, counts = np.unique(lbl[lbl > 0], return_counts=True)
        if counts.size:
            diams.extend((2.0 * np.sqrt(counts / np.pi)).tolist())
    if not diams:
        return None
    a = np.asarray(diams, dtype=float)
    return {"min": float(a.min()), "max": float(a.max()), "median": float(np.median(a))}


def _loss_list(x):
    """Coerce train_seg's returned per-epoch losses to a plain list of floats
    (None preserved for skipped-validation epochs); [] if not array-like."""
    import numpy as np

    if x is None:
        return []
    try:
        return [None if v is None else float(v) for v in np.asarray(x).ravel().tolist()]
    except Exception:
        return []


def _safe_div(num, den):
    return float(num) / float(den) if den else 0.0


def _pixel_scores(gts, preds):
    """Foreground/background scorecard pooled over the validation split: any
    labelled pixel is foreground, 0 is background. NOT an instance metric — a
    high iou here says nothing about whether touching cells were separated,
    which is what the instance metrics answer."""
    import numpy as np

    tp = fp = fn = tn = 0
    for gt, pred in zip(gts, preds):
        g, p = gt > 0, pred > 0
        tp += int(np.count_nonzero(g & p))
        fp += int(np.count_nonzero(~g & p))
        fn += int(np.count_nonzero(g & ~p))
        tn += int(np.count_nonzero(~g & ~p))
    precision, recall = _safe_div(tp, tp + fp), _safe_div(tp, tp + fn)
    return {
        "pixel_accuracy": _safe_div(tp + tn, tp + tn + fp + fn),
        "precision": precision,
        "recall": recall,
        "f1": _safe_div(2 * precision * recall, precision + recall),
        "iou": _safe_div(tp, tp + fp + fn),
    }


def _instance_scores(gts, preds, thresholds):
    """Instance AP and F1 per IoU threshold, via cellpose's Hungarian matching.
    AP is averaged over images (nanmean — an image cellpose scores as NaN drops
    out); F1 is micro-averaged, pooling tp/fp/fn over images, so one sparse image
    cannot outweigh a crowded one."""
    import numpy as np
    from cellpose import metrics as cpmetrics

    thr = list(thresholds)
    ap, tp, fp, fn = (
        np.atleast_2d(np.asarray(x, dtype=float))
        for x in cpmetrics.average_precision(gts, preds, threshold=thr)
    )
    out = {"thresholds": thr, "mean_ap": {}, "f1": {}, "tp": {}, "fp": {}, "fn": {}}
    for i, t in enumerate(thr):
        key = str(t)
        s_tp, s_fp, s_fn = tp[:, i].sum(), fp[:, i].sum(), fn[:, i].sum()
        precision, recall = _safe_div(s_tp, s_tp + s_fp), _safe_div(s_tp, s_tp + s_fn)
        out["mean_ap"][key] = float(np.nanmean(ap[:, i]))
        out["f1"][key] = _safe_div(2 * precision * recall, precision + recall)
        out["tp"][key], out["fp"][key], out["fn"][key] = int(s_tp), int(s_fp), int(s_fn)
    return out


def _evaluate_validation(
    model, val_image_files, val_label_files, want_pixel, want_instance
):
    """Score the fine-tuned net on the validation split, returning
    ``(pixel_metrics, instance_metrics)`` — each None when not requested and
    ``{"error": ...}`` when it could not be computed. One inference pass feeds
    both families, so asking for both costs the same forward passes as either
    alone. Best-effort throughout: a run that produced a checkpoint must not be
    reported FAILED because a metric could not be scored."""
    import numpy as np
    from cellpose import io as cpio

    if not (want_pixel or want_instance):
        return None, None

    def both(value):
        return (value if want_pixel else None), (value if want_instance else None)

    if not val_image_files or not val_label_files:
        return both({"error": "needs validation data (val_images/val_labels)"})
    try:
        imgs = [np.asarray(cpio.imread(f)) for f in val_image_files]
        gts = [
            np.squeeze(np.asarray(cpio.imread(f))).astype(np.int32)
            for f in val_label_files
        ]
        preds = [
            np.asarray(m).astype(np.int32)
            for m in model.eval(imgs, normalize=True, rescale=False)[0]
        ]
    except Exception as exc:
        return both({"error": f"validation inference failed: {str(exc)[:240]}"})

    counts = {
        "n_val": len(gts),
        "n_true": sum(int(g.max()) for g in gts),
        "n_pred": sum(int(p.max()) for p in preds),
    }
    pixel = instance = None
    if want_pixel:
        try:
            pixel = dict(counts, **_pixel_scores(gts, preds))
        except Exception as exc:
            pixel = {"error": str(exc)[:300]}
    if want_instance:
        try:
            instance = dict(
                counts, **_instance_scores(gts, preds, training.INSTANCE_IOU_THRESHOLDS)
            )
        except Exception as exc:
            instance = {"error": str(exc)[:300]}
    return pixel, instance


# --- How a requested epoch maps onto cellpose epochs ------------------------
#
# train_seg warms the learning rate up over its first TEN EPOCHS,
# ``LR = np.linspace(0, learning_rate, 10)`` (cellpose/train.py:412 at 4.2.1.1),
# whatever an epoch's size. Passing a small requested n_epochs straight through
# therefore spends the whole run in warm-up: at the default 5, epoch 0 trains at
# lr 0, the last at 4/9 of the requested rate, and the requested rate is never
# reached. The requested work is instead re-expressed as MORE, SHORTER cellpose
# epochs (``nimg_per_epoch``), so the warm-up is a bounded fraction of the run,
# while the total number of images trained on stays as close as possible to
# n_epochs x n_train. The per-epoch curve is folded back afterwards, so callers
# still see exactly n_epochs epochs.
#
# A split epoch is no longer one pass over the data. Once nimg_per_epoch differs
# from n_train, train_seg draws each cellpose epoch's images WITH replacement
# (``np.random.choice``, cellpose/train.py:444), so in one requested epoch of
# about n_train draws roughly 1/e (~37%) of the training images go unseen, and
# others are seen twice. Over the whole run every image is still drawn about
# n_epochs times on average.
CELLPOSE_WARMUP_EPOCHS = 10
# At least this many cellpose epochs, so the warm-up is at most 10/50 = 20%.
CELLPOSE_MIN_EPOCHS = 50
# Never more than this when the run had to be split. Above 99 epochs train_seg
# switches on an end-of-run learning-rate decay (``elif n_epochs > 99``), and
# from 100 it writes intermediate checkpoints (``save_every=100``), which would
# break "a truncated run never checkpoints". A caller who asks for that many
# epochs gets it unsplit, as before.
CELLPOSE_MAX_SPLIT_EPOCHS = 99
# How far the images per requested epoch may drift from n_train when splitting.
CELLPOSE_WORK_TOLERANCE = 0.25


def cellpose_schedule(n_epochs, n_train):
    """``(k, nimg_per_epoch)``: run ``n_epochs * k`` cellpose epochs of
    ``nimg_per_epoch`` images each. ``(1, None)`` means unchanged — cellpose's
    own one-pass-over-the-data epoch.

    An epoch holds a whole number of images, so ``k * nimg_per_epoch`` (images
    per requested epoch) can only approximate n_train. The choice, in order:

    1. stay within CELLPOSE_WORK_TOLERANCE of n_train images per requested
       epoch — ``k == 1`` is always exact, so there is always a candidate;
    2. reach CELLPOSE_MIN_EPOCHS cellpose epochs, or get as close as the data
       allows: an epoch cannot hold less than one image, so a dataset smaller
       than ``CELLPOSE_MIN_EPOCHS / n_epochs`` is split into one-image epochs
       and the warm-up takes a larger share (the requested rate is still reached
       whenever ``n_epochs * n_train >= CELLPOSE_WARMUP_EPOCHS``);
    3. the fewest images missed, then the smaller k.

    Never more than CELLPOSE_MAX_SPLIT_EPOCHS cellpose epochs.
    """
    n_epochs, n_train = int(n_epochs), int(n_train)
    if n_epochs <= 0 or n_train <= 0 or n_epochs >= CELLPOSE_MIN_EPOCHS:
        return 1, None
    k_lo = -(-CELLPOSE_MIN_EPOCHS // n_epochs)
    k_hi = min(CELLPOSE_MAX_SPLIT_EPOCHS // n_epochs, n_train)
    best = None
    for k in range(1, k_hi + 1):
        per_epoch = max(1, round(n_train / k))
        miss = abs(k * per_epoch - n_train)
        score = (
            miss > CELLPOSE_WORK_TOLERANCE * n_train,
            max(0, k_lo - k),
            miss,
            k,
        )
        if best is None or score < best[0]:
            best = (score, k, per_epoch)
    _score, k, per_epoch = best
    return (1, None) if k == 1 else (k, per_epoch)


def fold_epochs(losses, k, how):
    """Fold a per-cellpose-epoch curve into one value per requested epoch.

    ``how='mean'`` for the training loss: every cellpose epoch holds the same
    number of images and train_seg divides each by that number, so the mean of k
    of them is exactly the per-image loss over the requested epoch — the same
    number EpochLossTracker computes live with a k-times-larger boundary.
    ``how='last'`` for the validation loss: the last cellpose epoch in the group
    that validated (None entries did not), or None when none did. A trailing
    partial group (a run that ended early) is dropped, as it is not an epoch.

    That validation value is NOT measured at the end of its requested epoch.
    train_seg validates only at ``iepoch == 5 or iepoch % 10 == 0``, so with
    k = 10 requested epoch i reports the loss taken after cellpose epoch 10*i
    (epoch 0 after cellpose epoch 5), i.e. near the START of epoch i. With
    k < 10 some requested epochs contain no validated cellpose epoch and report
    None, exactly as an unvalidated epoch did before the split.
    """
    if k <= 1:
        return list(losses)
    out = []
    for start in range(0, len(losses) - k + 1, k):
        group = losses[start : start + k]
        if how == "mean":
            vals = [v for v in group if v is not None]
            out.append(sum(vals) / len(vals) if len(vals) == len(group) else None)
        else:
            vals = [v for v in group if v is not None]
            out.append(vals[-1] if vals else None)
    return out


def _heartbeat(session_id: str, stop: threading.Event, interval: float = 60.0) -> None:
    """Refresh status.json's ``updated_at`` while train_seg runs, so a long epoch
    doesn't trip the stale-window check (get_status marks TRAINING → STOPPED after
    STATUS_STALE_SECONDS of no update). Carries no ``status`` so the refresh lands
    even under a sticky terminal record, keeping a live orphan visibly live."""
    while not stop.wait(interval):
        training.write_status_best_effort(session_id)


# Every epoch reports, because the curve is recomputed from cellpose's own per-batch
# terms rather than read from its log. Declared to the client so a consumer knows
# whether a gap is expected; cellpose's own per-epoch LOG line is far sparser
# (`if iepoch == 5 or iepoch % 10 == 0` in cellpose/train.py at 4.2.1.1, so a
# 5-epoch run logs epoch 0 and nothing else), which is exactly why the log is not
# the source here.
EPOCH_REPORT_CADENCE = "every epoch"


def terminal_epoch_fields(ok, loss_basis, live_curve, n_epochs):
    """``(n_epochs_completed, n_epochs_completed_basis)`` for the TERMINAL write.

    A function rather than an inline conditional because it encodes a decision,
    and a decision that cannot be tested gets reverted by accident. It used to be
    inline and it was wrong: the terminal write overwrote the live count with the
    REQUESTED total under the basis ``floor_if_completed``, so a run the page had
    been showing real progress for lost that claim at the moment it succeeded —
    the page makes no claim for any basis but ``measured``.

    The rule: a counted curve that RECONCILES against train_seg's own returned
    curve is observed and checked, so it is reported as ``measured`` with the
    count actually observed — which is also the truer number if cellpose ended
    early. Anything short of reconciled falls back to the floor, and why stays
    visible in ``epoch_loss_basis`` instead of being smuggled into this field.
    """
    if not ok:
        return None, None
    if loss_basis == epoch_progress.BASIS_MEASURED and live_curve:
        return len(live_curve), "measured"
    return n_epochs, "floor_if_completed"


def _publish_epoch(session_id: str, has_val: bool):
    """A tracker callback that writes the growing curve into status.json.

    Validation loss is deliberately absent from a live entry: cellpose only
    validates on its own hardcoded cadence, so most epochs have no validation
    number, and the off-cadence ones carry the initialised 0.0 rather than a
    measurement. A real segmentation loss is never exactly 0.0, so publishing that
    would drag a loss curve to the axis three epochs out of four. The authoritative
    test curve is reconciled in at the end instead.
    """

    def on_epoch(n_completed: int, curve):
        try:
            training.write_status_best_effort(
                session_id,
                epochs=[
                    {"epoch": i, "train_loss": float(v), "val_loss": None}
                    for i, v in enumerate(curve)
                ],
                last_reported_epoch=n_completed - 1,
                n_epochs_completed=n_completed,
                # WITHOUT THIS THE UI SHOWS NOTHING. The page refuses to claim
                # any progress unless the basis is exactly "measured" —
                # `epochProgressOf` in the Colab page's trainingProgress.ts
                # returns {kind: 'none'} for a missing basis, which is what an
                # earlier version of this writer produced: a count the page was
                # right to ignore, because an unlabelled number could have been
                # inferred from anything.
                #
                # "measured" is the honest label here and not a convenience: the
                # count is epochs the hook watched CLOSE, one callback per epoch
                # boundary, not a fraction of elapsed time and not the requested
                # total assumed to have happened.
                n_epochs_completed_basis="measured",
            )
        except Exception:
            # Progress reporting must never be able to fail a training run.
            pass

    return on_epoch


def _surface_cellpose_logs() -> None:
    """Route cellpose's per-epoch train/test-loss trace to stdout so the subprocess
    redirect captures it (into train.log / the session record). cellpose attaches a
    NullHandler and its loggers sit at NOTSET, so the effective level resolves to root
    WARNING and its INFO per-epoch records are never emitted; because a handler IS
    present, logging.lastResort never fires either, so even WARNING/ERROR are swallowed.
    Setting the level + adding an explicit stdout handler is immune to root-handler
    state (unlike basicConfig) and has no filesystem side effect (unlike
    cellpose.io.logger_setup, which mkdirs ~/.cellpose and clears handlers)."""
    lg = logging.getLogger("cellpose")
    lg.setLevel(logging.INFO)
    if not any(isinstance(h, logging.StreamHandler) for h in lg.handlers):
        lg.addHandler(logging.StreamHandler(sys.stdout))


def refuse_ignore_mask(session_id: str) -> None:
    """Refuse a run whose data carries an ignore mask.

    ``train_seg`` (cellpose 4.2.1.1) reduces its flow and cell-probability
    losses over every pixel, reads labels from files, and has no loss or
    per-pixel weight hook, so it would train every unannotated pixel as
    background. ``materialize_pairs`` already refuses such a run for this
    backend before any GPU is claimed; this is the same check at the last point
    before training, so a mask cannot be dropped silently whatever route the
    data took here."""
    if training.read_ignore_manifest(session_id) is not None:
        raise training.IgnoreMaskRefused(
            training.REFUSAL_FEATURE_UNSUPPORTED,
            "the training data carries an ignore mask, and the cellpose "
            "trainer cannot exclude unannotated pixels from its loss.",
        )


class BestEpochSelector:
    """``select_best_by`` for cellpose: score each requested epoch, keep the best.

    WHERE IT RUNS. ``train_seg`` has no per-epoch callback, so this rides the
    one boundary signal the worker already has: ``EpochLossTracker`` closes a
    requested epoch when the NEXT training batch's loss is computed (or, for the
    last epoch, when the hook is closed after ``train_seg`` returns). At that
    moment the previous batch's optimizer step is done and the next one's is not,
    so the net holds exactly the end-of-epoch weights.

    IN THE SERVING PRECISION. Training runs the net in float32; ``infer`` loads
    the checkpoint in bfloat16 (``val_select.CELLPOSE_SERVE_BFLOAT16``). Given a
    ``serve_dtype``, scoring copies the current weights into a second net of that
    dtype and evaluates THAT, under ``torch.no_grad`` in eval mode, so the score
    is the one ``infer`` reproduces and the training net is never touched. The
    copy is made once and refreshed every epoch (one extra bfloat16 net on the
    GPU, about 0.6 GB for cpsam).

    WHAT IT KEEPS. Only the best epoch's weights, as one CPU copy of the state
    dict (about one checkpoint's size). Writing every epoch to disk was rejected
    for the same reason ``epoch_progress`` rejects ``save_every``: a cpsam
    checkpoint is about 1.2 GB.
    """

    def __init__(
        self, model, net, val_images, val_labels, torch_mod, reader, serve_dtype=None
    ):
        self._model = model
        self._net = net
        self._torch = torch_mod
        self._serve_dtype = serve_dtype
        self._serve_net = None
        self.imgs, self.gts = val_select.read_pairs(val_images, val_labels, reader)
        self.tracker = val_select.BestTracker()
        self.best_state = None
        self.errors = []

    def _scoring_net(self):
        """The net to evaluate: the training net itself, or (with ``serve_dtype``)
        a copy in the serving dtype holding the training net's current weights."""
        if self._serve_dtype is None:
            return self._net
        if self._serve_net is None:
            import copy

            self._serve_net = copy.deepcopy(self._net)
            if hasattr(self._serve_net, "dtype"):
                self._serve_net.dtype = self._serve_dtype
            self._serve_net.to(self._serve_dtype)
            self._serve_net.requires_grad_(False)
        self._serve_net.load_state_dict(self._net.state_dict())  # copies + casts
        return self._serve_net

    def predict(self):
        """Masks for the validation images, through the serving path's settings."""
        import numpy as np

        net = self._scoring_net()
        was_training = net.training
        trained_net = self._model.net
        net.eval()
        self._model.net = net
        try:
            with self._torch.no_grad():
                masks = self._model.eval(
                    [val_select.cellpose_hwc3(im) for im in self.imgs],
                    **val_select.cellpose_serve_eval_kwargs(),
                )[0]
        finally:
            self._model.net = trained_net
            if was_training:
                net.train()
        return [np.asarray(m).astype(np.int32) for m in masks]

    def score(self):
        return val_select.pooled_f1(self.gts, self.predict())

    def on_epoch(self, _n_completed, _curve):
        try:
            value = self.score()
        except Exception as exc:  # recorded, never fatal mid-run
            value = None
            self.errors.append(f"epoch {len(self.tracker.scores)}: {str(exc)[:200]}")
        if self.tracker.observe(value):
            self.best_state = {
                k: v.detach().to("cpu", copy=True)
                for k, v in self._net.state_dict().items()
            }

    def finish(self, checkpoint):
        """Make *checkpoint* hold the best epoch. Returns True when it changed.

        The last epoch's weights are kept beside it as ``<name>_last``, so the
        unselected model is not lost. Afterwards the in-memory net holds the best
        weights too, so the end-of-run metrics describe the checkpoint served."""
        last = len(self.tracker.scores) - 1
        best = self.tracker.best_epoch
        if best is None or self.best_state is None or best == last:
            return False
        checkpoint = Path(checkpoint)
        os.replace(checkpoint, checkpoint.with_name(checkpoint.name + "_last"))
        tmp = checkpoint.with_name(checkpoint.name + ".best.tmp")
        self._torch.save(self.best_state, tmp)
        os.replace(tmp, checkpoint)
        self._net.load_state_dict(
            {
                k: v.to(next(self._net.parameters()).device)
                for k, v in self.best_state.items()
            }
        )
        return True

    def status_fields(self, select_best_by):
        out = self.tracker.status_fields(select_best_by)
        if self.errors:
            out["val_score_errors"] = self.errors[-10:]
        return out


def main(session_id: str) -> None:
    import torch
    from cellpose import models as cpmodels
    from cellpose.train import train_seg

    _surface_cellpose_logs()

    p = training.read_training_params(session_id)
    sdir = training.session_dir(session_id)
    gpu = torch.cuda.is_available()
    # Re-check here, before any GPU time is spent: the entry already validated,
    # but failing a bad selection after a full training run would be the worst
    # moment to discover it.
    metrics_requested = training.validate_metrics(p.get("metrics"))

    # Live progress, recomputed from cellpose's own per-batch loss terms. Installed
    # before train_seg runs so epoch 0 is captured. nimg_per_epoch is not guessed:
    # cellpose resolves it as `nimg if nimg_per_epoch is None else nimg_per_epoch`
    # (cellpose/train.py:408 at 4.2.1.1) and this call passes none, so it is the
    # training-image count. Getting it wrong would move every epoch boundary — and
    # would be caught at the end by the reconciliation rather than published.
    #
    # THIS IS THE COUNT BEFORE cellpose's `min_train_masks` FILTER, which re-sets
    # nimg after dropping images with too few masks (train.py:264-281). It is
    # correct today only because three things hold together: materialise_pairs
    # already drops empty-label pairs, this call passes min_train_masks=1, and no
    # caller can raise that. Add a min_train_masks parameter and every live epoch
    # boundary moves, with only the end-of-run reconciliation to notice — so if
    # that parameter ever appears, this count has to come from the filtered set.
    #
    # When the run is split into k cellpose epochs per requested epoch (see
    # cellpose_schedule), the count IS passed, so a requested epoch is exactly
    # k * cp_nimg_per_epoch images and the boundary no longer rests on the
    # unfiltered count; the tracker then counts requested epochs directly.
    n_train = len(p.get("train_images") or [])
    k, cp_nimg_per_epoch = cellpose_schedule(p["n_epochs"], n_train)
    cp_n_epochs = p["n_epochs"] * k
    print(
        f"cellpose schedule: requested n_epochs={p['n_epochs']}, n_train={n_train}"
        f" -> {cp_n_epochs} cellpose epochs of nimg_per_epoch={cp_nimg_per_epoch}"
        f" ({k} per requested epoch)",
        flush=True,
    )
    select_best_by = p.get("select_best_by")
    publish = (
        _publish_epoch(session_id, bool(p.get("val_images")))
        if "loss" in metrics_requested
        else None
    )
    # The selector needs the model, which does not exist yet; the tracker is
    # built now so epoch 0 is captured, and calls whatever is in this slot.
    selector_slot = []

    def on_epoch(n_completed, curve):
        if publish is not None:
            publish(n_completed, curve)
        if selector_slot:
            selector_slot[0].on_epoch(n_completed, curve)
            training.write_status_best_effort(
                session_id, **selector_slot[0].status_fields(select_best_by)
            )

    tracker = epoch_progress.EpochLossTracker(
        nimg_per_epoch=(
            max(1, n_train) if cp_nimg_per_epoch is None else k * cp_nimg_per_epoch
        ),
        on_epoch=on_epoch if (publish is not None or select_best_by) else None,
    )
    # None when the anchors are absent — a later cellpose that renames a loss
    # function, or no torch. Nothing is patched then and no progress is claimed: a
    # wrong number is worse than no number.
    hook = epoch_progress.install_cellpose_hook(tracker)
    training.write_status(
        session_id,
        status="TRAINING",
        message="training started",
        epochs=[],
        last_reported_epoch=None,
        epoch_report_cadence=EPOCH_REPORT_CADENCE,
        n_epochs=p["n_epochs"],
        # What train_seg is actually asked to run, so a reader of cellpose's own
        # log (whose epoch numbers are cellpose epochs) can map it back.
        cellpose_n_epochs=cp_n_epochs,
        cellpose_nimg_per_epoch=cp_nimg_per_epoch,
    )
    stop = threading.Event()
    heartbeat = threading.Thread(
        target=_heartbeat, args=(session_id, stop), daemon=True
    )
    heartbeat.start()

    try:
        refuse_ignore_mask(session_id)
        resume = p.get("checkpoint_path")
        if resume:
            # A fine-tuned checkpoint carries its architecture — cellpose
            # auto-detects the backbone (cpsam or cpdino) from it.
            model = cpmodels.CellposeModel(gpu=gpu, pretrained_model=resume)
        else:
            base = training.cellpose_base_model(p.get("model_type", "cpsam"))
            model = cpmodels.CellposeModel(gpu=gpu, pretrained_model=base)
        net = model.net
        # bf16 precision is insufficient for weight updates at lr<=1e-4; train and
        # save in float32 (matches cellpose-finetuning's train_seg_with_callbacks).
        if net.dtype == torch.bfloat16:
            net.dtype = torch.float32
            net.to(torch.float32)
        if select_best_by:
            # Refused rather than ignored: without the hook nothing would ever
            # be scored, and the run would serve its last epoch while claiming
            # to have selected.
            if hook is None:
                raise RuntimeError(
                    "select_best_by needs the per-epoch boundary hook, which this "
                    "cellpose version does not expose; nothing was trained."
                )
            if not p.get("val_images") or not p.get("val_labels"):
                raise ValueError(
                    "select_best_by needs validation images; this run has none."
                )
            from cellpose import io as cpio

            selector_slot.append(
                BestEpochSelector(
                    model,
                    net,
                    p["val_images"],
                    p["val_labels"],
                    torch,
                    cpio.imread,
                    serve_dtype=(
                        torch.bfloat16
                        if val_select.CELLPOSE_SERVE_BFLOAT16
                        else torch.float32
                    ),
                )
            )

        result = train_seg(
            net,
            train_files=p["train_images"],
            train_labels_files=p["train_labels"],
            test_files=p["val_images"],
            test_labels_files=p["val_labels"],
            save_path=str(sdir),
            model_name="model",
            n_epochs=cp_n_epochs,
            nimg_per_epoch=cp_nimg_per_epoch,
            learning_rate=p["learning_rate"],
            weight_decay=p.get("weight_decay", 0.1),
            batch_size=p.get("batch_size", 1),
            min_train_masks=p.get("min_train_masks", 1),
            # None keeps cellpose's own per-backbone default: 256 for cpsam,
            # 384 for cpdino. cpsam rejects any other value outright.
            bsize=p.get("train_tile_size"),
            normalize=True,
            rescale=False,
        )
        stop.set()
        # Flush the batch still pending: a batch is only complete once the NEXT seg
        # call arrives, so without this the final epoch never closes and the live
        # curve comes up one epoch short of train_seg's. Only on the success path —
        # flushing after a failure would publish a partial epoch as an epoch.
        if hook is not None:
            hook.close()
        # Stock train_seg returns (model_path, train_losses, test_losses); capture
        # defensively so a signature change can't break the run.
        train_losses, test_losses = [], []
        if (
            "loss" in metrics_requested
            and isinstance(result, (tuple, list))
            and len(result) >= 3
        ):
            train_losses, test_losses = _loss_list(result[1]), _loss_list(result[2])
            # Stock train_seg validates under a HARDCODED cadence guard — not a
            # configurable interval: `if iepoch == 5 or iepoch % 10 == 0` in
            # cellpose/train.py at 4.2.1.1, with no parameter to change it. Off-cadence
            # epochs keep the initialised 0.0, so a real segmentation test loss is
            # never exactly 0.0 and those surface as null — a consumer must not read a
            # non-validated epoch as a test loss of 0.0 (verified on deNBI: a 4-epoch
            # run gave [11.05, 0, 0, 0] = validated at epoch 0 only, which is that
            # guard matching 0 % 10 and nothing else).
            test_losses = [
                None if (v is not None and v == 0.0) else v for v in test_losses
            ]
            # Back to one value per REQUESTED epoch (a no-op when k == 1), so the
            # reconciliation below compares like with like and every consumer of
            # status.json keeps seeing n_epochs entries.
            train_losses = fold_epochs(train_losses, k, "mean")
            test_losses = fold_epochs(test_losses, k, "last")
        ok = training.checkpoint_path(session_id).exists()
        selection = {}
        if ok and selector_slot:
            sel = selector_slot[0]
            changed = sel.finish(training.checkpoint_path(session_id))
            selection = sel.status_fields(select_best_by)
            print(
                f"select_best_by={select_best_by}: val_scores={sel.tracker.scores} "
                f"best_epoch={sel.tracker.best_epoch} "
                f"({'checkpoint replaced by best epoch' if changed else 'last epoch is best'})",
                flush=True,
            )
        cell_diameters = None
        pixel_metrics = instance_metrics = None
        if ok:
            try:
                cell_diameters = _measure_diameters(p.get("train_labels") or [])
            except Exception:
                cell_diameters = None
            pixel_metrics, instance_metrics = _evaluate_validation(
                model,
                p.get("val_images"),
                p.get("val_labels"),
                want_pixel="pixel" in metrics_requested,
                want_instance="instance" in metrics_requested,
            )
        # train_seg has no early stopping and only checkpoints after the full
        # range(n_epochs) loop, so a COMPLETED cellpose run ran exactly the
        # requested epochs; a truncated run never checkpoints → never COMPLETED.
        # Hence the count is a floor guaranteed only by COMPLETED, not a measured
        # value (basis="floor_if_completed") — cellpose exposes no per-epoch counter.
        # The live curve is RECONCILED against train_seg's own return rather than
        # trusted. `measured` means the two agree to within a float-association
        # tolerance; `measured_unreconciled` means they do not, and the curve written
        # below — the authoritative one — is what a reader should use. Publishing an
        # unchecked curve as measured is the failure this avoids.
        live_curve = list(tracker.epoch_losses)
        loss_basis = epoch_progress.agreement(live_curve, train_losses)
        # Placed after ALL THREE inputs exist: `ok` (did a checkpoint appear),
        # `live_curve` and `loss_basis`. An earlier edit of mine put this call
        # above `live_curve` and it would have raised NameError on every run.
        _terminal_completed, _terminal_basis = terminal_epoch_fields(
            ok, loss_basis, live_curve, p["n_epochs"]
        )
        final_epochs = [
            {
                "epoch": i,
                "train_loss": float(train_losses[i]),
                # Already nulled where cellpose did not validate, above.
                "val_loss": (test_losses[i] if i < len(test_losses) else None),
            }
            for i in range(len(train_losses))
        ]
        training.write_status(
            session_id,
            status="COMPLETED" if ok else "FAILED",
            message=(
                "checkpoint saved"
                if ok
                else "training finished but no checkpoint was produced"
            ),
            end_time=time.time(),
            terminated_by="child",
            epoch_loss_basis=loss_basis,
            # Only when there IS a final curve: write_status merges, so an empty list
            # here would erase the live one a reader may already have seen.
            **({"epochs": final_epochs} if final_epochs else {}),
            # THE TERMINAL WRITE MUST NOT DOWNGRADE A MEASURED COUNT. It used to
            # overwrite the live count with the REQUESTED total under the basis
            # "floor_if_completed", so a run that the page had been showing real
            # progress for lost that claim at the moment it succeeded.
            #
            # The rule: a counted curve that reconciles against train_seg's own
            # returned curve is both observed AND checked, so it is reported as
            # `measured` with the count that was actually observed — which is the
            # truer number anyway if cellpose ended early. Anything less than
            # reconciled falls back to the floor, and the reason stays visible in
            # `epoch_loss_basis` rather than being smuggled into this field.
            n_epochs_completed=_terminal_completed,
            n_epochs_completed_basis=_terminal_basis,
            cell_diameters=cell_diameters,
            metrics_requested=metrics_requested,
            train_losses=train_losses,
            test_losses=test_losses,
            pixel_metrics=pixel_metrics,
            instance_metrics=instance_metrics,
            **selection,
        )
    except Exception as e:
        stop.set()
        training.write_status(
            session_id,
            status="FAILED",
            message=str(e)[:800],
            traceback=traceback.format_exc()[-2500:],
            end_time=time.time(),
            terminated_by="child",
        )
        raise


if __name__ == "__main__":
    main(sys.argv[1])
