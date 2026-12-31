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
import sys
import threading
import time
import traceback

import epoch_progress
import training
import training_length
from training_length import (  # noqa: F401  (this file's own names for them)
    CELLPOSE_MAX_SPLIT_EPOCHS,
    CELLPOSE_WARMUP_EPOCHS,
    CELLPOSE_WORK_TOLERANCE,
    cellpose_schedule,
)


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
    model,
    val_image_files,
    val_label_files,
    want_pixel,
    want_instance,
    on_training_images=False,
):
    """Score the fine-tuned net on the validation split, returning
    ``(pixel_metrics, instance_metrics)`` — each None when not requested and
    ``{"error": ...}`` when it could not be computed. One inference pass feeds
    both families, so asking for both costs the same forward passes as either
    alone. Best-effort throughout: a run that produced a checkpoint must not be
    reported FAILED because a metric could not be scored."""
    if not (want_pixel or want_instance):
        return None, None

    def both(value):
        return (value if want_pixel else None), (value if want_instance else None)

    if on_training_images or not val_image_files or not val_label_files:
        return both({"error": "needs validation data (val_images/val_labels)"})
    import numpy as np
    from cellpose import io as cpio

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


def finds_nothing(model, image_files, label_files, most=3):
    """A sentence if the finished model finds no object at all in training images whose
    masks hold some, else None. The loss does not show such a collapse. The images with
    the most objects are looked at, *most* of them."""
    import numpy as np
    from cellpose import io as cpio

    n = [int(len(np.unique(np.asarray(cpio.imread(f)))) - 1) for f in label_files[:200]]
    order = sorted(range(len(n)), key=lambda i: -n[i])[:most]
    if not order or not n[order[0]]:
        return None
    images = [np.asarray(cpio.imread(image_files[i])) for i in order]
    # One tile at a time: a look at the model must not need more of the card than its
    # training did, or a card that can train would fail here.
    found = model.eval(images, normalize=True, rescale=False, batch_size=1)[0]
    if any(np.asarray(m).max() > 0 for m in found):
        return None
    return (
        f"The trained model finds nothing in {len(order)} of its own training images, "
        f"whose masks hold {sum(n[i] for i in order)} objects. Do not use it. Look at the "
        "images and masks, and train again."
    )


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


# --- The training seed -------------------------------------------------------
#
# train_seg makes its own randomness deterministic: it calls
# ``np.random.seed(iepoch)`` at the start of every epoch and
# ``np.random.seed(42)`` before each validation pass (cellpose/train.py:441 and
# :488 at 4.2.1.1). So every unseeded run on the same data draws the same
# images and augmentations, and a replicate cannot be had by re-running. The
# one random stream it does NOT fix is cpsam's stochastic depth (vit.py,
# ``rdrop``), drawn from torch's generators, which torch seeds from fresh
# entropy in every process -- CPU and CUDA alike, measured on torch 2.5.
#
# A nonzero seed offsets EVERY np.random.seed(s) call train_seg makes to
# s + SEED_STRIDE * seed (mod 2**32) and seeds torch with the seed, so both
# streams are fixed by it. Seed 0 patches nothing, so it is the unseeded
# trainer exactly, unseeded stochastic depth included. The stride keeps two
# seeds' per-epoch streams from overlapping for any run under 10007 epochs.
SEED_STRIDE = 10007


class seeded_training:
    """Context manager: offset numpy's reseeding and seed torch for *seed*.

    Restores ``np.random.seed`` on exit, so nothing after training (the
    validation metrics) runs under the patch."""

    def __init__(self, seed):
        self.seed = int(seed or 0)
        self._orig = None

    def __enter__(self):
        if not self.seed:
            return self
        import numpy as np
        import torch

        orig = self._orig = np.random.seed
        offset = SEED_STRIDE * self.seed

        def _offset_seed(s=None):
            return orig(None if s is None else (int(s) + offset) % (2**32))

        np.random.seed = _offset_seed
        torch.manual_seed(self.seed)
        return self

    def __exit__(self, *exc):
        if self._orig is not None:
            import numpy as np

            np.random.seed = self._orig
            self._orig = None
        return False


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
    batch_size = p.get("batch_size") or 1
    k, cp_nimg_per_epoch, n_steps = training_length.cellpose_plan(
        p["n_epochs"], n_train, batch_size, p.get("min_steps")
    )
    cp_n_epochs = p["n_epochs"] * k
    print(
        f"cellpose schedule: requested n_epochs={p['n_epochs']}, n_train={n_train}"
        f" -> {cp_n_epochs} cellpose epochs of nimg_per_epoch={cp_nimg_per_epoch}"
        f" ({k} per requested epoch)",
        flush=True,
    )
    tracker = epoch_progress.EpochLossTracker(
        nimg_per_epoch=(
            max(1, n_train) if cp_nimg_per_epoch is None else k * cp_nimg_per_epoch
        ),
        on_epoch=(
            _publish_epoch(session_id, bool(p.get("val_images")))
            if "loss" in metrics_requested
            else None
        ),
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
        n_steps=n_steps,
        # What a contribution to a pool is weighed by: not every image once any more.
        images_per_epoch=k * (cp_nimg_per_epoch or n_train),
        length_warning=training_length.warning(n_steps, n_train),
    )
    stop = threading.Event()
    heartbeat = threading.Thread(
        target=_heartbeat, args=(session_id, stop), daemon=True
    )
    heartbeat.start()

    try:
        refuse_ignore_mask(session_id)
        # The weights are read in float32. Cellpose reads them in bfloat16 unless told
        # otherwise, and widening them afterwards does not bring back what was rounded
        # away: on cpsam the rounding is three quarters as large as what a short training
        # changes, and a run that goes on from an earlier one would lose part of it.
        exact = {"gpu": gpu, "use_bfloat16": False}
        resume = p.get("checkpoint_path")
        if resume:
            # A fine-tuned checkpoint carries its architecture — cellpose
            # auto-detects the backbone (cpsam or cpdino) from it.
            model = cpmodels.CellposeModel(
                pretrained_model=training.require_checkpoint(resume), **exact
            )
        else:
            import cellpose_weights

            base = training.cellpose_base_model(p.get("model_type", "cpsam"))
            fetched = cellpose_weights.ensure(base)
            if fetched:
                print(fetched, flush=True)
            model = cpmodels.CellposeModel(pretrained_model=base, **exact)
        net = model.net
        # bf16 precision is insufficient for weight updates at lr<=1e-4; train and
        # save in float32 (matches cellpose-finetuning's train_seg_with_callbacks).
        if net.dtype == torch.bfloat16:
            net.dtype = torch.float32
            net.to(torch.float32)
        small = p.get("method") == "lora"
        if small:
            import lora

            n_trained = lora.add_to(net, p.get("seed"))
            lora.save_both(
                net,
                str(training.checkpoint_path(session_id).with_name(lora.SMALL_FILE)),
                p.get("init_checkpoint_id") or p.get("model_type", "cpsam"),
            )
            print(
                f"LoRA: {n_trained} numbers are trained, the rest is kept", flush=True
            )

        with seeded_training(p.get("seed")):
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
        if small:
            # An ordinary net again, with the results of the file that was saved.
            lora.take_in(net)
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
        cell_diameters = None
        pixel_metrics = instance_metrics = None
        result_warning = None
        if ok:
            try:
                # The gradients and what the training kept of the card are not needed
                # any more.
                net.zero_grad(set_to_none=True)
                if gpu:
                    torch.cuda.empty_cache()
                result_warning = finds_nothing(
                    model, p.get("train_images") or [], p.get("train_labels") or []
                )
            except Exception as e:
                print(f"the finished model was not looked at: {e!r}", flush=True)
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
                # A score on images that were trained on would read as a quality.
                on_training_images=bool(p.get("val_reused_train")),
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
            **({"result_warning": result_warning} if result_warning else {}),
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
