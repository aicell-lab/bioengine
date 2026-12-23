"""μSAM fine-tuning subprocess.

Launched by ``RuntimeApp.train`` as ``python train_worker.py <session_id>`` so
training runs in a child process — the OS reclaims all training VRAM when it
exits, keeping the runtime replica's serving state clean. Reads the materialized
data paths + hyperparameters from the session dir (written by the entry), runs
``micro_sam.training.train_sam`` -- with the AIS decoder unless the run's
trainer (microsam-interactive) set ``with_segmentation_decoder: false`` -- and
writes the terminal status. Runs in the runtime's pip env (micro-sam / torch-em installed).
"""

import contextlib
import inspect
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

import training
import val_select

# Objects smaller than this many pixels are dropped from a crop's labels by
# default_sam_loader's label transform, and they must also be ignored by the
# sampler that accepts the crop. The two use ONE value on purpose: a sampler
# that counts an object the transform then deletes accepts a crop that reaches
# train_sam with no foreground, and micro_sam raises
# "No foreground objects were found" on it.
SAM_MIN_OBJECT_SIZE = 25


def make_sampler():
    """The crop sampler for both loaders: accept a crop only if it holds at least
    ONE real object of SAM_MIN_OBJECT_SIZE pixels or more.

    torch_em's MinInstanceSampler counts ``np.unique(y)``, and the background
    label 0 is one of those values. So ``min_num_instances=1`` — what this worker
    used to pass — is met by a background-only crop and rejects nothing, and the
    first empty crop crashed training. ``exclude_ids=[0]`` takes background out
    of the count, so 1 now means one object. (micro_sam's own default,
    ``MinInstanceSampler(2, min_size=25)``, gets the same effect by counting
    background as one of the two whenever a crop has any, which it nearly
    always does; excluding it says what is meant.)
    """
    from torch_em.data import MinInstanceSampler

    return MinInstanceSampler(
        min_num_instances=1, exclude_ids=[0], min_size=SAM_MIN_OBJECT_SIZE
    )


# --- Ignore mask -------------------------------------------------------------
#
# A run whose annotations mark unannotated areas carries an ignore mask (see
# ``training.load_ignore_masks``). train_sam trains two heads, and only one of
# them supervises pixels densely:
#
# * the PROMPT head's loss scores sampled OBJECTS (a Dice per object mask), so a
#   pixel nobody annotated is never pushed toward background by it;
# * the automatic-segmentation DECODER is trained with
#   ``DiceBasedDistanceLoss(mask_distances_in_bg=True)``, whose foreground Dice
#   counts every pixel. That is where an unannotated cell is taught as
#   background, and that loss is also the decoder's validation metric.
#
# train_sam builds that loss in its body with no parameter to replace it
# (micro_sam/training/training.py:322 at 1.8.11), by looking up
# ``torch_em.loss.DiceBasedDistanceLoss`` when it runs. So for the duration of
# the call that name is pointed at a subclass that takes the ignore channel off
# the target and zeroes ignored pixels in prediction and target -- a zeroed
# pixel drops out of a Dice score entirely. The ignore channel gets there by
# riding the labels through the dataset's crop and augmentation (as a sentinel
# value, turned into a channel by the label transform), so it is cropped,
# flipped and rotated exactly like the labels it belongs to.
#
# Both ends are checked rather than trusted, because the failure is silent: if
# the name stopped being looked up there, the unmasked loss would train ignored
# pixels as background and the run would look fine. Before training, train_sam's
# source must still construct the loss by that name; after, the masked loss must
# have been called. A target reaching it without the ignore channel raises.

#: How train_sam constructs the decoder loss this worker replaces.
PATCHED_LOSS_CALL = "torch_em.loss.DiceBasedDistanceLoss("


def train_sam_builds_patchable_loss(source: str) -> bool:
    """Whether *source* (train_sam's) still builds the decoder loss by the
    looked-up name the ignore path replaces."""
    return PATCHED_LOSS_CALL in source


@contextlib.contextmanager
def ignore_masked_decoder_loss(calls: list):
    """Point ``torch_em.loss.DiceBasedDistanceLoss`` at a masked subclass for
    the duration, counting its calls in ``calls[0]``. This worker is a
    dedicated subprocess, so nothing else is training in it."""
    import torch_em.loss as tl

    base = tl.DiceBasedDistanceLoss

    class IgnoreMaskedDiceBasedDistanceLoss(base):
        def forward(self, input_, target):
            calls[0] += 1
            input_, target = training.apply_ignore_channel(input_, target)
            return super().forward(input_, target)

    tl.DiceBasedDistanceLoss = IgnoreMaskedDiceBasedDistanceLoss
    try:
        yield
    finally:
        tl.DiceBasedDistanceLoss = base


def write_combined_labels(session_id, split, label_paths, masks):
    """Label files with ignored pixels set to ``training.IGNORE_SENTINEL``, for
    the dataset to crop and augment the mask together with the labels."""
    import numpy as np
    import tifffile

    out_dir = training.session_dir(session_id) / "data" / split / "labels_with_ignore"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for lp, mask in zip(label_paths, masks):
        lbl = np.squeeze(tifffile.imread(lp))
        dest = out_dir / f"{len(paths):04d}.tif"
        tifffile.imwrite(str(dest), training.combine_labels_and_ignore(lbl, mask))
        paths.append(str(dest))
    return paths


def add_ignore_channel(loader):
    """Wrap every dataset's label transform so its target gains the ignore
    channel. Refuses if there is no label transform to wrap."""
    ds = loader.dataset
    parts = list(getattr(ds, "datasets", None) or [ds])
    for part in parts:
        if getattr(part, "label_transform", None) is None:
            raise training.IgnoreMaskRefused(
                training.REFUSAL_IGNORE_MASK_NOT_APPLIED,
                f"the training dataset ({type(part).__name__}) has no label "
                f"transform to carry the ignore mask.",
            )
        part.label_transform = training.IgnoreChannelLabelTransform(
            part.label_transform
        )
    return loader


class _WithoutIgnoreChannel:
    """A loader view whose targets lack the ignore channel, for train_sam's own
    loader check (which insists on exactly 4 target channels)."""

    def __init__(self, loader):
        self.loader = loader

    def __iter__(self):
        for x, y in self.loader:
            yield x, y[:, :-1]

    def __len__(self):
        return len(self.loader)


def check_loaders_like_train_sam(mst, train_loader, val_loader, n_batches=50):
    """Run train_sam's label check on the ignore-mode loaders.

    train_sam is called with the check OFF in ignore mode, because its targets
    carry a 5th channel. Skipping it would not only lose the validation: the
    check iterates both loaders, so skipping it also changes which random crops
    training then draws. Running it here, on the targets minus the ignore
    channel, keeps both the validation and the exact crop sequence of a run
    without a mask. ``n_batches`` is train_sam's default."""
    mst._check_loader(_WithoutIgnoreChannel(train_loader), True, "train", n_batches)
    mst._check_loader(_WithoutIgnoreChannel(val_loader), True, "val", n_batches)


def _epochs_completed(session_id: str):
    """Actual epochs done, from torch_em's per-epoch ``latest.pt``. train_sam has
    no per-epoch callback, but ``DefaultTrainer`` rewrites latest.pt after every
    epoch storing ``epoch`` (incremented *after* the save), so the count is
    ``epoch + 1``. mmap so only the pickle header is read, not the ~GB tensors.
    None until the first epoch's checkpoint exists.
    """
    import torch

    # Must be latest.pt, not best.pt: best.pt's ``epoch`` is best_epoch (where the
    # best metric landed), a plausible smaller number that would silently undercount.
    p = training.session_dir(session_id) / "checkpoints" / session_id / "latest.pt"
    if not p.exists():
        return None
    try:
        ep = torch.load(p, map_location="cpu", mmap=True, weights_only=False)["epoch"]
        return int(ep) + 1
    except Exception:
        return None


def _heartbeat(session_id: str, stop: threading.Event, interval: float = 60.0) -> None:
    """Refresh status.json's ``updated_at`` while train_sam runs, so a long epoch
    doesn't trip the stale-window check (get_status marks TRAINING → STOPPED after
    STATUS_STALE_SECONDS of no update). Also persists n_epochs_completed so a
    killed child still leaves its last-known count. Carries no ``status``: a
    field-only write lands even under a sticky terminal record, so ``updated_at``
    keeps advancing while a bystander's premature terminal is standing — a live
    orphan stays visibly live instead of reading as dead. train_sam has no
    per-step callback here.
    """
    while not stop.wait(interval):
        n = _epochs_completed(session_id)
        extra = (
            {"n_epochs_completed": n, "n_epochs_completed_basis": "measured"}
            if n is not None
            else {}
        )
        training.write_status_best_effort(session_id, **extra)


class BestEpochScorer:
    """``select_best_by`` for micro-sam: score every epoch's weights, keep the best.

    WHERE IT RUNS. ``train_sam`` has no per-epoch callback, but torch_em's
    ``DefaultTrainer.fit`` writes ``latest.pt`` once at the end of every epoch
    (after validation, before the next epoch starts), and micro-sam's
    ``JointSamTrainer.save_checkpoint`` delegates the write to it. So
    :func:`score_each_epoch` wraps that one method for the duration of the run
    and scores the file just written.

    WHAT IT SCORES. The file is loaded exactly as ``infer`` loads a fine-tuned
    session (``get_predictor_and_segmenter`` with ``checkpoint=``), and each
    validation image goes through ``val_select.sam_image_format`` and micro-sam's
    ``automatic_instance_segmentation`` with default settings -- the serving
    path, so the chosen epoch is the one ``infer`` would rank first.

    WHAT IT KEEPS. When an epoch improves the score, that ``latest.pt`` is copied
    to ``best_by_score.pt``; at the end it becomes ``best.pt`` (the served
    checkpoint) and torch_em's loss-selected file is kept as ``best_by_loss.pt``.
    torch_em's own LR scheduler and checkpointing still see the validation LOSS
    unchanged, so training itself is identical to a run without the option
    except that early stopping is off (a fixed epoch budget).
    """

    def __init__(self, sam_model_type, device, val_images, val_labels, reader):
        self.model_type = sam_model_type
        self.device = device
        self.imgs, self.gts = val_select.read_pairs(val_images, val_labels, reader)
        self.tracker = val_select.BestTracker()
        self.errors = []
        self.best_file = None

    def predict(self, checkpoint):
        import numpy as np
        from micro_sam.automatic_segmentation import (
            automatic_instance_segmentation,
            get_predictor_and_segmenter,
        )

        predictor, segmenter = get_predictor_and_segmenter(
            model_type=self.model_type,
            checkpoint=str(checkpoint),
            device=self.device,
            segmentation_mode=None,
        )
        try:
            return [
                np.asarray(
                    automatic_instance_segmentation(
                        predictor=predictor,
                        segmenter=segmenter,
                        input_path=val_select.sam_image_format(im),
                        ndim=2,
                        verbose=False,
                    )
                ).astype(np.int32)
                for im in self.imgs
            ]
        finally:
            del predictor, segmenter
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def on_latest(self, latest: Path):
        try:
            value = val_select.pooled_f1(self.gts, self.predict(latest))
        except Exception as exc:  # recorded, never fatal mid-run
            value = None
            self.errors.append(f"epoch {len(self.tracker.scores)}: {str(exc)[:200]}")
        if self.tracker.observe(value):
            dest = latest.with_name("best_by_score.pt")
            tmp = latest.with_name("best_by_score.pt.tmp")
            shutil.copyfile(latest, tmp)
            os.replace(tmp, dest)
            self.best_file = dest

    def finish(self, served: Path) -> bool:
        """Make *served* (torch_em's best.pt) the best-scoring epoch."""
        if self.best_file is None or not self.best_file.exists():
            return False
        if served.exists():
            os.replace(served, served.with_name("best_by_loss.pt"))
        os.replace(self.best_file, served)
        return True

    def status_fields(self, select_best_by):
        out = self.tracker.status_fields(select_best_by)
        if self.errors:
            out["val_score_errors"] = self.errors[-10:]
        return out


@contextlib.contextmanager
def score_each_epoch(on_latest):
    """Call ``on_latest(path)`` after torch_em writes each epoch's latest.pt."""
    from torch_em.trainer.default_trainer import DefaultTrainer

    original = DefaultTrainer.save_checkpoint
    params = list(inspect.signature(original).parameters)
    # Refused rather than run blind: the wrapper relies on this signature.
    if params[:4] != ["self", "name", "current_metric", "best_metric"]:
        raise RuntimeError(
            "select_best_by: torch_em's DefaultTrainer.save_checkpoint no longer "
            f"has the expected signature ({params[:4]}); nothing was trained."
        )

    def save_checkpoint(self, name, current_metric, best_metric, *args, **kwargs):
        out = original(self, name, current_metric, best_metric, *args, **kwargs)
        if name == "latest":
            on_latest(Path(self.checkpoint_folder) / "latest.pt")
        return out

    DefaultTrainer.save_checkpoint = save_checkpoint
    try:
        yield
    finally:
        DefaultTrainer.save_checkpoint = original


def main(session_id: str) -> None:
    import torch
    from micro_sam.training import default_sam_loader, train_sam

    p = training.read_training_params(session_id)
    sdir = training.session_dir(session_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    patch = tuple(p["patch_shape"])
    # Set by the trainer spec (trainers.py). microsam-interactive trains the
    # prompt head only -- no AIS decoder -- under its own public model type,
    # which micro-SAM knows as `runtime_model_type`. A run written before
    # these fields existed trained the decoder, so that stays the default.
    with_decoder = bool(p.get("with_segmentation_decoder", True))
    sam_model_type = p.get("runtime_model_type") or p["model_type"]

    training.write_status(session_id, status="TRAINING", message="training started")
    stop = threading.Event()
    heartbeat = threading.Thread(
        target=_heartbeat, args=(session_id, stop), daemon=True
    )
    heartbeat.start()

    common = dict(
        raw_key=None,
        label_key=None,
        patch_shape=patch,
        with_segmentation_decoder=with_decoder,
        batch_size=p["batch_size"],
        sampler=make_sampler(),
        # The label transform's size filter — kept equal to the sampler's.
        min_size=SAM_MIN_OBJECT_SIZE,
        num_workers=p.get("num_workers", 0),
    )
    try:
        masks = training.load_ignore_masks(
            session_id, p["train_labels"], p["val_labels"]
        )
        train_labels, val_labels = p["train_labels"], p["val_labels"]
        extra = {}
        if masks is not None:
            import micro_sam.training.training as mst

            if not train_sam_builds_patchable_loss(inspect.getsource(mst.train_sam)):
                raise training.IgnoreMaskRefused(
                    training.REFUSAL_IGNORE_MASK_NOT_APPLIED,
                    "this micro-sam's train_sam no longer builds its decoder "
                    f"loss as {PATCHED_LOSS_CALL}...), so the ignore mask "
                    "cannot be applied to it.",
                )
            train_labels = write_combined_labels(
                session_id, "train", train_labels, masks["train"]
            )
            val_labels = write_combined_labels(
                session_id, "val", val_labels, masks["val"]
            )
            common["sampler"] = training.IgnoreAwareSampler(common["sampler"])
            # train_sam's own loader check insists on exactly 4 target
            # channels; the ignore channel is the 5th. It runs below on the
            # targets without it (check_loaders_like_train_sam).
            extra["verify_n_labels_in_loader"] = None
            training.write_status_best_effort(session_id, ignore_mask=True)
        train_loader = default_sam_loader(
            raw_paths=p["train_images"],
            label_paths=train_labels,
            is_train=True,
            shuffle=True,
            n_samples=p.get("n_samples"),
            **common,
        )
        val_loader = default_sam_loader(
            raw_paths=p["val_images"],
            label_paths=val_labels,
            is_train=False,
            shuffle=False,
            **common,
        )
        select_best_by = p.get("select_best_by")
        scorer = None
        select_ctx = contextlib.nullcontext()
        if select_best_by:
            if not with_decoder:
                raise ValueError(
                    "select_best_by scores automatic instance segmentation, which "
                    "needs the AIS decoder; this run trains without it."
                )
            if not p.get("val_images") or not p.get("val_labels"):
                raise ValueError(
                    "select_best_by needs validation images; this run has none."
                )
            import imageio.v3 as iio

            scorer = BestEpochScorer(
                sam_model_type, device, p["val_images"], p["val_labels"], iio.imread
            )

            def _on_latest(latest):
                scorer.on_latest(latest)
                training.write_status_best_effort(
                    session_id, **scorer.status_fields(select_best_by)
                )

            select_ctx = score_each_epoch(_on_latest)
            # A fixed epoch budget: torch_em's early stopping watches the LOSS,
            # which is not what this run selects by.
            extra["early_stopping"] = None
        calls = [0]
        if masks is not None:
            add_ignore_channel(train_loader)
            add_ignore_channel(val_loader)
            check_loaders_like_train_sam(mst, train_loader, val_loader)
            loss_ctx = ignore_masked_decoder_loss(calls)
        else:
            loss_ctx = contextlib.nullcontext()
        with loss_ctx, select_ctx:
            train_sam(
                name=session_id,
                # ``sam_model_type`` and ``with_decoder`` rather than
                # ``p["model_type"]`` and a hardcoded True: the trainer
                # interface resolves the runtime model type, and whether the
                # AIS decoder is trained is the run's choice, not this call's.
                model_type=sam_model_type,
                train_loader=train_loader,
                val_loader=val_loader,
                n_epochs=p["n_epochs"],
                n_objects_per_batch=p.get("n_objects_per_batch", 8),
                with_segmentation_decoder=with_decoder,
                save_root=str(sdir),
                device=device,
                lr=p["learning_rate"],
                checkpoint_path=p.get("checkpoint_path"),
                **extra,
            )
        if masks is not None and not calls[0]:
            raise training.IgnoreMaskRefused(
                training.REFUSAL_IGNORE_MASK_NOT_APPLIED,
                "training finished without ever calling the masked decoder "
                "loss, so the ignored pixels were not excluded.",
            )
        stop.set()
        selection = {}
        if scorer is not None:
            changed = scorer.finish(training.checkpoint_path(session_id))
            selection = scorer.status_fields(select_best_by)
            print(
                f"select_best_by={select_best_by}: val_scores={scorer.tracker.scores} "
                f"best_epoch={scorer.tracker.best_epoch} "
                f"({'best.pt is the best-scoring epoch' if changed else 'no epoch scored'})",
                flush=True,
            )
        ok = training.checkpoint_path(session_id).exists()
        training.write_status(
            session_id,
            **selection,
            status="COMPLETED" if ok else "FAILED",
            message=(
                "checkpoint saved"
                if ok
                else "training finished but no checkpoint was produced"
            ),
            end_time=time.time(),
            terminated_by="child",
            n_epochs_completed=_epochs_completed(session_id),
            n_epochs_completed_basis="measured",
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
