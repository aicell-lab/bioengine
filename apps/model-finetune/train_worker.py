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
import copyreg
import inspect
import math
import sys
import threading
import time
import traceback
from functools import partial

import training
import training_length

# Objects smaller than this many pixels are dropped from a crop's labels by
# default_sam_loader's label transform, and they must also be ignored by the
# sampler that accepts the crop. The two use ONE value on purpose: a sampler
# that counts an object the transform then deletes accepts a crop that reaches
# train_sam with no foreground, and micro_sam raises
# "No foreground objects were found" on it.
SAM_MIN_OBJECT_SIZE = 25


def usable_pieces(labels):
    """The pieces of objects that micro-SAM trains on, as ``(piece ids, piece map)``.

    Its label transform takes each connected piece of an object for itself and removes
    those below SAM_MIN_OBJECT_SIZE. The same function finds the pieces here.
    """
    import bioimage_cpp as bic
    import numpy as np

    pieces = bic.segmentation.label(np.asarray(labels).astype("uint32"))
    ids, sizes = np.unique(pieces, return_counts=True)
    return ids[(sizes >= SAM_MIN_OBJECT_SIZE) & (ids != 0)], pieces


def objects_seen(labels) -> int:
    """How many objects micro-SAM finds in *labels*, a crop or an image. Without any
    background it takes the first object for that (``np.unique(gt)[1:]``)."""
    import numpy as np

    usable, pieces = usable_pieces(labels)
    has_background = not np.isin(pieces, usable).all()
    return len(usable) - (not has_background)


class ObjectSampler:
    """Accepts a crop only if micro-SAM will find an object in it.

    ``MinInstanceSampler`` counts the pixels of an object together, wherever they are,
    and that let two kinds of crop through which then ended the training with "No
    foreground objects were found":

    * an object cut by the edge into pieces, each too small for the label transform;
    * ONE object that fills the crop: see :func:`objects_seen`.

    That sampler is still asked FIRST. It draws a random number for each crop it
    refuses, so asking it as before keeps every run without such crops the same, number
    for number.
    """

    def __init__(self):
        from torch_em.data import MinInstanceSampler

        # min_num_instances=1 alone is met by background, which is a value too.
        self.rule = dict(
            min_num_instances=1, exclude_ids=[0], min_size=SAM_MIN_OBJECT_SIZE
        )
        self.first = MinInstanceSampler(**self.rule)

    def __reduce__(self):
        # torch_em writes the loaders into every checkpoint. This class is not there
        # where a checkpoint is read, so a stored one is torch_em's own again.
        return partial(type(self.first), **self.rule), ()

    def __call__(self, raw, labels) -> bool:
        return bool(self.first(raw, labels)) and objects_seen(labels) >= 1


def make_sampler():
    """The crop sampler for both loaders."""
    return ObjectSampler()


def crop_around_an_object(labels, patch_shape, sampler):
    """Where to cut *labels* so that the crop holds an object the sampler accepts."""
    import numpy as np

    objects = labels
    if isinstance(sampler, training.IgnoreAwareSampler):
        objects = training._split_sentinel(labels)[0]
    usable, pieces = usable_pieces(objects)
    if not len(usable):
        raise RuntimeError("an image without an object was not left out")
    border = np.zeros(pieces.shape, bool)
    for axis in range(pieces.ndim):
        differs = np.diff(pieces.astype("int64"), axis=axis) != 0
        first, second = [slice(None)] * pieces.ndim, [slice(None)] * pieces.ndim
        first[axis], second[axis] = slice(None, -1), slice(1, None)
        border[tuple(first)] |= differs
        border[tuple(second)] |= differs
    for attempt in range(220):
        spots = pieces == np.random.choice(usable)
        if attempt >= 20:
            # The object is much larger than a crop. At its border there is background,
            # or another object, however little of it the image holds.
            spots &= border
        spots = np.argwhere(spots)
        if not len(spots):
            continue
        crop = []
        for at, size, side in zip(
            spots[np.random.randint(len(spots))], patch_shape, labels.shape
        ):
            start = max(0, min(int(at) - size // 2, side - size))
            crop.append(slice(start, start + size))
        if sampler(None, labels[tuple(crop)]):
            return tuple(crop)
    raise RuntimeError(
        "no crop of an image was found that holds an object with some background. Label "
        "more of the image, or use a larger one"
    )


def draw_around_objects(loader) -> None:
    """Where torch_em's random crops of an image never hold an object, crop around one.

    It gives up after 500 with "Could not sample a valid batch", and one image with a few
    small objects ended the whole training. Nothing changes for an image where chance
    finds a crop, and only the PLACE of the crop is chosen here: torch_em still cuts,
    pads and transforms it.
    """
    import numpy as np
    from torch_em.data import ImageCollectionDataset, SegmentationDataset

    def or_around_an_object(base):
        class Dataset(base):
            def __reduce_ex__(self, protocol):
                # In a checkpoint it is torch_em's own class: see ObjectSampler.
                state = getattr(self, "__getstate__", lambda: self.__dict__)()
                return copyreg._reconstructor, (base, object, None), state

            def _get_sample(self, index):
                try:
                    return super()._get_sample(index)
                except RuntimeError as e:
                    if "Could not sample a valid batch" not in str(e):
                        raise
                if base is SegmentationDataset:
                    labels = np.asarray(self.labels[:])
                else:
                    if self.sample_random_index:
                        index = np.random.randint(len(self.raw_images))
                    labels = self._load_data(
                        self.raw_images[index], self.label_images[index]
                    )[1]
                crop = crop_around_an_object(labels, self.patch_shape, self.sampler)
                before = dict(self.__dict__)
                self.sampler, self.sample_random_index = None, False
                self._sample_bounding_box = lambda *shape: crop
                try:
                    return super()._get_sample(index)
                finally:
                    self.__dict__.clear()
                    self.__dict__.update(before)

        return Dataset

    kinds = {
        k: or_around_an_object(k) for k in (SegmentationDataset, ImageCollectionDataset)
    }
    for dataset in getattr(loader.dataset, "datasets", None) or [loader.dataset]:
        dataset.__class__ = kinds[type(dataset)]


def with_objects(kind: str, images, labels, masks=None):
    """The images micro-SAM can train on: those in which it finds an object."""
    import tifffile

    keep = [i for i, p in enumerate(labels) if objects_seen(tifffile.imread(p)) >= 1]
    if not keep:
        raise ValueError(
            f"None of the {len(labels)} {kind} image(s) has an object of at least "
            f"{SAM_MIN_OBJECT_SIZE} connected pixels with some background "
            "around it, which is what micro-SAM trains on. The training was not started. Check the labels, or use images "
            "at a higher resolution."
        )
    pick = lambda x: x if x is None else [x[i] for i in keep]  # noqa: E731
    return pick(images), pick(labels), pick(masks), len(labels) - len(keep)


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


def main(session_id: str) -> None:
    import tifffile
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
        masks = masks or {"train": None, "val": None}
        train_images, train_labels, masks["train"], n_train_out = with_objects(
            "training", p["train_images"], p["train_labels"], masks["train"]
        )
        val_images, val_labels, masks["val"], n_val_out = with_objects(
            "validation", p["val_images"], p["val_labels"], masks["val"]
        )
        if masks["train"] is None:
            masks = None
        if n_train_out and p.get("patch_shape_asked"):
            # An image that is not trained on does not decide how large the crops are.
            patch = training.patch_that_fits(
                p["patch_shape_asked"],
                [tifffile.TiffFile(path).pages[0].shape for path in train_labels],
            )
            common["patch_shape"] = patch
            training.write_training_params(session_id, {**p, "patch_shape": patch})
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

        def training_loader(n_samples):
            return default_sam_loader(
                raw_paths=train_images,
                label_paths=train_labels,
                is_train=True,
                shuffle=True,
                n_samples=n_samples,
                **common,
            )

        train_loader = training_loader(p.get("n_samples"))
        more = training_length.samples_for(
            len(train_loader.dataset),
            p["n_epochs"],
            p["batch_size"],
            p.get("min_steps"),
        )
        if more:
            train_loader = training_loader(more)
        n_steps = p["n_epochs"] * math.ceil(len(train_loader.dataset) / p["batch_size"])
        val_loader = default_sam_loader(
            raw_paths=val_images,
            label_paths=val_labels,
            is_train=False,
            shuffle=False,
            **common,
        )
        draw_around_objects(train_loader)
        draw_around_objects(val_loader)
        training.write_status_best_effort(
            session_id,
            n_val_crops=len(val_loader.dataset),
            n_steps=n_steps,
            length_warning=training_length.warning(n_steps, len(train_images)),
            n_train_images_without_objects=n_train_out,
            n_val_images_without_objects=n_val_out,
        )
        calls = [0]
        if masks is not None:
            add_ignore_channel(train_loader)
            add_ignore_channel(val_loader)
            check_loaders_like_train_sam(mst, train_loader, val_loader)
            loss_ctx = ignore_masked_decoder_loss(calls)
        else:
            loss_ctx = contextlib.nullcontext()
        with loss_ctx:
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
        ok = training.checkpoint_path(session_id).exists()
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
            n_epochs_completed=_epochs_completed(session_id),
            n_epochs_completed_basis="measured",
        )
    except Exception as e:
        stop.set()
        message = str(e)[:600]
        training.set_aside_half_a_checkpoint(session_id)
        if training.checkpoint_path(session_id).exists():
            message += (
                " -- The best model that this run had before is saved and can be used."
            )
        training.write_status(
            session_id,
            status="FAILED",
            message=message,
            traceback=traceback.format_exc()[-2500:],
            end_time=time.time(),
            terminated_by="child",
        )
        raise


if __name__ == "__main__":
    main(sys.argv[1])
