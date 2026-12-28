"""How long a training runs when the caller does not say, and what the user is told.

The length used to be 5 epochs whatever the number of images. With 3 images that was 10
training steps, and Cellpose-SAM came back nearly unchanged without a word about it. So
without a length of the caller's a run now makes at least :data:`MIN_STEPS` steps. A
length the caller gives is never changed, only commented on.
"""

import math
from typing import Any, Dict, Optional, Tuple

#: Used when the caller gives no ``n_epochs``.
DEFAULT_EPOCHS = 5
#: Training steps a run makes at least when the caller gives no length. ONE number, for
#: every trainer and every text. Measured for Cellpose-SAM on 2D images of one channel with
#: 1, 3 and 10 images that train: a safe default, not a sharp optimum.
MIN_STEPS = 500
#: From this number of annotated images on, a fifth is held back for validation when the
#: caller names no validation images and no share. Below it every image is worth more in
#: the training than in a check on one or two.
HOLD_BACK_FROM = 10
HELD_BACK_SHARE = 0.2
#: Seconds for one Cellpose-SAM step at batch size 1: an A100, and a card of 16 GB.
STEP_SECONDS = (0.11, 0.9)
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


def held_back(n_train: int, val_fraction: Optional[float]) -> int:
    """How many of the *n_train* images are taken out of the training for validation when
    the caller gave no validation images. *val_fraction* is the caller's word, or None.
    """
    if n_train < 2 or (val_fraction is None and n_train < HOLD_BACK_FROM):
        return 0
    share = HELD_BACK_SHARE if val_fraction is None else val_fraction
    return max(1, int(round(n_train * share)))


def training_images(n_train: int, n_val: int, val_fraction: Optional[float]) -> int:
    """How many of the images are trained on: those that are left when the app takes its
    own validation images out (``training.materialize_pairs``)."""
    return n_train if n_val else n_train - held_back(n_train, val_fraction)


def quality_note(n_train: int) -> str:
    """For a run without an image that was not trained on."""
    images = "The one image is" if n_train == 1 else f"All {n_train} images are"
    return (
        f"{images} used for training and none is held back, so no quality is measured: "
        "the validation curve is computed on the training images. Before you use the "
        "model, compare it with the untouched model on a few more annotated images."
    )


def expected_time(
    model_type: str, n_steps: Optional[int], batch_size: int
) -> Dict[str, Any]:
    """How long the training itself takes, as far as it was ever measured. A range,
    because the app does not know how fast an unknown card is."""
    if model_type != "cpsam" or n_steps is None:
        return {
            "expected_minutes": None,
            "expected_time": f"The time is not known beforehand: training {model_type} "
            "was not measured by steps. The status shows the progress.",
        }
    # A step of a larger batch takes at most as many times longer.
    low, high = (n_steps * s / 60 for s in STEP_SECONDS)
    low, high = max(1, round(low)), max(1, math.ceil(high * batch_size))
    span = f"{low}" if low == high else f"{low} to {high}"
    return {
        "expected_minutes": [low, high],
        "expected_time": f"{n_steps} training steps take about {span} "
        f"minute{'' if high == 1 else 's'}, depending on the GPU, once the training "
        "has started.",
    }


def cellpose_plan(
    n_epochs: int, n_train: int, batch_size: int, min_steps: Optional[int]
) -> Tuple[int, Optional[int], int]:
    """``(k, images, steps)``: run each of the *n_epochs* epochs as *k* Cellpose epochs
    of *images* images (None: each training image once), *steps* steps in all.

    Where that is less than *min_steps*, the run becomes CELLPOSE_MIN_EPOCHS Cellpose
    epochs of as many images as it takes, drawn again and again. *min_steps* is given
    only with DEFAULT_EPOCHS epochs."""

    def steps(k, images):
        return n_epochs * k * math.ceil((images or n_train) / batch_size)

    k, images = cellpose_schedule(n_epochs, n_train)
    if min_steps and steps(k, images) < min_steps:
        k = CELLPOSE_MIN_EPOCHS // n_epochs
        images = math.ceil(min_steps / (n_epochs * k)) * batch_size
    return k, images, steps(k, images)


def samples_for(
    per_epoch: int, n_epochs: int, batch_size: int, min_steps: Optional[int]
) -> Optional[int]:
    """Crops per epoch that make *min_steps* steps in *n_epochs* epochs. None: the
    *per_epoch* crops that the images give are enough.

    For micro-SAM that is nearly always so: its loader draws at least 100 crops an
    epoch by itself, however few the images are, so 5 epochs are 500 steps at batch
    size 1. More crops and not more epochs, because it validates after every epoch."""
    if not min_steps or n_epochs * math.ceil(per_epoch / batch_size) >= min_steps:
        return None
    return math.ceil(min_steps / n_epochs) * batch_size


def warning(n_steps: Optional[int], n_train: int) -> Optional[str]:
    """What the user should know about the length, or None. It promises nothing: more
    steps do not help on every kind of image."""
    said = []
    if n_steps is not None and n_steps < MIN_STEPS:
        said.append(
            f"This run makes only {n_steps} training steps; left to itself the app "
            f"makes at least {MIN_STEPS}. After so few the model may be nearly the one "
            "it started from."
        )
    if n_train == 1:
        said.append(
            "One training image is not much to rely on: on some images a model trained "
            "on one was worse than the untouched model."
        )
    if not said:
        return None
    return " ".join(said) + " Compare the result with the untouched model."


def least_steps(
    epoch_is_every_image_once: bool, n_epochs: Optional[int], n_samples: Optional[int]
) -> Optional[int]:
    """MIN_STEPS where the caller said nothing about the length, else None. *n_samples*
    is such a word only to a trainer that draws samples."""
    said = n_epochs or (n_samples and not epoch_is_every_image_once)
    return None if said else MIN_STEPS


def at_the_start(
    epoch_is_every_image_once: bool,
    n_epochs: Optional[int],
    n_samples: Optional[int],
    batch_size: int,
    n_train: int,
    model_type: str = "",
    nothing_held_back: bool = False,
) -> Dict[str, Any]:
    """The steps and the time of a run as far as they are known before its images are
    read, for the reply of start_training. The trainer writes the exact number later."""
    steps, epochs = None, n_epochs or DEFAULT_EPOCHS
    if epoch_is_every_image_once:
        least = least_steps(True, n_epochs, n_samples)
        steps = cellpose_plan(epochs, n_train, batch_size, least)[2]
    elif n_samples:
        steps = epochs * math.ceil(n_samples / batch_size)
    known = {} if steps is None else {"n_steps": steps}
    if nothing_held_back:
        known["quality_note"] = quality_note(n_train)
    return {
        **known,
        "length_warning": warning(steps, n_train),
        **expected_time(model_type, steps, batch_size),
    }
