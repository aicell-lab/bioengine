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
#: every trainer and every text.
MIN_STEPS = 500
#: Cellpose epochs those steps are divided into. Its ``train_seg`` raises the rate over
#: the first 10 epochs and lowers it at the end from 100 epochs on; with 50 the rate is
#: full for nine tenths of the run.
CELLPOSE_EPOCHS = 50


def training_images(n_train: int, n_val: int, val_fraction: float) -> int:
    """How many of the images are trained on: those that are left when the app takes its
    own validation images out (``training.materialize_pairs``)."""
    if n_val or n_train < 2:
        return n_train
    return n_train - max(1, int(round(n_train * val_fraction)))


def cellpose_plan(
    n_train: int, batch_size: int, min_steps: Optional[int]
) -> Optional[Tuple[int, int]]:
    """``(k, images)``: run each of the DEFAULT_EPOCHS epochs as *k* Cellpose epochs of
    *images* images, drawn again and again. None: the epochs alone make enough steps."""
    if not min_steps or DEFAULT_EPOCHS * math.ceil(n_train / batch_size) >= min_steps:
        return None
    return (
        CELLPOSE_EPOCHS // DEFAULT_EPOCHS,
        math.ceil(min_steps / CELLPOSE_EPOCHS) * batch_size,
    )


def samples_for(
    per_epoch: int, n_epochs: int, batch_size: int, min_steps: Optional[int]
) -> Optional[int]:
    """Crops per epoch that make *min_steps* steps in *n_epochs* epochs. None: the
    *per_epoch* crops that the images give are enough. More crops and not more epochs,
    because micro-SAM validates after every epoch."""
    if not min_steps or n_epochs * math.ceil(per_epoch / batch_size) >= min_steps:
        return None
    return math.ceil(min_steps / n_epochs) * batch_size


def warning(n_steps: Optional[int], n_train: int) -> Optional[str]:
    """What the user should know about the length, or None. It promises nothing: more
    steps do not help on every kind of image."""
    said = []
    if n_steps is not None and n_steps < MIN_STEPS:
        said.append(
            f"This run makes only {n_steps} training steps. Without n_epochs the app "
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


def at_the_start(
    epoch_is_every_image_once: bool,
    n_epochs: Optional[int],
    n_samples: Optional[int],
    batch_size: int,
    n_train: int,
) -> Dict[str, Any]:
    """The steps of a run as far as they are known before its images are read, for the
    reply of start_training. The trainer writes the exact number later."""
    steps, epochs = None, n_epochs or DEFAULT_EPOCHS
    if epoch_is_every_image_once:
        steps = epochs * math.ceil(n_train / batch_size)
        if not n_epochs and not n_samples:
            steps = max(steps, MIN_STEPS)
    elif n_samples:
        steps = epochs * math.ceil(n_samples / batch_size)
    known = {} if steps is None else {"n_steps": steps}
    return {**known, "length_warning": warning(steps, n_train)}
