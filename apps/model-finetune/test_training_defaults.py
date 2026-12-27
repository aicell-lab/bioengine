"""Two training defaults that made model-finetune train worse than configured.

**micro-SAM: the crop sampler accepted background-only crops.** torch_em's
``MinInstanceSampler`` counts ``np.unique(y)``, and background ``0`` is one of
those values, so the ``min_num_instances=1`` this app passed was met by every
crop and the sampler rejected nothing. The first crop with no object reached
``train_sam`` and micro_sam raised ``No foreground objects were found``. The
sampler now excludes background and ignores objects below the label transform's
own ``min_size``, so it accepts exactly the crops that still hold an object
after that transform runs.

**Cellpose: the learning rate was never reached.** ``train_seg`` ramps
``np.linspace(0, lr, 10)`` over its first ten EPOCHS, and the app passed its
default 5 straight through. The worker now splits each requested epoch into k
cellpose epochs via ``nimg_per_epoch`` and folds the curve back afterwards.

What these tests prove and what they do not. They pin the worker's own
decisions on CPU: the sampler's arguments, the schedule arithmetic, and that the
live tracker and the folded final curve still reconcile. torch_em, micro_sam and
cellpose are absent from this suite's image, so the sampler's BEHAVIOUR is
checked against torch_em 0.11.1's ``MinInstanceSampler.__call__`` copied below
verbatim, not against the installed library, and nothing here shows a real
training run reaching its learning rate or surviving an empty crop. Those were
measured on a GPU with the runtime pins and are reported on the pull request.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

import epoch_progress


# --- micro-SAM sampler ------------------------------------------------------


class _TorchEmMinInstanceSampler:
    """torch_em 0.11.1 ``torch_em/data/sampler.py`` MinInstanceSampler, verbatim
    apart from the class name (the version micro-sam 1.8.11 resolves to)."""

    def __init__(
        self, min_num_instances=2, p_reject=1.0, min_size=None, exclude_ids=None
    ):
        self.min_num_instances = min_num_instances
        self.p_reject = p_reject
        self.min_size = min_size
        self.exclude_ids = exclude_ids
        if self.exclude_ids is not None:
            assert isinstance(self.exclude_ids, list)

    def __call__(self, x, y):
        uniques, sizes = np.unique(y, return_counts=True)
        if self.min_size is not None:
            filter_ids = uniques[sizes >= self.min_size]
            uniques = filter_ids
        if self.exclude_ids is not None:
            uniques = [idx for idx in uniques if idx not in self.exclude_ids]
        if len(uniques) >= self.min_num_instances:
            return True
        else:
            return np.random.rand() > self.p_reject


@pytest.fixture()
def sampler(monkeypatch):
    """The SHIPPED make_sampler(), built against the copied torch_em class."""
    torch_em = types.ModuleType("torch_em")
    data = types.ModuleType("torch_em.data")
    data.MinInstanceSampler = _TorchEmMinInstanceSampler
    torch_em.data = data
    monkeypatch.setitem(sys.modules, "torch_em", torch_em)
    monkeypatch.setitem(sys.modules, "torch_em.data", data)
    import train_worker

    return train_worker.make_sampler()


def _crop(*objects, size=64):
    y = np.zeros((size, size), dtype=np.int32)
    for label, n_px in objects:
        flat = y.reshape(-1)
        start = int(np.flatnonzero(flat == 0)[0])
        flat[start : start + n_px] = label
    return y


def test_a_background_only_crop_is_rejected(sampler):
    """THE CRASH. The old sampler accepted this, and train_sam then raised."""
    assert sampler(None, _crop()) is False
    # The control: the old arguments accept the same crop, so this test can fail.
    assert _TorchEmMinInstanceSampler(min_num_instances=1)(None, _crop()) is True


def test_a_crop_whose_only_object_the_label_transform_drops_is_rejected(sampler):
    """A sliver under min_size is deleted by the label transform, leaving no object."""
    assert sampler(None, _crop((1, 24))) is False


def test_a_crop_with_one_real_object_is_accepted(sampler):
    assert sampler(None, _crop((1, 25))) is True
    assert sampler(None, _crop((7, 24), (9, 400))) is True


def test_a_crop_filled_by_one_object_is_REFUSED_and_by_two_is_not(sampler):
    """This said the opposite, and it was wrong: micro-SAM takes the first value of a crop
    for background, so with one object and nothing else it finds none and the training
    ends. test_micro_sam_crops.py shows that with micro-SAM's own code."""
    one = np.full((64, 64), 3, dtype=np.int32)
    assert sampler(None, one) is False
    one[:20] = 5
    assert sampler(None, one) is True


def test_the_sampler_and_the_label_transform_use_one_min_size():
    """The original report was these two disagreeing. Read from the source so a
    loader that drops the min_size argument fails here, not in a GPU run."""
    import ast
    from pathlib import Path

    import train_worker

    tree = ast.parse(Path(train_worker.__file__).read_text())
    common = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "dict"
        and any(kw.arg == "sampler" for kw in node.keywords)
    ]
    assert (
        len(common) == 1
    ), "expected one dict(...) of loader kwargs carrying the sampler"
    names = {kw.arg: kw.value for kw in common[0].keywords}
    assert "min_size" in names, (
        "default_sam_loader is no longer given min_size, so its label transform "
        "uses its own default and can drift from the sampler's"
    )
    assert getattr(names["min_size"], "id", None) == "SAM_MIN_OBJECT_SIZE"
    assert train_worker.SAM_MIN_OBJECT_SIZE == 25  # micro_sam's own default


# --- Cellpose schedule ------------------------------------------------------


@pytest.fixture(scope="module")
def twc():
    import train_worker_cellpose

    return train_worker_cellpose


def _lr_per_epoch(n_cp_epochs, lr=1e-5):
    """cellpose 4.2.1.1 train.py:412-421, for n_epochs <= 99 (the split's range)."""
    sched = np.linspace(0, lr, 10)
    return np.append(sched, lr * np.ones(max(0, n_cp_epochs - 10)))[:n_cp_epochs]


@pytest.mark.parametrize("n_train", [2, 5, 10, 14, 25, 64, 200, 1000])
@pytest.mark.parametrize("n_epochs", [1, 3, 5, 10, 20, 49])
def test_the_split_reaches_the_rate_and_keeps_the_work(twc, n_epochs, n_train):
    k, per = twc.cellpose_schedule(n_epochs, n_train)
    cp_epochs = n_epochs * k
    assert cp_epochs <= twc.CELLPOSE_MAX_SPLIT_EPOCHS
    if n_epochs * n_train >= twc.CELLPOSE_WARMUP_EPOCHS:
        assert _lr_per_epoch(cp_epochs)[-1] == pytest.approx(1e-5)
    images = n_epochs * k * (per if per is not None else n_train)
    assert (
        abs(images - n_epochs * n_train)
        <= twc.CELLPOSE_WORK_TOLERANCE * n_epochs * n_train
    )


def test_the_default_run_is_split_and_spends_at_most_a_fifth_warming_up(twc):
    """The default (5 epochs) on a modest dataset: the old schedule never left
    the warm-up; the split one is at the requested rate for 80% of the run."""
    k, per = twc.cellpose_schedule(5, 40)
    lr = _lr_per_epoch(5 * k)
    assert np.isclose(lr, 1e-5).mean() >= 0.8
    assert _lr_per_epoch(5).max() < 1e-5  # what the default used to do


@pytest.mark.parametrize("n_epochs", [50, 100, 500])
def test_a_long_request_is_passed_through_unsplit(twc, n_epochs):
    assert twc.cellpose_schedule(n_epochs, 30) == (1, None)


def test_the_live_tracker_reconciles_with_the_folded_curve(twc):
    """The live curve counts k*nimg_per_epoch images per epoch; the final curve is
    train_seg's per-cellpose-epoch curve folded by the mean. If those disagree the
    page loses its 'measured' basis on every split run — so feed the REAL tracker
    the batches cellpose would make and fold what cellpose would return."""
    k, per = twc.cellpose_schedule(5, 23)
    batch = 4
    rng = np.random.default_rng(0)
    tracker = epoch_progress.EpochLossTracker(nimg_per_epoch=k * per)
    cp_curve = []
    for _ in range(5 * k):
        total = 0.0
        for start in range(0, per, batch):
            n = min(batch, per - start)
            loss = float(rng.uniform(0.5, 2.0))
            tracker.observe_batch(loss, n)
            total += loss * n
        cp_curve.append(total / per)  # train.py: train_losses[iepoch] /= nimg_per_epoch
    folded = twc.fold_epochs(cp_curve, k, "mean")
    assert len(folded) == 5
    assert (
        epoch_progress.agreement(tracker.epoch_losses, folded)
        == epoch_progress.BASIS_MEASURED
    )


def test_validation_folds_to_the_last_validated_cellpose_epoch(twc):
    cp = [None] * 50
    for i in (0, 5, 10, 20, 30, 40):  # train.py's `iepoch == 5 or iepoch % 10 == 0`
        cp[i] = float(i)
    assert twc.fold_epochs(cp, 10, "last") == [5.0, 10.0, 20.0, 30.0, 40.0]
    assert twc.fold_epochs([1.0, None, 2.0], 1, "last") == [1.0, None, 2.0]
