"""Tests for ``start_training(seed=k)``: replicate runs of one configuration.

cellpose's ``train_seg`` re-seeds numpy itself -- ``np.random.seed(iepoch)`` at the
start of every epoch and ``np.random.seed(42)`` before each validation pass
(cellpose/train.py:441 and :488 at 4.2.1.1) -- so two runs on the same data drew the
same images and augmentations, and a multi-seed experiment could not be run through
the app. cpsam's stochastic depth draws from torch, which seeds itself from fresh
entropy in every process, so that stream was never fixed by anything.

A nonzero seed offsets every ``np.random.seed(s)`` to ``s + 10007 * seed`` and seeds
torch with the seed, for the duration of ``train_seg`` only. Seed 0 (the default)
patches nothing, so it is the earlier trainer exactly.

What these pin:

*   the patch's arithmetic, its restore (also on an exception), and that seed 0 /
    ``None`` touches neither numpy nor torch -- torch is replaced by a recording stub,
    so "torch was not seeded" is an observation rather than an absence;
*   that the worker's ONE ``train_seg`` call sits inside the patch (from the AST);
*   that the seed reaches the params the subprocess reads, is shown in the run's
    displayed config, and that a nonzero seed for a trainer without the feature
    (micro-sam) is REFUSED before the runtime is touched instead of being ignored.

Plain pytest -- no GPU, no Ray cluster, no cellpose. Whether two same-seed GPU runs
give the same validation-loss curve is a property of the GPU kernels and was measured
on a live worker, not here.
"""

from __future__ import annotations

import ast
import asyncio
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import entry
import train_worker_cellpose as twc
import trainers
import training


# --- the patch itself -----------------------------------------------------


@pytest.fixture
def fake_torch(monkeypatch):
    """A torch stand-in that records manual_seed calls."""
    calls = []
    mod = types.ModuleType("torch")
    mod.manual_seed = lambda s: calls.append(s)
    monkeypatch.setitem(sys.modules, "torch", mod)
    return calls


def _draw(seed_value):
    np.random.seed(seed_value)
    return np.random.permutation(1000)


@pytest.mark.parametrize("seed", (0, None))
def test_seed_zero_or_none_patches_nothing(seed, fake_torch) -> None:
    orig = np.random.seed
    with twc.seeded_training(seed):
        assert np.random.seed is orig
    assert np.random.seed is orig
    assert fake_torch == []


@pytest.mark.parametrize("seed", (1, 2, 7))
def test_a_nonzero_seed_offsets_every_reseed(seed, fake_torch) -> None:
    expected = {}
    for s in (0, 1, 5, 42):
        expected[s] = _draw(s + twc.SEED_STRIDE * seed)
    with twc.seeded_training(seed):
        for s in (0, 1, 5, 42):
            assert np.array_equal(_draw(s), expected[s])
    assert fake_torch == [seed]


def test_the_offset_wraps_into_numpys_seed_range(fake_torch) -> None:
    big = 2**32 - 1
    with twc.seeded_training(big):
        got = _draw(3)
    assert np.array_equal(got, _draw((3 + twc.SEED_STRIDE * big) % 2**32))


def test_seed_none_inside_the_patch_stays_unseeded(fake_torch) -> None:
    """``np.random.seed()`` with no argument means fresh entropy; the patch must
    not turn it into a fixed seed."""
    with twc.seeded_training(3):
        np.random.seed()
        a = np.random.permutation(10**6)
        np.random.seed(None)
        b = np.random.permutation(10**6)
    assert not np.array_equal(a, b)


def test_the_patch_is_removed_on_exit_and_on_an_exception(fake_torch) -> None:
    orig = np.random.seed
    with twc.seeded_training(4):
        assert np.random.seed is not orig
    assert np.random.seed is orig
    with pytest.raises(RuntimeError):
        with twc.seeded_training(4):
            raise RuntimeError("train_seg failed")
    assert np.random.seed is orig


def _epoch_stream(n_epochs):
    """The draws train_seg makes: a per-epoch reseed then an image order."""
    out = []
    for iepoch in range(n_epochs):
        np.random.seed(iepoch)
        out.append(np.random.choice(np.arange(50), size=(20,)))
    return np.stack(out)


def test_same_seed_same_stream_different_seed_different_stream(fake_torch) -> None:
    with twc.seeded_training(1):
        a1 = _epoch_stream(12)
    with twc.seeded_training(1):
        a2 = _epoch_stream(12)
    with twc.seeded_training(2):
        b = _epoch_stream(12)
    unseeded = _epoch_stream(12)
    assert np.array_equal(a1, a2)
    assert not np.array_equal(a1, b)
    assert not np.array_equal(a1, unseeded)
    with twc.seeded_training(0):
        assert np.array_equal(_epoch_stream(12), unseeded)


def test_the_train_seg_call_runs_inside_the_seed_patch() -> None:
    """From the AST: a call moved out of the ``with`` would train every seed alike."""
    source = (Path(__file__).parent / "train_worker_cellpose.py").read_text()
    tree = ast.parse(source)
    withs = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.With)
        and any(
            isinstance(item.context_expr, ast.Call)
            and getattr(item.context_expr.func, "id", None) == "seeded_training"
            for item in node.items
        )
    ]
    assert len(withs) == 1
    inner = [
        n
        for n in ast.walk(withs[0])
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "train_seg"
    ]
    assert len(inner) == 1
    arg = withs[0].items[0].context_expr.args[0]
    assert "seed" in ast.get_source_segment(source, arg)


# --- the entry: who may pass it, and where it is recorded ---------------------


def test_only_the_cellpose_trainer_offers_a_seed() -> None:
    assert trainers.CELLPOSE.has(trainers.FEATURE_TRAINING_SEED)
    assert not trainers.MICROSAM.has(trainers.FEATURE_TRAINING_SEED)
    assert trainers.FEATURE_TRAINING_SEED in trainers.FEATURES


def test_the_seed_is_shown_in_the_runs_config() -> None:
    assert "seed" in training.RUN_CONFIG_FIELDS
    shown = training.config_for_display({"seed": 3, "train_images": ["/x"]})
    assert shown == {"seed": 3}
    # Without one the run looks as it always did, and so does its shared record.
    assert training.config_for_display({"seed": 0, "n_epochs": 5}) == {"n_epochs": 5}


BASE_KWARGS = dict(
    train_images=["i"],
    train_labels=["l"],
    val_images=None,
    val_labels=None,
    model_type="cpsam",
    n_epochs=1,
    n_objects_per_batch=8,
    patch_size=512,
    diam_mean=30.0,
    train_tile_size=None,
    batch_size=1,
    learning_rate=1e-5,
    val_fraction=0.2,
    n_samples=None,
    resume_session_id=None,
    dataset_artifact_id=None,
    init_checkpoint=None,
    init_from_pool=None,
    init_from_pool_version=None,
    pool_token=None,
    metrics=None,
    label="",
    seed=0,
)


class _PastTheGuard(Exception):
    """Raised by the stub runtime check: the request was accepted."""


class _Replica:
    _training_enabled_arg = None

    def __init__(self) -> None:
        self._training_tasks: dict = {}

    async def _check_runtime_available(self, model_type=None) -> None:
        raise _PastTheGuard(model_type)


class _CapturingReplica(_Replica):
    def __init__(self) -> None:
        super().__init__()
        self.params: dict = {}

    async def _check_runtime_available(self, model_type=None) -> None:
        return None

    async def _require_runtime_store_writable(self, model_type=None) -> None:
        return None

    async def _runtime_gpu_memory(self, model_type=None) -> dict:
        return {"available": False}

    async def _refuse_unavailable_base_checkpoint(self, model_type) -> None:
        return None

    async def _run_training(self, session_id, model_type, *args, **kwargs) -> None:
        self.params = args[-1] if args else kwargs["params"]


async def _call(replica=None, **overrides):
    fn = entry.EntryApp.func_or_class.start_training.__get__(replica or _Replica())
    return await fn(**{**BASE_KWARGS, **overrides})


@pytest.mark.asyncio
async def test_a_nonzero_seed_is_refused_for_micro_sam() -> None:
    with pytest.raises(trainers.TrainingRequestRefused) as excinfo:
        await _call(model_type="vit_l_lm", seed=1)
    assert excinfo.value.code == trainers.RefusalCode.FEATURE_UNSUPPORTED
    assert "seed" in str(excinfo.value)


@pytest.mark.asyncio
async def test_seed_zero_is_accepted_for_micro_sam() -> None:
    """The default must not start refusing every micro-sam run."""
    with pytest.raises(_PastTheGuard):
        await _call(model_type="vit_l_lm", seed=0)


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type", ("cpsam", "cpdino"))
async def test_a_nonzero_seed_is_accepted_for_cellpose(model_type) -> None:
    with pytest.raises(_PastTheGuard):
        await _call(model_type=model_type, seed=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", (0, 3))
async def test_the_seed_reaches_the_subprocess_params(
    seed, tmp_path, monkeypatch
) -> None:
    # training.sessions_root() hangs off Path.home(); keep it in tmp_path.
    monkeypatch.setenv("HOME", str(tmp_path))
    replica = _CapturingReplica()
    await _call(replica=replica, model_type="cpsam", seed=seed)
    await asyncio.sleep(0)
    assert replica.params.get("seed") == seed
