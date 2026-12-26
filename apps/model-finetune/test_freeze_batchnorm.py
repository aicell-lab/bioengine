"""``freeze_batchnorm``: keep BatchNorm in eval mode while micro-SAM trains.

In train mode a BatchNorm layer folds every batch's statistics into its running
mean and variance. At batch size 1 that replaces the base model's statistics
with one patch's. In micro-SAM only the AIS decoder (torch_em's UNETR) has
BatchNorm. The option keeps those layers in eval mode for the whole of
``train_sam``, so their running statistics are used and never updated, while
their affine weights still train.

What these tests prove. With real torch on CPU:

* under the option, a model trained the way torch_em trains (``model.train()``
  at the start of every epoch, then forward, backward, step) ends with every
  BatchNorm layer's ``running_mean``, ``running_var`` and
  ``num_batches_tracked`` exactly as they started, and the layers' weights did
  train; without it, the same loop moves the statistics (the control that shows
  the assertion can fail);
* ``train_worker.main`` honours the run's param: driven end to end with a
  stand-in ``train_sam`` that builds and trains such a model, the option ON
  leaves the statistics unchanged and records it on the run's status, and OFF
  leaves today's behaviour (statistics move, nothing recorded);
* a freeze that did not hold fails the run instead of reporting success;
* ``start_training`` carries the value into the subprocess params, and refuses
  it for a trainer that does not take it.

What they do NOT prove: that micro-sam 1.8.11's real ``train_sam`` and torch_em's
UNETR go through ``_BatchNorm.forward`` (micro-sam and torch_em are absent from
this suite's image). That was measured on a live worker and is reported on the
pull request.
"""

from __future__ import annotations

import asyncio
import sys
import types

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

import entry  # noqa: E402
import trainers  # noqa: E402
import training  # noqa: E402
import train_worker  # noqa: E402


class _Decoder(nn.Module):
    """A UNETR-like stand-in: conv blocks with BatchNorm, plus one LayerNorm
    (SAM's encoder norm), which the option must leave alone."""

    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(8)
        self.block = nn.Sequential(
            nn.Conv2d(1, 4, 3, padding=1),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.Conv2d(4, 4, 3, padding=1),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.Conv2d(4, 1, 1),
        )

    def forward(self, x):
        return self.block(self.ln(x))


def _bn_layers(model):
    return [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]


def _stats(model):
    return [
        (
            m.running_mean.clone(),
            m.running_var.clone(),
            m.num_batches_tracked.clone(),
        )
        for m in _bn_layers(model)
    ]


def _stats_equal(a, b):
    return all(
        torch.equal(x, y) for la, lb in zip(a, b) for x, y in zip(la, lb)
    ) and len(a) == len(b)


def _train_like_torch_em(model, n_epochs=2, n_batches=3):
    """torch_em's DefaultTrainer shape: train() each epoch, eval() to
    validate. Inputs are shifted so batch statistics differ from (0, 1)."""
    gen = torch.Generator().manual_seed(0)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(n_epochs):
        model.train()
        for _ in range(n_batches):
            x = torch.randn(1, 1, 8, 8, generator=gen) * 3 + 5
            loss = model(x).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            model(torch.randn(1, 1, 8, 8, generator=gen) * 3 + 5)


# --- the freeze itself -------------------------------------------------------


def test_without_the_option_training_moves_the_running_statistics():
    """The control: the loop below does move BN statistics, so the frozen
    assertion that follows is one that can fail."""
    torch.manual_seed(0)
    model = _Decoder()
    before = _stats(model)
    _train_like_torch_em(model)
    assert not _stats_equal(before, _stats(model))


def test_frozen_batchnorm_keeps_running_statistics_exactly():
    torch.manual_seed(0)
    model = _Decoder()
    before = _stats(model)
    weights_before = [m.weight.detach().clone() for m in _bn_layers(model)]
    with train_worker.frozen_batchnorm() as report:
        _train_like_torch_em(model)
    assert _stats_equal(before, _stats(model))
    assert report.n_layers == 2
    assert report.changed_layers() == []
    # The affine weights still trained: frozen statistics, not frozen layers.
    assert any(
        not torch.equal(w0, m.weight.detach())
        for w0, m in zip(weights_before, _bn_layers(model))
    )


def test_the_freeze_is_scoped_to_the_context():
    """Leaving the context restores BatchNorm, so nothing after it is frozen."""
    from torch.nn.modules.batchnorm import _BatchNorm

    original = _BatchNorm.forward
    with train_worker.frozen_batchnorm():
        assert _BatchNorm.forward is not original
    assert _BatchNorm.forward is original

    torch.manual_seed(0)
    model = _Decoder()
    before = _stats(model)
    _train_like_torch_em(model)
    assert not _stats_equal(before, _stats(model))


def test_a_layer_built_inside_the_context_is_frozen_from_its_first_forward():
    """train_sam builds its model inside the call, and a fresh module is in
    train mode before anyone calls train() -- the first forward must already
    be frozen."""
    with train_worker.frozen_batchnorm() as report:
        model = _Decoder()
        before = _stats(model)
        model(torch.randn(1, 1, 8, 8) * 3 + 5)
    assert _stats_equal(before, _stats(model))
    assert report.n_layers == 2


def test_a_freeze_that_did_not_hold_fails_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "sessions_root", lambda: tmp_path / "sessions")
    sid = training.new_session_id()
    training.write_status(sid, status="TRAINING")
    model = _Decoder()
    with train_worker.frozen_batchnorm() as report:
        model(torch.randn(1, 1, 8, 8))
    # Something outside BatchNorm.forward moved the statistics.
    _bn_layers(model)[1].running_mean.add_(1.0)
    with pytest.raises(RuntimeError, match="1 of 2 BatchNorm layers changed"):
        train_worker.check_frozen_batchnorm(sid, report)
    st = training.read_status(sid)
    assert st["batchnorm_stats_unchanged"] is False
    assert st["batchnorm_layers_frozen"] == 2


# --- train_worker.main honours the run's param --------------------------------


@pytest.fixture
def stand_in_micro_sam(tmp_path, monkeypatch):
    """train_worker.main against a stand-in micro_sam whose train_sam builds a
    BN model, trains it like torch_em and writes the checkpoint file."""
    monkeypatch.setattr(training, "sessions_root", lambda: tmp_path / "sessions")
    seen = {}

    def default_sam_loader(**kwargs):
        return object()

    def train_sam(*, name, save_root, n_epochs, **kwargs):
        torch.manual_seed(0)
        model = _Decoder()
        seen["before"] = _stats(model)
        _train_like_torch_em(model, n_epochs=n_epochs)
        seen["after"] = _stats(model)
        ckpt = training.checkpoint_path(name)
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(b"ckpt")

    mst = types.ModuleType("micro_sam.training")
    mst.default_sam_loader = default_sam_loader
    mst.train_sam = train_sam
    ms = types.ModuleType("micro_sam")
    ms.training = mst
    monkeypatch.setitem(sys.modules, "micro_sam", ms)
    monkeypatch.setitem(sys.modules, "micro_sam.training", mst)
    monkeypatch.setattr(train_worker, "make_sampler", lambda: None)
    monkeypatch.setattr(train_worker, "_epochs_completed", lambda sid: 1)
    monkeypatch.setattr(training, "load_ignore_masks", lambda *a: None)

    def run(**extra):
        sid = training.new_session_id()
        training.write_status(sid, status="PREPARING", backend="microsam")
        params = dict(
            model_type="vit_b_lm",
            n_epochs=2,
            batch_size=1,
            learning_rate=1e-5,
            patch_shape=[8, 8],
            train_images=["a"],
            train_labels=["b"],
            val_images=["c"],
            val_labels=["d"],
            **extra,
        )
        training.write_training_params(sid, params)
        train_worker.main(sid)
        return training.read_status(sid), seen

    return run


def test_main_with_the_option_leaves_the_statistics_unchanged(stand_in_micro_sam):
    st, seen = stand_in_micro_sam(freeze_batchnorm=True)
    assert st["status"] == "COMPLETED", st.get("message")
    assert _stats_equal(seen["before"], seen["after"])
    assert st["freeze_batchnorm"] is True
    assert st["batchnorm_layers_frozen"] == 2
    assert st["batchnorm_stats_unchanged"] is True


@pytest.mark.parametrize("extra", ({}, {"freeze_batchnorm": False}))
def test_main_without_the_option_is_unchanged(stand_in_micro_sam, extra):
    """Absent (every run before this option) and False both train BN as before
    and record nothing about it."""
    st, seen = stand_in_micro_sam(**extra)
    assert st["status"] == "COMPLETED", st.get("message")
    assert not _stats_equal(seen["before"], seen["after"])
    assert "freeze_batchnorm" not in st
    assert "batchnorm_layers_frozen" not in st


# --- start_training -----------------------------------------------------------


BASE_KWARGS = dict(
    train_images=["i"],
    train_labels=["l"],
    val_images=None,
    val_labels=None,
    model_type="vit_b_lm",
    n_epochs=1,
    n_objects_per_batch=8,
    patch_size=512,
    diam_mean=30.0,
    train_tile_size=None,
    batch_size=1,
    learning_rate=1e-5,
    freeze_batchnorm=False,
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
)


class _CapturingReplica:
    """Runs start_training up to handing its params to the training task."""

    _training_enabled_arg = None

    def __init__(self):
        self._training_tasks = {}
        self.params = {}

    async def _check_runtime_available(self, model_type=None):
        return None

    async def _require_runtime_store_writable(self, model_type=None):
        return None

    async def _refuse_unavailable_base_checkpoint(self, model_type=None):
        return None

    async def _runtime_gpu_memory(self, model_type=None):
        return {"available": False}

    async def _run_training(self, session_id, model_type, *args, **kwargs):
        self.params = args[-1] if args else kwargs["params"]


async def _start(replica, **overrides):
    fn = entry.EntryApp.func_or_class.start_training.__get__(replica)
    return await fn(**{**BASE_KWARGS, **overrides})


@pytest.fixture
def _home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.mark.asyncio
@pytest.mark.parametrize("value", (True, False))
async def test_the_option_reaches_the_subprocess_params(_home, value):
    replica = _CapturingReplica()
    await _start(replica, freeze_batchnorm=value)
    await asyncio.sleep(0)
    assert replica.params["freeze_batchnorm"] is value


@pytest.mark.asyncio
async def test_a_trainer_without_the_option_refuses_it(_home):
    replica = _CapturingReplica()
    with pytest.raises(trainers.TrainingRequestRefused) as exc:
        await _start(replica, model_type="cpsam", freeze_batchnorm=True)
    assert exc.value.code == trainers.RefusalCode.FEATURE_UNSUPPORTED
    assert "microsam" in str(exc.value)
    assert replica.params == {}


@pytest.mark.asyncio
async def test_a_trainer_without_the_option_still_trains_with_it_off(_home):
    replica = _CapturingReplica()
    await _start(replica, model_type="cpsam", freeze_batchnorm=False)
    await asyncio.sleep(0)
    assert replica.params["freeze_batchnorm"] is False


def test_the_option_is_advertised_for_micro_sam_only():
    assert entry.TRAINING_PARAM_BACKENDS["freeze_batchnorm"] == [
        "microsam",
        "microsam-interactive",
    ]


def test_the_option_is_shown_in_the_run_config():
    assert "freeze_batchnorm" in training.RUN_CONFIG_FIELDS
