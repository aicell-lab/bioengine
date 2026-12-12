"""``start_training(select_best_by="instance_f1")``: per-epoch score, best epoch served.

Plain pytest. The score and the bookkeeping are numpy; the two trainers' halves
are exercised with their ML collaborators replaced (a fake cellpose model, a fake
torch_em trainer), because what is under test is which weights end up in the
served checkpoint, not cellpose or micro-sam themselves. The cellpose half needs
torch for its state-dict copy and is skipped without it.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import val_select  # noqa: E402


def _disc(shape, centres, r=6):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    lab = np.zeros(shape, np.int32)
    for i, (cy, cx) in enumerate(centres, start=1):
        lab[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = i
    return lab


GT = _disc((64, 64), [(12, 12), (12, 40), (40, 12), (40, 40)])


# --- the score -----------------------------------------------------------------


def test_pooled_f1_perfect_relabelled_prediction_scores_one():
    pred = GT.copy()
    pred[GT == 1], pred[GT == 2] = 2, 1  # ids differ, objects identical
    assert val_select.pooled_f1([GT], [pred]) == 1.0


def test_pooled_f1_counts_misses_and_false_positives():
    pred = np.where(np.isin(GT, [1, 2]), GT, 0)  # 2 of 4 found
    pred[60:63, 60:63] = 9  # one spurious object
    # tp=2, fp=1, fn=2 -> F1 = 4 / (4 + 1 + 2)
    assert val_select.pooled_f1([GT], [pred]) == pytest.approx(4 / 7)


def test_pooled_f1_rejects_a_match_below_half_overlap():
    shifted = np.roll(GT, 9, axis=1)  # each disc overlaps its gt by < 50%
    assert val_select.pooled_f1([GT], [shifted]) == 0.0


def test_pooled_f1_pools_before_forming_f1():
    empty = np.zeros_like(GT)
    # image A perfect (tp 4), image B all missed (fn 4): pooled F1 = 8/12, not mean(1, 0)
    assert val_select.pooled_f1([GT, GT], [GT, empty]) == pytest.approx(8 / 12)


def test_best_tracker_keeps_the_earlier_epoch_on_a_tie_and_skips_none():
    t = val_select.BestTracker()
    assert t.observe(0.4) is True
    assert t.observe(None) is False
    assert t.observe(0.7) is True
    assert t.observe(0.7) is False
    assert t.observe(0.6) is False
    assert (t.scores, t.best_epoch, t.best_score) == (
        [0.4, None, 0.7, 0.7, 0.6],
        2,
        0.7,
    )
    f = t.status_fields("instance_f1")
    assert f["val_scores"] == t.scores and f["best_epoch"] == 2


@pytest.mark.parametrize(
    "value, has_val, ok",
    [
        (None, False, True),
        ("instance_f1", True, True),
        ("instance_f1", False, False),
        ("loss", True, False),
    ],
)
def test_validate_select_best_by(value, has_val, ok):
    if ok:
        assert val_select.validate_select_best_by(value, has_val) == value
    else:
        with pytest.raises(ValueError):
            val_select.validate_select_best_by(value, has_val)


def test_select_best_by_is_part_of_the_displayed_run_config():
    import training

    assert "select_best_by" in training.RUN_CONFIG_FIELDS


# --- the serving paths and the scorer share one input/inference definition -----


def test_microsam_serving_path_formats_input_through_val_select(monkeypatch):
    import runtime

    seen = []
    monkeypatch.setattr(val_select, "sam_image_format", lambda a: seen.append(a) or "x")
    cls = getattr(
        runtime.RuntimeApp, "func_or_class", runtime.RuntimeApp
    )  # unwrap the Serve Deployment
    assert cls._to_image_format(np.zeros((4, 4))) == "x"
    assert len(seen) == 1


def test_cellpose_serving_path_uses_the_shared_input_and_eval_kwargs(monkeypatch):
    import runtime_cellpose

    calls = {}

    class FakeModel:
        def eval(self, imgs, **kw):
            calls["kw"] = kw
            calls["img"] = imgs[0]
            return [np.zeros((4, 4), np.int32)], None, None

    cls = getattr(
        runtime_cellpose.CellposeRuntime,
        "func_or_class",
        runtime_cellpose.CellposeRuntime,
    )
    rt = object.__new__(cls)
    rt._ensure_model = lambda checkpoint, model_type="cpsam": FakeModel()
    rt._segment(np.ones((4, 4)), {}, None)
    assert calls["kw"] == val_select.cellpose_serve_eval_kwargs()
    assert calls["img"].shape == (4, 4, 3)
    assert runtime_cellpose._SERVE_DIAMETER == val_select.CELLPOSE_SERVE_DIAMETER


# --- cellpose: the best epoch's weights end up in the served checkpoint ---------


def test_cellpose_selector_serves_the_best_epoch_and_keeps_the_last(tmp_path):
    torch = pytest.importorskip("torch")
    import train_worker_cellpose as twc

    net = torch.nn.Linear(2, 2)
    # Epoch e's masks: epoch 1 is the only perfect one, so it must be served.
    per_epoch = [np.zeros_like(GT), GT, np.where(GT == 1, 1, 0)]

    class FakeModel:
        def __init__(self):
            self.calls = 0
            self.net = net

        def eval(self, imgs, **kw):
            assert kw == val_select.cellpose_serve_eval_kwargs()
            out = [per_epoch[self.calls]] * len(imgs)
            self.calls += 1
            return out, None, None

    reader = lambda f: GT if "lab" in f else np.zeros((64, 64), np.float32)
    sel = twc.BestEpochSelector(FakeModel(), net, ["img"], ["lab"], torch, reader)
    weights = []
    for e in range(3):
        with torch.no_grad():
            net.weight.fill_(float(e))
        weights.append(float(e))
        sel.on_epoch(e + 1, [])
    assert sel.tracker.scores == [0.0, 1.0, pytest.approx(2 / 5)]
    assert sel.tracker.best_epoch == 1

    ckpt = tmp_path / "models" / "model"
    ckpt.parent.mkdir()
    torch.save(net.state_dict(), ckpt)  # what train_seg leaves: the LAST epoch
    assert sel.finish(ckpt) is True
    served = torch.load(ckpt)
    last = torch.load(ckpt.with_name("model_last"))
    assert float(served["weight"][0, 0]) == 1.0  # epoch 1
    assert float(last["weight"][0, 0]) == 2.0  # epoch 2 kept beside it
    assert float(net.weight[0, 0]) == 1.0  # in-memory net = the served weights


def test_cellpose_selector_leaves_the_checkpoint_alone_when_the_last_epoch_is_best(
    tmp_path,
):
    torch = pytest.importorskip("torch")
    import train_worker_cellpose as twc

    net = torch.nn.Linear(2, 2)

    class FakeModel:
        net = None

        def eval(self, imgs, **kw):
            return [GT], None, None

    sel = twc.BestEpochSelector(FakeModel(), net, ["i"], ["lab"], torch, lambda f: GT)
    sel.on_epoch(1, [])
    ckpt = tmp_path / "model"
    ckpt.write_bytes(b"last")
    assert sel.finish(ckpt) is False
    assert ckpt.read_bytes() == b"last" and not ckpt.with_name("model_last").exists()


def test_cellpose_selector_records_a_failed_score_instead_of_failing_the_run():
    torch = pytest.importorskip("torch")
    import train_worker_cellpose as twc

    class Broken:
        net = None

        def eval(self, imgs, **kw):
            raise RuntimeError("out of memory")

    sel = twc.BestEpochSelector(
        Broken(), torch.nn.Linear(1, 1), ["i"], ["l"], torch, lambda f: GT
    )
    sel.on_epoch(1, [])
    assert sel.tracker.scores == [None]
    assert "out of memory" in sel.status_fields("instance_f1")["val_score_errors"][0]


def test_cellpose_selector_scores_a_copy_in_the_serving_dtype():
    """infer loads the checkpoint in bfloat16 while training runs float32, so the
    score must come from a bfloat16 copy holding the CURRENT weights -- and the
    training net must come out untouched, still in train mode, still on the model."""
    torch = pytest.importorskip("torch")
    import train_worker_cellpose as twc

    net = torch.nn.Linear(2, 2)
    net.train()
    seen = []

    class FakeModel:
        def __init__(self):
            self.net = net

        def eval(self, imgs, **kw):
            n = self.net
            seen.append((n is net, n.weight.dtype, n.training, float(n.weight[0, 0])))
            return [GT] * len(imgs), None, None

    model = FakeModel()
    sel = twc.BestEpochSelector(
        model, net, ["i"], ["lab"], torch, lambda f: GT, serve_dtype=torch.bfloat16
    )
    for e in (1.0, 2.0):
        with torch.no_grad():
            net.weight.fill_(e)
        sel.on_epoch(1, [])
    assert seen == [
        (False, torch.bfloat16, False, 1.0),
        (False, torch.bfloat16, False, 2.0),
    ]
    assert model.net is net and net.training and net.weight.dtype == torch.float32


def test_cellpose_serving_loads_the_model_in_the_dtype_the_scorer_uses(monkeypatch):
    import runtime_cellpose

    built = []

    class _Models:
        @staticmethod
        def CellposeModel(**kw):
            built.append(kw)
            return object()

    fake = types.ModuleType("cellpose")
    fake.models = _Models
    monkeypatch.setitem(sys.modules, "cellpose", fake)
    cls = getattr(
        runtime_cellpose.CellposeRuntime,
        "func_or_class",
        runtime_cellpose.CellposeRuntime,
    )
    rt = object.__new__(cls)
    rt._loaded_key, rt._model = None, None
    rt._release_model = lambda: None
    rt._device = lambda: "cpu"
    rt._ensure_model("/x/model", "cpsam")
    assert built and built[0]["use_bfloat16"] is val_select.CELLPOSE_SERVE_BFLOAT16


# --- micro-sam: torch_em's per-epoch latest.pt is scored, best becomes best.pt ---


@pytest.fixture
def fake_torch_em(monkeypatch):
    """A stand-in torch_em DefaultTrainer whose save_checkpoint writes a file."""

    class DefaultTrainer:
        def __init__(self, folder):
            self.checkpoint_folder = str(folder)

        def save_checkpoint(
            self, name, current_metric, best_metric, train_time=0.0, **extra
        ):
            Path(self.checkpoint_folder, f"{name}.pt").write_text(
                extra.get("tag", name)
            )

    mod = types.ModuleType("torch_em.trainer.default_trainer")
    mod.DefaultTrainer = DefaultTrainer
    monkeypatch.setitem(sys.modules, "torch_em", types.ModuleType("torch_em"))
    monkeypatch.setitem(
        sys.modules, "torch_em.trainer", types.ModuleType("torch_em.trainer")
    )
    monkeypatch.setitem(sys.modules, "torch_em.trainer.default_trainer", mod)
    return DefaultTrainer


def test_score_each_epoch_fires_on_latest_only_and_restores_the_method(
    tmp_path, fake_torch_em
):
    import train_worker as tw

    original = fake_torch_em.save_checkpoint
    seen = []
    trainer = fake_torch_em(tmp_path)
    with tw.score_each_epoch(lambda p: seen.append((p.name, p.read_text()))):
        trainer.save_checkpoint("best", 1.0, 1.0, tag="b0")
        trainer.save_checkpoint("latest", 1.0, 1.0, tag="e0")
        trainer.save_checkpoint("latest", 0.9, 0.9, tag="e1")
    assert seen == [("latest.pt", "e0"), ("latest.pt", "e1")]
    assert fake_torch_em.save_checkpoint is original


def test_microsam_scorer_makes_the_best_scoring_epoch_best_pt(tmp_path, fake_torch_em):
    import train_worker as tw

    scorer = tw.BestEpochScorer.__new__(tw.BestEpochScorer)
    scorer.imgs, scorer.gts = [np.zeros((64, 64))], [GT]
    scorer.tracker, scorer.errors, scorer.best_file = val_select.BestTracker(), [], None
    # The epoch's masks are chosen by which file is being scored.
    masks = {"e0": np.zeros_like(GT), "e1": GT, "e2": np.where(GT == 1, 1, 0)}
    scorer.predict = lambda ckpt: [masks[Path(ckpt).read_text()]]

    trainer = fake_torch_em(tmp_path)
    with tw.score_each_epoch(scorer.on_latest):
        for e in range(3):
            trainer.save_checkpoint("latest", 1.0, 1.0, tag=f"e{e}")
            if e == 0:  # torch_em's loss rule picked epoch 0
                trainer.save_checkpoint("best", 1.0, 1.0, tag="e0")
    assert scorer.tracker.scores == [0.0, 1.0, pytest.approx(2 / 5)]
    served = tmp_path / "best.pt"
    assert scorer.finish(served) is True
    assert served.read_text() == "e1"
    assert (tmp_path / "best_by_loss.pt").read_text() == "e0"


def test_score_each_epoch_refuses_an_unexpected_signature(monkeypatch, fake_torch_em):
    import train_worker as tw

    monkeypatch.setattr(
        fake_torch_em, "save_checkpoint", lambda self, name, metric: None
    )
    with pytest.raises(RuntimeError, match="signature"):
        with tw.score_each_epoch(lambda p: None):
            pass
