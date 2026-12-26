"""How long a run is when the caller does not say, and what the caller is told."""

import math

import pytest

import training
import training_length as tl
import train_worker_cellpose as twc


@pytest.mark.parametrize("batch", [1, 2, 3])
@pytest.mark.parametrize("n", [1, 2, 8, 9, 10, 40, 99, 100, 101, 400])
def test_CELLPOSE_makes_at_least_the_minimum_and_no_more_than_before_when_it_was_enough(
    n, batch
):
    before = tl.DEFAULT_EPOCHS * math.ceil(n / batch)
    plan = tl.cellpose_plan(n, batch, tl.MIN_STEPS)
    if before >= tl.MIN_STEPS:
        assert plan is None, "a run that is long enough stays as it is"
        return
    k, images = plan
    epochs = tl.DEFAULT_EPOCHS * k
    assert epochs * math.ceil(images / batch) == tl.MIN_STEPS
    # 50 epochs: Cellpose lowers the rate at the end from 100 on, and warms up for 10.
    assert epochs == tl.CELLPOSE_EPOCHS and images == 10 * batch


def test_a_length_of_the_CALLER_changes_nothing():
    assert tl.cellpose_plan(2, 1, None) is None
    assert tl.samples_for(8, 5, 1, None) is None


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("per_epoch,enough", [(8, False), (99, False), (200, True)])
def test_MICRO_SAM_gets_more_crops_and_not_more_epochs(per_epoch, enough, batch):
    more = tl.samples_for(per_epoch, 5, batch, tl.MIN_STEPS)
    assert (more is None) == enough
    if more:
        assert 5 * math.ceil(more / batch) == tl.MIN_STEPS


@pytest.mark.parametrize(
    "given,val,fraction,left",
    [(1, 0, 0.2, 1), (2, 0, 0.2, 1), (3, 0, 0.2, 2), (10, 0, 0.2, 8), (10, 3, 0.2, 10)],
)
def test_the_images_TRAINED_ON_are_counted_as_the_app_splits_them(
    monkeypatch, tmp_path, given, val, fraction, left
):
    import numpy as np

    monkeypatch.setattr(training, "sessions_root", lambda: tmp_path)
    label = np.zeros((32, 32), "uint16")
    label[4:20, 4:20] = 1
    pair = (label.astype("uint8"), label)
    sid = "2026-12-26-180000-0000000e"
    made = training.materialize_pairs(
        sid, [pair] * given, [pair] * val or None, fraction, (32, 32)
    )
    assert tl.training_images(given, val, fraction) == left == made["n_train"]


def test_the_WARNING_names_the_steps_and_promises_nothing():
    assert tl.warning(tl.MIN_STEPS, 2) is None and tl.warning(None, 2) is None
    few = tl.warning(10, 2)
    assert "only 10 training steps" in few and str(tl.MIN_STEPS) in few
    one = tl.warning(tl.MIN_STEPS, 1)
    assert "One training image" in one and "steps" not in one
    for said in (few, one, tl.warning(10, 1)):
        assert said.endswith("Compare the result with the untouched model.")
        assert "better" not in said and "improve" not in said


# ── the calls themselves ─────────────────────────────────────────────────────


async def _start(monkeypatch, n_images=3, **kwargs):
    """start_training up to the run it starts: the record and the run's parameters."""
    import entry
    from test_run_owner_recorded import _capture_preparing_write

    write = training.write_status
    fn, inst, _ = _capture_preparing_write(monkeypatch)
    monkeypatch.setattr(training, "write_status", write)
    got = {}

    async def run(session_id, model_type, a, b, c, d, params):
        got.update(params)

    inst._run_training, inst._training_tasks = run, {}
    names = [f"{i}.tif" for i in range(n_images)]
    reply = await fn(
        inst, train_images=names, train_labels=names, context=None, **kwargs
    )
    for task in list(inst._training_tasks.values()):
        await task
    assert entry.training_length is tl
    return reply, got


@pytest.fixture(autouse=True)
def _home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,kwargs,epochs,least,steps,warned",
    [
        ("cpsam", {}, 5, tl.MIN_STEPS, tl.MIN_STEPS, False),
        ("cpsam", {"n_epochs": 5}, 5, None, 10, True),
        ("cpsam", {"n_epochs": 250}, 250, None, 500, False),
        ("vit_b_lm", {}, 5, tl.MIN_STEPS, None, False),
        ("vit_b_lm", {"n_epochs": 2, "n_samples": 30}, 2, None, 60, True),
        ("vit_b_lm", {"n_samples": 30}, 5, None, 150, True),
        ("vit_b_lm", {"n_epochs": 2}, 2, None, None, False),
    ],
)
async def test_the_REPLY_names_the_steps_and_the_run_gets_the_rule(
    monkeypatch, model, kwargs, epochs, least, steps, warned
):
    reply, params = await _start(monkeypatch, model_type=model, **kwargs)
    assert (params["n_epochs"], params["min_steps"]) == (epochs, least)
    assert reply.get("n_steps") == steps
    assert bool(reply["length_warning"]) == warned


@pytest.mark.asyncio
async def test_ONE_image_is_commented_on_at_once(monkeypatch):
    reply, _ = await _start(monkeypatch, n_images=1, model_type="cpsam")
    assert "One training image" in reply["length_warning"]


def test_the_published_parameter_has_NO_default_and_names_the_rule():
    import entry

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    spec = cls.start_training.__schema__["parameters"]["properties"]["n_epochs"]
    assert spec.get("default") is None
    assert f"at least {tl.MIN_STEPS} training steps" in spec["description"]


def test_the_CELLPOSE_worker_asks_for_these_steps(monkeypatch):
    """Through train_worker_cellpose.main with Cellpose replaced."""
    import sys
    import types

    asked = {}

    def train_seg(net, **kwargs):
        asked.update(kwargs)
        raise RuntimeError("enough seen")

    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.bfloat16, torch.float32 = "b", "f"
    cellpose = types.ModuleType("cellpose")
    models = types.ModuleType("cellpose.models")
    net = types.SimpleNamespace(dtype="f")
    models.CellposeModel = lambda **k: types.SimpleNamespace(net=net)
    train = types.ModuleType("cellpose.train")
    train.train_seg = train_seg
    cellpose.models, cellpose.train = models, train
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "cellpose", cellpose)
    monkeypatch.setitem(sys.modules, "cellpose.models", models)
    monkeypatch.setitem(sys.modules, "cellpose.train", train)
    monkeypatch.setattr(twc, "_measure_diameters", lambda files: {}, raising=False)
    for least, epochs, images, steps in ((500, 50, 10, 500), (None, 10, 1, 10)):
        sid = training.new_session_id()
        training.write_status(sid, status="PREPARING")
        training.write_training_params(
            sid,
            {
                "model_type": "cpsam",
                "n_epochs": 5,
                "min_steps": least,
                "learning_rate": 1e-5,
                "batch_size": 1,
                "train_images": ["a", "b"],
                "train_labels": ["a", "b"],
                "val_images": ["c"],
                "val_labels": ["c"],
            },
        )
        with pytest.raises(BaseException):
            twc.main(sid)
        assert (asked["n_epochs"], asked["nimg_per_epoch"]) == (epochs, images)
        status = training.get_status(sid)
        assert status["n_steps"] == steps
        assert bool(status["length_warning"]) == (steps < tl.MIN_STEPS)
