"""How long a run is when the caller does not say, and what the caller is told."""

import math

import pytest

import training
import training_length as tl
import train_worker_cellpose as twc


N = tl.MIN_STEPS  # every expectation follows the number


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
def test_CELLPOSE_makes_at_least_the_minimum_and_nothing_changes_where_it_was_enough(
    batch,
):
    raised = kept = 0
    for n in [*range(1, N // 2), 10 * N]:
        before = tl.cellpose_plan(5, n, batch, None)
        after = tl.cellpose_plan(5, n, batch, N)
        assert before[:2] == tl.cellpose_schedule(5, n), "without the rule as ever"
        if before[2] >= N:
            assert after == before
            kept += 1
            continue
        k, images, steps = after
        # Below 100 Cellpose epochs its rate is not lowered at the end.
        assert 5 * k == tl.CELLPOSE_MIN_EPOCHS < 100 and images % batch == 0
        assert N <= steps < N + tl.CELLPOSE_MIN_EPOCHS
        assert steps == 5 * k * images // batch
        raised += 1
    assert raised > 20 and kept


@pytest.mark.parametrize("held_back", [True, False])
@pytest.mark.parametrize("given", [3, 10])
def test_the_steps_count_on_the_images_that_TRAIN(given, held_back):
    """Whether or not some are held back for the check, it is the full number, in the
    reply and in the worker."""
    trained = tl.training_images(given, 0, 0.2) if held_back else given
    assert trained == ({3: 2, 10: 8}[given] if held_back else given)
    assert tl.at_the_start(True, None, None, 1, trained)["n_steps"] == N
    k, images, steps = tl.cellpose_plan(tl.DEFAULT_EPOCHS, trained, 1, N)
    assert steps == N == tl.DEFAULT_EPOCHS * k * images


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
def test_MANY_images_get_the_steps_AND_five_passes(batch):
    for n in range(11, 6 * N // 5):
        k, images, steps = tl.cellpose_plan(tl.DEFAULT_EPOCHS, n, batch, N)
        drawn = tl.DEFAULT_EPOCHS * k * (images or n)
        assert steps >= N
        # Short epochs hold whole images, so five passes can miss a few of them.
        assert drawn >= 0.98 * 5 * n


def test_the_recipe_that_the_paper_tests():
    """50 epochs of 10 images when the number is 500; the shape of it at any number."""
    k, images, _ = tl.cellpose_plan(5, 2, 1, 500)
    assert (5 * k, images) == (50, 10)


@pytest.mark.parametrize("epochs", [1, 2, 5, 20, 50, 120])
def test_a_length_of_the_CALLER_changes_nothing(epochs):
    for n in (1, 2, 8, 40):
        assert tl.cellpose_plan(epochs, n, 1, None)[:2] == tl.cellpose_schedule(
            epochs, n
        )
    assert tl.samples_for(8, epochs, 1, None) is None


@pytest.mark.parametrize("batch", [1, 2])
def test_MICRO_SAM_gets_more_crops_and_not_more_epochs(batch):
    enough = math.ceil(N / 5) * batch
    assert tl.samples_for(enough, 5, batch, N) is None
    more = tl.samples_for(enough - batch, 5, batch, N)
    assert N <= 5 * math.ceil(more / batch) < N + 5


@pytest.mark.parametrize(
    "every_image_once,n_epochs,n_samples,least",
    [
        (True, None, None, N),
        (True, 5, None, None),
        (True, None, 30, N),  # Cellpose never looks at n_samples
        (False, None, None, N),
        (False, None, 30, None),
        (False, 2, None, None),
    ],
)
def test_WHAT_counts_as_a_length_of_the_caller(
    every_image_once, n_epochs, n_samples, least
):
    assert tl.least_steps(every_image_once, n_epochs, n_samples) == least


@pytest.mark.parametrize("n_epochs", [None, 1, 2, 5, 20, 60])
@pytest.mark.parametrize("batch", [1, 2, 3, 4])
def test_the_REPLY_and_the_worker_count_the_same(n_epochs, batch):
    for n in range(1, 420):
        said = tl.at_the_start(True, n_epochs, None, batch, n)
        least = tl.least_steps(True, n_epochs, None)
        done = tl.cellpose_plan(n_epochs or tl.DEFAULT_EPOCHS, n, batch, least)[2]
        assert said["n_steps"] == done
        if n_epochs is None and n > 1:
            assert said["length_warning"] is None, "the app does not warn of itself"


def test_the_README_names_the_number():
    from pathlib import Path

    text = " ".join(Path(tl.__file__).with_name("README.md").read_text().split())
    assert f"at least {N} training steps" in text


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
    # It must be true whichever of the two the caller gave.
    assert "n_epochs" not in few and "n_samples" not in few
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
        ("cpsam", {}, 5, N, tl.cellpose_plan(5, 2, 1, N)[2], False),
        ("cpsam", {"n_samples": 30}, 5, N, tl.cellpose_plan(5, 2, 1, N)[2], False),
        ("cpsam", {"n_epochs": 5}, 5, None, 10, True),
        ("cpsam", {"n_epochs": N}, N, None, 2 * N, False),
        ("vit_b_lm", {}, 5, N, None, False),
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
    monkeypatch.setattr("cellpose_weights.ensure", lambda name: None)
    k, drawn, most = tl.cellpose_plan(5, 2, 1, N)
    for least, epochs, images, steps in ((N, 5 * k, drawn, most), (None, 10, 1, 10)):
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
        # Five epochs of so many images are what a contribution is weighed by.
        assert 5 * status["images_per_epoch"] == epochs * images
        assert bool(status["length_warning"]) == (steps < tl.MIN_STEPS)
