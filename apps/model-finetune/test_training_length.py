"""How long a run is when the caller does not say, and what the caller is told."""

import dataclasses
import math
import types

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
    [
        *[(n, 0, None, n) for n in (1, 2, 3, 5, 9)],  # few images: none held back
        *[(10, 0, None, 8), (20, 0, None, 16), (10, 3, None, 10)],
        # What the caller says always holds.
        *[(1, 0, 0.2, 1), (2, 0, 0.2, 1), (3, 0, 0.2, 2), (9, 0, 0.5, 5)],
        *[(3, 0, 0.0, 2), (10, 0, 0.2, 8), (10, 3, 0.2, 10)],
    ],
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
    assert made["val_reused_train"] == (not val and left == given)
    assert made["n_val"] == (val or given - left or given)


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
        ("cpsam", {"n_epochs": 5}, 5, None, 15, True),
        ("cpsam", {"n_epochs": N}, N, None, 3 * N, False),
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
@pytest.mark.parametrize("given", [3, 5, 9, 10])
@pytest.mark.parametrize("how", ["nothing said", "own validation", "a share"])
async def test_FEW_images_all_train_and_the_reply_says_what_was_not_measured(
    monkeypatch, tmp_path, given, how
):
    """start_training, then the images it would write, then the steps of the worker."""
    import numpy as np

    said = {
        "nothing said": {},
        "own validation": dict(val_images=["v.tif"], val_labels=["v.tif"]),
        "a share": dict(val_fraction=0.2),
    }[how]
    reply, params = await _start(
        monkeypatch, n_images=given, model_type="cpsam", **said
    )
    all_train = how == "own validation" or (how == "nothing said" and given < 10)
    trained = given if all_train else {3: 2, 5: 4, 9: 7, 10: 8}[given]
    label = np.zeros((32, 32), "uint16")
    label[4:20, 4:20] = 1
    pair = (label.astype("uint8"), label)
    made = training.materialize_pairs(
        reply["session_id"],
        [pair] * given,
        [pair] if how == "own validation" else None,
        params["val_fraction"],
        (32, 32),
    )
    assert made["n_train"] == trained
    steps = tl.cellpose_plan(params["n_epochs"], trained, 1, params["min_steps"])[2]
    assert reply["n_steps"] == N == steps, "in the reply and in the worker"
    if how == "nothing said" and given < 10:
        assert made["val_reused_train"]
        assert f"All {given} images" in reply["quality_note"]
        assert "no quality is measured" in reply["quality_note"]
    else:
        assert not made["val_reused_train"] and "quality_note" not in reply


@pytest.mark.asyncio
async def test_the_REPLY_names_the_time_or_says_that_nobody_knows_it(monkeypatch):
    reply, _ = await _start(monkeypatch, model_type="cpsam")
    assert reply["expected_minutes"] == [1, 8]
    assert f"{N} training steps take about 1 to 8 minutes" in reply["expected_time"]
    assert "depending on the GPU" in reply["expected_time"]
    for model in ("cpdino", "vit_b_lm"):
        reply, _ = await _start(monkeypatch, model_type=model)
        assert reply["expected_minutes"] is None
        assert model in reply["expected_time"] and "not known" in reply["expected_time"]


def test_the_TIME_grows_with_the_steps_and_the_batch():
    t = lambda *a: tl.expected_time("cpsam", *a)["expected_minutes"]
    assert t(10, 1) == [1, 1] and t(5000, 1) == [9, 75] and t(500, 4) == [1, 30]
    assert "about 1 minute," in tl.expected_time("cpsam", 10, 1)["expected_time"]


@pytest.mark.asyncio
async def test_an_EXTERNAL_trainer_still_gets_a_number_and_no_word_on_its_images(
    monkeypatch,
):
    import trainers

    cellpose = trainers.builtin_spec("cellpose")
    monkeypatch.setattr(
        trainers.TrainerRegistry,
        "for_model_type",
        lambda self, m: types.SimpleNamespace(
            spec=dataclasses.replace(cellpose, builtin=False),
            min_training_vram_mb=lambda m: 0,
        ),
    )
    reply, params = await _start(monkeypatch, model_type="cpsam")
    assert params["val_fraction"] == 0.2 and "quality_note" not in reply


def test_NO_SCORE_is_made_on_images_that_were_trained_on():
    class Model:
        def eval(self, *a, **k):
            raise AssertionError("the model was scored on its training images")

    pixel, instance = twc._evaluate_validation(
        Model(), ["a"], ["a"], True, True, on_training_images=True
    )
    assert "needs validation data" in pixel["error"] and instance == pixel


def test_the_run_configuration_names_no_share_that_nobody_chose():
    assert "val_fraction" not in training.config_for_display({"val_fraction": None})
    assert training.config_for_display({"val_fraction": 0.2}) == {"val_fraction": 0.2}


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


def test_the_CELLPOSE_worker_asks_for_these_steps(monkeypatch, tmp_path):
    """Through train_worker_cellpose.main with Cellpose replaced."""
    import sys
    from pathlib import Path

    import numpy as np

    asked = {}

    def train_seg(net, **kwargs):
        asked.update(kwargs)
        out = Path(kwargs["save_path"]) / "models" / "model"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"weights")
        losses = np.ones(kwargs["n_epochs"])
        return str(out), losses, losses

    def evaluate(*args, on_training_images=False, **kwargs):
        asked["scored"] = not on_training_images
        return None, None

    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.bfloat16, torch.float32 = "b", "f"
    cellpose = types.ModuleType("cellpose")
    models = types.ModuleType("cellpose.models")
    net = types.SimpleNamespace(dtype="f")
    built = []

    def model(**kwargs):
        built.append(kwargs)
        return types.SimpleNamespace(net=net)

    models.CellposeModel = model
    train = types.ModuleType("cellpose.train")
    train.train_seg = train_seg
    cellpose.models, cellpose.train = models, train
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "cellpose", cellpose)
    monkeypatch.setitem(sys.modules, "cellpose.models", models)
    monkeypatch.setitem(sys.modules, "cellpose.train", train)
    monkeypatch.setattr(twc, "_measure_diameters", lambda files: {}, raising=False)
    monkeypatch.setattr("cellpose_weights.ensure", lambda name: None)
    monkeypatch.setattr(twc, "_evaluate_validation", evaluate)
    earlier = tmp_path / "earlier.pt"
    earlier.write_bytes(b"weights")
    k, drawn, most = tl.cellpose_plan(5, 2, 1, N)
    for least, epochs, images, steps in ((N, 5 * k, drawn, most), (None, 10, 1, 10)):
        sid = training.new_session_id()
        training.write_status(sid, status="PREPARING", backend="cellpose")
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
                "val_reused_train": least is None,
                "checkpoint_path": None if least else str(earlier),
            },
        )
        twc.main(sid)
        assert asked.pop("scored") == (least is not None)
        assert (asked["n_epochs"], asked["nimg_per_epoch"]) == (epochs, images)
        status = training.get_status(sid)
        assert status["n_steps"] == steps
        # Five epochs of so many images are what a contribution is weighed by.
        assert 5 * status["images_per_epoch"] == epochs * images
        assert bool(status["length_warning"]) == (steps < tl.MIN_STEPS)
    # Read in bfloat16, Cellpose's default, the start would lose a part of what an
    # earlier training changed.
    assert [(b["pretrained_model"], b["use_bfloat16"]) for b in built] == [
        ("cpsam_v2", False),
        (str(earlier), False),
    ]
