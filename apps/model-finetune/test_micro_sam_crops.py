"""Every crop that reaches micro-SAM holds an object that micro-SAM can see.

A crop without one ended a training with "No foreground objects were found", mostly in the
validation, after hours. Made-up images, no GPU, no network. Where micro-SAM is installed
its own loader and prompt code are used; elsewhere torch_em's loader, which it builds on,
and the one line of the prompt code that matters. The last test compares the two.
"""

import io
import pickle

import numpy as np
import pytest
import tifffile

import training
import train_worker

torch = pytest.importorskip("torch")
torch_em = pytest.importorskip("torch_em")
SIZE = 128
try:
    import micro_sam.training as micro_sam_training
except Exception:  # its dependencies can be there and not fit together
    micro_sam_training = None


def _blank(side=SIZE):
    return np.zeros((side, side), "uint16")


def _seen_by_the_rule(instances):
    """micro_sam/training/util.py, ConvertToSamInputs._get_prompt_lists: the first value
    is taken for background."""
    found = len(np.unique(np.asarray(instances))[1:])
    if not found:
        raise RuntimeError("No foreground objects were found.")
    return min(found, 8)


def _seen_by_micro_sam(instances):
    from micro_sam.training.util import ConvertToSamInputs
    from segment_anything.utils.transforms import ResizeLongestSide

    y = torch.as_tensor(np.asarray(instances, "float32"))[None, None]
    x = torch.zeros(1, 3, *y.shape[-2:])
    _, ids = ConvertToSamInputs(ResizeLongestSide(1024))(x, y, 1, 0, False, 8)
    return len(ids[0])


_seen = _seen_by_micro_sam if micro_sam_training else _seen_by_the_rule


def _transform():
    from torch_em.transform.label import PerObjectDistanceTransform

    return PerObjectDistanceTransform(
        distances=True,
        boundary_distances=True,
        directed_distances=False,
        foreground=True,
        instances=True,
        min_size=train_worker.SAM_MIN_OBJECT_SIZE,
    )


def _transformed(labels):
    return _transform()(labels.copy())[0]


def _cut_in_two():
    y = _blank()
    y[10:14, 10:15] = y[100:104, 10:15] = 1
    return y


def _fills():
    return np.ones((SIZE, SIZE), "uint16")


def _one():
    y = _blank()
    y[40:60, 40:60] = 1
    return y


def _two_fill():
    y = _fills()
    y[:40] = 2
    return y


@pytest.mark.parametrize("empty", [_cut_in_two, _fills])
def test_micro_SAM_finds_nothing_in_these_and_they_are_REFUSED(empty):
    y = empty()
    with pytest.raises(RuntimeError, match="No foreground objects were found"):
        _seen(_transformed(y))
    assert train_worker.make_sampler().first(None, y), "the old rule let it through"
    assert not train_worker.make_sampler()(None, y)


@pytest.mark.parametrize("good", [_one, _two_fill])
def test_a_crop_with_an_object_is_ACCEPTED(good):
    assert _seen(_transformed(good())) >= 1
    assert train_worker.make_sampler()(None, good())


def test_the_sampler_says_what_micro_SAM_finds_on_RANDOM_crops():
    rng = np.random.default_rng(0)
    sampler, answers = train_worker.make_sampler(), []
    for _ in range(400):
        y = _blank(32)
        for k in range(1, int(rng.integers(1, 4)) + 1):
            for _ in range(int(rng.integers(1, 4))):
                a, b = rng.integers(0, 30, 2)
                h, w = (
                    rng.integers(2, 34, 2)
                    if rng.random() < 0.2
                    else rng.integers(2, 8, 2)
                )
                y[a : a + h, b : b + w] = k
        try:
            found = _seen(_transformed(y)) > 0
        except RuntimeError as e:
            assert "No foreground" in str(e)
            found = False
        assert sampler(None, y) == found
        answers.append((found, sampler.first(None, y)))
    assert answers.count((False, True)) > 20, "the crops do not test the difference"
    assert answers.count((True, True)) > 20


def _loader(tmp_path, pairs, patch=64, kind="train", ignore=False, **kwargs):
    folder = tmp_path / f"{kind}{len(list(tmp_path.iterdir()))}"
    folder.mkdir()
    raws, labels = [], []
    for i, (raw, lab) in enumerate(pairs):
        raws.append(str(folder / f"r{i}.tif"))
        labels.append(str(folder / f"l{i}.tif"))
        tifffile.imwrite(raws[-1], raw)
        tifffile.imwrite(labels[-1], lab)
    sampler = train_worker.make_sampler()
    common = dict(
        raw_paths=raws,
        label_paths=labels,
        raw_key=None,
        label_key=None,
        patch_shape=(patch, patch),
        batch_size=1,
        sampler=training.IgnoreAwareSampler(sampler) if ignore else sampler,
        num_workers=0,
        shuffle=False,
        **kwargs,
    )
    if micro_sam_training:
        return micro_sam_training.default_sam_loader(
            with_segmentation_decoder=True,
            min_size=train_worker.SAM_MIN_OBJECT_SIZE,
            is_train=kind == "train",
            **common,
        )
    colour = pairs[0][0].ndim == 3
    return torch_em.default_segmentation_loader(
        ndim=2,
        is_seg_dataset=not colour,
        with_channels=colour,
        label_transform=_transform(),
        raw_transform=lambda x: x.astype("float32"),
        **common,
    )


def _raw(lab, colour=False):
    grey = (
        np.random.default_rng(1).integers(0, 60, lab.shape) + 90 * (lab > 0)
    ).astype("uint8")
    return np.stack([grey] * 3, -1) if colour else grey


def _rare(side=1200):
    """One object that a random crop of 64 meets about once in 400 times."""
    y = _blank(side)
    y[600:606, 600:606] = 7
    return y


@pytest.mark.parametrize("colour", [False, True])
def test_an_image_with_a_RARE_object_gives_crops_with_it(tmp_path, monkeypatch, colour):
    y = _rare()
    np.random.seed(0)
    loader = _loader(tmp_path, [(_raw(y, colour), y)], n_samples=4)
    for one in getattr(loader.dataset, "datasets", [loader.dataset]):
        one.max_sampling_attempts = 3
    with pytest.raises(RuntimeError, match="Could not sample a valid batch"):
        list(loader)
    train_worker.draw_around_objects(loader)
    crops = list(loader)
    assert len(crops) == 4
    for x, target in crops:
        assert x.shape[-2:] == target.shape[-2:] == (64, 64)
        assert _seen(target[0, 0]) == 1
        # Image and labels are cut at the same place.
        inside = x[0, 0][target[0, 0] > 0].mean()
        assert inside > x[0, 0][target[0, 0] == 0].mean() + 50


@pytest.mark.parametrize("colour", [False, True])
def test_a_run_WITHOUT_such_crops_stays_the_same_number_for_number(
    tmp_path, monkeypatch, colour
):
    """Same seed, same crops, same random state afterwards, as with the old sampler."""
    from torch_em.data import MinInstanceSampler

    y = _blank()
    for k, (a, b) in enumerate([(5, 5), (60, 20), (30, 90), (100, 100)], 1):
        y[a : a + 18, b : b + 18] = k
    pairs = [(_raw(y, colour), y), (_raw(y.T, colour), y.T)]

    def draw(old):
        if old:
            monkeypatch.setattr(
                train_worker,
                "make_sampler",
                lambda: MinInstanceSampler(1, min_size=25, exclude_ids=[0]),
            )
        loader = _loader(tmp_path, pairs, n_samples=30)
        if not old:
            train_worker.draw_around_objects(loader)
        np.random.seed(3)
        torch.manual_seed(3)
        out = [(x.numpy(), t.numpy()) for x, t in loader]
        return out, np.random.get_state()[1].copy(), torch.random.get_rng_state()

    new, state, torch_state = draw(old=False)
    old, old_state, old_torch = draw(old=True)
    assert len(new) == len(old) == 30
    for (a, b), (c, d) in zip(new, old):
        assert np.array_equal(a, c) and np.array_equal(b, d)
    assert np.array_equal(state, old_state) and torch.equal(torch_state, old_torch)


def test_a_SMALLER_validation_image_is_padded(tmp_path):
    y = _blank(40)
    y[10:22, 10:22] = 1
    loader = _loader(tmp_path, [(_raw(y), y)], kind="val")
    train_worker.draw_around_objects(loader)
    (x, target), *_ = list(loader)
    assert x.shape[-2:] == target.shape[-2:] == (64, 64)
    assert _seen(target[0, 0]) == 1


def test_the_IGNORED_part_is_no_object():
    """Many ignored spots beside one small object: the crop goes to the object."""
    y = _blank(800).astype("int32")
    for a in range(0, 400, 20):
        for b in range(0, 800, 20):
            y[a : a + 10, b : b + 10] = training.IGNORE_SENTINEL
    y[700:706, 700:706] = 7
    sampler = training.IgnoreAwareSampler(train_worker.make_sampler())
    for _ in range(20):
        crop = train_worker.crop_around_an_object(y, (64, 64), sampler)
        assert (y[crop] == 7).any() and y[crop].shape == (64, 64)


def test_a_crop_in_the_middle_of_a_LARGE_object_is_drawn_again():
    y = _blank(400)
    y[40:] = 1
    sampler = train_worker.make_sampler()
    for _ in range(20):
        crop = train_worker.crop_around_an_object(y, (64, 64), sampler)
        assert sampler(None, y[crop])
    with pytest.raises(RuntimeError, match="with some background"):
        train_worker.crop_around_an_object(np.ones_like(y), (64, 64), sampler)


@pytest.mark.parametrize("patch", [64, 100, 256])
@pytest.mark.parametrize("corner", [1, 10, 25])
def test_an_object_that_covers_ALMOST_the_whole_image_still_gives_crops(patch, corner):
    """Nearly every crop lies inside it. What background there is must be found."""
    y = np.ones((1000, 1000), "uint16")
    y[:corner, -corner:] = 0
    sampler = train_worker.make_sampler()
    for _ in range(5):
        crop = train_worker.crop_around_an_object(y, (patch, patch), sampler)
        assert _seen(_transformed(y[crop])) == 1


def test_two_objects_that_leave_NO_background_give_crops_at_their_border():
    y = np.ones((1000, 1000), "uint16")
    y[:30, :30] = 2
    sampler = train_worker.make_sampler()
    for _ in range(5):
        crop = train_worker.crop_around_an_object(y, (64, 64), sampler)
        assert set(np.unique(y[crop])) == {1, 2}


def test_an_image_without_a_usable_object_is_LEFT_OUT_and_none_at_all_is_refused(
    tmp_path,
):
    paths = []
    for i, y in enumerate([_one(), _cut_in_two(), _blank(), _fills()]):
        paths.append(str(tmp_path / f"{i}.tif"))
        tifffile.imwrite(paths[-1], y)
    images, labels, masks, out = train_worker.with_objects(
        "training", ["a", "b", "c", "d"], paths
    )
    assert (images, labels, masks, out) == (["a"], paths[:1], None, 3)
    *_, masks, _ = train_worker.with_objects(
        "training", ["a", "b"], paths[:2], ["m", "n"]
    )
    assert masks == ["m"]
    with pytest.raises(ValueError) as e:
        train_worker.with_objects("validation", ["b", "c", "d"], paths[1:])
    message = str(e.value)
    assert "None of the 3 validation image(s)" in message and "25" in message
    assert "not started" in message


@pytest.mark.parametrize(
    "sides,patch", [((700, 600), (512, 512)), ((300, 600), (300, 512))]
)
def test_a_small_VALIDATION_image_does_not_shrink_the_training_patch(
    monkeypatch, tmp_path, sides, patch
):
    monkeypatch.setattr(training, "sessions_root", lambda: tmp_path)
    y = np.zeros(sides, "uint16")
    y[20:60, 20:60] = 1
    small = _blank(100)
    small[20:60, 20:60] = 1
    out = training.materialize_pairs(
        "2026-12-26-150000-0000000b",
        [(_raw(y), y)],
        [(_raw(small), small)],
        0.2,
        (512, 512),
    )
    assert tuple(out["patch_shape"]) == patch


@pytest.mark.parametrize("colour", [False, True])
def test_a_CHECKPOINT_holds_nothing_of_this_worker(tmp_path, colour):
    """torch_em stores the loaders in every checkpoint. The place that reads it does not
    have this worker, and the worker itself runs as ``__main__``."""
    y = _one()
    loader = _loader(tmp_path, [(_raw(y, colour), y)], n_samples=2)
    train_worker.draw_around_objects(loader)
    parts = getattr(loader.dataset, "datasets", None) or [loader.dataset]
    for part in parts:
        part.raw_transform = part.label_transform = part.transform = None
        stored = io.BytesIO()
        torch.save({"dataset": part}, stored)
        for name in (b"train_worker", b"__main__", b"ObjectSampler"):
            assert name not in stored.getvalue()
        stored.seek(0)
        back = torch.load(stored, weights_only=False)["dataset"]
        assert type(back) is type(part).__mro__[1]
        assert type(back.sampler).__name__ == "MinInstanceSampler"
        assert vars(back.sampler) == vars(part.sampler.first)
        assert back.patch_shape == part.patch_shape and len(back) == len(part)
    assert type(parts[0]) is not type(back), "the one in use is left as it is"


class _Trained:
    """train_worker.main with micro-SAM replaced by *train*."""

    def __init__(self, monkeypatch, tmp_path, train):
        import sys
        import types

        self.sid = "2026-12-26-160000-0000000c"
        monkeypatch.setattr(training, "sessions_root", lambda: tmp_path)
        fake = types.ModuleType("micro_sam.training")
        fake.train_sam = train

        def loader(raw_paths, label_paths, is_train, sampler, patch_shape, **k):
            made = torch_em.default_segmentation_loader(
                raw_paths,
                None,
                label_paths,
                None,
                batch_size=1,
                patch_shape=patch_shape,
                ndim=2,
                is_seg_dataset=True,
                sampler=sampler,
                n_samples=k.get("n_samples") or 2,
            )
            for one in getattr(made.dataset, "datasets", None) or [made.dataset]:
                one.max_sampling_attempts = 3
            return made

        fake.default_sam_loader = loader
        parent = types.ModuleType("micro_sam")
        parent.training = fake
        monkeypatch.setitem(sys.modules, "micro_sam", parent)
        monkeypatch.setitem(sys.modules, "micro_sam.training", fake)

    def run(self, train, val, **more):
        prepared = training.materialize_pairs(self.sid, train, val, 0.2, (64, 64))
        params = dict(model_type="vit_b_lm", n_epochs=2, batch_size=1, learning_rate=1)
        training.write_training_params(
            self.sid, {**params, "n_samples": 2, **more, **prepared}
        )
        try:
            train_worker.main(self.sid)
        except Exception:
            pass
        return training.get_status(self.sid)


def _best(sid, whole=True):
    path = training.checkpoint_path(sid)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"w": torch.ones(2)}, path)
    if not whole:
        path.write_bytes(path.read_bytes()[:100])


@pytest.mark.parametrize("best", ["whole", "half", None])
def test_a_training_that_FAILS_keeps_its_best_model_and_says_so(
    monkeypatch, tmp_path, best
):
    def train(name, **k):
        if best:
            _best(name, whole=best == "whole")
        raise RuntimeError("the card is gone")

    y = _one()
    status = _Trained(monkeypatch, tmp_path, train).run([(_raw(y), y)], [(_raw(y), y)])
    assert status["status"] == "FAILED" and "the card is gone" in status["message"]
    assert ("can be used" in status["message"]) == (best == "whole")
    assert status["checkpoint_available"] == (best == "whole")


def test_a_run_says_how_many_images_it_LEFT_OUT(monkeypatch, tmp_path):
    seen = {}

    def train(name, train_loader, val_loader, **k):
        seen.update(train=len(list(train_loader)), val=len(list(val_loader)))
        _best(name)

    y, bad = _one(), _cut_in_two()
    app = _Trained(monkeypatch, tmp_path, train)
    status = app.run([(_raw(y), y), (_raw(bad), bad)], [(_raw(bad), bad), (_raw(y), y)])
    assert status["status"] == "COMPLETED", status
    assert status["n_train_images_without_objects"] == 1
    assert status["n_val_images_without_objects"] == 1
    assert status["n_val_crops"] == seen["val"] and seen["train"] == 2


def test_an_image_that_is_LEFT_OUT_does_not_shrink_the_patch(monkeypatch, tmp_path):
    got = {}

    def train(name, train_loader, val_loader, **k):
        got.update(train=list(train_loader), val=list(val_loader))
        _best(name)

    good, small = _one(), _blank(40)
    small[2:6, 2:7] = 1  # 20 pixels
    pairs = [(_raw(good), good), (_raw(small), small)]
    app = _Trained(monkeypatch, tmp_path, train)
    status = app.run(pairs, pairs[:1])
    assert status["status"] == "COMPLETED", status["message"]
    assert status["n_train_images_without_objects"] == 1
    assert {x.shape[-2:] for x, _ in got["train"] + got["val"]} == {(64, 64)}
    assert training.read_training_params(app.sid)["patch_shape"] == [64, 64]


def test_a_small_image_that_IS_trained_on_still_decides_the_patch(
    monkeypatch, tmp_path
):
    def train(name, train_loader, **k):
        assert {x.shape[-2:] for x, _ in train_loader} == {(40, 40)}
        _best(name)

    good, small = _one(), _blank(40)
    small[5:20, 5:20] = 1
    pairs = [
        (_raw(good), good),
        (_raw(small), small),
        (_raw(_cut_in_two()), _cut_in_two()),
    ]
    status = _Trained(monkeypatch, tmp_path, train).run(pairs, pairs[:1])
    assert status["status"] == "COMPLETED", status["message"]


def test_a_run_trains_and_validates_on_images_with_RARE_objects(monkeypatch, tmp_path):
    got = {}

    def train(name, train_loader, val_loader, **k):
        got.update(train=list(train_loader), val=list(val_loader))
        _best(name)

    np.random.seed(0)
    pair = (_raw(_rare()), _rare())
    status = _Trained(monkeypatch, tmp_path, train).run([pair], [pair])
    assert status["status"] == "COMPLETED", status["message"]
    for split in ("train", "val"):
        assert got[split] and all((y > 0).any() for _, y in got[split])


@pytest.mark.parametrize("least,crops", [(40, 20), (None, 2)])
def test_a_run_makes_the_least_number_of_STEPS_in_as_many_epochs(
    monkeypatch, tmp_path, least, crops
):
    """More crops an epoch and not more epochs: each epoch ends with a validation."""
    got = {}

    def train(name, train_loader, n_epochs, **k):
        got.update(crops=len(train_loader), epochs=n_epochs)
        _best(name)

    y = _one()
    pair = (_raw(y), y)
    app = _Trained(monkeypatch, tmp_path, train)
    status = app.run([pair, pair], [pair], n_samples=None, min_steps=least)
    assert status["status"] == "COMPLETED", status["message"]
    assert got == {"crops": crops, "epochs": 2}
    assert status["n_steps"] == 2 * crops
    assert f"only {2 * crops} training steps" in status["length_warning"]


def test_a_run_without_ANY_usable_object_ends_before_the_training(
    monkeypatch, tmp_path
):
    bad, y = _cut_in_two(), _one()
    app = _Trained(monkeypatch, tmp_path, lambda **k: pytest.fail("it trained"))
    status = app.run([(_raw(y), y)], [(_raw(bad), bad)])
    assert status["status"] == "FAILED"
    assert "None of the 1 validation image(s)" in status["message"]


@pytest.mark.skipif(not micro_sam_training, reason="micro-SAM is not installed")
def test_micro_SAM_draws_at_least_100_crops_an_epoch_by_itself(tmp_path):
    """So its default run had 500 steps before the app asked for them."""
    y = _one()
    loader = _loader(tmp_path, [(_raw(y), y)] * 2)
    assert len(loader) == 100


@pytest.mark.skipif(not micro_sam_training, reason="micro-SAM is not installed")
def test_the_RULE_used_without_micro_SAM_is_the_one_of_micro_SAM():
    for labels in (_cut_in_two(), _fills(), _one(), _two_fill()):
        answers = []
        for seen in (_seen_by_the_rule, _seen_by_micro_sam):
            try:
                answers.append(seen(_transformed(labels)))
            except RuntimeError as e:
                answers.append(str(e))
        assert answers[0] == answers[1]


@pytest.mark.parametrize("whole", [True, False])
def test_HALF_a_checkpoint_is_set_aside(monkeypatch, tmp_path, whole):
    monkeypatch.setattr(training, "sessions_root", lambda: tmp_path)
    sid = "2026-12-26-170000-0000000d"
    training.write_status(sid, status="STOPPED")
    training.set_aside_half_a_checkpoint(sid)  # nothing there yet: nothing happens
    _best(sid, whole=whole)
    training.set_aside_half_a_checkpoint(sid)
    assert training.get_status(sid)["checkpoint_available"] == whole
    kept = list(training.checkpoint_path(sid).parent.glob("*.incomplete"))
    assert bool(kept) != whole
