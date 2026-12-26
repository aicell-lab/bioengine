"""The PlantSeg 3D trainer: what a call must say, how volumes are stored, and, where
PlantSeg is installed, that it learns.

The clustering tests need python-elf and with it numpy 2, which CI does not have. They
are skipped there and run in the environment of ``requirements-runtime-plantseg.txt``.
"""

import hashlib
import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

import plantseg3d
import trainers
import training

HERE = Path(__file__).parent
SID = "2026-01-02-030405-abcdef01"


def cells(shape=(24, 64, 64), size=12, seed=0):
    """A block of cells with bright walls, and its labels."""
    z, y, x = np.indices(shape) // size
    labels = (z * 100 + y * 10 + x + 1).astype("uint16")
    walls = np.zeros(shape, bool)
    for axis in range(3):
        step = np.diff(labels.astype(int), axis=axis) != 0
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        walls[tuple(lo)] |= step
        walls[tuple(hi)] |= step
    noise = np.random.default_rng(seed).normal(0, 10, shape)
    return (walls * 100 + 50 + noise).astype("float32"), labels


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    training.write_status(SID, status="PREPARING", backend="plantseg")
    return training.session_dir(SID)


# ── what a call must say ─────────────────────────────────────────────────────


@pytest.mark.parametrize("spec", trainers.BUILTINS, ids=lambda s: s.name)
@pytest.mark.parametrize("said", ["2D", "3D", "3d", None])
def test_the_dimensions_are_SAID_and_never_guessed(spec, said):
    if said == ("3D" if spec.volumetric else "2D"):
        trainers.check_image_dimensions(spec, said)
        return
    with pytest.raises(trainers.TrainingRequestRefused) as e:
        trainers.check_image_dimensions(spec, said)
    assert (
        trainers.refusal_code_of(str(e.value))
        == trainers.RefusalCode.IMAGE_DIMENSIONS_MISMATCH
    )


def test_only_plantseg_is_volumetric_and_it_costs_nobody_a_GPU_by_default():
    assert [s.name for s in trainers.BUILTINS if s.volumetric] == ["plantseg"]
    assert trainers.DEFAULT_RUNTIMES == ("microsam", "cellpose")
    assert "plantseg" in trainers.BUILTIN_RUNTIMES


def test_every_model_type_is_known_everywhere():
    assert set(plantseg3d.MODELS) == set(trainers.PLANTSEG.model_types)
    for m in trainers.PLANTSEG.model_types:
        assert training.model_family(m) == "plantseg"
        assert training.model_size(m) != "unknown"
        assert m in training.MODEL_TRAIN_VRAM_MB


def test_the_packages_are_pinned_and_the_wrong_ones_are_not_named():
    lines = [
        line.split("#")[0].strip()
        for line in (HERE / "requirements-runtime-plantseg.txt")
        .read_text()
        .splitlines()
    ]
    assert [x for x in lines if x.startswith("plantseg")] == [
        x
        for x in (HERE / "requirements-test.txt").read_text().splitlines()
        if x.startswith("plantseg")
    ], "CI tests another PlantSeg than the runtime installs"
    names = {re.split(r"[ =<>@]", line)[0].lower() for line in lines if line}
    assert not names & {"nifty", "elf", "vigra"}, "other projects on PyPI"
    from_git = [line for line in lines if "git+" in line]
    assert len(from_git) == 2
    assert all(re.search(r"@[0-9a-f]{40}$", line) for line in from_git)


# ── volumes on disk ──────────────────────────────────────────────────────────


def test_WHOLE_VOLUMES_are_held_out(run):
    pairs = [cells(seed=i) for i in range(5)]
    data = training.materialize_volumes(SID, pairs, None, 0.2)
    assert (len(data["train_images"]), len(data["val_images"])) == (4, 1)
    assert not data["no_validation_data"]
    with np.load(data["val_images"][0]) as f:
        assert np.array_equal(f["raw"], pairs[0][0])
        assert np.array_equal(f["label"], pairs[0][1])


def test_ONE_volume_is_not_its_own_check(run):
    data = training.materialize_volumes(SID, [cells()], None, 0.5)
    assert data["val_images"] == [] and data["no_validation_data"]


def test_given_validation_volumes_are_used_as_given(run):
    a, b = cells(seed=1), cells(seed=2)
    data = training.materialize_volumes(SID, [a, a], [b], 0.5)
    assert (len(data["train_images"]), len(data["val_images"])) == (2, 1)
    with np.load(data["val_images"][0]) as f:
        assert np.array_equal(f["raw"], b[0])


def test_the_patch_fits_the_SMALLEST_volume_and_the_network(run):
    small, large = cells((20, 70, 90)), cells((40, 99, 99))
    data = training.materialize_volumes(SID, [large], [small], 0.0)
    assert data["patch_shape"] == [16, 64, 88]
    data = training.materialize_volumes(SID, [large], [small], 0.0, [16, 64, 73])
    assert data["patch_shape"] == [16, 64, 72]
    with pytest.raises(plantseg3d.NotAVolume, match="least PlantSeg accepts"):
        training.materialize_volumes(SID, [large], [small], 0.0, [16, 32, 64])


RAW, LABEL = cells()
BAD = {
    "a 2D image": (RAW[0], LABEL[0]),
    "a colour image": (np.zeros((64, 64, 3)), np.ones((64, 64, 3), int)),
    "a narrow volume": cells((24, 64, 56)),
    "two channels": (np.stack([RAW, RAW]), np.stack([LABEL, LABEL])),
    "labels of another shape": (RAW, LABEL[:-1]),
    "labels transposed": (RAW, LABEL.transpose(2, 1, 0)),
    "labels that are not whole numbers": (RAW, LABEL + 0.5),
    "negative labels": (RAW, LABEL.astype(int) - 5),
    "one label only": (RAW, np.ones_like(LABEL)),
}


@pytest.mark.parametrize("what", BAD)
def test_what_is_not_a_labelled_volume_is_REFUSED(run, what):
    with pytest.raises(plantseg3d.NotAVolume):
        training.materialize_volumes(SID, [BAD[what]], None, 0.0)


def test_a_volume_to_SEGMENT_is_held_to_the_same_rule():
    for shape in ((24, 64, 56), (4, 64, 64), (64, 64)):
        with pytest.raises(plantseg3d.NotAVolume):
            plantseg3d.as_volume(np.zeros(shape))


def test_a_single_channel_axis_is_dropped(run):
    data = training.materialize_volumes(SID, [(RAW[None], LABEL[..., None])], None, 0)
    with np.load(data["train_images"][0]) as f:
        assert f["raw"].shape == f["label"].shape == RAW.shape


async def test_the_trainer_prepares_VOLUMES(run):
    t = trainers.BuiltinTrainer(trainers.PLANTSEG, handle=None)
    data = await t.prepare_data(
        session_id=SID, train=[cells()], val=None, params={"val_fraction": 0.2}
    )
    assert data["train_images"][0].endswith(".npz") and len(data["patch_shape"]) == 3


# ── the published weights ────────────────────────────────────────────────────


@pytest.fixture
def web(monkeypatch):
    """Answers per host; the app's own client, with no network behind it."""
    import httpx

    answers, asked = {}, []

    def handler(request):
        asked.append(request.url.host)
        status, body = answers[request.url.host]
        return httpx.Response(status, content=body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "stream", client.stream)
    model = {**plantseg3d.MODELS["plantseg-confocal-3d"]}
    model["sha256"] = hashlib.sha256(b"good").hexdigest()
    monkeypatch.setitem(plantseg3d.MODELS, "plantseg-confocal-3d", model)
    return answers, asked


ZOO, ZENODO = "hypha.aicell.io", "zenodo.org"


def test_the_weights_come_from_the_ZOO_once(web, tmp_path):
    answers, asked = web
    answers.update({ZOO: (200, b"good")})
    for _ in range(2):
        path = plantseg3d.published_weights("plantseg-confocal-3d", tmp_path)
        assert Path(path).read_bytes() == b"good"
    assert asked == [ZOO]


@pytest.mark.parametrize("first", [(403, b"no"), (200, b"other")])
def test_the_SECOND_source_is_asked_when_the_first_fails(web, tmp_path, first):
    answers, asked = web
    answers.update({ZOO: first, ZENODO: (200, b"good")})
    path = plantseg3d.published_weights("plantseg-confocal-3d", tmp_path)
    assert Path(path).read_bytes() == b"good" and asked == [ZOO, ZENODO]


def test_a_WRONG_file_is_never_kept_and_every_reason_is_named(web, tmp_path):
    answers, _ = web
    answers.update({ZOO: (200, b"other"), ZENODO: (403, b"no")})
    with pytest.raises(RuntimeError, match="checksum.*zenodo.org: .*403"):
        plantseg3d.published_weights("plantseg-confocal-3d", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_random_weights_are_not_fetched(tmp_path):
    assert plantseg3d.published_weights("plantseg-scratch-3d", tmp_path) is None


# ── with PlantSeg installed ──────────────────────────────────────────────────


def needs(*modules):
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    return pytest.mark.skipif(bool(missing), reason=f"not installed: {missing}")


needs_plantseg = needs("plantseg", "h5py", "torch")
needs_elf = needs("elf", "bioimage_cpp")


def write(folder, name, seed):
    raw, label = cells(seed=seed)
    np.savez(folder / name, raw=raw, label=label)
    return folder / name


@needs_plantseg
def test_the_desktop_viewer_is_not_needed():
    import sys

    plantseg3d._plantseg()
    assert "napari" not in sys.modules


@needs_elf
def test_cells_come_back_from_a_perfect_boundary_map():
    raw, label = cells((32, 64, 64), size=16)
    walls = (raw > 100).astype("float32") * 0.98 + 0.01
    inside, n = walls < 0.5, len(np.unique(label))
    for method in plantseg3d.CLUSTERING:
        found = plantseg3d.segment(walls, method, min_size=50)
        assert found.shape == label.shape and found.min() == 1, method
        pairs = {(a, b) for a, b in zip(label[inside], found[inside])}
        assert len(pairs) == n == len({b for _, b in pairs}), f"{method}: 1 to 1"


@needs_elf
def test_a_seed_is_compared_with_its_SIX_face_neighbours():
    """As in PlantSeg's release. With all 26, the lower of two peaks that touch at an
    edge would be no seed."""
    distance = np.zeros((9, 9, 9), "float32")
    distance[2, 2, 2], distance[3, 3, 2] = 2.0, 1.5  # two peaks, touching at an edge
    distance[6, 6, 5:8] = 1.0  # one flat peak
    distance[6, 2, 5:8] = 1.0, 1.0, 1.5  # flat, but beside something higher
    seeds = plantseg3d._seeds(distance)
    peaks = [seeds[2, 2, 2], seeds[3, 3, 2], seeds[6, 6, 5], seeds[6, 2, 7]]
    assert 0 not in peaks and len(set(peaks)) == 4
    assert len(set(seeds[6, 6, 5:8])) == 1
    assert not seeds[6, 2, 5:7].any()


@needs_elf
def test_an_empty_map_is_one_cell():
    found = plantseg3d.segment(np.zeros((16, 32, 32), "float32"))
    assert np.unique(found).tolist() == [1]


@needs_plantseg
def test_training_patches_VARY_with_their_labels_and_check_patches_do_not(tmp_path):
    file = write(tmp_path, "v.npz", 0)

    def draws(augment, n=4):
        (data,) = plantseg3d._patches([file], (24, 64, 64), augment)
        return [tuple(np.asarray(t) for t in data[0]) for _ in range(n)]

    varied, fixed = draws(True), draws(False)
    assert len({raw.tobytes() for raw, _ in varied}) == 4
    assert len({walls.tobytes() for _, walls in varied}) > 1
    assert len({raw.tobytes() + walls.tobytes() for raw, walls in fixed}) == 1
    for raw, walls in varied + fixed:
        # The walls are the bright voxels, so they must have moved together.
        assert raw[walls > 0].mean() > raw[walls == 0].mean() + 0.5


@needs_plantseg
def test_TRAINING_LEARNS_and_the_check_is_REPEATABLE(tmp_path):
    import torch

    files = [write(tmp_path, f"v{i}.npz", i) for i in range(3)]
    torch.manual_seed(0)
    net = plantseg3d.build_network()
    seen = []
    out = plantseg3d.train(
        net,
        files[:2],
        files[2:],
        tmp_path / "models" / "net",
        n_epochs=4,
        iterations_per_epoch=6,
        learning_rate=1e-3,
        patch=(24, 64, 64),
        device="cpu",
        on_epoch=seen.append,
    )
    assert out["best_val_loss"] < out["start_val_loss"] - 0.05
    assert seen == out["history"] and [e["epoch"] for e in seen] == [1, 2, 3, 4]
    # The stored weights are the best ones: checked again, the same number.
    again = plantseg3d.train(
        plantseg3d.build_network(tmp_path / "models" / "net"),
        files[:2],
        files[2:],
        tmp_path / "again",
        n_epochs=1,
        iterations_per_epoch=1,
        learning_rate=1e-9,
        patch=(24, 64, 64),
        device="cpu",
    )
    assert again["start_val_loss"] == pytest.approx(out["best_val_loss"], abs=1e-6)


@needs_plantseg
def test_the_check_applies_the_sigmoid_ONCE(tmp_path):
    """PlantSeg's own check applies it twice. Its loss can rise while the network
    improves."""
    import torch

    files = [write(tmp_path, f"v{i}.npz", i) for i in range(2)]
    torch.manual_seed(0)
    net = plantseg3d.build_network()
    raw, label = (np.load(files[1])[k] for k in ("raw", "label"))
    ps = plantseg3d._plantseg()
    x = torch.from_numpy((raw - raw.mean()) / raw.std())[None, None].float()
    walls = ps.augs.StandardLabelToBoundary()(label)
    with torch.no_grad():
        logits = net.train()(x)
    p, t = torch.sigmoid(logits).double().ravel(), torch.from_numpy(walls).ravel()
    dice = 1 - 2 * (p * t).sum() / ((p * p).sum() + (t * t).sum())
    out = plantseg3d.train(
        net,
        files[:1],
        files[1:],
        tmp_path / "net",
        n_epochs=1,
        iterations_per_epoch=1,
        patch=(24, 64, 64),
        device="cpu",
    )
    assert out["n_check_patches"] == 1
    assert out["start_val_loss"] == pytest.approx(float(dice), abs=1e-4)


@needs_plantseg
def test_every_change_to_a_patch_follows_the_SEED(tmp_path):
    """Forty patches: PlantSeg adds noise to one in ten."""
    import random

    file = write(tmp_path, "v.npz", 0)

    def draws(seed):
        random.seed(0)
        (data,) = plantseg3d._patches([file], (24, 64, 64), True, seed)
        return [np.asarray(data[0][0]) for _ in range(40)]

    a, again, other = draws(0), draws(0), draws(1)
    assert all(np.array_equal(x, y) for x, y in zip(a, again))
    assert sum(np.array_equal(x, y) for x, y in zip(a, other)) < 10


@needs_plantseg
def test_the_same_SEED_gives_the_same_training(tmp_path, monkeypatch):
    import random

    import torch

    files = [write(tmp_path, f"v{i}.npz", i) for i in range(2)]
    real, asked = plantseg3d._patches, []

    def patches(which, patch, augment, seed=0):
        asked.append((which, augment))
        return real(which, patch, augment, seed)

    monkeypatch.setattr(plantseg3d, "_patches", patches)

    def losses(seed):
        torch.manual_seed(0)  # the same random weights at the start each time
        out = plantseg3d.train(
            plantseg3d.build_network(),
            files[:1],
            files[1:],
            tmp_path / "net",
            n_epochs=1,
            iterations_per_epoch=3,
            patch=(24, 64, 64),
            device="cpu",
            seed=seed,
        )
        return out["history"][0]["train_loss"]

    random.seed(1)  # what other code left behind: here the first patch is blurred
    first = losses(0)
    random.seed(2)  # and here it is not
    assert losses(0) == pytest.approx(first, abs=1e-5)
    assert abs(losses(1) - first) > 1e-4
    assert asked[:2] == [(files[:1], True), (files[1:], False)]


@needs_plantseg
def test_a_run_that_only_HARMS_keeps_the_weights_it_started_from(tmp_path):
    import torch

    files = [write(tmp_path, f"v{i}.npz", i) for i in range(2)]
    torch.manual_seed(0)
    net = plantseg3d.build_network()
    torch.save(net.state_dict(), tmp_path / "start")
    out = plantseg3d.train(
        net,
        files[:1],
        files[1:],
        tmp_path / "net",
        n_epochs=1,
        iterations_per_epoch=2,
        learning_rate=50.0,
        patch=(24, 64, 64),
        device="cpu",
    )
    assert out["best_epoch"] == 0
    kept, start = torch.load(tmp_path / "net"), torch.load(tmp_path / "start")
    assert all(torch.equal(kept[k], start[k]) for k in start)


@needs_plantseg
def test_the_WORKER_SCRIPT_writes_a_finished_run(run, monkeypatch):
    import train_worker_plantseg

    data = training.materialize_volumes(SID, [cells(), cells(seed=1)], None, 0.5)
    training.write_training_params(
        SID,
        {
            **data,
            "model_type": "plantseg-scratch-3d",
            "n_epochs": 2,
            "n_samples": 2,
            "batch_size": 1,
            "learning_rate": 1e-3,
        },
    )
    train_worker_plantseg.main(SID)
    st = training.read_status(SID)
    assert st["status"] == "COMPLETED", st
    assert [e["epoch"] for e in st["epochs"]] == [0, 1]
    assert st["training_seconds"] > 0 and "peak_gpu_memory_mb" in st
    assert training.checkpoint_path(SID).exists()
    plantseg3d.build_network(training.checkpoint_path(SID))
