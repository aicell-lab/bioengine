"""``pad_to_patch``: pad small training images up to the patch instead of shrinking it.

Without the option, ``materialize_pairs`` clamps the training patch to the
smallest train/val image side. One 100 px slice in a dataset otherwise at 512
shrinks EVERY patch of the run to 100 px, and on sparse EM data such patches
often hold no object at all -- the run then fails with "No foreground objects
were found". With ``pad_to_patch`` every image smaller than the patch is
zero-padded at the bottom/right (labels with 0 = background) and the run trains
at the requested patch.

Plain pytest: no GPU, torch or micro_sam. tifffile is replaced with a numpy
stand-in, as in test_ignore_mask.py; every path, shape and dtype the code under
test sees is the real one. That the padded run COMPLETES on a GPU is a live
measurement, reported on the pull request, not simulated here.
"""

from __future__ import annotations

import asyncio
import sys
import types

import numpy as np
import pytest

import trainers
import training


def _fake_tifffile():
    mod = types.ModuleType("tifffile")

    def imwrite(path, arr):
        with open(path, "wb") as f:
            np.save(f, np.asarray(arr))

    def imread(path):
        with open(path, "rb") as f:
            return np.load(f)

    mod.imwrite, mod.imread = imwrite, imread
    return mod


@pytest.fixture
def sessions(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "tifffile", _fake_tifffile())
    monkeypatch.setattr(training, "sessions_root", lambda: tmp_path / "sessions")
    return tmp_path


def _session(backend="microsam"):
    sid = training.new_session_id()
    training.session_dir(sid).mkdir(parents=True, exist_ok=True)
    training.write_status(sid, status="PREPARING", backend=backend)
    return sid


def _pair(h, w, value=7):
    im = np.full((h, w), value, dtype=np.uint8)
    im[0, 0] = 0  # a non-constant image, so normalisation keeps it as is
    lb = np.zeros((h, w), dtype=np.uint16)
    lb[10:30, 10:30] = 1
    return im, lb


# ── the regression the row names: a 100 px image with a 512 patch ───────────


def test_without_the_option_a_100px_image_shrinks_the_512_patch(sessions):
    """The unchanged default, pinned: the clamp still applies when off."""
    sid = _session()
    out = training.materialize_pairs(
        sid, [_pair(512, 512), _pair(100, 100)], [_pair(512, 512)], 0.2, (512, 512)
    )
    assert tuple(out["patch_shape"]) == (100, 100)
    imread = sys.modules["tifffile"].imread
    assert [imread(p).shape for p in out["train_images"]] == [(512, 512), (100, 100)]


def test_with_the_option_a_100px_image_trains_at_the_512_patch(sessions):
    sid = _session()
    out = training.materialize_pairs(
        sid,
        [_pair(512, 512), _pair(100, 100)],
        [_pair(512, 512)],
        0.2,
        (512, 512),
        pad_to_patch=True,
    )
    assert tuple(out["patch_shape"]) == (512, 512)
    imread = sys.modules["tifffile"].imread
    shapes = [imread(p).shape for p in out["train_images"]]
    shapes += [imread(p).shape for p in out["train_labels"]]
    assert shapes == [(512, 512)] * 4


def test_padding_is_zero_at_the_bottom_right_and_keeps_the_original(sessions):
    """Bottom/right, as micro-SAM's own loaders and the research harness pad:
    the original pixels stay at the same coordinates, so labels stay aligned."""
    sid = _session()
    im, lb = _pair(100, 60)
    out = training.materialize_pairs(
        sid, [(im, lb)], [_pair(512, 512)], 0.2, (128, 128), pad_to_patch=True
    )
    imread = sys.modules["tifffile"].imread
    pim, plb = imread(out["train_images"][0]), imread(out["train_labels"][0])
    assert pim.shape == plb.shape == (128, 128)
    np.testing.assert_array_equal(pim[:100, :60], im)
    np.testing.assert_array_equal(plb[:100, :60], lb)
    assert not pim[100:, :].any() and not pim[:, 60:].any()
    assert not plb[100:, :].any() and not plb[:, 60:].any()
    # labels padded with background only: no new object id appears
    assert sorted(np.unique(plb).tolist()) == [0, 1]


def test_only_the_short_side_is_padded_and_large_images_are_untouched(sessions):
    sid = _session()
    out = training.materialize_pairs(
        sid,
        [_pair(100, 700), _pair(600, 600)],
        [_pair(80, 80)],
        0.2,
        (512, 512),
        pad_to_patch=True,
    )
    imread = sys.modules["tifffile"].imread
    assert [imread(p).shape for p in out["train_images"]] == [(512, 700), (600, 600)]
    # val is padded too: the trainer samples patch-sized crops from it as well
    assert imread(out["val_images"][0]).shape == (512, 512)
    assert tuple(out["patch_shape"]) == (512, 512)


def test_a_multichannel_image_pads_only_its_spatial_axes(sessions):
    sid = _session()
    im = np.random.default_rng(0).integers(0, 255, (100, 100, 3), dtype=np.uint8)
    lb = np.zeros((100, 100), dtype=np.uint16)
    lb[5:20, 5:20] = 3
    out = training.materialize_pairs(
        sid, [(im, lb)], [(im, lb)], 0.2, (128, 128), pad_to_patch=True
    )
    imread = sys.modules["tifffile"].imread
    assert imread(out["train_images"][0]).shape == (128, 128, 3)


def test_an_ignore_mask_is_padded_with_the_labels(sessions):
    """In ignore mode the mask must keep the label's shape, or the trainer's
    shape check refuses the run. Padding is background, i.e. annotated (0)."""
    sid = _session()
    im, lb = _pair(100, 100)
    ign = np.zeros((100, 100), dtype=bool)
    ign[:, 50:] = True
    out = training.materialize_pairs(
        sid,
        [(im, training.LabelImage(lb, ign))],
        [_pair(512, 512)],
        0.2,
        (128, 128),
        pad_to_patch=True,
    )
    man = training.read_ignore_manifest(sid)
    imread = sys.modules["tifffile"].imread
    m = imread(man["train"][0])
    assert m.shape == imread(out["train_labels"][0]).shape == (128, 128)
    assert m[:100, 50:100].all() and not m[100:, :].any() and not m[:, 100:].any()


# ── wiring: the option reaches materialize_pairs for micro-sam only ─────────


def _prepare(spec, params, monkeypatch):
    seen = {}

    def fake(session_id, train, val, val_fraction, patch_shape, pad_to_patch=False):
        seen["pad_to_patch"] = pad_to_patch
        return {"patch_shape": patch_shape}

    monkeypatch.setattr(training, "materialize_pairs", fake)
    trainer = trainers.BuiltinTrainer(spec, handle=None)
    asyncio.run(trainer.prepare_data(session_id="s", train=[], val=None, params=params))
    return seen["pad_to_patch"]


BASE = {"val_fraction": 0.2, "patch_shape": (512, 512)}


@pytest.mark.parametrize("spec", [trainers.MICROSAM, trainers.MICROSAM_INTERACTIVE])
def test_micro_sam_trainers_pass_the_option(spec, monkeypatch):
    assert _prepare(spec, {**BASE, "pad_to_patch": True}, monkeypatch) is True
    assert _prepare(spec, {**BASE, "pad_to_patch": False}, monkeypatch) is False
    # a run recorded before the option existed has no key: unchanged behaviour
    assert _prepare(spec, dict(BASE), monkeypatch) is False


def test_cellpose_never_pads(monkeypatch):
    assert (
        _prepare(trainers.CELLPOSE, {**BASE, "pad_to_patch": True}, monkeypatch)
        is False
    )


def test_the_option_is_listed_as_micro_sam_only():
    import entry

    assert entry.TRAINING_PARAM_BACKENDS["pad_to_patch"] == [
        "microsam",
        "microsam-interactive",
    ]


def test_the_option_is_shown_in_the_run_config():
    cfg = training.config_for_display({"pad_to_patch": True, "patch_shape": [512, 512]})
    assert cfg == {"patch_shape": [512, 512], "pad_to_patch": True}


# ── the start_training parameter reaches the subprocess params ──────────────


def _capturing_replica():
    """test_train_tile_size's capturing stub, plus the micro-SAM-only base
    checkpoint preflight that a cellpose model never reaches."""
    import test_train_tile_size as t

    class Replica(t._CapturingReplica):
        async def _refuse_unavailable_base_checkpoint(self, model_type) -> None:
            return None

    return t, Replica()


@pytest.mark.asyncio
@pytest.mark.parametrize("value, expected", [(True, True), (False, False)])
async def test_start_training_records_the_option(
    monkeypatch, tmp_path, value, expected
):
    """A dropped parameter would complete exactly like the default, so the
    params handed to the run are captured, not the run's outcome."""
    t, replica = _capturing_replica()
    monkeypatch.setenv("HOME", str(tmp_path))
    await t._call(replica=replica, model_type="vit_b_lm", pad_to_patch=value)
    await asyncio.sleep(0)
    assert replica.params["pad_to_patch"] is expected


@pytest.mark.asyncio
async def test_start_training_defaults_the_option_off(monkeypatch, tmp_path):
    """Omitted on a direct call, the Field default object arrives; it must
    read as off, never as a truthy object."""
    t, replica = _capturing_replica()
    monkeypatch.setenv("HOME", str(tmp_path))
    await t._call(replica=replica, model_type="vit_b_lm")
    await asyncio.sleep(0)
    assert replica.params["pad_to_patch"] is False
