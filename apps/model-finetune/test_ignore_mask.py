"""Training honours an ignore mask, so sparse annotation does not teach background.

An annotator labels a few cells inside an area they looked at, not every cell in
the image. The area is a GeoJSON feature with ``properties.kind == "region"``.
Everything outside every region was never looked at, so it must reach a trainer
as IGNORED, not as background.

The agreed data shape carries the ignore mask OUT OF BAND: the labels array is 0
where a pixel is ignored, and a separate array says which pixels those are. That
makes the failure silent. A trainer that reads only the labels sees a well-formed
label image in which every ignored pixel is background, trains without a warning
and learns that unannotated cells are empty. So most arms here assert on the
ignore mask itself, and on where it travels, not on the labels alone.

What runs here and what does not. torch, torch_em and micro_sam are not in this
suite's image, so the parts of the micro-SAM path that need them are driven with
small stand-ins: the label transform and sampler wrappers are given a fake inner
transform and sampler, and the loss masking is checked on numpy arrays, which the
masking code accepts as well as tensors. The A/B training runs that show the mask
changes the loss and the validation metric need the real stack and a GPU, and are
reported on the pull request.
"""

from __future__ import annotations

import json
import sys
import types

import numpy as np
import pytest

import training


def _poly(x0, y0, x1, y1, kind=None):
    feat = {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
        },
    }
    if kind is not None:
        feat["properties"] = {"kind": kind}
    return feat


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _fake_tifffile():
    """tifffile is not in this suite's install, so files are written with numpy
    under the same names. Only the bytes on disk differ; every path, shape and
    dtype the code under test sees is the real one."""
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


def _session(sessions, backend="microsam"):
    sid = training.new_session_id()
    training.session_dir(sid).mkdir(parents=True, exist_ok=True)
    training.write_status(sid, status="PREPARING", backend=backend)
    return sid


# ── deriving the mask from the GeoJSON payload ──────────────────────────────


def test_a_region_is_not_drawn_as_an_object_and_outside_it_is_ignored():
    """The defect's first half: today a region polygon is just another polygon,
    so it becomes one giant training object. It must be neither drawn nor given
    an id, and the pixels outside it must be marked ignored."""
    payload = _fc(_poly(0, 0, 19, 19, kind="region"), _poly(4, 4, 9, 9))
    lbl = training.rasterize_geojson(payload, width=40, height=40)

    assert sorted(np.unique(np.asarray(lbl)).tolist()) == [0, 1]
    ign = training.ignore_mask_of(lbl)
    assert ign is not None, "a payload with a region must carry an ignore mask"
    assert ign.shape == (40, 40) and ign.dtype == np.bool_
    assert not ign[10, 10], "inside the region is annotated (background here)"
    assert ign[30, 30], "outside every region is ignored"
    assert not ign[6, 6], "an annotated object is never ignored"


def test_an_object_drawn_outside_every_region_is_still_trained():
    """A person who drew an object looked at it. Ignoring it would delete a
    label somebody made, so an object counts as annotated wherever it is."""
    payload = _fc(_poly(0, 0, 9, 9, kind="region"), _poly(25, 25, 32, 32))
    lbl = training.rasterize_geojson(payload, width=40, height=40)
    ign = training.ignore_mask_of(lbl)
    assert int(np.asarray(lbl)[28, 28]) == 1
    assert not ign[28, 28]
    assert ign[20, 20]


def test_labels_are_zero_wherever_the_mask_says_ignored():
    """The agreed invariant: the array a trainer reads is 0 where ignored."""
    payload = _fc(
        _poly(0, 0, 19, 19, kind="region"), _poly(4, 4, 9, 9), _poly(25, 2, 35, 8)
    )
    lbl = training.rasterize_geojson(payload, width=40, height=40)
    ign = training.ignore_mask_of(lbl)
    assert not np.any(np.asarray(lbl)[ign])


def test_no_region_means_no_mask_and_exactly_todays_labels():
    """A dataset with no region features behaves exactly as before: the whole
    image is annotated, and the return value is a plain array."""
    payload = _fc(_poly(4, 4, 9, 9), _poly(20, 20, 30, 30))
    lbl = training.rasterize_geojson(payload, width=40, height=40)
    assert type(lbl) is np.ndarray
    assert training.ignore_mask_of(lbl) is None
    assert sorted(np.unique(lbl).tolist()) == [0, 1, 2]


def test_a_region_does_not_explain_an_empty_mask():
    """The empty-mask diagnosis reports object polygon bounds. A region's bounds
    there would describe the wrong thing."""
    payload = _fc(_poly(0, 0, 100, 100, kind="region"))
    assert training.polygon_coordinate_bounds(payload) is None


def test_region_feature_recognition_is_exact():
    assert training.is_region_feature(_poly(0, 0, 1, 1, kind="region"))
    assert not training.is_region_feature(_poly(0, 0, 1, 1, kind="object"))
    assert not training.is_region_feature(_poly(0, 0, 1, 1))
    assert not training.is_region_feature({"properties": "region"})


# ── materialising the mask beside the labels ────────────────────────────────


def _pair(h=32, w=32, ignore=True):
    im = np.zeros((h, w), dtype=np.uint8)
    lb = np.zeros((h, w), dtype=np.uint16)
    lb[4:12, 4:12] = 1
    if not ignore:
        return im, lb
    ign = np.zeros((h, w), dtype=bool)
    ign[:, 20:] = True
    return im, training.LabelImage(lb, ign)


def test_materialize_writes_the_mask_and_a_manifest(sessions):
    tifffile = sys.modules["tifffile"]

    sid = _session(sessions)
    out = training.materialize_pairs(
        sid, [_pair(), _pair(ignore=False)], [_pair()], 0.2, (16, 16)
    )
    assert out["ignore_mask"] is True
    man = training.read_ignore_manifest(sid)
    assert man is not None
    assert len(man["train"]) == len(out["train_labels"]) == 2
    assert len(man["val"]) == len(out["val_labels"]) == 1
    first = tifffile.imread(man["train"][0])
    assert first.dtype == np.uint8 and first[:, 25].all() and not first[:, 5].any()
    # An image with no mask in an ignore-mode dataset is fully annotated.
    assert not tifffile.imread(man["train"][1]).any()


def test_materialize_without_any_mask_writes_no_manifest(sessions):
    sid = _session(sessions)
    out = training.materialize_pairs(
        sid, [_pair(ignore=False)], [_pair(ignore=False)], 0.2, (16, 16)
    )
    assert out["ignore_mask"] is False
    assert training.read_ignore_manifest(sid) is None


def test_ignore_polarity_one_means_ignored_end_to_end(sessions):
    """POLARITY: in the ignore mask, 1 MEANS IGNORED (never looked at) and 0
    means annotated. Inverted, a run trains on exactly the pixels it should skip
    and skips the ones a person labelled, and nothing raises. So the fixture is
    built by hand with a known layout and every stage is checked against it:
    the region is the LEFT half, so the RIGHT half must read 1 everywhere."""
    tifffile = sys.modules["tifffile"]
    IGNORED, ANNOTATED = 1, 0
    payload = _fc(_poly(0, 0, 15, 31, kind="region"), _poly(3, 3, 9, 9))
    lbl = training.rasterize_geojson(payload, width=32, height=32)
    ign = training.ignore_mask_of(lbl)
    assert ign[:, 20:].all() and not ign[:, :15].any()

    sid = _session(sessions)
    im = np.zeros((32, 32), np.uint8)
    training.materialize_pairs(sid, [(im, lbl)], [(im, lbl)], 0.2, (16, 16))
    on_disk = tifffile.imread(training.read_ignore_manifest(sid)["train"][0])
    assert (on_disk[:, 20:] == IGNORED).all(), "right half is outside the region"
    assert (on_disk[:, :15] == ANNOTATED).all(), "left half is inside the region"
    assert on_disk[5, 5] == ANNOTATED, "an object pixel is annotated"

    back = training.load_ignore_masks(sid, *_label_lists(sid))["train"][0]
    assert back[:, 20:].all() and not back[:, :15].any()
    # And in the channel the loss reads: 1 there removes the pixel.
    comb = training.combine_labels_and_ignore(np.asarray(lbl), back)
    t = training.IgnoreChannelLabelTransform(lambda l: np.stack([l > 0] * 3))(comb)
    assert (t[-1][:, 20:] == IGNORED).all() and (t[-1][:, :15] == ANNOTATED).all()
    pred = np.ones((1, 3, 32, 32), np.float32)
    p, _ = training.apply_ignore_channel(pred, t[None])
    assert (p[0, :, :, 20:] == 0).all() and (p[0, :, :, :15] == 1).all()


def _label_lists(sid):
    root = training.session_dir(sid) / "data"
    return (
        [str(root / "train" / "labels" / "0000.tif")],
        [str(root / "val" / "labels" / "0000.tif")],
    )


def test_labels_are_written_as_given_with_no_stripping(sessions):
    """The split into labels (0 where ignored) and mask happens upstream, once.
    Materialisation does not re-derive or strip anything from label values."""
    tifffile = sys.modules["tifffile"]
    sid = _session(sessions)
    im, lb = _pair()
    raw = np.asarray(lb).copy()
    raw[2:6, 22:28] = 2
    lb = training.LabelImage(raw, training.ignore_mask_of(lb))
    out = training.materialize_pairs(sid, [(im, lb)], [(im, lb)], 0.2, (16, 16))
    assert np.array_equal(tifffile.imread(out["train_labels"][0]), raw)


def test_the_training_path_never_names_the_in_band_file():
    """``mask_with_ignore.tif`` is the IN-BAND form, named so nobody hands it
    to a trainer. No training module may open it."""
    from pathlib import Path

    here = Path(training.__file__).parent
    for name in ("training.py", "train_worker.py", "train_worker_cellpose.py"):
        text = (here / name).read_text()
        assert "mask_with_ignore" not in text, name
        assert "def " in text, name  # the read worked: a positive control


def test_cellpose_refuses_an_ignore_dataset_with_a_stable_code(sessions):
    """Cellpose 4.2.1.1's train_seg has no per-pixel ignore and no loss hook, so
    an ignore dataset would train exactly the defect. It is refused before any
    GPU is claimed, with a code a caller can branch on."""
    sid = _session(sessions, backend="cellpose")
    with pytest.raises(training.IgnoreMaskRefused) as exc:
        training.materialize_pairs(sid, [_pair()], [_pair()], 0.2, (16, 16))
    assert exc.value.code == "feature_unsupported"
    assert exc.value.feature == "ignore_mask"
    assert "[refusal:feature_unsupported]" in str(exc.value)
    assert "[feature:ignore_mask]" in str(exc.value)


def test_cellpose_still_trains_a_dataset_with_no_mask(sessions):
    sid = _session(sessions, backend="cellpose")
    out = training.materialize_pairs(
        sid, [_pair(ignore=False)], [_pair(ignore=False)], 0.2, (16, 16)
    )
    assert out["ignore_mask"] is False


def test_a_mask_of_the_wrong_shape_is_refused_with_a_code(sessions):
    sid = _session(sessions)
    im, lb = _pair()
    bad = training.LabelImage(np.asarray(lb), np.zeros((8, 8), dtype=bool))
    with pytest.raises(training.IgnoreMaskRefused) as exc:
        training.materialize_pairs(sid, [(im, bad)], [(im, bad)], 0.2, (16, 16))
    assert exc.value.code == "ignore_mask_shape_mismatch"


def test_a_mask_that_is_not_binary_is_refused_with_a_code(sessions):
    sid = _session(sessions)
    im, lb = _pair()
    bad = training.LabelImage(np.asarray(lb), np.full((32, 32), 7, dtype=np.uint8))
    with pytest.raises(training.IgnoreMaskRefused) as exc:
        training.materialize_pairs(sid, [(im, bad)], [(im, bad)], 0.2, (16, 16))
    assert exc.value.code == "ignore_mask_dtype_invalid"


# ── the worker reading the mask back ────────────────────────────────────────


def _materialised(sessions):
    sid = _session(sessions)
    out = training.materialize_pairs(sid, [_pair()], [_pair()], 0.2, (16, 16))
    return sid, (out["train_labels"], out["val_labels"])


def test_worker_reads_back_what_was_written(sessions):
    sid, (train_labels, val_labels) = _materialised(sessions)
    masks = training.load_ignore_masks(sid, train_labels, val_labels)
    assert masks is not None
    assert len(masks["train"]) == 1 and masks["train"][0][:, 25].all()


def test_worker_with_no_manifest_takes_the_unchanged_path(sessions):
    sid = _session(sessions)
    out = training.materialize_pairs(
        sid, [_pair(ignore=False)], [_pair(ignore=False)], 0.2, (16, 16)
    )
    tl, vl = out["train_labels"], out["val_labels"]
    assert training.load_ignore_masks(sid, tl, vl) is None


def test_a_missing_mask_file_is_refused_not_trained_as_background(sessions):
    """The silent failure in one line: if the mask file is gone, falling back to
    the labels alone trains ignore as background. It must refuse instead."""
    from pathlib import Path

    sid, (tl, vl) = _materialised(sessions)
    Path(training.read_ignore_manifest(sid)["train"][0]).unlink()
    with pytest.raises(training.IgnoreMaskRefused) as exc:
        training.load_ignore_masks(sid, tl, vl)
    assert exc.value.code == "ignore_mask_missing"


def test_a_manifest_that_does_not_cover_every_label_is_refused(sessions):
    sid, (tl, vl) = _materialised(sessions)
    p = training.ignore_manifest_path(sid)
    man = json.loads(p.read_text())
    man["train"] = []
    p.write_text(json.dumps(man))
    with pytest.raises(training.IgnoreMaskRefused) as exc:
        training.load_ignore_masks(sid, tl, vl)
    assert exc.value.code == "ignore_mask_missing"


def test_a_mask_file_of_the_wrong_shape_is_refused(sessions):
    tifffile = sys.modules["tifffile"]

    sid, (tl, vl) = _materialised(sessions)
    tifffile.imwrite(
        training.read_ignore_manifest(sid)["val"][0], np.zeros((5, 5), np.uint8)
    )
    with pytest.raises(training.IgnoreMaskRefused) as exc:
        training.load_ignore_masks(sid, tl, vl)
    assert exc.value.code == "ignore_mask_shape_mismatch"


def test_a_mask_file_of_the_wrong_dtype_is_refused(sessions):
    tifffile = sys.modules["tifffile"]

    sid, (tl, vl) = _materialised(sessions)
    tifffile.imwrite(
        training.read_ignore_manifest(sid)["train"][0],
        np.full((32, 32), 0.5, np.float32),
    )
    with pytest.raises(training.IgnoreMaskRefused) as exc:
        training.load_ignore_masks(sid, tl, vl)
    assert exc.value.code == "ignore_mask_dtype_invalid"


def test_refusal_codes_are_stable_strings():
    """Callers branch on these, so they are a contract: pinned verbatim."""
    assert training.IGNORE_MASK_REFUSAL_CODES == frozenset(
        {
            "feature_unsupported",
            "ignore_mask_missing",
            "ignore_mask_shape_mismatch",
            "ignore_mask_dtype_invalid",
            "ignore_mask_not_applied",
        }
    )


# ── per-trainer capability ──────────────────────────────────────────────────


def test_capability_is_declared_per_backend():
    assert training.backend_supports("microsam", training.FEATURE_IGNORE_MASK)
    assert not training.backend_supports("cellpose", training.FEATURE_IGNORE_MASK)
    # An unknown backend is "cannot say", never "supported".
    assert not training.backend_supports("nope", training.FEATURE_IGNORE_MASK)


# ── micro-SAM plumbing, with stand-ins for torch_em ─────────────────────────


def test_combined_labels_mark_ignored_pixels_with_the_sentinel():
    lb = np.zeros((6, 6), np.uint16)
    lb[1:3, 1:3] = 4
    ign = np.zeros((6, 6), bool)
    ign[:, 4:] = True
    comb = training.combine_labels_and_ignore(lb, ign)
    assert comb.dtype == np.int32
    assert (comb[:, 4:] == training.IGNORE_SENTINEL).all()
    assert int(comb[2, 2]) == 4 and int(comb[0, 0]) == 0


def test_the_sampler_never_counts_the_sentinel_as_an_object():
    """A crop holding only ignored pixels must be REJECTED. Counted naively the
    sentinel is one distinct non-zero value and passes a one-object sampler."""
    seen = []

    def inner(x, y):
        seen.append(y.copy())
        return bool(np.any(y > 0))

    sampler = training.IgnoreAwareSampler(inner)
    only_ignored = np.full((4, 4), training.IGNORE_SENTINEL, np.int32)
    assert sampler(None, only_ignored) is False
    assert not np.any(seen[-1] == training.IGNORE_SENTINEL)
    with_obj = only_ignored.copy()
    with_obj[0, 0] = 3
    assert sampler(None, with_obj) is True


def test_the_label_transform_appends_the_ignore_channel():
    """The trainer's decoder target gains a last channel holding the mask, and
    the inner transform never sees the sentinel."""
    got = {}

    def inner(lbl):
        got["lbl"] = lbl.copy()
        return np.stack([lbl > 0, lbl > 0, lbl > 0, lbl > 0]).astype(np.float32)

    t = training.IgnoreChannelLabelTransform(inner)
    comb = np.zeros((5, 5), np.int32)
    comb[0, 0] = 2
    comb[:, 3:] = training.IGNORE_SENTINEL
    out = t(comb)
    assert out.shape == (5, 5, 5)
    assert not np.any(got["lbl"] == training.IGNORE_SENTINEL)
    assert (out[-1][:, 3:] == 1).all() and (out[-1][:, :3] == 0).all()


def test_masking_removes_ignored_pixels_from_both_prediction_and_target():
    pred = np.ones((1, 3, 2, 2), np.float32)
    target = np.zeros((1, 4, 2, 2), np.float32)
    target[0, 3, 0, 0] = 1.0  # ignore pixel (0, 0)
    p, t = training.apply_ignore_channel(pred, target)
    assert p.shape == (1, 3, 2, 2) and t.shape == (1, 3, 2, 2)
    assert (p[0, :, 0, 0] == 0).all() and (p[0, :, 1, 1] == 1).all()


def test_masking_refuses_a_target_without_the_ignore_channel():
    """In ignore mode every target must carry the mask. A target that does not
    means the label transform was not applied, and training on would be the
    silent defect -- so it raises."""
    with pytest.raises(ValueError, match="ignore_mask_not_applied"):
        training.apply_ignore_channel(
            np.ones((1, 3, 2, 2), np.float32), np.zeros((1, 3, 2, 2), np.float32)
        )


def test_train_worker_knows_whether_train_sam_still_builds_the_loss_it_patches(
    monkeypatch,
):
    """The micro-SAM path replaces the decoder loss that train_sam constructs.
    If a micro-sam upgrade stops constructing it that way, the replacement would
    silently not apply, so the worker checks the source first."""
    import train_worker

    good = "x = torch_em.loss.DiceBasedDistanceLoss(mask_distances_in_bg=True)"
    assert train_worker.train_sam_builds_patchable_loss(good)
    assert not train_worker.train_sam_builds_patchable_loss("x = MyLoss()")


def test_the_cellpose_worker_refuses_a_run_that_carries_a_mask(sessions):
    """The same refusal at the last point before train_seg, in case a mask
    reaches the cellpose worker by a route that skipped materialisation."""
    import train_worker_cellpose

    sid, _ = _materialised(sessions)  # a micro-sam session with a manifest
    with pytest.raises(training.IgnoreMaskRefused) as exc:
        train_worker_cellpose.refuse_ignore_mask(sid)
    assert exc.value.code == "feature_unsupported"

    clean = _session(sessions, backend="cellpose")
    train_worker_cellpose.refuse_ignore_mask(clean)  # no manifest: no refusal


def test_a_run_without_regions_clears_a_stale_manifest(sessions):
    """Re-materialising a session must not leave a previous attempt's manifest
    behind, or the trainer would apply masks that no longer match the data."""
    sid, _ = _materialised(sessions)
    assert training.read_ignore_manifest(sid) is not None
    training.materialize_pairs(
        sid, [_pair(ignore=False)], [_pair(ignore=False)], 0.2, (16, 16)
    )
    assert training.read_ignore_manifest(sid) is None


def test_masking_keeps_the_prediction_dtype():
    """A float32 mask would promote a half-precision prediction, so a run with
    a mask that excludes nothing would compute its loss at a different
    precision from a run without one -- measured, under the trainer's mixed
    precision, as a different loss on the very first step."""
    pred = np.ones((1, 3, 2, 2), np.float16)
    target = np.zeros((1, 4, 2, 2), np.float32)
    p, _ = training.apply_ignore_channel(pred, target)
    assert p.dtype == np.float16


def test_the_sentinel_cannot_collide_with_a_label():
    lb = np.zeros((4, 4), np.int32)
    lb[0, 0] = -1
    with pytest.raises(ValueError, match="non-negative"):
        training.combine_labels_and_ignore(lb, np.zeros((4, 4), bool))


def test_a_staged_label_keeps_its_mask_and_its_polarity():
    """A label that crosses a file boundary keeps its mask, still out of band:
    1 in ``ignore`` means IGNORED."""
    lb = np.zeros((6, 6), np.uint16)
    lb[1:3, 1:3] = 1
    ign = np.zeros((6, 6), bool)
    ign[:, 4:] = True
    back = training.decode_staged_label(
        training.encode_staged_label(training.LabelImage(lb, ign))
    )
    assert np.array_equal(np.asarray(back), lb)
    assert np.array_equal(training.ignore_mask_of(back), ign)


def test_a_staged_npz_without_its_mask_is_refused():
    from io import BytesIO

    buf = BytesIO()
    np.savez(buf, labels=np.ones((4, 4), np.uint16))
    with pytest.raises(training.IgnoreMaskRefused) as exc:
        training.decode_staged_label(buf.getvalue())
    assert exc.value.code == "ignore_mask_missing"


def test_which_conversions_keep_the_mask():
    """Pinned because callers rely on it: methods keep the mask, conversion to
    a base ndarray drops it."""
    lbl = training.LabelImage(np.ones((3, 3), np.uint16), np.zeros((3, 3), bool))
    for keeps in (lbl.astype(np.int64), lbl.copy(), np.squeeze(lbl)):
        assert training.ignore_mask_of(keeps) is not None
    for drops in (np.asarray(lbl), np.array(lbl)):
        assert training.ignore_mask_of(drops) is None
