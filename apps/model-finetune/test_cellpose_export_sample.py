"""A Cellpose export must not ship an all-zero test output.

The exporter used to take its test sample from ONE place: a 256 px centre crop
of the session's first training image. On an electron-microscopy kidney session
that crop lay entirely inside one large cell, so a correct model found nothing,
``output_sample.npy`` was all zero, and ``bioimageio.spec`` refused the package
("Output values are too small for reliable testing"). Every export of that
session failed the same way, whatever the model.

The worker now searches for a sample: the historical centre crop first (so a
session that exported before exports identically), then crops centred on
annotated objects from the session's own training labels, stopping at the first
crop on which the model segments something, and failing with a plain message
naming every crop tried when none does.

These arms drive the worker's own helpers with synthetic arrays and a stand-in
forward pass, so they need neither torch nor cellpose.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import export_worker_cellpose as ewc


def test_main_takes_its_sample_from_the_search():
    """THE CONTROL: the helpers below are only worth testing if ``main`` uses
    them, and no longer builds its sample from a bare centre crop."""
    source = Path(ewc.__file__).read_text()
    assert "_pick_sample(" in source and "_sample_candidates(" in source
    assert (
        'input_chw = _center_crop(_to_chw3(_load_array(params["train_images"][0])))'
        not in source
    )


def _label_with_cells(h=600, w=600, cells=((300, 300, 20), (100, 500, 15))):
    lab = np.zeros((h, w), dtype=np.uint16)
    for i, (cy, cx, r) in enumerate(cells, start=1):
        lab[cy - r : cy + r, cx - r : cx + r] = i
    return lab


def test_object_windows_hold_a_whole_object_and_stay_inside_the_image():
    lab = _label_with_cells()
    wins = ewc._object_windows(lab, size=256)
    assert wins, "no window for an image with two small annotated objects"
    for top, left, h, w in wins:
        assert (h, w) == (256, 256)
        assert 0 <= top <= 600 - 256 and 0 <= left <= 600 - 256
        crop = lab[top : top + h, left : left + w]
        ids = [i for i in np.unique(crop) if i]
        whole = [i for i in ids if (crop == i).sum() == (lab == i).sum()]
        assert whole, f"window {top, left} holds no whole object"
    # Ordered by distance from the image centre: the central cell comes first.
    top, left, _, _ = wins[0]
    assert lab[top + 128, left + 128] == 1


def test_object_windows_skip_objects_larger_than_the_crop():
    # One object 400 px across: no 256 crop can hold it whole.
    lab = np.zeros((600, 600), dtype=np.uint16)
    lab[100:500, 100:500] = 1
    assert ewc._object_windows(lab, size=256) == []


def test_object_windows_on_an_image_smaller_than_the_crop_use_the_whole_image():
    lab = _label_with_cells(h=100, w=100, cells=((50, 50, 10),))
    assert ewc._object_windows(lab, size=256) == [(0, 0, 100, 100)]


def test_pick_sample_falls_through_an_empty_crop_to_one_with_objects():
    empty = np.zeros((3, 8, 8), np.float32)
    full = np.ones((3, 8, 8), np.float32)

    def forward(batch):
        # A model that segments nothing in the first crop and one object in the second.
        return np.zeros((1, 8, 8)) if batch[0, 0, 0, 0] == 0 else np.ones((1, 8, 8))

    desc, chw, out = ewc._pick_sample(
        iter([("first", empty), ("second", full)]), forward
    )
    assert desc == "second" and chw is full
    assert out.dtype == np.float32 and out.max() == 1


def test_pick_sample_keeps_the_historical_crop_when_it_already_works():
    first = np.ones((3, 8, 8), np.float32)
    calls = []

    def forward(batch):
        calls.append(1)
        return np.ones((1, 8, 8))

    desc, chw, _ = ewc._pick_sample(
        iter([("first", first), ("second", first)]), forward
    )
    assert (
        desc == "first" and len(calls) == 1
    ), "searched past a sample that already worked"


def test_pick_sample_refuses_in_plain_words_when_nothing_is_found():
    zeros = np.zeros((3, 8, 8), np.float32)
    cands = iter([(f"crop {i}", zeros) for i in range(10)])
    with pytest.raises(RuntimeError) as exc:
        ewc._pick_sample(cands, lambda b: np.zeros((1, 8, 8)), max_tries=3)
    msg = str(exc.value)
    assert (
        "Tried 3 crop(s)" in msg and "crop 0: 0 objects" in msg and "crop 3" not in msg
    )


def test_sample_candidates_start_with_the_centre_crop_then_use_the_labels(tmp_path):
    img = np.random.default_rng(0).random((600, 600)).astype(np.float32)
    lab = _label_with_cells()
    np.save(tmp_path / "img.npy", img)
    np.save(tmp_path / "lab.npy", lab)
    cands = list(
        ewc._sample_candidates([str(tmp_path / "img.npy")], [str(tmp_path / "lab.npy")])
    )
    assert cands[0][0] == "centre crop of train image 0"
    assert np.array_equal(cands[0][1], ewc._center_crop(ewc._to_chw3(img)))
    assert len(cands) >= 2 and all(c.shape == (3, 256, 256) for _, c in cands)
    assert cands[1][0].startswith("train image 0, object crop")
