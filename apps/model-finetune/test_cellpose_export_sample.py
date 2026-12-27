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


# --- images in which every object is larger than a crop ---


def _one_large(h=700, w=900, box=(100, 600, 60, 560)):
    lab = np.zeros((h, w), dtype=np.uint16)
    y0, y1, x0, x1 = box
    lab[y0:y1, x0:x1] = 4
    return lab


def _cut(lab, window):
    top, left, h, w = window
    assert top >= 0 and left >= 0
    assert top + h <= lab.shape[0] and left + w <= lab.shape[1]
    return lab[top : top + h, left : left + w]


@pytest.mark.parametrize(
    "box",
    [(100, 600, 60, 560), (0, 500, 0, 400), (200, 700, 500, 900), (5, 695, 5, 300)],
)
def test_a_large_object_is_shown_at_its_edge_and_then_whole(box):
    lab = _one_large(box=box)
    edge, whole = ewc._large_object_windows(lab)
    part = _cut(lab, edge)
    assert part.shape == (256, 256)
    assert 0.2 < (part > 0).mean() < 0.8, "the crop must show object and background"
    assert (_cut(lab, whole) > 0).sum() == (lab > 0).sum()


def test_the_edge_crop_stays_inside_the_image_beside_a_border():
    # The most room is to the left, and there the object ends near the top.
    lab = _one_large(300, 900, (0, 150, 400, 900))
    part = _cut(lab, ewc._large_object_windows(lab)[0])
    assert part.shape == (256, 256) and 0.2 < (part > 0).mean() < 0.8


def test_a_very_large_object_is_shown_at_its_edge_only():
    lab = _one_large(2000, 2000, (100, 1500, 100, 1500))
    assert len(ewc._large_object_windows(lab)) == 1


def test_of_several_large_objects_the_central_one_is_taken():
    lab = _one_large(1200, 1200, (0, 300, 0, 300))
    lab[400:800, 400:800] = 9
    whole = ewc._large_object_windows(lab)[1]
    assert (_cut(lab, whole) == 9).sum() == 400 * 400


def test_a_label_without_an_object_has_no_large_window():
    assert ewc._large_object_windows(np.zeros((50, 50), "uint16")) == []


def _files(tmp_path, labels):
    images, files = [], []
    for k, lab in enumerate(labels):
        images.append(str(tmp_path / f"i{k}.npy"))
        files.append(str(tmp_path / f"l{k}.npy"))
        np.save(images[-1], (lab > 0).astype("float32"))
        np.save(files[-1], lab)
    return images, files


def test_a_run_with_only_large_objects_finds_a_sample(tmp_path):
    images, labels = _files(tmp_path, [_one_large(box=(50, 650, 50, 850))] * 2)

    def forward(batch):  # finds an object only where it sees its edge
        inside = batch[0, 0] > 0
        return (inside if 0 < inside.mean() < 1 else inside * 0)[None]

    desc, chw, out = ewc._pick_sample(ewc._sample_candidates(images, labels), forward)
    assert "large object" in desc and out.max() == 1


def test_the_whole_image_is_the_LAST_try(tmp_path):
    lab = _one_large(box=(100, 600, 100, 800))
    images, labels = _files(tmp_path, [lab, lab])

    def forward(batch):  # needs all of the surroundings
        inside = batch[0, 0] > 0
        return (inside * (inside.shape == lab.shape))[None]

    found = list(ewc._sample_candidates(images, labels))
    assert ["whole train image" in d for d, _ in found] == [False] * 5 + [True] * 2
    desc, chw, out = ewc._pick_sample(iter(found), forward)
    assert desc == "the whole train image 0" and chw.shape == (3, 700, 900)


@pytest.mark.parametrize("n_images", [1, 2, 3, 4, 5, 20])
def test_a_whole_image_is_tried_with_ANY_number_of_images(tmp_path, n_images):
    lab = _one_large(box=(100, 600, 100, 800))
    images, labels = _files(tmp_path, [lab] * n_images)
    tries = []

    def forward(batch):  # needs all of the surroundings
        tries.append(batch.shape)
        inside = batch[0, 0] > 0
        return (inside * (inside.shape == lab.shape))[None]

    desc, _, _ = ewc._pick_sample(ewc._sample_candidates(images, labels), forward)
    assert desc == "the whole train image 0"
    assert len(tries) <= ewc.SAMPLE_MAX_CROPS + 1


def test_the_first_six_tries_are_those_of_before(tmp_path):
    """An export that worked keeps its test example, and none takes longer than 8 tries."""
    lab = _one_large(box=(100, 600, 100, 800))
    images, labels = _files(tmp_path, [lab] * 5)
    names = [d for d, _ in ewc._sample_candidates(images, labels)]
    crops = [d for d, _ in ewc._crop_candidates(images, labels, 256, [], set())]
    assert names[:6] == crops[:6] and len(crops) == 11
    assert names[6:] == ["the whole train image 0", "the whole train image 1"]
    assert ewc.SAMPLE_MAX_TRIES == len(names) == 8


def test_an_image_too_large_for_the_CPU_is_not_tried_as_a_whole(tmp_path):
    lab = _one_large(1100, 900, (50, 1050, 50, 850))
    names = [d for d, _ in ewc._sample_candidates(*_files(tmp_path, [lab]))]
    assert len(names) == 2 and not any("whole train image" in n for n in names)


def test_a_crop_that_is_the_whole_image_already_is_not_tried_twice(tmp_path):
    lab = _one_large(box=(50, 650, 50, 850))
    names = [d for d, _ in ewc._sample_candidates(*_files(tmp_path, [lab]))]
    assert "700 x 900 crop" in names[-1] and len(names) == 3


def test_smaller_objects_of_any_image_come_before_the_large_ones(tmp_path):
    images, labels = _files(tmp_path, [_one_large(), _label_with_cells()])
    names = [desc for desc, _ in ewc._sample_candidates(images, labels)]
    assert names[0].startswith("centre crop")
    assert ["large object" in n for n in names[:-1]] == [False] * 3 + [True] * 2
    assert names[-1] == "the whole train image 0"
