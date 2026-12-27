"""A run whose images hold ONE object each can be exported.

The export refused such a run after its training was over, because it looked for
a label with two objects. micro-SAM's exporter does not need one: with a decoder
it never reads the labels, and without a decoder it only needs two example
prompts. ``export_worker`` now makes both cases work, takes the labels of the
image it hands over, and goes on to the next image if the model finds nothing.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

import export_worker as ew

NOTHING = (
    "Automatic instance segmentation did not find any objects in the test image. "
    "The exported model would fail its test procedure."
)


def _label(*boxes, shape=(40, 60), first=1):
    out = np.zeros(shape, "int32")
    for i, (y0, y1, x0, x1) in enumerate(boxes):
        out[y0:y1, x0:x1] = first + i
    return out


def _saved(tmp_path, labels):
    """Images whose value says which one it is, and their labels, as files."""
    images, files = [], []
    for i, label in enumerate(labels):
        images.append(str(tmp_path / f"img{i}.npy"))
        files.append(str(tmp_path / f"lab{i}.npy"))
        np.save(images[-1], np.full(label.shape, i, "uint8"))
        np.save(files[-1], label)
    return images, files


class Exporter:
    """Stands in for micro-SAM: finds something only in the images named."""

    def __init__(self, finds):
        self.finds, self.seen, self.labels = finds, [], []

    def __call__(self, image, label_image):
        self.seen.append(int(image.flat[0]))
        self.labels.append(label_image)
        if self.seen[-1] not in self.finds:
            raise RuntimeError(NOTHING)
        return "exported"


@pytest.mark.parametrize("box", [(5, 25, 10, 20), (5, 15, 10, 50), (5, 6, 10, 12)])
def test_one_object_gives_two_prompts_inside_it(box):
    label = _label(box, first=7)
    two = ew._two_objects(label)
    assert set(np.unique(two)) == {0, 1, 2}
    assert np.array_equal(two > 0, label > 0)


def test_one_object_is_cut_along_its_longer_side():
    two = ew._two_objects(_label((5, 15, 10, 50)))
    assert np.nonzero(two == 1)[1].max() <= np.nonzero(two == 2)[1].min()
    two = ew._two_objects(_label((5, 35, 10, 20)))
    assert np.nonzero(two == 1)[0].max() <= np.nonzero(two == 2)[0].min()


def test_of_several_objects_the_two_largest_are_kept_whole():
    label = _label((0, 2, 0, 2), (5, 15, 5, 15), (20, 40, 20, 40), first=3)
    two = ew._two_objects(label)
    assert np.array_equal(two == 1, label == 5)
    assert np.array_equal(two == 2, label == 4)


def test_a_label_without_an_object_is_no_example():
    assert ew._two_objects(_label()) is None
    assert ew._two_objects(_label((3, 4, 3, 4))) is None


def test_a_run_with_one_object_per_image_is_exported(tmp_path):
    export = Exporter(finds={0})
    images, labels = _saved(tmp_path, [_label((5, 25, 10, 20))] * 2)
    assert ew._export_with_an_example(export, images, labels) == "exported"
    assert export.seen == [0]


def test_the_labels_belong_to_the_image_handed_over(tmp_path):
    second = _label((5, 25, 10, 20), (30, 35, 30, 50), shape=(50, 70))
    images, labels = _saved(tmp_path, [_label(), second])
    export = Exporter(finds={1})
    ew._export_with_an_example(export, images, labels)
    assert export.seen == [1]
    assert np.array_equal(export.labels[0] > 0, second > 0)


def test_the_next_image_is_tried_when_the_model_finds_nothing(tmp_path):
    export = Exporter(finds={2})
    images, labels = _saved(tmp_path, [_label((5, 25, 10, 20))] * 4)
    assert ew._export_with_an_example(export, images, labels) == "exported"
    assert export.seen == [0, 1, 2]


def test_a_model_that_finds_nothing_is_refused_with_what_helps(tmp_path):
    export = Exporter(finds=set())
    n = ew.EXAMPLE_MAX_IMAGES
    images, labels = _saved(tmp_path, [_label((5, 25, 10, 20))] * (n + 2))
    with pytest.raises(ValueError, match=f"none in the {n} .*Train for more epochs"):
        ew._export_with_an_example(export, images, labels)
    assert export.seen == list(range(n))


def test_no_labelled_object_at_all_is_refused(tmp_path):
    images, labels = _saved(tmp_path, [_label()] * 2)
    with pytest.raises(ValueError, match="none of the training images"):
        ew._export_with_an_example(Exporter(finds={0}), images, labels)


def test_any_other_failure_of_the_exporter_is_not_retried(tmp_path):
    calls = []

    def export(image, label_image):
        calls.append(1)
        raise RuntimeError("out of memory")

    images, labels = _saved(tmp_path, [_label((5, 25, 10, 20))] * 2)
    with pytest.raises(RuntimeError, match="out of memory"):
        ew._export_with_an_example(export, images, labels)
    assert len(calls) == 1


def test_the_worker_hands_such_an_example_to_micro_sam(tmp_path, monkeypatch):
    images, labels = _saved(tmp_path, [_label(), _label((5, 25, 10, 20))])
    (tmp_path / "request.json").write_text(
        '{"name": "One object", "description": "Mine", "authors": [{"name": "A"}]}'
    )
    (tmp_path / "best.pt").write_bytes(b"x")
    params = dict(model_type="vit_t_lm", train_images=images, train_labels=labels)
    monkeypatch.setattr(
        ew.training, "read_training_params", lambda _: params, raising=False
    )
    monkeypatch.setattr(
        ew.training, "checkpoint_path", lambda _: tmp_path / "best.pt", raising=False
    )
    # the real one imports bioimageio, which this test does not need
    monkeypatch.setattr(ew, "_authors", lambda raw: [a["name"] for a in raw])
    got = {}

    def export_sam_model(**kwargs):
        got.update(kwargs)
        raise RuntimeError("far enough")

    module = types.ModuleType("micro_sam.bioimageio")
    module.export_sam_model = export_sam_model
    monkeypatch.setitem(sys.modules, "micro_sam", types.ModuleType("micro_sam"))
    monkeypatch.setitem(sys.modules, "micro_sam.bioimageio", module)
    with pytest.raises(RuntimeError, match="far enough"):
        ew.main("a-run", str(tmp_path))
    assert int(got["image"].flat[0]) == 1
    assert set(np.unique(got["label_image"])) == {0, 1, 2}
    assert got["model_type"] == "vit_t_lm" and got["name"] == "One object"
    assert got["checkpoint_path"] == str(tmp_path / "best.pt")
    assert got["description"] == "Mine" and got["authors"] == ["A"]
    assert got["output_path"].startswith(str(tmp_path))
    assert got["output_path"].endswith(".zip")
