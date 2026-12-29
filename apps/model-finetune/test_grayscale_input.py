"""A grayscale image is the same input in the training, in use and in an export."""

import numpy as np
import pytest

import training

G = np.arange(20 * 24, dtype=np.uint8).reshape(20, 24) + 1
RGB = np.stack([G, G // 2, G // 3], axis=-1)


def _trained(image):
    """What Cellpose's trainer makes of an image, channels first (cellpose 4.2.1.1,
    train._reshape_norm): missing channels are empty."""
    data = training._to_hwc_or_hw(np.asarray(image))
    if data.ndim == 2:
        data = data[..., None]
    data = np.moveaxis(data, -1, 0)[:3]
    empty = np.zeros((3 - len(data), *data.shape[1:]), data.dtype)
    return np.concatenate([data, empty])


def _used(image):
    import runtime_cellpose as rc

    cls = getattr(rc.CellposeRuntime, "func_or_class", rc.CellposeRuntime)
    return np.moveaxis(cls._to_hwc3(image), -1, 0)


def _exported(image):
    import export_worker_cellpose as ewc

    return ewc._to_chw3(image)


@pytest.mark.parametrize("way", [_used, _exported])
@pytest.mark.parametrize(
    "image",
    [
        G,
        G[None],
        G[..., None],
        RGB[..., :2],
        np.moveaxis(RGB[..., :2], -1, 0),
        RGB,
        np.moveaxis(RGB, -1, 0),
        np.dstack([RGB, G]),
    ],
    ids=["HW", "1HW", "HW1", "HW2", "2HW", "HW3", "3HW", "HW4"],
)
def test_USE_and_EXPORT_feed_what_the_TRAINING_fed(way, image):
    got = way(image)
    assert got.shape == (3, 20, 24) and got.dtype == np.float32
    assert np.array_equal(got, _trained(image))


def test_a_GRAYSCALE_image_leaves_two_channels_EMPTY():
    for way in (_used, _exported):
        got = way(G)
        assert np.array_equal(got[0], G) and not got[1:].any()


@pytest.fixture
def wrapper(monkeypatch):
    """The model.py of an exported package, without a network."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("cellpose")
    import cellpose_model

    seen = []

    def make(**kwargs):
        one = object.__new__(cellpose_model.CellposeSAMWrapper)
        torch.nn.Module.__init__(one)
        for name, value in dict(
            channel_axis=None,
            diam_mean=30.0,
            flow_threshold=0.4,
            cellprob_threshold=0.0,
            stitch_threshold=0.0,
            cp_batch_size=8,
            normalize=True,
            do_3D=False,
            **kwargs,
        ).items():
            object.__setattr__(one, name, value)

        def evaluate(images, **_):
            seen.extend(images)
            return [np.zeros(i.shape[:2]) for i in images], None, None

        object.__setattr__(one, "eval", evaluate)
        return lambda chw: one.forward(torch.from_numpy(chw[None].astype("float32")))

    return make, seen


@pytest.mark.parametrize("gray_model", [True, False])
def test_a_PACKAGE_of_a_grayscale_model_takes_three_equal_channels_for_ONE(
    wrapper, gray_model
):
    make, seen = wrapper
    run = make(trained_on_grayscale=gray_model)
    run(np.stack([G, G, G]))
    run(np.moveaxis(RGB, -1, 0))
    run(G[None])
    equal, color, one = (np.moveaxis(i, -1, 0) for i in seen)
    assert np.array_equal(equal, _trained(G) if gray_model else np.stack([G] * 3))
    assert np.array_equal(color, np.moveaxis(RGB, -1, 0))
    assert np.array_equal(one, _trained(G))


def test_the_export_knows_whether_ALL_images_were_grayscale(tmp_path):
    import export_worker_cellpose as ewc

    np.save(tmp_path / "g.npy", G)
    np.save(tmp_path / "c.npy", RGB)
    g, c = str(tmp_path / "g.npy"), str(tmp_path / "c.npy")
    assert ewc._all_grayscale([g, g]) is True
    for images in ([g, c], [c], [], None, [g, str(tmp_path / "gone.npy")]):
        assert ewc._all_grayscale(images) is False


@pytest.mark.parametrize("gray", [True, False])
def test_the_package_SAYS_it_in_its_text(gray):
    import export_worker_cellpose as ewc

    text = ewc._doc("m", "s", 30.0, "cpsam", gray)
    assert f"trained_on_grayscale={gray}" in text
    assert ("trained on grayscale images" in text) is gray
    assert ("other two EMPTY" in text) is not gray
