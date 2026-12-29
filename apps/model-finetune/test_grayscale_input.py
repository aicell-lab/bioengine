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


def _package_rule():
    """``three_channels`` out of the package's own file, which needs PyTorch and Cellpose
    to be imported. The function needs neither."""
    import ast
    from pathlib import Path

    tree = ast.parse(Path(training.__file__).with_name("cellpose_model.py").read_text())
    wanted = [n for n in tree.body if getattr(n, "name", "") == "three_channels"]
    space = {"np": np}
    exec(compile(ast.Module(wanted, []), "cellpose_model.py", "exec"), space)
    uses = [
        ast.unparse(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "three_channels"
    ]
    assert uses == ["three_channels(img_np, self.trained_on_grayscale)"]
    # The flag gets from the rdf to the rule, and the rule's result to the network.
    lines = [ast.unparse(node) for node in ast.walk(tree) if isinstance(node, ast.stmt)]
    assert lines.count("self.trained_on_grayscale = trained_on_grayscale") == 1
    rule = "img_np = three_channels(img_np, self.trained_on_grayscale)"
    loop = next(x for x in lines if x.startswith("for img in x:")).split("\n    ")
    assert loop[-2:] == [rule, "image_list.append(img_np)"]
    return lambda chw, gray: np.moveaxis(
        space["three_channels"](np.moveaxis(chw, 0, -1), gray), -1, 0
    )


@pytest.mark.parametrize("gray_model", [True, False])
def test_the_PACKAGE_feeds_it_too_and_takes_three_equal_channels_for_ONE(gray_model):
    rule = _package_rule()
    color, copies = np.moveaxis(RGB, -1, 0), np.stack([G, G, G])
    assert np.array_equal(rule(G[None], gray_model), _trained(G))
    assert np.array_equal(rule(color[:2], gray_model), _trained(color[:2]))
    assert np.array_equal(rule(color, gray_model), color)
    assert np.array_equal(
        rule(copies, gray_model), _trained(G) if gray_model else copies
    )


def test_the_rule_is_CELLPOSES_OWN():
    """``_trained`` against the installed Cellpose, for training and for use. Skipped
    where Cellpose is not installed."""
    train = pytest.importorskip("cellpose.train")
    from cellpose import transforms

    for image in (G, RGB, RGB[..., :2]):
        ours = _trained(image)
        assert np.array_equal(train._reshape_norm([np.moveaxis(ours, 0, -1)])[0], ours)
        given = image if image.ndim == 2 else np.moveaxis(image, -1, 0)
        assert np.array_equal(train._reshape_norm([given])[0], ours)
        # In use Cellpose keeps the channels it is given and leaves out the others.
        used = np.moveaxis(transforms.convert_image(image), -1, 0)
        assert np.array_equal(used, ours[: len(used)]) and not ours[len(used) :].any()


def test_the_export_knows_whether_ALL_images_were_grayscale(tmp_path):
    import export_worker_cellpose as ewc

    np.save(tmp_path / "g.npy", G)
    np.save(tmp_path / "c.npy", RGB)
    g, c = str(tmp_path / "g.npy"), str(tmp_path / "c.npy")
    assert ewc._all_grayscale([g, g]) is True
    assert ewc._all_grayscale([g] * 60) is True
    late = [g] * 50 + [c]
    for images in ([g, c], late, [c], [], None, [g, str(tmp_path / "gone.npy")]):
        assert ewc._all_grayscale(images) is False


@pytest.mark.parametrize("gray", [True, False])
def test_the_package_SAYS_it_in_its_text(gray):
    import export_worker_cellpose as ewc

    text = ewc._doc("m", "s", 30.0, "cpsam", gray)
    assert f"trained_on_grayscale={gray}" in text
    assert ("trained on grayscale images" in text) is gray
    assert ("other two EMPTY" in text) is not gray


@pytest.mark.parametrize("gray", [True, False])
def test_the_rdf_of_the_package_CARRIES_it(monkeypatch, tmp_path, gray):
    import sys
    import types

    import export_worker_cellpose as ewc

    torch = types.ModuleType("torch")
    torch.__version__ = "2.7.1"
    monkeypatch.setitem(sys.modules, "torch", torch)
    np.save(tmp_path / "i.npy", G if gray else RGB)
    kwargs = ewc._wrapper_kwargs(
        {"train_images": [str(tmp_path / "i.npy")]}, "cpsam", 30.0
    )
    assert kwargs["trained_on_grayscale"] is gray
    rdf = ewc._build_rdf(
        "n", "d", None, "BSD-3-Clause", 30.0, None, wrapper_kwargs=kwargs
    )
    written = rdf["weights"]["pytorch_state_dict"]["architecture"]["kwargs"]
    assert written == kwargs


def test_the_export_builds_its_model_and_its_rdf_from_ONE_dict():
    from pathlib import Path

    source = Path(training.__file__).with_name("export_worker_cellpose.py").read_text()
    main = source[source.index("def main(") :]
    made = "wrapper_kwargs = _wrapper_kwargs(params, model_type, diam_mean)"
    for part in (made, "CellposeSAMWrapper(**wrapper_kwargs)"):
        assert main.count(part) == 1
    assert main.count("wrapper_kwargs=wrapper_kwargs,") == 1
