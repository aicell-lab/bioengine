"""A multi-channel TIFF must reach the trainer whole and the right way round.

Two gaps, found together:

* ``_load_image_from_source`` hands imageio a buffer with no file name, so Pillow
  reads it, and Pillow reads page 0 only. A 2-channel image came back as one
  channel, as an exception, or -- for the older copies the annotation tool wrote,
  which hold one page per image ROW -- silently as a different image.
* ``_to_hwc_or_hw`` recognised a leading channel axis only for 1 or 3 channels,
  so ``(2, H, W)`` was trained on as a 2-pixel-high image, on 2-pixel patches.

The files are written here in each of the layouts and read through the app's real
loader, so nothing below restates the predicate it is testing. The arms from
"through the callers" on drive every step BETWEEN the loader and the trainer too:
those steps take ``shape[:2]`` as the image size, so an array that is right only once
the trainer's normaliser has run still breaks them.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import types

import numpy as np
import pytest
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import trainers
import training

# Mutually distinct, and none a multiple of another, so that a wrong axis pick
# cannot come out the right shape by coincidence.
H, W = 70, 90
SID = "2026-01-02-030405-abcdef01"


def _image(channels, dtype=np.uint16):
    shape = (H, W) if channels is None else (H, W, channels)
    return np.random.default_rng(3).integers(0, np.iinfo(dtype).max, shape, dtype)


def _interleaved(arr):
    """One page, channels as samples: what the annotation tool should write."""
    buf = io.BytesIO()
    with tifffile.TiffWriter(buf, ome=True) as tw:
        tw.write(
            arr,
            photometric="minisblack",
            planarconfig="contig",
            compression="deflate",
            metadata={"axes": "YXC" if arr.shape[2] not in (3, 4) else "YXS"},
        )
    return buf.getvalue()


def _page_per_row(arr):
    """The annotation tool's older copies: no axes declared, one page per row."""
    buf = io.BytesIO()
    with tifffile.TiffWriter(buf, ome=True) as tw:
        tw.write(arr, photometric="minisblack", tile=(64, 64), compression="deflate")
    return buf.getvalue()


def _channel_planes(arr):
    """One page per channel: the usual layout of a microscope's own OME-TIFF."""
    buf = io.BytesIO()
    with tifffile.TiffWriter(buf, ome=True) as tw:
        tw.write(
            np.moveaxis(arr, 2, 0), photometric="minisblack", metadata={"axes": "CYX"}
        )
    return buf.getvalue()


class _App:
    """The entry with ONLY its transport replaced: ``files`` maps a URL to bytes.
    Every other method is the real one, bound to this object."""

    def __init__(self, files=None, spec=None):
        self._files = files or {}
        self._spec = spec

    def __getattr__(self, name):
        import entry

        attr = getattr(entry.EntryApp.func_or_class, name)
        return attr.__get__(self) if callable(attr) else attr

    def _reply(self, url):
        body = self._files[url.split("?")[0]]
        return types.SimpleNamespace(
            status_code=200,
            content=body,
            json=lambda: json.loads(body),
            raise_for_status=lambda: None,
        )

    async def _http_retry(self, method, url, **kwargs):
        return self._reply(url)

    @property
    def _http(self):
        async def get(url, **kwargs):
            return self._reply(url)

        return types.SimpleNamespace(get=get)

    def _runtime_for(self, model_type):
        return trainers.BuiltinTrainer(self._spec, None)


IMG = "https://data.example/images/cell.tif"
LBL = "https://data.example/labels/cell.geojson"


async def _load(content):
    """The app's own ``_load_image_from_source`` over a canned response."""
    return await _App({IMG: content})._load_image_from_source(IMG + "?sig=x")


def _polygon():
    """One 20 x 30 px square of label at x 40..60, y 15..45."""
    ring = [[40, 15], [60, 15], [60, 45], [40, 45], [40, 15]]
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {},
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                }
            ],
        }
    ).encode()


@pytest.mark.parametrize("channels", [2, 5])
@pytest.mark.parametrize("write", [_interleaved, _page_per_row, _channel_planes])
async def test_every_channel_reaches_the_trainer_the_right_way_round(write, channels):
    arr = _image(channels, np.uint8)
    out = training._to_hwc_or_hw(await _load(write(arr)))
    # uint8 is passed through unscaled, so the pixels can be compared exactly.
    assert out.shape == (H, W, channels)
    assert np.array_equal(out, arr)


def test_the_older_copies_really_are_one_page_per_row():
    """THE CONTROL: if tifffile ever stops writing that layout for this call, the
    ``_page_per_row`` arms above would pass without testing it."""
    with tifffile.TiffFile(io.BytesIO(_page_per_row(_image(2)))) as tf:
        assert len(tf.pages) == H and tf.pages[0].shape == (W, 2)


async def test_uint16_rgb_keeps_its_16_bits():
    arr = _image(3)
    buf = io.BytesIO()
    tifffile.imwrite(buf, arr, photometric="rgb")
    out = await _load(buf.getvalue())
    assert out.dtype == np.uint16 and np.array_equal(out, arr)


async def test_a_plain_stack_still_reads_as_its_first_page():
    """Unchanged on purpose: slices are not channels."""
    stack = np.random.default_rng(4).integers(0, 255, (20, H, W), np.uint8)
    for kwargs in ({}, {"imagej": True, "metadata": {"axes": "ZYX"}}):
        buf = io.BytesIO()
        tifffile.imwrite(buf, stack, **kwargs)
        assert np.array_equal(await _load(buf.getvalue()), stack[0]), kwargs


async def test_a_plain_2d_tiff_is_unchanged():
    arr = _image(None)
    buf = io.BytesIO()
    tifffile.imwrite(buf, arr)
    assert np.array_equal(await _load(buf.getvalue()), arr)


async def test_a_file_tifffile_cannot_decode_still_goes_to_imageio():
    """A PNG served under a .tif name reads today, and must keep reading."""
    from PIL import Image

    arr = _image(3, np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    assert np.array_equal(await _load(buf.getvalue()), arr)


@pytest.mark.parametrize(
    "given,expected",
    [
        ((2, H, W), (H, W, 2)),
        ((3, H, W), (H, W, 3)),
        ((4, H, W), (H, W, 4)),
        ((5, H, W), (H, W, 5)),
        ((H, W, 2), (H, W, 2)),
        ((H, W, 3), (H, W, 3)),
        ((H, W, 5), (H, W, 5)),
        # One channel is squeezed to 2-D from either end.
        ((1, H, W), (H, W)),
        ((H, W, 1), (H, W)),
        ((H, W), (H, W)),
    ],
)
def test_the_channel_axis_ends_up_last(given, expected):
    arr = np.random.default_rng(5).integers(0, 255, given, np.uint8)
    out = training._to_hwc_or_hw(arr)
    assert out.shape == expected
    if arr.ndim == 3 and given[0] < min(given[1:]):
        arr = np.moveaxis(arr, 0, 2)
    assert np.array_equal(out, arr.reshape(expected))


def test_a_channel_first_image_does_not_clamp_the_patch_to_its_channels(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("HOME", str(tmp_path))
    label = np.zeros((H, W), np.uint16)
    label[10:30, 10:30] = 1
    image = np.moveaxis(_image(2, np.uint8), 2, 0)
    out = training.materialize_pairs(SID, [(image, label)], None, 0.2, (64, 64))
    assert out["patch_shape"] == (64, 64)
    written = tifffile.imread(out["train_images"][0])
    assert np.array_equal(written, np.moveaxis(image, 0, 2))


# ── through the callers ──────────────────────────────────────────────────────

LAYOUTS = [_interleaved, _page_per_row, _channel_planes]


def _imagej_planes(arr):
    buf = io.BytesIO()
    tifffile.imwrite(buf, np.moveaxis(arr, 2, 0), imagej=True, metadata={"axes": "CYX"})
    return buf.getvalue()


async def _prepare(monkeypatch, tmp_path, content, spec, images=1):
    monkeypatch.setenv("HOME", str(tmp_path))
    app = _App({IMG: content, LBL: _polygon()}, spec)
    params = {"val_fraction": 0.2, "patch_shape": (64, 64), "model_type": "m"}
    return await app._prepare_training_data(
        SID, [IMG] * images, [LBL] * images, [IMG], [LBL], params
    )


@pytest.mark.parametrize("channels", [2, 5])
@pytest.mark.parametrize("write", LAYOUTS + [_imagej_planes])
async def test_a_polygon_label_lands_on_the_image_when_training_on_every_channel(
    monkeypatch, tmp_path, write, channels
):
    arr = _image(channels, np.uint8)
    out = await _prepare(monkeypatch, tmp_path, write(arr), trainers.CELLPOSE)
    assert np.array_equal(tifffile.imread(out["train_images"][0]), arr)
    label = tifffile.imread(out["train_labels"][0])
    assert label.shape == (H, W)
    assert label[30, 50] > 0 and label[5, 5] == 0
    assert out["patch_shape"] == (64, 64)
    assert "channels_message" not in out


@pytest.mark.parametrize("write", LAYOUTS)
async def test_the_validation_split_sizes_its_label_to_the_image(write):
    arr = _image(2, np.uint8)
    app = _App({IMG: write(arr), LBL: _polygon()})
    images, labels = await app._resolve_val_split([IMG], [LBL])
    assert np.array_equal(images[0], arr)
    assert labels[0].shape == (H, W) and labels[0][30, 50] > 0


@pytest.mark.parametrize("clahe", [False, True])
@pytest.mark.parametrize("write", LAYOUTS)
async def test_the_dataset_check_accepts_the_image_with_a_mask_label(write, clahe):
    mask = np.zeros((H, W), np.uint16)
    mask[10:30, 10:30] = 1
    app = _App({IMG: write(_image(2))})
    saved = []

    async def _save(arr):
        saved.append(arr)
        return "temp/x.npy"

    app._save_npy_to_temp = _save
    out = await app.preflight_training_dataset(
        train_images=[IMG],
        train_labels=[mask],
        val_images=None,
        val_labels=None,
        enable_clahe=clahe,
        stage=True,
    )
    assert out["pairs"][0]["ok"], out["pairs"][0]
    assert saved[0].shape == ((H, W) if clahe else (H, W, 2))


@pytest.mark.parametrize("write", LAYOUTS)
async def test_inference_gets_the_whole_image(write):
    import runtime
    import runtime_cellpose

    arr = _image(2, np.uint8)
    loaded = await _load(write(arr))
    cellpose = runtime_cellpose.CellposeRuntime.func_or_class._to_hwc3(loaded)
    assert cellpose.shape == (H, W, 3)
    assert np.array_equal(cellpose[..., :2], arr)
    sam = runtime.RuntimeApp.func_or_class._to_image_format(loaded)
    assert np.array_equal(sam, np.stack([arr[..., 0]] * 3, axis=-1))


# ── labels: pages are masks, not channels ────────────────────────────────────


LABEL_TIF = "https://data.example/labels/cell.tif"


def _mask_pages(pages):
    """``pages`` different instance masks, e.g. cells and nuclei: 6 objects on the
    first page, each later page holding smaller ones."""
    out = np.zeros((pages, H, W), np.uint16)
    for page in range(pages):
        for k in range(6):
            y, x = 5 + 30 * (k // 3), 5 + 28 * (k % 3)
            out[page, y : y + 20 - 2 * page, x : x + 20 - 2 * page] = k + 1
    return out


@pytest.mark.parametrize("kind", [{"ome": True}, {"imagej": True}])
@pytest.mark.parametrize("pages", [2, 3, 4])
async def test_a_label_with_several_mask_pages_trains_on_the_first(
    monkeypatch, tmp_path, kind, pages
):
    masks = _mask_pages(pages)
    buf = io.BytesIO()
    tifffile.imwrite(buf, masks, metadata={"axes": "CYX"}, **kind)
    image = _image(2, np.uint8)
    files = {IMG: _interleaved(image), LABEL_TIF: buf.getvalue()}
    app = _App(files, trainers.CELLPOSE)

    label = await app._resolve_label_array(LABEL_TIF, (H, W))
    assert np.array_equal(training.coerce_label_array(label), masks[0])

    monkeypatch.setenv("HOME", str(tmp_path))
    params = {"val_fraction": 0.2, "patch_shape": (64, 64), "model_type": "m"}
    out = await app._prepare_training_data(
        SID, [IMG], [LABEL_TIF], [IMG], [LABEL_TIF], params
    )
    assert np.array_equal(tifffile.imread(out["train_labels"][0]), masks[0])
    # The image beside it still arrives with both of its channels.
    assert np.array_equal(tifffile.imread(out["train_images"][0]), image)

    checked = await app.preflight_training_dataset(
        train_images=[IMG],
        train_labels=[LABEL_TIF],
        val_images=None,
        val_labels=None,
        enable_clahe=False,
        stage=False,
    )
    pair = checked["pairs"][0]
    assert pair["ok"] and pair["n_instances"] == 6, pair


# ── what micro-SAM gets ──────────────────────────────────────────────────────


@pytest.mark.parametrize("spec", [trainers.MICROSAM, trainers.MICROSAM_INTERACTIVE])
@pytest.mark.parametrize("channels", [2, 4, 5])
async def test_microsam_trains_on_the_first_channel_and_SAYS_SO(
    monkeypatch, tmp_path, channels, spec
):
    arr = _image(channels, np.uint8)
    out = await _prepare(monkeypatch, tmp_path, _interleaved(arr), spec)
    written = tifffile.imread(out["train_images"][0])
    assert np.array_equal(written, arr[..., 0])
    # One training and one validation image.
    assert out["channels_message"].startswith("2 image(s)")
    assert f"{channels - 1} other channel(s)" in out["channels_message"]


async def test_microsam_keeps_three_channels_and_says_nothing(monkeypatch, tmp_path):
    arr = _image(3, np.uint8)
    out = await _prepare(monkeypatch, tmp_path, _interleaved(arr), trainers.MICROSAM)
    assert np.array_equal(tifffile.imread(out["train_images"][0]), arr)
    assert "channels_message" not in out


@pytest.mark.parametrize("channels", [2, 4, 5])
def test_microsam_inference_picks_the_same_channel_as_training(channels):
    import runtime

    to_format = runtime.RuntimeApp.func_or_class._to_image_format
    arr = _image(channels)
    first = to_format(arr[..., 0])
    assert np.array_equal(to_format(arr), first)
    assert np.array_equal(to_format(np.moveaxis(arr, 2, 0)), first)


def test_microsam_inference_leaves_rgb_and_grey_alone():
    import runtime

    to_format = runtime.RuntimeApp.func_or_class._to_image_format
    rgb, grey = _image(3, np.uint8), _image(None, np.uint8)
    assert np.array_equal(to_format(rgb), rgb)
    assert np.array_equal(to_format(np.moveaxis(rgb, 2, 0)), rgb)
    assert np.array_equal(to_format(grey), np.stack([grey] * 3, axis=-1))


async def test_the_message_reaches_the_record_the_user_polls(monkeypatch, tmp_path):
    """Through the real ``_run_training`` and ``get_status``; the run itself is cut
    short right after its data was prepared."""
    monkeypatch.setenv("HOME", str(tmp_path))
    app = _App()

    async def _prepared(*args):
        return {
            "channels_message": "2 image(s) ...",
            "patch_shape": (64, 64),
            "val_reused_train": True,
            "n_train": 3,
        }

    app._prepare_training_data = _prepared
    app._training_sem = asyncio.Semaphore(1)
    app._training_tasks = {}
    training.write_status(SID, status="PREPARING", model_type="vit_t_lm")
    await app._run_training(SID, "vit_t_lm", [], [], None, None, {})
    status = training.get_status(SID)
    assert status["channels_message"] == "2 image(s) ..."
    assert status["val_reused_train"]
    assert status["quality_note"].startswith("All 3 images are used for training")


# ── the bound between channels and slices ────────────────────────────────────


@pytest.mark.parametrize("pages,read_as_channels", [(8, True), (9, False), (20, False)])
async def test_an_unlabelled_ome_stack_is_channels_only_up_to_the_bound(
    pages, read_as_channels
):
    """tifffile labels an unlabelled OME stack ``CYX``, so up to 8 pages cannot be
    told from channels: a known limit, pinned here on both sides."""
    stack = np.random.default_rng(6).integers(0, 255, (pages, H, W), np.uint8)
    buf = io.BytesIO()
    tifffile.imwrite(buf, stack, ome=True)
    with tifffile.TiffFile(io.BytesIO(buf.getvalue())) as tf:
        assert tf.series[0].axes == "CYX"
    expected = np.moveaxis(stack, 0, 2) if read_as_channels else stack[0]
    assert np.array_equal(await _load(buf.getvalue()), expected)


async def test_a_deep_stack_of_smaller_pages_is_not_taken_for_an_older_copy():
    """More pages than pixels per side: neither end is a channel axis."""
    stack = np.random.default_rng(7).integers(0, 255, (60, 40, 50), np.uint8)
    buf = io.BytesIO()
    tifffile.imwrite(buf, stack, ome=True)
    assert np.array_equal(await _load(buf.getvalue()), stack[0])


# ── contrast equalisation ────────────────────────────────────────────────────


def test_clahe_of_two_channels_is_that_of_the_first():
    import entry

    arr = _image(2)
    assert np.array_equal(entry._apply_clahe(arr), entry._apply_clahe(arr[..., 0]))


def test_clahe_of_16_bit_rgb_does_not_wrap_round():
    """The luminance used to be cast straight to uint8, i.e. taken modulo 256. The
    same ramp in 16 bits must come out like its single-channel self."""
    import entry

    ramp = np.linspace(0, 60000, H * W).reshape(H, W).astype(np.uint16)
    out = entry._apply_clahe(np.stack([ramp] * 3, axis=-1)).astype(int)
    grey = entry._apply_clahe(ramp).astype(int)
    assert np.abs(out - grey).max() <= 1
