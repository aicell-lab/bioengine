"""A multi-channel TIFF must reach the trainer whole and the right way round.

Two gaps, found together:

* ``_load_image_from_source`` hands imageio a buffer with no file name, so Pillow
  reads it, and Pillow reads page 0 only. A 2-channel image came back as one
  channel, as an exception, or -- for the older copies the annotation tool wrote,
  which hold one page per image ROW -- silently as a different image.
* ``_to_hwc_or_hw`` recognised a leading channel axis only for 1 or 3 channels,
  so ``(2, H, W)`` was trained on as a 2-pixel-high image, on 2-pixel patches.

The files are written here in each of the layouts and read through the app's real
loader, so nothing below restates the predicate it is testing.
"""

from __future__ import annotations

import io
import os
import sys
import types

import numpy as np
import pytest
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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


async def _load(content, source="https://data.example/images/cell.tif?sig=x"):
    """The app's own ``_load_image_from_source`` over a canned response."""
    import entry

    inst = object.__new__(entry.EntryApp.func_or_class)

    async def _retry(method, url, **kwargs):
        return types.SimpleNamespace(
            status_code=200, content=content, raise_for_status=lambda: None
        )

    inst._http_retry = _retry
    return await inst._load_image_from_source(source)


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
