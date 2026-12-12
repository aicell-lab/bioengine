"""In-bundle tests for Cell Tracker's input checks and job storage (no network)."""

import asyncio
import io

import numpy as np
import pytest
import tifffile

import core
import store

# --------------------------------------------------------------------------- inputs


def _tif(arr, **kw) -> bytes:
    b = io.BytesIO()
    tifffile.imwrite(b, arr, **kw)
    return b.getvalue()


def test_imagej_z_stack_is_refused_with_its_name():
    data = _tif(
        np.zeros((12, 32, 32), np.uint16), imagej=True, metadata={"axes": "ZYX"}
    )
    with pytest.raises(
        core.InputError, match=r"stack\.tif is a 3D z-stack \(12 slices"
    ):
        core.decode_frames("stack.tif", data)


def test_imagej_channels_are_refused():
    data = _tif(np.zeros((2, 32, 32), np.uint16), imagej=True, metadata={"axes": "CYX"})
    with pytest.raises(core.InputError, match=r"2 channels"):
        core.decode_frames("two.tif", data)


def test_imagej_time_lapse_is_read_as_time():
    arr = np.arange(5 * 16 * 16, dtype=np.uint16).reshape(5, 16, 16)
    out = core.decode_frames("t.tif", _tif(arr, imagej=True, metadata={"axes": "TYX"}))
    assert out.shape == (5, 16, 16) and np.array_equal(out, arr)


def test_plain_3d_tiff_is_read_as_time():
    arr = np.ones((6, 16, 16), np.uint16)
    assert core.decode_frames("plain.tif", _tif(arr)).shape == (6, 16, 16)


def test_ome_zct_with_single_z_and_c_is_a_time_lapse():
    arr = np.ones((3, 1, 1, 16, 16), np.uint16)
    data = _tif(arr, ome=True, metadata={"axes": "TZCYX"})
    assert core.decode_frames("ome.tif", data).shape == (3, 16, 16)


def test_ome_with_z_and_t_is_refused():
    arr = np.ones((3, 2, 16, 16), np.uint16)
    data = _tif(arr, ome=True, metadata={"axes": "TZYX"})
    with pytest.raises(core.InputError, match=r"axes TZYX"):
        core.decode_frames("zt.tif", data)


def test_single_2d_tiff_is_one_frame():
    assert core.decode_frames("f.tif", _tif(np.ones((16, 20), np.uint8))).shape == (
        16,
        20,
    )


def test_not_an_image_names_the_file_without_a_traceback():
    with pytest.raises(core.InputError) as e:
        core.decode_frames("t000.tif", b"this is not an image at all")
    assert str(e.value) == "t000.tif is not a TIFF, PNG or NPY image."


def test_truncated_tiff_names_the_file():
    data = _tif(np.ones((64, 64), np.uint16))[:40]
    with pytest.raises(core.InputError, match=r"^t001\.tif is not a readable TIFF"):
        core.decode_frames("t001.tif", data)


def test_empty_file_is_refused():
    with pytest.raises(core.InputError, match="empty"):
        core.decode_frames("e.png", b"")


def test_rgb_png_becomes_gray():
    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(np.full((10, 12, 3), 90, np.uint8)).save(b, format="PNG")
    out = core.decode_frames("c.png", b.getvalue())
    assert out.shape == (10, 12) and float(out.mean()) == pytest.approx(90)


def test_npy_stack_and_frame():
    for arr in (np.ones((3, 8, 8), np.float32), np.ones((8, 8), np.uint16)):
        b = io.BytesIO()
        np.save(b, arr)
        assert core.decode_frames("a.npy", b.getvalue()).shape == arr.shape


def test_user_error_keeps_only_the_last_error_line():
    e = RuntimeError(
        "Traceback (most recent call last):\n  File x\nPIL.UnidentifiedImageError: cannot identify image file"
    )
    assert (
        core.user_error(e) == "PIL.UnidentifiedImageError: cannot identify image file"
    )
    assert core.user_error(ValueError("plain message")) == "plain message"


def test_stats_carry_durations_in_frames():
    tracks = [{"NUMBER_SPOTS": 30, "TRACK_DURATION": 9, "NUMBER_SPLITS": 1}]
    st = core.dataset_stats([], tracks, 10, [])
    assert st["track_durations_frames"] == [10] and st["track_lengths_spots"] == [30]


# --------------------------------------------------------------------------- storage


class MemBackend:
    def __init__(self):
        self.files = {}

    async def put(self, path, data):
        self.files[path] = bytes(data)

    async def get(self, path):
        return self.files.get(path)

    async def list(self, path):
        p = path.rstrip("/") + "/"
        return sorted(
            {k[len(p) :].split("/")[0] for k in self.files if k.startswith(p)}
        )

    async def remove(self, path):
        for k in [
            k for k in self.files if k == path or k.startswith(path.rstrip("/") + "/")
        ]:
            del self.files[k]


def run(coro):
    return asyncio.run(coro)


def test_inputs_and_results_round_trip_in_chunks(monkeypatch):
    monkeypatch.setattr(store, "CHUNK_BYTES", 3 * 16 * 16 * 2)  # 3 frames per chunk
    b = MemBackend()
    s = store.JobStore(b)
    oh = store.owner_hash("alice")
    imgs = [np.full((16, 16), i, np.uint16) for i in range(7)]
    masks = [np.full((16, 16), i + 1, np.uint16) for i in range(7)]
    assert run(s.put_inputs(oh, "job-1", imgs)) == 3
    run(
        s.put_results(
            oh, "job-1", masks, masks, {"cells": [{"a": 1}], "res_track": "1 0 6 0"}
        )
    )
    back = run(s.get_inputs(oh, "job-1"))
    r = run(s.get_results(oh, "job-1"))
    assert [int(x[0, 0]) for x in back] == list(range(7))
    assert [int(x[0, 0]) for x in r["masks"]] == list(range(1, 8))
    assert r["tables"]["res_track"] == "1 0 6 0"


def test_another_users_job_is_invisible():
    b = MemBackend()
    s = store.JobStore(b)
    a, z = store.owner_hash("alice"), store.owner_hash("zoe")
    run(s.put_meta(a, {"job_id": "job-a", "state": "completed"}))
    assert run(s.get_meta(z, "job-a")) is None
    assert run(s.list_metas(z)) == []
    assert [m["job_id"] for m in run(s.list_metas(a))] == ["job-a"]


def test_prune_keeps_newest_by_completion_and_never_unfinished():
    b = MemBackend()
    s = store.JobStore(b)
    oh = store.owner_hash("alice")
    now = 1_000_000.0
    # submitted order 1..4, completed in reverse; job-5 still running
    for i, done_at in ((1, now - 10), (2, now - 20), (3, now - 30), (4, now - 40)):
        run(
            s.put_meta(
                oh,
                {
                    "job_id": f"job-{i}",
                    "state": "completed",
                    "submitted_at": now - 100 + i,
                    "completed_at": done_at,
                },
            )
        )
    run(
        s.put_meta(
            oh, {"job_id": "job-5", "state": "running", "submitted_at": now - 99}
        )
    )
    dropped = run(s.prune(oh, keep=2, max_age_s=10_000, now=now))
    assert dropped == ["job-3", "job-4"]  # the two that finished EARLIEST
    left = sorted(m["job_id"] for m in run(s.list_metas(oh)))
    assert left == ["job-1", "job-2", "job-5"]


def test_prune_by_age():
    b = MemBackend()
    s = store.JobStore(b)
    oh = store.owner_hash("bob")
    run(s.put_meta(oh, {"job_id": "old", "state": "failed", "completed_at": 0.0}))
    run(s.put_meta(oh, {"job_id": "new", "state": "completed", "completed_at": 99.0}))
    assert run(s.prune(oh, keep=10, max_age_s=50, now=100.0)) == ["old"]


def test_pending_marks():
    b = MemBackend()
    s = store.JobStore(b)
    run(s.mark_pending("h1", "job-x"))
    assert [p["job_id"] for p in run(s.list_pending())] == ["job-x"]
    run(s.clear_pending("job-x"))
    assert run(s.list_pending()) == []
