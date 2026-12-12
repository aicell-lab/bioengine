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
    Image.fromarray(np.full((20, 24, 3), 90, np.uint8)).save(b, format="PNG")
    out = core.decode_frames("c.png", b.getvalue())
    assert out.shape == (20, 24) and float(out.mean()) == pytest.approx(90)


def test_npy_stack_and_frame():
    for arr in (np.ones((3, 32, 32), np.float32), np.ones((32, 32), np.uint16)):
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
    assert run(s.put_inputs(oh, "job-000000000001", imgs)) == 3
    run(
        s.put_results(
            oh,
            "job-000000000001",
            masks,
            masks,
            {"cells": [{"a": 1}], "res_track": "1 0 6 0"},
        )
    )
    back = run(s.get_inputs(oh, "job-000000000001"))
    r = run(s.get_results(oh, "job-000000000001"))
    assert [int(x[0, 0]) for x in back] == list(range(7))
    assert [int(x[0, 0]) for x in r["masks"]] == list(range(1, 8))
    assert r["tables"]["res_track"] == "1 0 6 0"


def test_another_users_job_is_invisible():
    b = MemBackend()
    s = store.JobStore(b)
    a, z = store.owner_hash("alice"), store.owner_hash("zoe")
    run(s.put_meta(a, {"job_id": "job-00000000000a", "state": "completed"}))
    assert run(s.get_meta(z, "job-00000000000a")) is None
    assert run(s.list_metas(z)) == []
    assert [m["job_id"] for m in run(s.list_metas(a))] == ["job-00000000000a"]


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
                    "job_id": f"job-{i:012d}",
                    "state": "completed",
                    "submitted_at": now - 100 + i,
                    "completed_at": done_at,
                },
            )
        )
    run(
        s.put_meta(
            oh,
            {
                "job_id": "job-000000000005",
                "state": "running",
                "submitted_at": now - 99,
            },
        )
    )
    dropped = run(s.prune(oh, keep=2, max_age_s=10_000, now=now))
    assert dropped == [
        "job-000000000003",
        "job-000000000004",
    ]  # the two that finished EARLIEST
    left = sorted(m["job_id"] for m in run(s.list_metas(oh)))
    assert left == ["job-000000000001", "job-000000000002", "job-000000000005"]


def test_prune_by_age():
    b = MemBackend()
    s = store.JobStore(b)
    oh = store.owner_hash("bob")
    run(
        s.put_meta(
            oh, {"job_id": "job-0000000000aa", "state": "failed", "completed_at": 0.0}
        )
    )
    run(
        s.put_meta(
            oh,
            {"job_id": "job-0000000000bb", "state": "completed", "completed_at": 99.0},
        )
    )
    assert run(s.prune(oh, keep=10, max_age_s=50, now=100.0)) == ["job-0000000000aa"]


def test_pending_marks():
    b = MemBackend()
    s = store.JobStore(b)
    run(s.mark_pending(store.owner_hash("u"), "job-0000000000ff"))
    assert [p["job_id"] for p in run(s.list_pending())] == ["job-0000000000ff"]
    run(s.clear_pending("job-0000000000ff"))
    assert run(s.list_pending()) == []


# ------------------------------------------------- channel-last and tiny frames
def test_channel_last_tiff_without_metadata_is_refused():
    raw = io.BytesIO()
    tifffile.imwrite(raw, np.zeros((64, 64, 2), np.uint16), metadata=None)
    with pytest.raises(core.InputError, match="2 channels"):
        core.decode_frames("yxc.tif", raw.getvalue())


def test_channel_last_npy_is_refused():
    b = io.BytesIO()
    np.save(b, np.zeros((64, 64, 2), np.uint16))
    with pytest.raises(core.InputError, match="2 channels"):
        core.decode_frames("yxc.npy", b.getvalue())


def test_tiny_frames_are_refused():
    b = io.BytesIO()
    np.save(b, np.zeros((5, 64, 8), np.uint16))
    with pytest.raises(core.InputError, match="too small"):
        core.decode_frames("thin.npy", b.getvalue())


# ----------------------------------- ids cannot reach another user; error text
class NormBackend(MemBackend):
    """Normalises keys like the storage service does (posixpath.normpath), so
    "jobs/<mine>/../<theirs>/job-x" really reaches the other user's folder."""

    @staticmethod
    def _n(path):
        import posixpath

        return posixpath.normpath(path)

    async def put(self, path, data):
        await super().put(self._n(path), data)

    async def get(self, path):
        return await super().get(self._n(path))

    async def list(self, path):
        return await super().list(self._n(path))

    async def remove(self, path):
        await super().remove(self._n(path))


@pytest.fixture()
def ct_module(monkeypatch):
    """cell_tracker imported against a stub bioengine: the decorators only mark."""
    import importlib
    import sys
    import types

    stub = types.ModuleType("bioengine")
    ident = lambda *a, **k: (a[0] if a and callable(a[0]) and not k else (lambda f: f))
    stub.app = ident
    stub.method = ident
    stub.async_init = lambda f: f
    stub.smoke_test = lambda f: f
    monkeypatch.setitem(sys.modules, "bioengine", stub)
    sys.modules.pop("cell_tracker", None)
    mod = importlib.import_module("cell_tracker")
    yield mod
    sys.modules.pop("cell_tracker", None)


def _ctx(uid):
    return {"user": {"id": uid, "is_anonymous": False}}


def _victim(ct_module):
    """User A's finished job, stored the way _run stores it."""
    t = ct_module.CellTracker.__new__(ct_module.CellTracker)
    t.__init__()
    t._store = store.JobStore(NormBackend(), root="r")
    ha, jid = store.owner_hash("user-a"), "job-aaaaaaaaaaaa"
    meta = {
        "job_id": jid,
        "owner_hash": ha,
        "state": "completed",
        "dataset": "A's private dataset",
        "display": [0, 1],
        "n_frames": 1,
        "model_id": "some-model",
        "params": {"tracker": "lap"},
        "frame_names": ["t000.tif"],
        "stats": {},
        "submitted_at": 1.0,
        "completed_at": 2.0,
    }
    img = [np.ones((32, 32), np.uint16)]
    tables = {k: [] for k in ("cells", "tracks", "segments", "ctc_tracks")}
    tables["res_track"] = ""  # the text of res_track.txt
    run(t._store.put_meta(ha, meta))
    run(t._store.put_inputs(ha, jid, img))
    run(t._store.put_results(ha, jid, img, img, tables))
    return t, ha, jid


TRAVERSALS = [
    "../{ha}/job-aaaaaaaaaaaa",
    "job-aaaaaaaaaaaa/../../{ha}/job-aaaaaaaaaaaa",
    "/../{ha}/job-aaaaaaaaaaaa",
]


@pytest.mark.parametrize("pattern", TRAVERSALS)
@pytest.mark.parametrize(
    "call",
    [
        lambda t, j, c: t.get_job(job_id=j, context=c),
        lambda t, j, c: t.cancel_job(job_id=j, context=c),
        lambda t, j, c: t.get_cells(job_id=j, context=c),
        lambda t, j, c: t.get_frame(job_id=j, frame=0, context=c),
        lambda t, j, c: t.get_results_zip(job_id=j, context=c),
    ],
    ids=["get_job", "cancel_job", "get_cells", "get_frame", "get_results_zip"],
)
def test_a_path_in_job_id_never_reaches_another_users_job(ct_module, pattern, call):
    t, ha, jid = _victim(ct_module)
    with pytest.raises(KeyError):
        run(call(t, pattern.format(ha=ha), _ctx("user-b")))
    assert run(t._store.get_meta(ha, jid))["state"] == "completed"  # nothing written


def test_the_owner_still_reads_the_job(ct_module):
    t, ha, jid = _victim(ct_module)
    assert run(t.get_job(job_id=jid, context=_ctx("user-a")))["state"] == "completed"
    # the stored job is complete enough that every reader works for its owner, so
    # a refusal of user B in the test above is about access, not a broken fixture
    run(t.get_cells(job_id=jid, context=_ctx("user-a")))
    run(t.get_frame(job_id=jid, frame=0, context=_ctx("user-a")))
    run(t.get_results_zip(job_id=jid, context=_ctx("user-a")))
    with pytest.raises(KeyError):
        run(t.get_job(job_id=jid, context=_ctx("user-b")))


def test_store_refuses_a_path_in_ids():
    s = store.JobStore(NormBackend(), root="r")
    with pytest.raises(KeyError):
        run(s.get_meta(store.owner_hash("b"), "../x/job-aaaaaaaaaaaa"))
    with pytest.raises(ValueError):
        run(s.get_meta("../" + store.owner_hash("a"), "job-aaaaaaaaaaaa"))


def test_unexpected_errors_reach_the_caller_as_an_id_only(ct_module):
    @ct_module._user_errors
    async def boom():
        raise ZeroDivisionError("secret internals")

    with pytest.raises(RuntimeError) as e:
        run(boom())
    assert "Internal error (id " in str(e.value)
    assert "secret" not in str(e.value) and "Traceback" not in str(e.value)


def test_user_errors_keep_their_one_line(ct_module):
    @ct_module._user_errors
    async def bad():
        raise KeyError("Unknown job_id 'x'.")

    with pytest.raises(KeyError) as e:
        run(bad())
    assert e.value.args[0] == "Unknown job_id 'x'."


def test_inconsistent_chunk_totals_are_a_clear_error(ct_module):
    t = ct_module.CellTracker()
    c = _ctx("user-a")
    d = run(t.create_dataset(name="x", context=c))["dataset_id"]
    run(
        t.add_file_chunk(
            dataset_id=d, name="s.tif", index=0, total=3, data=b"ab", context=c
        )
    )
    with pytest.raises(ValueError, match="earlier chunks said 3"):
        run(
            t.add_file_chunk(
                dataset_id=d, name="s.tif", index=1, total=2, data=b"cd", context=c
            )
        )


def test_uploads_of_all_users_together_are_capped(ct_module, monkeypatch):
    monkeypatch.setattr(ct_module, "ARRAY_BUDGET", 10)
    t = ct_module.CellTracker()
    for u in ("user-a", "user-b"):
        d = run(t.create_dataset(name="x", context=_ctx(u)))["dataset_id"]
        if u == "user-a":
            run(
                t.add_file_chunk(
                    dataset_id=d,
                    name="s",
                    index=0,
                    total=2,
                    data=b"x" * 8,
                    context=_ctx(u),
                )
            )
    with pytest.raises(ValueError, match="holding too much data"):
        run(
            t.add_file_chunk(
                dataset_id=d,
                name="s",
                index=0,
                total=2,
                data=b"x" * 8,
                context=_ctx("user-b"),
            )
        )


class SlowThreadBackend(MemBackend):
    """Writes inside a worker thread after a delay, as the real storage client does,
    so a write can still land after the coroutine that started it was cancelled.
    The first write is slow and later ones fast: the heartbeat's write outlives the
    final one unless the final one waits for it."""

    def __init__(self):
        super().__init__()
        self.delays = [1.0]

    async def put(self, path, data):
        import time as _t

        delay = self.delays.pop(0) if self.delays else 0.05

        def slow():
            _t.sleep(delay)
            self.files[path] = bytes(data)

        await asyncio.to_thread(slow)


def test_a_heartbeat_write_never_lands_after_the_final_record(ct_module):
    t = ct_module.CellTracker()
    t._store = store.JobStore(SlowThreadBackend(), root="r")
    oh, jid = store.owner_hash("user-a"), "job-0000000000cc"
    j = {"job_id": jid, "owner_hash": oh, "state": "running"}

    async def scenario():
        stop = asyncio.Event()
        hb = asyncio.create_task(t._heartbeat(j, stop))
        await asyncio.sleep(0.05)  # the heartbeat's write is now in its thread
        j["state"] = "completed"
        stop.set()
        await hb
        await t._save_meta(j)
        await asyncio.sleep(1.5)  # anything still in flight lands now

    run(scenario())
    assert run(t._store.get_meta(oh, jid))["state"] == "completed"


# ------------------------------------------------ memory: size before decoding
def _zlib_tiff_declaring(t, y, x) -> bytes:
    """A few MB on the wire that declares t*y*x uint16 pixels as ONE series. The
    pages come from a generator, so the test never holds the decoded size itself."""
    b = io.BytesIO()
    page = np.zeros((y, x), np.uint16)
    tifffile.imwrite(
        b,
        (page for _ in range(t)),
        shape=(t, y, x),
        dtype="uint16",
        compression="zlib",
        metadata={"axes": "TYX"},
    )
    return b.getvalue()


def test_a_small_compressed_tiff_is_refused_before_it_is_decoded():
    import tracemalloc

    data = _zlib_tiff_declaring(100, 2048, 2048)  # 800 MiB once decoded
    assert len(data) < 8 * 2**20
    tracemalloc.start()
    try:
        with pytest.raises(core.TooLarge, match="decodes to 800 MB"):
            core.decode_frames("big.tif", data, max_bytes=300 * 2**20)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 64 * 2**20  # nothing near 800 MiB was allocated


def test_an_npy_header_declaring_gigabytes_is_refused_before_loading():
    import struct

    header = "{'descr': '<u2', 'fortran_order': False, 'shape': (100, 2048, 2048), }"
    header += " " * (63 - (10 + len(header)) % 64) + "\n"
    data = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode()
    with pytest.raises(core.TooLarge):
        core.decode_frames("big.npy", data, max_bytes=300 * 2**20)


def test_the_upload_path_passes_the_room_left_to_the_decoder(ct_module):
    t = ct_module.CellTracker()
    c = _ctx("user-a")
    d = run(t.create_dataset(name="x", context=c))["dataset_id"]
    data = _zlib_tiff_declaring(100, 2048, 2048)
    with pytest.raises(core.TooLarge):
        run(
            t.add_frames(
                dataset_id=d, files=[{"name": "big.tif", "data": data}], context=c
            )
        )
    assert t._mem_total() == 0


def _start(t, uid, frames, monkeypatch):
    import core as _core

    async def no_run(job_id, save_inputs):  # the budget, not the pipeline, is tested
        return None

    monkeypatch.setattr(t, "_run", no_run)
    c = _ctx(uid)
    d = run(t.create_dataset(name="x", context=c))["dataset_id"]
    run(
        t.add_frames(
            dataset_id=d,
            files=[
                {"name": f"t{i:03d}.npy", "data": _npy_bytes(f)}
                for i, f in enumerate(frames)
            ],
            context=c,
        )
    )
    return run(
        t.start_tracking(
            dataset_id=d,
            model_id=list(_core.MODEL_SPECS)[0],
            tracker="lap",
            max_link_distance=25.0,
            max_frame_gap=2,
            allow_splitting=True,
            context=c,
        )
    )


def _npy_bytes(arr):
    b = io.BytesIO()
    np.save(b, arr)
    return b.getvalue()


def test_a_job_reserves_images_plus_two_label_stacks(ct_module, monkeypatch):
    t = ct_module.CellTracker()
    frames = [np.zeros((64, 64), np.uint16)] * 4
    jid = _start(t, "user-a", frames, monkeypatch)["job_id"]
    assert t._jobs[jid]["mem_bytes"] == 4 * 64 * 64 * 2 * 3
    assert (
        t._mem_total() == 4 * 64 * 64 * 2 * 3
    )  # the upload's bytes moved into the job


def test_a_job_larger_than_one_run_may_use_is_refused(ct_module, monkeypatch):
    monkeypatch.setattr(ct_module, "MAX_JOB_BYTES", 10_000)
    t = ct_module.CellTracker()
    with pytest.raises(ValueError, match="one run may use"):
        _start(t, "user-a", [np.zeros((64, 64), np.uint16)] * 4, monkeypatch)


def test_active_jobs_fill_the_budget_and_the_next_one_waits(ct_module, monkeypatch):
    one = 4 * 64 * 64 * 2 * 3
    monkeypatch.setattr(ct_module, "ARRAY_BUDGET", int(one * 1.5))
    t = ct_module.CellTracker()
    _start(t, "user-a", [np.zeros((64, 64), np.uint16)] * 4, monkeypatch)
    with pytest.raises(RuntimeError, match="holding too much data"):
        _start(t, "user-b", [np.zeros((64, 64), np.uint16)] * 4, monkeypatch)


def test_cached_finished_jobs_are_dropped_to_make_room(ct_module, monkeypatch):
    one = 4 * 64 * 64 * 2 * 3
    monkeypatch.setattr(ct_module, "ARRAY_BUDGET", int(one * 1.5))
    t = ct_module.CellTracker()
    jid = _start(t, "user-a", [np.zeros((64, 64), np.uint16)] * 4, monkeypatch)[
        "job_id"
    ]
    t._jobs[jid].update(state="completed", _stored=True)  # finished, in storage
    _start(t, "user-b", [np.zeros((64, 64), np.uint16)] * 4, monkeypatch)
    assert jid not in t._jobs


# ------------------------------- job and dataset ids: one test per check layer
class FakeStore:
    """Answers every lookup with a record, and remembers what it was asked."""

    def __init__(self, owner_hash=None):
        self.calls, self.owner_hash = [], owner_hash

    async def get_meta(self, oh, job_id):
        self.calls.append(("get_meta", oh, job_id))
        return {
            "job_id": job_id,
            "owner_hash": self.owner_hash or oh,
            "state": "completed",
            "mem_bytes": 1,
            "display": [0, 1],
        }

    async def get_results(self, oh, job_id):
        self.calls.append(("get_results", oh, job_id))
        raise LookupError("stop here")


def test_layer_own_job_refuses_a_malformed_id_before_storage_is_asked(ct_module):
    t = ct_module.CellTracker()
    t._store = FakeStore()
    with pytest.raises(KeyError):
        run(t._own_job("../" + "0" * 20 + "/job-aaaaaaaaaaaa", "user-b"))
    assert t._store.calls == []


def test_layer_a_stored_record_naming_another_owner_is_refused(ct_module):
    t = ct_module.CellTracker()
    t._store = FakeStore(owner_hash=store.owner_hash("user-a"))
    with pytest.raises(KeyError):
        run(t._own_job("job-aaaaaaaaaaaa", "user-b"))


def test_layer_results_load_from_the_callers_folder_only(ct_module, monkeypatch):
    t = ct_module.CellTracker()
    t._store = FakeStore()
    forged = {
        "job_id": "job-aaaaaaaaaaaa",
        "owner_hash": store.owner_hash("user-a"),  # someone else's folder
        "state": "completed",
        "mem_bytes": 1,
        "display": [0, 1],
    }

    async def own_job(job_id, uid):
        return dict(forged)

    monkeypatch.setattr(t, "_own_job", own_job)
    with pytest.raises(LookupError):
        run(t._done("job-aaaaaaaaaaaa", "user-b"))
    assert [c[1] for c in t._store.calls] == [store.owner_hash("user-b")]


def test_layer_dataset_ids_must_have_the_apps_shape(ct_module):
    t = ct_module.CellTracker()
    t._datasets["ds-../evil"] = {
        "owner": "user-b",
        "frames": {},
        "parts": {},
        "used": 0,
    }
    with pytest.raises(KeyError):
        t._own_dataset("ds-../evil", "user-b")


# ------------------------------------ room is RESERVED while arrays load
class SlowArrayBackend(MemBackend):
    """Arrays come back slowly, as from S3; records do not. ``loading`` is set as
    soon as the first slow array read starts, i.e. after the room check."""

    def __init__(self):
        super().__init__()
        self.loading = None

    async def get(self, path):
        if "/input_" in path or "/result_" in path:
            if self.loading is not None:
                self.loading.set()
            await asyncio.sleep(0.3)
        return await super().get(path)


def _stored_job(t, uid, jid, n, side, state):
    """A job in storage, as _run leaves it: 'completed' with results, or a
    'running' one whose replica died (stale heartbeat, pending mark)."""
    ha = store.owner_hash(uid)
    imgs = [np.ones((side, side), np.uint16)] * n
    meta = {
        "job_id": jid,
        "owner_hash": ha,
        "state": state,
        "dataset": "d",
        "display": [0, 1],
        "n_frames": n,
        "model_id": "some-model",
        "params": {"tracker": "lap"},
        "frame_names": [f"t{i:03d}.npy" for i in range(n)],
        "stats": {},
        "submitted_at": 1.0,
        "heartbeat": 1.0,
        "mem_bytes": t._job_bytes(imgs),
    }
    run(t._store.put_meta(ha, meta))
    run(t._store.put_inputs(ha, jid, imgs))
    if state == "completed":
        tables = {k: [] for k in ("cells", "tracks", "segments", "ctc_tracks")}
        tables["res_track"] = ""
        run(t._store.put_results(ha, jid, imgs, imgs, tables))
    else:
        run(t._store.mark_pending(ha, jid))
    return meta["mem_bytes"]


def _upload_during(t, load, user="user-b"):
    """Start ``load`` (a coroutine function), and once its arrays are being read,
    upload 1 MiB of decoded frames as another user. Returns the upload's error."""
    c = _ctx(user)
    data = _npy_bytes(np.zeros((8, 256, 256), np.uint16))  # 1 MiB decoded

    async def go():
        t._store.b.loading = asyncio.Event()
        d = (await t.create_dataset(name="x", context=c))["dataset_id"]
        loading = asyncio.ensure_future(load())
        await t._store.b.loading.wait()
        err = None
        try:
            await t.add_frames(
                dataset_id=d, files=[{"name": "t.npy", "data": data}], context=c
            )
        except Exception as e:  # noqa: BLE001 - the test inspects it
            err = e
        await loading
        return err

    return run(go())


def test_a_stored_run_being_opened_keeps_its_room_from_an_upload(
    ct_module, monkeypatch
):
    t = ct_module.CellTracker()
    t._store = store.JobStore(SlowArrayBackend(), root="r")
    jid = "job-aaaaaaaaaaaa"
    need = _stored_job(t, "user-a", jid, n=4, side=256, state="completed")
    monkeypatch.setattr(ct_module, "ARRAY_BUDGET", need + 2**19)  # room for 0.5 MiB
    err = _upload_during(t, lambda: t._done(jid, "user-a"))
    assert isinstance(err, core.TooLarge)  # the upload saw the reserved room
    assert "_masks" in t._jobs[jid]  # and the run did open
    assert t._mem_total() <= ct_module.ARRAY_BUDGET
    assert t._reserved == 0


def test_a_run_being_resumed_keeps_its_room_from_an_upload(ct_module, monkeypatch):
    t = ct_module.CellTracker()
    t._store = store.JobStore(SlowArrayBackend(), root="r")

    async def no_run(job_id, save_inputs):
        return None

    monkeypatch.setattr(t, "_run", no_run)
    jid = "job-bbbbbbbbbbbb"
    need = _stored_job(t, "user-a", jid, n=4, side=256, state="running")
    monkeypatch.setattr(ct_module, "ARRAY_BUDGET", need + 2**19)
    err = _upload_during(t, t._resume_stale)
    assert isinstance(err, core.TooLarge)
    assert "_images" in t._jobs[jid]
    assert t._mem_total() <= ct_module.ARRAY_BUDGET
    assert t._reserved == 0


def test_a_failed_load_gives_its_reservation_back(ct_module, monkeypatch):
    t = ct_module.CellTracker()
    t._store = FakeStore()  # its get_results raises
    with pytest.raises(Exception):
        run(t._done("job-aaaaaaaaaaaa", "user-a"))
    assert t._reserved == 0


# ------------------------------- PNG size checks and the results zip lock
def _png(arr) -> bytes:
    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="PNG")
    return b.getvalue()


def test_a_png_is_size_checked_before_it_is_decoded():
    data = _png(np.zeros((600, 600), np.uint8))  # 1.4 MB as float32 gray
    with pytest.raises(core.TooLarge):
        core.decode_frames("big.png", data, max_bytes=2**20)
    assert core.decode_frames("big.png", data).shape[-2:] == (600, 600)


def test_a_png_over_pils_own_pixel_limit_is_named_too_large(monkeypatch):
    from PIL import Image

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)  # 64x64 is a "bomb" now
    with pytest.raises(core.TooLarge, match="too many pixels"):
        core.decode_frames("bomb.png", _png(np.zeros((64, 64), np.uint8)))


def test_results_zips_are_built_one_at_a_time(ct_module, monkeypatch):
    import threading
    import time

    t = ct_module.CellTracker()
    live, peak, lk = [0], [0], threading.Lock()

    def fake_zip(j):
        with lk:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.2)
        with lk:
            live[0] -= 1
        return b"zip"

    async def done(job_id, uid):
        return {}

    monkeypatch.setattr(ct_module, "_zip_results", fake_zip)
    monkeypatch.setattr(t, "_done", done)

    async def go():
        return await asyncio.gather(
            *(
                t.get_results_zip(job_id="job-aaaaaaaaaaaa", context=_ctx(u))
                for u in ("user-a", "user-b")
            )
        )

    assert run(go()) == [b"zip", b"zip"]
    assert peak[0] == 1
