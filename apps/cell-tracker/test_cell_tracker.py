"""In-bundle tests for Cell Tracker's input checks and job storage (no network)."""

import asyncio
import io
import re
import time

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


# ------------------------------ storage that is away, and runs that would be removed
def _with_runs(ct_module, n, state="completed", uid="user-a"):
    """A tracker whose storage holds ``n`` finished runs, run 0 the oldest."""
    import time

    t, oh = ct_module.CellTracker(), store.owner_hash(uid)
    t._store = store.JobStore(MemBackend(), root="r")
    for i in range(n):
        run(
            t._store.put_meta(
                oh,
                {
                    "job_id": f"job-{i:012x}",
                    "owner_hash": oh,
                    "state": state,
                    "dataset": f"film {i}",
                    "n_frames": 7,
                    "submitted_at": time.time() - 9000 + i,
                    "completed_at": time.time() - 8000 + i,
                },
            )
        )
    return t, oh


def test_a_run_that_would_remove_a_completed_one_is_refused_with_its_name(ct_module):
    t, oh = _with_runs(ct_module, 21)
    with pytest.raises(ValueError, match=r"job-000000000000 \(film 0, 7 frames, 20"):
        run(t._runs_that_go(oh, []))
    assert len(run(t._store.list_metas(oh))) == 21  # nothing went
    marked = [j for j in run(t.list_jobs(context=_ctx("user-a")))]
    assert [j["job_id"] for j in marked if j["removed_by_next_run"]] == [
        "job-000000000000"
    ]


def test_twenty_runs_start_the_next_one_without_a_question(ct_module):
    t, oh = _with_runs(ct_module, 20)
    assert run(t._runs_that_go(oh, [])) == []
    assert not any(
        j["removed_by_next_run"] for j in run(t.list_jobs(context=_ctx("user-a")))
    )


def test_failed_runs_go_without_a_question(ct_module):
    t, oh = _with_runs(ct_module, 21, state="failed")
    assert run(t._runs_that_go(oh, [])) == ["job-000000000000"]


def test_after_a_yes_exactly_the_named_run_is_removed(ct_module):
    t, oh = _with_runs(ct_module, 21)
    names = run(t._runs_that_go(oh, ["job-000000000000"]))
    assert names == ["job-000000000000"]
    # another run finishes between the start and the removal: it stays
    more, _ = _with_runs(ct_module, 23)
    run(more._remove_runs({"owner_hash": oh, "_removes": names}))
    left = {m["job_id"] for m in run(more._store.list_metas(oh))}
    assert len(left) == 22 and "job-000000000000" not in left


def test_start_tracking_asks_before_it_removes(ct_module):
    t, oh = _with_runs(ct_module, 21)
    t._hypha = FakeHypha()
    c = _ctx("user-a")

    async def go(**kw):
        ds = (await t.create_dataset(name="new", context=c))["dataset_id"]
        img = _tif(np.ones((40, 40), np.uint16))
        await t.add_frames(ds, [{"name": "a.tif", "data": img}], context=c)
        return await t.start_tracking(
            ds,
            model_id="passionate-bug",
            model_runner=ct_module.MODEL_RUNNER_ID,
            tracker="lap",
            max_link_distance=25.0,
            max_frame_gap=2,
            allow_splitting=True,
            context=c,
            **kw,
        )

    with pytest.raises(ValueError, match="job-000000000000 .*remove_runs"):
        run(go())
    assert not t._jobs

    async def yes():
        out = await go(remove_runs=["job-000000000000"])
        job = t._jobs[out["job_id"]]
        t._job_tasks[out["job_id"]].cancel()
        return job["_removes"]

    assert run(yes()) == ["job-000000000000"]


def test_without_storage_the_lists_say_so_instead_of_being_empty(ct_module):
    t = ct_module.CellTracker()
    for call in (
        t.list_jobs(context=_ctx("user-a")),
        t.get_job(job_id="job-aaaaaaaaaaaa", context=_ctx("user-a")),
    ):
        with pytest.raises(RuntimeError, match="Stored runs cannot be read.*not lost"):
            run(call)


def test_storage_that_was_away_at_the_start_comes_back(ct_module, monkeypatch):
    t, oh = ct_module.CellTracker(), store.owner_hash("user-a")
    kept, tries = store.JobStore(MemBackend(), root="r"), []

    async def open_store():
        tries.append(1)
        if len(tries) < 3:
            return False
        t._store = kept
        return True

    real, naps = asyncio.sleep, []

    async def sleep(s):
        naps.append(s)
        if len(naps) > 5:
            raise asyncio.CancelledError
        await real(0)

    # a run that finished while the storage was away, with its results in memory
    img = [np.ones((8, 8), np.uint16)]
    job = {
        "job_id": "job-bbbbbbbbbbbb",
        "owner": "user-a",
        "owner_hash": oh,
        "state": "completed",
        "dataset": "held",
        "_images": img,
        "_masks": img,
        "_ctc": img,
        "_cells": [],
        "_tracks": [],
        "_segments": [],
        "_ctc_tracks": [],
        "_res_track": "",
        "storage_error": "away",
    }
    t._jobs[job["job_id"]] = job
    monkeypatch.setattr(t, "_open_store", open_store)
    monkeypatch.setattr(ct_module.asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        run(t._resume_loop())
    monkeypatch.undo()
    assert len(tries) == 3 and t._store is kept  # not asked again once it answers
    assert job["_stored"] and "storage_error" not in job
    assert [m["dataset"] for m in run(kept.list_metas(oh))] == ["held"]
    assert run(kept.get_inputs(oh, job["job_id"]))[0].shape == (8, 8)


def test_ping_and_list_models_need_no_login_and_name_no_user(ct_module):
    t, _ = _with_runs(ct_module, 3)
    t._jobs["job-aaaaaaaaaaaa"] = {"owner": "user-a", "state": "running"}
    anonymous = {"user": {"id": "anonymous", "is_anonymous": True}}
    said = [
        run(call(context=c))
        for call in (t.ping, t.list_models)
        for c in (None, anonymous, _ctx("user-a"))
    ]
    for s in said:
        assert "user-a" not in repr(s) and "job-" not in repr(s)
    for a, b in ((said[0], said[2]), (said[3], said[5])):  # the same for everybody
        assert {k: v for k, v in a.items() if k != "uptime"} == {
            k: v for k, v in b.items() if k != "uptime"
        }
    with pytest.raises(PermissionError):
        run(t.list_jobs(context=anonymous))


def test_a_time_lapse_that_is_too_long_is_told_its_size_and_what_to_do(ct_module):
    t = ct_module.CellTracker()
    t._datasets["ds-1"] = {
        "owner": "user-a",
        "frames": {"a": np.zeros((100, 1000, 1000), np.uint16)},
        "parts": {},
        "dropped": {},
    }
    with pytest.raises(ValueError) as e:
        t._check_room("user-a", "film.tif", 900 * 2**20)
    assert "takes 1024 MB" in str(e.value) and "make it 1091 MB" in str(e.value)
    assert "shorter parts" in str(e.value)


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
    monkeypatch.setattr(ct_module, "DISK_BUDGET", 10)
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
            model_runner=t_module_runner(t),
            context=c,
        )
    )


def t_module_runner(t):
    import sys

    return sys.modules[type(t).__module__].MODEL_RUNNER_ID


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
    monkeypatch.setattr(ct_module, "DISK_BUDGET", int(one * 1.5))
    t = ct_module.CellTracker()
    _start(t, "user-a", [np.zeros((64, 64), np.uint16)] * 4, monkeypatch)
    with pytest.raises(RuntimeError, match="holding too much data"):
        _start(t, "user-b", [np.zeros((64, 64), np.uint16)] * 4, monkeypatch)


def test_cached_finished_jobs_are_dropped_to_make_room(ct_module, monkeypatch):
    one = 4 * 64 * 64 * 2 * 3
    monkeypatch.setattr(ct_module, "DISK_BUDGET", int(one * 1.5))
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

    async def get_results(self, oh, job_id, keep=None):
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
        "dropped": {},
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
    monkeypatch.setattr(ct_module, "DISK_BUDGET", need + 2**19)  # room for 0.5 MiB
    err = _upload_during(t, lambda: t._done(jid, "user-a"))
    assert "holding too much data" in str(err)  # the upload saw the reserved room
    assert "_masks" in t._jobs[jid]  # and the run did open
    assert t._mem_total() <= ct_module.DISK_BUDGET
    assert t._reserved == 0


def test_a_run_being_resumed_keeps_its_room_from_an_upload(ct_module, monkeypatch):
    t = ct_module.CellTracker()
    t._store = store.JobStore(SlowArrayBackend(), root="r")

    async def no_run(job_id, save_inputs):
        return None

    monkeypatch.setattr(t, "_run", no_run)
    jid = "job-bbbbbbbbbbbb"
    need = _stored_job(t, "user-a", jid, n=4, side=256, state="running")
    monkeypatch.setattr(ct_module, "DISK_BUDGET", need + 2**19)
    err = _upload_during(t, t._resume_stale)
    assert "holding too much data" in str(err)
    assert "_images" in t._jobs[jid]
    assert t._mem_total() <= ct_module.DISK_BUDGET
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


# --------------------------------------- any zoo model: spec read from its RDF
def _ax(t, **k):
    return dict(type=t, **k)


def _rdf(inp_axes, out_axes, out_id="output0", in_type="float32", out_type="float32"):
    return {
        "type": "model",
        "name": "Some model",
        "inputs": [{"id": "input0", "axes": inp_axes, "data": {"type": in_type}}],
        "outputs": [{"id": out_id, "axes": out_axes, "data": {"type": out_type}}],
    }


YX_MINSTEP = [
    _ax("space", id="y", size={"min": 64, "step": 16}),
    _ax("space", id="x", size={"min": 64, "step": 16}),
]
YX_OUT = [_ax("space", id="y"), _ax("space", id="x")]


def test_a_foreground_boundary_model_is_read_from_its_rdf():
    rdf = _rdf(
        [_ax("batch"), _ax("channel", channel_names=["c0"])] + YX_MINSTEP,
        [_ax("batch"), _ax("channel", channel_names=["fg", "bd"])] + YX_OUT,
    )
    s = core.spec_from_rdf("some-model", rdf)
    assert (s["kind"], s["channels"], s["step"], s["min"]) == (
        "fg_boundary",
        1,
        [16, 16],
        [64, 64],
    )
    assert "tile" not in s and s["input"] == "input0" and s["output"] == "output0"


def test_a_labels_model_with_a_fixed_size_is_tiled():
    rdf = _rdf(
        [
            _ax("batch"),
            _ax("channel", channel_names=["a", "b", "c"]),
            _ax("space", id="y", size=256),
            _ax("space", id="x", size=300),
        ],
        [_ax("batch"), _ax("channel", channel_names=["labels"])] + YX_OUT,
        out_id="labels",
    )
    s = core.spec_from_rdf("m", rdf)
    assert (s["kind"], s["channels"], s["tile"], s["min"]) == (
        "labels",
        3,
        [256, 300],
        [256, 300],
    )


def test_a_single_float_output_is_a_probability_map():
    rdf = _rdf(
        [_ax("batch"), _ax("channel", channel_names=["c"])] + YX_MINSTEP,
        [_ax("batch"), _ax("channel", channel_names=["prob"])] + YX_OUT,
    )
    assert core.spec_from_rdf("m", rdf)["kind"] == "probability"


def test_a_format_04_rdf_is_read():
    rdf = {
        "type": "model",
        "inputs": [
            {
                "name": "raw",
                "axes": "bcyx",
                "data_type": "float32",
                "shape": {"min": [1, 1, 32, 32], "step": [0, 0, 8, 8]},
            }
        ],
        "outputs": [
            {
                "name": "mask",
                "axes": "bcyx",
                "data_type": "uint16",
                "shape": {
                    "reference_tensor": "raw",
                    "scale": [1, 1, 1, 1],
                    "offset": [0, 0, 0, 0],
                },
            }
        ],
    }
    s = core.spec_from_rdf("m", rdf)
    assert (s["input"], s["output"], s["kind"], s["step"], s["min"]) == (
        "raw",
        "mask",
        "labels",
        [8, 8],
        [32, 32],
    )


@pytest.mark.parametrize(
    "rdf, words",
    [
        (
            _rdf([_ax("batch"), _ax("space", id="z", size=8)] + YX_MINSTEP, YX_OUT),
            "'z' axis",
        ),
        (
            _rdf(
                [_ax("batch")] + YX_MINSTEP,
                [_ax("channel", channel_names=["a", "b", "c", "d"])] + YX_OUT,
            ),
            "4 output channels",
        ),
        (
            _rdf([_ax("channel", channel_names=list("abcd"))] + YX_MINSTEP, YX_OUT),
            "4 input channels",
        ),
        (
            dict(
                _rdf(YX_MINSTEP, YX_OUT), inputs=[{"id": "a", "axes": YX_MINSTEP}] * 2
            ),
            "2 inputs",
        ),
        (dict(_rdf(YX_MINSTEP, YX_OUT), type="dataset"), "not a model"),
        (_rdf(YX_MINSTEP, YX_OUT, in_type="bool"), "expects bool input"),
    ],
)
def test_a_model_cell_tracker_cannot_run_is_refused_by_name(rdf, words):
    with pytest.raises(core.UnsupportedModel, match=words):
        core.spec_from_rdf("m", rdf)


def _stardist04(out_scale_c, out_offset_c):
    # The shape of a real StarDist model description (format 0.4, "byxc").
    return {
        "type": "model",
        "format_version": "0.4.10",
        "inputs": [
            {
                "name": "input",
                "axes": "byxc",
                "data_type": "float32",
                "shape": {"min": [1, 208, 208, 3], "step": [0, 16, 16, 0]},
            }
        ],
        "outputs": [
            {
                "name": "output",
                "axes": "byxc",
                "data_type": "float32",
                "shape": {
                    "reference_tensor": "input",
                    "scale": [1.0, 1.0, 1.0, out_scale_c],
                    "offset": [0, 0, 0, out_offset_c],
                },
            }
        ],
    }


def test_a_format_04_model_with_many_output_channels_is_refused():
    # 0 * 3 + 2 * 16.5 = 33 channels (probability + 32 rays): refused before any run.
    with pytest.raises(core.UnsupportedModel, match="33 output channels"):
        core.spec_from_rdf("m", _stardist04(0.0, 16.5))


def test_format_04_fixed_and_referenced_sizes_are_read():
    s = core.spec_from_rdf("m", _stardist04(0.0, 0.5))  # one output channel
    assert (s["channels"], s["step"], s["min"], s["kind"]) == (
        3,
        [16, 16],
        [208, 208],
        "probability",
    )
    assert s["axes"] == ["batch", "y", "x", "channel"]
    with pytest.raises(core.UnsupportedModel, match="3 output channels"):
        core.spec_from_rdf("m", _stardist04(1.0, 0.0))  # follows the 3 input channels


def test_a_format_04_fixed_output_channel_needs_no_fixed_input_channel():
    # scale 0: the output channel count is 2 * offset whatever the input's is, even
    # when the input's channel axis is variable (min 1, step 1).
    rdf = _stardist04(0.0, 0.5)
    rdf["inputs"][0]["shape"] = {"min": [1, 208, 208, 1], "step": [0, 16, 16, 1]}
    s = core.spec_from_rdf("m", rdf)
    assert (s["channels"], s["kind"]) == (1, "probability")


def test_an_output_whose_channels_cannot_be_read_is_refused():
    rdf = _stardist04(0.0, 0.5)
    rdf["outputs"][0]["shape"] = {"reference_tensor": "input"}
    with pytest.raises(core.UnsupportedModel, match="could not be read"):
        core.spec_from_rdf("m", rdf)


def _blobs(n, fg=1.0, dtype=np.float32):
    a = np.zeros((40, 40 * n), dtype)
    for i in range(n):
        a[10:20, 40 * i + 10 : 40 * i + 20] = fg
    return a


def test_a_derived_float_output_named_mask_is_refused():
    # A probability map whose output is called "mask" would be read as one label.
    s = core.spec_from_rdf("m", _rdf(YX_MINSTEP, YX_OUT, out_id="mask"))
    assert s["kind"] == "labels"
    with pytest.raises(core.ResultRefused, match="non-integer output named as labels"):
        core.output_to_labels(_blobs(4, 0.9), s, (40, 160))


@pytest.mark.parametrize("fg", [1, 255])
def test_a_derived_binary_mask_is_split_into_cells(fg):
    s = core.spec_from_rdf("m", _rdf(YX_MINSTEP, YX_OUT, out_type="uint8"))
    assert s["kind"] == "labels"
    lab = core.output_to_labels(_blobs(4, fg, np.uint8), s, (40, 160))
    assert lab.max() == 4 and len(np.unique(lab)) == 5


def test_a_derived_instance_label_output_is_unchanged():
    s = core.spec_from_rdf("m", _rdf(YX_MINSTEP, YX_OUT, out_type="uint16"))
    a = _blobs(3, 1, np.uint16)
    a[10:20, 50:60], a[10:20, 90:100] = 7, 3  # three ids; two touch nothing
    a[10:20, 20:30] = 5  # touches id 1: stays a separate cell
    lab = core.output_to_labels(a, s, (40, 120))
    assert lab.max() == 4
    assert np.array_equal(lab, core.relabel_sequential(a))


def test_a_curated_label_spec_reads_a_binary_output_as_before():
    # Curated models keep 1.2.3 behaviour exactly (the HeLa numbers must not move).
    curated = dict(core.MODEL_SPECS["famous-fish"])
    assert curated["kind"] == "labels" and not curated.get("derived")
    lab = core.output_to_labels(_blobs(4, 1, np.uint8), curated, (40, 160))
    assert lab.max() == 1


def test_a_derived_input_follows_the_models_axes_and_dtype():
    spec = {
        "input": "in",
        "channels": 1,
        "step": [8, 8],
        "min": [32, 32],
        "axes": ["channel", "y", "x"],
        "dtype": "uint8",
    }
    img = np.full((20, 21), 300.0)
    inputs, shape = core.prepare_input(img, spec)
    a = inputs["in"]
    assert shape == (20, 21) and a.shape == (1, 32, 32) and a.dtype == np.uint8
    assert a.max() == 255  # clipped to the declared type, not wrapped


def test_curated_models_are_fed_exactly_as_before():
    img = np.arange(100 * 90, dtype=np.uint16).reshape(100, 90)
    for mid in core.MODEL_SPECS:
        a, _ = core.prepare_input(img, mid)
        b, _ = core.prepare_input(img, dict(core.MODEL_SPECS[mid]))
        k = core.MODEL_SPECS[mid]["input"]
        assert a[k].dtype == np.float32 and a[k].shape[:2] == (
            1,
            core.MODEL_SPECS[mid]["channels"],
        )
        assert np.array_equal(a[k], b[k])


def test_a_probability_map_becomes_instances():
    p = np.zeros((40, 40), np.float32)
    p[2:10, 2:10] = 0.9
    p[20:30, 20:30] = 0.8
    p[35, 35] = 0.99  # below the minimum size
    lab = core.output_to_labels(
        p[None, None], {"kind": "probability", "name": "m"}, (40, 40)
    )
    assert int(lab.max()) == 2


# ------------------------------------- results are fetched only from the server
@pytest.mark.parametrize(
    "url",
    [
        "http://hypha.example/s3/x.npy",
        "https://evil.example/x.npy",
        "file:///etc/passwd",
        "https://hypha.example.evil.example/x.npy",
    ],
)
def test_a_result_url_off_the_server_is_refused(url):
    with pytest.raises(ValueError, match="only https://hypha.example"):
        core.fetch_npy(url, allowed_host="hypha.example")


def test_a_result_larger_than_the_cap_is_refused(tmp_path):
    p = tmp_path / "big.npy"
    np.save(p, np.zeros(10_000, np.float64))
    with pytest.raises(ValueError, match="larger than"):
        core.fetch_npy(p.as_uri(), max_bytes=1000)
    assert core.fetch_npy(p.as_uri(), max_bytes=10**6).shape == (10_000,)


def test_a_model_runner_returning_a_foreign_url_fails_the_frame():
    class MR:
        async def infer(self, **k):
            return "r1"

        async def get_infer_status(self, **k):
            return {
                "state": "completed",
                "completed_at": 1,
                "result": {"labels": "https://evil.example/a.npy"},
            }

    spec = {
        "input": "input",
        "channels": 1,
        "step": 1,
        "min": 0,
        "output": "labels",
        "kind": "labels",
    }
    with pytest.raises(ValueError, match="only https://hypha.example"):
        run(
            core.segment_frame(
                MR(), "m", np.zeros((20, 20)), spec=spec, allowed_host="hypha.example"
            )
        )


# ------------------------------------------------- large frames go by upload
class _UploadServer:
    """A local store: PUT keeps the body, /moved redirects, /broken answers 500."""

    def __enter__(self):
        import http.server
        import threading

        got = self.got = {}

        class H(http.server.BaseHTTPRequestHandler):
            def do_PUT(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if self.path == "/moved":
                    self.send_response(302)
                    self.send_header("Location", "/elsewhere")
                elif self.path == "/broken":
                    self.send_response(500)
                else:
                    got[self.path] = (body, self.headers.get("Content-Type"))
                    self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}"
        return self

    def __exit__(self, *a):
        self.srv.shutdown()


class _UploadRunner:
    """A Model Runner that finds one object; remembers what infer was given."""

    def __init__(self, url="", path="/f.npy"):
        self.url, self.path, self.slots = url, path, 0

    async def get_upload_url(self, file_type):
        assert file_type == ".npy"
        self.slots += 1
        return {"upload_url": self.url + self.path, "file_path": "up" + self.path}

    async def infer(self, **k):
        self.inputs = k["inputs"]
        return "r1"

    async def get_infer_status(self, **k):
        lab = np.zeros(self.shape, np.uint16)
        lab[..., 2:9, 2:9] = 1
        return {"state": "completed", "completed_at": 1, "result": {"labels": lab}}


_UP_SPEC = {
    "input": "input",
    "channels": 1,
    "step": 1,
    "min": 0,
    "output": "labels",
    "kind": "labels",
}


def _segment(mr, side, **kw):
    mr.shape = (1, 1, side, side)
    im = np.random.default_rng(0).integers(0, 900, (side, side)).astype(np.uint16)
    return im, run(core.segment_frame(mr, "m", im, spec=_UP_SPEC, **kw))


def test_a_large_frame_is_uploaded_and_the_call_holds_only_its_path():
    with _UploadServer() as up:
        mr = _UploadRunner(up.url)
        im, lab = _segment(mr, 1000)  # 4 MB as float32
        assert mr.inputs == {"input": "up/f.npy"} and lab.max() == 1
        body, ctype = up.got["/f.npy"]
        sent = np.load(io.BytesIO(body), allow_pickle=False)
        want = core.prepare_input(im, _UP_SPEC)[0]["input"]
        assert sent.dtype == want.dtype and np.array_equal(sent, want)
        assert not ctype


def test_a_small_frame_stays_in_the_call():
    mr = _UploadRunner("http://127.0.0.1:9")
    _, lab = _segment(mr, 200)
    assert mr.slots == 0 and isinstance(mr.inputs["input"], np.ndarray)
    assert lab.max() == 1


def test_a_runner_without_uploads_gets_a_large_frame_in_the_call():
    class Old:
        infer = _UploadRunner.infer
        get_infer_status = _UploadRunner.get_infer_status

    mr = Old()
    _, lab = _segment(mr, 1000)
    assert isinstance(mr.inputs["input"], np.ndarray) and lab.max() == 1


def test_a_frame_is_never_uploaded_to_another_host():
    with _UploadServer() as up:
        mr = _UploadRunner(up.url)
        with pytest.raises(core.ResultRefused, match="only https://hypha.example"):
            _segment(mr, 1000, allowed_host="hypha.example")
        assert not up.got and not hasattr(mr, "inputs")


def test_an_upload_that_redirects_is_refused():
    with _UploadServer() as up:
        with pytest.raises(core.ResultRefused, match="redirected"):
            _segment(_UploadRunner(up.url, "/moved"), 1000)
        assert not up.got


def test_a_failed_upload_says_so_and_infers_nothing():
    with _UploadServer() as up:
        mr = _UploadRunner(up.url, "/broken")
        with pytest.raises(RuntimeError, match="could not be uploaded.*500"):
            _segment(mr, 1000)
        assert not hasattr(mr, "inputs")


# --------------------------------------------- the model_runner parameter
class FakeHypha:
    def __init__(
        self,
        visibility="public",
        methods=("infer", "get_infer_status", "get_model_rdf"),
        rdf=None,
        missing=False,
        authorized=None,
    ):
        self.visibility, self.methods, self.rdf = visibility, methods, rdf
        self.missing, self.authorized, self.calls = missing, authorized, []

    async def get_service_info(self, sid):
        self.calls.append(("info", sid))
        if self.missing:
            raise KeyError(sid)
        return {
            "config": {
                "visibility": self.visibility,
                "authorized_workspaces": self.authorized,
            }
        }

    async def get_service(self, sid):
        self.calls.append(("get", sid))
        if self.missing:
            raise KeyError(sid)
        rdf = self.rdf

        class Svc:
            pass

        svc = Svc()
        for m in self.methods:
            setattr(svc, m, None)
        if "get_model_rdf" in self.methods:

            async def get_model_rdf(model_id):
                if rdf is None:
                    raise ValueError(
                        f"Model {model_id} not found\nValueError: not found"
                    )
                return rdf

            svc.get_model_rdf = get_model_rdf
        return svc


def _tracker(ct_module, hypha):
    t = ct_module.CellTracker()
    t._hypha = hypha
    return t


@pytest.mark.parametrize(
    "runner, model, words",
    [
        ("not a service", "affable-shark", "model_runner must be a service id"),
        ("../x", "affable-shark", "model_runner must be a service id"),
        (
            "bioimage-io/model-runner",
            "../../etc",
            "model_id must be a BioImage Model Zoo id",
        ),
        ("bioimage-io/model-runner", "", "model_id must be a BioImage Model Zoo id"),
    ],
)
def test_malformed_service_and_model_ids_are_refused(ct_module, runner, model, words):
    t = _tracker(ct_module, FakeHypha())
    with pytest.raises(ValueError, match=words):
        run(t._resolve_model(runner, model))
    assert t._hypha.calls == []  # refused before anything is called


def test_an_unknown_service_is_refused(ct_module):
    t = _tracker(ct_module, FakeHypha(missing=True))
    with pytest.raises(ValueError, match="was not found or is not running"):
        run(t._resolve_model("someone/model-runner", "affable-shark"))


@pytest.mark.parametrize("vis, auth", [("protected", None), ("public", ["ws-a"])])
def test_a_service_only_some_can_call_is_refused(ct_module, vis, auth):
    t = _tracker(ct_module, FakeHypha(visibility=vis, authorized=auth))
    with pytest.raises(ValueError, match="is not public"):
        run(t._resolve_model("someone/model-runner", "affable-shark"))
    assert [c[0] for c in t._hypha.calls] == ["info"]  # never fetched, never called


def test_a_service_that_is_not_a_model_runner_is_refused(ct_module):
    t = _tracker(ct_module, FakeHypha(methods=("echo",)))
    with pytest.raises(ValueError, match="is not a Model Runner service"):
        run(t._resolve_model("someone/echo", "affable-shark"))


def test_an_unknown_model_is_refused_with_the_runners_reason(ct_module):
    t = _tracker(ct_module, FakeHypha(rdf=None))
    with pytest.raises(
        ValueError,
        match="could not be read from 'bioimage-io/model-runner': ValueError: not found",
    ):
        run(t._resolve_model("bioimage-io/model-runner", "no-such-model"))


def test_any_zoo_model_gets_a_spec_from_its_rdf(ct_module):
    rdf = _rdf(
        [_ax("batch"), _ax("channel", channel_names=["c"])] + YX_MINSTEP,
        [_ax("batch"), _ax("channel", channel_names=["fg", "bd"])] + YX_OUT,
    )
    t = _tracker(ct_module, FakeHypha(rdf=rdf))
    s = run(t._resolve_model("someone/model-runner", "some-new-model"))
    assert s["derived"] and s["kind"] == "fg_boundary" and s["name"] == "some-new-model"


def test_a_curated_model_on_the_default_runner_needs_no_call(ct_module):
    t = _tracker(ct_module, FakeHypha(missing=True))  # any call would fail
    s = run(t._resolve_model(ct_module.MODEL_RUNNER_ID, "famous-fish"))
    assert s["tile"] == core.MODEL_SPECS["famous-fish"]["tile"] and t._hypha.calls == []


def test_a_refused_model_starts_nothing_and_keeps_the_dataset(ct_module, monkeypatch):
    t = _tracker(ct_module, FakeHypha(rdf=None))
    c = _ctx("user-a")
    d = run(t.create_dataset(name="x", context=c))["dataset_id"]
    run(
        t.add_frames(
            dataset_id=d,
            files=[
                {"name": "t.npy", "data": _npy_bytes(np.zeros((3, 64, 64), np.uint16))}
            ],
            context=c,
        )
    )
    before = t._mem_total()
    with pytest.raises(Exception, match="could not be read"):
        run(
            t.start_tracking(
                dataset_id=d,
                model_id="no-such-model",
                tracker="lap",
                max_link_distance=25.0,
                max_frame_gap=2,
                allow_splitting=True,
                model_runner=ct_module.MODEL_RUNNER_ID,
                context=c,
            )
        )
    assert t._jobs == {} and d in t._datasets and t._mem_total() == before


def test_a_run_uses_its_own_runner_spec_and_the_server_host(ct_module, monkeypatch):
    seen = {}

    async def fake_segment(
        mr, model_id, image, spec=None, allowed_host=None, runner=None
    ):
        seen.update(
            mr=mr, model_id=model_id, spec=spec, host=allowed_host, runner=runner
        )
        return np.zeros((4, 4), np.uint16)

    monkeypatch.setattr(core, "segment_frame", fake_segment)
    t = ct_module.CellTracker()
    run(t._segment_frame("MR", "m", np.zeros((4, 4)), {"kind": "labels"}))
    assert seen == {
        "mr": "MR",
        "model_id": "m",
        "spec": {"kind": "labels"},
        "host": ct_module._SERVER_HOST,
        "runner": None,
    }
    # the default service is "no runner" (inline allowed, capped); any other is named
    run(t._segment_frame("MR", "m", np.zeros((4, 4)), None, ct_module.MODEL_RUNNER_ID))
    assert seen["runner"] is None
    run(t._segment_frame("MR", "m", np.zeros((4, 4)), None, "someone/runner"))
    assert seen["runner"] == "someone/runner"


async def _no_sleep(*a, **k):
    return None


def _inline_runner(value):
    class MR:
        async def infer(self, **k):
            return "r1"

        async def get_infer_status(self, **k):
            return {
                "state": "completed",
                "completed_at": 1,
                "result": {"labels": value},
            }

    return MR()


_LABELS_SPEC = {
    "input": "input",
    "channels": 1,
    "step": 1,
    "min": 0,
    "output": "labels",
    "kind": "labels",
}


def test_an_inline_result_from_a_non_default_runner_is_refused(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    mr = _inline_runner(np.ones((8, 8), np.uint16))
    with pytest.raises(core.ResultRefused, match="someone/runner returned an inline"):
        run(
            core.segment_frame(
                mr,
                "m",
                np.zeros((8, 8)),
                _LABELS_SPEC,
                "hypha.example",
                "someone/runner",
            )
        )
    # the default runner may answer inline, within the cap
    out = run(
        core.segment_frame(mr, "m", np.zeros((8, 8)), _LABELS_SPEC, "hypha.example")
    )
    assert out.shape == (8, 8) and out.max() == 1


def test_an_oversized_inline_result_from_the_default_runner_is_refused(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    big = np.zeros((1, 3, 256, 256), np.float64)  # 1.5 MB for an 8x8 frame (cap ~1 MB)
    with pytest.raises(core.ResultRefused, match="larger than"):
        run(
            core.segment_frame(
                _inline_runner(big),
                "m",
                np.zeros((8, 8)),
                _LABELS_SPEC,
                "hypha.example",
            )
        )


def test_a_refused_result_is_not_asked_for_again(ct_module, monkeypatch):
    calls = []

    async def refusing(*a, **k):
        calls.append(1)
        raise core.ResultRefused("refused")

    monkeypatch.setattr(core, "segment_frame", refusing)
    t = ct_module.CellTracker()
    with pytest.raises(core.ResultRefused):
        run(t._segment_frame("MR", "m", np.zeros((4, 4)), None, "someone/runner"))
    assert calls == [1]
    assert ct_module._SERVER_HOST == "hypha.aicell.io"


# ------------------------------------------------------- divisions per frame
def test_divisions_are_counted_in_the_frame_the_daughters_appear():
    br = [
        {"id": 1, "parent": 0, "start": 0, "end": 4},
        {"id": 2, "parent": 1, "start": 5, "end": 9},  # daughters of 1
        {"id": 3, "parent": 1, "start": 5, "end": 7},
        {"id": 4, "parent": 0, "start": 0, "end": 2},
        {
            "id": 5,
            "parent": 4,
            "start": 4,
            "end": 9,
        },  # gap piece: one child, no division
        {
            "id": 6,
            "parent": 3,
            "start": 8,
            "end": 9,
        },  # 3 divides; one daughter seen a frame late
        {"id": 7, "parent": 3, "start": 9, "end": 9},
    ]
    st = core.dataset_stats([], [{"NUMBER_SPLITS": 1}, {"NUMBER_SPLITS": 1}], 10, br)
    assert st["divisions_per_frame"] == [0, 0, 0, 0, 0, 1, 0, 0, 1, 0]
    assert sum(st["divisions_per_frame"]) == st["n_divisions"]


def test_a_finished_run_counts_its_divisions_per_frame(ct_module):
    # Through the job's own path: tracker tables -> CTC lineage -> stats. One cell
    # in frames 0-1 divides into two daughters that appear in frame 2.
    import numpy as np

    masks = [np.zeros((40, 40), np.uint16) for _ in range(4)]
    for t in range(2):
        masks[t][5:15, 5:15] = 1
    for t in range(2, 4):
        masks[t][5:15, 5:15] = 1
        masks[t][25:35, 25:35] = 2
    spots = [
        {"FRAME": t, "LABEL_ID": 1, "TRACK_ID": 0, "SEGMENT_ID": 1} for t in (0, 1)
    ]
    for t in (2, 3):
        spots += [
            {"FRAME": t, "LABEL_ID": 1, "TRACK_ID": 0, "SEGMENT_ID": 2},
            {"FRAME": t, "LABEL_ID": 2, "TRACK_ID": 0, "SEGMENT_ID": 3},
        ]
    segments = [
        {"SEGMENT_ID": 1, "PARENT_SEGMENT_ID": None},
        {"SEGMENT_ID": 2, "PARENT_SEGMENT_ID": 1},
        {"SEGMENT_ID": 3, "PARENT_SEGMENT_ID": 1},
    ]
    tables = {"spots": spots, "segments": segments, "tracks": [{"NUMBER_SPLITS": 1}]}
    j = {"_images": [np.full((40, 40), 10, np.uint16) for _ in masks]}
    t = ct_module.CellTracker.__new__(ct_module.CellTracker)
    t._finish(j, masks, tables)
    assert j["stats"]["divisions_per_frame"] == [0, 0, 1, 0]
    assert j["stats"]["cells_per_frame"] == [1, 1, 2, 2]
    assert j["summary"]["n_divisions"] == 1


def test_page_and_service_report_the_manifest_version(ct_module, monkeypatch):
    # The public page can be newer than the deployed service, so both show a version.
    import os
    import re

    here = os.path.dirname(os.path.abspath(__file__))
    man = open(os.path.join(here, "manifest.yaml")).read()
    v = re.search(r"^version:\s*(\S+)", man, re.M).group(1)
    page = open(os.path.join(here, "frontend", "index.html")).read()
    assert f'const PAGE_VERSION = "{v}";' in page
    assert f'<span id="versions">page {v}</span>' in page
    monkeypatch.delenv("BIOENGINE_ARTIFACT_VERSION", raising=False)
    t = ct_module.CellTracker.__new__(ct_module.CellTracker)
    t.__init__()
    assert t._version == v
    # in a replica the worker sets the deployed version, which the manifest may lack
    monkeypatch.setenv("BIOENGINE_ARTIFACT_VERSION", "9.9.9-dev1")
    t.__init__()
    assert t._version == "9.9.9-dev1"


def test_a_redirecting_result_url_is_refused():
    import http.server
    import threading

    body = io.BytesIO()
    np.save(body, np.zeros(3))
    hits = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            if self.path == "/x.npy":  # an http redirect urllib WOULD follow
                self.send_response(302)
                self.send_header("Location", "/elsewhere.npy")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body.getvalue())

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with pytest.raises(Exception, match="redirected"):
            core.fetch_npy(f"http://127.0.0.1:{srv.server_port}/x.npy")
        assert hits == ["/x.npy"]  # the redirect target was never requested
    finally:
        srv.shutdown()


# --------------------------------------------- the division search (1.4.0)
def _fixture(case):
    import json
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "testdata", "division_tables.json")) as fh:
        return json.load(fh)["cases"][case]["tables"]


@pytest.mark.parametrize("case", ["link12_div40", "link12"])
def test_reassembling_the_trackers_own_edges_gives_the_trackers_own_tables(case):
    # The fixture is the real tracker's output (tracking.py, laptrack) on
    # synthetic discs: four divisions whose second daughter starts 20 px away, one
    # cell split into two pieces 4 px apart, a one-frame gap and a lone cell.
    tb = _fixture(case)
    r = core.reassemble(tb["spots"], tb["edges"])
    for k in ("spots", "edges", "tracks", "segments"):
        assert r[k] == tb[k], k


def test_a_separate_division_radius_finds_divisions_the_link_limit_misses():
    # Same frames, same 12 px link limit: only the 40 px division radius differs.
    def splits(tb):
        return sum(t["NUMBER_SPLITS"] for t in tb["tracks"])

    assert splits(_fixture("link12")) == 0
    assert splits(_fixture("link12_div40")) == 5


class _Film:
    """Discs drawn into label images, with the spots and edges a tracker would give."""

    def __init__(self, frames=20, side=80):
        self.masks = [np.zeros((side, side), np.uint16) for _ in range(frames)]
        self.spots, self.edges = [], []

    def cell(self, t, x, y, r=5, after=None):
        m, i = self.masks[t], len(self.spots)
        yy, xx = np.mgrid[: m.shape[0], : m.shape[1]]
        lab = int(m.max()) + 1
        m[(yy - y) ** 2 + (xx - x) ** 2 <= r * r] = lab
        self.spots.append(
            {"ID": i, "FRAME": t, "LABEL_ID": lab, "POSITION_X": x, "POSITION_Y": y}
        )
        if after is not None:
            self.edges.append({"SPOT_SOURCE_ID": after, "SPOT_TARGET_ID": i})
        return i

    def track(self, t0, t1, x, y, after=None, **k):
        for t in range(t0, t1 + 1):
            after = self.cell(t, x, y, after=after, **k)
        return after

    def filter(self, **k):
        return core.filter_divisions(self.spots, self.edges, self.masks, **k)


def test_a_division_with_close_daughters_is_kept():
    f = _Film()  # daughters 11 px apart, the mother's disc 20 px wide
    m = f.track(0, 5, 40, 40, r=10)
    f.track(6, 19, 34, 40, after=m)
    f.track(6, 19, 45, 40, after=m)
    kept, cut = f.filter()
    assert cut == [] and kept == f.edges


def _swallow(gap):
    """A neighbour's track ends in frame 4, where the mother's outline lies from then
    on; the outline falls apart ``gap`` frames after that end."""
    f = _Film(30)
    f.track(0, 4, 50, 40)
    m = f.track(0, 4, 36, 40)
    m = f.track(5, 4 + gap, 43, 40, r=12, after=m)
    near = f.track(5 + gap, 29, 40, 40, after=m)
    far = f.track(5 + gap, 29, 52, 40, after=m)
    return f, m, near, far


def test_an_outline_that_swallowed_a_cell_and_falls_apart_is_no_division():
    f, m, _, _ = _swallow(gap=6)
    kept, cut = f.filter()
    assert [c["reason"] for c in cut] == [
        "the mother's outline had swallowed another cell"
    ]
    assert cut[0]["mother"] == m and f.spots[cut[0]["swallowed"]]["FRAME"] == 4
    # the farther daughter starts a new track, the nearer one goes on
    left = [e["SPOT_TARGET_ID"] for e in kept if e["SPOT_SOURCE_ID"] == m]
    assert [f.spots[i]["POSITION_X"] for i in left] == [40]


def test_a_cell_swallowed_long_ago_does_not_count():
    assert len(_swallow(gap=core.SWALLOW_FRAMES)[0].filter()[1]) == 1
    assert _swallow(gap=core.SWALLOW_FRAMES + 1)[0].filter()[1] == []


def test_a_track_that_ends_elsewhere_does_not_count():
    f = _Film()
    f.track(0, 4, 70, 70)
    m = f.track(0, 5, 40, 40, r=10)
    f.track(6, 19, 34, 40, after=m)
    f.track(6, 19, 46, 40, after=m)
    assert f.filter()[1] == []


def _brief(more, frames=20):
    """The nearer daughter is followed for ``more`` frames after her first."""
    f = _Film(frames)
    m = f.track(0, 5, 40, 40, r=10)
    f.track(6, 6 + more, 36, 40, after=m)
    f.track(6, frames - 1, 50, 40, after=m)
    return f, m


def test_a_daughter_that_vanishes_again_is_no_division():
    f, m = _brief(core.MIN_DAUGHTER_FRAMES - 1)
    kept, cut = f.filter()
    assert [c["reason"] for c in cut] == ["a daughter vanishes again"]
    # the short-lived one is cut off although she is nearer; the other goes on
    left = [e["SPOT_TARGET_ID"] for e in kept if e["SPOT_SOURCE_ID"] == m]
    assert [f.spots[i]["POSITION_X"] for i in left] == [50]
    assert _brief(core.MIN_DAUGHTER_FRAMES)[0].filter()[1] == []


def test_a_division_at_the_end_of_the_movie_is_kept():
    # the daughters cannot be followed for longer: that is no sign against them
    assert _brief(1, frames=8)[0].filter()[1] == []


def test_a_daughter_that_divides_soon_is_not_short_lived():
    f = _Film()
    m = f.track(0, 5, 40, 40, r=10)
    a = f.track(6, 6, 30, 40, after=m)
    f.track(6, 19, 50, 40, after=m)
    f.track(7, 19, 25, 40, after=a)
    f.track(7, 19, 36, 40, after=a)
    assert f.filter()[1] == []


def test_a_division_into_three_keeps_the_two_daughters_nearest_the_mother():
    f = _Film()
    m = f.track(0, 5, 40, 40)
    for x, y in ((50, 40), (28, 40), (40, 70)):
        f.track(6, 19, x, y, after=m)
    kept, cut = f.filter()
    assert [c["reason"] for c in cut] == ["third daughter"]
    assert f.spots[cut[0]["daughter"]]["POSITION_Y"] == 70 and len(kept) == 46


def test_a_division_is_found_whichever_way_its_edges_point():
    f, m = _brief(0)
    f.edges = [
        {"SPOT_SOURCE_ID": e["SPOT_TARGET_ID"], "SPOT_TARGET_ID": e["SPOT_SOURCE_ID"]}
        for e in f.edges
    ]
    kept, cut = f.filter()
    assert len(cut) == 1 and cut[0]["mother"] == m


def test_the_cell_diameter_is_the_median_equivalent_diameter():
    import numpy as np

    m = np.zeros((60, 60), np.uint16)
    m[0:10, 0:10] = 1  # 100 px
    m[20:30, 20:30] = 2  # 100 px
    m[40:44, 40:44] = 3  # 16 px
    d = core.median_cell_diameter([m, np.zeros_like(m)])
    assert abs(d - 2 * np.sqrt(100 / np.pi)) < 1e-9
    with pytest.raises(ValueError, match="no cells"):
        core.median_cell_diameter([np.zeros((5, 5), np.uint16)])


class _FakeLinker:
    """Stands in for _link_tables: records the tracker settings, returns fixed tables."""

    def __init__(self, tables):
        self.tables, self.kw = tables, None

    def __call__(self, masks, imgs, session_kw, j=None):
        import copy

        self.kw = dict(session_kw)
        if j is not None:
            j["frames_linked"] = len(masks)
        return copy.deepcopy(self.tables)


def _run_job(ct_module, monkeypatch, masks, tables, **params):
    import numpy as np

    trk = _FakeLinker(tables)
    monkeypatch.setattr(ct_module, "_link_tables", trk)

    class H:
        async def get_service(self, sid):
            return object()

    t = ct_module.CellTracker()
    t._hypha, t._store = H(), None
    it = iter(masks)

    async def seg(*a, **k):
        return next(it)

    monkeypatch.setattr(t, "_segment_frame", seg)
    p = {"tracker": "lap", "max_link_distance": 12.0, "max_frame_gap": 2}
    p.update(allow_splitting=True)
    p.update(params)
    j = {
        "job_id": "job-x",
        "owner": "u",
        "owner_hash": "h",
        "state": "queued",
        "phase": "queued",
        "model_id": "m",
        "model_runner": ct_module.MODEL_RUNNER_ID,
        "model_spec": None,
        "n_frames": len(masks),
        "frames_segmented": 0,
        "frames_linked": 0,
        "params": p,
        "_images": [np.full(m.shape, 10, np.uint16) for m in masks],
    }
    t._jobs["job-x"] = j
    run(t._run("job-x", save_inputs=False))
    assert j["state"] == "completed", j.get("error")
    return j, trk


def _fixture_masks():
    # disc masks matching the fixture's spots: one label per spot, at its position
    import numpy as np

    tb = _fixture("link12_div40")
    nf = 1 + max(int(s["FRAME"]) for s in tb["spots"])
    masks = [np.zeros((220, 220), np.uint16) for _ in range(nf)]
    yy, xx = np.indices((220, 220))
    for s in tb["spots"]:
        y, x = s["POSITION_Y"], s["POSITION_X"]
        masks[int(s["FRAME"])][(yy - y) ** 2 + (xx - x) ** 2 <= 9] = s["LABEL_ID"]
    return masks


def test_with_the_division_search_off_the_tracker_is_called_as_before(
    ct_module, monkeypatch
):
    j, trk = _run_job(
        ct_module,
        monkeypatch,
        _fixture_masks(),
        _fixture("link12_div40"),
        division_search=False,
    )
    assert trk.kw == {
        "tracker": "lap",
        "max_link_distance": 12.0,
        "max_frame_gap": 2,
        "allow_splitting": True,
    }
    assert "division_search" not in j
    assert j["summary"]["n_divisions"] == 5  # the tracker's tables, untouched


def test_a_run_from_before_1_4_0_has_no_division_search(ct_module, monkeypatch):
    # a resumed job saved by 1.3.0 has no division_search key in its params
    j, trk = _run_job(
        ct_module, monkeypatch, _fixture_masks(), _fixture("link12_div40")
    )
    assert "splitting_max_distance" not in trk.kw and "division_search" not in j


def test_with_the_division_search_on_the_radius_comes_from_the_cell_size(
    ct_module, monkeypatch
):
    monkeypatch.setattr(core, "DIVISION_RADIUS_PER_DIAMETER", 4.0)
    masks, tables = _fixture_masks(), _fixture("link12_div40")
    d = core.median_cell_diameter(masks)
    seen = []
    real = core.filter_divisions

    def spy(spots, edges, m):
        seen.append(m)
        kept, cut = real(spots, edges, m)
        return kept[:-1], cut + [{"reason": "test"}]

    monkeypatch.setattr(core, "filter_divisions", spy)
    j, trk = _run_job(ct_module, monkeypatch, masks, tables, division_search=True)
    assert trk.kw["splitting_max_distance"] == pytest.approx(4.0 * d)
    ds = j["division_search"]
    assert ds["cell_diameter_px"] == pytest.approx(d) and ds["division_factor"] == 4.0
    assert (ds["swallow_frames"], ds["min_daughter_frames"]) == (10, 2)
    # the filter sees the run's own masks, and what it takes out is out of the result
    assert len(seen) == 1 and all((a == b).all() for a, b in zip(seen[0], masks))
    assert ds["divisions_found"] == 5 and ds["divisions_cut"] >= 1
    assert len(j["_segments"]) > 0


@pytest.mark.parametrize(
    "tracker,split", [("kalman", True), ("simple_lap", True), ("lap", False)]
)
def test_the_division_search_needs_lap_with_divisions(ct_module, tracker, split):
    import numpy as np

    t = _tracker(ct_module, FakeHypha(missing=True))  # refused before any call
    c = _ctx("user-a")
    d = run(t.create_dataset(name="x", context=c))["dataset_id"]
    run(
        t.add_frames(
            dataset_id=d,
            files=[
                {"name": "t.npy", "data": _npy_bytes(np.zeros((3, 64, 64), np.uint16))}
            ],
            context=c,
        )
    )
    with pytest.raises(ValueError, match="division_search needs tracker 'lap'"):
        run(
            t.start_tracking(
                dataset_id=d,
                model_id="m",
                tracker=tracker,
                max_link_distance=25.0,
                max_frame_gap=2,
                allow_splitting=split,
                division_search=True,
                context=c,
            )
        )
    assert t._jobs == {} and t._hypha.calls == []


def test_the_page_sends_the_division_search_only_when_it_is_ticked():
    import os
    import re

    here = os.path.dirname(os.path.abspath(__file__))
    page = open(os.path.join(here, "frontend", "index.html")).read()
    box = re.search(r'<input type="checkbox" id="divSearchChk"[^>]*>', page).group(0)
    assert "checked" not in box  # off unless the user ticks it
    sends = re.findall(r"args\.division_search\s*=", page)
    assert sends == ["args.division_search ="]
    assert 'if ($("divSearchChk").checked) args.division_search = true;' in page
    # the args object itself does not name it, so an unticked run sends 1.3.0's call
    args = re.search(r"const args = \{(.*?)\};", page, re.S).group(1)
    assert "division_search" not in args


def test_the_division_search_constants_are_the_fixed_ones():
    # Fixed before any scoring; changing them changes every division-search result.
    assert core.DIVISION_RADIUS_PER_DIAMETER == 1.0
    assert (core.SWALLOW_FRAMES, core.MIN_DAUGHTER_FRAMES) == (10, 2)


def _start_and_finish(ct_module, monkeypatch, **kw):
    # Through the public method: start_tracking -> the job's own task -> tracker.
    masks = _fixture_masks()
    trk = _FakeLinker(_fixture("link12_div40"))
    monkeypatch.setattr(ct_module, "_link_tables", trk)

    class H:
        async def get_service(self, sid):
            return object()

    t = ct_module.CellTracker()
    t._hypha, t._store = H(), None
    it = iter(masks)

    async def seg(*a, **k):
        return next(it)

    monkeypatch.setattr(t, "_segment_frame", seg)
    c = _ctx("user-a")
    stack = np.zeros((len(masks),) + masks[0].shape, np.uint16)

    async def go():
        d = (await t.create_dataset(name="x", context=c))["dataset_id"]
        await t.add_frames(
            dataset_id=d,
            files=[{"name": "t.npy", "data": _npy_bytes(stack)}],
            context=c,
        )
        r = await t.start_tracking(
            dataset_id=d,
            model_id="famous-fish",
            tracker="lap",
            max_link_distance=12.0,
            max_frame_gap=2,
            allow_splitting=True,
            model_runner=ct_module.MODEL_RUNNER_ID,
            context=c,
            **kw,
        )
        await t._job_tasks[r["job_id"]]
        return t._jobs[r["job_id"]]

    j = run(go())
    assert j["state"] == "completed", j.get("error")
    return j, trk


def test_start_tracking_with_the_division_search_reaches_the_tracker(
    ct_module, monkeypatch
):
    j, trk = _start_and_finish(ct_module, monkeypatch, division_search=True)
    d = j["division_search"]["cell_diameter_px"]
    assert trk.kw["splitting_max_distance"] == pytest.approx(
        core.DIVISION_RADIUS_PER_DIAMETER * d
    )
    assert j["params"]["division_search"] is True


def test_start_tracking_without_it_sends_the_1_3_0_call_and_record(
    ct_module, monkeypatch
):
    j, trk = _start_and_finish(ct_module, monkeypatch)
    assert trk.kw == {
        "tracker": "lap",
        "max_link_distance": 12.0,
        "max_frame_gap": 2,
        "allow_splitting": True,
    }
    assert j["params"] == {
        "tracker": "lap",
        "max_link_distance": 12.0,
        "max_frame_gap": 2,
        "allow_splitting": True,
    }
    assert "division_search" not in j


def test_the_results_zip_carries_the_division_search_record_only_when_on(
    ct_module, monkeypatch
):
    import io
    import json
    import zipfile

    def run_json(j):
        z = zipfile.ZipFile(io.BytesIO(ct_module._zip_results(j)))
        return json.loads(z.read("run.json"))

    off, _ = _start_and_finish(ct_module, monkeypatch)
    r = run_json(off)
    assert "division_search" not in r and "division_search" not in r["params"]
    on, _ = _start_and_finish(ct_module, monkeypatch, division_search=True)
    r = run_json(on)
    assert r["params"]["division_search"] is True
    assert r["division_search"] == on["division_search"]
    for k in ("cell_diameter_px", "division_radius_px", "swallow_frames"):
        assert r["division_search"][k] > 0
    assert set(r["division_search"]) >= {"divisions_found", "divisions_cut"}


@pytest.mark.parametrize("bad", ["no", 1, None])
def test_division_search_takes_only_true_or_false(ct_module, bad):
    t = _tracker(ct_module, FakeHypha(missing=True))
    c = _ctx("user-a")
    d = run(t.create_dataset(name="x", context=c))["dataset_id"]
    run(
        t.add_frames(
            dataset_id=d,
            files=[
                {"name": "t.npy", "data": _npy_bytes(np.zeros((3, 64, 64), np.uint16))}
            ],
            context=c,
        )
    )
    with pytest.raises(ValueError, match="division_search must be true or false"):
        run(
            t.start_tracking(
                dataset_id=d,
                model_id="m",
                tracker="lap",
                max_link_distance=25.0,
                max_frame_gap=2,
                allow_splitting=True,
                division_search=bad,
                context=c,
            )
        )
    assert t._jobs == {} and t._hypha.calls == []


def test_no_interpunct_anywhere_in_the_app():
    # The UI separates with commas and line breaks; U+00B7 reads as noise in figures.
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    hits = []
    for root, _, names in os.walk(here):
        for n in names:
            path = os.path.join(root, n)
            try:
                text = open(path, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            # built from parts, so this file does not match itself
            needles = (
                chr(0xB7),
                "\\" + "u00b7",
                "&" + "middot;",
                "&#" + "183;",
                "&#" + "xb7;",
            )
            for needle in needles:
                if needle in text:
                    hits.append((os.path.relpath(path, here), needle))
    assert hits == []


def test_an_opened_run_puts_its_own_settings_in_the_panel():
    # Opening a past run shows that run's settings, never the page defaults.
    import os
    import re

    here = os.path.dirname(os.path.abspath(__file__))
    page = open(os.path.join(here, "frontend", "index.html")).read()
    open_job = re.search(r"async function openJob\(jobId\) \{(.*?)\n\}", page, re.S)
    assert open_job and "showRunSettings(job);" in open_job.group(1)
    fn = re.search(r"function showRunSettings\(j\) \{(.*?)\n\}", page, re.S)
    assert fn
    body = fn.group(1)
    for needle in (
        '$("trackerSel").value = p.tracker',
        '$("linkDist").value = p.max_link_distance',
        '$("frameGap").value = p.max_frame_gap',
        '$("splitChk").checked = !!p.allow_splitting',
        '$("divSearchChk").checked = !!p.division_search',
        '$("runnerSvc").value = j.model_runner',
        "sel.value = j.model_id",
        "ds.division_radius_px",
        "divisionRule(ds)",
    ):
        assert needle in body, needle
    assert 'id="runSettingsNote"' in page
    # the model is chosen from the run's model alone: a check of the live selection would keep
    # "Other" (and its old id) when a run made with a listed model is opened after an unlisted one
    assert "if (sel.value" not in body
    assert "if (listed) { sel.value = j.model_id;" in body


def test_the_opened_run_note_goes_away_on_an_edit_or_a_new_run():
    import os
    import re

    here = os.path.dirname(os.path.abspath(__file__))
    page = open(os.path.join(here, "frontend", "index.html")).read()
    ids = re.search(r"const SETTING_IDS = \[(.*?)\];", page).group(1)
    for i in (
        "modelSel",
        "otherModel",
        "runnerSvc",
        "trackerSel",
        "linkDist",
        "frameGap",
        "splitChk",
        "divSearchChk",
    ):
        assert f'"{i}"' in ids, i
        assert f'id="{i}"' in page, i
    assert (
        'for (const ev of ["input", "change"]) $(id).addEventListener(ev, hideRunSettingsNote);'
        in page
    )
    run = re.search(
        r'\$\("runBtn"\).onclick = async \(\) => \{(.*?)\n\};', page, re.S
    ).group(1)
    assert "hideRunSettingsNote();" in run


# ------------------------------------- linking inside this app (1.5.0)
def test_the_app_links_in_its_own_replica_and_calls_no_tracker_service(ct_module):
    # 1.4.0 linked through a second app; this one must not look any service up
    # for the linking, so a run needs only the Model Runner service.
    import inspect

    src = inspect.getsource(ct_module.CellTracker._run)
    assert "get_service" not in src and "_svc(" in src
    assert src.count("self._svc(") == 1  # the Model Runner only
    assert not hasattr(ct_module, "TRACKER_ID")


def test_the_in_app_linker_gives_the_trackers_own_tables(ct_module):
    # _link_tables against the tracker code driven directly: the same tables,
    # value for value, after the JSON round trip the tables took back from the
    # separate app.
    import json
    import export
    from tracking import TrackerParams, TrackingSession

    masks = _fixture_masks()
    imgs = [np.full(m.shape, 10, np.uint16) for m in masks]
    kw = {
        "tracker": "lap",
        "max_link_distance": 12.0,
        "max_frame_gap": 2,
        "allow_splitting": True,
        "splitting_max_distance": 40.0,
    }
    j = {"frames_linked": 0}
    got = ct_module._link_tables(masks, imgs, kw, j)
    s = TrackingSession(TrackerParams(**kw))
    for t, m in enumerate(masks):
        s.add_frame(m, t, imgs[t])
    want = json.loads(json.dumps(export.tables(s, 1.0, 1.0)))
    for k in ("spots", "edges", "tracks", "segments"):
        assert got[k] == want[k], k
    assert j["frames_linked"] == len(masks) and j["phase"] == "solving tracks"
    assert sum(t["NUMBER_SPLITS"] for t in got["tracks"]) == 5


def test_a_run_links_for_real_without_a_tracker_service(ct_module, monkeypatch):
    # The whole job path with the real linker: segment (stubbed) -> link -> finish.
    masks = _fixture_masks()
    t = ct_module.CellTracker()

    class H:
        async def get_service(self, sid):
            assert sid == ct_module.MODEL_RUNNER_ID, sid
            return object()

    t._hypha, t._store = H(), None
    it = iter(masks)

    async def seg(*a, **k):
        return next(it)

    monkeypatch.setattr(t, "_segment_frame", seg)
    j = {
        "job_id": "job-x",
        "owner": "u",
        "owner_hash": "h",
        "state": "queued",
        "phase": "queued",
        "model_id": "m",
        "model_runner": ct_module.MODEL_RUNNER_ID,
        "model_spec": None,
        "n_frames": len(masks),
        "frames_segmented": 0,
        "frames_linked": 0,
        "params": {
            "tracker": "lap",
            "max_link_distance": 12.0,
            "max_frame_gap": 2,
            "allow_splitting": True,
            "division_search": True,
        },
        "_images": [np.full(m.shape, 10, np.uint16) for m in masks],
    }
    t._jobs["job-x"] = j
    run(t._run("job-x", save_inputs=False))
    assert j["state"] == "completed", j.get("error")
    assert j["frames_linked"] == len(masks)
    assert j["summary"]["n_tracks"] >= 1 and j["_res_track"]


# ------------------------------------------------ optional calibration (1.5.0)
def test_a_calibration_is_only_what_was_given_and_must_be_positive():
    assert core.check_calibration(None, None) is None
    assert core.check_calibration("", None) is None
    assert core.check_calibration(0.65, None) == {"pixel_size_um": 0.65}
    assert core.check_calibration(None, 5) == {"frame_interval_min": 5.0}
    for bad in (0, -1, float("nan"), float("inf"), "x", True):
        with pytest.raises(ValueError, match="positive number"):
            core.check_calibration(bad, None)
        with pytest.raises(ValueError, match="positive number"):
            core.check_calibration(None, bad)


def test_calibrated_tracks_convert_each_feature_by_what_it_measures():
    row = {
        "TRACK_ID": 3,
        "NUMBER_SPOTS": 5,
        "NUMBER_SPLITS": 1,
        "TRACK_DURATION": 4.0,
        "TRACK_START": 2.0,
        "TRACK_STOP": 6.0,
        "TRACK_DISPLACEMENT": 10.0,
        "TRACK_X_LOCATION": 100.0,
        "TRACK_Y_LOCATION": 50.0,
        "TOTAL_DISTANCE_TRAVELED": 20.0,
        "TRACK_MEAN_SPEED": 5.0,
        "TRACK_MAX_SPEED": 8.0,
        "TRACK_MIN_SPEED": 1.0,
        "TRACK_MEDIAN_SPEED": 4.0,
        "CONFINEMENT_RATIO": 0.5,
    }
    both = core.calibrate_rows(
        [row], "tracks", {"pixel_size_um": 0.5, "frame_interval_min": 10.0}
    )[0]
    assert both["TRACK_DISPLACEMENT_um"] == 5.0
    assert both["TOTAL_DISTANCE_TRAVELED_um"] == 10.0
    assert both["TRACK_X_LOCATION_um"] == 50.0
    assert both["TRACK_DURATION_min"] == 40.0 and both["TRACK_START_min"] == 20.0
    assert both["TRACK_MEAN_SPEED_um_per_min"] == pytest.approx(0.25)
    assert both["TRACK_MAX_SPEED_um_per_min"] == pytest.approx(0.4)
    # counts, ids and ratios keep their names and values
    for k in ("TRACK_ID", "NUMBER_SPOTS", "NUMBER_SPLITS", "CONFINEMENT_RATIO"):
        assert both[k] == row[k]
    assert "TRACK_DISPLACEMENT" not in both and "TRACK_MEAN_SPEED" not in both
    # only a pixel size: distances in um, times stay in frames, speed in um per frame
    px = core.calibrate_rows([row], "tracks", {"pixel_size_um": 0.5})[0]
    assert px["TRACK_MEAN_SPEED_um_per_frame"] == 2.5 and px["TRACK_DURATION"] == 4.0
    # only a frame interval: speed in px per min
    dt = core.calibrate_rows([row], "tracks", {"frame_interval_min": 10.0})[0]
    assert dt["TRACK_MEAN_SPEED_px_per_min"] == 0.5 and dt["TRACK_DISPLACEMENT"] == 10.0
    assert row["TRACK_DISPLACEMENT"] == 10.0  # the pixel row itself is untouched


def test_calibrated_cells_convert_lengths_and_area_and_add_the_time():
    row = {
        "frame": 3,
        "label": 7,
        "area": 100,
        "centroid_y": 10.0,
        "centroid_x": 20.0,
        "bbox_y0": 5,
        "equivalent_diameter": 11.28,
        "eccentricity": 0.5,
        "mean_intensity": 42.0,
    }
    c = core.calibrate_rows(
        [row], "cells", {"pixel_size_um": 0.5, "frame_interval_min": 2.0}
    )[0]
    assert c["area_um2"] == 25.0 and c["centroid_x_um"] == 10.0
    assert c["equivalent_diameter_um"] == pytest.approx(5.64)
    assert c["time_min"] == 6.0 and c["frame"] == 3
    # pixel indices, shape ratios and intensities are not lengths
    assert (
        c["bbox_y0"] == 5 and c["eccentricity"] == 0.5 and c["mean_intensity"] == 42.0
    )
    assert list(c)[:3] == ["frame", "time_min", "label"]


def _finished_job(t, calibration=None):
    j = {
        "job_id": "job-c",
        "owner": "user-a",
        "state": "completed",
        "model_id": "m",
        "params": {"tracker": "lap"},
        "frame_names": ["t0"],
        "stats": {},
        "_tracks": [
            {
                "TRACK_ID": 1,
                "NUMBER_SPOTS": 2,
                "TRACK_MEAN_SPEED": 4.0,
                "TRACK_DURATION": 1.0,
            }
        ],
        "_cells": [
            {"frame": 0, "label": 1, "area": 4, "centroid_y": 1.0, "centroid_x": 2.0}
        ],
        "_segments": [],
        "_ctc": [np.zeros((2, 2), np.uint16)],
        "_res_track": "1 0 0 0\n",
    }
    if calibration:
        j["calibration"] = calibration
    t._jobs["job-c"] = j
    return j


def test_get_table_gives_calibrated_tables_only_for_a_calibrated_run(
    ct_module, monkeypatch
):
    t = ct_module.CellTracker()
    j = _finished_job(t)

    async def done(job_id, uid):
        return j

    monkeypatch.setattr(t, "_done", done)
    c = _ctx("user-a")
    px = run(t.get_table(job_id="job-c", name="tracks.csv", units="px", context=c))
    assert px.splitlines()[0] == "TRACK_ID,NUMBER_SPOTS,TRACK_MEAN_SPEED,TRACK_DURATION"
    with pytest.raises(ValueError, match="no calibration"):
        run(
            t.get_table(
                job_id="job-c", name="tracks.csv", units="calibrated", context=c
            )
        )
    with pytest.raises(ValueError, match="units must be"):
        run(t.get_table(job_id="job-c", name="tracks.csv", units="um", context=c))
    j["calibration"] = {"pixel_size_um": 0.5, "frame_interval_min": 2.0}
    cal = run(
        t.get_table(job_id="job-c", name="tracks.csv", units="calibrated", context=c)
    )
    assert cal.splitlines() == [
        "TRACK_ID,NUMBER_SPOTS,TRACK_MEAN_SPEED_um_per_min,TRACK_DURATION_min",
        "1,2,1.0,2.0",
    ]
    cells = run(
        t.get_table(job_id="job-c", name="cells.csv", units="calibrated", context=c)
    )
    assert (
        cells.splitlines()[0]
        == "frame,time_min,label,area_um2,centroid_y_um,centroid_x_um"
    )
    # the pixel table is the same as for a run without a calibration
    assert (
        run(t.get_table(job_id="job-c", name="tracks.csv", units="px", context=c)) == px
    )


def test_the_zip_adds_calibrated_tables_and_the_pixel_ones_stay(ct_module):
    import json
    import zipfile

    t = ct_module.CellTracker()
    plain = zipfile.ZipFile(io.BytesIO(ct_module._zip_results(_finished_job(t))))
    assert not any(n.startswith("calibrated/") for n in plain.namelist())
    assert "calibration" not in json.loads(plain.read("run.json"))
    cal = {"pixel_size_um": 0.5}
    z = zipfile.ZipFile(io.BytesIO(ct_module._zip_results(_finished_job(t, cal))))
    assert {"calibrated/tracks.csv", "calibrated/cells.csv"} <= set(z.namelist())
    assert z.read("tracks.csv") == plain.read("tracks.csv")
    assert z.read("cells.csv") == plain.read("cells.csv")
    assert json.loads(z.read("run.json"))["calibration"] == cal
    assert b"area_um2" in z.read("calibrated/cells.csv")


def test_start_tracking_records_a_calibration_only_when_given(ct_module, monkeypatch):
    j, _ = _start_and_finish(ct_module, monkeypatch)
    assert "calibration" not in j  # a run without one has 1.4.0's record
    j, _ = _start_and_finish(
        ct_module, monkeypatch, pixel_size_um=0.65, frame_interval_min=None
    )
    assert j["calibration"] == {"pixel_size_um": 0.65}
    assert "calibration" in ct_module._public(
        j
    )  # get_job and the stored record carry it
    with pytest.raises(ValueError, match="positive number"):
        _start_and_finish(ct_module, monkeypatch, pixel_size_um=-1.0)


def test_the_page_sends_a_calibration_only_when_one_is_typed():
    import os
    import re

    here = os.path.dirname(os.path.abspath(__file__))
    page = open(os.path.join(here, "frontend", "index.html")).read()
    for i in ("pixelSize", "frameInterval"):
        box = re.search(rf'<input type="number" id="{i}"[^>]*>', page).group(0)
        assert "value=" not in box  # empty unless the user types one
    args = re.search(r"const args = \{(.*?)\};", page, re.S).group(1)
    assert "pixel_size_um" not in args and "frame_interval_min" not in args
    assert "if (cal.pixel_size_um) args.pixel_size_um = cal.pixel_size_um;" in page
    assert (
        "if (cal.frame_interval_min) args.frame_interval_min = cal.frame_interval_min;"
        in page
    )
    ids = re.search(r"const SETTING_IDS = \[(.*?)\];", page).group(1)
    assert '"pixelSize"' in ids and '"frameInterval"' in ids


def test_the_page_offers_speed_and_displacement_and_names_no_second_app():
    import os
    import re

    here = os.path.dirname(os.path.abspath(__file__))
    page = open(os.path.join(here, "frontend", "index.html")).read()
    # per-cell measures the user picks, speed and displacement among the defaults
    assert re.search(r'const shown = new Set\(\["speed", "displacement",', page)
    assert 'id="measureChecks"' in page and 'id="trackMeasureSel"' in page
    for k in ("TRACK_MEAN_SPEED", "TRACK_DISPLACEMENT", "TOTAL_DISTANCE_TRAVELED"):
        assert f'["{k}",' in page
    assert "get_tracks_table" in page
    # units: the switch appears only for a calibrated run
    assert '$("unitRow").hidden = !c;' in page
    assert "trackmate-tracker" not in page.lower()
    assert "TrackMate" in page  # its algorithm is credited


def test_two_runs_never_link_at_the_same_time(ct_module, monkeypatch):
    # The memory budget counts ONE linking run; a second waits for the first.
    import threading
    import time as _t

    masks = _fixture_masks()
    state = {"now": 0, "max": 0}
    lock = threading.Lock()

    def slow(m, imgs, kw, j=None):
        with lock:
            state["now"] += 1
            state["max"] = max(state["max"], state["now"])
        _t.sleep(0.3)
        with lock:
            state["now"] -= 1
        return _fixture("link12_div40")

    monkeypatch.setattr(ct_module, "_link_tables", slow)
    t = ct_module.CellTracker()

    class H:
        async def get_service(self, sid):
            return object()

    t._hypha, t._store = H(), None

    async def seg(mr, model_id, img, spec, runner):
        return masks[int(img.flat[0])]

    monkeypatch.setattr(t, "_segment_frame", seg)

    def job(jid):
        return {
            "job_id": jid,
            "owner": "u",
            "owner_hash": "h",
            "state": "queued",
            "phase": "queued",
            "model_id": "m",
            "model_runner": ct_module.MODEL_RUNNER_ID,
            "model_spec": None,
            "n_frames": len(masks),
            "frames_segmented": 0,
            "frames_linked": 0,
            "params": {
                "tracker": "lap",
                "max_link_distance": 12.0,
                "max_frame_gap": 2,
                "allow_splitting": True,
            },
            "_images": [np.full(m.shape, i, np.uint16) for i, m in enumerate(masks)],
        }

    for jid in ("job-a", "job-b"):
        t._jobs[jid] = job(jid)

    async def both():
        await asyncio.gather(t._run("job-a", False), t._run("job-b", False))

    run(both())
    assert [t._jobs[k]["state"] for k in ("job-a", "job-b")] == ["completed"] * 2
    assert state["max"] == 1


def test_a_calibrated_track_duration_is_first_to_last_detection_not_a_frame_count():
    # 12 frames at 30 min span 330 min, not 12 x 30 = 360
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    page = open(os.path.join(here, "frontend", "index.html")).read()
    assert "median(tracksTable.map(t => Number(t.TRACK_DURATION))) * tScale()" in page
    assert "median(s.track_durations_frames || []) * tScale()" not in page
    assert (
        '["Track duration (median, frames)", median(s.track_durations_frames || []).toFixed(0)]'
        in page
    )


# ------------------------------------------- 1.5.1: axis orders, a failed run
def _echo_runner():
    """A Model Runner whose model returns its own input."""

    class MR:
        async def infer(self, model_id, inputs, return_download_url):
            self.sent = next(iter(inputs.values()))
            return "r1"

        async def get_infer_status(self, **k):
            return {
                "state": "completed",
                "completed_at": 1,
                "result": {"o": self.sent.astype(np.float32)},
            }

    return MR()


def _rdf04(axes, shape):
    return {
        "name": "echo",
        "inputs": [{"name": "i", "axes": axes, "data_type": "float32", "shape": shape}],
        "outputs": [
            {
                "name": "o",
                "axes": axes,
                "data_type": "float32",
                "shape": {
                    "reference_tensor": "i",
                    "scale": [1.0] * 4,
                    "offset": [0.0] * 4,
                },
            }
        ],
    }


@pytest.mark.parametrize("tiled", [False, True])
@pytest.mark.parametrize("axes", ["bcyx", "byxc", "bxyc", "bcxy"])
def test_cells_come_back_in_place_for_every_axis_order(monkeypatch, axes, tiled):
    # 1.5.0 took the last two input axes for y and x: a full frame of a channels-last
    # model was refused as too large, and an x-before-y output came back transposed.
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    one = {"b": 1, "c": 1}
    if tiled:
        shape = [one.get(a, 256) for a in axes]
    else:
        shape = {
            "min": [one.get(a, 16) for a in axes],
            "step": [0 if a in one else 16 for a in axes],
        }
    spec = core.spec_from_rdf("echo", _rdf04(axes, shape))
    assert ("tile" in spec) is tiled
    frame = np.zeros((600, 900), np.float32)
    for y, x in ((40, 700), (300, 150), (560, 860)):  # wide blobs, not on a diagonal
        frame[y - 10 : y + 10, x - 20 : x + 20] = 1
    lab = run(core.segment_frame(_echo_runner(), "echo", frame, spec, "hypha.example"))
    assert lab.shape == frame.shape and lab.max() == 3
    assert np.array_equal(lab > 0, frame > 0)


@pytest.mark.parametrize("axes", [["batch", "y", "x", "channel"], None])
def test_a_foreground_boundary_output_is_read_in_the_models_axis_order(axes):
    fg = np.zeros((40, 60), np.float32)
    fg[5:20, 10:50] = 1
    out = np.stack([fg, np.zeros_like(fg)])[None]  # (b, c, y, x)
    if axes:
        out = np.moveaxis(out, 1, -1)
    spec = {"name": "m", "kind": "fg_boundary", "output_axes": axes}
    lab = core.output_to_labels(out, spec, fg.shape)
    assert lab.max() == 1 and lab[12, 30] == 1 and lab[30, 30] == 0


def test_the_size_limit_still_refuses_for_a_channels_last_model(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    spec = dict(_LABELS_SPEC, axes=["batch", "y", "x", "channel"], dtype="float32")
    big = np.zeros((1, 256, 256, 3), np.float64)  # 1.5 MB for an 8x8 frame
    with pytest.raises(core.ResultRefused, match="larger than"):
        run(
            core.segment_frame(
                _inline_runner(big), "m", np.zeros((8, 8)), spec, "hypha.example"
            )
        )


def test_a_failed_run_stops_calling_the_model_runner(ct_module, monkeypatch):
    # 1.5.0: gather raised at the first failed frame, and the other frames went on
    # calling (and retrying) for a run that nobody could collect.
    t = ct_module.CellTracker()
    t._store = None
    calls, stopped = [], []

    async def svc(_):
        return "MR"

    async def seg(mr, model_id, img, spec, runner):
        calls.append(int(img.flat[0]))
        if len(calls) == 1:
            await asyncio.sleep(0.01)  # the frames sent with it are under way
            raise RuntimeError("Model Runner failed 3 times")
        try:
            await asyncio.sleep(0.2)
        except asyncio.CancelledError:
            await asyncio.sleep(0.05)  # a frame that is slow to stop
            stopped.append(1)
            raise
        return np.zeros((8, 8), np.uint16)

    monkeypatch.setattr(t, "_svc", svc)
    monkeypatch.setattr(t, "_segment_frame", seg)
    n = 40
    t._jobs["job-f"] = {
        "job_id": "job-f",
        "owner": "u",
        "owner_hash": "h",
        "state": "queued",
        "phase": "queued",
        "model_id": "m",
        "model_runner": ct_module.MODEL_RUNNER_ID,
        "model_spec": None,
        "n_frames": n,
        "frames_segmented": 0,
        "frames_linked": 0,
        "params": {},
        "_images": [np.full((8, 8), i, np.uint16) for i in range(n)],
    }

    async def go():
        await t._run("job-f", False)
        at_end, stopped_at_end = len(calls), len(stopped)
        await asyncio.sleep(0.5)  # long enough for the other frames to start
        return at_end, stopped_at_end

    at_end, stopped_at_end = run(go())
    assert t._jobs["job-f"]["state"] == "failed"
    assert "failed 3 times" in str(t._jobs["job-f"]["error"])
    assert len(calls) == at_end <= ct_module.SEG_CONCURRENCY + 1
    # the frames under way had stopped before the run was reported as failed
    assert stopped_at_end == at_end - 1 > 0


def _steps(*names, **clip):
    return {
        "inputs": [
            {
                "preprocessing": [
                    {"id": n, "kwargs": clip if n == "clip" else {}} for n in names
                ]
            }
        ]
    }


REPAIRED = _steps("ensure_dtype", "scale_range", "clip", "ensure_dtype", min=-1.0)
UNREPAIRED = _steps("ensure_dtype", "scale_range", "ensure_dtype")


def test_the_repair_of_a_package_is_read_from_its_steps():
    assert core.clips_after_scaling(REPAIRED)
    old = {"inputs": [{"preprocessing": [{"name": "scale_range"}]}]}
    assert not core.clips_after_scaling(old)
    old["inputs"][0]["preprocessing"].append({"name": "clip", "kwargs": {"min": -1}})
    assert core.clips_after_scaling(old)  # format 0.4
    for rdf in (
        UNREPAIRED,
        _steps("clip", "scale_range", min=0.0),  # before the scaling: no repair
        _steps("scale_range", "clip", max=1.0),  # only from above: no repair
        {"inputs": []},
        {},
        None,
        "x",
    ):
        assert not core.clips_after_scaling(rdf), rdf


@pytest.mark.parametrize(
    "model, rdf, way",
    [
        ("passionate-bug", REPAIRED, "first"),
        ("famous-sheep", REPAIRED, "first"),
        ("passionate-bug", UNREPAIRED, "copies"),
        ("passionate-bug", None, "copies"),  # the description cannot be read
        ("idealistic-eagle", REPAIRED, None),  # Cellpose-SAM: always copies
        ("micro-sam-like", REPAIRED, None),  # any other model with three channels too
    ],
)
def test_one_filled_channel_only_for_a_repaired_package(
    ct_module, monkeypatch, model, rdf, way
):
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    sent, asked = [], []

    class MR:
        async def infer(self, model_id, inputs, return_download_url):
            sent.append(next(iter(inputs.values())))
            return "r1"

        async def get_infer_status(self, **k):
            out = sent[-1][:, :1].astype(np.float32)
            return {"state": "completed", "completed_at": 1, "result": {"labels": out}}

        async def get_model_rdf(self, model_id):
            asked.append(model_id)
            if rdf is None:
                raise ConnectionError("away")
            return rdf

    async def svc(_):
        return MR()

    monkeypatch.setattr(ct_module, "SEG_CONCURRENCY", 1)
    t = ct_module.CellTracker()
    monkeypatch.setattr(t, "_svc", svc)
    t._store = store.JobStore(SlowArrayBackend(), root="r")
    jid = "job-dddddddddddd"
    _stored_job(t, "user-a", jid, n=3, side=16, state="running")
    ha = store.owner_hash("user-a")
    frame = np.zeros((256, 256), np.uint16)
    frame[20:40, 30:60] = 1
    meta = run(t._store.get_meta(ha, jid))
    meta.update(
        model_id=model,
        model_runner=ct_module.MODEL_RUNNER_ID,
        model_spec=dict(
            core.MODEL_SPECS.get(model) or core.MODEL_SPECS["passionate-bug"],
            name=model,
        ),
        params={
            "tracker": "lap",
            "max_link_distance": 12.0,
            "max_frame_gap": 2,
            "allow_splitting": True,
        },
    )
    run(t._store.put_meta(ha, meta))
    run(t._store.put_inputs(ha, jid, [frame] * 3))

    async def go():
        await t._resume_stale()
        await t._job_tasks[jid]

    run(go())
    j = t._jobs[jid]
    assert j["state"] == "completed", j.get("error")
    assert len(sent) == 3 and all(x.shape == (1, 3, 256, 256) for x in sent)
    for x in sent:
        assert np.array_equal(x[0, 0], frame)
        for c in (1, 2):
            assert np.array_equal(x[0, c], frame * (way != "first"))
    assert j["model_spec"].get("gray") == way  # kept in the record of the run
    assert asked == ([model] if way else [])  # asked once a run, not once a frame


def test_a_run_stored_by_1_5_0_resumes_with_the_models_output_axes(
    ct_module, monkeypatch
):
    # The deploy of a new version restarts the app, which resumes unfinished runs from
    # their stored record. One written by 1.5.0 has no output axes.
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    rdf = _rdf04("bxyc", [1, 256, 256, 1])
    mr = _echo_runner()

    async def get_model_rdf(model_id):
        return rdf

    mr.get_model_rdf = get_model_rdf

    async def svc(_):
        return mr

    t = ct_module.CellTracker()
    monkeypatch.setattr(t, "_svc", svc)
    t._store = store.JobStore(SlowArrayBackend(), root="r")
    jid = "job-cccccccccccc"
    _stored_job(t, "user-a", jid, n=2, side=16, state="running")
    ha = store.owner_hash("user-a")
    frame = np.zeros((600, 900), np.uint16)
    for y, x in ((40, 700), (300, 150), (560, 860)):
        frame[y - 10 : y + 10, x - 20 : x + 20] = 1
    old = dict(core.spec_from_rdf("echo", rdf), name="echo")
    del old["output_axes"]
    meta = run(t._store.get_meta(ha, jid))
    meta.update(
        model_id="echo",
        model_runner=ct_module.MODEL_RUNNER_ID,
        model_spec=old,
        params={
            "tracker": "lap",
            "max_link_distance": 12.0,
            "max_frame_gap": 2,
            "allow_splitting": True,
        },
    )
    run(t._store.put_meta(ha, meta))
    run(t._store.put_inputs(ha, jid, [frame, frame]))

    async def go():
        await t._resume_stale()
        await t._job_tasks[jid]

    run(go())
    j = t._jobs[jid]
    assert j["state"] == "completed", j.get("error")
    assert j["model_spec"]["output_axes"] == ["batch", "x", "y", "channel"]
    for m in j["_masks"]:
        assert m.max() == 3 and np.array_equal(np.asarray(m) > 0, frame > 0)


def test_an_x_first_output_of_another_shape_is_refused_not_guessed():
    spec = {
        "name": "m",
        "kind": "labels",
        "output_axes": ["batch", "x", "y", "channel"],
    }
    with pytest.raises(core.ResultRefused, match="transposed"):
        core.output_to_labels(np.ones((8, 8), np.uint16), spec, (8, 8))
    # y before x: leading axes may be dropped, as before
    spec["output_axes"] = ["batch", "channel", "y", "x"]
    assert core.output_to_labels(np.ones((8, 8), np.uint16), spec, (8, 8)).max() == 1


# ------------------------------------------- consent by name, storage that was away
def _meta(i, oh, now):
    return {
        "job_id": f"job-{i:012x}",
        "owner_hash": oh,
        "state": "completed",
        "dataset": f"film {i}",
        "n_frames": 7,
        "submitted_at": now - 9000 + i,
        "completed_at": now - 8000 + i,
    }


def test_consent_covers_only_the_runs_it_names(ct_module):
    t, oh = _with_runs(ct_module, 21)
    t._hypha = FakeHypha()
    c = _ctx("user-a")
    jobs = run(t.list_jobs(context=c))
    named = [j["job_id"] for j in jobs if j["removed_by_next_run"]]
    new = "job-000000000001"

    async def go(finishes, names):
        ds = (await t.create_dataset(name="new", context=c))["dataset_id"]
        img = _tif(np.ones((40, 40), np.uint16))
        await t.add_frames(ds, [{"name": "a.tif", "data": img}], context=c)
        if finishes:  # another run finishes during the upload
            await t._store.put_meta(oh, _meta(21, oh, time.time()))
        out = await t.start_tracking(
            ds,
            model_id="passionate-bug",
            model_runner=ct_module.MODEL_RUNNER_ID,
            tracker="lap",
            max_link_distance=25.0,
            max_frame_gap=2,
            allow_splitting=True,
            remove_runs=names,
            context=c,
        )
        t._job_tasks[out["job_id"]].cancel()
        return t._jobs[out["job_id"]]["_removes"]

    with pytest.raises(ValueError, match=new):
        run(go(True, named))
    assert len(run(t._store.list_metas(oh))) == 22  # nothing went
    assert sorted(run(go(False, named + [new]))) == named + [new]


def test_the_question_is_whole_with_many_runs_and_long_names(ct_module):
    t, oh = _with_runs(ct_module, 25)
    for m in run(t._store.list_metas(oh)):
        run(t._store.put_meta(oh, {**m, "dataset": "x" * 250}))
    agreed, asked = [], 0
    while True:
        try:
            gone = run(t._runs_that_go(oh, agreed))
            break
        except ValueError as e:
            text = ct_module._user_error(e)
        assert text.endswith("to remove_runs."), text
        named = re.findall(r"job-[0-9a-f]{12}", text)
        assert named and not set(named) & set(agreed)
        agreed, asked = agreed + named, asked + 1
    assert asked == 2 and sorted(gone) == sorted(agreed) and len(gone) == 5


def _seg_fail(ct_module, monkeypatch, exc, calls):
    t, clock, real = ct_module.CellTracker(), [0.0], asyncio.sleep

    async def sleep(s):
        clock[0] += s
        await real(0)

    async def svc(sid):
        return mr

    t._svc = svc
    monkeypatch.setattr(ct_module.asyncio, "sleep", sleep)
    monkeypatch.setattr(time, "time", lambda: clock[0])

    class R(_UploadRunner):
        async def get_upload_url(self, file_type):
            calls.append(1)
            raise exc

    mr = R()
    mr.shape = (1, 1, 1000, 1000)
    with pytest.raises(RuntimeError) as e:
        run(t._segment_frame(mr, "m", np.ones((1000, 1000), np.uint16), dict(_UP_SPEC)))
    return ct_module._user_error(e.value)


def test_message_when_the_address_never_comes(ct_module, monkeypatch):
    calls = []
    m = _seg_fail(ct_module, monkeypatch, asyncio.TimeoutError(), calls)
    print("\nMESSAGE", repr(m), len(calls))
    assert "upload" in m


def test_failed_run_of_the_outage_is_released(ct_module):
    t = ct_module.CellTracker()
    oh = store.owner_hash("user-a")
    big = 900 * 2**20
    im = [np.ones((8, 8), np.uint16)]
    for k, st in (("job-aaaaaaaaaaaa", "failed"), ("job-bbbbbbbbbbbb", "cancelled")):
        t._jobs[k] = {
            "job_id": k,
            "owner": "user-a",
            "owner_hash": oh,
            "state": "queued",
            "phase": "",
            "model_id": "m",
            "model_runner": "x/y",
            "model_spec": None,
            "n_frames": 1,
            "frames_segmented": 0,
            "params": {},
            "mem_bytes": big,
            "_images": im,
        }

        async def svc(s, st=st):
            raise (
                asyncio.CancelledError()
                if st == "cancelled"
                else RuntimeError("no runner")
            )

        t._svc = svc
        run(t._run(k, save_inputs=True))
        assert t._jobs[k]["state"] == st
    assert "_images" not in t._jobs["job-aaaaaaaaaaaa"]  # freed during the outage
    t._store = store.JobStore(MemBackend(), root="r")
    run(t._store_held_jobs())
    t._trim_cache()
    print(
        "\nHELD",
        {k: (j["state"], j.get("_stored"), "_images" in j) for k, j in t._jobs.items()},
        "room for 100 MB:",
        t._make_room(100 * 2**20),
    )
    assert t._make_room(100 * 2**20)


def test_a_held_run_that_fails_to_save_once_is_tried_again(ct_module, monkeypatch):
    t = ct_module.CellTracker()
    oh = store.owner_hash("user-a")
    im = [np.ones((8, 8), np.uint16)]
    k = "job-bbbbbbbbbbbb"
    t._jobs[k] = {
        "job_id": k,
        "owner": "user-a",
        "owner_hash": oh,
        "state": "completed",
        "_images": im,
        "_masks": im,
        "_ctc": im,
        "_cells": [],
        "_tracks": [],
        "_segments": [],
        "_ctc_tracks": [],
        "_res_track": "",
    }
    kept = store.JobStore(MemBackend(), root="r")
    real_put = kept.put_inputs
    n = []

    async def put(*a):
        n.append(1)
        if len(n) == 1:
            raise RuntimeError("503")
        return await real_put(*a)

    kept.put_inputs = put

    async def open_store():
        t._store = kept
        return True

    monkeypatch.setattr(t, "_open_store", open_store)
    real = asyncio.sleep
    naps = []

    async def sleep(s):
        naps.append(s)
        if len(naps) > 8:
            raise asyncio.CancelledError
        await real(0)

    monkeypatch.setattr(ct_module.asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        run(t._resume_loop())
    print("\nTRIES", len(n), "stored", t._jobs[k].get("_stored"))
    assert t._jobs[k].get("_stored")


def test_own_running_job_is_listed_without_storage(ct_module):
    t = ct_module.CellTracker()
    oh = store.owner_hash("user-a")
    k = "job-cccccccccccc"
    t._jobs[k] = {
        "job_id": k,
        "owner": "user-a",
        "owner_hash": oh,
        "state": "running",
        "submitted_at": 1,
    }
    assert run(t.get_job(job_id=k, context=_ctx("user-a")))["state"] == "running"
    run(t.list_jobs(context=_ctx("user-a")))


def test_storage_comes_back_in_the_middle(ct_module, monkeypatch):
    masks = _fixture_masks()
    t = ct_module.CellTracker()
    oh = store.owner_hash("user-a")
    kept = store.JobStore(MemBackend(), root="r")

    async def svc(s):
        return object()

    t._svc = svc
    it = iter(masks)
    n = []

    async def seg(*a, **k):
        n.append(1)
        if len(n) == 2:
            t._store = kept
            await t._store_held_jobs()
            await t._resume_stale()
        return next(it)

    monkeypatch.setattr(t, "_segment_frame", seg)
    k = "job-dddddddddddd"
    t._jobs[k] = {
        "job_id": k,
        "owner": "user-a",
        "owner_hash": oh,
        "state": "queued",
        "phase": "",
        "model_id": "m",
        "model_runner": ct_module.MODEL_RUNNER_ID,
        "model_spec": None,
        "n_frames": len(masks),
        "frames_segmented": 0,
        "frames_linked": 0,
        "submitted_at": time.time(),
        "dataset": "d",
        "frame_names": ["a"],
        "_removes": [],
        "params": {
            "tracker": "lap",
            "max_link_distance": 12.0,
            "max_frame_gap": 2,
            "allow_splitting": True,
        },
        "_images": [np.full(m.shape, 10, np.uint16) for m in masks],
    }
    run(t._run(k, save_inputs=True))
    assert t._jobs[k]["state"] == "completed", t._jobs[k]["error"]
    t._jobs.clear()
    d = run(t._done(k, "user-a"))
    assert len(d["_masks"]) == len(masks) == len(d["_images"])
    assert run(kept.list_pending()) == []


def test_the_description_fits_the_hypha_server():
    """A longer one registers no service: the app runs, but nobody can call it."""
    import yaml
    from pathlib import Path

    m = yaml.safe_load((Path(core.__file__).parent / "manifest.yaml").read_text())
    assert len(m["description"]) <= 1024


# ------------------------------------------- the list of runs reads each record once
def _counted(t):
    fetched, get = [], t._store.b.get

    async def counted(path):
        fetched.append(path)
        return await get(path)

    t._store.b.get = counted
    return fetched


@pytest.mark.parametrize("state,second", [("completed", 0), ("running", 16)])
def test_the_list_fetches_each_record_once(ct_module, state, second):
    t, oh = _with_runs(ct_module, 16, state=state)
    fetched, c = _counted(t), _ctx("user-a")
    first = run(t.list_jobs(context=c))
    assert len(first) == 16 and len(fetched) == 16  # was 32
    assert run(t.list_jobs(context=c)) == first and len(fetched) == 16 + second


def test_a_run_cancelled_here_that_completes_elsewhere_is_asked_about(ct_module):
    t, oh = _with_runs(ct_module, 1, state="cancelled")
    k, c = "job-000000000000", _ctx("user-a")
    assert run(t.list_jobs(context=c))[0]["state"] == "cancelled"
    other = store.JobStore(t._store.b, root=t._store.root)  # it still ran there
    record = {**run(other.get_meta(oh, k)), "state": "completed"}
    run(other.put_meta(oh, record))
    assert run(t.list_jobs(context=c))[0]["state"] == "completed"
    for i in range(1, 21):  # twenty newer ones
        new = {"job_id": f"job-{i:012x}", "completed_at": time.time() + i}
        run(other.put_meta(oh, {**record, **new}))
    with pytest.raises(ValueError, match=k):
        run(t._runs_that_go(oh, []))


def test_the_kept_records_follow_the_storage(ct_module):
    t, oh = _with_runs(ct_module, 3, state="running")
    s, k = t._store, [f"job-{i:012x}" for i in range(4)]

    def states():
        return {m["job_id"]: m["state"] for m in run(s.list_metas(oh))}

    assert set(states().values()) == {"running"}
    other = store.JobStore(s.b, root=s.root)  # a second instance on the same storage
    for i in (0, 3):
        done = {"job_id": k[i], "owner_hash": oh, "state": "completed"}
        run(other.put_meta(oh, done))
    now = states()
    assert (now[k[0]], now[k[3]], len(now)) == ("completed", "completed", 4)
    run(other.delete_job(oh, k[0]))
    assert k[0] not in states()
    run(s.delete_job(oh, k[3]))
    assert not s._completed.get((oh, k[3]))


def test_a_list_during_a_write_does_not_keep_the_old_record(ct_module):
    t, oh = _with_runs(ct_module, 1)
    s, put = t._store, t._store.b.put

    async def slow(path, data):
        await s.list_metas(oh)  # reads and keeps the record of before
        await put(path, data)

    s.b.put = slow
    m = {**run(s.get_meta(oh, "job-000000000000")), "dataset": "new"}
    run(s.put_meta(oh, m))
    assert run(s.list_metas(oh))[0]["dataset"] == "new"


def test_kept_records_belong_to_their_user_and_are_not_handed_out(ct_module):
    t, oh = _with_runs(ct_module, 1)
    s, k, two = t._store, "job-000000000000", store.owner_hash("user-b")
    run(s.put_meta(two, {"job_id": k, "state": "completed", "dataset": "of b"}))
    assert run(s.list_metas(oh))[0]["dataset"] == "film 0"
    got = run(s.list_metas(two))[0]
    assert got["dataset"] == "of b"
    got["dataset"] = "changed by the caller"
    assert run(s.list_metas(two))[0]["dataset"] == "of b"


def test_the_kept_records_are_bounded(ct_module, monkeypatch):
    monkeypatch.setattr(store, "KEPT_RECORDS", 5)
    t, oh = _with_runs(ct_module, 9)
    for _ in range(2):
        assert len(run(t._store.list_metas(oh))) == 9
    assert len(t._store._completed) == 5


# ----------------------------------------------- how often the app looks for a result
@pytest.mark.parametrize(
    "ready,by,most", [(3.0, 4.0, 4), (6.1, 7.1, 8), (119, 124, 41)]
)
def test_a_result_is_fetched_soon_after_it_is_ready(monkeypatch, ready, by, most):
    clock, asked = [0.0], []

    async def sleep(s):
        clock[0] += s

    class Runner:
        async def infer(self, **k):
            return "r"

        async def get_infer_status(self, **k):
            asked.append(clock[0])
            done = clock[0] >= ready
            return {"state": "completed" if done else "running", "result": {"y": "u"}}

    monkeypatch.setattr(asyncio, "sleep", sleep)
    monkeypatch.setattr(time, "time", lambda: clock[0])
    res = run(core._infer_once(Runner(), "m", {"x": np.zeros((2, 2))}))
    assert res == {"y": "u"} and asked[-1] <= by and len(asked) <= most


# --------------------------------------------------- frames and masks on the disk
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int32, np.float32])
def test_an_array_on_the_disk_is_the_same_array(dtype):
    import scratch

    a = (np.arange(60).reshape(5, 12) % 251).astype(dtype)
    for given in (a, a[:, ::2], a.T):  # also one that is not contiguous
        b = scratch.put(given)
        assert b.dtype == given.dtype and np.array_equal(b, given)
        assert np.array_equal(b[1:3], given[1:3]) and int(b.max()) == int(given.max())
        with pytest.raises(ValueError):
            b[0, 0] = 1


def test_a_file_on_the_disk_has_no_name_and_goes_with_its_last_use(
    monkeypatch, tmp_path
):
    import gc
    import os
    import scratch

    monkeypatch.setattr(scratch, "_dir", str(tmp_path))

    def mapped():
        with open("/proc/self/maps") as fh:
            return sum(str(tmp_path) in line for line in fh)

    b = scratch.put(np.ones((300, 300)))
    view = b[10:20]
    assert os.listdir(tmp_path) == [] and mapped() == 1
    del b
    gc.collect()
    assert mapped() == 1 and view.sum() == 3000  # a part of it is still in use
    del view
    gc.collect()
    assert mapped() == 0


def test_a_full_disk_is_said_before_anything_is_written(monkeypatch, tmp_path):
    import scratch

    monkeypatch.setattr(scratch, "_dir", str(tmp_path))
    monkeypatch.setattr(scratch, "free_bytes", lambda: scratch.KEEP_FREE_BYTES + 10)
    with pytest.raises(scratch.ScratchFull, match="no room for this film"):
        scratch.put(np.ones(100))


def test_the_computers_own_disk_comes_before_shared_storage(monkeypatch, tmp_path):
    import scratch

    monkeypatch.setattr(scratch, "_dir", None)
    monkeypatch.setattr(scratch, "_is_unsuited", lambda p: p == "/tmp")
    monkeypatch.delenv("CELL_TRACKER_SCRATCH", raising=False)
    assert scratch.folder() == "/var/tmp"
    monkeypatch.setattr(scratch, "_dir", None)
    monkeypatch.setenv("CELL_TRACKER_SCRATCH", str(tmp_path))
    assert scratch.folder() == str(tmp_path)


def test_uploaded_frames_and_results_are_not_held_in_memory(ct_module):
    import mmap

    def on_disk(a):
        while isinstance(a, np.ndarray):
            a = a.base
        return isinstance(a, (mmap.mmap, memoryview))

    t, c = ct_module.CellTracker(), _ctx("user-a")

    async def go():
        ds = (await t.create_dataset(name="film", context=c))["dataset_id"]
        film = _tif(np.ones((3, 40, 50), np.uint16), metadata={"axes": "TYX"})
        await t.add_frames(ds, [{"name": "a.tif", "data": film}], context=c)
        return list(t._datasets[ds]["frames"].values())

    frames = run(go())
    assert len(frames) == 3 and all(on_disk(a) for a in frames)
    s, oh = store.JobStore(MemBackend()), store.owner_hash("user-a")
    run(s.put_inputs(oh, "job-aaaaaaaaaaaa", frames))
    back = run(s.get_inputs(oh, "job-aaaaaaaaaaaa", ct_module._to_disk))
    assert all(on_disk(a) and np.array_equal(a, 1 + 0 * a) for a in back)


def test_files_that_are_still_arriving_have_a_limit_of_their_own(
    ct_module, monkeypatch
):
    monkeypatch.setattr(ct_module, "PARTS_BUDGET", 1000)
    t = ct_module.CellTracker()

    async def go():
        for who, name in (("user-a", "a.tif"), ("user-b", "b.tif")):
            c = _ctx(who)
            ds = (await t.create_dataset(name="f", context=c))["dataset_id"]
            await t.add_file_chunk(
                ds, name=name, index=0, total=2, data=b"x" * 600, context=c
            )

    with pytest.raises(ValueError, match="b.tif: .*too many large files at once"):
        run(go())


# ------------------------------------------------------- the suggested link distance
def _walk(step, area, n=6, frames=8, gap=120.0):
    """Cells on a wide grid that move ``step`` px a frame."""
    return [
        {
            "frame": t,
            "centroid_y": gap * i,
            "centroid_x": gap * k + step * t,
            "area": area,
        }
        for t in range(frames)
        for i in range(n)
        for k in range(n)
    ]


@pytest.mark.parametrize(
    "step,area,px",
    [(2.0, 200, 25), (20.0, 200, 60), (1.0, 1200, 60), (0.0, 12, 10), (55, 90, 100)],
    ids=["slow", "fast", "large cells", "never below 10", "never above 100"],
)
def test_the_suggestion_follows_step_and_size(step, area, px):
    h = core.suggest_link_distance(_walk(step, area, gap=400.0))
    assert h["px"] == px and h["step_95_px"] == step and h["steps"] == 7 * 36


def test_no_suggestion_from_too_little():
    assert core.suggest_link_distance([]) is None
    assert core.suggest_link_distance(_walk(3, 200, n=2, frames=3)) is None
    one = [c for c in _walk(3, 200, n=1, frames=30)]  # one cell: no second neighbour
    assert core.suggest_link_distance(one)["steps"] == 29


def test_crowded_cells_whose_steps_are_not_clear_do_not_count():
    near = _walk(4.0, 60, gap=9.0)  # the second neighbour is not twice as far
    h = core.suggest_link_distance(near)
    assert h["steps"] == 7 * 6  # only those at the edge, which have none behind them


@pytest.mark.parametrize("compressed", [False, True], ids=["one file a frame", "stack"])
def test_a_film_above_the_limit_is_told_the_limit_and_its_size(
    ct_module, monkeypatch, compressed
):
    monkeypatch.setattr(ct_module, "MAX_UPLOAD_BYTES_PER_USER", 4 * 2**20)
    t, c = ct_module.CellTracker(), _ctx("user-a")
    one = _tif(np.zeros((1024, 768), np.uint16))  # 1.5 MB

    async def go():
        ds = (await t.create_dataset(name="f", context=c))["dataset_id"]
        for i in range(2):
            await t.add_frames(ds, [{"name": f"t{i}.tif", "data": one}], context=c)
        stack = np.zeros((3, 1024, 768), np.uint16)
        how = {"compression": "zlib", "metadata": {"axes": "TYX"}}
        last = _tif(stack, **how) if compressed else one
        await t.add_frames(ds, [{"name": "t2.tif", "data": last}], context=c)

    with pytest.raises(ValueError) as e:
        run(go())
    text = str(e.value)
    assert "takes 4 MB" in text and "shorter parts" in text
    assert ("make it 8 MB" if compressed else "make it 4 MB") in text
    assert "Split it into several files" not in text


def test_uploads_that_broke_off_block_nobody(ct_module, monkeypatch):
    monkeypatch.setattr(ct_module, "PARTS_BUDGET", 1000)
    monkeypatch.setattr(ct_module, "PARTS_PER_USER", 700)
    monkeypatch.setattr(ct_module, "MAX_FILE_BYTES", 700)
    t = ct_module.CellTracker()

    async def chunk(who, name, size):
        c = _ctx(who)
        ds = (await t.create_dataset(name="f", context=c))["dataset_id"]
        await t.add_file_chunk(
            ds, name=name, index=0, total=2, data=b"x" * size, context=c
        )

    run(chunk("user-a", "a.tif", 600))
    with pytest.raises(ValueError, match="other files of yours are still arriving"):
        run(chunk("user-a", "a2.tif", 200))  # one user cannot take it all
    run(chunk("user-b", "b.tif", 300))
    with pytest.raises(ValueError, match="too many large files at once"):
        run(chunk("user-c", "c.tif", 300))
    for d in t._datasets.values():
        for p in d["parts"].values():
            p["at"] -= ct_module.PARTS_IDLE_S + 1
    run(chunk("user-c", "c.tif", 600))
    assert t._parts_bytes() == 600


def test_a_run_that_the_disk_cannot_hold_is_refused_at_the_start(
    ct_module, monkeypatch
):
    import scratch

    t, c = ct_module.CellTracker(), _ctx("user-a")
    t._hypha = FakeHypha()

    async def go():
        ds = (await t.create_dataset(name="f", context=c))["dataset_id"]
        img = _tif(np.ones((500, 500), np.uint8))
        await t.add_frames(ds, [{"name": "a.tif", "data": img}], context=c)
        room = scratch.KEEP_FREE_BYTES + 900_000  # its two masks need 1 MB
        monkeypatch.setattr(scratch, "free_bytes", lambda: room)
        await t.start_tracking(
            ds,
            model_id="passionate-bug",
            model_runner=ct_module.MODEL_RUNNER_ID,
            tracker="lap",
            max_link_distance=25.0,
            max_frame_gap=2,
            allow_splitting=True,
            context=c,
        )

    with pytest.raises(RuntimeError, match="try again in a few minutes"):
        run(go())
    assert not t._jobs


def test_a_run_waits_for_room_on_the_disk_instead_of_failing(ct_module, monkeypatch):
    import scratch

    t, jid = ct_module.CellTracker(), "job-aaaaaaaaaaaa"
    t._store = store.JobStore(MemBackend(), root="r")
    _stored_job(t, "user-a", jid, n=4, side=64, state="running")
    oh = store.owner_hash("user-a")
    monkeypatch.setattr(scratch, "free_bytes", lambda: 0)
    run(t._resume_stale())
    full = scratch.ScratchFull("no room")

    def put(a):  # the room was there at the check and gone at the write
        raise full

    monkeypatch.setattr(scratch, "free_bytes", lambda: 10**12)
    monkeypatch.setattr(ct_module, "_to_disk", put)
    run(t._resume_stale())
    assert jid not in t._jobs and t._reserved == 0
    assert run(t._store.get_meta(oh, jid))["state"] == "running"
    assert [p["job_id"] for p in run(t._store.list_pending())] == [jid]


def test_a_stack_is_added_whole_or_not_at_all(ct_module, monkeypatch):
    import scratch

    t, c, n = ct_module.CellTracker(), _ctx("user-a"), []

    def put(a):
        n.append(1)
        if len(n) == 3:
            raise scratch.ScratchFull("no room")
        return a

    monkeypatch.setattr(ct_module, "_to_disk", put)

    async def go():
        ds = (await t.create_dataset(name="f", context=c))["dataset_id"]
        film = _tif(np.ones((5, 40, 40), np.uint16), metadata={"axes": "TYX"})
        try:
            await t.add_frames(ds, [{"name": "a.tif", "data": film}], context=c)
        finally:
            assert t._datasets[ds]["frames"] == {}

    with pytest.raises(RuntimeError, match="no room"):
        run(go())


# ------------------------------------------------- a server that is away for a moment
def _outage(ct_module, monkeypatch, back_after, error):
    clock, asked = [0.0], []

    async def sleep(s):
        clock[0] += s

    async def segment(mr, *a, **k):
        asked.append(mr)
        if clock[0] < back_after:
            raise error
        return "mask"

    t = ct_module.CellTracker()

    async def svc(sid):
        return f"handle {len(asked)}"

    t._svc = svc
    monkeypatch.setattr(asyncio, "sleep", sleep)
    monkeypatch.setattr(time, "time", lambda: clock[0])
    monkeypatch.setattr(core, "segment_frame", segment)
    return t, asked, lambda: run(t._segment_frame("old", "m", np.ones((4, 4))))


LOST = Exception("Failed to send the request when calling method (x), error: WebSocket")


def test_a_run_waits_out_a_restart_of_the_server(ct_module, monkeypatch):
    t, asked, go = _outage(ct_module, monkeypatch, 300, LOST)
    assert go() == "mask"
    assert asked[0] == "old" and asked[-1] != "old"  # with a new handle
    n = len(asked)
    assert go() == "mask" and asked[n:] == [asked[n - 1]]  # the next frame has it too
    t, asked, go = _outage(ct_module, monkeypatch, 5000, LOST)
    with pytest.raises(RuntimeError, match="could not be reached for 15 minutes"):
        go()


def test_an_error_of_the_model_still_ends_after_three_times(ct_module, monkeypatch):
    t, asked, go = _outage(ct_module, monkeypatch, 5000, RuntimeError("bad input"))
    with pytest.raises(RuntimeError, match="failed 3 times: RuntimeError: bad input"):
        go()
    assert len(asked) == 3
    for e, away in (
        (ConnectionResetError("x"), True),
        (Exception("KeyError: 'Service not found: a/b@*'"), True),
        (Exception("CUDA out of memory"), False),
        (TimeoutError("m: no result after 1800s"), False),
    ):
        assert core.connection_lost(e) is away


# ------------------------------------------- an upload that stood still, or broke off
def _film_in_chunks(ct_module, t, c, pause=None):
    """Three files of ten frames, each in four chunks, as the page sends them."""
    films = [_tif(np.full((10, 60, 60), i, np.uint16)) for i in range(1, 4)]

    async def go():
        ds = (await t.create_dataset(name="f", context=c))["dataset_id"]
        for i, b in enumerate(films):
            k = -(-len(b) // 4)
            for q in range(4):
                if pause == (i, q):
                    for d in t._datasets.values():
                        for p in d["parts"].values():
                            p["at"] -= ct_module.PARTS_IDLE_S + 60
                r = await t.add_file_chunk(
                    ds,
                    name=f"part{i}.tif",
                    index=q,
                    total=4,
                    data=b[q * k : (q + 1) * k],
                    context=c,
                )
        return ds, r

    return go


def test_a_late_chunk_of_a_dropped_file_is_refused(ct_module):
    t, c = ct_module.CellTracker(), _ctx("user-a")
    ds, r = run(_film_in_chunks(ct_module, t, c)())
    assert r["n_frames"] == 30
    with pytest.raises(ValueError, match="part1.tif: .*Upload the film again"):
        run(_film_in_chunks(ct_module, t, c, pause=(1, 3))())
    ds = list(t._datasets)[-1]
    assert len(t._datasets[ds]["frames"]) == 10


@pytest.mark.parametrize("how", ["dropped", "still arriving"])
def test_a_film_with_a_hole_is_not_tracked(ct_module, how):
    t, c = ct_module.CellTracker(), _ctx("user-a")
    t._hypha = FakeHypha()

    async def go():
        ds = (await t.create_dataset(name="f", context=c))["dataset_id"]
        img = _tif(np.ones((40, 40), np.uint16))
        await t.add_frames(ds, [{"name": "a.tif", "data": img}], context=c)
        await t.add_file_chunk(
            ds, name="b.tif", index=0, total=2, data=img[:50], context=c
        )
        if how == "dropped":
            t._datasets[ds]["parts"]["b.tif"]["at"] -= ct_module.PARTS_IDLE_S + 1
            t._drop_idle_parts()
            assert not t._datasets[ds]["parts"]
        await t.start_tracking(
            ds,
            model_id="passionate-bug",
            model_runner=ct_module.MODEL_RUNNER_ID,
            tracker="lap",
            max_link_distance=25.0,
            max_frame_gap=2,
            allow_splitting=True,
            context=c,
        )

    with pytest.raises(ValueError, match="not complete: b.tif did not arrive whole"):
        run(go())
    assert not t._jobs


def test_a_new_try_replaces_the_upload_that_broke_off(ct_module, monkeypatch):
    monkeypatch.setattr(ct_module, "PARTS_PER_USER", 700)
    monkeypatch.setattr(ct_module, "MAX_FILE_BYTES", 700)
    t, a, b = ct_module.CellTracker(), _ctx("user-a"), _ctx("user-b")

    async def send(c, name="film.tif"):
        ds = (await t.create_dataset(name="f", context=c))["dataset_id"]
        await t.add_file_chunk(
            ds, name=name, index=0, total=2, data=b"x" * 600, context=c
        )

    run(send(a))
    run(send(b))
    run(send(a))  # pressed Run again: not refused, and it holds one file, not two
    assert t._parts_bytes("user-a") == 600 and t._parts_bytes("user-b") == 600


# ------------------------------------------------------- connections do not pile up
class _Link:
    opened, closed = 0, 0

    def __init__(self, error=None):
        type(self).opened += 1
        self.error, self.open, self.alive = error, True, error is None

    async def get_service(self, sid):
        if self.error:
            raise self.error
        return f"{sid} by {id(self)}"

    async def echo(self, data):
        if not self.alive:
            raise ConnectionError("closed")
        return data

    async def disconnect(self):
        type(self).closed += 1
        self.open = False


def _linked(ct_module, monkeypatch, first, later=None):
    import sys
    import types

    class Link(_Link):
        opened, closed = 0, 0

    rpc = types.ModuleType("hypha_rpc")

    async def connect_to_server(cfg):
        return Link(later)

    rpc.connect_to_server = connect_to_server
    monkeypatch.setitem(sys.modules, "hypha_rpc", rpc)
    t = ct_module.CellTracker()
    t._token = "x"
    t._hypha = Link(first)
    return t, Link


GONE = Exception("KeyError: 'Service not found: a/b@*'")


def test_a_runner_that_stays_away_opens_no_connection(ct_module, monkeypatch):
    t, Link = _linked(ct_module, monkeypatch, GONE)
    clock = [0.0]

    async def sleep(s):
        clock[0] += s

    async def lost(*a, **k):
        raise LOST

    monkeypatch.setattr(asyncio, "sleep", sleep)
    monkeypatch.setattr(time, "time", lambda: clock[0])
    monkeypatch.setattr(core, "segment_frame", lost)

    async def two():
        a = [t._segment_frame("old", "m", np.ones((4, 4))) for _ in range(2)]
        return await asyncio.gather(*a, return_exceptions=True)

    assert all("15 minutes" in str(e) for e in run(two()))
    assert (Link.opened, Link.closed) == (1, 0)


def test_a_dead_connection_is_replaced_and_closed(ct_module, monkeypatch):
    t, Link = _linked(ct_module, monkeypatch, ConnectionError("closed"))
    old, t._store = t._hypha, store.JobStore(store.S3Backend("old"), root="r")

    async def s3():
        return "new"

    monkeypatch.setattr(t, "_s3", s3)
    assert run(t._svc("a/b")).startswith("a/b by")
    assert (Link.opened, Link.closed) == (2, 1) and not old.open and t._hypha.open
    assert t._store.b.s3 == "new"  # the storage does not hold on to the old one


def test_calls_that_find_it_dead_together_open_one_connection(ct_module, monkeypatch):
    t, Link = _linked(ct_module, monkeypatch, ConnectionError("closed"))

    async def four():
        return await asyncio.gather(*[t._svc(f"a/{i}") for i in range(4)])

    assert len(run(four())) == 4
    assert (Link.opened, Link.closed) == (2, 1)


def test_a_service_that_hangs_does_not_cost_the_others_their_connection(
    ct_module, monkeypatch
):
    t, Link = _linked(ct_module, monkeypatch, asyncio.TimeoutError())
    t._hypha.alive = True  # the server answers; only this service does not
    with pytest.raises(asyncio.TimeoutError):
        run(t._svc("somebody/runner"))
    assert (Link.opened, Link.closed) == (1, 0)


@pytest.mark.parametrize("again", [(3,), (3, 3), (2, 3)])
def test_chunks_may_be_sent_again_also_the_last_one(ct_module, again):
    t, c = ct_module.CellTracker(), _ctx("user-a")
    b = _tif(np.full((10, 60, 60), 7, np.uint16), metadata={"axes": "TYX"})
    k = -(-len(b) // 4)

    async def go():
        ds = (await t.create_dataset(name="f", context=c))["dataset_id"]
        for q in (0, 1, 1, 2, 3) + again:
            r = await t.add_file_chunk(
                ds,
                name="film.tif",
                index=q,
                total=4,
                data=b[q * k : (q + 1) * k],
                context=c,
            )
        return ds, r

    ds, r = run(go())
    assert r["n_frames"] == 10 and r["received"] == 4
    t._check_whole(t._datasets[ds])  # start_tracking takes it


def test_a_dropped_file_that_is_then_sent_whole_is_not_missing(ct_module):
    t, c = ct_module.CellTracker(), _ctx("user-a")

    async def go():
        ds = (await t.create_dataset(name="f", context=c))["dataset_id"]
        img = _tif(np.ones((40, 40), np.uint16))
        await t.add_file_chunk(
            ds, name="b.tif", index=0, total=2, data=img[:50], context=c
        )
        t._datasets[ds]["parts"]["b.tif"]["at"] -= ct_module.PARTS_IDLE_S + 1
        t._drop_idle_parts()
        await t.add_frames(ds, [{"name": "b.tif", "data": img}], context=c)
        return t._datasets[ds]

    t._check_whole(run(go()))


def test_a_second_film_of_the_same_name_says_what_happened(ct_module):
    t, c = ct_module.CellTracker(), _ctx("user-a")

    async def go():
        for name in ("one", "two"):
            ds = (await t.create_dataset(name=name, context=c))["dataset_id"]
            await t.add_file_chunk(
                ds, name="film.tif", index=0, total=2, data=b"x", context=c
            )
        await t.add_file_chunk(
            list(t._datasets)[0],
            name="film.tif",
            index=1,
            total=2,
            data=b"x",
            context=c,
        )

    with pytest.raises(ValueError, match="newer upload of a file of this name began"):
        run(go())


def test_uploads_that_are_never_started_do_not_fill_the_disk(ct_module, monkeypatch):
    t = ct_module.CellTracker()
    img = _tif(np.ones((100, 100), np.uint16))  # 20 kB
    monkeypatch.setattr(ct_module, "DISK_BUDGET", 50_000)

    async def upload(who):
        c = _ctx(who)
        ds = (await t.create_dataset(name="f", context=c))["dataset_id"]
        await t.add_frames(ds, [{"name": "a.tif", "data": img}], context=c)
        return ds

    first, second = run(upload("user-a")), run(upload("user-b"))
    with pytest.raises(ValueError, match="holding too much data"):
        run(upload("user-c"))
    t._datasets[first]["used"] -= ct_module.UPLOAD_IDLE_S + 1
    run(upload("user-c"))
    assert first not in t._datasets and second in t._datasets


def test_a_storage_that_is_not_back_yet_is_moved_later(ct_module, monkeypatch):
    t, Link = _linked(ct_module, monkeypatch, ConnectionError("closed"))
    old, t._store = t._hypha, store.JobStore(store.S3Backend("old"), root="r")
    answers = [ConnectionError("no storage"), "new"]

    async def s3():
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(t, "_s3", s3)
    assert run(t._svc("a/b")).startswith("a/b by")  # the call itself goes through
    assert t._store.b.s3 == "old" and old.open
    run(t._retire())  # the next scan
    assert t._store.b.s3 == "new" and not old.open and not t._retired
    assert (Link.opened, Link.closed) == (2, 1)


def _handles(t, monkeypatch):
    """The storage handle of the connection that is in use when it is asked for."""
    gates = {}

    async def s3():
        now = t._hypha
        if now in gates:
            await gates[now].wait()
        return now

    monkeypatch.setattr(t, "_s3", s3)
    t._store = store.JobStore(store.S3Backend(t._hypha), root="r")
    return gates


def test_a_second_loss_while_the_first_connection_closes(ct_module, monkeypatch):
    t, Link = _linked(ct_module, monkeypatch, ConnectionError("closed"))
    _handles(t, monkeypatch)
    one, two, three = t._hypha, Link(), Link()

    async def go():
        closing, go_on = asyncio.Event(), asyncio.Event()

        async def slow():
            closing.set()
            await go_on.wait()
            one.open = False

        one.disconnect = slow
        t._retired.append(one)
        t._hypha = two  # connection 1 was lost while the storage was away
        scan = asyncio.create_task(t._retire())
        await closing.wait()
        t._retired.append(two)
        t._hypha = three  # and now connection 2, with the storage away again
        go_on.set()
        await scan
        # connection 2 still carries the storage: it must not have been closed
        assert t._store.b.s3 is two and two.open and t._retired == [two]
        await t._retire()  # the next scan

    run(go())
    assert t._store.b.s3 is three and three.open and not two.open and not one.open
    assert not t._retired


def test_a_late_answer_does_not_move_the_storage_back(ct_module, monkeypatch):
    t, Link = _linked(ct_module, monkeypatch, ConnectionError("closed"))
    gates = _handles(t, monkeypatch)
    one, two, three = t._hypha, Link(), Link()

    async def go():
        gates[two] = asyncio.Event()
        t._retired.append(one)
        t._hypha = two
        late = asyncio.create_task(t._retire())
        await asyncio.sleep(0)
        t._retired.append(two)
        t._hypha = three
        await t._retire()
        assert t._store.b.s3 is three
        gates[two].set()  # the storage answers for connection 2 only now
        await late

    run(go())
    assert t._store.b.s3 is three and three.open and not t._retired
    assert not one.open and not two.open


def test_a_storage_opened_on_a_lost_connection_is_not_used(ct_module, monkeypatch):
    t, Link = _linked(ct_module, monkeypatch, None)
    _handles(t, monkeypatch)
    t._store = None
    new, lose = Link(), [True]

    async def list_pending(self):
        if lose.pop() if lose else False:
            t._hypha = new  # lost and replaced while the storage is being opened
        return []

    monkeypatch.setattr(store.JobStore, "list_pending", list_pending)
    assert run(t._open_store()) is False and t._store is None
    assert run(t._open_store()) is True and t._store.b.s3 is new


def test_the_last_chunk_may_be_sent_again_at_the_limit_too(ct_module, monkeypatch):
    t, c = ct_module.CellTracker(), _ctx("user-a")
    b = _tif(np.full((10, 60, 60), 7, np.uint16), metadata={"axes": "TYX"})
    monkeypatch.setattr(ct_module, "MAX_UPLOAD_BYTES_PER_USER", len(b) + 2000)
    k = -(-len(b) // 4)

    async def go():
        ds = (await t.create_dataset(name="f", context=c))["dataset_id"]
        for q in (0, 1, 2, 3, 3):
            d = b[q * k : (q + 1) * k]
            r = await t.add_file_chunk(
                ds, name="f.tif", index=q, total=4, data=d, context=c
            )
        return r

    assert run(go())["n_frames"] == 10
