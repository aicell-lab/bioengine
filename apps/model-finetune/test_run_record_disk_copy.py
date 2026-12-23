"""The first run list after an idle stop must not download the whole history again.

The entry process stops when the app is idle. The next one used to start with an
empty memory and download every shared record, one after the other, before it could
answer: 269 s for 360 records on a production instance, against 3 s once warm.

The history is now also kept on the app's disk. The store's list stays the truth, so
these tests are as much about what the copy must NOT do as about what it saves.
"""

from __future__ import annotations

import asyncio
import json
import os
import stat

import pytest
from test_run_record_loop import APP, DIR, Instance, Store, sid

import training


@pytest.fixture()
def make(tmp_path, monkeypatch):
    monkeypatch.setenv(training.APPLICATION_ID_ENV, APP)
    monkeypatch.setattr(training, "sessions_root", training.sessions_root)
    monkeypatch.setattr(training, "session_dir", training.session_dir)

    def _make(store, name="a"):
        # Each instance gets a home of its own: the copy lies beside the sessions.
        (tmp_path / name).mkdir()
        instance = Instance(store, tmp_path / name / "sessions")
        instance.use()
        return instance

    return _make


def fill(store, n, status="COMPLETED"):
    for k in range(n):
        put(store, k, status)


def put(store, k, status):
    doc = {"session_id": sid(k), "status": {"status": status}}
    store.write(f"{DIR}/{sid(k)}.json", json.dumps(doc))


def statuses(records):
    return {k: v["status"]["status"] for k, v in records.items()}


async def test_a_NEW_PROCESS_downloads_NOTHING_from_an_unchanged_store(make):
    store = Store()
    fill(store, 360)
    a = make(store)
    first = await a.app._read_run_records()
    assert len(first) == len(store.reads) == 360
    store.reads.clear()
    listings = store.listings
    a.restart()
    assert await a.app._read_run_records() == first
    assert store.reads == [] and store.listings == listings + 1


async def test_only_what_CHANGED_since_is_downloaded(make):
    store = Store()
    fill(store, 20)
    a = make(store)
    await a.app._read_run_records()
    store.reads.clear()
    put(store, 3, "STOPPED")
    put(store, 20, "RUNNING")
    a.restart()
    got = statuses(await a.app._read_run_records())
    assert got[sid(3)] == "STOPPED" and got[sid(20)] == "RUNNING" and len(got) == 21
    assert sorted(store.reads) == [f"{DIR}/{sid(k)}.json" for k in (3, 20)]
    # and that is what the next process starts from
    store.reads.clear()
    a.restart()
    assert statuses(await a.app._read_run_records()) == got and store.reads == []


async def test_a_record_REMOVED_from_the_store_does_not_come_back(make):
    store = Store()
    fill(store, 5)
    a = make(store)
    await a.app._read_run_records()
    del store.files[f"{DIR}/{sid(2)}.json"]
    for _ in range(2):
        a.restart()
        assert sid(2) not in await a.app._read_run_records()


async def test_a_CHANGED_record_that_cannot_be_read_is_not_answered_from_the_copy(make):
    store = Store()
    fill(store, 5)
    a = make(store)
    await a.app._read_run_records()
    put(store, 2, "STOPPED")
    store.unreadable.add(f"{DIR}/{sid(2)}.json")
    a.restart()
    assert sid(2) not in await a.app._read_run_records()
    assert sid(2) in a.app._runs_unread


async def test_a_store_that_cannot_be_LISTED_is_not_answered_from_the_copy(make):
    store = Store()
    fill(store, 5)
    a = make(store)
    await a.app._read_run_records()
    store.list_fails = True
    a.restart()
    assert await a.app._read_run_records() is None


def _missing(path):
    path.unlink()


def _cut_short(path):
    path.write_text(path.read_text()[:-40])


def _empty(path):
    path.write_text("")


def _other_shape(path):
    path.write_text(json.dumps([1, 2]))


def _edited(key):
    def _apply(path):
        doc = json.loads(path.read_text())
        doc["for"][key] = "another"
        path.write_text(json.dumps(doc))

    return _apply


def _no_records(path):
    doc = json.loads(path.read_text())
    doc["records"] = {k: [*v[:2], "text"] for k, v in doc["records"].items()}
    path.write_text(json.dumps(doc))


@pytest.mark.parametrize(
    "damage",
    [
        _missing,
        _cut_short,
        _empty,
        _other_shape,
        _edited(0),
        _edited(1),
        _edited(2),
        _no_records,
    ],
    ids="missing cut-short empty other-shape layout artifact deployment text".split(),
)
async def test_a_copy_that_cannot_be_used_means_a_FULL_READ(make, damage):
    store = Store()
    fill(store, 12)
    a = make(store)
    first = await a.app._read_run_records()
    damage(training.run_record_cache_path())
    store.reads.clear()
    a.restart()
    assert await a.app._read_run_records() == first
    assert len(store.reads) == 12
    # repaired by that read
    store.reads.clear()
    a.restart()
    assert await a.app._read_run_records() == first and store.reads == []


async def test_TWO_READERS_after_a_start_download_the_history_ONCE(make):
    store = Store()
    fill(store, 30)
    a = make(store)
    one, two = await asyncio.gather(
        a.app._read_run_records(), a.app._read_run_records(max_age_s=0)
    )
    assert one == two and len(one) == 30
    assert len(store.reads) == 30


async def test_a_full_read_runs_a_FEW_downloads_at_a_time(make):
    store = Store()
    fill(store, 40)
    a = make(store)
    now = most = 0
    real = store.get

    async def _get(url):
        nonlocal now, most
        now += 1
        most = max(most, now)
        await asyncio.sleep(0.001)
        now -= 1
        return await real(url)

    store.get = _get
    assert len(await a.app._read_run_records()) == 40
    assert most == a.app.RUNS_READ_CONCURRENCY == 8


async def test_a_stop_HALFWAY_through_the_write_leaves_the_previous_copy(
    make, monkeypatch
):
    store = Store()
    fill(store, 4)
    a = make(store)
    await a.app._read_run_records()
    path = training.run_record_cache_path()
    before = path.read_bytes()

    def _dies(doc, f):
        f.write('{"for": [')
        raise OSError("no space left on device")

    monkeypatch.setattr(training.json, "dump", _dies)
    put(store, 4, "RUNNING")
    a.restart()
    assert len(await a.app._read_run_records()) == 5, "the listing still answers"
    assert path.read_bytes() == before
    assert [p for p in os.listdir(path.parent) if p.startswith(f".{path.name}")] == []


async def test_the_copy_is_private_and_is_not_taken_for_a_run(make):
    store = Store()
    fill(store, 2)
    a = make(store)
    await a.app._read_run_records()
    path = training.run_record_cache_path()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert list(a.root.iterdir()) == []


async def test_an_UNCHANGED_pass_does_not_write_the_copy(make, monkeypatch):
    store = Store()
    fill(store, 3)
    a = make(store)
    await a.app._read_run_records()
    saves = []
    monkeypatch.setattr(
        training, "save_run_record_cache", lambda *x: saves.append(x) or True
    )
    a.restart()
    for _ in range(3):
        await a.app._read_run_records()
    assert saves == []


async def test_a_full_read_asks_for_the_LINKS_in_a_few_calls(make):
    store = Store()
    fill(store, 250)
    a = make(store)
    assert len(await a.app._read_run_records()) == 250
    assert store.link_calls == 3


async def test_a_record_that_VANISHES_after_the_listing_does_not_lose_the_others(make):
    store = Store()
    fill(store, 6)
    a = make(store)
    real = store.list_files

    async def _list(**kwargs):
        page = await real(**kwargs)
        store.files.pop(f"{DIR}/{sid(2)}.json", None)
        return page

    store.list_files = _list
    got = await a.app._read_run_records()
    assert sorted(got) == [sid(k) for k in (0, 1, 3, 4, 5)]


# ── a store that stalls ──────────────────────────────────────────────────────


async def test_a_FRESH_copy_is_answered_while_the_sync_waits_for_the_store(make):
    store = Store()
    fill(store, 5)
    a = make(store)
    a.app.RUNS_CACHE_TTL_S = 30
    first = await a.app._read_run_records()
    released, waiting = asyncio.Event(), asyncio.Event()
    real = store.list_files

    async def _stalls(**kwargs):
        waiting.set()
        await released.wait()
        return await real(**kwargs)

    store.list_files = _stalls
    sync = asyncio.create_task(a.app._read_run_records(max_age_s=0))
    await asyncio.wait_for(waiting.wait(), 5)
    assert await asyncio.wait_for(a.app._read_run_records(), 1) == first
    assert not sync.done(), "the sync was still waiting"
    released.set()
    assert await sync == first


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "expired copy"])
async def test_readers_of_a_store_that_FAILS_share_ONE_failure(make, warm):
    store = Store()
    fill(store, 5)
    a = make(store)
    if warm:
        await a.app._read_run_records()
        a.app._runs_cache_at = 0.0
    calls = 0

    async def _times_out(**kwargs):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        raise TimeoutError

    store.list_files = _times_out
    got = await asyncio.gather(*(a.app._read_run_records() for _ in range(5)))
    assert got == [None] * 5 and calls == 1
    # and a failure is not kept: the next reader asks again
    assert await a.app._read_run_records() is None and calls == 2


async def test_a_caller_that_GIVES_UP_does_not_stop_the_refresh_for_the_others(make):
    store = Store()
    fill(store, 30)
    a = make(store)
    first = asyncio.create_task(a.app._read_run_records())
    second = asyncio.create_task(a.app._read_run_records())
    async with asyncio.timeout(5):
        while not store.reads:
            await asyncio.sleep(0)
    first.cancel()
    assert len(await second) == 30
    assert len(store.reads) == 30
    with pytest.raises(asyncio.CancelledError):
        await first


async def test_what_a_KILLED_write_left_behind_is_removed_later(make):
    store = Store()
    fill(store, 2)
    a = make(store)
    path = training.run_record_cache_path()
    old, young = (path.parent / f".{path.name}.{n}" for n in ("old", "young"))
    for left in (old, young):
        left.write_text("{")
    os.utime(old, (1.0, 1.0))
    await a.app._read_run_records()
    assert not old.exists()
    assert young.exists(), "another process may be writing it now"
    assert path.exists()
