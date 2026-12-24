"""Sharing the run history must not feed on itself.

A production instance kept rewriting all 329 of its unchanged run records, at about
28 commits a minute. It decided what to push from its own memory of what it had pushed, which
a restart empties, and it called a record "not shared" whenever the commit failed,
although the bytes were stored. More writes loaded the store, which failed more
commits, which caused more writes.

The store below has the behaviour measured on a throwaway artifact: an uploaded
file is readable at once, before any commit; the artifact has ONE stage flag, which
any commit clears; and a commit fails while any announced file is not uploaded yet.
"""

from __future__ import annotations

import asyncio
import json

import pytest

import entry
import training

APP = "model-finetune"
DIR = f"runs/{APP}"


class Store:
    def __init__(self):
        self.files, self.times, self.clock = {}, {}, 0.0
        self.staged, self.announced = False, set()
        self.commits = self.listings = 0
        self.uploads, self.reads, self.link_calls = [], [], 0
        self.commit_fails = False
        self.unreadable, self.list_fails = set(), False
        self.lose_uploads = False
        self.ignores_offset = False

    async def edit(self, artifact_id=None, stage=None):
        await asyncio.sleep(0)
        self.staged = True

    async def put_file(self, artifact_id=None, file_path=None):
        await asyncio.sleep(0)
        assert self.staged, "Artifact must be in staging mode."
        self.announced.add(file_path)
        return f"https://store.example/{file_path}"

    async def commit(self, artifact_id=None):
        await asyncio.sleep(0)
        self.commits += 1
        assert self.staged, "Artifact must be in staging mode to commit."
        for path in self.announced:
            if path not in self.files:
                raise FileNotFoundError(f"File '{path}' does not exist.")
        if self.commit_fails:
            raise TimeoutError("injected commit failure")
        self.staged, self.announced = False, set()

    async def list_files(self, artifact_id=None, dir_path="", limit=1000, offset=0):
        await asyncio.sleep(0)
        self.listings += offset == 0
        if self.list_fails:
            raise RuntimeError("cannot list")
        names = [p for p in sorted(self.files) if p.startswith(dir_path + "/")]
        out = [
            {
                "type": "file",
                "name": p.rsplit("/", 1)[1],
                "size": len(self.files[p]),
                "last_modified": self.times[p],
            }
            for p in names
        ]
        start = 0 if self.ignores_offset else offset
        return out[start : start + limit]

    async def get_file(self, artifact_id=None, file_path=None, silent=False):
        await asyncio.sleep(0)
        self.link_calls += 1
        if isinstance(file_path, str):
            return f"https://store.example/{file_path}"
        # As the server answers a list: all of them, or an error for all of them.
        for path in file_path:
            if path not in self.files:
                raise FileNotFoundError(path)
        return {path: f"https://store.example/{path}" for path in file_path}

    # -- the HTTP half --
    class _Reply:
        def __init__(self, code, text=""):
            self.status_code, self.text = code, text

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    async def put(self, url, content=None):
        await asyncio.sleep(0)
        path = url.split("example/")[1]
        self.uploads.append(path)
        if not self.lose_uploads:
            self.write(path, content.decode())
        return self._Reply(200)

    async def get(self, url):
        await asyncio.sleep(0)
        path = url.split("example/")[1]
        self.reads.append(path)
        if path in self.unreadable:
            return self._Reply(503)
        if path not in self.files:
            return self._Reply(404)
        return self._Reply(200, self.files[path])

    def write(self, path, text):
        self.clock += 1.0
        self.files[path], self.times[path] = text, self.clock

    def status(self, sid):
        return json.loads(self.files[f"{DIR}/{sid}.json"])["status"]


def sid(k):
    return f"2026-11-25-12{k // 60:02d}{k % 60:02d}-{k:08x}"


class Instance:
    """One running copy of the app, with its own disk and the shared store."""

    def __init__(self, store, root):
        root.mkdir(exist_ok=True)
        self.store, self.root = store, root
        self.app = self._fresh()

    def _fresh(self):
        cls = entry.EntryApp.func_or_class
        app = cls.__new__(cls)
        app.RUNS_RETRY_DELAY_S = 0
        app.RUNS_CACHE_TTL_S = 0
        app._http = self.store

        async def _am():
            return self.store

        app._runs_artifact_manager = _am
        return app

    def restart(self):
        self.app = self._fresh()

    def plant(self, k, at=1000.0, **status):
        d = self.root / sid(k)
        d.mkdir(exist_ok=True)
        doc = {"status": "COMPLETED", "updated_at": at, **status}
        (d / "status.json").write_text(json.dumps(doc))
        (d / "training_params.json").write_text(json.dumps({"n_epochs": 1}))

    def use(self):
        training.sessions_root = lambda: self.root
        training.session_dir = lambda s: self.root / s

    async def sync(self):
        self.use()
        return await self.app._sync_run_records()


@pytest.fixture()
def make(tmp_path, monkeypatch):
    monkeypatch.setenv(training.APPLICATION_ID_ENV, APP)
    # Restored by monkeypatch after the test; `Instance.use` swaps them freely.
    monkeypatch.setattr(training, "sessions_root", training.sessions_root)
    monkeypatch.setattr(training, "session_dir", training.session_dir)
    return lambda store, name="a": Instance(store, tmp_path / name)


# ── the two reported causes ──────────────────────────────────────────────────


async def test_a_RESTART_with_nothing_changed_writes_NOTHING(make):
    store = Store()
    a = make(store)
    for k in range(30):
        a.plant(k)
    assert (await a.sync())["pushed"] == 30
    before = store.commits, len(store.uploads), store.listings
    a.restart()
    counts = await a.sync()
    assert counts == {"pushed": 0, "unchanged": 30, "failed": 0}
    after = store.commits, len(store.uploads), store.listings
    assert after == (before[0], before[1], before[2] + 1), "one listing, no write"


async def test_after_a_FAILED_COMMIT_stored_records_are_not_pushed_again(make):
    store = Store()
    a = make(store)
    for k in range(30):
        a.plant(k)
    store.commit_fails = True
    assert (await a.sync())["pushed"] == 30, "stored, whatever the commit said"
    uploads = len(store.uploads)
    for _ in range(3):
        await a.sync()
    a.restart()
    await a.sync()
    assert len(store.uploads) == uploads == 30


async def test_many_records_share_ONE_commit_and_a_backlog_is_capped(make):
    store = Store()
    a = make(store)
    a.app.RUNS_MAX_PER_PASS = 20
    for k in range(50):
        a.plant(k)
    assert await a.sync() == {
        "pushed": 20,
        "unchanged": 0,
        "failed": 0,
        "waiting": 30,
    }
    assert store.commits == 1
    await a.sync()
    await a.sync()
    assert store.commits == 3 and len(store.files) == 50


async def test_the_LOOP_lists_the_store_once_per_pass(make, monkeypatch):
    store = Store()
    a = make(store)
    a.plant(0)
    a.use()
    a.app.RUNS_SYNC_INTERVAL_S = 0
    passes, real = [], a.app._sync_run_records

    async def _counted():
        if len(passes) == 3:
            raise asyncio.CancelledError
        passes.append(1)
        return await real()

    a.app._sync_run_records = _counted
    with pytest.raises(asyncio.CancelledError):
        await a.app._runs_sync_loop()
    assert store.listings == 3


# ── what counts as shared ────────────────────────────────────────────────────


async def test_a_read_back_that_FAILS_is_not_a_match_and_BACKS_OFF(make, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(entry.time, "monotonic", lambda: now[0])
    store = Store()
    a = make(store)
    a.plant(0)
    path = f"{DIR}/{sid(0)}.json"
    store.unreadable = {path}
    assert await a.sync() == {"pushed": 0, "unchanged": 0, "failed": 1}

    async def _attempts(minutes):
        start = len(store.uploads) + len(store.reads)
        for _ in range(minutes):
            now[0] += 60
            await a.sync()
        return len(store.uploads) + len(store.reads) - start

    first, later = await _attempts(10), await _attempts(60)
    assert 0 < first <= 4, first
    assert later <= 4, "an hour of failure must cost a handful of requests"
    # The store recovers: found to match, and never uploaded a second time.
    store.unreadable = set()
    now[0] += 3601
    assert (await a.sync())["failed"] == 0
    assert store.uploads == [path]


async def test_an_upload_that_was_LOST_is_retried_and_not_called_shared(
    make, monkeypatch
):
    now = [0.0]
    monkeypatch.setattr(entry.time, "monotonic", lambda: now[0])
    store = Store()
    a = make(store)
    a.plant(0)
    store.lose_uploads = True
    assert (await a.sync())["pushed"] == 0
    store.lose_uploads = False
    assert (await a.sync())["pushed"] == 0, "not due yet"
    now[0] += 121
    assert (await a.sync())["pushed"] == 1


async def test_one_failing_record_does_not_hold_back_the_others(make):
    store = Store()
    a = make(store)
    a.plant(0)
    await a.sync()
    a.restart()
    store.unreadable = {f"{DIR}/{sid(0)}.json"}
    a.plant(1)
    assert await a.sync() == {"pushed": 1, "unchanged": 0, "failed": 1}
    assert store.uploads.count(f"{DIR}/{sid(0)}.json") == 1, "unread, so untouched"


async def test_an_unread_record_is_left_alone_however_LONG_the_pass_takes(
    make, monkeypatch
):
    """Reading a long history from a slow store can outlast the retry delay, so
    the delay alone does not keep an unread record from being overwritten."""
    store = Store()
    a, b = make(store, "a"), make(store, "b")
    b.plant(0, at=9.0, status="COMPLETED")
    await b.sync()
    a.plant(0, at=5.0, status="TRAINING")
    store.unreadable = {f"{DIR}/{sid(0)}.json"}
    now = [0.0]

    def _slow_clock():
        now[0] += 1000.0
        return now[0]

    monkeypatch.setattr(entry.time, "monotonic", _slow_clock)
    assert await a.sync() == {"pushed": 0, "unchanged": 0, "failed": 1}
    assert store.status(sid(0))["status"] == "COMPLETED"


@pytest.mark.parametrize("how", ["list_fails", "ignores_offset"])
async def test_a_store_that_cannot_be_listed_whole_is_not_written_to(make, how):
    store = Store()
    a = make(store)
    a.plant(0)
    await a.sync()
    a.restart()
    a.plant(1)
    setattr(store, how, True)
    assert (await a.sync())["pushed"] == 0
    assert len(store.uploads) == 1
    setattr(store, how, False)
    assert (await a.sync())["pushed"] == 1


@pytest.mark.parametrize("read_before", [False, True])
async def test_a_file_that_is_not_a_record_is_replaced(make, read_before):
    """Also when this replica holds a good copy from before the file went bad: its
    cache must not vouch for a file it has just read and found broken."""
    store = Store()
    a = make(store)
    a.plant(0)
    if read_before:
        await a.sync()
        await a.sync()
        a.app._runs_pushed = {}
    store.write(f"{DIR}/{sid(0)}.json", "{not json")
    assert (await a.sync())["pushed"] == 1
    assert store.status(sid(0))["status"] == "COMPLETED"


async def test_a_record_found_in_the_store_stays_DELETED_when_deleted_there(make):
    """Found to match after a restart counts as shared, as pushing it does. So an
    operator who removes a run from the shared history does not see it return."""
    store = Store()
    a = make(store)
    a.plant(0)
    await a.sync()
    a.restart()
    await a.sync()
    del store.files[f"{DIR}/{sid(0)}.json"]
    assert (await a.sync())["pushed"] == 0
    assert store.files == {}


# ── two instances, one store ─────────────────────────────────────────────────


async def test_TWO_INSTANCES_lose_nothing_and_settle(make):
    """Different runs on each, one run on both, pushing at the same time."""
    store = Store()
    a, b = make(store, "a"), make(store, "b")
    for k in range(20):
        a.plant(k)
        b.plant(100 + k)
    a.plant(500, at=5.0, status="TRAINING")
    b.plant(500, at=9.0, status="COMPLETED")

    # Both batches in flight at once, over the one stage flag they share.
    def _records(inst):
        inst.use()
        return {d.name: training.run_record(d.name) for d in inst.root.iterdir()}

    ra, rb = _records(a), _records(b)
    rb.pop(sid(500))
    await asyncio.gather(a.app._share_run_records(ra), b.app._share_run_records(rb))
    for _ in range(3):
        await a.sync()
        await b.sync()
    for k in range(20):
        assert f"{DIR}/{sid(k)}.json" in store.files
        assert f"{DIR}/{sid(100 + k)}.json" in store.files
    assert store.status(sid(500))["status"] == "COMPLETED"

    # SETTLED: no pass writes any more, on either, also after a restart of both.
    uploads, commits = len(store.uploads), store.commits
    for inst in (a, b, a, b):
        inst.restart()
        await inst.sync()
    assert (len(store.uploads), store.commits) == (uploads, commits)


@pytest.mark.parametrize("many,few", [(20, 3), (3, 20), (40, 1)])
async def test_a_SMALL_batch_does_not_stop_a_LARGE_one_halfway(make, many, few):
    """The small batch commits first and clears the one stage flag they share.
    The large one stages again and finishes, instead of leaving the rest of its
    records to wait out the retry delay."""
    store = Store()
    a, b = make(store, "a"), make(store, "b")
    for k in range(many):
        a.plant(k)
    for k in range(few):
        b.plant(100 + k)

    def _records(inst):
        inst.use()
        return {d.name: training.run_record(d.name) for d in inst.root.iterdir()}

    ra, rb = _records(a), _records(b)
    la, lb = await asyncio.gather(
        a.app._share_run_records(ra), b.app._share_run_records(rb)
    )
    assert (la, lb) == (set(ra), set(rb))
    assert len(store.files) == many + few


async def _count_stages(make, before_put):
    """How often a batch of 30 stages when *before_put(store, n)* runs before the
    n-th upload is announced."""
    store = Store()
    a = make(store)
    for k in range(30):
        a.plant(k)
    stages, puts, edit, put_file = [], [], store.edit, store.put_file

    async def _edit(**kwargs):
        stages.append(1)
        await edit(**kwargs)

    async def _put_file(*args, **kwargs):
        puts.append(1)
        before_put(store, len(puts))
        return await put_file(*args, **kwargs)

    store.edit, store.put_file = _edit, _put_file
    pushed = (await a.sync())["pushed"]
    return pushed, len(stages)


async def test_uploads_that_lose_the_stage_TOGETHER_stage_once_more(make):
    def _cleared_once(store, n):
        if n == 10:
            store.staged = False

    assert await _count_stages(make, _cleared_once) == (30, 2)


async def test_a_store_that_refuses_every_upload_is_staged_a_BOUNDED_number_of_times(
    make,
):
    def _always_cleared(store, n):
        store.staged = False

    limit = entry.EntryApp.func_or_class.RUNS_STAGES_PER_BATCH
    assert await _count_stages(make, _always_cleared) == (0, limit)


async def test_a_stage_that_is_ALWAYS_refused_is_not_asked_for_per_record(make):
    store = Store()
    a = make(store)
    for k in range(30):
        a.plant(k)
    asked = []

    async def _refused(**kwargs):
        asked.append(1)
        raise PermissionError("no")

    store.edit = _refused
    assert (await a.sync())["pushed"] == 0
    assert len(asked) == 2


async def test_an_OLDER_copy_never_replaces_a_newer_one(make):
    store = Store()
    a, b = make(store, "a"), make(store, "b")
    b.plant(0, at=9.0, status="COMPLETED")
    await b.sync()
    a.plant(0, at=5.0, status="TRAINING")
    assert await a.sync() == {"pushed": 0, "unchanged": 1, "failed": 0}
    assert store.status(sid(0))["status"] == "COMPLETED"


async def test_a_newer_copy_that_was_OVERWRITTEN_comes_back(make):
    """The window between reading the store and writing to it cannot be closed, so
    a late write by another instance is repaired instead."""
    store = Store()
    a = make(store)
    a.plant(0, at=9.0, status="COMPLETED")
    await a.sync()
    old = json.loads(store.files[f"{DIR}/{sid(0)}.json"])
    old["status"].update(status="TRAINING", updated_at=5.0)
    store.write(f"{DIR}/{sid(0)}.json", json.dumps(old))
    assert (await a.sync())["pushed"] == 1
    assert store.status(sid(0))["status"] == "COMPLETED"


@pytest.mark.parametrize("first", ["a", "b"])
async def test_equal_times_and_different_content_SETTLE_also_after_restarts(
    make, first
):
    """Both instances pick the same winner, whoever pushed first."""
    store = Store()
    a, b = make(store, "a"), make(store, "b")
    for k in range(6):
        a.plant(k, note=f"a{k}")
        b.plant(k, note=f"b{k}")
    order = (a, b) if first == "a" else (b, a)
    for _ in range(2):
        for inst in order:
            await inst.sync()
    settled = dict(store.files)
    uploads, commits = len(store.uploads), store.commits
    assert uploads <= 12, "at most one push per instance and run"
    for _ in range(3):
        for inst in order:
            inst.restart()
        for inst in order:
            await inst.sync()
    assert (len(store.uploads), store.commits) == (uploads, commits)
    assert store.files == settled


async def test_a_NEWER_FORMAT_of_the_same_run_gets_out_and_stays(make, monkeypatch):
    """An upgraded instance rewrites the old-format copy, and one still on the old
    version does not turn it back."""
    store = Store()
    a, b = make(store, "a"), make(store, "b")
    for k in range(12):
        a.plant(k)
        b.plant(k)
        # Content that would WIN a comparison by content alone, so only the format
        # version can let the new copy through.
        params = a.root / sid(k) / "training_params.json"
        params.write_text(json.dumps({"n_epochs": 9}))
    await a.sync()
    old = training.RUN_RECORD_VERSION
    monkeypatch.setattr(training, "RUN_RECORD_VERSION", old + 1)
    assert (await b.sync())["pushed"] == 12
    monkeypatch.setattr(training, "RUN_RECORD_VERSION", old)
    a.restart()
    assert (await a.sync())["pushed"] == 0
    versions = {json.loads(t)["record_version"] for t in store.files.values()}
    assert versions == {old + 1}


async def test_another_instances_unfinished_upload_does_not_unshare_mine(make):
    store = Store()
    a = make(store)
    a.plant(0)
    await store.edit()
    await store.put_file(file_path=f"{DIR}/{sid(9)}.json")  # announced, never sent
    assert (await a.sync())["pushed"] == 1
    await a.sync()
    assert len(store.uploads) == 1


def test_the_digest_survives_a_trip_through_json():
    record = {"b": (1, 2), "a": {3: float("nan")}}
    stored = json.loads(json.dumps(record))
    assert entry._record_digest(record) == entry._record_digest(stored)
