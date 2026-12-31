"""An upload to a pool that was cut off leaves the artifact's edit open, with a row for a
file that never came. Every commit then failed: the next laboratory, or the same one after
a restart, sent its 1.2 GB for nothing and had to send them once more."""

from __future__ import annotations

import asyncio
import json

import pytest

import pool
from test_contribute_dedupe import fake_training  # noqa: F401

OURS = {"contributions/new/weights.pt", "contributions/new/metadata.json"}
LOST = "contributions/old/weights.pt"


class _Store:
    """What Hypha does with a staged edit: rows, of which some never got their file."""

    def __init__(self, rows, there):
        self.rows, self.there, self.commits, self.taken = list(rows), set(there), 0, []
        self.committed = None

    async def commit(self, artifact_id):
        self.commits += 1
        for row in self.rows:
            if row not in self.there:
                raise RuntimeError(
                    "Traceback (most recent call last): ...\n"
                    f"FileNotFoundError: File '{row}' does not exist in the artifact."
                )
        self.committed = list(self.rows)

    async def remove_file(self, artifact_id, file_path):
        self.taken.append(file_path)
        self.rows.remove(file_path)


def _commit(store, **k):
    import entry

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    app = object.__new__(cls)
    asyncio.run(app._commit_with_retry(store, "ws/pool", tries=3, base=0.001, **k))


def test_the_row_of_a_CUT_OFF_upload_is_taken_out_and_the_own_one_arrives():
    second = "contributions/older/weights.pt"
    store = _Store([LOST, *sorted(OURS), second], OURS)
    _commit(store, ours=OURS)
    assert store.taken == [LOST, second]
    assert store.committed == sorted(OURS)


def test_somebody_who_is_still_sending_gets_the_time_of_all_retries():
    store = _Store([LOST, *sorted(OURS)], OURS)
    commit = store.commit

    async def later(artifact_id):
        if store.commits == 2:
            store.there.add(LOST)
        await commit(artifact_id)

    store.commit = later
    _commit(store, ours=OURS)
    assert store.taken == [] and LOST in store.committed


@pytest.mark.parametrize(
    "missing", ["contributions/new/weights.pt", "community/v2/weights.pt"]
)
def test_an_OWN_file_or_a_shared_model_is_never_taken_out(missing):
    store = _Store([missing, "contributions/new/metadata.json"], OURS - {missing})
    with pytest.raises(RuntimeError, match="does not exist"):
        _commit(store, ours=OURS)
    assert store.taken == [] and store.committed is None


def test_other_commits_take_nothing_out():
    store = _Store([LOST], [])
    with pytest.raises(RuntimeError, match="does not exist"):
        _commit(store)
    assert store.taken == [] and store.commits == 3


def test_a_row_that_does_not_go_away_ends_it():
    store = _Store([LOST, *sorted(OURS)], OURS)

    async def stays(artifact_id, file_path):
        store.taken.append(file_path)

    store.remove_file = stays
    with pytest.raises(RuntimeError, match="does not exist"):
        _commit(store, ours=OURS)
    assert len(store.taken) == 20


def test_contribute_names_ITS_files():
    import inspect

    import entry

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    assert "ours={*paths.values(), pool.POOL_INDEX}" in inspect.getsource(
        cls._contribute
    )


# ── several that write one pool directly ────────────────────────────────────────────


class _Hypha:
    """The staged edit of one artifact as Hypha keeps it: files are written in place, the
    edit is shared by all writers, a commit asks for every file of it, and a discard
    brings back what was overwritten."""

    def __init__(self, index):
        self.rows, self.old = None, {}
        self.files = {pool.POOL_INDEX: json.dumps(index).encode()}

    async def edit(self, artifact_id, stage=True):
        self.rows = [] if self.rows is None else self.rows

    async def put_file(self, artifact_id, file_path):
        if self.rows is None:
            raise RuntimeError("Artifact must be in staging mode.")
        if file_path in self.files:
            self.old.setdefault(file_path, self.files[file_path])
        if file_path not in self.rows:
            self.rows.append(file_path)
        return "put:" + file_path

    async def commit(self, artifact_id):
        if self.rows is None:
            raise RuntimeError("Artifact must be in staging mode to commit.")
        for path in self.rows:
            if path not in self.files:
                raise RuntimeError(f"File '{path}' does not exist in the artifact.")
        self.rows, self.old = None, {}

    async def remove_file(self, artifact_id, file_path):
        self.rows.remove(file_path)
        self.files.pop(file_path, None)

    async def discard(self, artifact_id):
        for path in self.rows or []:
            self.files.pop(path, None)
        self.files.update(self.old)
        self.rows, self.old = None, {}


def _send_all(monkeypatch, plan):
    """``{name: (starts at, sends for)}`` in seconds, each 5 ms here, through the real
    ``contribute``. Returns the names that were told OK, and those the index holds."""
    import types

    import entry
    import test_contribute_dedupe as stand_in

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    second, real_sleep = 0.005, asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda s, *a: real_sleep(s * second))
    store = _Hypha(pool.empty_index("cpsam", stand_in._SIG, None))

    class Laboratory(stand_in._Stub):
        _commit_with_retry, _staged = cls._commit_with_retry, cls._staged

        def __init__(self, digest, seconds):
            super().__init__(None, digest)
            self.seconds = seconds

        async def _pool_service(self, token):
            async def disconnect():
                return None

            return store, types.SimpleNamespace(disconnect=disconnect)

        async def _read_pool_index(self, am, artifact_id):
            return json.loads(store.files[pool.POOL_INDEX])

        def _runtime_for(self, model_type):
            lab, runtime = self, stand_in._Runtime(self.digest)

            async def prepare(session_id, url, model_type="cpsam"):
                await asyncio.sleep(lab.seconds)
                store.files[url[4:]] = b"weights"
                return await runtime.prepare_contribution(session_id, url, model_type)

            return types.SimpleNamespace(prepare_contribution=prepare)

        async def _http_retry(self, method, url, content=b"", **k):
            await asyncio.sleep(1)
            store.files[url[4:]] = content
            return types.SimpleNamespace(raise_for_status=lambda: None)

    async def target(am, path, *, artifact_id, near=None):
        return await am.put_file(artifact_id, file_path=path)

    async def nothing(*a, **k):
        return None

    monkeypatch.setattr(entry, "_weights_target", target)
    monkeypatch.setattr(entry, "_complete_weights", nothing)
    monkeypatch.setattr(entry, "_at_the_door", nothing)
    told = {}

    async def one(name, start, seconds):
        await asyncio.sleep(start)
        lab = Laboratory(name[0] * 64, seconds)  # a1 and a2: the same weights
        try:
            told[(await stand_in._deposit(lab, session_id=name))["contribution_id"]] = (
                name
            )
        except RuntimeError:
            pass

    async def everybody():
        await asyncio.gather(*(one(n, *p) for n, p in plan.items()))

    asyncio.run(everybody())
    listed = json.loads(store.files[pool.POOL_INDEX])["contributions"]
    for entry_ in listed:
        assert entry_["weights_path"] in store.files, "a line without its weights"
    return set(told.values()), {told.get(c["contribution_id"]) for c in listed}


@pytest.mark.parametrize(
    "plan",
    [
        # b began before a and ends after it, while c still sends: b wrote the index
        # back as it was before its upload, and a was gone without a word.
        {"b": (0, 200), "a": (5, 20), "c": (150, 300)},
        {"b": (0, 200), "a": (5, 20), "d": (95, 20), "c": (150, 300)},
        # two that write the index in the same second
        {"a": (108, 5), "b": (109, 5)},
        {"a": (84, 60), "b": (31, 5), "c": (142, 1)},
    ],
    ids=["one-lost", "two-lost", "same-second", "three"],
)
def test_whoever_is_told_OK_is_in_the_index(
    monkeypatch, fake_training, plan  # noqa: F811
):
    told, listed = _send_all(monkeypatch, plan)
    # Two in one second can both be told to send again; the others show that some arrive.
    assert told or len(plan) == 2, "nobody arrived, so this shows nothing"
    assert told <= listed, f"lost without a word: {told - listed}"


def test_the_same_weights_that_arrived_DURING_the_upload_are_recognised(
    monkeypatch, fake_training
):  # noqa: F811
    """A laboratory that sends twice, because the first call was cut off for it, must not
    count twice in the average."""
    told, listed = _send_all(monkeypatch, {"a1": (0, 200), "a2": (5, 20)})
    assert len(told) == len(listed) == 1
