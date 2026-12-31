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

    async def read(self, artifact_id, stage=False, silent=False):
        rows = self.rows if stage else None
        intent = {"_intent": "edit_version"}
        return {"staging": rows and [*({"path": p} for p in rows), intent]}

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


def _cut_off(store, stand_in, when, digest):
    """The edit that a call leaves open which was stopped before its commit: its index is
    written, and with it the line of a contribution that was never committed."""
    index = json.loads(store.files[pool.POOL_INDEX])
    line = stand_in._member("dead", digest)
    pool.append_contribution(index, line)
    store.old = {pool.POOL_INDEX: store.files[pool.POOL_INDEX]}
    store.files[pool.POOL_INDEX] = json.dumps(index).encode()
    store.rows = [line["weights_path"], line["metadata_path"], pool.POOL_INDEX]
    store.files.update({path: b"x" for path in store.rows[:2]})
    if when == "twice":  # and before that, another one in the middle of its upload
        store.rows.insert(0, LOST)


def _send_all(monkeypatch, plan, cut_off=None, reads=None):
    """``{name: (starts at, sends for)}`` in seconds, each 5 ms here, through the real
    ``contribute``. Returns the names that were told OK, and those the index holds."""
    import types

    import entry
    import test_contribute_dedupe as stand_in

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    second, real_sleep = 0.005, asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda s, *a: real_sleep(s * second))
    store = _Hypha(pool.empty_index("cpsam", stand_in._SIG, None))
    if cut_off:
        _cut_off(store, stand_in, cut_off, next(iter(plan))[0] * 64)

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
            self.reads = getattr(self, "reads", 0) + 1
            if reads:
                reads(self.reads)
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
    told, _send_all.answers = {}, []

    async def one(name, start, seconds):
        await asyncio.sleep(start)
        lab = Laboratory(name[0] * 64, seconds)  # a1 and a2: the same weights
        try:
            answer = await stand_in._deposit(lab, session_id=name)
            _send_all.answers.append(answer)
            told[answer["contribution_id"]] = name
        except RuntimeError:
            pass

    async def everybody():
        await asyncio.gather(*(one(n, *p) for n, p in plan.items()))

    asyncio.run(everybody())
    _send_all.files = store.files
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


@pytest.mark.parametrize("cut_off", ["before the commit", "twice"])
def test_a_line_that_was_only_STAGED_is_committed_and_not_thrown_away(
    monkeypatch, fake_training, cut_off  # noqa: F811
):
    """The app was stopped after the index was written and before the commit. The next
    call found its own weights in that line, said OK, and threw the edit away."""
    told, listed = _send_all(monkeypatch, {"a": (0, 20)}, cut_off)
    assert told == listed == {"a"}
    assert _send_all.answers[0]["deduplicated"] is True
    weights = [path for path in _send_all.files if path.endswith("weights.pt")]
    assert len(weights) == 1, "the copy that was not needed is not left behind"


def test_the_same_weights_from_TWO_WORKERS_at_once_stay(
    monkeypatch, fake_training  # noqa: F811
):
    """The second one arrives while the first asks again and again for its commit."""
    told, listed = _send_all(monkeypatch, {"a1": (0, 60), "a2": (5, 20)})
    assert len(listed) == 1 and None not in listed
    assert (
        len(_send_all.answers) == 2
    ), "the commit of the one took the files of the other along: both have arrived"


def test_a_look_that_cannot_be_taken_is_no_failed_upload(
    monkeypatch, fake_training  # noqa: F811
):
    """Else 1.2 GB would go once more for a contribution that has arrived."""

    def after_the_commit(n):
        if n > 2:
            raise RuntimeError("the store does not show the index at the moment")

    told, listed = _send_all(monkeypatch, {"a": (0, 5)}, reads=after_the_commit)
    assert told == listed == {"a"}
    assert "could not be read" in _send_all.answers[0]["warning"]

    def once(n):
        if n == 3:
            raise RuntimeError("the store does not show the index at the moment")

    _send_all(monkeypatch, {"a": (0, 5)}, reads=once)
    assert "warning" not in _send_all.answers[0], "it is asked again"


def test_an_index_that_VANISHES_during_the_upload_is_not_begun_anew(
    monkeypatch, fake_training  # noqa: F811
):
    def gone(n):
        if n == 2:
            raise FileNotFoundError("no index")

    told, listed = _send_all(monkeypatch, {"a": (0, 5)}, reads=gone)
    assert told == listed == set()


@pytest.mark.parametrize("committed", [True, False])
def test_after_the_commit_nothing_is_DISCARDED(committed):
    """Somebody else may have opened a new edit since; before it, the own row must go."""
    import entry

    cls = getattr(entry.EntryApp, "func_or_class", entry.EntryApp)
    store = _Hypha({"contributions": []})

    async def go():
        async with cls._staged(object.__new__(cls), store, "ws/pool"):
            await store.put_file("ws/pool", "contributions/other/weights.pt")
            raise entry._RecognisedRedeposit({"contribution_id": "c"}, committed)

    with pytest.raises(entry._RecognisedRedeposit):
        asyncio.run(go())
    assert (store.rows is not None) is committed
