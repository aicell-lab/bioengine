"""An upload to a pool that was cut off leaves the artifact's edit open, with a row for a
file that never came. Every commit then failed: the next laboratory, or the same one after
a restart, sent its 1.2 GB for nothing and had to send them once more."""

from __future__ import annotations

import asyncio

import pytest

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
