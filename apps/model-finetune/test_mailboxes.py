"""One artifact for each contributor: nothing collides, and the merge collects."""

import asyncio
import copy

import pytest

import pool
import test_merge_quarantine as q
import test_round_average as r
from test_merge_quarantine import _a_coordinator_is_configured  # noqa: F401

LABS = [f"w/box-{x}" for x in "abcdef"]


def _entry(cid, model=r.STOCK, **more):
    sha = (cid * 64)[:64].replace("_", "0")
    return {
        **r._from(cid, model, sha),
        "metadata_path": f"contributions/{cid}/metadata.json",
        **more,
    }


def _box(*entries, **more):
    index = q._index(list(entries), base_commitment={"n": 1}, **more)
    index.pop("baseline")
    return index


class _Boxes(q._Merging):
    """The pool and the mailboxes of single contributors, each with its own index."""

    def __init__(self, index, boxes, runtime=None, manifests=None):
        super().__init__(index, runtime or r._Runtime(), manifests)
        self.boxes, self.fetched = boxes, []

    async def _read_pool_index(self, am, artifact):
        found = self.index if artifact == q.POOL_ID else self.boxes.get(artifact)
        if isinstance(found, Exception):
            raise found
        if found is None:
            raise FileNotFoundError(f"no index in {artifact}")
        return copy.deepcopy(found)

    async def _next_free_community_version(self, am, pool_artifact_id, index):
        return pool.next_community_version(index)

    async def _pool_service(self, pool_token):
        am, client = await super()._pool_service(pool_token)
        fetched = self.fetched

        class AM(type(am)):
            async def get_file(self, artifact_id, file_path, **more):
                fetched.append((artifact_id, file_path))
                return await super().get_file(artifact_id, file_path)

        return AM(), client


@pytest.fixture(autouse=True)
def through_the_server(monkeypatch):
    import pool_links

    monkeypatch.setattr(pool_links, "LINKS", pool_links.SERVER)


def _keys(*pairs):
    return [f"{box}::contributions/{cid}/weights.pt" for box, cid in pairs]


@pytest.mark.asyncio
async def test_SIX_mailboxes_make_ONE_round_of_a_pool_without_an_index():
    boxes = {b: _box(_entry(c)) for b, c in zip(LABS, "abcdef")}
    stub = _Boxes(None, boxes)
    before = copy.deepcopy(boxes)
    out = await q._merge(stub, rule="round_average", mailboxes=LABS)
    assert out["admitted"] == list("abcdef") and out["empty_mailboxes"] == []
    assert stub._runtime.averaged == _keys(*zip(LABS, "abcdef"))
    # Each file is fetched from the artifact of its contributor, under its own path.
    weights = {x for x in stub.fetched if x[1].endswith("weights.pt")}
    assert weights == {
        (b, f"contributions/{c}/weights.pt") for b, c in zip(LABS, "abcdef")
    }
    written = stub.put["pool_index.json"]
    assert [c["mailbox"] for c in written["contributions"]] == LABS
    assert written["decided_contribution_ids"] == list("abcdef")
    assert written["base_commitment"] == {"n": 1}
    assert stub.boxes == before, "a mailbox is only read"


@pytest.mark.asyncio
async def test_the_NEXT_round_takes_only_what_is_new_and_trained_from_the_head():
    old = pool.collect_mailboxes(_box(), {LABS[0]: _box(_entry("a"))})["contributions"]
    index, manifests = q._with_head(["a"], old)
    boxes = {
        LABS[0]: _box(_entry("a"), _entry("c", r.V1)),
        LABS[1]: _box(_entry("b"), _entry("d", r.V1)),  # its first one came too late
    }
    stub = _Boxes(index, boxes, manifests=manifests)
    out = await q._merge(stub, rule="round_average", mailboxes=LABS[:3])
    assert out["admitted"] == ["c", "d"]
    assert [x["contribution_id"] for x in out["not_this_round"]] == ["b"]
    assert out["empty_mailboxes"] == [LABS[2]]
    ids = [c["contribution_id"] for c in stub.put["pool_index.json"]["contributions"]]
    assert sorted(ids) == ["a", "b", "c", "d"], "each once"


@pytest.mark.asyncio
async def test_a_mailbox_that_cannot_be_READ_is_not_an_empty_one():
    closed = PermissionError("no, see https://s/w?X-Amz-Signature=SECRET")
    stub = _Boxes(None, {LABS[0]: _box(_entry("a")), LABS[1]: closed})
    with pytest.raises(RuntimeError, match="'w/box-b' could not be read") as told:
        await q._merge(stub, rule="round_average", mailboxes=LABS[:2])
    assert "SECRET" not in str(told.value) and not stub.put and not stub.commits


@pytest.mark.asyncio
async def test_a_mailbox_of_ANOTHER_model_and_the_pool_itself_are_refused():
    other = _box(_entry("b"), architecture_signature="sig-2")
    stub = _Boxes(None, {LABS[0]: _box(_entry("a")), LABS[1]: other})
    with pytest.raises(ValueError, match="mailbox 'w/box-b'.*signature"):
        await q._merge(stub, rule="round_average", mailboxes=LABS[:2])
    with pytest.raises(ValueError, match="mailbox of itself"):
        await q._merge(stub, rule="round_average", mailboxes=[q.POOL_ID])
    assert not stub.put


@pytest.mark.asyncio
async def test_a_pool_WITHOUT_mailboxes_is_as_before():
    stub = _Boxes(q._index([_entry("a"), _entry("b")]), {})
    out = await q._merge(stub, rule="round_average")
    assert stub._runtime.averaged == r._weights("a", "b")
    assert out["empty_mailboxes"] == []
    assert "mailbox" not in stub.put["pool_index.json"]["contributions"][0]


def test_collecting_TWICE_changes_nothing_and_a_copy_counts_once():
    boxes = {LABS[0]: _box(_entry("a")), LABS[1]: _box(_entry("b"))}
    once = pool.collect_mailboxes(_box(), boxes)
    assert pool.collect_mailboxes(once, boxes) == once
    copy_of_a = {**_entry("z"), "weights_sha256": _entry("a")["weights_sha256"]}
    again = pool.collect_mailboxes(once, {LABS[2]: _box(copy_of_a)})
    assert len(again["contributions"]) == 2


def test_where_a_file_IS():
    assert pool.where_is("contributions/a/w.pt", "w/p") == (
        "w/p",
        "contributions/a/w.pt",
    )
    assert pool.where_is("w/box::c/w.pt", "w/p") == ("w/box", "c/w.pt")


@pytest.mark.asyncio
async def test_six_that_write_at_the_SAME_moment_do_not_meet():
    """The fault of one shared index, and that separate ones do not have it."""

    class Store(dict):
        async def add(self, artifact, entry):
            seen = copy.deepcopy(self.get(artifact) or _box())
            await asyncio.sleep(0)  # the others read now
            seen["contributions"].append(entry)
            self[artifact] = seen

    one, own = Store(), Store()
    await asyncio.gather(*(one.add("w/one", _entry(c)) for c in "abcdef"))
    assert len(one["w/one"]["contributions"]) == 1, "five are lost"
    await asyncio.gather(*(own.add(b, _entry(c)) for b, c in zip(LABS, "abcdef")))
    assert len(pool.collect_mailboxes(_box(), own)["contributions"]) == 6


def test_an_entry_without_a_DIGEST_is_known_by_its_number():
    bare = {k: v for k, v in _entry("a").items() if k != "weights_sha256"}
    once = pool.collect_mailboxes(_box(), {LABS[0]: _box(bare), LABS[1]: _box(bare)})
    assert len(once["contributions"]) == 1
    assert pool.collect_mailboxes(once, {LABS[0]: _box(bare)}) == once


@pytest.mark.asyncio
@pytest.mark.parametrize("last", ["v1", "v2"])
async def test_a_pool_with_a_HISTORY_that_shows_no_index_is_refused(last):
    """A new index would start the pool again from round one, over all that was there."""
    boxes = {b: _box(_entry(c)) for b, c in zip(LABS, "ab")}
    stub = _Boxes(None, boxes)

    async def free(am, pool_artifact_id, index):
        return f"v{int(last[1:]) + 1}"

    stub._next_free_community_version = free
    with pytest.raises(RuntimeError, match=f"published version {last} but shows no"):
        await q._merge(stub, rule="round_average", mailboxes=LABS[:2])
    assert not stub.put and not stub.commits and not stub._runtime.averaged


def test_one_NUMBER_for_two_different_weights_is_refused():
    other = {**_entry("a"), "weights_sha256": "f" * 64}
    boxes = {LABS[0]: _box(_entry("a")), LABS[1]: _box(other)}
    with pytest.raises(ValueError, match="w/box-b.*'a' has other weights"):
        pool.collect_mailboxes(_box(), boxes)


@pytest.mark.asyncio
async def test_the_same_WEIGHTS_twice_count_once_and_are_NAMED():
    again = {**_entry("z"), "weights_sha256": _entry("a")["weights_sha256"]}
    boxes = {LABS[0]: _box(_entry("a")), LABS[1]: _box(again)}
    out = await q._merge(_Boxes(None, boxes), rule="round_average", mailboxes=LABS[:2])
    assert out["admitted"] == ["a"]
    assert out["same_weights_again"] == [{"contribution_id": "z", "mailbox": LABS[1]}]
