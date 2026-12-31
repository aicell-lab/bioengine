"""``aggregate(rule="round_average")``: the equal mean of one round.

Through the real ``aggregate()`` with the stand-ins of ``test_merge_quarantine``; the
contribution record through the real ``contribute()``.
"""

import json
import sys

import pytest

import pool
import test_merge_quarantine as q
import test_pool_bootstrap_merge_e2e as e2e
from test_merge_quarantine import _a_coordinator_is_configured  # noqa: F401
from test_pool_bootstrap_merge_e2e import fake_training  # noqa: F401


@pytest.fixture(autouse=True)
def _no_wait_after_the_commit(monkeypatch):
    import entry

    monkeypatch.setattr(entry, "SETTLE_S", 0.0)


STOCK, V1 = "stock-cpsam", f"{q.POOL_ID}@v1"


class _Runtime(q._Runtime):
    """Counts the passes and keeps what was averaged."""

    def __init__(self, f1=0.1, actual=None):  # far below the baseline of 0.50
        super().__init__(f1, actual)
        self.passes, self.averaged = [], None

    async def score_soup(self, specs, *args, **kwargs):
        self.passes.append([s["key"] for s in specs])
        return await super().score_soup(specs, *args, **kwargs)

    async def materialize_soup(self, specs, *args, **kwargs):
        self.averaged = [s["key"] for s in specs]
        return await super().materialize_soup(specs, *args, **kwargs)


def _from(cid, model, sha=q.SHA_GOOD):
    return {**q._contrib(cid, sha), "base_checkpoint_id": model}


def _weights(*cids):
    return [f"contributions/{c}/weights.pt" for c in cids]


@pytest.mark.asyncio
async def test_the_FIRST_round_averages_all_without_a_gate():
    stub = q._Merging(q._index([_from("a", STOCK), _from("b", STOCK)]), _Runtime())
    out = await q._merge(stub, rule="round_average")
    assert (out["published_version"], out["admitted"]) == ("v2", ["a", "b"])
    assert stub._runtime.averaged == _weights("a", "b")
    # One look at the result on each split, and none at single contributions.
    assert stub._runtime.passes == [_weights("a", "b")] * 2
    assert (out["rule"], out["trained_from"]) == ("round_average", STOCK)
    manifest = stub.put["community/v2/manifest.json"]
    assert manifest["selected_contribution_ids"] == ["a", "b"]
    for record in (manifest, stub.put["pool_index.json"]["merges"][-1]):
        assert (record["rule"], record["trained_from"]) == ("round_average", STOCK)
        assert record["not_this_round"] == []


@pytest.mark.asyncio
async def test_the_NEXT_round_leaves_out_the_last_ones_members_and_names_the_LATE_one():
    # Three made the last round, two came to this one: a laboratory may stay away.
    last = ["a", "b", "x"]
    contributions = [_from(c, STOCK) for c in [*last, "late"]]
    contributions += [_from("c", V1), _from("d", "cpsam-soup-demo-pool@v1")]
    contributions += [_from("elsewhere", "bioimage-io/other-pool@v1")]
    contributions += [q._contrib("old", q.SHA_GOOD)]  # an app that did not say it
    index, manifests = q._with_head(last, contributions)
    stub = q._Merging(index, _Runtime(), manifests)
    out = await q._merge(stub, rule="round_average")
    assert stub._runtime.averaged == _weights("c", "d") and out["trained_from"] == V1
    assert {x["contribution_id"]: x["trained_from"] for x in out["not_this_round"]} == {
        "late": STOCK,
        "elsewhere": "bioimage-io/other-pool@v1",
        "old": None,
    }
    written = stub.put["pool_index.json"]
    assert set(written["decided_contribution_ids"]) == {*last, "c", "d"}
    assert stub._runtime.verified == _weights("c", "d")
    assert stub._runtime.passes == [_weights("c", "d")] * 2


@pytest.mark.asyncio
async def test_a_round_that_nobody_reached_publishes_NOTHING():
    index, manifests = q._with_head(["a"], [_from("a", STOCK), _from("late", STOCK)])
    stub = q._Merging(index, _Runtime(), manifests)
    with pytest.raises(ValueError, match="no undecided contribution was trained from"):
        await q._merge(stub, rule="round_average")
    assert stub.commits == 0 and not stub._runtime.passes and not stub.put


@pytest.mark.asyncio
async def test_a_round_is_averaged_as_a_WHOLE_or_not_at_all():
    index = q._index([_from(c, STOCK) for c in "abcd"])
    stub = q._Merging(index, _Runtime())
    with pytest.raises(ValueError, match="4 contributions belong to this round"):
        await q._merge(stub, rule="round_average", max_batch=3)
    assert stub.commits == 0 and not stub.put
    out = await q._merge(stub, rule="round_average", max_batch=4)
    assert len(out["admitted"]) == 4


@pytest.mark.parametrize(
    "a, b, same",
    [
        ("w/p@v1", "w/p@v1", True),
        ("p@v1", "w/p@v1", True),
        ("w/p@v1", "p@v1", True),
        ("other/p@v1", "w/p@v1", False),  # a pool of the same name somewhere else
        ("w/p@v2", "w/p@v1", False),
        ("w/q@v1", "w/p@v1", False),
        (STOCK, "w/p@v1", False),
        (STOCK, STOCK, True),
        (None, STOCK, False),
        (None, None, False),
    ],
)
def test_when_two_names_mean_the_SAME_model(a, b, same):
    assert pool._same_model(a, b) is same


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first, named",
    [
        (
            {"pool_provenance": {"pool_artifact_id": "w/p", "community_version": "v2"}},
            "w/p@v2",
        ),
        ({"init_checkpoint": "mine.pt"}, "mine.pt"),
        ({}, STOCK),
        (None, None),  # on another worker, so nobody can say
        ({"resume_session_id": "second"}, None),  # a circle
    ],
)
async def test_a_RESUMED_run_was_trained_from_what_the_first_one_started_from(
    monkeypatch, fake_training, first, named  # noqa: F811
):
    runs = {
        e2e._SESSION: {"model_type": "cpsam", "resume_session_id": "second"},
        "second": {"model_type": "cpsam", "resume_session_id": "first"},
    }
    if first is not None:
        runs["first"] = {"model_type": "cpsam", **first}
    monkeypatch.setattr(
        sys.modules["training"], "read_training_params", lambda sid: runs[sid]
    )
    stub = e2e._Stub()
    await e2e._deposit(stub)
    (entry,) = e2e._written_index(stub)["contributions"]
    assert entry["base_checkpoint_id"] == named
    assert bool(pool.of_this_round([entry], "w/p", "v2")[0]) == (named == "w/p@v2")
    assert bool(pool.of_this_round([entry], "w/p", None)[0]) == (named == STOCK)


@pytest.mark.asyncio
async def test_a_contribution_with_other_BYTES_is_left_out_and_the_floor_holds():
    def stub():
        bad = {_weights("b")[0]: q.WRONG}
        return q._Merging(
            q._index([_from("a", STOCK), _from("b", STOCK)]), _Runtime(actual=bad)
        )

    one = stub()
    out = await q._merge(one, rule="round_average")
    assert one._runtime.averaged == _weights("a")
    assert [x["contribution_id"] for x in out["quarantined"]] == ["b"]
    two = stub()
    with pytest.raises(ValueError, match="refused this merge"):
        await q._merge(two, rule="round_average", min_members=2)
    assert two._runtime.averaged is None


@pytest.mark.asyncio
async def test_the_DEFAULT_is_the_gate_as_ever():
    index, manifests = q._with_head(["a"], [_from("a", STOCK), _from("late", STOCK)])
    low = q._Merging(index, _Runtime(0.1), manifests)
    out = await q._merge(low, eps=0.0)
    # Admitted by the gate (the stand-in scores all alike) into a group that GROWS.
    assert low._runtime.averaged == _weights("a", "late")
    assert (out["rule"], out["trained_from"]) == ("gated", None)
    assert out["not_this_round"] == []
    refused = q._Merging(q._index([_from("x", STOCK)]), _Runtime(0.1))
    out = await q._merge(refused)
    assert out["published_version"] is None and out["rejected"] == ["x"]


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", [7, 0, None])
@pytest.mark.parametrize("version", ["v3", None])
async def test_a_contribution_names_its_SEED_and_the_model_it_was_trained_from(
    monkeypatch, fake_training, seed, version  # noqa: F811
):
    params = {"model_type": "cpsam"}
    if seed is not None:
        params["seed"] = seed
    if version:
        params["pool_provenance"] = {
            "pool_artifact_id": "w/p",
            "community_version": version,
        }
    monkeypatch.setattr(
        sys.modules["training"], "read_training_params", lambda sid: params
    )
    stub = e2e._Stub()
    await e2e._deposit(stub)
    (detail,) = [json.loads(c) for url, c in stub.puts if url == e2e._METADATA_URL]
    (entry,) = e2e._written_index(stub)["contributions"]
    for record in (detail, entry):
        assert record["seed"] == seed
        assert record["base_checkpoint_id"] == ("w/p@v3" if version else STOCK)
    now, others = pool.of_this_round([entry], "w/p", version)
    assert now == [entry] and others == []
    assert pool.of_this_round([entry], "w/p", "v4")[0] == []


def test_the_rules_offered_are_the_rules_there_are():
    import typing

    import entry

    f = getattr(entry.EntryApp, "func_or_class", entry.EntryApp).aggregate
    kinds = typing.get_type_hints(f)["rule"]
    assert typing.get_args(kinds) == pool.MERGE_RULES
