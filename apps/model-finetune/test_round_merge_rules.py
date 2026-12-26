"""Tests for aggregate()'s round merge rules: fedavg, ties and gated_round.

The historical rule ("gated") grows one soup whose members accumulate across
merges. A federated round needs the opposite: the published model's members are
THIS merge's contributions only, and the previous head is the model they trained
from. These tests drive the real ``pool`` math, and pin the wiring in ``entry.py``
and ``runtime_cellpose.py`` at source level, as ``test_merge_resume.py`` does:
``aggregate()`` itself needs the full service stack and is proved on a live worker.
"""

from __future__ import annotations

import pathlib
import re

import pytest
import torch

import pool

HERE = pathlib.Path(__file__).parent
ENTRY = (HERE / "entry.py").read_text()
RUNTIME = (HERE / "runtime_cellpose.py").read_text()


def _sd(gen, scale=1.0):
    """A small cpsam-like state dict: learned tensors plus a non-learned diameter."""
    return {
        "enc.weight": torch.randn(6, 5, generator=gen) * scale,
        "enc.bias": torch.randn(7, generator=gen) * scale,
        "head.weight": torch.randn(3, 4, 2, generator=gen) * scale,
        "diam_labels": torch.tensor([30.0]),
        "diam_mean": torch.tensor([30.0]),
    }


def _commit(sd):
    return pool.base_commitment(sd, source="test:stock-cpsam")


def _reference_ties(members, incoming, k, lam):
    """TIES as usually written: every member's task vector stacked at once."""
    out = {}
    for key, gv in incoming.items():
        if pool.is_non_weight_param(key):
            continue
        flat = torch.stack(
            [m[key].float().reshape(-1) - gv.float().reshape(-1) for m in members]
        )
        n = flat.shape[1]
        kk = max(1, int(round(n * k)))
        thr = flat.abs().kthvalue(n - kk + 1, dim=1, keepdim=True).values
        trimmed = torch.where(flat.abs() >= thr, flat, torch.zeros_like(flat))
        elected = torch.sign(trimmed.sum(0))
        agree = (torch.sign(trimmed) == elected) & (trimmed != 0)
        merged = (trimmed * agree).sum(0) / agree.sum(0).clamp(min=1)
        out[key] = (gv.float() + lam * merged.reshape(gv.shape)).to(gv.dtype)
    return out


def _members(n=4, seed=0):
    gen = torch.Generator().manual_seed(seed)
    base = _sd(gen)
    incoming = {k: v.clone() for k, v in base.items()}
    for key in ("enc.weight", "enc.bias", "head.weight"):
        incoming[key] = incoming[key] + 0.1 * torch.randn(
            incoming[key].shape, generator=gen
        )
    members = []
    for _ in range(n):
        m = {k: v.clone() for k, v in incoming.items()}
        for key in ("enc.weight", "enc.bias", "head.weight"):
            m[key] = m[key] + 0.05 * torch.randn(m[key].shape, generator=gen)
        m["diam_labels"] = torch.tensor([float(torch.rand(1, generator=gen)) * 90])
        members.append(m)
    return base, incoming, members


# ── TIES math ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("k,lam", [(0.2, 1.0), (0.5, 0.7), (1.0, 1.0)])
def test_ties_matches_the_stacked_reference(k, lam):
    """The streaming two-pass merge must equal the stacked formulation exactly, so
    streaming changes peak memory and nothing else."""
    base, incoming, members = _members()
    got = pool.ties_merge(
        [lambda m=m: m for m in members],
        incoming=lambda: incoming,
        base=_commit(base),
        k=k,
        lam=lam,
    )
    ref = _reference_ties(members, incoming, k, lam)
    for key, value in ref.items():
        assert torch.equal(got[key], value), key


def test_ties_differs_from_the_uniform_mean():
    """Discrimination control for the test above: a ties_merge that returned the
    uniform soup would fail it only if the two rules disagree on these inputs."""
    base, incoming, members = _members()
    ties = pool.ties_merge(
        [lambda m=m: m for m in members], incoming=lambda: incoming, base=_commit(base)
    )
    soup = pool.uniform_soup([lambda m=m: m for m in members], base=_commit(base))
    assert not torch.allclose(ties["enc.weight"], soup["enc.weight"])


def test_ties_of_one_member_at_full_density_is_that_member():
    base, incoming, members = _members(n=1)
    got = pool.ties_merge(
        [lambda: members[0]], incoming=lambda: incoming, base=_commit(base), k=1.0
    )
    for key in ("enc.weight", "enc.bias", "head.weight"):
        assert torch.allclose(got[key], members[0][key], atol=1e-6), key


def test_ties_trim_keeps_the_top_fraction_and_leaves_the_rest_at_incoming():
    """With one member, an entry outside the top-k by task-vector magnitude must
    stay exactly at the incoming value."""
    base, incoming, members = _members(n=1)
    got = pool.ties_merge(
        [lambda: members[0]], incoming=lambda: incoming, base=_commit(base), k=0.2
    )
    delta = (members[0]["enc.weight"] - incoming["enc.weight"]).reshape(-1)
    kept = pool.ties_trim(delta, 0.2) != 0
    assert int(kept.sum()) == max(1, round(delta.numel() * 0.2))
    moved = (got["enc.weight"] - incoming["enc.weight"]).reshape(-1) != 0
    assert torch.equal(moved, kept)


def test_ties_carries_non_learned_values_from_the_base_commitment():
    """Like uniform_soup: a diameter is a statistic of a site's data, not a weight,
    so no member's value and no average of them reaches the published model."""
    base, incoming, members = _members()
    got = pool.ties_merge(
        [lambda m=m: m for m in members], incoming=lambda: incoming, base=_commit(base)
    )
    assert float(got["diam_labels"]) == float(base["diam_labels"])
    assert {float(m["diam_labels"]) for m in members} != {float(base["diam_labels"])}


def test_ties_records_member_diameters_in_loader_order():
    base, incoming, members = _members()
    rec = []
    pool.ties_merge(
        [lambda m=m: m for m in members],
        incoming=lambda: incoming,
        base=_commit(base),
        member_non_learned=rec,
    )
    assert [r["diam_labels"] for r in rec] == pytest.approx(
        [float(m["diam_labels"]) for m in members]
    )


def test_ties_streams_one_member_at_a_time():
    """Two passes over the members, the incoming model loaded once: peak memory
    does not grow with the member count."""
    base, incoming, members = _members()
    calls = {"incoming": 0, "members": [0] * len(members)}

    def loader(i):
        def load():
            calls["members"][i] += 1
            return members[i]

        return load

    def inc():
        calls["incoming"] += 1
        return incoming

    pool.ties_merge(
        [loader(i) for i in range(len(members))], incoming=inc, base=_commit(base)
    )
    assert calls == {"incoming": 1, "members": [2] * len(members)}


@pytest.mark.parametrize("k", [0.0, -0.1, 1.5])
def test_ties_refuses_a_density_outside_the_unit_interval(k):
    base, incoming, members = _members(n=1)
    with pytest.raises(ValueError, match="k must be in"):
        pool.ties_merge(
            [lambda: members[0]], incoming=lambda: incoming, base=_commit(base), k=k
        )


def test_ties_refuses_a_member_off_the_committed_key_set():
    base, incoming, members = _members(n=1)
    bad = dict(members[0], extra=torch.zeros(1))
    with pytest.raises(ValueError, match="key set does not match"):
        pool.ties_merge([lambda: bad], incoming=lambda: incoming, base=_commit(base))


def test_ties_refuses_without_a_base_commitment():
    _, incoming, members = _members(n=1)
    with pytest.raises(Exception):
        pool.ties_merge([lambda: members[0]], incoming=lambda: incoming, base=None)


# ── FedAvg is the app's own uniform soup over this round's members ───────────


def test_fedavg_round_is_the_uniform_soup_of_the_rounds_members_only():
    """A round rule's model is the mean of THIS round's members. The historical
    rule would average the previous round's members in too, and the two differ."""
    base, _, round1 = _members(seed=1)
    _, _, round2 = _members(seed=2)
    soup = lambda ms: pool.uniform_soup(  # noqa: E731
        [lambda m=m: m for m in ms], base=_commit(base)
    )
    fedavg = soup(round2)
    accumulated = soup(round1 + round2)
    mean = torch.stack([m["enc.weight"] for m in round2]).mean(0)
    assert torch.allclose(fedavg["enc.weight"], mean, atol=1e-6)
    assert not torch.allclose(fedavg["enc.weight"], accumulated["enc.weight"])


# ── wiring, pinned at source level ───────────────────────────────────────────


def test_rule_names_are_the_registered_set():
    assert pool.MERGE_RULES == ("gated", "fedavg", "ties", "gated_round")
    assert pool.ROUND_RULES == {"fedavg", "ties", "gated_round"}


def test_the_default_rule_is_the_historical_gated_one():
    assert re.search(r'rule: str = Field\(\s*"gated",', ENTRY)


def test_aggregate_refuses_an_unknown_rule_before_any_pool_io():
    body = ENTRY[ENTRY.index("async def aggregate(") :]
    check = body.index("if rule not in pool.MERGE_RULES")
    assert check < body.index("await self._pool_service(pool_token)")


def test_round_rules_do_not_carry_the_heads_members_forward():
    assert re.search(
        r"if round_rule:\s*cur_member_ids = \[\]\s*"
        r"cur_member_paths = \[head_path\] if head_path else \[\]",
        ENTRY,
    )


def test_gated_round_starts_from_an_empty_soup_with_the_heads_score_as_bar():
    assert (
        'loop_base = [] if rule == "gated_round" else list(cur_member_paths)' in ENTRY
    )
    assert "s_a = cur_a" in ENTRY


def test_a_ties_score_is_journalled_apart_from_the_uniform_score():
    """The same members merged by another rule are another checkpoint; a shared
    journal key would serve the uniform soup's score for the TIES merge."""
    assert "([combine_tag] if combine_tag else [])" in ENTRY
    gate = pool.split_identity({"artifact_id": "x/s", "sha256": "a" * 64})
    assert pool.score_key(gate, ["a.pt"]) != pool.score_key(
        gate, ["a.pt", "\x1eties k=0.2 lambda=1.0 incoming=stock-cpsam"]
    )


def test_every_record_names_the_rule():
    assert "manifest.update(merge_rule_record)" in ENTRY
    assert ENTRY.count("**merge_rule_record,") == 2  # merge record + return value


def test_every_ties_soup_call_passes_the_combine():
    assert ENTRY.count('**({"combine": combine} if combine else {}),') == 2
    assert "wit_pass = await _score(s_paths, wit_id, combine, combine_tag)" in ENTRY


def test_runtime_dispatches_ties_and_refuses_an_unknown_rule():
    assert "pool.ties_merge(" in RUNTIME
    assert 'raise ValueError(f"unknown combine rule {rule!r}")' in RUNTIME
    assert RUNTIME.count("combine=combine") >= 2
