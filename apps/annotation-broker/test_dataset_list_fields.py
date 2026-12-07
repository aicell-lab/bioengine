"""``list_my_datasets`` answers "how many people" and "is there a model" itself.

The dataset landing list is one row per dataset, and the redesign wants each
row to say how many principals hold a role on it and whether anything has been
fine-tuned from it. Both were reachable only by calling ``get_dataset`` per
dataset, which is N round trips for two small facts, and for the trained
question the cheap source did not exist at all.

The two fields are not symmetrical and these tests keep them apart:

* ``member_count`` is DERIVED from the broker metadata record the listing loop
  already reads, so it costs nothing and cannot go stale.
* ``has_trained_model`` is MAINTAINED on that record. The listing must not
  compute it, because computing it means listing and reading every split
  document of every label of every dataset -- exactly the N round trips the
  field exists to remove. So the arms below pin WHERE it is written
  (``set_split_checkpoint``), where it is refreshed for free (``list_splits``
  over all labels), where it is INVALIDATED (``delete_label``, which deletes
  the label's ``splits/`` folder and so can remove the last trained split),
  and that the one-time backfill walk happens ONCE rather than per call.

The arms that matter most are the ones where a plausible wrong
implementation is still green on everything else: counting the role lists'
lengths (an owner who is also a manager becomes two people), reporting
``False`` for a dataset whose flag has never been written (every dataset
trained before this field existed reads as never trained), and refreshing the
flag from a SINGLE-label split listing (a label with no trained split then
clears a flag another label's checkpoint earned).
"""

from __future__ import annotations

import pytest

import broker_core as core
from test_broker_ngff import bk

ARTIFACT = "ws/ds"

OWNER = {"id": "github|1", "email": "owner@example.org"}
MANAGER = {"id": "github|2", "email": "manager@example.org"}
ANNOTATOR = {"id": "github|3", "email": "annotator@example.org"}


def _meta(**extra):
    meta = core.new_metadata(ARTIFACT, OWNER)
    meta.update(extra)
    return meta


# ── member_count: derived, and deduplicated ──────────────────────────────────


def test_a_dataset_with_only_an_owner_has_one_member():
    assert core.member_count(_meta()) == 1


def test_owner_plus_managers_plus_annotators_are_all_counted():
    meta = _meta(managers=[MANAGER], annotators=[ANNOTATOR])
    assert core.member_count(meta) == 3


def test_an_owner_who_is_ALSO_a_manager_is_ONE_person():
    """The arm a length-sum fails.

    `set_user_role` keeps a user out of both role lists at once, so the lists
    never double-count between themselves -- but it says nothing about the
    owner, and an owner added as a manager is a real state. Summing the lists
    reports 2 and the page would then claim a collaborator who does not exist.
    """
    meta = _meta(managers=[dict(OWNER)])
    assert core.member_count(meta) == 1


def test_the_same_person_by_EMAIL_in_a_different_case_is_one_person():
    meta = _meta(managers=[{"email": "OWNER@Example.ORG"}])
    assert core.member_count(meta) == 1


def test_two_records_sharing_an_id_but_naming_different_emails_are_one_person():
    """Identity is id OR email, exactly as `resolve_role` resolves a role.

    Were this stricter than `_user_matches`, the count and the set of people
    who can actually open the dataset would disagree.
    """
    meta = _meta(managers=[{"id": OWNER["id"], "email": "other@example.org"}])
    assert core.member_count(meta) == 1


def test_a_record_naming_neither_an_id_nor_an_email_is_not_a_principal():
    meta = _meta(managers=[{"role": "manager"}, {}])
    assert core.member_count(meta) == 1


def test_a_public_dataset_does_not_count_the_public_as_a_member():
    """`public: true` lets any logged-in caller annotate, and nothing can
    enumerate who did. It is a property of the dataset, not a set of people,
    so it must not move a number labelled "how many people"."""
    assert core.member_count(_meta(public=True)) == core.member_count(_meta())


def test_no_metadata_at_all_counts_zero_rather_than_raising():
    assert core.member_count(None) == 0
    assert core.member_count({}) == 0


# ── split_doc_is_trained: one definition, shared by writer and backfill ──────


def test_a_split_with_a_checkpoint_is_trained():
    assert core.split_doc_is_trained({"checkpoint": {"session_id": "s"}}) is True


@pytest.mark.parametrize(
    "doc", [{}, {"checkpoint": None}, {"checkpoint": {}}, None, "not a dict", []]
)
def test_everything_else_is_not_trained(doc):
    """An EMPTY checkpoint is not a checkpoint. `set_split_checkpoint` refuses
    to write one, so a doc carrying `{}` cannot come from the supported path --
    but reading it as trained would lock a split against deletion for ever on
    the strength of a value nothing put there deliberately."""
    assert core.split_doc_is_trained(doc) is False


# ── the listing's two fields ────────────────────────────────────────────────


def _broker(monkeypatch, tmp_path, *, metas, splits=None):
    """A real broker whose artifact surface is counted, not faked away.

    `splits` maps a splits directory path to `{filename: document}`. Every
    read of it is recorded in `b._tcalls`, which is what lets an arm assert
    that a listing made NO artifact calls -- the cost claim this change rests
    on, and the one a stub that answered instantly would hide.
    """
    b = bk.AnnotationBroker()
    monkeypatch.setattr(bk, "STATE_ROOT", tmp_path)
    for meta in metas:
        core.write_metadata(meta, root=tmp_path)

    docs = dict(splits or {})
    calls = []

    async def _list_files_safe(_a, dir_path, *args, **kwargs):
        calls.append(("list", dir_path))
        return [
            {"name": name, "type": "file"} for name in sorted(docs.get(dir_path, {}))
        ]

    async def _read_json_file(_a, path, default=None):
        calls.append(("read", path))
        dir_path, _, name = path.rpartition("/")
        return docs.get(dir_path, {}).get(name, default)

    async def _write_json_file(_a, path, data):
        calls.append(("write", path))
        dir_path, _, name = path.rpartition("/")
        docs.setdefault(dir_path, {})[name] = data

    async def _ensure_staged(_a, fn):
        return await fn()

    async def _manifest_info(_a):
        return {"name": "a dataset", "description": "d"}

    monkeypatch.setattr(b, "_canonical_id", lambda a: a)
    monkeypatch.setattr(b, "_ctx_user", lambda context: dict(MANAGER))
    monkeypatch.setattr(b, "_list_files_safe", _list_files_safe)
    monkeypatch.setattr(b, "_read_json_file", _read_json_file)
    monkeypatch.setattr(b, "_write_json_file", _write_json_file)
    monkeypatch.setattr(b, "_ensure_staged", _ensure_staged)
    monkeypatch.setattr(b, "_cached_manifest_info", _manifest_info)
    b._tcalls = calls
    b._tdocs = docs
    return b


def _shared_meta(trained=None, **extra):
    """A dataset the fixture's caller sees: MANAGER holds the manager role, so
    `resolve_role` returns "manager" and the listing includes it."""
    meta = _meta(managers=[MANAGER], labels=[{"name": "cells"}], **extra)
    if trained is not None:
        meta[core.TRAINED_FLAG] = trained
    return meta


async def test_the_listing_carries_both_new_fields(monkeypatch, tmp_path):
    b = _broker(monkeypatch, tmp_path, metas=[_shared_meta(trained=True)])

    row = (await b.list_my_datasets(context=None))["shared"][0]

    assert row["member_count"] == 2, row
    assert row["has_trained_model"] is True, row


async def test_a_cached_flag_costs_the_listing_NO_artifact_calls(monkeypatch, tmp_path):
    """The cost clause, measured rather than argued.

    The whole point of maintaining the flag is that the steady-state listing
    reads it off the record it already loaded. An implementation that walked
    the splits every time would pass every other arm in this file.
    """
    b = _broker(
        monkeypatch,
        tmp_path,
        metas=[_shared_meta(trained=False)],
        splits={core.splits_dir_path("cells"): {"a.json": {"checkpoint": {"s": 1}}}},
    )

    row = (await b.list_my_datasets(context=None))["shared"][0]

    assert row["has_trained_model"] is False, "the cached flag must win"
    assert b._tcalls == [], b._tcalls


async def test_an_ABSENT_flag_is_computed_rather_than_reported_as_false(
    monkeypatch, tmp_path
):
    """Absence means NOT KNOWN, not NO.

    Every dataset trained before this field existed has no flag. Returning
    False for them is the failure this arm exists to catch, and it is
    invisible to anyone who only tests datasets created after the change.
    """
    b = _broker(
        monkeypatch,
        tmp_path,
        metas=[_shared_meta()],
        splits={core.splits_dir_path("cells"): {"a.json": {"checkpoint": {"s": 1}}}},
    )

    row = (await b.list_my_datasets(context=None))["shared"][0]

    assert row["has_trained_model"] is True, row
    assert b._tcalls, "it must actually have looked"


async def test_the_backfill_walk_happens_ONCE_not_once_per_call(monkeypatch, tmp_path):
    """One walk per dataset per lifetime is the claim; per call is what the
    row forbids. Without the cache write this arm is the only thing between
    the two, since the first call is identical either way."""
    b = _broker(
        monkeypatch,
        tmp_path,
        metas=[_shared_meta()],
        splits={core.splits_dir_path("cells"): {"a.json": {"checkpoint": {"s": 1}}}},
    )

    await b.list_my_datasets(context=None)
    first = len(b._tcalls)
    assert first > 0

    await b.list_my_datasets(context=None)

    assert len(b._tcalls) == first, b._tcalls[first:]
    assert core.read_metadata(ARTIFACT, root=tmp_path)[core.TRAINED_FLAG] is True


async def test_a_dataset_with_no_trained_split_caches_FALSE_too(monkeypatch, tmp_path):
    """The negative half of the cache. Storing only True would leave every
    untrained dataset walking its splits on every single listing -- green on
    correctness, and the cost regression the field was added to remove."""
    b = _broker(
        monkeypatch,
        tmp_path,
        metas=[_shared_meta()],
        splits={core.splits_dir_path("cells"): {"a.json": {"name": "a"}}},
    )

    await b.list_my_datasets(context=None)
    first = len(b._tcalls)
    await b.list_my_datasets(context=None)

    assert len(b._tcalls) == first
    assert core.read_metadata(ARTIFACT, root=tmp_path)[core.TRAINED_FLAG] is False


async def test_the_walk_stops_at_the_first_trained_split(monkeypatch, tmp_path):
    """The question is existential, so twenty labels must not cost twenty
    listings when the first one answers it."""
    meta = _shared_meta()
    meta["labels"] = [{"name": "cells"}, {"name": "nuclei"}]
    b = _broker(
        monkeypatch,
        tmp_path,
        metas=[meta],
        splits={core.splits_dir_path("cells"): {"a.json": {"checkpoint": {"s": 1}}}},
    )

    await b.list_my_datasets(context=None)

    assert ("list", core.splits_dir_path("nuclei")) not in b._tcalls, b._tcalls


# ── who maintains the flag ──────────────────────────────────────────────────


async def test_recording_a_checkpoint_sets_the_flag(monkeypatch, tmp_path):
    b = _broker(
        monkeypatch,
        tmp_path,
        metas=[_shared_meta(trained=False)],
        splits={core.splits_dir_path("cells"): {"a.json": {"name": "a"}}},
    )
    monkeypatch.setattr(
        b, "_require_role", lambda *a, **k: ({}, dict(MANAGER), "manager")
    )

    await b.set_split_checkpoint(
        ARTIFACT, "cells", "a", {"session_id": "s"}, context=None
    )

    assert core.read_metadata(ARTIFACT, root=tmp_path)[core.TRAINED_FLAG] is True


async def test_deleting_a_label_DROPS_the_flag_rather_than_clearing_it(
    monkeypatch, tmp_path
):
    """Invalidate, do not decide.

    The deleted folder contains that label's `splits/`, so a cached True can
    outlive the only checkpoint. Writing False instead would be the opposite
    error, because another label may still be trained -- so the key goes away
    and the next reader recomputes.
    """
    meta = _shared_meta(trained=True)
    meta["labels"] = [{"name": "cells"}, {"name": "nuclei"}]
    b = _broker(monkeypatch, tmp_path, metas=[meta])
    monkeypatch.setattr(
        b, "_require_role", lambda *a, **k: (meta, dict(MANAGER), "manager")
    )

    async def _apply_permissions(_a, _m):
        return None

    monkeypatch.setattr(b, "_apply_permissions", _apply_permissions)

    await b.delete_label(ARTIFACT, "cells", context=None)

    stored = core.read_metadata(ARTIFACT, root=tmp_path)
    assert core.TRAINED_FLAG not in stored, stored


async def test_listing_EVERY_label_refreshes_the_flag_for_free(monkeypatch, tmp_path):
    b = _broker(
        monkeypatch,
        tmp_path,
        metas=[_shared_meta(trained=False)],
        splits={
            core.splits_dir_path("cells"): {"a.json": {"checkpoint": {"s": 1}}},
        },
    )
    meta = core.read_metadata(ARTIFACT, root=tmp_path)
    monkeypatch.setattr(
        b, "_require_role", lambda *a, **k: (meta, dict(MANAGER), "annotator")
    )

    await b.list_splits(ARTIFACT, context=None)

    assert core.read_metadata(ARTIFACT, root=tmp_path)[core.TRAINED_FLAG] is True


async def test_listing_ONE_label_must_NOT_write_the_flag(monkeypatch, tmp_path):
    """The scope arm.

    A single-label listing has not seen the other labels, so "no trained split
    here" is not "none anywhere". Refreshing from it would let opening one
    untrained label's split panel erase a flag another label's checkpoint
    earned -- a wrong answer produced by a read.
    """
    meta = _shared_meta(trained=True)
    meta["labels"] = [{"name": "cells"}, {"name": "nuclei"}]
    b = _broker(monkeypatch, tmp_path, metas=[meta])
    monkeypatch.setattr(
        b, "_require_role", lambda *a, **k: (meta, dict(MANAGER), "annotator")
    )

    await b.list_splits(ARTIFACT, label="nuclei", context=None)

    assert core.read_metadata(ARTIFACT, root=tmp_path)[core.TRAINED_FLAG] is True


# ── compatibility with the callers that read this payload positionally ──────


async def test_the_existing_keys_keep_their_names_and_their_order(
    monkeypatch, tmp_path
):
    """The frontend reads parts of this response positionally, so an added key
    is safe and a renamed or reordered one is not. Pinning the prefix catches
    a reorder; pinning only the set would not."""
    b = _broker(monkeypatch, tmp_path, metas=[_shared_meta(trained=False)])

    row = (await b.list_my_datasets(context=None))["shared"][0]

    assert list(row)[:5] == [
        "artifact_id",
        "name",
        "description",
        "role",
        "labels",
    ], list(row)
