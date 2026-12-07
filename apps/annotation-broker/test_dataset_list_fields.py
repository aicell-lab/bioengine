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
trained before this field existed reads as never trained), refreshing the
flag from a SINGLE-label split listing (a label with no trained split then
clears a flag another label's checkpoint earned), and -- the one review
found -- answering ``False`` from a walk that COULD NOT LOOK, which the cache
then makes permanent.

``has_trained_model`` therefore has three states, not two. ``True`` and
``False`` are findings; ``None`` means the walk could not see the whole
dataset, and only a finding is ever stored. The arms at the end of this file
hold both halves of that: a failed listing or an unreadable split document
must not cache a negative, and an ABSENT splits directory must still count as
a clean walk -- otherwise every untrained dataset answers "not known" for ever
and the cost regression comes back through the correctness fix.

The payload has two lists, ``owned`` and ``shared``, because the clause asks
for both fields on a dataset the caller OWNS as well as on one shared with
them, and the listing used to filter the owner out entirely.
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


def _broker(monkeypatch, tmp_path, *, metas, splits=None, caller=None, fail=()):
    """A real broker whose artifact surface is counted, not faked away.

    `splits` maps a splits directory path to `{filename: document}`. Every
    read of it is recorded in `b._tcalls`, which is what lets an arm assert
    that a listing made NO artifact calls -- the cost claim this change rests
    on, and the one a stub that answered instantly would hide.

    `fail` names directory paths whose LISTING fails, and file paths whose READ
    fails, the way the real artifact surface fails: not by raising out of the
    broker, but by the swallowing `except` inside `_list_files_safe` and
    `_read_json_file`. `_list_files_or_none` is the variant that reports that
    as `None` instead of as an empty directory, which is the distinction the
    cached negative depends on, so both are faked here and an arm can choose.
    """
    b = bk.AnnotationBroker()
    monkeypatch.setattr(bk, "STATE_ROOT", tmp_path)
    for meta in metas:
        core.write_metadata(meta, root=tmp_path)

    docs = dict(splits or {})
    calls = []
    broken = set(fail)

    def _entries(dir_path):
        return [
            {"name": name, "type": "file"} for name in sorted(docs.get(dir_path, {}))
        ]

    async def _list_files_safe(_a, dir_path, *args, **kwargs):
        calls.append(("list", dir_path))
        # What the real one does on a failure it does not re-raise: an empty
        # directory, indistinguishable from a directory that is empty.
        return [] if dir_path in broken else _entries(dir_path)

    async def _list_files_or_none(_a, dir_path, *args, **kwargs):
        calls.append(("list", dir_path))
        return None if dir_path in broken else _entries(dir_path)

    async def _read_json_file(_a, path, default=None):
        calls.append(("read", path))
        if path in broken:
            return default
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
    monkeypatch.setattr(b, "_ctx_user", lambda context: dict(caller or MANAGER))
    monkeypatch.setattr(b, "_list_files_safe", _list_files_safe)
    monkeypatch.setattr(b, "_list_files_or_none", _list_files_or_none)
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


# ── the OWNER's own datasets carry the fields too ───────────────────────────
#
# Found in review: the listing filtered the owner out, so the two fields
# reached shared datasets and not owned ones, and the page was back to one
# call per owned row -- the exact cost this payload removes. The clause asks
# for both fields "for a dataset the caller owns and for one shared with the
# caller as manager", and every arm above used a manager.


def _owned_meta(trained=None, **extra):
    """A dataset the fixture's OWNER caller sees: `resolve_role` returns
    "owner", which the listing used to skip entirely."""
    meta = _meta(labels=[{"name": "cells"}], **extra)
    if trained is not None:
        meta[core.TRAINED_FLAG] = trained
    return meta


async def test_an_OWNED_dataset_carries_both_fields(monkeypatch, tmp_path):
    b = _broker(monkeypatch, tmp_path, metas=[_owned_meta(trained=True)], caller=OWNER)

    payload = await b.list_my_datasets(context=None)

    assert payload["owned"], f"the caller's own dataset is missing: {payload}"
    row = payload["owned"][0]
    assert row["role"] == "owner", row
    assert row["member_count"] == 1, row
    assert row["has_trained_model"] is True, row


async def test_an_owned_dataset_does_NOT_arrive_in_shared(monkeypatch, tmp_path):
    """`shared` keeps its meaning.

    Its role filter is read by existing callers, so an owner row appearing
    there with `role: "owner"` would change what the list is -- which is why
    the fix adds a key rather than widening the filter.
    """
    b = _broker(monkeypatch, tmp_path, metas=[_owned_meta(trained=False)], caller=OWNER)

    payload = await b.list_my_datasets(context=None)

    assert payload["shared"] == [], payload["shared"]
    assert [r["artifact_id"] for r in payload["owned"]] == [ARTIFACT]


async def test_a_stranger_sees_the_dataset_in_NEITHER_list(monkeypatch, tmp_path):
    """The control for the two arms above.

    Both assert a row is present; without this one, a listing that returned
    every dataset to everybody would satisfy them, and `owned` would be a
    privacy hole rather than a field.
    """
    b = _broker(
        monkeypatch,
        tmp_path,
        metas=[_owned_meta(trained=True)],
        caller={"id": "github|99", "email": "stranger@example.org"},
    )

    payload = await b.list_my_datasets(context=None)

    assert payload == {"owned": [], "shared": []}, payload


async def test_an_owned_dataset_with_no_flag_is_computed_and_cached(
    monkeypatch, tmp_path
):
    """The backfill has to work on the owned path too, not just the shared
    one, or owned rows walk their splits on every listing for ever."""
    b = _broker(
        monkeypatch,
        tmp_path,
        metas=[_owned_meta()],
        splits={core.splits_dir_path("cells"): {"a.json": {"checkpoint": {"s": 1}}}},
        caller=OWNER,
    )

    first = (await b.list_my_datasets(context=None))["owned"][0]
    walked = len(b._tcalls)
    second = (await b.list_my_datasets(context=None))["owned"][0]

    assert first["has_trained_model"] is True
    assert second["has_trained_model"] is True
    assert walked > 0 and len(b._tcalls) == walked, b._tcalls[walked:]


# ── a walk that could not see everything must NOT cache a negative ──────────
#
# Found in review: `_list_files_safe` reports a failed listing as an empty
# directory and `_read_json_file` reports a failed read as its default, so the
# walk counted "I could not look" as "there is no checkpoint" -- and then
# cached it. The cache is what stops the walk happening again, so a one-off
# error turned a trained dataset into an untrained one until somebody opened
# its training view.


async def test_a_FAILED_LISTING_leaves_the_answer_not_known(monkeypatch, tmp_path):
    b = _broker(
        monkeypatch,
        tmp_path,
        metas=[_shared_meta()],
        splits={core.splits_dir_path("cells"): {"a.json": {"checkpoint": {"s": 1}}}},
        fail=[core.splits_dir_path("cells")],
    )

    row = (await b.list_my_datasets(context=None))["shared"][0]

    assert row["has_trained_model"] is None, (
        "a listing that failed was reported as a definite answer; the field "
        "has three states and this is the third"
    )
    stored = core.read_metadata(ARTIFACT, root=tmp_path)
    assert core.TRAINED_FLAG not in stored, (
        f"a negative built on a failed listing was CACHED: {stored}. The cache "
        "is what stops the walk, so this one would never be revisited."
    )


async def test_the_next_listing_RECOVERS_after_a_failed_listing(monkeypatch, tmp_path):
    """Not knowing has to be temporary.

    The arm above proves nothing was stored; this one proves the consequence
    that matters -- the dataset is answered correctly once the artifact is
    reachable again, with no human intervention.
    """
    dir_path = core.splits_dir_path("cells")
    b = _broker(
        monkeypatch,
        tmp_path,
        metas=[_shared_meta()],
        splits={dir_path: {"a.json": {"checkpoint": {"s": 1}}}},
        fail=[dir_path],
    )

    assert (await b.list_my_datasets(context=None))["shared"][0][
        "has_trained_model"
    ] is None

    b = _broker(
        monkeypatch,
        tmp_path,
        metas=[core.read_metadata(ARTIFACT, root=tmp_path)],
        splits={dir_path: {"a.json": {"checkpoint": {"s": 1}}}},
    )

    assert (await b.list_my_datasets(context=None))["shared"][0][
        "has_trained_model"
    ] is True
    assert core.read_metadata(ARTIFACT, root=tmp_path)[core.TRAINED_FLAG] is True


async def test_an_UNREADABLE_split_document_leaves_the_answer_not_known(
    monkeypatch, tmp_path
):
    """The read half, which fails differently from the listing half.

    `_read_json_file` signals failure by returning the default it was given,
    so a default of `None` makes a failed read look exactly like a document
    that says nothing. The walk passes a sentinel instead; without it this arm
    is red and the dataset is cached as untrained.
    """
    dir_path = core.splits_dir_path("cells")
    b = _broker(
        monkeypatch,
        tmp_path,
        metas=[_shared_meta()],
        splits={dir_path: {"a.json": {"checkpoint": {"s": 1}}}},
        fail=[f"{dir_path}/a.json"],
    )

    row = (await b.list_my_datasets(context=None))["shared"][0]

    assert row["has_trained_model"] is None, row
    assert core.TRAINED_FLAG not in core.read_metadata(ARTIFACT, root=tmp_path)


async def test_an_ABSENT_splits_directory_is_a_CLEAN_walk_and_caches_False(
    monkeypatch, tmp_path
):
    """THE ARM THAT KEEPS THE FIX FROM EATING THE FEATURE.

    An untrained dataset has no `splits/` directory at all, and that is the
    common case. If absence were treated as a failed listing, every untrained
    dataset would answer "not known" for ever, never cache, and walk on every
    listing -- the cost regression this field exists to remove, reintroduced
    by the correctness fix.

    It is safe because absence does not raise. Measured read-only against the
    live artifact manager: `list_files` on a directory that does not exist,
    and on a nested path under it, returned an empty list both times, while
    the same artifact's root listing returned 101 entries in that session.
    """
    b = _broker(monkeypatch, tmp_path, metas=[_shared_meta()], splits={})

    row = (await b.list_my_datasets(context=None))["shared"][0]

    assert row["has_trained_model"] is False, row
    assert core.read_metadata(ARTIFACT, root=tmp_path)[core.TRAINED_FLAG] is False


async def test_a_TRAINED_split_found_before_a_failure_still_answers_True(
    monkeypatch, tmp_path
):
    """A checkpoint that WAS seen is a finding, and no unreadable sibling
    takes it away. The walk short-circuits on it, so the second label is never
    reached and its failure never arises -- asserted, because a version that
    gathered everything first and then checked completeness would downgrade a
    true answer to "not known"."""
    meta = _shared_meta()
    meta["labels"] = [{"name": "cells"}, {"name": "nuclei"}]
    b = _broker(
        monkeypatch,
        tmp_path,
        metas=[meta],
        splits={core.splits_dir_path("cells"): {"a.json": {"checkpoint": {"s": 1}}}},
        fail=[core.splits_dir_path("nuclei")],
    )

    row = (await b.list_my_datasets(context=None))["shared"][0]

    assert row["has_trained_model"] is True, row
    assert core.read_metadata(ARTIFACT, root=tmp_path)[core.TRAINED_FLAG] is True


async def test_a_SHORT_split_listing_must_not_refresh_the_flag(monkeypatch, tmp_path):
    """`list_splits` over all labels refreshes the flag for free, and the same
    conflation lives there: a failed listing leaves `summaries` short, and
    `any(...)` over a short list is False. A cached True must survive it."""
    meta = _shared_meta(trained=True)
    meta["labels"] = [{"name": "cells"}, {"name": "nuclei"}]
    b = _broker(
        monkeypatch,
        tmp_path,
        metas=[meta],
        splits={core.splits_dir_path("cells"): {"a.json": {"checkpoint": {"s": 1}}}},
        fail=[core.splits_dir_path("cells")],
    )
    monkeypatch.setattr(
        b, "_require_role", lambda *a, **k: (meta, dict(MANAGER), "annotator")
    )

    await b.list_splits(ARTIFACT, context=None)

    stored = core.read_metadata(ARTIFACT, root=tmp_path)
    assert (
        stored[core.TRAINED_FLAG] is True
    ), f"a failed split listing overwrote a known True with False: {stored}"


# ── the walk's failures must not escape the LISTING ──────────────────────────
#
# Found in review, and it was invisible to every arm above because they all
# stub `_read_json_file`. The real one guards only the `get_file` call:
# `resp.raise_for_status()` and `resp.json()` raise straight through it, and
# `_list_files_or_none` re-raises a send failure on purpose. So ONE HTTP 503,
# or one `.json` under `splits/` that is valid JSON but not an object, made
# `list_my_datasets` raise for EVERY dataset in the call -- including the ones
# that were perfectly readable -- because the walk runs inside the listing loop
# for any dataset whose flag is not stored yet.
#
# These arms therefore run the REAL `_read_json_file` and the REAL
# `_list_files_or_none` over a fake artifact manager and HTTP client. Stubbing
# either is what hid the defect, so a stub here would hide it again.


class _Resp:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def _real_reads(b, monkeypatch, *, files, responses, list_raises=None):
    """Re-arm *b* with its OWN `_read_json_file` and `_list_files_or_none`.

    `files` maps a directory path to the filenames `list_files` reports.
    `responses` maps a file path to the `_Resp` its download returns.
    `list_raises` maps a directory path to an exception `list_files` raises.

    Every key may also be a `(artifact_id, path)` pair, and that form wins over
    the bare path. It is needed rather than decorative: two datasets with a
    label of the same name have the SAME splits directory path, so a fake keyed
    on the path alone gives the second dataset the first one's failure -- which
    silently turned the "one broken dataset does not take out the others" arm
    into an arm where both were broken.
    """

    def _pick(table, artifact_id, path, default=None):
        table = table or {}
        if (artifact_id, path) in table:
            return table[(artifact_id, path)]
        return table.get(path, default)

    class _AM:
        async def list_files(self, artifact_id, dir_path=None, stage=False, **kw):
            exc = _pick(list_raises, artifact_id, dir_path)
            if exc is not None:
                raise exc
            names = _pick(files, artifact_id, dir_path, [])
            return [{"name": n, "type": "file"} for n in names]

        async def get_file(self, artifact_id=None, file_path=None, stage=False, **kw):
            return f"https://example.invalid/{artifact_id}//{file_path}"

    class _HTTP:
        async def get(self, url):
            rest = url.split("https://example.invalid/", 1)[1]
            artifact_id, _, path = rest.partition("//")
            return _pick(responses, artifact_id, path, _Resp(404))

    b._am = _AM()
    b._http = _HTTP()
    cls = type(b)
    monkeypatch.setattr(b, "_read_json_file", cls._read_json_file.__get__(b))
    monkeypatch.setattr(b, "_list_files_or_none", cls._list_files_or_none.__get__(b))
    return b


#: Derived, not written out: the folder name is `label_<name>` with an
#: underscore and guessing it as `labels/cells/splits` made every arm in
#: this section read an empty directory -- including the CONTROL, which is
#: the only reason it was caught rather than shipped as six vacuous passes.
_SPLITS = core.splits_dir_path("cells")


async def test_a_REAL_read_of_a_trained_split_answers_True_and_caches_it(
    monkeypatch, tmp_path
):
    """THE CONTROL FOR THIS SECTION.

    Every arm below asserts that a failing real read answers "not known". If
    the real read path could not find a checkpoint even when one is there --
    a wrong URL, a wrong directory, a `get_file` signature that does not match
    -- all of them would pass while measuring nothing. So assert the healthy
    path through the same plumbing first.
    """
    b = _broker(monkeypatch, tmp_path, metas=[_shared_meta()])
    _real_reads(
        b,
        monkeypatch,
        files={_SPLITS: ["train.json"]},
        responses={
            f"{_SPLITS}/train.json": _Resp(200, {"checkpoint": {"path": "best.pt"}})
        },
    )

    row = (await b.list_my_datasets(context=None))["shared"][0]

    assert row["has_trained_model"] is True, row
    stored = core.read_metadata(ARTIFACT, root=tmp_path)
    assert stored[core.TRAINED_FLAG] is True, stored


async def test_an_HTTP_503_on_one_split_does_not_fail_the_whole_listing(
    monkeypatch, tmp_path
):
    """The defect review reproduced. `raise_for_status()` is outside
    `_read_json_file`'s guard, so this used to come out of `list_my_datasets`
    as `RuntimeError: HTTP 503`."""
    b = _broker(monkeypatch, tmp_path, metas=[_shared_meta()])
    _real_reads(
        b,
        monkeypatch,
        files={_SPLITS: ["train.json"]},
        responses={f"{_SPLITS}/train.json": _Resp(503)},
    )

    payload = await b.list_my_datasets(context=None)

    row = payload["shared"][0]
    assert row["has_trained_model"] is None, (
        f"a 503 on one split document produced {row['has_trained_model']!r}; it "
        "must be 'not known', because a stored False is never looked behind again"
    )
    stored = core.read_metadata(ARTIFACT, root=tmp_path)
    assert core.TRAINED_FLAG not in stored, (
        f"an answer built on a failed read was cached: {stored}. The next "
        "listing would then report a trained dataset as untrained for ever."
    )


async def test_a_BROKEN_dataset_does_not_take_out_the_OTHER_datasets(
    monkeypatch, tmp_path
):
    """The part of the finding that makes it more than a per-row cosmetic.

    The walk runs inside the listing loop, so before this fix a single
    unreadable dataset raised out of the whole call and the page showed
    nothing -- not even the datasets whose splits read fine.
    """
    other = core.new_metadata("ws/ok", OWNER)
    other.update(managers=[MANAGER], labels=[{"name": "cells"}])
    b = _broker(monkeypatch, tmp_path, metas=[_shared_meta(), other])
    _real_reads(
        b,
        monkeypatch,
        files={(ARTIFACT, _SPLITS): ["train.json"]},
        responses={(ARTIFACT, f"{_SPLITS}/train.json"): _Resp(503)},
    )

    rows = {
        r["artifact_id"]: r for r in (await b.list_my_datasets(context=None))["shared"]
    }

    assert set(rows) == {ARTIFACT, "ws/ok"}, rows
    assert rows[ARTIFACT]["has_trained_model"] is None, rows[ARTIFACT]
    assert rows["ws/ok"]["has_trained_model"] is False, (
        f"the readable dataset did not get a finding: {rows['ws/ok']}. Its own "
        "splits directory is absent, which is a CLEAN walk and caches False."
    )
    assert core.read_metadata("ws/ok", root=tmp_path)[core.TRAINED_FLAG] is False


async def test_a_SEND_FAILURE_from_the_listing_is_not_known_rather_than_raised(
    monkeypatch, tmp_path
):
    """`_list_files_or_none` re-raises a send failure deliberately, which is
    right for a caller that can report it and wrong for one rendering a page.
    Swallowing it here is the decision this arm records: a dead connection
    surfaces on the next call anyway, and it must not cost the whole list."""
    b = _broker(monkeypatch, tmp_path, metas=[_shared_meta()])
    _real_reads(
        b,
        monkeypatch,
        files={},
        responses={},
        list_raises={_SPLITS: RuntimeError("Failed to send the request")},
    )
    # CONTROL: the exception really is one the broker classifies as a send
    # failure, or this arm would be re-measuring the ordinary path above.
    assert bk._is_send_failure(RuntimeError("Failed to send the request"))

    row = (await b.list_my_datasets(context=None))["shared"][0]

    assert row["has_trained_model"] is None, row
    assert core.TRAINED_FLAG not in core.read_metadata(ARTIFACT, root=tmp_path)


async def test_a_split_document_that_is_not_an_OBJECT_is_not_known(
    monkeypatch, tmp_path
):
    """Valid JSON, wrong shape — a list rather than an object. `resp.json()`
    succeeds, so no guard sees it, and `split_doc_is_trained` would raise on
    it. This is also the one case that stays incomplete for good, which is why
    the listing reports "not known" instead of caching either answer."""
    b = _broker(monkeypatch, tmp_path, metas=[_shared_meta()])
    _real_reads(
        b,
        monkeypatch,
        files={_SPLITS: ["train.json"]},
        responses={f"{_SPLITS}/train.json": _Resp(200, ["not", "an", "object"])},
    )

    row = (await b.list_my_datasets(context=None))["shared"][0]

    assert row["has_trained_model"] is None, row
    assert core.TRAINED_FLAG not in core.read_metadata(ARTIFACT, root=tmp_path)


async def test_UNPARSEABLE_json_is_not_known_rather_than_raised(monkeypatch, tmp_path):
    """`resp.json()` itself raising — the other half of the unguarded pair."""
    b = _broker(monkeypatch, tmp_path, metas=[_shared_meta()])
    _real_reads(
        b,
        monkeypatch,
        files={_SPLITS: ["train.json"]},
        responses={f"{_SPLITS}/train.json": _Resp(200, ValueError("not json"))},
    )

    row = (await b.list_my_datasets(context=None))["shared"][0]

    assert row["has_trained_model"] is None, row
    assert core.TRAINED_FLAG not in core.read_metadata(ARTIFACT, root=tmp_path)


async def test_a_trained_split_found_BEFORE_an_unreadable_one_still_answers_True(
    monkeypatch, tmp_path
):
    """The short circuit survives the restructure.

    The walk now raises out of a per-label helper, so the ordering question is
    live again: a checkpoint that WAS seen must win over a sibling that could
    not be read, or a dataset with one broken split document loses a finding it
    had already made.
    """
    b = _broker(monkeypatch, tmp_path, metas=[_shared_meta()])
    _real_reads(
        b,
        monkeypatch,
        files={_SPLITS: ["a_train.json", "b_val.json"]},
        responses={
            f"{_SPLITS}/a_train.json": _Resp(200, {"checkpoint": {"path": "best.pt"}}),
            f"{_SPLITS}/b_val.json": _Resp(503),
        },
    )

    row = (await b.list_my_datasets(context=None))["shared"][0]

    assert row["has_trained_model"] is True, row
    assert core.read_metadata(ARTIFACT, root=tmp_path)[core.TRAINED_FLAG] is True
