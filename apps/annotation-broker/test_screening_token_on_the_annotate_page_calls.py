"""A screening link has to work on every call the annotate page makes.

The capability landed on three of them -- read an image, mint save URLs, mark an
image finished -- and the page makes three more. So somebody sent a screening
link opens it, the image renders, and then the page fails on a call that refuses
an identity-less caller: it cannot learn which label to annotate into, it cannot
read back its own earlier work to refine it, and it cannot compute the embedding
that interactive segmentation needs. The link is live, the scope is correct, and
the page does not work.

WHAT MAKES `get_dataset` ADMISSIBLE, since it is the one addition here that is
not per-image and therefore looks like a hole in the allow-list. A screening
grant is scoped against a dataset's IMAGE LIST, so anything that hands a link
holder that list undoes the scope while every per-image check still passes.
`get_dataset` serves broker metadata, which carries labels and members and no
image list at all -- the manifest lives in the dataset's own files, reachable
only through methods that take no screening token, which `test_screening_route`
asserts on their signatures. Arm 5 is what keeps that true as the record grows:
it puts an image list INTO the stored metadata and requires it not to come out.

THE SCOPE CHECK IS SKIPPED ON THAT ONE CALL, because there is no image to check
one against, and that is asked for BY NAME rather than by passing a placeholder
stem to the per-image check. `screening_grant_refusal` has no default for
`image_stem` on purpose, so the permissive question cannot be asked by accident;
arm 10 pins both halves of that, since the easiest way to implement this feature
is also the one that quietly makes every per-image path permissive.

A SCREENING CALLER IS AN OUTSIDER. They were sent one URL and joined nothing, so
the dataset read hands back a PROJECTION rather than the record with the
sensitive parts removed -- the same decision, for the same reason, as the public
gallery card, whose comment in ``broker_core`` records why publishing an owner's
account id was wrong even though it is not an email address.

Plain pytest. The store and the role lookup are stubbed by the fixture this
imports from ``test_screening_route``; `_authorise_image`, `_authorise_dataset`
and every screening function are NOT, because they are what is under test.
"""

from __future__ import annotations

import inspect
import time

import pytest

import broker_core as core
from test_broker_ngff import bk
from test_screening_route import (
    ARTIFACT,
    GRANTED,
    IMAGES,
    LABEL,
    OTHER_ARTIFACT,
    THIRD,
    _broker,
    _mint,
)

MODEL = "vit_b_lm"
OWNER = {"id": "github|49943582", "email": "owner@example.org"}
COLLEAGUE = "github|000111"

# A record with everything in it that a real one carries, plus one field that a
# real one does not carry YET. See arm 5.
FULL_METADATA = {
    "artifact_id": ARTIFACT,
    "owner": dict(OWNER),
    "managers": [{"id": "m1", "email": "m1@example.org"}],
    "annotators": [{"id": "a1", "email": "a1@example.org"}],
    "access_requests": [{"id": "r1", "email": "r1@example.org"}],
    "public": False,
    "created_at": "2026-01-01T00:00:00Z",
    "updated_at": "2026-01-01T00:00:00Z",
    "revision": 7,
}

ANON = {"user": {"is_anonymous": True, "id": "http-anonymous"}}


def _screened(monkeypatch, *, role="manager", user="u1", metadata=None):
    """A broker plus a file listing, for the two per-image page calls.

    `_broker` stubs the store's JSON reads but not its directory listing, which
    is what `get_my_annotation_url` and `get_embedding_urls` read. `files` maps
    a directory to the names in it and is writable by an arm, so one run can
    cover "this annotator has an earlier annotation" and "a colleague does".

    `user` is forwarded because the fixture's `_require_role` resolves the
    caller from THIS argument and ignores the `context` passed to the method --
    deliberately, since those arms are not about role resolution. So an arm that
    seeds a user's annotation folder has to name the user here, or it seeds a
    directory the request never reads and the result is an empty-looking pass.
    """
    b, docs = _broker(
        monkeypatch,
        role=role,
        user=user,
        metadata=metadata if metadata else dict(FULL_METADATA),
    )
    files: dict = {}

    async def _list_files_safe(_artifact_id, dir_path, stage=True):
        return [{"name": n, "type": "file"} for n in files.get(dir_path, [])]

    monkeypatch.setattr(b, "_list_files_safe", _list_files_safe)
    return b, docs, files


def _annotation_pair(label, user_id, stem, timestamp="20260102-030405"):
    """The (png, geojson) names one save writes, taken from the WRITER.

    Built with `annotation_save_paths` rather than formatted here, so an arm
    cannot pass because this file and the parser agree on a shape the real save
    path does not use.
    """
    paths = core.annotation_save_paths(label, user_id, stem, timestamp)
    names = [str(p).rsplit("/", 1)[-1] for p in paths.values() if isinstance(p, str)]
    return [n for n in names if n.endswith((".png", ".geojson"))]


# A `token` of None OMITS the argument rather than passing None, and that is
# load-bearing for the arms about the logged-in path. Those arms have to hold
# BEFORE this feature exists as well as after -- that is what makes them
# must-survive controls rather than scenery -- and a call that named a parameter
# the method did not yet have would fail for a reason that has nothing to do
# with what is being asserted. Omitting it also makes every no-token call here
# exactly the call an existing caller makes, which is the claim being checked:
# that a logged-in annotator is unaffected.
def _kw(token):
    return {"screening_token": token} if token is not None else {}


async def _dataset(b, token=None, context=None, artifact_id=ARTIFACT):
    return await bk.AnnotationBroker.get_dataset(
        b,
        artifact_id=artifact_id,
        context=context if context is not None else ANON,
        **_kw(token),
    )


async def _my_annotation(b, stem, token=None, label=LABEL, context=None):
    return await bk.AnnotationBroker.get_my_annotation_url(
        b,
        artifact_id=ARTIFACT,
        label=label,
        image_stem=stem,
        context=context if context is not None else ANON,
        **_kw(token),
    )


async def _embedding(b, stem, token=None, context=None):
    return await bk.AnnotationBroker.get_embedding_urls(
        b,
        artifact_id=ARTIFACT,
        image_stem=stem,
        model_type=MODEL,
        context=context if context is not None else ANON,
        **_kw(token),
    )


# --- arm 1: the allow-list, positively ------------------------------------


def test_reading_a_methods_parameters_sees_the_real_ones():
    """THE CONTROL FOR THE TWO ALLOW-LIST ARMS, and it has already fired once.

    Both the arm below and ``test_screening_route``'s negative twin work by
    reading a method's parameter list. Every method they name is wrapped by the
    ``bioengine.method`` stub, and a wrapper whose own parameters are
    ``(self, *args, **kwargs)`` makes "screening_token is not in this
    signature" trivially true of EVERY method -- including the three that take
    one. Measured in the worker image before this was fixed: all eleven
    reported ``['self', 'args', 'kwargs']``, so the negative arm was asserting
    nothing at all and would have kept passing through the exact change it
    guards against.

    This asserts the technique works, against a parameter nobody will remove,
    so a wrapper that goes opaque again fails HERE -- loudly and in one place --
    instead of quietly draining the arms that depend on it.
    """
    # Every method either allow-list arm names. Transparency is asserted as the
    # ABSENCE of the wrapper's own catch-alls, which is the actual property and
    # is also true of a method that takes nothing but `self` --
    # `list_public_datasets` is one, so requiring some named parameter of all of
    # them would fail for a reason that has nothing to do with the wrapper.
    for name in (
        "get_dataset",
        "get_image_url",
        "get_save_urls",
        "mark_image_finished",
        "get_my_annotation_url",
        "get_embedding_urls",
        "get_dataset_index",
        "list_my_datasets",
        "list_public_datasets",
        "sync_image_manifest",
        "get_training_urls",
    ):
        params = list(inspect.signature(getattr(bk.AnnotationBroker, name)).parameters)
        assert "args" not in params and "kwargs" not in params, (
            f"reading {name}'s parameters yields {params}, which is the "
            "wrapper's own signature and not the method's. Every allow-list "
            "assertion about a screening_token is vacuous in this state"
        )

    # And the positive half, on a method that does take parameters: absence of
    # the catch-alls would also be satisfied by a signature of `()`.
    index = list(inspect.signature(bk.AnnotationBroker.get_dataset_index).parameters)
    assert (
        "artifact_id" in index
    ), f"get_dataset_index's real parameters are not visible: {index}"


def test_the_annotate_pages_other_three_calls_accept_a_screening_token():
    """The allow-list from the other side, asserted on the signature.

    ``test_screening_route`` pins which methods must NOT take a screening token.
    This pins the ones that must, and it is the arm that fails outright before
    the wiring exists rather than failing somewhere inside a request.
    """
    for name in ("get_dataset", "get_my_annotation_url", "get_embedding_urls"):
        fn = getattr(bk.AnnotationBroker, name)
        params = inspect.signature(fn).parameters
        assert "screening_token" in params, (
            f"{name} takes no screening_token, so a link holder's page cannot "
            "call it and the annotate route stops part-way through"
        )
        # The token is OPTIONAL, or every existing logged-in caller breaks.
        assert params["screening_token"].default is not inspect.Parameter.empty, name


# --- arms 2-6: reading the dataset -----------------------------------------


@pytest.mark.asyncio
async def test_a_link_holder_can_read_the_datasets_labels(monkeypatch):
    """The call that has to work before annotating is possible at all."""
    b, _docs, _files = _screened(monkeypatch)
    out = await _mint(b)

    result = await _dataset(b, out["token"])

    names = [
        lbl.get("name") if isinstance(lbl, dict) else lbl
        for lbl in (result.get("labels") or [])
    ]
    assert LABEL in names, (
        "a screening link cannot learn which label to annotate into, so the "
        f"page has nothing to save under: {result}"
    )


@pytest.mark.asyncio
async def test_a_link_holder_is_told_its_role_by_name(monkeypatch):
    """So the page branches on what it IS, not on what is missing from the payload."""
    b, _docs, _files = _screened(monkeypatch)
    out = await _mint(b)

    result = await _dataset(b, out["token"])

    assert (
        result.get("role") == "screening"
    ), f"the dataset read does not say the caller is a screening link: {result!r}"


@pytest.mark.asyncio
async def test_the_datasets_record_is_not_handed_to_a_link_holder(monkeypatch):
    """An outsider gets the labels, not the people.

    The member lists are withheld from any non-manager already. `owner` was not,
    and it is a stable account identifier for a named individual -- the field
    the public gallery card refuses to publish for this exact reason.
    """
    b, _docs, _files = _screened(monkeypatch)
    out = await _mint(b)

    # CONTROL: the record really does carry all of this, so an absence below is
    # the projection and not an empty fixture.
    assert all(
        k in FULL_METADATA for k in ("owner", "managers", "annotators")
    ), "CONTROL: the fixture metadata lacks the fields this arm is about"
    full = await _dataset(b, None, context={"user": {"id": "m1"}})
    assert full.get("owner") == OWNER, (
        f"CONTROL: the manager read does not carry the owner either, so this "
        f"arm cannot tell a projection from a fixture that never had one: {full!r}"
    )

    result = await _dataset(b, out["token"])

    leaked = [
        k for k in ("owner", "managers", "annotators", "access_requests") if k in result
    ]
    assert not leaked, (
        f"a screening link holder was handed {leaked} -- they were sent one URL "
        f"and joined nothing: {result!r}"
    )
    blob = repr(result)
    assert (
        OWNER["id"] not in blob and OWNER["email"] not in blob
    ), f"the owner's identity reached a link holder by another route: {blob}"


@pytest.mark.asyncio
async def test_an_annotator_still_gets_the_whole_record(monkeypatch):
    """MUST SURVIVE, and green at both heads -- which is why it passes no token.

    The projection is for the screening path only. A version that applied it to
    every non-manager would satisfy every arm above and silently strip the
    owner from the dataset page a real annotator uses.
    """
    b, _docs, _files = _screened(monkeypatch, role="annotator")

    result = await _dataset(b, None, context={"user": {"id": "a1"}})

    assert (
        result.get("owner") == OWNER
    ), f"an ordinary annotator lost the owner field: {result!r}"
    assert result.get("role") == "annotator", result
    assert result.get("created_at") == FULL_METADATA["created_at"], result
    # Unchanged pre-existing behaviour, asserted so the projection cannot be
    # mistaken for what withholds these.
    assert "managers" not in result and "annotators" not in result, result


@pytest.mark.asyncio
async def test_a_logged_in_annotator_is_unaffected_on_the_two_per_image_calls(
    monkeypatch,
):
    """MUST SURVIVE, green at both heads, and the other half of "unaffected".

    Both calls had their guard swapped from `_require_role` to
    `_authorise_image`. With no token that helper IS `_require_role`, which is
    an easy claim to make and an easy one to get wrong -- a wiring that read the
    grant unconditionally, or that resolved the caller from the grant even when
    there was none, would pass every screening arm in this file and break the
    logged-in annotator on the two calls nobody re-tested.

    So it asserts the ordinary result for a real annotator: their own folder is
    read back, and an embedding is minted. Neither call is passed a token.
    """
    b, _docs, files = _screened(monkeypatch, role="annotator", user="a1")
    me = {"user": {"id": "a1", "email": "a1@example.org"}}
    stem = GRANTED[0]

    mine = core.user_label_dir(LABEL, "a1")
    files[mine] = _annotation_pair(LABEL, "a1", stem)
    # CONTROL: there is a complete (png, geojson) pair to find. It does NOT
    # establish that this is the folder the request reads -- that follows from
    # `user="a1"` above, since the fixture resolves the caller from that and not
    # from `context`, and getting it wrong leaves `exists: False` looking exactly
    # like the feature having broken the logged-in path.
    assert len(files[mine]) == 2, f"CONTROL: incomplete pair {files[mine]}"

    refine = await _my_annotation(b, stem, context=me)
    assert refine.get("exists") is True, (
        f"a logged-in annotator can no longer read back their own annotation: "
        f"{refine!r}"
    )
    assert mine in refine["geojson_read_url"], refine

    emb = await _embedding(b, stem, context=me)
    assert emb.get(
        "embedding_put_url"
    ), f"a logged-in annotator can no longer get an embedding URL: {emb!r}"

    # And the refusal still works for somebody with no role at all, so this
    # fixture is not simply permitting everything.
    b2, _d2, _f2 = _screened(monkeypatch, role="none")
    with pytest.raises(PermissionError):
        await _embedding(b2, stem, context={"user": {"id": "nobody"}})


@pytest.mark.asyncio
async def test_a_link_holder_cannot_learn_what_else_is_in_the_dataset(monkeypatch):
    """The arm that keeps `get_dataset` admissible as the record grows.

    A screening grant is scoped against the dataset's image list, so serving
    that list to a link holder would undo the scope while every per-image check
    still passed. Today broker metadata carries no image list -- which is
    exactly why a redaction would not catch the day it does. So this stores one
    and requires it not to come out, which an allow-list satisfies and a
    pop-the-sensitive-fields implementation does not.
    """
    meta = dict(FULL_METADATA)
    meta["images"] = [{"stem": s} for s in IMAGES]
    b, _docs, _files = _screened(monkeypatch, metadata=meta)
    out = await _mint(b)

    # CONTROL: the ungranted image really is in the record being read.
    manager_view = await _dataset(b, None, context={"user": {"id": "m1"}})
    assert THIRD in repr(manager_view), (
        f"CONTROL: the stored record does not contain {THIRD}, so this arm "
        f"would pass against any implementation: {manager_view!r}"
    )

    result = await _dataset(b, out["token"])

    blob = repr(result)
    for stem in IMAGES:
        assert stem not in blob, (
            f"the dataset read handed a link holder the image {stem!r}. A "
            "screening grant is scoped against this list, so serving it here "
            f"defeats the scope every per-image check still enforces: {blob}"
        )


@pytest.mark.asyncio
async def test_a_dead_link_cannot_read_the_dataset_and_says_which_way(monkeypatch):
    """Revoked and expired are different answers here too.

    The dataset read skips the SCOPE check and no other one. A version that
    skipped the grant checks as well -- the shortest way to make arm 2 pass --
    would let a withdrawn link keep reading the dataset for ever.
    """
    b, docs, _files = _screened(monkeypatch)

    revoked = await _mint(b)
    grant_path = core.screening_grant_path(revoked["token"])
    docs[(ARTIFACT, grant_path)] = core.revoke_screening_grant(
        docs[(ARTIFACT, grant_path)], revoked_at=time.time()
    )
    with pytest.raises(PermissionError) as e:
        await _dataset(b, revoked["token"])
    assert core.SCREENING_REFUSED_REVOKED in str(e.value), e.value

    expired = await _mint(b)
    path2 = core.screening_grant_path(expired["token"])
    doc = dict(docs[(ARTIFACT, path2)])
    doc["expires_at"] = time.time() - 60
    docs[(ARTIFACT, path2)] = doc
    with pytest.raises(PermissionError) as e2:
        await _dataset(b, expired["token"])
    assert core.SCREENING_REFUSED_EXPIRED in str(e2.value), e2.value

    with pytest.raises(PermissionError) as e3:
        await _dataset(b, "A" * 43)
    assert core.SCREENING_REFUSED_UNKNOWN in str(e3.value), e3.value


@pytest.mark.asyncio
async def test_another_datasets_link_cannot_read_this_dataset(monkeypatch):
    """Built the way ``test_screening_route`` builds its wrong-dataset arm.

    The grant is copied into the other dataset's store, so the document IS
    found there and the only thing left to refuse on is the `artifact_id` the
    document names. Strict in both directions: a pass must not come from a
    missing file.
    """
    b, docs, _files = _screened(monkeypatch)
    out = await _mint(b)
    grant_path = core.screening_grant_path(out["token"])
    docs[(OTHER_ARTIFACT, grant_path)] = dict(docs[(ARTIFACT, grant_path)])

    with pytest.raises(PermissionError) as e:
        await _dataset(b, out["token"], artifact_id=OTHER_ARTIFACT)
    msg = str(e.value)
    assert core.SCREENING_REFUSED_WRONG_DATASET in msg, msg
    assert core.SCREENING_REFUSED_UNKNOWN not in msg, msg


# --- arms 8-9: the two per-image page calls -------------------------------


@pytest.mark.asyncio
async def test_a_link_holder_reads_back_its_own_annotation_and_not_a_colleagues(
    monkeypatch,
):
    """The refine flow, and the identity it is keyed on.

    "The caller's latest annotation" is derived from `caller["id"]`, which the
    grant supplies rather than the caller, so a link holder gets back what that
    link saved. The colleague's folder is populated so that a version reading
    the wrong one is a FAILURE here rather than an empty result.
    """
    b, _docs, files = _screened(monkeypatch)
    out = await _mint(b)
    stem = GRANTED[0]

    mine = core.user_label_dir(LABEL, out["annotator_id"])
    theirs = core.user_label_dir(LABEL, COLLEAGUE)
    assert mine != theirs, "CONTROL: both identities resolve to one folder"
    files[mine] = _annotation_pair(LABEL, out["annotator_id"], stem)
    files[theirs] = _annotation_pair(LABEL, COLLEAGUE, stem, "20260606-060606")

    result = await _my_annotation(b, stem, out["token"])

    assert result.get("exists") is True, (
        f"the link's own saved annotation was not found, so the page cannot "
        f"refine it: {result!r}"
    )
    url = result["geojson_read_url"]
    assert mine in url, f"read back from the wrong folder: {url}"
    assert theirs not in url, f"a colleague's annotation was served: {url}"


@pytest.mark.asyncio
async def test_a_link_holder_reads_an_existing_embedding(monkeypatch):
    """The READ half. Without this the page loads the image and cannot segment it.

    An embedding derived from an image the grant already covers discloses
    nothing the holder may not see, so reading it is inside the grant.
    """
    b, _docs, files = _screened(monkeypatch)
    out = await _mint(b)
    files["embeddings"] = [f"{GRANTED[0]}_{MODEL}.npz"]

    result = await _embedding(b, GRANTED[0], out["token"])

    assert result.get("exists") is True, result
    assert result.get("read_url"), (
        f"a cached embedding was not served to the link holder, so the page "
        f"cannot segment an image it is allowed to segment: {result!r}"
    )


@pytest.mark.asyncio
async def test_a_link_holder_cannot_mint_an_upload_for_a_shared_embedding(monkeypatch):
    """The WRITE half, and the finding this arm exists for.

    The embedding is keyed by (stem, model_type) and is NOT per-annotator: it
    is a property of the image, shared by everyone who opens it. An upload URL
    handed to a link holder therefore lets an outsider plant a file that
    REVOKING THE LINK DOES NOT REMOVE, and that every logged-in annotator who
    opens the image afterwards is served. That is a shared write, not an
    annotation, and the grant does not cover it -- the same line this change
    already draws at `start_materialise_image`.

    The earlier version of this file asserted the OPPOSITE: it required the
    upload URL to be minted and so locked the defect in. It is replaced rather
    than kept beside this one, because the two cannot both hold.
    """
    b, _docs, files = _screened(monkeypatch)
    out = await _mint(b)
    assert "embeddings" not in files, "CONTROL: this arm needs the uncached branch"

    with pytest.raises(PermissionError) as e:
        await _embedding(b, GRANTED[0], out["token"])

    assert str(e.value).startswith(
        core.SCREENING_REFUSED_NO_EMBEDDING
    ), f"refused, but not under the code a page has to branch on: {e.value}"
    # The refusal says the annotating still works, so a screener does not read
    # it as "this link is dead".
    assert "annotation" in str(e.value).lower(), str(e.value)


@pytest.mark.asyncio
async def test_a_logged_in_annotator_still_gets_the_upload_url(monkeypatch):
    """MUST SURVIVE. Without it the arm above is satisfied by breaking the call.

    Same dataset, same image, same uncached embedding — the only difference is
    that this caller is authenticated rather than holding a link. The
    compute-and-upload branch has to be intact for them, or the fix has closed
    interactive segmentation for the people it was built for.
    """
    b, _docs, files = _screened(monkeypatch, role="annotator", user="a1")
    assert "embeddings" not in files, "CONTROL: the uncached branch, as above"

    result = await _embedding(b, GRANTED[0], context={"user": {"id": "a1"}})

    assert result.get("exists") is False, result
    assert result.get("embedding_put_url"), (
        f"an authenticated annotator lost the upload URL, so the micro-sam app "
        f"has nowhere to put the embedding: {result!r}"
    )
    assert result.get("image_read_url"), result


@pytest.mark.asyncio
async def test_a_third_image_is_refused_by_both_per_image_calls(monkeypatch):
    """The scope still holds on everything that names an image.

    Both of these go through `_authorise_image`, so the refusal is the same
    `out_of_scope` the three earlier calls give. Asserted per call, because a
    wiring that reached for the dataset-level check on one of them would pass
    every arm above and authorise an image nobody granted.
    """
    b, _docs, files = _screened(monkeypatch)
    out = await _mint(b)

    # CONTROL: the ungranted image exists in the dataset, so a refusal below is
    # the scope and not a missing file.
    assert THIRD in IMAGES and THIRD not in GRANTED, "CONTROL: the fixture moved"

    for name, call in (
        ("get_my_annotation_url", _my_annotation(b, THIRD, out["token"])),
        ("get_embedding_urls", _embedding(b, THIRD, out["token"])),
    ):
        with pytest.raises(PermissionError) as e:
            await call
        assert core.SCREENING_REFUSED_OUT_OF_SCOPE in str(e.value), (
            f"{name} served an image the link does not cover, or refused it "
            f"without the scope code: {e.value}"
        )


# --- arm 10: the permissive question stays unaskable by accident ----------


def test_the_dataset_level_check_is_a_separate_function_asked_for_by_name():
    """The feature's one real hazard, pinned on the signatures.

    The shortest way to let `get_dataset` through is to give
    `screening_grant_refusal` an `image_stem=None` default and skip the scope
    check when it is None. That works, and it also means every per-image caller
    who simply forgets the argument is silently authorised instead of raising a
    TypeError. So the permissive answer lives in its own function, and the
    per-image one keeps a required positional-by-keyword stem.
    """
    per_image = inspect.signature(core.screening_grant_refusal).parameters
    assert per_image["image_stem"].default is inspect.Parameter.empty, (
        "screening_grant_refusal gained a default for image_stem, so the "
        "permissive question can now be asked by forgetting an argument"
    )

    dataset_level = inspect.signature(core.screening_grant_dataset_refusal).parameters
    assert "image_stem" not in dataset_level, (
        "the dataset-level check takes an image_stem, which means it is either "
        "checking a scope it claims not to, or taking a placeholder"
    )


def test_the_two_checks_agree_about_a_dead_grant_and_differ_only_on_scope():
    """One shared implementation, so the two cannot drift apart.

    The dataset-level check is the permissive one. If it ever stopped refusing a
    revoked or expired grant, `get_dataset` would keep serving a withdrawn link
    while every per-image call refused it -- and no arm about scope would
    notice, because the scope is the one thing these two are meant to differ on.
    """
    now = time.time()
    grant = core.screening_grant_document(
        artifact_id=ARTIFACT,
        image_stems=list(GRANTED),
        issuer="u1",
        token_hash="a" * 64,
        minted_at=now,
        ttl_s=3600,
    )

    def both(doc, stem, at=now):
        return (
            core.screening_grant_dataset_refusal(doc, artifact_id=ARTIFACT, now=at),
            core.screening_grant_refusal(
                doc, artifact_id=ARTIFACT, image_stem=stem, now=at
            ),
        )

    # The ONLY state where the two legitimately differ.
    assert both(grant, GRANTED[0]) == (None, None)
    assert both(grant, THIRD) == (None, core.SCREENING_REFUSED_OUT_OF_SCOPE)

    for doc, expected in (
        (
            core.revoke_screening_grant(grant, revoked_at=now),
            core.SCREENING_REFUSED_REVOKED,
        ),
        ({"grant_version": -1}, core.SCREENING_REFUSED_UNKNOWN),
        (None, core.SCREENING_REFUSED_UNKNOWN),
    ):
        assert both(doc, GRANTED[0]) == (expected, expected), (doc, expected)

    late = grant["expires_at"] + 1
    assert both(grant, GRANTED[0], at=late) == (
        core.SCREENING_REFUSED_EXPIRED,
        core.SCREENING_REFUSED_EXPIRED,
    )

    other = dict(grant)
    other["artifact_id"] = OTHER_ARTIFACT
    assert both(other, GRANTED[0]) == (
        core.SCREENING_REFUSED_WRONG_DATASET,
        core.SCREENING_REFUSED_WRONG_DATASET,
    )


def test_screening_satisfies_no_role_minimum():
    """What the withheld member lists actually rest on.

    `screening` is deliberately outside `ROLE_ORDER`, so `role_at_least`
    returns -1 for it and no minimum is met. The dataset read's projection does
    not depend on this -- it is an allow-list -- but the claim that a screening
    caller is already below `manager` does, and adding "screening" to the ladder
    to tidy it up would widen every role gate in the broker at once.
    """
    assert "screening" not in core.ROLE_ORDER, (
        "screening entered the role ladder, which makes it satisfy minimums "
        "everywhere rather than only where a screening token is accepted"
    )
    for minimum in ("public", "annotator", "manager", "owner"):
        assert core.role_at_least("screening", minimum) is False, minimum
