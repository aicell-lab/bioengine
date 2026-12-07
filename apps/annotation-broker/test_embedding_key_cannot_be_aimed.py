"""The embedding cache key is built from caller input, so it must not be aimable.

`embeddings/{image_stem}_{model_type}.npz` is assembled from two values the
caller chooses, and only the stem was ever checked. The storage service
resolves `..` INSIDE a key before it looks anything up, so a `model_type` of
`x/../img-003_vit_l_lm` addresses a different image's embedding while the stem
it was checked against stays `img-001`.

WHAT THAT COST, and the two legs are not the same age:

* Through `get_embedding_urls` it is **created by the screening-link change**.
  Before that a screening token could not reach this call at all; afterwards a
  link holder scoped to two images could read a third image's embedding, and
  could ask "does that ungranted image have one" either way — an existence
  oracle against a grant that promises no listing.
* Through `remove_embedding` it is **pre-existing**: that call is
  annotator-only, and an annotator could already aim a DELETE at another
  image's cached embedding. The same fix closes it, because both go through
  `embedding_path`.

THE FIX IS AT THE CHOKE POINT, not at the two call sites: `embedding_path` is
the one place the key is built, so validating there is what stops a third
caller reopening this by forgetting to validate. `model_type` is checked
against `KNOWN_MODEL_TYPES` — an allow-list, not a `..` filter, because the
same tuple is what `parse_embedding_filename` reads stored files with, so any
other value names a file the dataset index could never see anyway.

WHY THESE ARMS NEED A NORMALISING STORE DOUBLE. A naive double looks up the
traversing key literally, finds nothing, and reports "not found" — so the arm
goes green against the UNFIXED code and proves nothing at all. The double here
normalises keys the way the service's own `safe_join` does, and
`test_the_store_double_really_does_reach_the_third_image` asserts that it does,
by reaching the third image's file through the traversing key directly. That
control is what makes every refusal below mean something.
"""

from __future__ import annotations

import posixpath

import pytest

import broker_core as core
from test_broker_ngff import bk
from test_screening_route import ARTIFACT, GRANTED, IMAGES, THIRD, _mint
from test_screening_token_on_the_annotate_page_calls import ANON, MODEL, _kw, _screened

# The exploit: a model_type that climbs out of its own filename and lands on a
# different image's. `x` stands in for the model type that would have been
# there, so what is left after normalisation is exactly THIRD's real key.
AIMED_AT_THIRD = f"x/../{THIRD}_{MODEL}"


def _normalising(monkeypatch, b, files):
    """Re-point the double's listing and presign at normalised keys.

    This models `safe_join`: `posixpath.normpath` first, and a key that escapes
    the artifact root is refused rather than clamped. Without the normalisation
    the traversing key simply misses and every arm here passes for the wrong
    reason.
    """

    def _norm(path: str) -> str:
        clean = posixpath.normpath(path)
        if clean.startswith("..") or clean.startswith("/"):
            raise ValueError(f"path escapes the artifact root: {path!r}")
        return "" if clean == "." else clean

    async def _list_files_safe(_artifact_id, dir_path, stage=True):
        return [{"name": n, "type": "file"} for n in files.get(_norm(dir_path), [])]

    monkeypatch.setattr(b, "_list_files_safe", _list_files_safe)

    async def _get_file(artifact_id=None, file_path=None, stage=True, **_kw):
        return f"https://signed.invalid/read/{_norm(file_path)}"

    async def _put_file(_artifact_id, file_path=None, **_kw):
        return f"https://signed.invalid/put/{_norm(file_path)}"

    monkeypatch.setattr(b._am, "get_file", _get_file)
    monkeypatch.setattr(b._am, "put_file", _put_file)


def _seed_third(files):
    """THIRD has a cached embedding, and GRANTED[0] does not.

    Both halves matter. THIRD's file is the thing the exploit reaches; and
    GRANTED[0] having none is what sends the request down the branch that
    would otherwise mint a write.
    """
    files["embeddings"] = [f"{THIRD}_{MODEL}.npz"]


async def _embedding_as(b, stem, model_type, token=None, context=None):
    """`get_embedding_urls` with the model_type under the arm's control.

    The helper in the sibling file pins `model_type=MODEL`, which is right for
    every arm there and useless here.
    """
    return await bk.AnnotationBroker.get_embedding_urls(
        b,
        artifact_id=ARTIFACT,
        image_stem=stem,
        model_type=model_type,
        context=context if context is not None else ANON,
        **_kw(token),
    )


# --- the control that makes the rest mean something -----------------------


@pytest.mark.asyncio
async def test_the_store_double_really_does_reach_the_third_image(monkeypatch):
    """CONTROL. The traversing key resolves to THIRD's file in this harness.

    Asserted through the broker's own `_file_exists`, so it is the same
    code path the refused calls would have taken. If this arm ever goes red,
    every refusal arm below is vacuous and has to be re-read, not trusted.
    """
    b, _docs, files = _screened(monkeypatch)
    _normalising(monkeypatch, b, files)
    _seed_third(files)

    aimed = f"embeddings/{GRANTED[0]}_{AIMED_AT_THIRD}.npz"
    assert aimed != f"embeddings/{THIRD}_{MODEL}.npz", "the arm is not testing a climb"

    assert await b._file_exists(ARTIFACT, aimed) is True, (
        f"the double did not resolve {aimed!r} onto THIRD's embedding, so it "
        "is not a model of the service and the refusals below prove nothing"
    )


# --- the hole this change created ------------------------------------------


@pytest.mark.asyncio
async def test_a_link_holder_cannot_aim_the_key_at_an_ungranted_image(monkeypatch):
    """THE defect. A grant for two images must not read a third's embedding."""
    b, _docs, files = _screened(monkeypatch)
    _normalising(monkeypatch, b, files)
    _seed_third(files)
    out = await _mint(b)

    with pytest.raises(ValueError) as e:
        await _embedding_as(b, GRANTED[0], AIMED_AT_THIRD, out["token"])

    assert core.REFUSED_UNKNOWN_MODEL_TYPE in str(e.value), str(e.value)
    # The message DOES contain THIRD, because it quotes the caller's own
    # argument back — and that is not a leak: the caller chose that string, so
    # echoing it tells them nothing they did not type. What would be a leak is
    # the refusal varying with whether the climb would have LANDED on a file,
    # which the next arm is about. Asserting "THIRD not in the message" here
    # was the first version of this arm and it was wrong: it fails against a
    # correct fix for quoting bad input, which is what a good error does.
    assert "exists" not in str(e.value).lower(), str(e.value)


@pytest.mark.asyncio
async def test_the_refusal_leaks_no_url_and_no_existence_answer(monkeypatch):
    """Not just "it raises" — nothing may come back that carries the answer.

    A refusal is only worth anything here if the holder also cannot tell
    whether the climb would have landed on a file. So this drives the same call
    twice, once with THIRD's embedding present and once absent, and requires
    the two outcomes to be indistinguishable.
    """
    seen = []
    for seed in (True, False):
        b, _docs, files = _screened(monkeypatch)
        _normalising(monkeypatch, b, files)
        if seed:
            _seed_third(files)
        out = await _mint(b)

        with pytest.raises(ValueError) as e:
            await _embedding_as(b, GRANTED[0], AIMED_AT_THIRD, out["token"])
        seen.append(str(e.value))

    assert seen[0] == seen[1], (
        f"the refusal differs depending on whether the ungranted image has a "
        f"cached embedding, so the call is still an existence oracle: {seen!r}"
    )


@pytest.mark.asyncio
async def test_an_authenticated_annotator_cannot_aim_it_either(monkeypatch):
    """The fix is for every caller, not only the screening path.

    An annotator steering the same value aims the PUT this call mints, which
    writes into a cache shared by everyone who opens the image — so narrowing
    the check to screening callers would leave the write half open.
    """
    b, _docs, files = _screened(monkeypatch, role="annotator", user="a1")
    _normalising(monkeypatch, b, files)
    _seed_third(files)

    with pytest.raises(ValueError) as e:
        await _embedding_as(
            b, GRANTED[0], AIMED_AT_THIRD, context={"user": {"id": "a1"}}
        )

    assert core.REFUSED_UNKNOWN_MODEL_TYPE in str(e.value), str(e.value)


# --- the pre-existing leg, closed by the same choke point ------------------


@pytest.mark.asyncio
async def test_the_delete_path_cannot_be_aimed_at_another_images_embedding(monkeypatch):
    """PRE-EXISTING, and stated as such. `remove_embedding` is annotator-only.

    It took the same two caller-supplied halves into the same key builder, so
    an annotator could aim a DELETE at a different image's cached embedding.
    Nothing about the screening change created this; the choke-point fix closes
    it, and leaving it open while fixing the read would be arbitrary.
    """
    b, _docs, files = _screened(monkeypatch, role="annotator", user="a1")
    _normalising(monkeypatch, b, files)
    _seed_third(files)
    removed_from = []

    async def _remove_file(artifact_id=None, file_path=None, **_kw):
        removed_from.append(posixpath.normpath(file_path))
        files["embeddings"] = [
            n
            for n in files.get("embeddings", [])
            if n != posixpath.basename(posixpath.normpath(file_path))
        ]

    monkeypatch.setattr(b._am, "remove_file", _remove_file, raising=False)

    # The double has to carry the WHOLE delete path, commit included. Without
    # these the unfixed code dies at `commit` with an AttributeError — which
    # fails the arm, so the mutation measurement looks right, but for the wrong
    # reason: it would report "the double is incomplete", not "a file belonging
    # to another image was deleted". The assertions below are the claim, so the
    # run has to be able to reach them.
    async def _noop(*_a, **_kw):
        return None

    for name in ("commit", "remove_file_or_dir"):
        if not hasattr(b._am, name):
            monkeypatch.setattr(b._am, name, _noop, raising=False)
    monkeypatch.setattr(b, "_commit_tolerating_pending_uploads", _noop, raising=False)

    with pytest.raises(ValueError):
        await bk.AnnotationBroker.remove_embedding(
            b,
            artifact_id=ARTIFACT,
            image_stem=GRANTED[0],
            model_type=AIMED_AT_THIRD,
            context={"user": {"id": "a1"}},
        )

    assert removed_from == [], f"a delete was issued before the refusal: {removed_from}"
    assert files["embeddings"] == [f"{THIRD}_{MODEL}.npz"], "THIRD's file was touched"


@pytest.mark.asyncio
async def test_a_traversing_image_stem_is_refused_too(monkeypatch):
    """The OTHER half of the same filename can climb too.

    What is refused is AIMING, not an unusual name — see the arms below, which
    pin that distinction. A stem came from one path component, so a separator
    in it was put there by the caller; refusing it costs no real image. The
    refusal carries a code, which is what lets a page tell it from any other
    failed read.
    """
    b, _docs, files = _screened(monkeypatch, role="annotator", user="a1")
    _normalising(monkeypatch, b, files)

    with pytest.raises(ValueError) as e:
        core.embedding_path(f"x/../{THIRD}", MODEL)

    assert core.REFUSED_UNKNOWN_IMAGE_STEM in str(e.value), str(e.value)


# --- the regression an over-wide stem check caused -------------------------
#
# An earlier revision of this fix applied `is_valid_image_stem` -- the app's
# CREATE-time rule, `^[A-Za-z0-9._-]+$` -- when building the key. That refused
# images a dataset legitimately contains, for every caller including a
# logged-in annotator holding no screening token at all, and took interactive
# segmentation away from them. The arms below are the ones that would have
# caught it. They are written against the listing merge rather than against a
# name invented here, so they cannot drift away from what the app admits.

LISTED_ONLY = "cell 01"


def _dataset_holds_the_listed_stem(monkeypatch, b):
    """Put `LISTED_ONLY` in the dataset the way the listing merge would.

    The shared fixture's manifest is built from `IMAGES`, all three of which
    satisfy the create-time rule, so without this the call fails at
    `_image_entry` with FileNotFoundError and the arm never reaches the key
    builder at all -- red, but for a reason that says nothing about the check.
    """

    entries = {
        s: {"state": "local", "path": f"images/{s}.png"} for s in (*IMAGES, LISTED_ONLY)
    }

    async def _image_manifest(_a, dims=None, require_stem=None):
        return entries

    async def _image_entry(_a, stem):
        if stem not in entries:
            raise FileNotFoundError(f"Image '{stem}' is not in dataset '{_a}'.")
        return entries[stem]

    monkeypatch.setattr(b, "_image_manifest", _image_manifest)
    monkeypatch.setattr(b, "_image_entry", _image_entry)


def test_the_listing_merge_really_admits_such_a_stem():
    """CONTROL, and it is the load-bearing part of the two arms below.

    If `merge_image_manifest` ever started validating stems, `LISTED_ONLY`
    would stop being a name any real dataset can hold, and the arms below would
    be asserting about an impossible input -- passing, while covering nothing.
    Measured here instead of asserted from memory.
    """
    index, _ = core.merge_image_manifest(
        {}, [f"{LISTED_ONLY}.png", "img(1).png", "img-001.png"], withheld_paths=()
    )

    assert LISTED_ONLY in index, index
    assert "img(1)" in index, index
    assert not core.is_valid_image_stem(LISTED_ONLY), (
        "LISTED_ONLY no longer violates the create-time rule, so these arms no "
        "longer distinguish the two rules"
    )
    assert not core.stem_can_aim_a_storage_key(
        LISTED_ONLY
    ), "LISTED_ONLY is now treated as aimable, which is the regression itself"


@pytest.mark.asyncio
async def test_an_image_the_listing_admits_still_gets_an_upload_url(monkeypatch):
    """MUST SURVIVE. A logged-in annotator, NO token, a space in the name.

    This is the no-token path the change promised to leave alone. A dataset
    whose files were put under `images/` directly, rather than through the
    upload route, holds stems like this one, and every user who opens such an
    image needs the embedding call to work.
    """
    b, _docs, files = _screened(monkeypatch, role="annotator", user="a1")
    _normalising(monkeypatch, b, files)
    _dataset_holds_the_listed_stem(monkeypatch, b)

    result = await _embedding_as(b, LISTED_ONLY, MODEL, context={"user": {"id": "a1"}})

    assert result.get("exists") is False, result
    assert result.get(
        "embedding_put_url"
    ), f"an image the listing admits can no longer be segmented: {result!r}"


@pytest.mark.asyncio
async def test_the_recovery_path_still_works_for_such_an_image(monkeypatch):
    """MUST SURVIVE. `remove_embedding` builds the same key.

    So an over-wide stem rule breaks the way out of a bad cached embedding for
    exactly the images it breaks segmentation for -- the annotator can neither
    use the cache nor clear it.
    """
    b, _docs, files = _screened(monkeypatch, role="annotator", user="a1")
    _normalising(monkeypatch, b, files)
    _dataset_holds_the_listed_stem(monkeypatch, b)
    files["embeddings"] = [f"{LISTED_ONLY}_{MODEL}.npz"]
    removed_from = []

    async def _remove_file(artifact_id=None, file_path=None, **_kw):
        removed_from.append(posixpath.normpath(file_path))

    async def _noop(*_a, **_kw):
        return None

    monkeypatch.setattr(b._am, "remove_file", _remove_file, raising=False)
    for name in ("commit", "remove_file_or_dir"):
        if not hasattr(b._am, name):
            monkeypatch.setattr(b._am, name, _noop, raising=False)
    monkeypatch.setattr(b, "_commit_tolerating_pending_uploads", _noop, raising=False)

    await bk.AnnotationBroker.remove_embedding(
        b,
        artifact_id=ARTIFACT,
        image_stem=LISTED_ONLY,
        model_type=MODEL,
        context={"user": {"id": "a1"}},
    )

    assert removed_from == [
        f"embeddings/{LISTED_ONLY}_{MODEL}.npz"
    ], f"the delete did not reach the image's own embedding: {removed_from}"


def test_the_upload_route_keeps_the_stricter_create_time_rule():
    """The two rules must not be collapsed into one in the other direction.

    Narrowing the key-building check is not a licence to let the upload route
    CREATE a name with a space in it: that rule exists so a stem is usable as a
    filename and as a manifest key everywhere. This arm fails if somebody
    points `split_local_image_filename` at the narrow predicate.
    """
    with pytest.raises(ValueError):
        core.split_local_image_filename(f"{LISTED_ONLY}.png")

    assert core.split_local_image_filename("img-001.png") == ("img-001", ".png")


# --- must-survive controls -------------------------------------------------


def test_every_known_model_type_still_builds_a_key():
    """MUST SURVIVE. Without this, the fix is satisfiable by refusing all of them.

    Driven off `KNOWN_MODEL_TYPES` itself rather than a list repeated here, so
    adding a model type cannot leave this arm silently covering eight of nine.
    """
    assert len(core.KNOWN_MODEL_TYPES) >= 9, core.KNOWN_MODEL_TYPES

    for model_type in core.KNOWN_MODEL_TYPES:
        path = core.embedding_path("img-001", model_type)
        assert path == f"embeddings/img-001_{model_type}.npz", path


@pytest.mark.asyncio
async def test_a_link_holder_still_reads_a_granted_images_real_embedding(monkeypatch):
    """MUST SURVIVE. This is the capability the screening change exists for.

    If the refusal were placed before the authorisation, or applied to the
    whole call rather than to the key, this is the arm that catches it — and
    the symptom would be a page that loads an image it may annotate and cannot
    segment it.
    """
    b, _docs, files = _screened(monkeypatch)
    _normalising(monkeypatch, b, files)
    files["embeddings"] = [f"{GRANTED[0]}_{MODEL}.npz"]
    out = await _mint(b)

    result = await _embedding_as(b, GRANTED[0], MODEL, out["token"])

    assert result.get("exists") is True, result
    assert result.get("read_url", "").endswith(f"{GRANTED[0]}_{MODEL}.npz"), result


@pytest.mark.asyncio
async def test_an_annotator_still_gets_an_upload_url_for_a_real_model_type(monkeypatch):
    """MUST SURVIVE. The write half of the ordinary, logged-in path."""
    b, _docs, files = _screened(monkeypatch, role="annotator", user="a1")
    _normalising(monkeypatch, b, files)

    result = await _embedding_as(b, GRANTED[0], MODEL, context={"user": {"id": "a1"}})

    assert result.get("exists") is False, result
    assert result.get(
        "embedding_put_url"
    ), f"the ordinary annotator path no longer mints an upload: {result!r}"
