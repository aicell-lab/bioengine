"""The screening grant: a broker-issued capability that narrows a link to a few images.

WHY THE LINK CANNOT CARRY A PLATFORM TOKEN. Hypha permissions come from workspace
scope and cannot be narrowed below it -- ``extra_scopes`` is additive, grants
nothing, and leaves a token unusable for the RPC connection a page opens at
startup. So any platform token able to write this dataset's annotations also
carries the whole workspace's reach, which is the opposite of what a screening
link is for. The capability therefore has to be the broker's own, checked by the
broker on every request, and its holder may be anonymous as far as the platform
is concerned.

THE SHAPE IS DELIBERATELY THE UPLOAD MARKER'S, not a second invention: a
document stored outside the data, an ABSOLUTE expiry written from the same clock
that will later be compared against it, a fail-closed parse, and one predicate
that answers "may this request proceed". The reasons are recorded on
``upload_marker_document`` and they apply here unchanged -- in particular the
clock one, because on the production filer the store's clock runs about 79
seconds ahead of the pods, so an expiry derived at read time from an object's
modification time compares two different clocks.

THREE THINGS HERE ARE NOT THE MARKER'S, and each is tested below:

* **The token is a bearer secret, so it is never stored.** The grant file is
  keyed by ``sha256(token)`` and the document does not contain the token. A
  store listing, a leaked artifact dump or a stale cache therefore cannot be
  replayed as a link. The marker had no such requirement: a mint id is not a
  credential, and authorisation came from the document naming the path.
* **Revocation is a TOMBSTONE, not a deletion.** The row requires a refusal that
  says WHICH of expired-or-revoked happened. Deleting the document on revoke
  makes "revoked" indistinguishable from "never existed", so the document stays
  and records ``revoked_at``.
* **Revoked beats expired.** A grant can be both. Revocation is somebody's
  deliberate act and is the more useful thing to be told, so it is reported
  first. Asserted below rather than left to the order of two ``if``s.

WHAT THESE TESTS DO NOT DO. No grant here is hand-built from literal fields and
then read back by the same test: every one is produced by the shipped
``screening_grant_document``. And the arms that matter most are negative -- an
unlisted image, another dataset's id, an expired grant, a revoked grant, and a
document that does not parse.
"""

from __future__ import annotations

import hashlib
import importlib.util
import pathlib

import pytest

_CORE = pathlib.Path(__file__).with_name("broker_core.py")
_spec = importlib.util.spec_from_file_location("broker_core_screening", _CORE)
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)


DATASET = "bioimage-io/screening-demo"
STEMS = ["img-002", "img-001"]
NOW = 1_700_000_000.0


def _grant(**over):
    """A grant built by the shipped function, with the test's overrides."""
    kw = dict(
        artifact_id=DATASET,
        image_stems=STEMS,
        issuer="github|49943582",
        token_hash="a" * 64,
        minted_at=NOW,
    )
    kw.update(over)
    return core.screening_grant_document(**kw)


# --- the token is a secret, and it is never written down -------------------


def test_token_is_unguessable_and_distinct():
    a = core.new_screening_token()
    b = core.new_screening_token()
    assert a != b
    # 32 bytes of entropy, urlsafe-encoded, so well over 40 characters.
    assert len(a) >= 40
    assert core.SCREENING_TOKEN_RE.match(a), a


def test_grant_path_is_keyed_by_the_hash_and_never_contains_the_token():
    token = core.new_screening_token()
    path = core.screening_grant_path(token)
    assert token not in path
    assert path.startswith(core.SCREENING_DIR + "/")
    assert path.endswith(".json")
    assert hashlib.sha256(token.encode()).hexdigest() in path


def test_grant_path_refuses_a_non_token():
    for bad in (None, "", 17, "short", "has spaces in it " * 3):
        assert core.screening_grant_path(bad) is None, bad


def test_the_document_does_not_contain_the_token():
    token = core.new_screening_token()
    doc = _grant(token_hash=core.screening_token_hash(token))
    assert token not in repr(doc)


# --- what the document records ---------------------------------------------


def test_stems_are_sorted_and_deduplicated():
    doc = _grant(image_stems=["b", "a", "b", "a"])
    assert doc["image_stems"] == ["a", "b"]


def test_expiry_is_absolute_and_from_the_minting_clock():
    doc = _grant(ttl_s=3600.0)
    assert doc["expires_at"] == NOW + 3600.0
    assert doc["minted_at"] == NOW


def test_the_default_ttl_is_twenty_four_hours():
    doc = _grant()
    assert doc["expires_at"] - doc["minted_at"] == core.SCREENING_GRANT_TTL_S
    assert core.SCREENING_GRANT_TTL_S == 24 * 3600


def test_the_ttl_is_capped_rather_than_refused():
    doc = _grant(ttl_s=core.SCREENING_GRANT_MAX_TTL_S * 10)
    assert doc["expires_at"] - doc["minted_at"] == core.SCREENING_GRANT_MAX_TTL_S


def test_a_nonpositive_ttl_is_refused():
    for bad in (0, -1, -3600.0):
        with pytest.raises(ValueError):
            _grant(ttl_s=bad)


def test_the_annotator_identity_is_derived_not_supplied():
    """Whoever holds the link must not be able to choose who the work is from."""
    doc = _grant(token_hash="b" * 64)
    other = _grant(token_hash="c" * 64)
    assert doc["annotator_id"] != other["annotator_id"]
    assert doc["annotator_id"].startswith(core.SCREENING_ANNOTATOR_PREFIX)
    # stable for one grant
    assert doc["annotator_id"] == _grant(token_hash="b" * 64)["annotator_id"]
    # and it survives the folder-name sanitiser without collapsing
    assert core.sanitize_user_id(doc["annotator_id"]) != core.sanitize_user_id(
        other["annotator_id"]
    )


def test_a_fresh_grant_is_not_revoked():
    assert _grant().get("revoked_at") is None


def test_refuses_an_empty_image_list():
    with pytest.raises(ValueError):
        _grant(image_stems=[])


# --- the parse is fail-closed ----------------------------------------------


def test_parse_accepts_what_the_builder_produced():
    doc = _grant()
    parsed = core.parse_screening_grant(doc)
    assert parsed is not None
    assert parsed["artifact_id"] == DATASET
    assert parsed["image_stems"] == ["img-001", "img-002"]


def test_parse_accepts_a_mapping_that_is_not_a_dict():
    """A document that arrived over hypha-rpc is a dotdict, not a dict subclass."""

    class Mappingish(dict):
        pass

    import collections.abc

    class NotADict(collections.abc.Mapping):
        def __init__(self, d):
            self._d = dict(d)

        def __getitem__(self, k):
            return self._d[k]

        def __iter__(self):
            return iter(self._d)

        def __len__(self):
            return len(self._d)

    assert core.parse_screening_grant(NotADict(_grant())) is not None
    assert core.parse_screening_grant(Mappingish(_grant())) is not None


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda d: d.pop("grant_version"), id="no-version"),
        pytest.param(lambda d: d.update(grant_version="nope"), id="wrong-version"),
        pytest.param(lambda d: d.pop("artifact_id"), id="no-dataset"),
        pytest.param(lambda d: d.update(artifact_id=""), id="empty-dataset"),
        pytest.param(lambda d: d.update(artifact_id=7), id="dataset-not-a-string"),
        pytest.param(lambda d: d.update(image_stems=[]), id="no-stems"),
        pytest.param(lambda d: d.update(image_stems="img-001"), id="stems-a-string"),
        pytest.param(lambda d: d.update(image_stems=["a", 2]), id="stem-not-a-string"),
        pytest.param(lambda d: d.pop("expires_at"), id="no-expiry"),
        # A bool is an int in Python, so True would compare as an expiry in 1970.
        pytest.param(lambda d: d.update(expires_at=True), id="expiry-a-bool"),
        pytest.param(lambda d: d.update(expires_at="soon"), id="expiry-a-string"),
        pytest.param(lambda d: d.pop("annotator_id"), id="no-annotator"),
        pytest.param(lambda d: d.update(annotator_id=""), id="empty-annotator"),
        pytest.param(
            lambda d: d.update(annotator_id="github|49943582"),
            id="annotator-not-a-screening-identity",
        ),
        pytest.param(lambda d: d.update(revoked_at="yesterday"), id="revoked-a-string"),
    ],
)
def test_parse_is_fail_closed(mutate):
    doc = dict(_grant())
    mutate(doc)
    assert core.parse_screening_grant(doc) is None


def test_parse_refuses_a_non_mapping():
    for bad in (None, "", 7, [], ["a"], object()):
        assert core.parse_screening_grant(bad) is None


# --- the one predicate that authorises a request ---------------------------


def test_a_listed_image_in_the_right_dataset_is_authorised():
    assert (
        core.screening_grant_refusal(
            _grant(), artifact_id=DATASET, image_stem="img-001", now=NOW + 60
        )
        is None
    )


def test_an_unlisted_image_is_refused_with_its_own_code():
    assert (
        core.screening_grant_refusal(
            _grant(), artifact_id=DATASET, image_stem="img-003", now=NOW + 60
        )
        == core.SCREENING_REFUSED_OUT_OF_SCOPE
    )


def test_another_dataset_is_refused_with_its_own_code():
    assert (
        core.screening_grant_refusal(
            _grant(), artifact_id="bioimage-io/other", image_stem="img-001", now=NOW
        )
        == core.SCREENING_REFUSED_WRONG_DATASET
    )


def test_an_expired_grant_is_refused_as_expired():
    doc = _grant(ttl_s=3600.0)
    assert (
        core.screening_grant_refusal(
            doc, artifact_id=DATASET, image_stem="img-001", now=NOW + 3601
        )
        == core.SCREENING_REFUSED_EXPIRED
    )


def test_expiry_is_exclusive_at_the_instant_itself():
    doc = _grant(ttl_s=3600.0)
    assert (
        core.screening_grant_refusal(
            doc, artifact_id=DATASET, image_stem="img-001", now=NOW + 3600
        )
        is None
    )


def test_a_revoked_grant_is_refused_as_revoked():
    doc = core.revoke_screening_grant(_grant(), revoked_at=NOW + 10)
    assert (
        core.screening_grant_refusal(
            doc, artifact_id=DATASET, image_stem="img-001", now=NOW + 20
        )
        == core.SCREENING_REFUSED_REVOKED
    )


def test_revoked_beats_expired_when_a_grant_is_both():
    """The row wants to be told WHICH. Revocation is the deliberate act, so it wins."""
    doc = core.revoke_screening_grant(_grant(ttl_s=3600.0), revoked_at=NOW + 10)
    assert (
        core.screening_grant_refusal(
            doc, artifact_id=DATASET, image_stem="img-001", now=NOW + 99_999
        )
        == core.SCREENING_REFUSED_REVOKED
    )


def test_revoking_twice_keeps_the_first_instant():
    once = core.revoke_screening_grant(_grant(), revoked_at=NOW + 10)
    twice = core.revoke_screening_grant(once, revoked_at=NOW + 5000)
    assert twice["revoked_at"] == NOW + 10


def test_an_unparseable_grant_is_refused_as_unknown():
    for bad in (None, {}, {"grant_version": "nope"}, "a string"):
        assert (
            core.screening_grant_refusal(
                bad, artifact_id=DATASET, image_stem="img-001", now=NOW
            )
            == core.SCREENING_REFUSED_UNKNOWN
        )


def test_every_refusal_code_is_distinct_and_mentions_what_happened():
    codes = [
        core.SCREENING_REFUSED_UNKNOWN,
        core.SCREENING_REFUSED_EXPIRED,
        core.SCREENING_REFUSED_REVOKED,
        core.SCREENING_REFUSED_OUT_OF_SCOPE,
        core.SCREENING_REFUSED_WRONG_DATASET,
    ]
    assert len(set(codes)) == len(codes)
    for c in codes:
        assert isinstance(c, str) and c
        assert core.screening_refusal_message(c)
    # expired and revoked must not share a message, which is clause 3's point
    assert core.screening_refusal_message(
        core.SCREENING_REFUSED_EXPIRED
    ) != core.screening_refusal_message(core.SCREENING_REFUSED_REVOKED)


def test_a_grant_never_authorises_listing_whatever_it_contains():
    """There is no stem that makes a grant a licence to enumerate the dataset."""
    assert not hasattr(core, "screening_grant_authorises_listing")
    # and the scope check demands a specific stem, so it cannot be asked
    # "anything at all?"
    with pytest.raises(TypeError):
        core.screening_grant_refusal(_grant(), artifact_id=DATASET, now=NOW)


# --- progress ---------------------------------------------------------------


def test_progress_counts_only_finished_images_of_the_grant():
    doc = _grant(image_stems=["a", "b", "c"])
    finished = {"a": NOW, "c": NOW, "zz": NOW}
    p = core.screening_progress(doc, finished_stems=finished)
    assert p["total"] == 3
    assert p["finished"] == 2
    assert p["pending"] == ["b"]
    assert p["complete"] is False


def test_progress_is_complete_only_when_every_listed_image_is_finished():
    doc = _grant(image_stems=["a", "b"])
    p = core.screening_progress(doc, finished_stems={"a": NOW, "b": NOW})
    assert p["finished"] == 2 and p["total"] == 2 and p["complete"] is True


def test_progress_ignores_a_finished_image_outside_the_grant():
    """An unrelated image being finished must not make a screening look done."""
    doc = _grant(image_stems=["a", "b"])
    p = core.screening_progress(doc, finished_stems={"a": NOW, "other": NOW})
    assert p["complete"] is False
    assert p["finished"] == 1


def test_finished_state_document_and_parse_round_trip():
    doc = core.finished_state_document(finished_at=NOW)
    assert core.parse_finished_state(doc) == NOW


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        "finished",
        {"state": "in_progress", "finished_at": NOW},
        {"state": "finished"},
        {"state": "finished", "finished_at": True},
        {"state": "finished", "finished_at": "now"},
    ],
)
def test_parse_finished_state_is_fail_closed(bad):
    assert core.parse_finished_state(bad) is None


def test_finished_state_path_is_per_user_and_per_image():
    a = core.finished_state_path("user-x", "img-001")
    b = core.finished_state_path("user-x", "img-002")
    c = core.finished_state_path("user-y", "img-001")
    assert a != b and a != c and b != c
    assert a.startswith(core.ANNOTATION_STATE_DIR + "/")
    assert a.endswith(".json")


# --- looking a grant up by its NON-SECRET id ------------------------------
#
# The agent that minted a link needs to ask about it and to revoke it, and
# making it hand back the bearer secret to do so would spread the secret
# around for no gain. sha256(token) is not reversible, so it is safe to return
# and safe to use as the handle. It is also an attacker-supplied string that
# becomes part of a FILE PATH, which is the whole reason these cases exist.


def test_the_screening_id_is_the_token_hash():
    token = core.new_screening_token()
    by_token = core.screening_grant_path(token)
    by_id = core.screening_grant_path_for_id(core.screening_token_hash(token))
    assert by_token == by_id


def test_a_screening_id_that_is_not_a_hash_is_refused():
    for bad in (
        None,
        "",
        17,
        True,
        "a" * 63,
        "a" * 65,
        "A" * 64,  # uppercase hex is not what we write
        "g" * 64,  # not hex at all
        "a" * 32 + "-" * 32,
    ):
        assert core.screening_grant_path_for_id(bad) is None, bad


@pytest.mark.parametrize(
    "attack",
    [
        "../manifest",
        "../../secrets",
        "..%2fmanifest",
        "a/../../../etc/passwd",
        "./" + "a" * 62,
        "a" * 64 + "/../../x",
        "a" * 64 + "\x00.json",
    ],
)
def test_a_screening_id_cannot_escape_the_screening_directory(attack):
    """A refusal, not a sanitised path: there is no legitimate caller who needs
    a lenient reading of this, so cleaning the input would only hide a bug."""
    assert core.screening_grant_path_for_id(attack) is None


def test_a_well_formed_id_stays_inside_the_screening_directory():
    path = core.screening_grant_path_for_id("b" * 64)
    assert path == f"{core.SCREENING_DIR}/{'b' * 64}.json"
    assert ".." not in path
