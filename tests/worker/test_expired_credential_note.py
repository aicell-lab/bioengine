"""An expired credential must be reported as expired, not as a signature problem.

A token that expired days earlier is refused by the server with::

    Authentication error: Signature verification failed.

which names a signing or server fault and sends a reader to look at the server
or the network. The cause is a stale credential on their own machine, and the
expiry claim is readable from the token itself without any secret -- so the
worker can say so.

WHAT THE CHEAP PASS WOULD LOOK LIKE, so nobody reaches for it. A note built by
catching the server's refusal and pattern-matching its text would say "expired"
for every signature failure, including a token that is genuinely malformed or
signed by the wrong key. The cases below therefore drive the token, not the
error: a VALID token must produce no note even though the connection may fail
for other reasons, and an unreadable token must produce no note either.

WHY NONE IS NOT "FINE". ``_token_expiry`` returns ``None`` both for a token
whose expiry is in the future and for one it cannot parse, and the note treats
them the same way -- it says nothing. That is deliberate and asserted here: a
wrong claim of expiry sends a reader somewhere else wrong, which is the exact
failure this change exists to stop, so silence is the only safe answer for a
credential the code cannot read.
"""

import base64
import json
import time

import pytest

from bioengine.worker.worker import BioEngineWorker, _token_expiry


def _jwt(claims, *, segments=3):
    """A token shaped like a JWT, carrying ``claims``, with no real signature.

    Unsigned on purpose: the code under test must never verify, so a test that
    needed a signing key would be testing something else.
    """
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=")
    parts = [b"eyJhbGciOiJIUzI1NiJ9", payload, b"not-a-real-signature"]
    return b".".join(parts[:segments]).decode()


def _worker(token, *, from_environment):
    worker = object.__new__(BioEngineWorker)
    worker._token = token
    worker._token_came_from_environment = from_environment
    return worker


# ---------------------------------------------------------------------------
# _token_expiry -- reads the claim, or admits it cannot.
# ---------------------------------------------------------------------------


def test_the_exp_claim_is_read_without_a_key():
    assert _token_expiry(_jwt({"exp": 1764473504})) == 1764473504.0


@pytest.mark.parametrize(
    "token, why",
    [
        (None, "no token at all"),
        ("", "an empty token"),
        ("opaque-not-a-jwt", "no dot-separated segments"),
        ("only.two", "two segments, not three"),
        (_jwt({"exp": 1}, segments=2), "a JWT body with a segment missing"),
        ("aaa.!!!not-base64!!!.ccc", "a payload that is not base64url"),
        (
            "aaa." + base64.urlsafe_b64encode(b"not json").decode() + ".ccc",
            "a payload that is not JSON",
        ),
        (_jwt(["exp", 1]), "a payload that is a list, not an object"),
        (_jwt({"sub": "someone"}), "no exp claim"),
        (_jwt({"exp": "1764473504"}), "an exp that is a string"),
        (_jwt({"exp": None}), "an exp that is null"),
    ],
    ids=[
        "none",
        "empty",
        "opaque",
        "two-segments",
        "missing-segment",
        "bad-base64",
        "bad-json",
        "list-payload",
        "no-exp",
        "string-exp",
        "null-exp",
    ],
)
def test_an_unreadable_expiry_is_none_rather_than_a_guess(token, why):
    assert _token_expiry(token) is None, f"should read nothing from {why}"


def test_a_boolean_exp_is_not_read_as_the_epoch():
    """``bool`` is a subclass of ``int``, so ``True`` would pass an isinstance
    check for a number and be read as 1.0 -- an expiry in 1970, i.e. a
    confident false claim that a working credential expired 56 years ago.
    Removing the bool guard makes this case, and only this case, fail.
    """
    assert _token_expiry(_jwt({"exp": True})) is None
    assert _token_expiry(_jwt({"exp": False})) is None


# ---------------------------------------------------------------------------
# The note -- says the useful thing, and stays quiet when it cannot.
# ---------------------------------------------------------------------------


def test_a_valid_credential_produces_no_note():
    future = time.time() + 30 * 86400
    worker = _worker(_jwt({"exp": future}), from_environment=True)
    assert worker._expired_credential_note() is None


def test_an_unreadable_credential_produces_no_note():
    """Silence, not a guess. If this ever returned a note, every opaque token
    would be reported as expired.
    """
    worker = _worker("opaque-not-a-jwt", from_environment=True)
    assert worker._expired_credential_note() is None


def test_an_expired_credential_is_named_as_expired_with_its_time():
    expired_at = time.time() - 7 * 86400
    worker = _worker(_jwt({"exp": expired_at}), from_environment=True)
    note = worker._expired_credential_note()
    assert note is not None, "an expired credential produced no note"
    assert "EXPIRED" in note, f"the note does not say the credential expired: {note!r}"
    assert "7 day(s) ago" in note, f"the note does not say how long ago: {note!r}"
    # The absolute time, so the note is still usable in a log read later.
    assert (
        time.strftime("%Y-%m-%dT", time.gmtime(expired_at)) in note
    ), f"the note does not carry the expiry timestamp: {note!r}"
    # The point of the whole change: do not send the reader at the server.
    assert (
        "rather than at the server" in note
    ), f"the note does not redirect the reader away from the server: {note!r}"


def test_the_note_says_which_source_the_credential_came_from():
    """The two cases look identical from the server's refusal, and only one of
    them is fixed by looking at the environment. Telling someone to check
    HYPHA_TOKEN when they passed --token explicitly is the wrong instruction.
    """
    expired_at = time.time() - 3 * 86400
    from_env = _worker(_jwt({"exp": expired_at}), from_environment=True)
    passed_in = _worker(_jwt({"exp": expired_at}), from_environment=False)
    env_note = from_env._expired_credential_note()
    passed_note = passed_in._expired_credential_note()
    assert "HYPHA_TOKEN environment variable" in env_note, env_note
    assert (
        "HYPHA_TOKEN" not in passed_note
    ), f"a token passed in explicitly is blamed on the environment: {passed_note!r}"
    assert "passed to this worker" in passed_note, passed_note
    assert env_note != passed_note, "the two sources produce the same note"


@pytest.mark.parametrize(
    "age_s, expected",
    [
        (90, "1 minute(s) ago"),
        (3 * 3600 + 5, "3 hour(s) ago"),
        (10 * 86400, "10 day(s) ago"),
    ],
    ids=["minutes", "hours", "days"],
)
def test_the_elapsed_time_reads_in_the_largest_useful_unit(age_s, expected):
    """ "604800 seconds ago" does not read as "this has been broken for a week"."""
    worker = _worker(_jwt({"exp": time.time() - age_s}), from_environment=True)
    assert expected in worker._expired_credential_note()


def test_a_credential_expiring_in_a_second_is_not_yet_expired():
    """The boundary is "already past", not "nearly past". Warning about a token
    that still works would make the note noise, and noise gets ignored.
    """
    worker = _worker(_jwt({"exp": time.time() + 5}), from_environment=True)
    assert worker._expired_credential_note() is None
