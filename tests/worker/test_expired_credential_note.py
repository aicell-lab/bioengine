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


def _worker(token):
    """A worker stand-in carrying nothing but the credential under test.

    There is deliberately no "where did this come from" argument. An earlier
    version of this change recorded the source as a flag set in ``__init__``
    from "was the token argument empty", and these tests set that flag by hand
    -- so every case agreed with itself and the note still named the wrong
    source on every real start, because the command-line entry point resolves
    HYPHA_TOKEN into the token argument before the worker is constructed. The
    source is now read from the environment at message time, so the tests set
    the environment and let the code work it out.
    """
    worker = object.__new__(BioEngineWorker)
    worker._token = token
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
    worker = _worker(_jwt({"exp": future}))
    assert worker._expired_credential_note() is None


def test_an_unreadable_credential_produces_no_note():
    """Silence, not a guess. If this ever returned a note, every opaque token
    would be reported as expired.
    """
    worker = _worker("opaque-not-a-jwt")
    assert worker._expired_credential_note() is None


def test_an_expired_credential_is_named_as_expired_with_its_time():
    expired_at = time.time() - 7 * 86400
    worker = _worker(_jwt({"exp": expired_at}))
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


def test_the_note_names_the_environment_when_that_is_where_the_value_is(
    monkeypatch,
):
    """The two cases look identical from the server's refusal, and only one of
    them is fixed by looking at the environment. Telling someone to check
    HYPHA_TOKEN when they passed --token-file is the wrong instruction, and so
    is telling someone to check --token-file when the stale value is sitting in
    their environment.

    The source is read by COMPARING the credential in use against HYPHA_TOKEN,
    so this test sets the environment rather than asserting a flag. The earlier
    version asserted a flag, which is why it agreed with a message that named
    the wrong source on every real start.
    """
    expired_at = time.time() - 3 * 86400
    token = _jwt({"exp": expired_at})

    monkeypatch.setenv("HYPHA_TOKEN", token)
    env_note = _worker(token)._expired_credential_note()

    monkeypatch.delenv("HYPHA_TOKEN", raising=False)
    passed_note = _worker(token)._expired_credential_note()

    assert "the value in the HYPHA_TOKEN environment variable" in env_note, env_note
    assert (
        "did not come from HYPHA_TOKEN" in passed_note
    ), f"a credential that is not in the environment is blamed on it: {passed_note!r}"
    assert "--token-file" in passed_note, passed_note
    assert env_note != passed_note, "the two sources produce the same note"


def test_a_different_value_in_the_environment_is_not_claimed_as_the_source(
    monkeypatch,
):
    """HYPHA_TOKEN being SET is not the same as its being the value in use.

    A worker started from --token-file on a host that also exports a different
    HYPHA_TOKEN must not be told to look at the environment. A source check
    written as "is HYPHA_TOKEN set" rather than "does it hold this value"
    passes every other case in this file and fails only here.
    """
    expired_at = time.time() - 2 * 86400
    monkeypatch.setenv("HYPHA_TOKEN", _jwt({"exp": expired_at, "sub": "someone-else"}))
    note = _worker(_jwt({"exp": expired_at, "sub": "the-one-in-use"}))
    note = note._expired_credential_note()
    assert (
        "did not come from HYPHA_TOKEN" in note
    ), f"an unrelated HYPHA_TOKEN was named as the source: {note!r}"


def test_a_minted_replacement_is_not_blamed_on_the_environment(monkeypatch):
    """`_token` is overwritten by each token the worker mints for itself.

    So on a reconnect the credential in use is usually NOT the one the worker
    started with, and reading the source from the value in use is what keeps
    the note honest: a minted token that expired is not fixed by editing
    HYPHA_TOKEN, even though HYPHA_TOKEN is what started the worker.
    """
    started_with = _jwt({"exp": time.time() + 86400, "sub": "startup"})
    monkeypatch.setenv("HYPHA_TOKEN", started_with)
    worker = _worker(_jwt({"exp": time.time() - 600, "sub": "minted"}))
    note = worker._expired_credential_note()
    assert note is not None, "the expired minted credential produced no note"
    assert (
        "did not come from HYPHA_TOKEN" in note
    ), f"an expired minted credential was blamed on the environment: {note!r}"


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
    worker = _worker(_jwt({"exp": time.time() - age_s}))
    assert expected in worker._expired_credential_note()


def test_a_credential_expiring_in_a_second_is_not_yet_expired():
    """The boundary is "already past", not "nearly past". Warning about a token
    that still works would make the note noise, and noise gets ignored.
    """
    worker = _worker(_jwt({"exp": time.time() + 5}))
    assert worker._expired_credential_note() is None
