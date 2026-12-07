"""A log retrieval that fails for one stream must not discard the other.

Ray's state-API log client decodes each HTTP chunk on its own
(``ray/util/state/api.py``, ray 2.55.1)::

    for chunk in r.iter_content(chunk_size=None):
        if encoding is not None:
            chunk = chunk.decode(encoding=encoding, errors=errors)

``errors`` defaults to ``"strict"``, so a multi-byte character that happens to
straddle a chunk boundary raises ``UnicodeDecodeError: unexpected end of data``.

What decides whether a read can hit that is whether it spans more than one
chunk. Measured on a live Ray cluster, one actor, a 524 KB log over 4000 lines:
``tail=30`` was served as 1 chunk of 3,818 bytes and ``tail=100`` as 1 chunk of
12,988 bytes, neither failing a decode, while ``tail=-1`` arrived as 9 chunks of
524,050 bytes total with **8 of the 9** failing a strict decode. A finite tail is
a window near the end of the file and normally fits in one chunk; ``-1`` always
reads from offset 0 and so is served as many chunks on any log over 64 KiB.

That is why the same replica answers fine at every smaller tail — but it is NOT
that ``-1`` is the only value that can fail. A finite tail whose window is itself
larger than one chunk reads several chunks too: measured on a 256 KB log held in
a single line, ``tail=30`` behaved exactly like ``-1``.

Two separable defects follow, and the fixtures here pin both:

1. The failure destroys data the caller already had. ``UnicodeDecodeError`` is
   not ``RayStateApiException``, so it escapes ``get_actor_logs`` and the broad
   ``except Exception`` at the call site replaces the whole replica entry with
   one error string — throwing away the stream that succeeded along with
   ``creation_timestamp`` and ``timezone``.
2. ``tail=-1`` is documented as "the entire log", but the call took only the
   FIRST chunk off the generator, so any log longer than one chunk was silently
   truncated. Measured live on the 256 KB log above: the previous code returned
   21,832 of the 87,381 characters written and none of the end-of-file marker,
   without raising — so this leg fails SILENTLY whenever the first chunk happens
   to end on a character boundary, and raises only when it does not.

THE FIXTURES CARRY THE BYTES, NOT THE MESSAGE. Each decode failure here is
produced by actually splitting a real multi-byte character across a chunk
boundary and letting CPython raise, rather than by raising a hand-built
exception or asserting on wording. If Ray or CPython rephrases the message
these tests keep meaning the same thing.
"""

import pytest

from bioengine.cluster.proxy_actor import BioEngineProxyActor

# A Ray actor class cannot be instantiated in a unit test, and these tests do
# not need a cluster: `get_actor_logs` is a plain method whose only outside
# dependency is the module-level `get_log`. Reach the undecorated class and make
# an instance without running __init__.
_PLAIN_CLASS = BioEngineProxyActor.__ray_metadata__.modified_class


def _actor(gcs_address="127.0.0.1:6379"):
    actor = object.__new__(_PLAIN_CLASS)
    actor.gcs_address = gcs_address
    return actor


# ── The bytes that break a strict per-chunk decode ──────────────────────────
#
# '€' is three bytes in UTF-8. Cutting it after its first byte leaves a chunk
# that ends mid-character, which is exactly what a 64 KiB HTTP chunk boundary
# does to a log file. Nothing here is synthetic about the failure: the decode is
# performed by CPython on real bytes.
_TEXT_BEFORE = "first line\nsecond line\n"
_SPLIT_CHAR = "€"
_TEXT_AFTER = "\nlast line\n"


def _split_chunks():
    """Return two byte chunks with a multi-byte character split across them."""
    raw = (_TEXT_BEFORE + _SPLIT_CHAR + _TEXT_AFTER).encode("utf-8")
    cut = len(_TEXT_BEFORE.encode("utf-8")) + 1  # one byte into '€'
    return raw[:cut], raw[cut:]


def test_the_fixture_really_does_break_a_strict_decode():
    """Negative control on the fixture itself.

    If this ever stops raising, every test below is asserting against a
    condition that no longer occurs, and would pass for the wrong reason.
    """
    first, second = _split_chunks()
    with pytest.raises(UnicodeDecodeError):
        first.decode("utf-8", errors="strict")
    # And the same bytes are recoverable when the decoder is told not to be
    # strict -- which is what makes a fix possible at all.
    assert first.decode("utf-8", errors="replace").startswith("first line")


class _Streams:
    """Stand-in for ray.util.state.get_log.

    Yields chunks the way the real client does -- decoding each one separately
    with the ``errors`` the caller asked for -- so a caller that passes
    ``errors="replace"`` sees replacement characters and a caller that leaves
    the default sees ``UnicodeDecodeError``, from CPython, on real bytes.
    """

    def __init__(self, out_chunks, err_chunks):
        self.out_chunks = out_chunks
        self.err_chunks = err_chunks
        self.calls = []

    def __call__(self, *, address, actor_id, tail, timeout, suffix, **kwargs):
        self.calls.append(
            {"suffix": suffix, "tail": tail, "errors": kwargs.get("errors", "strict")}
        )
        chunks = self.out_chunks if suffix == "out" else self.err_chunks
        errors = kwargs.get("errors", "strict")

        def gen():
            for chunk in chunks:
                yield chunk.decode("utf-8", errors=errors)

        return gen()


@pytest.fixture
def stderr_has_a_split_character(monkeypatch):
    """stdout decodes cleanly; stderr has a character split across chunks."""
    first, second = _split_chunks()
    streams = _Streams(
        out_chunks=["stdout line one\nstdout line two\n".encode("utf-8")],
        err_chunks=[first, second],
    )
    monkeypatch.setattr("bioengine.cluster.proxy_actor.get_log", streams)
    return streams


def test_a_split_stream_does_not_discard_the_other_stream(stderr_has_a_split_character):
    logs = _actor().get_actor_logs(actor_id="abc", tail=-1)
    assert logs["stdout"] == ["stdout line one", "stdout line two"], (
        "stdout was retrieved successfully and must survive stderr's failure; "
        f"got {logs['stdout']!r}"
    )


def test_a_split_stream_does_not_discard_the_metadata(stderr_has_a_split_character):
    logs = _actor().get_actor_logs(
        actor_id="abc", tail=-1, timezone="Europe/Stockholm", creation_timestamp=1700.5
    )
    assert logs.get("timezone") == "Europe/Stockholm"
    assert logs.get("creation_timestamp") == 1700.5


def test_the_split_stream_is_recovered_rather_than_reported_as_an_error(
    stderr_has_a_split_character,
):
    """A split character is RECOVERABLE, so the lines must come back.

    ⚠ THIS ASSERTION USED TO DEMAND THE OPPOSITE, AND THE FIX CAUGHT IT. The
    test originally required the stream to report an error in its own key, on
    the assumption that a decode failure is unrecoverable and the best available
    outcome is saying so. It is not: decoding with ``errors="replace"`` returns
    every line, with the one straddling character shown as U+FFFD. Demanding an
    error message there would have refused the better fix and locked in the
    weaker one -- an expectation written from the defect rather than from the
    contract. The "say so in its own key" requirement is real, but it belongs to
    a failure that cannot be recovered, which is
    ``test_an_unrecoverable_stream_failure_is_reported_in_its_own_key`` below.
    """
    logs = _actor().get_actor_logs(actor_id="abc", tail=-1)
    stderr = logs["stderr"]
    assert "first line" in stderr and "last line" in stderr, (
        "the lines on both sides of the split character are readable and must "
        f"be returned; got {stderr!r}"
    )
    assert any("�" in line for line in stderr), (
        "the undecodable bytes should surface as replacement characters rather "
        f"than vanish silently; got {stderr!r}"
    )


def test_an_unrecoverable_stream_failure_is_reported_in_its_own_key(monkeypatch):
    """Clause 2, for a failure no decoder setting can rescue.

    The caller must be able to tell "this replica has no stderr" from "we could
    not read its stderr", and must not lose stdout or the metadata to it. Uses
    an OSError specifically because it is NOT a RayStateApiException: the old
    handler caught only the latter, so this is the shape that escaped and let
    the call site discard everything.
    """

    def half_broken(*, address, actor_id, tail, timeout, suffix, **kwargs):
        if suffix == "err":
            raise OSError("the log file is gone")

        def gen():
            yield "kept line\n"

        return gen()

    monkeypatch.setattr("bioengine.cluster.proxy_actor.get_log", half_broken)
    logs = _actor().get_actor_logs(
        actor_id="abc", tail=-1, timezone="Europe/Stockholm", creation_timestamp=1700.5
    )
    assert logs["stdout"] == ["kept line"], f"stdout was lost; got {logs['stdout']!r}"
    assert logs["stderr"], "an empty list cannot be told from a replica with no stderr"
    assert any(
        "error" in line.lower() for line in logs["stderr"]
    ), f"the stderr entry must state that retrieval failed; got {logs['stderr']!r}"
    assert logs.get("timezone") == "Europe/Stockholm"
    assert logs.get("creation_timestamp") == 1700.5


def test_a_decode_failure_does_not_escape_get_actor_logs(stderr_has_a_split_character):
    """It must be handled per stream, not by the caller's blanket handler.

    The blanket `except Exception` at every call site is what replaces the whole
    replica entry, so the fix is only real if nothing reaches it.
    """
    try:
        _actor().get_actor_logs(actor_id="abc", tail=-1)
    except UnicodeDecodeError as exc:  # pragma: no cover - this IS the defect
        pytest.fail(f"UnicodeDecodeError escaped get_actor_logs: {exc}")


def test_a_split_character_no_longer_loses_the_whole_log(monkeypatch):
    """Clause 1: the replica's log lines come back despite the split character."""
    first, second = _split_chunks()
    streams = _Streams(out_chunks=[first, second], err_chunks=[b"err\n"])
    monkeypatch.setattr("bioengine.cluster.proxy_actor.get_log", streams)
    logs = _actor().get_actor_logs(actor_id="abc", tail=-1)
    assert "first line" in logs["stdout"], (
        "the lines before the split character were read and must be returned; "
        f"got {logs['stdout']!r}"
    )
    assert "last line" in logs["stdout"], (
        "the lines after the split character are in a later chunk and must also "
        f"be returned; got {logs['stdout']!r}"
    )


def test_minus_one_returns_every_chunk_not_just_the_first(monkeypatch):
    """`tail=-1` is documented as the entire log, so one chunk is not enough."""
    streams = _Streams(
        out_chunks=[b"chunk one line\n", b"chunk two line\n", b"chunk three line\n"],
        err_chunks=[b""],
    )
    monkeypatch.setattr("bioengine.cluster.proxy_actor.get_log", streams)
    logs = _actor().get_actor_logs(actor_id="abc", tail=-1)
    assert logs["stdout"] == ["chunk one line", "chunk two line", "chunk three line"], (
        "taking only the first chunk truncates any log longer than one chunk; "
        f"got {logs['stdout']!r}"
    )


def test_the_decode_is_not_left_strict(monkeypatch):
    """Pin the mechanism, so a future edit cannot quietly restore the default.

    This asserts on the argument passed to Ray, which is the only place the
    behaviour is decided.
    """
    streams = _Streams(out_chunks=[b"a\n"], err_chunks=[b"b\n"])
    monkeypatch.setattr("bioengine.cluster.proxy_actor.get_log", streams)
    _actor().get_actor_logs(actor_id="abc", tail=-1)
    assert streams.calls, "get_log was never called"
    for call in streams.calls:
        assert call["errors"] != "strict", (
            "a strict per-chunk decode is what loses the log at tail=-1; "
            f"get_log was called with errors={call['errors']!r} for {call['suffix']}"
        )


# ── Controls: the non-failing paths must be untouched ───────────────────────


def test_a_clean_log_is_unchanged(monkeypatch):
    streams = _Streams(out_chunks=[b"one\ntwo\n"], err_chunks=[b"three\n"])
    monkeypatch.setattr("bioengine.cluster.proxy_actor.get_log", streams)
    logs = _actor().get_actor_logs(actor_id="abc", tail=30)
    assert logs["stdout"] == ["one", "two"]
    assert logs["stderr"] == ["three"]


def test_a_ray_state_api_failure_still_reports_per_stream(monkeypatch):
    from ray.util.state.exception import RayStateApiException

    def boom(*, address, actor_id, tail, timeout, suffix, **kwargs):
        if suffix == "err":
            raise RayStateApiException("the log agent said no")

        def gen():
            yield "kept\n"

        return gen()

    monkeypatch.setattr("bioengine.cluster.proxy_actor.get_log", boom)
    logs = _actor().get_actor_logs(actor_id="abc", tail=30, timezone="UTC")
    assert logs["stdout"] == ["kept"]
    assert logs["stderr"] and "the log agent said no" in logs["stderr"][0]
    assert logs["timezone"] == "UTC"


def test_the_tail_argument_is_forwarded_unchanged(monkeypatch):
    streams = _Streams(out_chunks=[b"x\n"], err_chunks=[b"y\n"])
    monkeypatch.setattr("bioengine.cluster.proxy_actor.get_log", streams)
    _actor().get_actor_logs(actor_id="abc", tail=7)
    assert [c["tail"] for c in streams.calls] == [7, 7]
