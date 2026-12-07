"""``logs_tail=-1`` must return the whole stream, and one stream must not take the other.

Two separate defects are pinned here. Both are about how this repo consumes the
generator ``ray.util.state.get_log`` returns, which (``ray/util/state/api.py``,
ray 2.55.1) is::

    for chunk in r.iter_content(chunk_size=None):
        if encoding is not None:
            chunk = chunk.decode(encoding=encoding, errors=errors)
        yield chunk

1. IT YIELDS MANY CHUNKS. The log agent sends 64 KiB blocks, and the code took
   ``next(...)`` -- the first block and nothing else. ``tail=-1``, documented as
   "all available logs", therefore returned the first 64 KiB of the file. A
   whole-file read starts at offset 0, so those were also the OLDEST lines,
   while every finite tail correctly returns the newest.

2. IT DECODES EACH CHUNK SEPARATELY, with ``errors="strict"``. A multi-byte
   UTF-8 character straddling a 64 KiB boundary is split across two ``.decode()``
   calls and raises ``UnicodeDecodeError``. That is not a ``RayStateApiException``,
   so it escaped ``get_actor_logs`` entirely and the broad ``except Exception`` in
   ``get_deployment_logs`` replaced the WHOLE replica entry -- discarding the
   stream that had already been fetched, along with ``creation_timestamp``,
   ``timezone`` and the chance to place any log line in time.

WHY THE FIXTURE IS BYTES AND NOT AN ERROR STRING. Asserting on the text of a
``UnicodeDecodeError`` would stop meaning anything the moment CPython reworded
it, and would be satisfied by code that merely catches the error and keeps losing
the data. So ``_SPLIT_STDERR`` contains the byte sequence that actually triggers
it: an uninterrupted run of 3-byte characters long enough that the arithmetic
forces the split. 65536 % 3 == 1, so three consecutive 64 KiB boundaries inside
one such run cover all three residues and at least two of them MUST fall inside
a character. ``test_the_fixture_really_breaks_a_per_chunk_decode`` proves that
about the fixture independently of the code under test, so a reader does not have
to take the arithmetic on trust.

WHAT THE CHEAP PASS WOULD LOOK LIKE, so nobody reaches for it. Catching
``UnicodeDecodeError`` alongside ``RayStateApiException`` and returning the same
single error line changes which handler discards the log and nothing else; the
clause-1 cases below assert the LINES COME BACK, and
``test_minus_one_returns_the_run_undamaged`` additionally asserts the character
count, which a per-chunk ``errors="replace"`` cannot satisfy -- it silently
corrupts every boundary character while making the exception go away. Equally,
making ``-1`` behave like a large finite tail would satisfy a count-only test and
leave "all available logs" false, so the completeness cases assert that BOTH ends
of the stream are present.

The must-keep-passing arm is at the bottom: finite tails, the default, and
``tail=0``. A fix that broke any of those would satisfy every case above.
"""

import pytest

from bioengine.cluster.proxy_actor import BioEngineProxyActor

_PLAIN_CLASS = BioEngineProxyActor.__ray_metadata__.modified_class

#: Ray's log agent sends 64 KiB blocks; this is the size the fixtures are built
#: around, and the size the double chunks at.
_CHUNK = 65536

_ARROW = "→".encode("utf-8")  # U+2192, 3 bytes: E2 86 92
assert len(_ARROW) == 3, "the whole construction below depends on this being 3 bytes"

#: 240,000 B of uninterrupted 3-byte characters -- more than 3 chunks, so at
#: least two boundaries land inside a character. See the module docstring.
_RUN_CHARS = 80_000
_SPLIT_RUN = _ARROW * _RUN_CHARS

#: Plain-ASCII lines AFTER the run, totalling more than one chunk, so that a
#: finite tail reads back from the end without ever reaching the run. Without
#: this, "the last 30 lines" included the 240 KB run and every tail value failed
#: identically -- which would leave the tests unable to tell "the -1 path is
#: broken" from "this stream is unreadable at any tail".
_SPLIT_TAIL_LINES = [
    b"stderr tail line %07d padded to a fixed width 0123456789" % i for i in range(2000)
]
_SPLIT_STDERR = (
    b"stderr prologue\n" + _SPLIT_RUN + b"\n" + b"\n".join(_SPLIT_TAIL_LINES)
)
_SPLIT_STDOUT = b"\n".join(b"plain stdout line %d" % i for i in range(5))

#: A clean ASCII stream several chunks long. Nothing here can fail to decode, so
#: whatever ``-1`` returns for it is purely what the code chose to read.
_CLEAN_LINES = [
    b"clean stdout line %07d padded to a fixed width 0123456789" % i
    for i in range(4000)
]
_CLEAN_STDOUT = b"\n".join(_CLEAN_LINES)
_CLEAN_STDERR = b"\n".join(
    b"clean stderr line %07d padded to a fixed width 0123456789" % i
    for i in range(4000)
)

#: A stream holding a byte that is not valid UTF-8 under ANY chunking -- a lone
#: 0xFF. Joining the chunks cannot repair this one, so it is the case that
#: distinguishes "decode the whole thing at once" from "tolerate bad bytes".
_INVALID_STDOUT = (
    b"before the bad byte\n" + b"a line with \xff in it\n" + b"after the bad byte"
)

#: A stream whose RETAINED bytes come out EXACTLY ON the limit.
#:
#: ``test_over_the_byte_limit_...`` below cannot reach this case, and that is why
#: it passed while the case was broken. It sets the limit to 100,000, which is
#: not a multiple of ``_CHUNK``, so whole-chunk eviction always leaves a total
#: STRICTLY OVER the limit and the whole-line trim always runs. Make the limit a
#: multiple of the chunk size and that stops holding: the eviction loop stops at
#: ``>=``, so with full chunks it can leave the total EQUAL to the limit, and a
#: trim guarded on ``len(raw) > limit`` is then skipped on a stream whose front
#: has in fact been cut.
#:
#: 8 newline-separated records of 10,000 arrows. The arithmetic that makes the
#: case bite is asserted here rather than left to the reader: byte ``_CHUNK`` --
#: the first byte kept once the opening chunk is evicted -- lands inside a 3-byte
#: character AND inside a record, so a skipped trim shows up twice over, as a
#: leading U+FFFD and as a fragment of a line.
_EXACT_RECORD = _ARROW * 10_000
_EXACT_STDOUT = b"\n".join([_EXACT_RECORD] * 8)
#: Byte offset where the third record starts: two records plus their newlines.
_THIRD_RECORD_AT = (len(_EXACT_RECORD) + 1) * 2
assert (
    len(_EXACT_STDOUT) > 3 * _CHUNK
), "fewer than 4 chunks, so stopping after 3 would never happen and the case is vacuous"
assert (
    _EXACT_STDOUT.find(b"\n", _CHUNK) > _CHUNK
), "byte _CHUNK is a newline or past the last one, so a skipped trim would cut nothing"
assert (
    _THIRD_RECORD_AT < _CHUNK < _THIRD_RECORD_AT + len(_EXACT_RECORD)
), "byte _CHUNK is not inside the third record, so the offset arithmetic below is wrong"
assert (_CHUNK - _THIRD_RECORD_AT) % 3 != 0, (
    "byte _CHUNK falls on a character boundary, so a skipped trim would leave no "
    "U+FFFD and the case would only be half visible"
)

#: A stream whose evicted chunk ends EXACTLY on a newline, so the bytes that
#: survive already begin on a whole line and are owed no trim.
#:
#: "Some bytes were dropped" does not imply "the front is now mid-line". Trimming
#: on the weaker condition costs the whole first retained line -- intact, and
#: counted into the omitted-bytes total, so nothing in the output admits it went.
_NEWLINE_CUT_FIRST = b"x" * (_CHUNK - 1) + b"\n"
_WHOLE_LINE_B = b"B" * 20_000
_NEWLINE_CUT_STDOUT = _NEWLINE_CUT_FIRST + _WHOLE_LINE_B + b"\n" + b"z" * (3 * _CHUNK)
assert len(_NEWLINE_CUT_FIRST) == _CHUNK, (
    "the first record is not exactly one chunk, so the chunk boundary does not "
    "land on its newline and the case is not the one being pinned"
)
assert (
    _NEWLINE_CUT_STDOUT[_CHUNK - 1 : _CHUNK] == b"\n"
), "the last byte of the first chunk is not a newline, so nothing is being tested"
assert (
    len(_WHOLE_LINE_B) < _CHUNK
), "line B spans chunks, so it is not one retained line"
assert (
    len(_NEWLINE_CUT_STDOUT) > 3 * _CHUNK
), "fewer than 4 chunks, so stopping after 3 would never happen and the case is vacuous"

#: Chunk eviction ends on a newline, and THEN the byte-level overflow cut lands
#: mid-line -- so the "already at a whole line" flag must be re-decided by the
#: later cut, not left as the eviction set it.
#:
#: The two cuts can disagree, and only the last one describes where the retained
#: region now begins. A flag recorded by the eviction and never revisited says
#: "whole line" while the overflow cut has just sliced through one.
#:
#: This needs a cap that is NOT a chunk multiple, which is why the other
#: fixtures here cannot reach it: with a chunk-multiple cap the retained total
#: lands exactly on the limit and the overflow cut never runs at all.
_OVERFLOW_CAP = _CHUNK + _CHUNK // 2
_OVERFLOW_FIRST = b"x" * (_CHUNK - 1) + b"\n"
_OVERFLOW_SPANNING = b"y" * 50_000
_OVERFLOW_WHOLE = b"W" * 20_000
_OVERFLOW_STDOUT = (
    _OVERFLOW_FIRST
    + _OVERFLOW_SPANNING
    + b"\n"
    + _OVERFLOW_WHOLE
    + b"\n"
    + b"z" * 100_000
)
#: Where the overflow cut falls: 3 chunks arrive, chunk 0 is evicted, and the
#: remaining 2 chunks are cut back to the cap.
_OVERFLOW_CUT_AT = 3 * _CHUNK - _OVERFLOW_CAP
assert _OVERFLOW_CAP % _CHUNK != 0, (
    "the cap is a chunk multiple, so the retained total lands exactly on it and "
    "the overflow cut this fixture exists to exercise never runs"
)
assert _OVERFLOW_FIRST.endswith(b"\n") and len(_OVERFLOW_FIRST) == _CHUNK, (
    "chunk 0 does not end on a newline, so eviction would not set the flag and "
    "there would be nothing for the later cut to correct"
)
assert (
    _CHUNK <= _OVERFLOW_CUT_AT - 1 < _CHUNK + len(_OVERFLOW_SPANNING)
), "the overflow cut does not land inside a line, so the flag would rightly stay set"
assert _CHUNK + len(_OVERFLOW_SPANNING) > _OVERFLOW_CUT_AT, (
    "the spanning line's newline is before the cut, so there would be no line "
    "break left for the trim to resume at"
)
assert (2 * _CHUNK) - _CHUNK < _OVERFLOW_CAP <= (3 * _CHUNK) - _CHUNK, (
    "eviction does not drop exactly one chunk here, so the flag is not set by "
    "the eviction and the case is not the one being pinned"
)
assert (
    len(_OVERFLOW_STDOUT) > 3 * _CHUNK
), "fewer than 4 chunks, so stopping after 3 would never happen and the case is vacuous"

#: The overflow cut lands EXACTLY ON a newline, so the retained region already
#: begins at a whole line and no trim is owed -- the mirror image of
#: ``_OVERFLOW_STDOUT``, where the same cut slices through a line.
#:
#: Both fixtures exercise the same source line. That line decides the flag from
#: the byte before the overflow cut, and a wrong answer is a different kind of
#: damage in each direction: read as mid-line when it is not, an intact line is
#: thrown away; read as whole-line when it is not, the stream opens on a
#: fragment. One fixture cannot show both, so there are two.
#:
#: Chunk 0 ends on a newline here ON PURPOSE. It makes the eviction's flag agree
#: with the truth, so this case is red ONLY when the overflow line actively
#: computes the wrong answer -- not when it is missing. Deleting the line leaves
#: the eviction's correct ``True`` standing, which is what the mid-line fixture
#: above is for.
_AFTER_NL_FIRST = b"p" * (_CHUNK - 1) + b"\n"
#: Sized so the overflow cut falls on this line's trailing newline, exactly.
_AFTER_NL_SECOND = b"q" * (_OVERFLOW_CAP - _CHUNK - 1) + b"\n"
_AFTER_NL_WHOLE = b"C" * 20_000
_AFTER_NL_STDOUT = (
    _AFTER_NL_FIRST + _AFTER_NL_SECOND + _AFTER_NL_WHOLE + b"\n" + b"z" * 100_000
)
#: 3 chunks arrive, chunk 0 is evicted, the remaining 2 are cut back to the cap.
_AFTER_NL_DROPPED = _CHUNK + (2 * _CHUNK - _OVERFLOW_CAP)
assert len(_AFTER_NL_FIRST) == _CHUNK and _AFTER_NL_FIRST.endswith(b"\n"), (
    "chunk 0 is not exactly one chunk ending on a newline, so the eviction's "
    "flag is not the correct True this case needs it to be"
)
assert _AFTER_NL_STDOUT[_AFTER_NL_DROPPED - 1 : _AFTER_NL_DROPPED] == b"\n", (
    "the last byte the overflow cut drops is not a newline, so the retained "
    "region does NOT already start at a whole line and this case is testing "
    "the opposite of what it claims"
)
assert (
    _AFTER_NL_STDOUT[_AFTER_NL_DROPPED : _AFTER_NL_DROPPED + len(_AFTER_NL_WHOLE)]
    == _AFTER_NL_WHOLE
), "the line that must survive is not the one the cut leaves at the front"
assert _AFTER_NL_DROPPED > _CHUNK, (
    "the overflow cut drops nothing beyond the evicted chunk, so the line this "
    "case is about never runs"
)
assert (
    len(_AFTER_NL_WHOLE) < _CHUNK
), "the surviving line spans chunks, so it is not one retained line"
assert len(_AFTER_NL_STDOUT) > 3 * _CHUNK, (
    "fewer than 4 chunks, so stopping after 3 would never happen and the case "
    "is vacuous"
)

#: ONE line longer than the retained window, with no newline anywhere in it.
#:
#: This is the case the whole-line promise cannot cover: there is no line break
#: to resume at, so the output opens mid-line however the trim is written. It is
#: here to pin the documented exception, not to drive a fix.
_NO_NEWLINE_STDOUT = _ARROW * (2 * _CHUNK)
assert b"\n" not in _NO_NEWLINE_STDOUT, "the fixture has a newline, so a trim could run"
assert (
    len(_NO_NEWLINE_STDOUT) > 3 * _CHUNK
), "fewer than 4 chunks, so stopping after 3 would never happen and the case is vacuous"
assert _CHUNK % 3 != 0, (
    "the chunk boundary falls on a character boundary, so the fragment would not "
    "open on U+FFFD and half the case would be invisible"
)


class _ChunkedLog:
    """Faithful stand-in for ``ray.util.state.get_log``.

    Chunks at 64 KiB and decodes EACH CHUNK when ``encoding`` is set, exactly as
    the real generator does. That is the whole reason this is not a simpler
    double: a double that decoded the stream once, or yielded it whole, would
    make the pre-fix code look correct.

    It is a generator function, like the real one, so anything it raises is
    raised on the first ``next()`` rather than at call time.

    ``fail`` raises before the first chunk. ``fail_after`` raises after that many
    chunks have been yielded, which is a DIFFERENT failure and the one review
    found this file could not see: every case using ``fail`` alone raises on the
    first ``next()``, so none of them could tell whether bytes already received
    were kept or thrown away.
    """

    def __init__(self, stdout=b"", stderr=b"", fail=None, fail_after=None):
        self.streams = {"out": stdout, "err": stderr}
        self.fail = fail or {}
        self.fail_after = fail_after or {}
        self.calls = []

    def __call__(
        self,
        *,
        address,
        actor_id,
        tail,
        timeout,
        suffix,
        encoding="utf-8",
        errors="strict",
    ):
        self.calls.append(
            {
                "actor_id": actor_id,
                "tail": tail,
                "suffix": suffix,
                "encoding": encoding,
                "errors": errors,
            }
        )
        data = self.streams[suffix]
        if tail is not None and tail >= 0:
            # The LAST n lines, which is what a correct log API returns and what
            # makes a finite-tail assertion a real slice rather than a constant.
            data = b"\n".join(data.split(b"\n")[-tail:]) if tail else data
        to_raise = self.fail.get(suffix)
        after = self.fail_after.get(suffix)

        def _gen():
            if to_raise is not None:
                raise to_raise
            sent = 0
            for i in range(0, len(data), _CHUNK):
                if after is not None and sent >= after[0]:
                    raise after[1]
                chunk = data[i : i + _CHUNK]
                if encoding is not None:
                    chunk = chunk.decode(encoding=encoding, errors=errors)
                yield chunk
                sent += 1
            if after is not None:
                # The stream was shorter than the chunk count asked for, so the
                # failure never happened and the case would be vacuous.
                raise AssertionError(
                    f"fail_after={after[0]} but the fixture only had {sent} chunks"
                )

        return _gen()


def _actor():
    """A proxy actor instance with no ``__init__`` and no Ray cluster."""
    actor = object.__new__(_PLAIN_CLASS)
    actor.gcs_address = "127.0.0.1:6379"
    actor.application_replicas = {}
    return actor


def _install(monkeypatch, **kwargs):
    rec = _ChunkedLog(**kwargs)
    monkeypatch.setattr("bioengine.cluster.proxy_actor.get_log", rec)
    return rec


def _call(actor, **kwargs):
    """``get_actor_logs``, turning an escaping exception into a FAILURE.

    Deliberate: an exception escaping the test body is recorded by pytest's JUnit
    writer in a way that is easy to confuse with a collection error, and an error
    proves no assertion discriminated anything. ``pytest.fail`` makes the pre-fix
    arm a failure with the exception named in it.
    """
    try:
        return actor.get_actor_logs(**kwargs)
    except Exception as e:  # noqa: BLE001 - what the pre-fix arm does
        pytest.fail(f"get_actor_logs raised {type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# The fixture is a real trigger. This passes in BOTH arms by design: it is a
# statement about the bytes, not about the code, and it is what lets every case
# below rest on something other than the author's arithmetic.
# ---------------------------------------------------------------------------


def test_the_fixture_really_breaks_a_per_chunk_decode():
    chunks = [
        _SPLIT_STDERR[i : i + _CHUNK] for i in range(0, len(_SPLIT_STDERR), _CHUNK)
    ]
    assert len(chunks) > 3, (
        f"the split fixture is only {len(chunks)} chunks long; at least 4 are needed "
        "for three interior boundaries, which is what forces a character to be split"
    )
    split_at = []
    for n, chunk in enumerate(chunks):
        try:
            chunk.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            split_at.append(n)
    assert len(split_at) >= 2, (
        "the fixture does not actually split a character across chunk boundaries, so "
        f"it cannot reproduce the defect; chunks that failed to decode: {split_at}"
    )
    # ...and joining first makes it decode cleanly, which is the fix's premise.
    whole = _SPLIT_STDERR.decode("utf-8", errors="strict")
    assert whole.count("→") == _RUN_CHARS


# ---------------------------------------------------------------------------
# CLAUSE 1 -- logs_tail=-1 returns the replica's log lines.
# ---------------------------------------------------------------------------


def test_minus_one_returns_the_run_undamaged(monkeypatch):
    """The character count is the assertion a lazy fix cannot satisfy.

    Catching the error and returning one line gives 0 of them. Decoding each
    chunk with ``errors="replace"`` stops the exception but corrupts every
    boundary character, giving FEWER than ``_RUN_CHARS`` plus some U+FFFD. Only
    joining the chunks and decoding once returns all of them.
    """
    _install(monkeypatch, stdout=_SPLIT_STDOUT, stderr=_SPLIT_STDERR)
    logs = _call(_actor(), actor_id="a1", tail=-1)
    stderr = "\n".join(logs["stderr"])
    assert stderr.count("→") == _RUN_CHARS, (
        f"expected all {_RUN_CHARS} characters of the run, got "
        f"{stderr.count(chr(0x2192))}"
    )
    assert "�" not in stderr, (
        "the run came back with replacement characters in it, so the chunks were "
        "decoded separately rather than joined first"
    )


def test_minus_one_returns_both_ends_of_a_clean_stream(monkeypatch):
    """Completeness, on a stream where nothing can fail to decode.

    Pre-fix this returned the first 64 KiB: the oldest lines only. Both ends are
    asserted because each one alone is satisfiable by the wrong behaviour -- the
    first line by a first-chunk read, the last by a large finite tail.
    """
    _install(monkeypatch, stdout=_CLEAN_STDOUT, stderr=_CLEAN_STDERR)
    logs = _call(_actor(), actor_id="a1", tail=-1)
    assert len(logs["stdout"]) == len(_CLEAN_LINES), (
        f"expected all {len(_CLEAN_LINES)} lines, got {len(logs['stdout'])} "
        f"({100.0 * len(logs['stdout']) / len(_CLEAN_LINES):.1f}% of the stream)"
    )
    assert logs["stdout"][0] == _CLEAN_LINES[0].decode()
    assert logs["stdout"][-1] == _CLEAN_LINES[-1].decode()


def test_minus_one_returns_at_least_as_much_as_any_finite_tail(monkeypatch):
    """ "All available logs" cannot be less than "the last 30 lines"."""
    _install(monkeypatch, stdout=_CLEAN_STDOUT, stderr=_CLEAN_STDERR)
    actor = _actor()
    everything = _call(actor, actor_id="a1", tail=-1)
    for tail in (1, 30, 1000, 3000):
        finite = _call(actor, actor_id="a1", tail=tail)
        assert len(everything["stdout"]) >= len(finite["stdout"]), (
            f"logs_tail=-1 returned {len(everything['stdout'])} lines but "
            f"logs_tail={tail} returned {len(finite['stdout'])}"
        )
        # And -1 must be a superset, not merely a bigger number of lines.
        assert finite["stdout"][-1] in everything["stdout"], (
            f"the newest line that logs_tail={tail} returned is missing from the "
            "logs_tail=-1 result, so -1 read the wrong end of the stream"
        )


def test_a_byte_that_is_never_valid_utf8_costs_only_itself(monkeypatch):
    """A lone 0xFF must not cost the reader the other lines.

    Joining the chunks cannot repair this one -- it is invalid under any
    chunking -- so this is the case that pins the tolerant decode rather than the
    join.
    """
    _install(monkeypatch, stdout=_INVALID_STDOUT, stderr=b"")
    logs = _call(_actor(), actor_id="a1", tail=-1)
    assert "before the bad byte" in logs["stdout"]
    assert "after the bad byte" in logs["stdout"]
    assert len(logs["stdout"]) == 3


def test_a_stream_that_dies_partway_keeps_what_arrived(monkeypatch):
    """The exposure the whole-stream read CREATES, and review found it, not production.

    The old single-``next()`` read 64 KiB, so there was no "partway" to fail at.
    Reading the whole file over HTTP means a drop mid-transfer is possible, and
    most likely on exactly the large logs this method exists to return. If the
    error propagates, the per-stream handler replaces the stream with one line
    and every byte already in hand is lost -- the row's own failure, moved from
    between streams to inside one.

    Both halves are asserted: the lines that arrived, AND that the reply says it
    stopped early. Either alone is satisfiable by the wrong behaviour -- the
    lines by a fix that swallows the error silently, the notice by one that keeps
    discarding the data.
    """
    _install(
        monkeypatch,
        stdout=_CLEAN_STDOUT,
        stderr=_CLEAN_STDERR,
        fail_after={"err": (2, ConnectionError("Connection broken: IncompleteRead"))},
    )
    logs = _call(
        _actor(),
        actor_id="a1",
        tail=-1,
        timezone="Europe/Stockholm",
        creation_timestamp=1764000000.5,
    )
    # stdout was never touched by the failure.
    assert len(logs["stdout"]) == len(_CLEAN_LINES)
    # The two chunks that did arrive are ~128 KiB, i.e. thousands of lines.
    assert len(logs["stderr"]) > 1000, (
        "the bytes that had already arrived were discarded; stderr came back as "
        f"{logs['stderr'][:2]!r}"
    )
    assert logs["stderr"][0].startswith(
        "clean stderr line 0000000"
    ), "the retained lines do not start at the beginning of the stream"
    assert "stopped early" in logs["stderr"][-1], (
        "the reply is short and does not say so, which is the worse half of this "
        f"defect. Last line was {logs['stderr'][-1]!r}"
    )
    assert (
        "IncompleteRead" in logs["stderr"][-1]
    ), "the notice does not say WHAT could not be read"
    # ...and the metadata is untouched by any of it.
    assert logs.get("creation_timestamp") == 1764000000.5
    assert logs.get("timezone") == "Europe/Stockholm"


def test_a_stream_that_dies_before_any_chunk_is_still_one_error_line(monkeypatch):
    """The partial-read path must not change what a wholly failed stream looks like.

    There is nothing partial to keep, so the per-stream handler's single error
    line is right -- and the isolation cases above pin that shape. This is the
    control that stops the partial-read fix from leaking into the total-failure
    path.
    """
    _install(
        monkeypatch,
        stdout=_CLEAN_STDOUT,
        stderr=b"",
        fail={"err": ConnectionError("refused before the first byte")},
    )
    logs = _call(_actor(), actor_id="a1", tail=-1, timezone="UTC")
    assert len(logs["stderr"]) == 1, f"expected one error line, got {logs['stderr']!r}"
    assert logs["stderr"][0].startswith("Error retrieving stderr logs:")
    assert "stopped early" not in logs["stderr"][0]
    assert len(logs["stdout"]) == len(_CLEAN_LINES)
    assert logs.get("timezone") == "UTC"


def test_over_the_byte_limit_keeps_the_newest_and_says_what_it_dropped(monkeypatch):
    """The limit is stated, not silent, and it drops the OLDEST bytes.

    ``raising=False`` so that this reddens on its assertions against code that
    has no such constant rather than erroring on the monkeypatch.
    """
    monkeypatch.setattr(
        "bioengine.cluster.proxy_actor._MAX_LOG_BYTES_PER_STREAM",
        100_000,
        raising=False,
    )
    _install(monkeypatch, stdout=_CLEAN_STDOUT, stderr=b"")
    logs = _call(_actor(), actor_id="a1", tail=-1)
    joined = "\n".join(logs["stdout"])
    assert (
        _CLEAN_LINES[-1].decode() in joined
    ), "the newest line was dropped: the limit trimmed the wrong end"
    assert (
        _CLEAN_LINES[0].decode() not in joined
    ), "nothing was trimmed, so this case is not exercising the limit at all"
    assert "omitted" in logs["stdout"][0], (
        "the stream was trimmed without saying so; a short log that does not admit "
        f"it is worse than none. First line was: {logs['stdout'][0]!r}"
    )
    # The cut lands wherever the byte count falls, so the stream has to resume at
    # a whole line -- otherwise the first real line is a fragment of one, and a
    # reader cannot tell that from a line the replica actually wrote. The fixture
    # has fixed-width lines, so a fragment is detectable by length alone.
    assert logs["stdout"][1].startswith("clean stdout line "), (
        "the first retained line is a fragment, not a whole line: "
        f"{logs['stdout'][1]!r}"
    )
    assert len(logs["stdout"][1]) == len(_CLEAN_LINES[0]), (
        "the first retained line is the wrong length, i.e. it was cut mid-line: "
        f"{logs['stdout'][1]!r}"
    )
    assert "�" not in logs["stdout"][1], (
        "the cut split a character and left a replacement char at the start of a "
        f"line the replica is supposed to have written: {logs['stdout'][1]!r}"
    )


# ---------------------------------------------------------------------------
# The limit's EXACT boundary. The case above trims on every run because its
# limit is not a multiple of the chunk size; these three cover the boundary it
# therefore never visits, where the retained total comes out EQUAL to the limit.
# ---------------------------------------------------------------------------


def _at_the_limit(monkeypatch):
    """A read whose retained bytes come out equal to the limit, stopped partway.

    Stopping partway is not decoration: a stream read to the end finishes on a
    SHORT chunk, which drags the retained total below the limit and lets the
    trim run. Landing exactly on the limit needs every retained chunk to be
    full, so the read has to end on a chunk boundary -- which is what a stream
    that breaks does.
    """
    monkeypatch.setattr(
        "bioengine.cluster.proxy_actor._MAX_LOG_BYTES_PER_STREAM",
        2 * _CHUNK,
        raising=False,
    )
    _install(
        monkeypatch,
        stdout=_EXACT_STDOUT,
        stderr=b"",
        fail_after={"out": (3, ConnectionError("Connection broken: IncompleteRead"))},
    )
    return _call(_actor(), actor_id="a1", tail=-1)["stdout"]


def test_the_fixture_really_retains_exactly_the_limit():
    """Passes in BOTH arms by design: a statement about the bytes, not the code.

    It replays the eviction the code performs, on the fixture, with nothing
    under test -- so the two cases below rest on something other than the
    author's arithmetic. Without this, a fixture that quietly stopped landing on
    the boundary would turn both of them into vacuous passes.
    """
    cap = 2 * _CHUNK
    kept, kept_bytes, dropped = [], 0, 0
    for sent, i in enumerate(range(0, len(_EXACT_STDOUT), _CHUNK)):
        if sent >= 3:
            break
        kept.append(_EXACT_STDOUT[i : i + _CHUNK])
        kept_bytes += len(kept[-1])
        while kept and kept_bytes - len(kept[0]) >= cap:
            dropped += len(kept[0])
            kept_bytes -= len(kept[0])
            kept.pop(0)
    raw = b"".join(kept)
    assert dropped > 0, "nothing was evicted, so no trim is owed and the case is empty"
    assert len(raw) == cap, f"retained {len(raw)} bytes, not the limit {cap}"
    assert not len(raw) > cap, (
        "a `> limit` guard would fire on this fixture, so it is not exercising the "
        "exact-boundary case at all"
    )
    assert raw.decode("utf-8", errors="replace").startswith("�"), (
        "the retained region does not open mid-character, so a skipped trim would "
        "leave no U+FFFD to detect"
    )


def test_a_stream_retained_at_exactly_the_limit_still_starts_at_a_whole_line(
    monkeypatch,
):
    """The front was cut, so the stream still owes the reader a whole first line.

    A trim conditioned on the retained total being OVER the limit is skipped
    here, and the stream comes back opening on a fragment of a line the replica
    never wrote that way, carrying U+FFFD from the split character. The
    condition that holds is "were any bytes dropped", which is what produces the
    fragment in the first place.
    """
    out = _at_the_limit(monkeypatch)
    assert "omitted" in out[0], (
        "the front was cut without the stream saying so; first line was: " f"{out[0]!r}"
    )
    assert (
        "stopped early" in out[-1]
    ), f"the read broke partway and the stream does not say so: {out[-1]!r}"
    assert "�" not in out[1], (
        "the retained region began inside a character and was not trimmed to a "
        f"line, so the first line opens with a replacement char: {out[1]!r}"
    )
    assert out[1] == _EXACT_RECORD.decode(), (
        "the first line after the notice is not a whole record, i.e. the stream "
        f"resumed mid-line: {out[1][:40]!r}... ({len(out[1])} chars, expected "
        f"{len(_EXACT_RECORD.decode())})"
    )


def test_a_complete_stream_of_exactly_the_limit_is_left_alone(monkeypatch):
    """The control that separates the fix from relaxing the guard to ``>=``.

    A stream that is exactly the limit and was read to the end had NOTHING
    dropped, so it is not truncated and must come back whole, with no notice.
    Relaxing the trim to ``len(raw) >= limit`` would fire here, eat the first
    line, and then label an intact log as truncated -- because the notice is
    driven by the same counter the trim increments. Keying the trim on
    ``dropped_bytes`` leaves this case untouched.
    """
    monkeypatch.setattr(
        "bioengine.cluster.proxy_actor._MAX_LOG_BYTES_PER_STREAM",
        2 * _CHUNK,
        raising=False,
    )
    whole = _EXACT_STDOUT[: 2 * _CHUNK]
    assert len(whole) == 2 * _CHUNK, "the control's fixture is not exactly the limit"
    _install(monkeypatch, stdout=whole, stderr=b"")
    out = _call(_actor(), actor_id="a1", tail=-1)["stdout"]
    assert "omitted" not in out[0], (
        "an intact stream of exactly the limit was labelled truncated: "
        f"{out[0][:80]!r}"
    )
    assert out[0] == _EXACT_RECORD.decode(), (
        "the first line of an intact stream was trimmed away: "
        f"{out[0][:40]!r}... ({len(out[0])} chars)"
    )


def test_a_cut_that_lands_after_a_newline_keeps_the_next_whole_line(monkeypatch):
    """Bytes were dropped, and yet no trim is owed.

    Keying the trim on ``dropped_bytes`` alone trims whenever anything went,
    including when the dropped region ENDED on a newline -- where the retained
    bytes already start at a whole line. The trim then eats that intact line and
    adds its length to the omitted-bytes count, so the notice stays arithmetically
    correct and nothing in the output says a complete line was thrown away. The
    condition that holds is "did the cut land mid-line", which is the newline
    test, not the byte count.
    """
    monkeypatch.setattr(
        "bioengine.cluster.proxy_actor._MAX_LOG_BYTES_PER_STREAM",
        2 * _CHUNK,
        raising=False,
    )
    _install(
        monkeypatch,
        stdout=_NEWLINE_CUT_STDOUT,
        stderr=b"",
        fail_after={"out": (3, ConnectionError("Connection broken: IncompleteRead"))},
    )
    out = _call(_actor(), actor_id="a1", tail=-1)["stdout"]
    assert "omitted" in out[0], (
        "the front was cut without the stream saying so; first line was: " f"{out[0]!r}"
    )
    assert out[1] == _WHOLE_LINE_B.decode(), (
        "the first retained line already began on a line boundary and was trimmed "
        f"away anyway: {out[1][:40]!r}... ({len(out[1])} chars, expected "
        f"{len(_WHOLE_LINE_B)})"
    )
    assert f"{_CHUNK} earlier bytes" in out[0], (
        "the omitted-bytes count is not the evicted chunk alone, so a line was "
        f"trimmed and counted as dropped: {out[0]!r}"
    )


def test_the_later_cut_decides_whether_the_front_is_mid_line(monkeypatch):
    """Eviction ends on a newline, then the overflow cut slices through a line.

    Two cuts happen, and only the LAST one describes where the retained region
    now begins. A flag recorded by the whole-chunk eviction and never revisited
    says "already at a whole line" while the byte-level cut has just sliced
    through one, so no trim runs and the stream opens on a fragment.

    Reaching this needs a cap that is not a chunk multiple: with one, the
    retained total lands exactly on the limit and the overflow cut never runs,
    which is why every other case in this file leaves the line that re-decides
    the flag unexercised. Deleting that line keeps all of them green.
    """
    monkeypatch.setattr(
        "bioengine.cluster.proxy_actor._MAX_LOG_BYTES_PER_STREAM",
        _OVERFLOW_CAP,
        raising=False,
    )
    _install(
        monkeypatch,
        stdout=_OVERFLOW_STDOUT,
        stderr=b"",
        fail_after={"out": (3, ConnectionError("Connection broken: IncompleteRead"))},
    )
    out = _call(_actor(), actor_id="a1", tail=-1)["stdout"]
    assert "omitted" in out[0], (
        "the front was cut without the stream saying so; first line was: " f"{out[0]!r}"
    )
    assert out[1] == _OVERFLOW_WHOLE.decode(), (
        "the overflow cut landed mid-line and the stream was not trimmed to a "
        f"line boundary, so it opens on a fragment: {out[1][:40]!r}... "
        f"({len(out[1])} chars, expected {len(_OVERFLOW_WHOLE)})"
    )


def test_an_overflow_cut_that_lands_on_a_newline_keeps_the_whole_next_line(
    monkeypatch,
):
    """The other direction of the same decision, which was unpinned.

    ``test_the_later_cut_decides_whether_the_front_is_mid_line`` above fails when
    that line is DELETED. It does not fail when the line is replaced by a
    constant ``False``, because forcing "always mid-line" only ever trims more,
    and every other case in the file either expects a trim or never reaches the
    overflow cut at all. So the whole-line regression this file exists to pin can
    be reintroduced on the overflow path with the suite still green.

    Here the cut lands precisely on a newline, so the retained bytes already open
    on a whole line and trimming would eat it. Two independent signals say so:
    the first retained line is the intact one, and the omitted-bytes count is the
    two cuts alone, with nothing added for a line that was trimmed and then
    counted as dropped.
    """
    monkeypatch.setattr(
        "bioengine.cluster.proxy_actor._MAX_LOG_BYTES_PER_STREAM",
        _OVERFLOW_CAP,
        raising=False,
    )
    _install(
        monkeypatch,
        stdout=_AFTER_NL_STDOUT,
        stderr=b"",
        fail_after={"out": (3, ConnectionError("Connection broken: IncompleteRead"))},
    )
    out = _call(_actor(), actor_id="a1", tail=-1)["stdout"]
    assert "omitted" in out[0], (
        "the front was cut without the stream saying so; first line was: " f"{out[0]!r}"
    )
    assert out[1] == _AFTER_NL_WHOLE.decode(), (
        "the overflow cut landed on a newline, so the first retained line was "
        "already whole -- and it was trimmed away anyway: "
        f"{out[1][:40]!r}... ({len(out[1])} chars, expected "
        f"{len(_AFTER_NL_WHOLE)})"
    )
    assert f"{_AFTER_NL_DROPPED} earlier bytes" in out[0], (
        "the omitted-bytes count is more than the two cuts dropped, so an "
        f"intact line was trimmed and counted as dropped: {out[0]!r}"
    )


def test_one_line_longer_than_the_window_opens_mid_line_and_says_so(monkeypatch):
    """The documented exception. Passes in every arm by design.

    A single line longer than the retained window leaves no newline to resume at,
    so the output opens mid-line whatever the trim does. The choice this pins is
    that the fragment is KEPT rather than discarded -- the alternative, dropping
    everything when no line break survives, returns an empty stream for a replica
    that did print something. The omitted-bytes notice still fires, so the reader
    is told bytes went even though the first line cannot be made whole.
    """
    monkeypatch.setattr(
        "bioengine.cluster.proxy_actor._MAX_LOG_BYTES_PER_STREAM",
        2 * _CHUNK,
        raising=False,
    )
    _install(
        monkeypatch,
        stdout=_NO_NEWLINE_STDOUT,
        stderr=b"",
        fail_after={"out": (3, ConnectionError("Connection broken: IncompleteRead"))},
    )
    out = _call(_actor(), actor_id="a1", tail=-1)["stdout"]
    assert "omitted" in out[0], f"bytes went without the stream saying so: {out[0]!r}"
    assert len(out) >= 2, "the fragment was discarded, leaving no output at all"
    assert out[1], "the retained fragment came back empty"
    assert out[1].startswith("�"), (
        "the fragment does not open mid-character, so this fixture is no longer "
        f"exercising the no-newline case: {out[1][:20]!r}"
    )


# ---------------------------------------------------------------------------
# CLAUSE 2 -- one stream failing must not discard the other, nor the metadata.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("the state API did something unexpected"),
        ValueError("a malformed response"),
        OSError("the connection dropped"),
    ],
    ids=["runtime", "value", "oserror"],
)
def test_a_failing_stderr_leaves_stdout_and_the_metadata(monkeypatch, error):
    """These are all exceptions the old ``except RayStateApiException`` missed."""
    _install(monkeypatch, stdout=_SPLIT_STDOUT, stderr=b"", fail={"err": error})
    logs = _call(
        _actor(),
        actor_id="a1",
        tail=-1,
        timezone="Europe/Stockholm",
        creation_timestamp=1764000000.5,
    )
    assert len(logs["stdout"]) == 5, (
        "stdout was retrieved successfully and must still be here; got "
        f"{logs['stdout']!r}"
    )
    assert logs.get("creation_timestamp") == 1764000000.5
    assert logs.get("timezone") == "Europe/Stockholm"
    assert len(logs["stderr"]) == 1
    assert logs["stderr"][0].startswith("Error retrieving stderr logs:")


def test_a_failing_stdout_leaves_stderr_and_the_metadata(monkeypatch):
    """The same, the other way round, so the fix cannot be stream-specific."""
    _install(
        monkeypatch,
        stdout=b"",
        stderr=_SPLIT_STDOUT,
        fail={"out": RuntimeError("boom")},
    )
    logs = _call(
        _actor(),
        actor_id="a1",
        tail=-1,
        timezone="Europe/Stockholm",
        creation_timestamp=1764000000.5,
    )
    assert len(logs["stderr"]) == 5
    assert logs.get("timezone") == "Europe/Stockholm"
    assert logs["stdout"][0].startswith("Error retrieving stdout logs:")


def _caller(monkeypatch, replica_record, **log_kwargs):
    """A proxy actor wired up far enough to run ``get_deployment_logs``.

    Only ``get_deployment_replicas`` is replaced -- it asks Ray Serve for the
    live replica list, which needs a Serve deployment. Everything this clause is
    about runs for real: the metadata lookup, the broad handler, and
    ``get_actor_logs``.
    """
    rec = _install(monkeypatch, **log_kwargs)
    actor = _actor()
    actor.application_replicas = {"app": {"dep": {"replica-1": replica_record}}}
    actor.get_deployment_replicas = lambda application_id, deployment_name: {
        "replica-1": replica_record[0]
    }
    actor._get_actor_death_cause = lambda actor_id: {
        "reason": "OUT_OF_MEMORY",
        "message": "killed",
    }
    return actor, rec


def test_the_caller_keeps_the_other_stream_and_the_metadata(monkeypatch):
    """What a reader of ``get_app_status`` actually ends up with.

    Pre-fix the escaping error reached ``get_deployment_logs``'s broad handler,
    which replaced the whole entry -- so stdout, ``creation_timestamp`` and
    ``timezone`` all vanished even though none of them was what failed.
    """
    actor, _ = _caller(
        monkeypatch,
        ("actor-1", 1764000000.5, "Europe/Stockholm"),
        stdout=_SPLIT_STDOUT,
        stderr=b"",
        fail={"err": RuntimeError("boom")},
    )
    entry = actor.get_deployment_logs(
        application_id="app", deployment_name="dep", tail=-1
    )["replica-1"]
    assert (
        len(entry["stdout"]) == 5
    ), f"stdout was discarded by the caller; entry keys were {sorted(entry)}"
    assert entry.get("creation_timestamp") == 1764000000.5
    assert entry.get("timezone") == "Europe/Stockholm"


def test_the_caller_keeps_the_metadata_even_when_the_whole_read_fails(monkeypatch):
    """Both streams fail. The timestamp and timezone were never the thing that failed."""
    actor, _ = _caller(
        monkeypatch,
        ("actor-1", 1764000000.5, "Europe/Stockholm"),
        fail={"out": RuntimeError("boom"), "err": RuntimeError("boom")},
    )
    entry = actor.get_deployment_logs(
        application_id="app", deployment_name="dep", tail=-1
    )["replica-1"]
    assert (
        entry.get("creation_timestamp") == 1764000000.5
    ), f"the timestamp went with the logs; entry keys were {sorted(entry)}"
    assert entry.get("timezone") == "Europe/Stockholm"


def test_a_dead_replica_keeps_its_death_cause_and_its_metadata(monkeypatch):
    """The ``n_previous_replica > 0`` path has its own handler and its own entry."""
    rec = _install(monkeypatch, fail={"out": RuntimeError("boom")})
    actor = _actor()
    actor.application_replicas = {
        "app": {"dep": {"replica-dead": ("actor-dead", 1764000111.0, "Europe/Berlin")}}
    }
    actor.get_deployment_replicas = lambda application_id, deployment_name: {}
    actor._get_actor_death_cause = lambda actor_id: {
        "reason": "OUT_OF_MEMORY",
        "message": "killed",
    }
    del rec  # only installed to make the stdout read fail
    entry = actor.get_deployment_logs(
        application_id="app", deployment_name="dep", n_previous_replica=1, tail=-1
    )["replica-dead"]
    assert entry.get("death_cause", {}).get("reason") == "OUT_OF_MEMORY"
    assert (
        entry.get("creation_timestamp") == 1764000111.0
    ), f"the dead replica's timestamp was discarded; keys were {sorted(entry)}"
    assert entry.get("timezone") == "Europe/Berlin"


def test_a_registration_record_of_the_wrong_shape_does_not_raise(monkeypatch):
    """Hoisting the metadata read out of the try must not make it fatal.

    The unpack used to sit INSIDE the guarded block, so a malformed record was
    swallowed. Moving it out is only safe if it cannot raise.
    """
    actor, _ = _caller(
        monkeypatch,
        ("actor-1",),  # one element: nothing to unpack into three names
        stdout=_SPLIT_STDOUT,
        stderr=b"",
    )
    actor.get_deployment_replicas = lambda application_id, deployment_name: {
        "replica-1": "actor-1"
    }
    entry = actor.get_deployment_logs(
        application_id="app", deployment_name="dep", tail=-1
    )["replica-1"]
    assert len(entry["stdout"]) == 5
    assert "creation_timestamp" not in entry
    assert "timezone" not in entry


# ---------------------------------------------------------------------------
# MUST KEEP PASSING. A fix that broke any of these would satisfy every case
# above and silently delete the feature.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tail,expected", [(1, 1), (5, 5), (30, 30), (1000, 1000)])
def test_a_finite_tail_still_returns_that_many_lines(monkeypatch, tail, expected):
    _install(monkeypatch, stdout=_CLEAN_STDOUT, stderr=_CLEAN_STDERR)
    logs = _call(_actor(), actor_id="a1", tail=tail)
    assert len(logs["stdout"]) == expected
    assert len(logs["stderr"]) == expected
    # and it is the NEWEST lines, not the oldest
    assert logs["stdout"][-1] == _CLEAN_LINES[-1].decode()


def test_the_default_tail_still_returns_lines(monkeypatch):
    _install(monkeypatch, stdout=_CLEAN_STDOUT, stderr=_CLEAN_STDERR)
    logs = _call(_actor(), actor_id="a1")
    assert len(logs["stdout"]) == 100  # get_actor_logs' own default
    assert logs["stdout"][-1] == _CLEAN_LINES[-1].decode()


def test_zero_still_issues_no_log_query(monkeypatch):
    """Guards the behaviour this file's predecessor pinned, against this change."""
    rec = _install(monkeypatch, stdout=_CLEAN_STDOUT, stderr=_CLEAN_STDERR)
    logs = _call(
        _actor(), actor_id="a1", tail=0, timezone="UTC", creation_timestamp=1.0
    )
    assert logs["stdout"] == []
    assert logs["stderr"] == []
    assert rec.calls == [], f"tail=0 still reached the log API: {rec.calls}"
    assert logs["creation_timestamp"] == 1.0
    assert logs["timezone"] == "UTC"


def test_the_raw_bytes_are_requested_once_per_stream(monkeypatch):
    """Two reads per call, both asking for bytes -- not two decoded reads, and not four."""
    rec = _install(monkeypatch, stdout=_CLEAN_STDOUT, stderr=_CLEAN_STDERR)
    _call(_actor(), actor_id="a1", tail=-1)
    assert [c["suffix"] for c in rec.calls] == ["out", "err"]
    assert [c["tail"] for c in rec.calls] == [-1, -1]
    assert [c["encoding"] for c in rec.calls] == [None, None], (
        "the stream was fetched already-decoded, so each chunk was decoded on its "
        f"own and a boundary character can still split: {rec.calls}"
    )
