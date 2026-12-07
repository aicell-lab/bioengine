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


class _ChunkedLog:
    """Faithful stand-in for ``ray.util.state.get_log``.

    Chunks at 64 KiB and decodes EACH CHUNK when ``encoding`` is set, exactly as
    the real generator does. That is the whole reason this is not a simpler
    double: a double that decoded the stream once, or yielded it whole, would
    make the pre-fix code look correct.

    It is a generator function, like the real one, so anything it raises is
    raised on the first ``next()`` rather than at call time.
    """

    def __init__(self, stdout=b"", stderr=b"", fail=None):
        self.streams = {"out": stdout, "err": stderr}
        self.fail = fail or {}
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

        def _gen():
            if to_raise is not None:
                raise to_raise
            for i in range(0, len(data), _CHUNK):
                chunk = data[i : i + _CHUNK]
                if encoding is not None:
                    chunk = chunk.decode(encoding=encoding, errors=errors)
                yield chunk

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
