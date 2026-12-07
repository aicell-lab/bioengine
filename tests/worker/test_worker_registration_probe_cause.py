"""A failed registration probe must report the cause it established, not a guess.

The worker's registration probe can fail two ways with opposite remedies:

* **the server answered** and does not serve this worker's service id — the
  registration really is gone, and rebuilding the client is the fix;
* **the probe never reached the server** — nothing has been learned about the
  registration at all, and the fault is this host's route to Hypha.

Both used to produce one sentence: ``Hypha no longer serves '<id>' (<err>)``.
That asserts the first for both, and it was measured wrong: during a deliberate
network cut the worker logged that line 52s in, while an independent observer
watched Hypha go on serving the service for another ~290s. The line an operator
reads first named a system that was working.

The empty parenthetical in that measurement has a precise cause, pinned by
``test_a_timeout_is_never_reported_as_an_empty_reason`` below:
``asyncio.wait_for`` raises ``TimeoutError``, and ``str(TimeoutError())`` is
``""``. So the one slot that could have carried the reason rendered blank, which
reads as a confident answer rather than as a question that failed.

The classifier is deliberately three-valued. ``undetermined`` exists so that an
unrecognised failure says so, instead of defaulting back to "the server says it
is gone" — defaulting that way is the whole of the original defect.

``test_the_three_causes_do_not_share_a_message`` is the arm the fix exists for:
a single arm cannot detect this defect, because the defect is precisely that the
two cases looked identical.
"""

import asyncio
import logging
import time

import pytest

from bioengine.worker import worker as worker_module
from bioengine.worker.worker import (
    BioEngineWorker,
    _EXCEPTION_DETAIL_MAX_CHARS,
    _PROBE_NOT_SERVED,
    _PROBE_SESSION_CLOSED,
    _PROBE_UNDETERMINED,
    _PROBE_UNREACHABLE,
    classify_probe_failure,
    describe_exception,
    probe_failure_message,
)

WORKSPACE = "my-ws"
CLIENT_ID = "pod-1"
SERVICE_ID = f"{WORKSPACE}/{CLIENT_ID}:bioengine-worker"

#: The single sentence both causes used to produce. Kept verbatim so the control
#: arm can show it cannot tell them apart -- see
#: ``test_the_old_single_sentence_could_not_have_distinguished_them``.
_OLD_TEMPLATE = (
    "Hypha no longer serves '{service_id}' ({error}). "
    "Rebuilding the connection and re-registering..."
)

# The server answered. Hypha's own wording for a service it does not serve.
SERVER_SAID_ABSENT = RuntimeError(f"Service not found: {SERVICE_ID}")
# The probe did not complete. This is the exact exception the measured incident
# produced, and the reason the message rendered with an empty parenthetical.
PROBE_TIMED_OUT = asyncio.TimeoutError()
# The other measured transport failure, from the same incident's escalation line.
CONNECT_REFUSED = ConnectionRefusedError(111, "Connect call failed")
# hypha-rpc reports a closed connection as a plain exception, not an OSError, so
# the structural type test cannot see it.
SOCKET_CLOSED = RuntimeError("connection closed")
# Recognised as neither. The point of the third state.
SOMETHING_ELSE = ValueError("the probe returned a shape nobody expected")


class _Server:
    """Stand-in for the worker's Hypha client, failing a chosen way.

    Deliberately has no ``echo``: the standalone heartbeat is gone, and a
    reinstated one should fail these tests rather than pass quietly.
    """

    def __init__(self, error=None):
        self._error = error
        self.probe_calls = 0
        self.disconnected = False

    async def get_service_info(self, service_id):
        self.probe_calls += 1
        if self._error is not None:
            raise self._error
        return {"id": service_id}

    async def disconnect(self):
        self.disconnected = True


def _bare_worker(server):
    worker = object.__new__(BioEngineWorker)
    worker.logger = logging.getLogger("test-bioengine-worker-probe-cause")
    worker.start_time = None  # keeps __del__ quiet on a hand-built instance
    worker.server = server
    worker.full_service_id = SERVICE_ID
    worker._registration_probe_due_at = 0.0
    worker._registration_failing = False
    worker._registration_ok_at = time.time()
    worker._registration_window_start = worker._registration_ok_at
    worker._registration_window_failures = 0
    worker._monitor_consecutive_errors = 0
    worker.enable_access_requests = False

    async def _connect():
        # A rebuilt client reaches a server that is answering again, so the
        # first-detection line is the only thing these tests read.
        worker.server._error = None

    async def _register():
        return None

    worker._connect_to_server = _connect
    worker._register_bioengine_worker_service = _register
    return worker


# ===== the classifier =====


@pytest.mark.parametrize(
    "error, expected",
    [
        (SERVER_SAID_ABSENT, _PROBE_NOT_SERVED),
        (PROBE_TIMED_OUT, _PROBE_UNREACHABLE),
        (CONNECT_REFUSED, _PROBE_UNREACHABLE),
        (SOCKET_CLOSED, _PROBE_UNREACHABLE),
        (SOMETHING_ELSE, _PROBE_UNDETERMINED),
    ],
    ids=["server-answered", "timed-out", "refused", "socket-closed", "unrecognised"],
)
def test_each_failure_is_classified_by_what_it_establishes(error, expected):
    assert classify_probe_failure(error) == expected


def test_an_unrecognised_failure_is_undetermined_and_not_the_servers_verdict():
    """The honest third answer, and the one the old code never had.

    Asserted as its own case because the regression to guard against is not
    "misclassified" in general — it is specifically falling back to
    ``not_served``, which names a system that may be working.
    """
    assert classify_probe_failure(SOMETHING_ELSE) != _PROBE_NOT_SERVED
    assert classify_probe_failure(SOMETHING_ELSE) == _PROBE_UNDETERMINED


def test_a_transport_error_is_not_read_as_the_servers_verdict():
    """Type first, text second — a connection error that happens to say
    "not found" is still a connection error, because no reply arrived."""
    confusing = ConnectionResetError(104, "Service not found, connection reset")
    assert classify_probe_failure(confusing) == _PROBE_UNREACHABLE


# hypha-rpc's own STALE-REFERENCE errors. It lists these as retryable after a
# reconnect (``_STALE_SERVICE_ERROR_PATTERNS``), and none of them is a statement
# about this worker's registration. An earlier version of the phrase tuple
# carried a bare "not found" and "does not exist", so every one of these
# classified as the server's verdict — the defect being fixed, in a narrower
# form. Hypha's real wording for an absent service is the full "Service not
# found", measured live.
STALE_RPC_REFERENCES = [
    Exception("Method expired or not found: my-ws/pod-1:abc"),
    Exception("Session not found: abc"),
    Exception("session does not exist anymore: k"),
]


@pytest.mark.parametrize(
    "error",
    STALE_RPC_REFERENCES,
    ids=["method-expired", "session-not-found", "session-gone"],
)
def test_a_stale_rpc_reference_is_not_the_servers_verdict_about_the_service(error):
    """The arm that was missing, and that fails against the first draft.

    These must NOT read as "Hypha answered and no longer serves <id>": they are
    about an RPC method or session, they follow an ordinary reconnect, and
    announcing them as a lost registration points the operator at the wrong
    thing all over again.
    """
    assert classify_probe_failure(error) != _PROBE_NOT_SERVED
    message = probe_failure_message(SERVICE_ID, error)
    assert "answered and no longer serves" not in message


#: Hypha's wording when it declares the worker's OWN session dead while the
#: socket is still open. MEASURED on hypha.aicell.io, 2026-12-07: a second
#: client tried to connect with an existing client_id; the newcomer is refused
#: ("Client already exists and is active"), and from then on every call the
#: incumbent makes comes back with this. It is a plain ``Exception`` with no
#: errno, and the three words between "connection" and "closed" are enough to
#: defeat a substring test for "connection closed" or "connection is closed".
SESSION_DECLARED_CLOSED = Exception(
    "RemoteError:Connection has already been closed "
    "(client: my-ws/bioengine-worker-1)"
)


def test_a_session_the_server_declares_closed_is_neither_of_the_first_two():
    """The measurement that decides this is the CONTROL, not the wording.

    In the scenario this error comes from, an independent third client asked
    about the same service at the same moment and got
    ``KeyError: 'Service not found: <id>@*'``. So the registration is gone with
    the session, and the two obvious classifications are both false statements:

    * ``unreachable`` says "could not reach Hypha" and "Hypha may well still be
      serving it" — a working network blamed, and a gone service called fine.
      That is this change's own defect pointed at a different system, which is
      strictly worse than saying nothing.
    * ``undetermined`` says the failure is "neither a transport failure nor the
      server's verdict" when the server answered in as many words.

    So it gets its own cause and its own sentence.
    """
    assert classify_probe_failure(SESSION_DECLARED_CLOSED) == _PROBE_SESSION_CLOSED

    message = probe_failure_message(SERVICE_ID, SESSION_DECLARED_CLOSED)
    # The two wordings it must never borrow, named individually so a failure
    # says WHICH false claim came back.
    assert "Could not reach Hypha" not in message, message
    assert "may well still be serving" not in message, message
    assert "could not be determined" not in message, message
    # And what it must say instead: the server's own words, and the
    # consequence for the registration that the control measured.
    assert "Connection has already been closed" in message
    assert "session has been closed" in message
    assert "no longer served" in message
    assert SERVICE_ID in message


def test_the_session_closed_cause_is_distinct_from_every_other():
    """A fourth cause earns its keep only if it reads differently from the
    other three; otherwise it is an enum nobody can act on."""
    errors = (
        SESSION_DECLARED_CLOSED,
        SERVER_SAID_ABSENT,
        PROBE_TIMED_OUT,
        SOMETHING_ELSE,
    )
    assert len({classify_probe_failure(e) for e in errors}) == 4
    messages = {probe_failure_message(SERVICE_ID, e) for e in errors}
    assert len(messages) == 4, messages


def test_the_phrase_alone_does_not_license_saying_hypha_answered():
    """Without the marker that the payload came off the wire, it is not an answer.

    ``_PROBE_SESSION_CLOSED``'s sentence opens "Hypha answered that ...", so
    matching on the wording alone would let a LOCAL failure that happens to
    borrow those words be published as the server's verdict. That is this whole
    change's defect pointed at a third system, and it is the reason the
    classifier wants the phrase *and* hypha-rpc's ``RemoteError:`` marker --
    which rpc.py prepends only when decoding an error object off the wire.

    Measured in the worker image: nothing under site-packages raises this
    phrase locally today, so this test is about the dependency set changing,
    not about a failure anyone has seen. It still has to hold, because what
    makes the sentence true is the marker and not the phrase.

    The required fallback is ``undetermined`` -- cause not established -- and
    specifically NOT ``unreachable``: "Hypha may well still be serving it" is
    the claim that started this row.
    """
    local_echo = Exception("Connection has already been closed (client: local)")

    assert classify_probe_failure(local_echo) == _PROBE_UNDETERMINED

    message = probe_failure_message(SERVICE_ID, local_echo)
    assert "Hypha answered" not in message, message
    assert "session has been closed" not in message, message
    assert "may well still be serving" not in message, message
    # And it must still carry the words it did get, or the fallback is the
    # blank-slot defect in yet another shape.
    assert "already been closed" in message, message


def test_the_servers_real_wording_is_still_recognised():
    """The narrowing must not cost the case it exists for.

    Measured live against a real Hypha server: a probe for an unregistered id
    raises a RemoteException wrapping ``KeyError("Service not found: ...")``.
    """
    assert (
        classify_probe_failure(Exception(f"Service not found: {SERVICE_ID}"))
        == _PROBE_NOT_SERVED
    )
    # The remote form, which is how it actually arrives.
    remote = Exception(f"RemoteException: KeyError: 'Service not found: {SERVICE_ID}'")
    assert classify_probe_failure(remote) == _PROBE_NOT_SERVED


# ===== a timeout says what it measured, since there is no errno to carry =====


def test_a_timeout_reports_the_bound_it_actually_waited():
    """`TimeoutError` alone is not actionable, and no errno exists for it.

    The criterion asks the unreachable line to carry the underlying error. On
    the measured incident's own path there is none — nothing replied, so there
    is no errno to report. The bound IS what was established, so the line
    carries it.
    """
    message = probe_failure_message(SERVICE_ID, PROBE_TIMED_OUT)
    assert f"no reply within {worker_module._REGISTRATION_PROBE_TIMEOUT_S}s" in message
    assert "TimeoutError" in message
    assert "()" not in message


def test_a_transport_error_that_does_have_an_errno_still_carries_it():
    """NO-OP ARM for the change above: the errno path must be untouched."""
    message = probe_failure_message(SERVICE_ID, CONNECT_REFUSED)
    assert "Errno 111" in message
    assert "no reply within" not in message, "that wording belongs to timeouts only"


# ===== the line stays readable: one line, bounded =====


def test_a_remote_traceback_is_folded_onto_one_line_and_capped():
    """Hypha returns a server-side failure as a multi-line remote traceback."""
    remote = Exception(
        "RemoteException: Traceback (most recent call last):\n"
        + "\n".join(
            f'  File "/home/hypha/core/x.py", line {i}, in f' for i in range(40)
        )
        + "\nKeyError: 'Service not found: x'"
    )
    detail = describe_exception(remote)

    assert "\n" not in detail, "a log line must not span lines"
    assert len(detail) <= 300 + len("Exception: ") + 8
    # CHANGED DELIBERATELY: this used to assert `detail.endswith("...")`, which
    # only holds for a cap that keeps the HEAD -- and a head-only cap always
    # discards the exception, because a traceback ends with it. So that
    # assertion pinned the defect rather than the requirement. The requirement
    # it was reaching for is that a shortened reason SAYS it was shortened, and
    # that still holds, with the marker in the middle instead.
    assert " ... " in detail, "a truncated reason must be marked as truncated"
    assert "Service not found" in detail, "the cause must survive the cap"


#: A Hypha server-side failure as it actually arrives: a remote traceback whose
#: LAST line carries the only fact worth printing. Long enough that the cap
#: applies, so the question "which end survives?" is forced.
REMOTE_TRACEBACK = Exception(
    "RemoteError:Traceback (most recent call last):\n"
    + "\n".join(
        f'  File "/home/hypha/core/workspace.py", line {i}, in wrapper'
        for i in range(40)
    )
    + f"\nKeyError: 'Service not found: {SERVICE_ID}@*'"
)


def test_the_cause_on_the_last_line_survives_the_cap():
    """A head-only cap keeps the file paths and throws away the reason.

    Hypha puts the exception itself on the LAST line of a remote traceback, so
    capping from the front prints 40 lines of ``File "...", line N`` and drops
    ``Service not found`` entirely. The line then names a service and gives a
    reason that is pure noise -- the same defect as the empty parenthetical,
    one shape along: a slot that looks filled and says nothing.
    """
    detail = describe_exception(REMOTE_TRACEBACK)

    assert "Service not found" in detail, (
        "the only useful fact was the part that got cut: " + detail
    )
    assert "\n" not in detail, "a log line must not span lines"
    assert len(detail) <= _EXCEPTION_DETAIL_MAX_CHARS + len("Exception: ") + 8


def _traceback_with_tail_of_length(length: int) -> Exception:
    """A 40-frame remote traceback whose LAST line is exactly `length` long.

    The last line is shaped like the realistic way to land on a long one: a
    ``KeyError`` naming a fully qualified ``<workspace>/<client>:<service>@<app>``
    id, which is how Hypha reports an absent service.
    """
    prefix = "KeyError: 'Service not found: "
    suffix = "@*'"
    pad = length - len(prefix) - len(suffix)
    assert pad > 0, f"fixture cannot build a tail of only {length} characters"
    tail = prefix + "w" * pad + suffix
    assert len(tail) == length, "fixture did not build the length it was asked for"
    return Exception(
        "RemoteError:Traceback (most recent call last):\n"
        + "\n".join(
            f'  File "/home/hypha/core/workspace.py", line {i}, in wrapper'
            for i in range(40)
        )
        + "\n"
        + tail
    )


#: Last-line lengths swept ACROSS the boundary where the budget for a head runs
#: out, not sampled either side of it. The arms above happened to use tails
#: well under the cap and at or above it; every one of them passed while the
#: four lengths in between rendered the entire folded traceback. A cap is a
#: claim about all inputs, so the fixture has to walk the edge.
@pytest.mark.parametrize(
    "tail_length",
    [120, 280, 293, 294, 295, 296, 297, 298, 299, 300, 301, 310, 420],
)
def test_the_cap_holds_at_every_length_around_the_budget_boundary(tail_length):
    """A reason is BOUNDED, for every shape of reason, or it is not capped.

    The budget left for the head is ``MAX - len(tail) - len(" ... ")``, which
    goes NEGATIVE while the tail is still shorter than ``MAX``. Python does not
    refuse a negative slice bound -- ``text[:-2]`` quietly means "all but the
    last two characters" -- so in that window the head became the whole
    traceback and the line it produced was an order of magnitude over the cap.
    """
    error = _traceback_with_tail_of_length(tail_length)
    detail = describe_exception(error)
    bound = _EXCEPTION_DETAIL_MAX_CHARS + len("Exception") + len(": ")

    assert len(detail) <= bound, (
        f"a {tail_length}-character last line rendered {len(detail)} characters, "
        f"over the {bound} the cap promises"
    )
    assert "\n" not in detail, "a log line must not span lines"
    assert "..." in detail, "a shortened reason must say it was shortened"
    # Whatever else is dropped, the END of the last line is the message itself.
    assert detail.endswith(str(error).splitlines()[-1][-40:]), detail
    if tail_length <= _EXCEPTION_DETAIL_MAX_CHARS:
        assert "Service not found" in detail, (
            "a last line that fits within the cap must keep its cause: " + detail
        )


def test_the_full_probe_line_still_carries_the_reason_at_the_call_site():
    """And it has to survive all the way into the line an operator reads, not
    only out of the helper."""
    message = probe_failure_message(SERVICE_ID, REMOTE_TRACEBACK)

    assert "Service not found" in message, message
    assert SERVICE_ID in message


def test_a_short_reason_is_not_marked_as_truncated():
    """NO-OP ARM: the cap must not touch an ordinary message."""
    detail = describe_exception(CONNECT_REFUSED)
    assert not detail.endswith("...")
    assert detail == "ConnectionRefusedError: [Errno 111] Connect call failed"


def test_operator_text_carries_no_raw_enum_tokens():
    """The identifiers are for branching, not for reading.

    `(not_served)` in a sentence is an enum leaking into the line this change
    exists to make readable.
    """
    for error in (
        SERVER_SAID_ABSENT,
        PROBE_TIMED_OUT,
        SOMETHING_ELSE,
        SESSION_DECLARED_CLOSED,
    ):
        message = probe_failure_message(SERVICE_ID, error)
        for token in (
            _PROBE_NOT_SERVED,
            _PROBE_UNREACHABLE,
            _PROBE_UNDETERMINED,
            _PROBE_SESSION_CLOSED,
        ):
            assert token not in message, f"{token!r} leaked into: {message}"


# ===== the reason is always present =====


def test_a_timeout_is_never_reported_as_an_empty_reason():
    """The measured defect, pinned at its root.

    ``str(asyncio.TimeoutError())`` is the empty string, which is why the
    incident's log line rendered as ``... serves '<id>' ().``
    """
    assert str(PROBE_TIMED_OUT) == "", "this test's premise, not the code's behaviour"

    assert describe_exception(PROBE_TIMED_OUT) == "TimeoutError"
    assert "()" not in probe_failure_message(SERVICE_ID, PROBE_TIMED_OUT)


def test_a_reason_that_says_something_is_kept_as_well_as_its_type():
    assert describe_exception(CONNECT_REFUSED) == (
        "ConnectionRefusedError: [Errno 111] Connect call failed"
    )


@pytest.mark.parametrize(
    "error",
    [
        SERVER_SAID_ABSENT,
        PROBE_TIMED_OUT,
        CONNECT_REFUSED,
        SOCKET_CLOSED,
        SOMETHING_ELSE,
    ],
    ids=["server-answered", "timed-out", "refused", "socket-closed", "unrecognised"],
)
def test_no_cause_ever_renders_an_empty_parenthetical(error):
    message = probe_failure_message(SERVICE_ID, error)
    assert "()" not in message
    assert SERVICE_ID in message


# ===== the clause this row exists for: the messages must differ =====


def test_the_three_causes_do_not_share_a_message():
    """One arm per cause cannot pass this; the defect was that they matched."""
    messages = {
        cause: probe_failure_message(SERVICE_ID, error)
        for cause, error in (
            (_PROBE_NOT_SERVED, SERVER_SAID_ABSENT),
            (_PROBE_UNREACHABLE, PROBE_TIMED_OUT),
            (_PROBE_UNDETERMINED, SOMETHING_ELSE),
        )
    }
    assert len(set(messages.values())) == 3, messages

    # Not just different strings: each has to be readable as its own cause, or
    # three distinct messages that all blame the server would pass the line
    # above while keeping the defect.
    assert "answered" in messages[_PROBE_NOT_SERVED]
    assert "Could not reach Hypha" in messages[_PROBE_UNREACHABLE]
    assert "Could not determine" in messages[_PROBE_UNDETERMINED]

    # And the unreachable one must not assert what it has not established.
    unreachable = messages[_PROBE_UNREACHABLE]
    assert "no longer serves" not in unreachable
    assert "may well still be serving" in unreachable


def test_the_old_single_sentence_could_not_have_distinguished_them():
    """CONTROL: show the previous wording failing the test above.

    Without this, a green suite says only that today's code passes; it does not
    show the test could ever have caught the defect. The old template is applied
    to the same two errors here, and the two renderings differ in nothing but an
    empty pair of brackets.
    """
    old_absent = _OLD_TEMPLATE.format(service_id=SERVICE_ID, error=SERVER_SAID_ABSENT)
    old_timeout = _OLD_TEMPLATE.format(service_id=SERVICE_ID, error=PROBE_TIMED_OUT)

    # Both assert the server's verdict, and the timeout carries no reason at all.
    assert "no longer serves" in old_absent
    assert "no longer serves" in old_timeout
    assert "()" in old_timeout, "the empty parenthetical, reproduced"

    # Strip the one differing fragment and the two are the same sentence.
    assert old_absent.replace(f" ({SERVER_SAID_ABSENT})", "") == old_timeout.replace(
        " ()", ""
    )

    # The same two errors through the current code are not the same sentence.
    new_absent = probe_failure_message(SERVICE_ID, SERVER_SAID_ABSENT)
    new_timeout = probe_failure_message(SERVICE_ID, PROBE_TIMED_OUT)
    assert new_absent != new_timeout


# ===== and at the call site, not only in the helper =====


@pytest.mark.asyncio
async def test_the_logged_line_differs_by_cause_at_the_call_site(caplog):
    """The helper being right is not the claim; the logged line is.

    Two runs of the real monitoring check, one per cause, reading what the
    worker actually logged on first detection.
    """
    logged = {}
    for name, error in (
        ("absent", RuntimeError(f"Service not found: {SERVICE_ID}")),
        ("unreachable", asyncio.TimeoutError()),
    ):
        worker = _bare_worker(_Server(error=error))
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger=worker.logger.name):
            await worker._check_service_registration()
        warnings = [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert warnings, f"{name}: first detection logged no warning at all"
        logged[name] = warnings[0]

    assert logged["absent"] != logged["unreachable"]
    assert "answered" in logged["absent"]
    assert "Could not reach Hypha" in logged["unreachable"]
    # The reason, present rather than an empty pair of brackets.
    assert "TimeoutError" in logged["unreachable"]
    assert "()" not in logged["unreachable"]


@pytest.mark.asyncio
async def test_a_served_registration_still_logs_nothing(caplog):
    """NO-OP ARM: the healthy path must be untouched by all of the above."""
    worker = _bare_worker(_Server(error=None))
    with caplog.at_level(logging.DEBUG, logger=worker.logger.name):
        await worker._check_service_registration()

    assert worker.server.probe_calls == 1
    assert [
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    ] == []
