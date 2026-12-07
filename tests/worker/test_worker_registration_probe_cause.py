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

from bioengine.worker.worker import (
    BioEngineWorker,
    _PROBE_NOT_SERVED,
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
