"""When the pre-check RDF read fails, the caller is TOLD the checks were skipped.

``infer`` pre-checks two things before queueing — that the input FITS the model
(``_input_fit_error``) and that the model can RETURN a result for an input that
size (``_unrepresentable_output_error``) — and both read one RDF. That read fails
OPEN by design: a pre-check refusing on a guess rejects work the model would have
accepted. The failing-open was not the defect. The SILENCE was.

Measured on the live public runner, ``serious-lobster`` at (1,1,768,768): 3 of 445
oversized inputs were accepted and came back as a (1,2,256,256) crop, all three
inside one ~5-minute window, with nothing in the payload saying no check had run.
A single pass showed 0 of 9 and read as "fixed" — which is why the rate, not one
run, is the evidence.

So: the read is retried once (5.0 s then 1.5 s), and when BOTH attempts fail the
job carries ``checks_skipped`` and ``get_infer_status`` surfaces it at the TOP
LEVEL.

WHAT MAKES EACH CASE RED
  1. forced raise      -> the job is still ACCEPTED (fail-open preserved) AND the
                          field is present with BOTH check names and the
                          exception CLASS. Red if the fix is absent, or if it
                          fails closed, or if it names only one check.
  2. happy path        -> the key is ABSENT, not present-and-empty. Red if the
                          field is attached unconditionally.
  3. transient         -> first attempt raises, retry succeeds: key ABSENT,
                          because nothing was skipped. This is the one a careless
                          implementation gets wrong — it is easy to set the field
                          on the first exception and never clear it.
  4. no retry at all   -> red if the read is attempted only once, which would make
                          the lead's ~6.5 s worst case a fiction.

On a tree WITHOUT the fix, cases 1, 3 and 4 fail on a named assertion rather than
erroring: the helper's absence is asserted explicitly.
"""

from __future__ import annotations

import asyncio
import inspect
from typing import Any, Dict, List, Optional, Tuple

import pytest

import entry


# --------------------------------------------------------------------------
# Reaching the code under test without standing up storage or a runtime.
# --------------------------------------------------------------------------


def _entry_class():
    """``EntryDeployment``, whether or not ``@bioengine.app`` wrapped it.

    The decorator may hand back a Deployment rather than the class; reading the
    wrong one raises AttributeError and every case below would go red for the
    wrong reason.
    """
    obj = entry.EntryDeployment
    return getattr(obj, "func_or_class", obj)


def _helper():
    """The coroutine under test, or a clean failure naming its absence."""
    fn = getattr(_entry_class(), "_read_rdf_for_preflight", None)
    assert fn is not None, (
        "EntryDeployment._read_rdf_for_preflight is absent: the pre-check RDF "
        "read is still a bare try/except that fails open SILENTLY, so a caller "
        "cannot tell a checked result from an unchecked one"
    )
    return fn


class _Stub:
    """Just enough object to run the helper: it only calls ``self.get_model_rdf``.

    ``raises_for`` is a count, not a flag, so 'fails twice' and 'fails once then
    succeeds' are the same stub with a different number.
    """

    def __init__(self, raises_for: int, exc: BaseException, rdf: Optional[dict]):
        self.raises_for = raises_for
        self.exc = exc
        self.rdf = rdf
        self.calls = 0

    async def get_model_rdf(self, model_id: str = "", **_: Any) -> dict:
        self.calls += 1
        if self.calls <= self.raises_for:
            raise self.exc
        return self.rdf


def _run(stub: _Stub) -> Tuple[Optional[dict], Optional[dict]]:
    return (
        asyncio.get_event_loop_policy()
        .new_event_loop()
        .run_until_complete(_helper()(stub, "some-model"))
    )


_RDF = {"format_version": "0.5.3", "inputs": [], "outputs": []}


# --------------------------------------------------------------------------
# 1. Forced raise: accepted anyway, and the caller is told.
# --------------------------------------------------------------------------


def test_both_attempts_fail_records_both_checks_and_the_exception_class():
    stub = _Stub(raises_for=2, exc=TimeoutError("boom"), rdf=_RDF)
    model_rdf, skipped = _run(stub)

    # Fail-open preserved: the helper returns rather than raising, which is what
    # lets ``infer`` go on to queue the job.
    assert model_rdf is None, (
        "the RDF could not be read, so it must be None — anything else would be "
        "handed to the pre-checks as if it had been read"
    )
    assert skipped is not None, (
        "both attempts failed and nothing was recorded: this is exactly the "
        "silent skip the row is about"
    )
    assert sorted(skipped["checks"]) == [
        "input_fit",
        "output_extent",
    ], f"one failed read skips BOTH pre-checks; got {skipped['checks']!r}"
    assert skipped["reason"] == "rdf_unreadable"
    assert skipped["error"] == "TimeoutError", (
        "the exception CLASS identifies the cause from production; got "
        f"{skipped['error']!r}"
    )
    assert "boom" not in str(skipped), (
        "the exception MESSAGE must not be carried: it can contain a URL and "
        "this field is public"
    )
    assert skipped["attempts"] == 2
    assert isinstance(skipped["seconds"], float)


def test_the_read_is_attempted_twice_not_once():
    stub = _Stub(raises_for=2, exc=RuntimeError("x"), rdf=_RDF)
    _run(stub)
    assert stub.calls == 2, (
        f"the read was attempted {stub.calls}x, not 2x — without the retry the "
        "~6.5s worst case the design is bounded by does not exist"
    )


def test_the_exception_class_is_whatever_actually_raised():
    """Not hard-coded to TimeoutError: the trigger is still unidentified, and
    this field is how it gets named from production."""

    class WeirdTransportError(Exception):
        pass

    stub = _Stub(raises_for=2, exc=WeirdTransportError("?"), rdf=_RDF)
    _, skipped = _run(stub)
    assert skipped["error"] == "WeirdTransportError"


# --------------------------------------------------------------------------
# 2. Happy path: nothing to say, so nothing is said.
# --------------------------------------------------------------------------


def test_a_successful_read_records_nothing():
    stub = _Stub(raises_for=0, exc=TimeoutError(), rdf=_RDF)
    model_rdf, skipped = _run(stub)
    assert model_rdf == _RDF
    assert skipped is None, (
        "nothing was skipped, so the field must be absent — a caller tests "
        "presence, not value"
    )
    assert stub.calls == 1, "a successful first read must not be repeated"


# --------------------------------------------------------------------------
# 3. Transient: the retry survives it, so the caller is told NOTHING.
# --------------------------------------------------------------------------


def test_a_transient_that_the_retry_survives_leaves_no_record():
    stub = _Stub(raises_for=1, exc=ConnectionResetError(), rdf=_RDF)
    model_rdf, skipped = _run(stub)
    assert stub.calls == 2, "the retry did not fire"
    assert model_rdf == _RDF, "the retry succeeded, so its RDF must be returned"
    assert skipped is None, (
        "the retry SUCCEEDED, so both pre-checks ran and there is nothing to "
        "report — setting the field on the first exception and never clearing "
        "it would tell callers their checked job was unchecked"
    )


# --------------------------------------------------------------------------
# 4. The payload: top level, and only when non-empty.
# --------------------------------------------------------------------------


def _blank_job() -> Dict[str, Any]:
    cls = _entry_class()
    blank = getattr(cls, "_blank_infer_job", None)
    assert blank is not None, "EntryDeployment._blank_infer_job is absent"
    return blank(object.__new__(cls), "ij-test", "some-model", False)


def test_the_blank_job_carries_the_field_so_a_recovered_record_has_it():
    job = _blank_job()
    assert "checks_skipped" in job, (
        "the skeleton is what a persisted record is merged onto, so a field "
        "missing here is missing from every recovered job"
    )
    assert job["checks_skipped"] is None
    assert not any(
        k.startswith("_") and "checks_skipped" in k for k in job
    ), "the key must not be underscore-prefixed: _write_infer_job_file strips those"


def test_progress_omits_the_key_when_nothing_was_skipped():
    cls = _entry_class()
    inst = object.__new__(cls)
    job = _blank_job()
    job["state"] = "completed"
    job["run_started_ts"] = 1.0
    inst._stage_timeline = lambda _job: {}
    progress = cls._infer_job_progress(inst, job)
    assert "checks_skipped" not in progress, (
        "the normal payload must be unchanged — present-and-None is not the same "
        "as absent to a caller testing presence"
    )


def test_progress_surfaces_the_key_at_the_TOP_LEVEL_never_inside_result():
    cls = _entry_class()
    inst = object.__new__(cls)
    job = _blank_job()
    job["state"] = "completed"
    job["run_started_ts"] = 1.0
    job["result"] = {"output0": "a-url"}
    job["checks_skipped"] = {
        "checks": ["input_fit", "output_extent"],
        "reason": "rdf_unreadable",
        "error": "TimeoutError",
        "attempts": 2,
        "seconds": 6.5,
    }
    inst._stage_timeline = lambda _job: {}
    progress = cls._infer_job_progress(inst, job)
    assert progress["checks_skipped"]["error"] == "TimeoutError"
    assert "checks_skipped" not in progress["result"], (
        "``result`` is the model's own output keyed by output-tensor name; a "
        "caller unpacking it must not meet a field describing the REQUEST"
    )


# --------------------------------------------------------------------------
# 5. infer still queues the job — the fix must not have made it fail closed.
# --------------------------------------------------------------------------


def _infer_source() -> str:
    return inspect.getsource(_entry_class().infer)


def test_infer_attaches_the_record_without_refusing():
    src = _infer_source()
    assert "_read_rdf_for_preflight" in src, "infer no longer uses the helper"
    assert "checks_skipped" in src, "infer never attaches the record to the job"
    # The record is attached, not raised on. A ``raise`` keyed to checks_skipped
    # would be a fail-CLOSED, which the lead ruled against explicitly.
    for line in src.splitlines():
        stripped = line.strip()
        if stripped.startswith("raise") and "checks_skipped" in stripped:
            pytest.fail(
                "infer raises on checks_skipped: the ruling was explicitly NO "
                "fail-closed — an unreadable RDF must still queue the job"
            )


def test_the_retry_timeout_is_shorter_than_the_first_attempt():
    first = getattr(entry, "_PREFLIGHT_RDF_TIMEOUT_S", None)
    retry = getattr(entry, "_PREFLIGHT_RDF_RETRY_TIMEOUT_S", None)
    assert retry is not None, "_PREFLIGHT_RDF_RETRY_TIMEOUT_S is absent"
    assert 0 < retry < first, (
        f"the retry ({retry}) must be shorter than the first attempt ({first}): "
        "it exists to survive a transient, not to double the wait on a call that "
        "was going to fail anyway"
    )
    assert (
        first + retry <= 7.0
    ), f"worst case {first + retry}s exceeds the ~6.5s the design is bounded by"
