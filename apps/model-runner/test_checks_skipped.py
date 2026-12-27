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

    async def _rdf_for_preflight(self, model_id: str) -> dict:
        return await self.get_model_rdf(model_id=model_id)  # no copy looked at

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
    """A SOURCE check, kept only as a cheap fail-closed tripwire.

    Round-1 review was right that this alone proves nothing a caller would see:
    deleting the two lines that actually attach the record left this test green,
    because the word ``checks_skipped`` still appears in a comment a few lines
    above. The behavioural proof is ``test_infer_...`` in section 6, which calls
    ``infer`` and reads what a caller reads. This one survives because what it
    is good at — noticing a ``raise`` keyed to the record — section 6 cannot see.
    """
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


# --------------------------------------------------------------------------
# 6. The wiring, exercised rather than grepped: CALL ``infer``.
#
# Round-1 review's blocking finding. Deleting the two lines in ``infer`` that
# attach the record
#
#     if checks_skipped:
#         job["checks_skipped"] = checks_skipped
#
# left every test above green — a caller would never see the field again and
# nothing went red. Sections 1-5 test the helper and the payload builder in
# isolation; NOTHING tested that they are connected. These do, by calling the
# real ``infer`` with ``get_model_rdf`` forced to fail and then reading what a
# caller reads: the job record, the ``get_infer_status`` payload, and the file
# a replacement replica would recover from.
#
# Only the three collaborators that need real infrastructure are stubbed — the
# model-id normalizer, the job sweeper and the background execution task. The
# persistence path is the REAL one.
# --------------------------------------------------------------------------


def _infer_instance(tmp_path, rdf_behaviour: _Stub):
    """An ``EntryDeployment`` with just enough wired to run ``infer`` to the
    point where the job exists and has been persisted."""
    cls = _entry_class()
    inst = object.__new__(cls)

    inst._inference_dir = tmp_path
    inst._infer_jobs = {}
    inst._normalize_model_id = lambda model_id: model_id
    inst._sweep_expired_infer_jobs = lambda: None
    inst._stage_timeline = lambda _job: {}
    inst.get_model_rdf = rdf_behaviour.get_model_rdf
    inst._rdf_for_preflight = rdf_behaviour._rdf_for_preflight

    # The real ones: the whole point is that the record reaches disk.
    for name in (
        "_blank_infer_job",
        "_new_infer_job",
        "_write_infer_job_file",
        "_persist_infer_job",
        "_load_infer_job_file",
        "_infer_job_progress",
    ):
        setattr(inst, name, getattr(cls, name).__get__(inst, cls))

    async def _never_runs(**_kwargs):
        # The job is never executed: this test is about what ``infer`` RECORDS
        # before dispatch, and running a prediction would need a runtime.
        return None

    inst._execute_infer = _never_runs
    return cls, inst


def _call_infer(inst, cls, tmp_path, **overrides):
    import numpy as np

    kwargs = dict(
        model_id="some-model",
        inputs=np.zeros((1, 1, 64, 64), dtype=np.float32),
        weights_format=None,
        default_blocksize_parameter=None,
        sample_id="sample",
        cache="check",
        preprocessing=None,
        postprocessing=None,
        return_download_url=False,
    )
    kwargs.update(overrides)

    async def _go():
        request_id = await cls.infer(inst, **kwargs)
        # Let the dispatched task finish so nothing is left pending; it is a
        # no-op coroutine.
        await asyncio.sleep(0)
        return request_id

    loop = asyncio.get_event_loop_policy().new_event_loop()
    try:
        return loop.run_until_complete(_go())
    finally:
        loop.close()


def _what_a_caller_sees(inst, cls, request_id, tmp_path):
    """The three places the record has to be, read the way callers read them."""
    job = inst._infer_jobs[request_id]
    progress = cls._infer_job_progress(inst, job)
    recovered = inst._load_infer_job_file(tmp_path / request_id)
    return job, progress, recovered


def test_infer_with_an_unreadable_rdf_queues_AND_the_caller_sees_the_field(tmp_path):
    cls, inst = _infer_instance(
        tmp_path, _Stub(raises_for=2, exc=TimeoutError("boom"), rdf=_RDF)
    )
    request_id = _call_infer(inst, cls, tmp_path)

    assert isinstance(request_id, str) and request_id.startswith("ij-"), (
        "the job was NOT queued: the fix must stay fail-OPEN — an unreadable "
        f"RDF still accepts the work. Got {request_id!r}"
    )

    job, progress, recovered = _what_a_caller_sees(inst, cls, request_id, tmp_path)

    assert job.get("checks_skipped"), (
        "infer did not attach the record to the job. This is the mutant that "
        "round 1 found: delete the two attaching lines and every other test "
        "here still passes while the caller is told nothing."
    )
    assert sorted(job["checks_skipped"]["checks"]) == ["input_fit", "output_extent"]
    assert job["checks_skipped"]["error"] == "TimeoutError"

    assert progress.get("checks_skipped", {}).get("error") == "TimeoutError", (
        "get_infer_status does not surface it: the record exists but no caller "
        "can reach it"
    )
    assert "checks_skipped" not in (progress.get("result") or {})

    assert recovered is not None, "nothing was persisted for this request"
    assert recovered.get("checks_skipped", {}).get("error") == "TimeoutError", (
        "the record did not survive the round trip through job.json, so a "
        "replica replaced between queueing and the first poll serves a job "
        "that looks checked"
    )


def test_infer_with_a_NON_DICT_rdf_also_tells_the_caller(tmp_path):
    """The second round-1 finding, end to end.

    ``yaml.safe_load`` of an empty 200 body returns ``None`` without raising.
    Both pre-checks are guarded on ``isinstance(model_rdf, dict)``, so before
    the fix this skipped both of them and recorded nothing — a silent skip
    reached without any exception at all.
    """
    cls, inst = _infer_instance(
        tmp_path, _Stub(raises_for=0, exc=TimeoutError(), rdf=None)
    )
    request_id = _call_infer(inst, cls, tmp_path)
    job, progress, _ = _what_a_caller_sees(inst, cls, request_id, tmp_path)

    assert job.get("checks_skipped"), (
        "the RDF read RETURNED None and both pre-checks were skipped, yet the "
        "caller was told nothing — an exception is not the only way this read "
        "comes back useless"
    )
    assert job["checks_skipped"]["error"] == "NonDictRDF", (
        "the cause must be distinguishable from an exception in production; got "
        f"{job['checks_skipped']['error']!r}"
    )
    assert job["checks_skipped"]["attempts"] == 2, "a non-mapping must be retried"
    assert progress["checks_skipped"]["error"] == "NonDictRDF"


def test_infer_records_NOTHING_when_the_rdf_reads_fine(tmp_path):
    """The control. Without it the two tests above pass under an implementation
    that attaches the field unconditionally, which would tell every caller its
    checked job was unchecked."""
    cls, inst = _infer_instance(
        tmp_path, _Stub(raises_for=0, exc=TimeoutError(), rdf=_RDF)
    )
    request_id = _call_infer(inst, cls, tmp_path)
    job, progress, recovered = _what_a_caller_sees(inst, cls, request_id, tmp_path)

    assert not job.get(
        "checks_skipped"
    ), "the RDF read fine, so both checks ran and there is nothing to report"
    assert "checks_skipped" not in progress
    assert not (recovered or {}).get("checks_skipped")


def test_a_non_dict_rdf_is_unreadable_at_the_helper_too(tmp_path):
    """The same finding at the unit level, where round 1 measured it:
    ``_read_rdf_for_preflight`` with ``get_model_rdf`` returning None used to
    return ``(None, None)`` — no RDF and no record."""
    stub = _Stub(raises_for=0, exc=TimeoutError(), rdf=None)
    model_rdf, skipped = _run(stub)
    assert model_rdf is None
    assert skipped is not None, "a non-mapping read as a SUCCESS and said nothing"
    assert skipped["error"] == "NonDictRDF"
    assert skipped["reason"] == "rdf_unreadable"
    assert stub.calls == 2
