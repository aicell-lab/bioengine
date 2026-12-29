"""A completed array-output inference was unreadable through the poll loop.

``get_infer_status`` returned the raw ndarrays, and neither transport can carry
them: the HTTP route answers
``500 TypeError: Object of type bytes is not JSON serializable`` and the RPC
route stalls on the payload size. So an agent following the documented
submit-and-poll contract could not read its own result by either route.

A SMALL result stays inline, exactly as before. A result over the measured
inline limit is materialised as presigned download URLs instead, because an
inline result that large never comes back over the RPC transport at all.
``return_download_url`` no longer decides the SHAPE of ``result`` -- it decides
only whether the ``.npy`` files are also kept on disk. Converting changes no
working caller, because the array case worked over neither transport.

**On the re-sign, and why its arm is driven by the clock.**
A presigned URL dies after an hour. Measured 2026-12-01 against
``public/s3-storage``: ``get_file(file_path=..., use_proxy=True)`` returns
``X-Amz-Expires=3600``, and passing ``ttl`` to it is REJECTED, so the lifetime
is the service's and not ours to shorten.

An earlier version of this module claimed the expired-URL poll was unreachable,
reasoning that the job is swept at ``completed_at + _INFER_JOBS_TTL_SEC`` before
its URL expires. **That was wrong.** ``_sweep_expired_infer_jobs`` is called
ONLY from ``_new_infer_job``, and ``get_infer_status`` checks no TTL at all. On
an idle service a completed job stays pollable indefinitely while its URL dies,
so the state is LIVE and these arms reproduce production by moving the clock
rather than by injecting a stored timestamp.

"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import entry  # noqa: E402

_ENTRY_CLS = entry.EntryDeployment.func_or_class


def _m(name, instance):
    return getattr(_ENTRY_CLS, name).__get__(instance)


# Module-level, NOT per instance. A per-instance counter made a re-mint on a fresh
# replica produce the SAME url string, so the reload arm could not distinguish a
# re-mint from a no-op -- it read as "the fix does not work" when the fix was fine.
# Real presigning never repeats a URL: each carries a fresh X-Amz-Date and signature.
_SIG = iter(range(1, 10_000))


class _Entry:
    """Carries only what the two methods under test touch."""

    # getattr with a fallback on purpose. Referencing these directly would make a
    # tree that predates the fix raise at COLLECTION time, so the control would
    # error by absence instead of failing on behaviour -- and an error proves
    # nothing about what the old code did.
    _RESULT_URL_TTL_SEC = getattr(_ENTRY_CLS, "_RESULT_URL_TTL_SEC", 3600)
    _RESULT_URL_RESIGN_MARGIN_SEC = getattr(
        _ENTRY_CLS, "_RESULT_URL_RESIGN_MARGIN_SEC", 300
    )
    # Read DIRECTLY off the class, with no fallback. A fallback here would let a
    # renamed or deleted constant pass as a stale default instead of erroring,
    # which is the failure mode that let an earlier round go green while the
    # shipped limit had moved.
    _RPC_WHOLE_MESSAGE_MAX_BYTES = _ENTRY_CLS._RPC_WHOLE_MESSAGE_MAX_BYTES
    _RPC_OUTER_FRAME_MARGIN_BYTES = _ENTRY_CLS._RPC_OUTER_FRAME_MARGIN_BYTES
    # the real implementation, bound to the stand-in: this is the method the
    # size decision depends on, so the arms must exercise it rather than a copy
    _encoded_progress_size = _ENTRY_CLS._encoded_progress_size
    # ...and what it calls: the real progress builder and its stage timeline.
    # Binding the real ones keeps the arm measuring the shipped response rather
    # than a hand-made dict that could differ from it.
    _infer_job_progress = _ENTRY_CLS._infer_job_progress
    _stage_timeline = _ENTRY_CLS._stage_timeline
    _env_queue_position = _ENTRY_CLS._env_queue_position
    _run_queue_position = _ENTRY_CLS._run_queue_position
    # Same reasoning: a tree without the threshold must FAIL on behaviour
    # (converting a small result it should have left inline), not ERROR because
    # the constant is missing.
    _INLINE_RESULT_MAX_BYTES = getattr(
        _ENTRY_CLS, "_INLINE_RESULT_MAX_BYTES", 128 * 1024
    )

    _is_anonymous = False
    _DIRECT_RESULT_MAX_BYTES = _ENTRY_CLS._DIRECT_RESULT_MAX_BYTES
    _read_outputs = _ENTRY_CLS._read_outputs
    _fail_infer_result = _ENTRY_CLS._fail_infer_result
    _NO_OUTPUTS = _ENTRY_CLS._NO_OUTPUTS

    def __init__(self, tmp):
        self._inference_dir = tmp
        self.uploads = 0  # how many arrays were PUT to storage
        self.mints = 0  # how many URLs were signed
        self.persisted = 0

    async def _upload_array_for_result(self, array):
        self.uploads += 1
        self.mints += 1
        fp = f"temp/upload-{self.uploads}.npy"
        return f"https://example.invalid/{fp}?sig={next(_SIG)}", fp

    async def _save_array_to_temp_file(self, array):
        """The OLD helper, kept so a pre-fix tree exercises its real behaviour.

        Without it, the ``return_download_url=True`` arm fails on a pre-fix tree
        with AttributeError -- failure by absence, which says nothing about what
        the old code did. With it, that arm PASSES on both trees, which is the
        honest result: deleting the arrays when the flag is set is pre-existing
        behaviour this change preserves, not something it introduces.
        """
        url, _ = await self._upload_array_for_result(array)
        return url

    async def _get_download_url(self, file_path):
        self.mints += 1
        return f"https://example.invalid/{file_path}?sig={next(_SIG)}"

    _JOB_FILE_NAME = _ENTRY_CLS._JOB_FILE_NAME
    # the loader calls self._blank_infer_job, so the stand-in must carry the real one
    _blank_infer_job = _ENTRY_CLS._blank_infer_job

    async def _persist_infer_job(self, job):
        """Writes for real, through the shipped writer.

        A counter here is what hid the persistence defect: the re-sign fields
        were dropped by ``_write_infer_job_file`` and no arm could see it.
        """
        self.persisted += 1
        _m("_write_infer_job_file", self)(job)


def _job(request_id="req-1", return_download_url=False):
    job = _m("_blank_infer_job", _Entry(Path(".")))(
        request_id, "bioimage-io/affable-shark", return_download_url
    )
    job["state"] = "completed"
    job["completed_at"] = time.time()
    return job


#: Comfortably OVER the 128 KiB inline limit, per output: 40k float32 = 160 kB.
_BIG_ELEMS = 40_000
#: Comfortably UNDER it: 4 float32 = 16 bytes.
_SMALL_ELEMS = 4


def _write_outputs(tmp_path, request_id, keys=("mask", "prob"), elems=_BIG_ELEMS):
    """Write .npy outputs of a chosen size.

    The default is OVER the inline limit, because most arms here are about the
    URL path and that path only runs for a result too big to return inline.
    Arms about the inline path pass ``elems=_SMALL_ELEMS`` explicitly, so every
    arm states which side of the threshold it is on.
    """
    out = tmp_path / request_id / "output"
    out.mkdir(parents=True)
    for i, k in enumerate(keys):
        np.save(str(out / f"{k}.npy"), np.arange(elems, dtype="float32") + i)
    return out


@pytest.mark.asyncio
async def test_array_outputs_come_back_as_urls_not_arrays(tmp_path):
    """The core fix: ``result`` must hold URLs, so the payload can cross a wire."""
    e = _Entry(tmp_path)
    job = _job()
    _write_outputs(tmp_path, job["job_id"])
    await _m("_materialize_infer_result", e)(job)
    assert set(job["result"]) == {"mask", "prob"}, job["result"]
    assert all(isinstance(v, str) for v in job["result"].values()), job["result"]
    # the whole point: this is now encodable the way the HTTP route encodes
    json.dumps(job["result"], allow_nan=False)


@pytest.mark.asyncio
async def test_the_arrays_are_kept_on_disk_by_default(tmp_path):
    """``return_download_url=False`` keeps the files, so the URL is a convenience
    over a result that still exists rather than the only copy with an hour to live."""
    e = _Entry(tmp_path)
    job = _job(return_download_url=False)
    out = _write_outputs(tmp_path, job["job_id"])
    await _m("_materialize_infer_result", e)(job)
    assert out.is_dir(), "the outputs must survive when the caller did not ask for URLs"
    assert sorted(p.stem for p in out.glob("*.npy")) == ["mask", "prob"]


@pytest.mark.asyncio
async def test_return_download_url_true_still_deletes_them(tmp_path):
    """Unchanged behaviour for the flag's existing users: they asked for URLs and
    the presigned files become the durable copy."""
    e = _Entry(tmp_path)
    job = _job(return_download_url=True)
    out = _write_outputs(tmp_path, job["job_id"])
    await _m("_materialize_infer_result", e)(job)
    assert not out.is_dir(), "with the flag set the arrays are the caller's to fetch"


@pytest.mark.asyncio
async def test_the_file_paths_are_stored_so_a_url_can_be_re_minted(tmp_path):
    """Without the paths a later poll could only re-UPLOAD, or serve a dead URL."""
    e = _Entry(tmp_path)
    job = _job()
    _write_outputs(tmp_path, job["job_id"])
    await _m("_materialize_infer_result", e)(job)
    assert set(job["result_url_paths"]) == {"mask", "prob"}
    assert job["result_urls_minted_at"] is not None


@pytest.mark.asyncio
async def test_a_fresh_poll_does_not_re_mint(tmp_path):
    """A URL minted seconds ago must be handed back unchanged.

    Re-minting on every poll would put an S3 signature on a call the docs tell
    callers to make every 10 seconds.
    """
    e = _Entry(tmp_path)
    job = _job()
    _write_outputs(tmp_path, job["job_id"])
    await _m("_materialize_infer_result", e)(job)
    before, mints_before = dict(job["result"]), e.mints
    await _m("_resign_result_urls_if_stale", e)(job)
    assert job["result"] == before, "a fresh URL set must not change"
    assert e.mints == mints_before, "no signature should have been requested"


@pytest.mark.asyncio
async def test_a_poll_past_expiry_re_mints_the_urls(tmp_path, monkeypatch):
    """A LIVE state: an idle service holds a completed job past its URL's life.

    Driven by the CLOCK, not by rewriting the stored mint time, because the
    window is real. ``_sweep_expired_infer_jobs`` runs only from
    ``_new_infer_job`` and ``get_infer_status`` checks no TTL, so with no further
    submits the job stays pollable while its URL expires an hour after minting.
    """
    e = _Entry(tmp_path)
    job = _job()
    _write_outputs(tmp_path, job["job_id"])
    await _m("_materialize_infer_result", e)(job)
    before, uploads_before = dict(job["result"]), e.uploads

    # move time forward past the URL's life, touching nothing on the job
    real = time.time
    monkeypatch.setattr(entry.time, "time", lambda: real() + e._RESULT_URL_TTL_SEC + 60)
    await _m("_resign_result_urls_if_stale", e)(job)

    assert job["result"] != before, "an expired URL set must be replaced"
    assert set(job["result"]) == {"mask", "prob"}, job["result"]
    assert e.uploads == uploads_before, "re-minting must NOT re-upload the array"


@pytest.mark.asyncio
async def test_the_margin_re_mints_before_expiry_not_at_it(tmp_path, monkeypatch):
    """A URL handed out at the very last second is useless to the caller."""
    e = _Entry(tmp_path)
    job = _job()
    _write_outputs(tmp_path, job["job_id"])
    await _m("_materialize_infer_result", e)(job)
    before = dict(job["result"])
    # inside the margin but NOT yet expired, by the clock rather than by
    # rewriting the job
    real = time.time
    monkeypatch.setattr(
        entry.time,
        "time",
        lambda: real() + e._RESULT_URL_TTL_SEC - e._RESULT_URL_RESIGN_MARGIN_SEC + 5,
    )
    await _m("_resign_result_urls_if_stale", e)(job)
    assert job["result"] != before, "the margin must trigger a re-mint before expiry"


@pytest.mark.asyncio
async def test_the_re_sign_is_a_no_op_when_there_is_nothing_to_re_mint(tmp_path):
    """Control on the re-sign itself.

    A failed job carries ``{"error": ...}`` and no paths. If this raised or
    mutated the result, every poll on a failed job would break — and the arms
    above would still pass, since they only ever exercise the success path.
    """
    e = _Entry(tmp_path)
    job = _job()
    job["result"] = {"error": "boom"}
    await _m("_resign_result_urls_if_stale", e)(job)
    assert job["result"] == {"error": "boom"}
    assert e.mints == 0


@pytest.mark.asyncio
async def test_no_outputs_still_reports_an_error_rather_than_an_empty_success(tmp_path):
    """Pre-existing behaviour that the conversion must not have broken."""
    e = _Entry(tmp_path)
    job = _job()
    (tmp_path / job["job_id"] / "output").mkdir(parents=True)
    await _m("_materialize_infer_result", e)(job)
    assert "error" in job["result"], job["result"]
    assert e.uploads == 0


@pytest.mark.asyncio
async def test_the_re_sign_survives_a_replica_replacement(tmp_path, monkeypatch):
    """The arm whose absence hid a real defect.

    ``_write_infer_job_file`` keeps only keys that do NOT start with ``_``. While
    the re-sign fields were underscore-prefixed they were dropped on persist, so
    after an autoscale to zero and back the reloaded job carried the URL dict as
    ``result`` with no paths and no mint time -- and ``_resign_result_urls_if_stale``
    returned early on every later poll, serving a URL that 403s once it is an hour
    old. The earlier arms could not see it because the stand-in stubbed
    ``_persist_infer_job`` to a counter instead of writing.

    This goes through the SHIPPED writer and loader, on a fresh instance, which is
    what a replica replacement actually does.

    Worth noting from the writer: it persists ``result`` only when it is a dict
    of all strings, and nulls it otherwise. So the raw-array result was NEVER
    persistable, while a URL dict is -- which is a second, independent reason the
    conversion makes a completed inference survive a replica replacement.
    """
    e = _Entry(tmp_path)
    job = _job()
    _write_outputs(tmp_path, job["job_id"])
    await _m("_materialize_infer_result", e)(job)
    assert e.persisted >= 1, "the fixture must have written for real"

    # a different replica: a fresh instance reading the record off disk
    fresh = _Entry(tmp_path)
    reloaded = _m("_load_infer_job_file", fresh)(tmp_path / job["job_id"])
    assert reloaded is not None, "the record must be readable"
    assert reloaded["result"] == job["result"], "the URLs must come back"
    assert (
        reloaded["result_url_paths"] == job["result_url_paths"]
    ), "the file paths must SURVIVE the reload, or no later poll can re-mint"
    assert reloaded["result_urls_minted_at"] is not None

    # and a stale poll on the reloaded job must re-mint
    before = dict(reloaded["result"])
    real = time.time
    monkeypatch.setattr(
        entry.time, "time", lambda: real() + fresh._RESULT_URL_TTL_SEC + 60
    )
    await _m("_resign_result_urls_if_stale", fresh)(reloaded)
    assert reloaded["result"] != before, "a reloaded job must still be re-mintable"
    assert fresh.uploads == 0, "re-minting after a reload must not re-upload"


@pytest.mark.asyncio
async def test_a_small_result_stays_inline_exactly_as_before(tmp_path):
    """THE regression guard. Small array results cross the wire today and
    callers depend on it — the app's own frontend decodes ndarrays, and so
    does the tutorial. An earlier version of this change converted
    unconditionally and broke both.
    """
    e = _Entry(tmp_path)
    job = _job(return_download_url=False)
    out = _write_outputs(tmp_path, job["job_id"], elems=_SMALL_ELEMS)
    await _m("_materialize_infer_result", e)(job)
    assert set(job["result"]) == {"mask", "prob"}
    assert all(isinstance(v, np.ndarray) for v in job["result"].values()), job["result"]
    assert job["result_url_paths"] is None, "no URL was minted, so none is stored"
    assert out.is_dir(), "the arrays are the result, so they stay"


@pytest.mark.asyncio
async def test_several_small_outputs_that_add_up_do_convert(tmp_path):
    """The limit is the TOTAL serialized result, not the largest output. Two
    outputs each under the limit but over it together must convert, which is
    the case a per-output check would wave through."""
    limit = _ENTRY_CLS._RPC_WHOLE_MESSAGE_MAX_BYTES
    each = (limit // 4) // 2 + 64  # each ~half the limit, together over it
    e = _Entry(tmp_path)
    job = _job(request_id="sums-over")
    _write_outputs(tmp_path, job["job_id"], keys=("a", "b"), elems=each)
    await _m("_materialize_infer_result", e)(job)
    assert all(isinstance(v, str) for v in job["result"].values()), job["result"]


@pytest.mark.asyncio
async def test_return_download_url_forces_urls_even_for_a_small_result(tmp_path):
    """The documented request still wins at any size — it is the reliable path
    for an HTTP caller, which the service cannot detect from inside."""
    e = _Entry(tmp_path)
    job = _job(return_download_url=True)
    _write_outputs(tmp_path, job["job_id"], elems=_SMALL_ELEMS)
    await _m("_materialize_infer_result", e)(job)
    assert all(isinstance(v, str) for v in job["result"].values()), job["result"]


@pytest.mark.asyncio
async def test_the_documented_tutorial_result_stays_inline(tmp_path):
    """The regression a round threshold caused, pinned so it cannot return.

    ``tutorial_model_runner.ipynb`` runs ``ambitious-ant``, whose rdf.yaml
    declares ``output0`` float32, and its recorded output is (1,1,256,256) --
    exactly 262,144 raw bytes, which is the LAST size measured to come back
    over RPC (0.04 s). The notebook then does ``mask.shape``.

    A 128 KiB threshold converted that result to a URL and the documented
    example raised AttributeError. This arm asserts the real shape and dtype,
    not a stand-in for them, and asserts ``.shape`` works on what comes back.
    """
    e = _Entry(tmp_path)
    job = _job(request_id="tutorial-shape")
    out = tmp_path / job["job_id"] / "output"
    out.mkdir(parents=True)
    tutorial = np.zeros((1, 1, 256, 256), dtype="float32")
    assert tutorial.nbytes == 262_144, "the tutorial's own result size"
    # Its ENCODED estimate must sit UNDER the sourced cut — that is what keeps
    # the documented example inline, and the headroom is under a kilobyte, so a
    # per-output overhead that grew would surface here rather than in production.
    # headroom checked against an INDEPENDENT encoding, below
    np.save(str(out / "output0.npy"), tutorial)
    await _m("_materialize_infer_result", e)(job)
    got = job["result"]["output0"]
    assert isinstance(
        got, np.ndarray
    ), f"the documented example must stay inline, got {type(got)}"
    assert got.shape == (
        1,
        1,
        256,
        256,
    ), got.shape  # `.shape` works, as the notebook does
    assert got.dtype == np.dtype("float32")


@pytest.mark.asyncio
async def test_one_output_row_larger_converts(tmp_path):
    """And the boundary is not interpolated: one row more is 256*257*4 =
    263,168 bytes, which is EXACTLY the first payload measured to stall."""
    e = _Entry(tmp_path)
    job = _job(request_id="one-row-over")
    out = tmp_path / job["job_id"] / "output"
    out.mkdir(parents=True)
    bigger = np.zeros((1, 1, 257, 256), dtype="float32")
    assert bigger.nbytes == 263_168, "the first size measured to stall"
    np.save(str(out / "output0.npy"), bigger)
    await _m("_materialize_infer_result", e)(job)
    assert isinstance(job["result"]["output0"], str), "one row over must convert"


# === the ENCODED estimate, not the raw bytes ==============================


def _pessimistic_frame_bytes():
    """What hypha_rpc 0.21.40 adds AROUND the return value, measured.

    ``msgpack.packb(main_message)`` plus the ``{"args": [...]}`` wrapper, with
    the longest realistic workspace/client/callback ids and a ``parent`` field.
    Neither is visible to an encoder that packs the progress dict alone.
    """
    import msgpack

    main_message = {
        "type": "method",
        "from": "a-very-long-workspace-name-123456/client-QSMzKLtda5LtFid725aDid",
        "to": "a-very-long-workspace-name-123456/client-Dbh9hTemWZr5QyvkGFgoGC",
        "method": (
            "services:a-very-long-workspace-name-123456/"
            "client-QSMzKLtda5LtFid725aDid:"
            "model-runner-deployment.get_infer_status.0.resolve"
        ),
        "parent": "a-very-long-workspace-name-123456/client-T8JF5cYNydqz7NmZHZUurk",
    }
    probe = {"x": b"0" * 1000}
    args_framing = len(
        msgpack.packb({"args": [probe], "with_kwargs": True}, use_bin_type=True)
    ) - len(msgpack.packb(probe, use_bin_type=True))
    return len(msgpack.packb(main_message, use_bin_type=True)) + args_framing


def _really_encoded(progress):
    """Pack a progress dict the way hypha_rpc does, INDEPENDENTLY of the code
    under test.

    `hypha_rpc` 0.21.40 packs with msgpack and sends an ndarray as
    ``{_rtype, _rvalue, _rshape, _rdtype}``; the chunk decision is on
    ``len(msgpack.packb(main_message) + msgpack.packb(extra_data))``. This
    reproduces that from the library's own constants and the wire shape the
    app's frontend decodes, so an arm using it does NOT inherit whatever the
    implementation believes about sizes. That inheritance is exactly how a
    207-byte envelope undercount passed a round: every arm derived its budget
    from the same constants it was testing.
    """
    import msgpack

    def wire(o):
        if isinstance(o, np.ndarray):
            return {
                "_rtype": "ndarray",
                "_rvalue": o.tobytes(),
                "_rshape": list(o.shape),
                "_rdtype": str(o.dtype),
            }
        if isinstance(o, dict):
            return {k: wire(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [wire(v) for v in o]
        return o

    return len(msgpack.packb(wire(progress), use_bin_type=True))


@pytest.mark.asyncio
async def test_sixteen_outputs_summing_under_the_limit_still_convert(tmp_path):
    """THE arm the raw comparand could not have.

    Each output costs its ndarray header and key on the wire, so a result whose
    RAW bytes sit under the cut can still ENCODE above it. Sixteen outputs
    summing to 262,144 raw bytes encode past 263,168 — under the old raw rule
    they stayed inline and were then never answered, which is the exact stall
    this conversion exists to prevent.
    """
    e = _Entry(tmp_path)
    job = _job(request_id="sixteen-outputs")
    out = tmp_path / job["job_id"] / "output"
    out.mkdir(parents=True)
    n = 16
    per = (262_144 // 4) // n  # float32 elements per output
    keys = [f"out{i:02d}" for i in range(n)]
    arrays = {k: np.zeros(per, dtype="float32") for k in keys}
    raw = sum(a.nbytes for a in arrays.values())
    assert raw <= 262_144, "the RAW total must sit under the cut, or the arm is trivial"
    # the RAW total is under the cut; the real encoding is what exceeds it,
    # which the independent sweep arm asserts as a property
    for k, a in arrays.items():
        np.save(str(out / f"{k}.npy"), a)
    await _m("_materialize_infer_result", e)(job)
    assert all(isinstance(v, str) for v in job["result"].values()), (
        f"sixteen outputs under the raw cut must still convert, got "
        f"{[type(v).__name__ for v in job['result'].values()][:3]}"
    )


@pytest.mark.asyncio
async def test_no_result_is_kept_inline_that_would_not_be_sent_whole(tmp_path):
    """THE arm that would have caught both wrong comparands.

    It asserts a PROPERTY rather than a number: for every result the code
    decides to keep inline, the progress dict it will hand back must really
    pack to under hypha_rpc's whole-message cut. The size is measured here
    independently of the implementation, so a wrong constant inside the
    implementation cannot make this pass.

    The property is the FULL one: a result kept inline must fit under the cut
    *together with the frame hypha_rpc adds around it*, on a connection whose
    ids are long. Asserting only ``encoded < cut`` is weaker, because it lets
    an envelope undercount hide inside the frame budget -- which is how a
    207-byte undercount survived a round.

    The sweep is dense (8-byte steps) across the boundary region, because the
    shortfall a wrong envelope produces is only tens of bytes wide and a coarse
    sweep steps straight over it.
    """
    cut = 1024 * 256 + 1024  # hypha_rpc 0.21.40's own rule, not ours
    frame = _pessimistic_frame_bytes()
    checked_inline = 0
    checked_converted = 0
    for raw in (200_000, *range(262_300, 263_320, 8)):
        e = _Entry(tmp_path)
        job = _job(request_id=f"sweep-{raw}")
        out = tmp_path / job["job_id"] / "output"
        out.mkdir(parents=True)
        np.save(str(out / "output0.npy"), np.zeros(raw, dtype="uint8"))
        await _m("_materialize_infer_result", e)(job)
        value = job["result"]["output0"]
        if isinstance(value, np.ndarray):
            checked_inline += 1
            real = _really_encoded(_m("_infer_job_progress", e)(job))
            assert real + frame <= cut, (
                f"raw {raw} was kept INLINE but really packs to {real}, which with "
                f"the {frame}-byte frame hypha_rpc adds comes to {real + frame} -- "
                f"over the {cut}-byte cut, so it would never reach the caller"
            )
        else:
            checked_converted += 1
            assert isinstance(value, str), type(value)
    # the sweep must actually exercise BOTH sides, or it proves nothing
    assert checked_inline >= 2, f"only {checked_inline} inline cases"
    assert checked_converted >= 2, f"only {checked_converted} converted cases"


@pytest.mark.asyncio
async def test_the_tutorial_result_really_packs_under_the_cut(tmp_path):
    """The documented example, checked against an independent encoding."""
    cut = 1024 * 256 + 1024
    e = _Entry(tmp_path)
    job = _job(request_id="tutorial-really")
    out = tmp_path / job["job_id"] / "output"
    out.mkdir(parents=True)
    np.save(str(out / "output0.npy"), np.zeros((1, 1, 256, 256), dtype="float32"))
    await _m("_materialize_infer_result", e)(job)
    assert isinstance(job["result"]["output0"], np.ndarray), "must stay inline"
    real = _really_encoded(_m("_infer_job_progress", e)(job))
    assert real < cut, f"the tutorial result packs to {real}, over the {cut} cut"


async def test_the_frame_margin_covers_the_real_frame_without_evicting_the_tutorial(
    tmp_path,
):
    """The margin is bounded from BOTH sides, and both bounds are measured here.

    ``_encoded_progress_size`` packs the progress dict only. The wire also
    carries ``msgpack.packb(main_message)`` and the ``{"args": [...]}`` wrapper
    around the return value, so the margin has to cover those two -- including
    on a connection whose workspace and callback ids are long. But it cannot
    simply be rounded up, because every byte of margin is a byte of inline
    capacity, and the documented tutorial result sits close to the cut.

    This arm derives both bounds from measurement rather than from the constant,
    so moving the constant in EITHER direction reddens it.
    """
    cut = 1024 * 256 + 1024  # hypha_rpc's own rule

    # --- lower bound: the real framing, on a pessimistic connection ---
    real_frame = _pessimistic_frame_bytes()

    assert _ENTRY_CLS._RPC_OUTER_FRAME_MARGIN_BYTES >= real_frame, (
        f"margin {_ENTRY_CLS._RPC_OUTER_FRAME_MARGIN_BYTES} is under the "
        f"{real_frame}-byte frame a long-id connection really adds, so a result "
        "kept inline at the limit would exceed the whole-message cut and stall"
    )

    # --- upper bound: the documented tutorial result must still go inline ---
    e = _Entry(tmp_path)
    job = _job(request_id="margin-window")
    out = tmp_path / job["job_id"] / "output"
    out.mkdir(parents=True)
    np.save(str(out / "output0.npy"), np.zeros((1, 1, 256, 256), dtype="float32"))
    await _m("_materialize_infer_result", e)(job)
    tutorial_encoded = _really_encoded(_m("_infer_job_progress", e)(job))

    assert _ENTRY_CLS._RPC_OUTER_FRAME_MARGIN_BYTES <= cut - tutorial_encoded, (
        f"margin {_ENTRY_CLS._RPC_OUTER_FRAME_MARGIN_BYTES} leaves only "
        f"{cut - _ENTRY_CLS._RPC_OUTER_FRAME_MARGIN_BYTES} bytes for a tutorial "
        f"result that encodes to {tutorial_encoded}, so the documented example "
        "would be converted to a URL -- a behaviour change for every caller "
        "that reads .shape off it"
    )
    assert isinstance(
        job["result"]["output0"], np.ndarray
    ), "and it must actually be inline, not merely fit"


def test_the_served_text_agrees_with_the_shipped_limit():
    """What a CALLER reads must not disagree with what the code does.

    Twice now the served text drifted from the behaviour -- once promising that
    array outputs "always" come back as URLs, once quoting a limit the code had
    moved off. Both were invisible because nothing read the docstrings.

    This pins only the figures served AS THE BOUNDARY ("up to N", "fits in N",
    "limit of N"), not every number in the text: the docstrings also quote
    measured cliff timings and an example expiry, which are observations and
    must not be rewritten when the limit moves.
    """
    import inspect
    import re

    served = [
        _ENTRY_CLS.infer.__doc__ or "",
        _ENTRY_CLS.get_infer_status.__doc__ or "",
    ]
    for p in inspect.signature(_ENTRY_CLS.infer).parameters.values():
        d = getattr(p.default, "description", None)
        if isinstance(d, str):
            served.append(d)
    text = "\n".join(served)
    assert text.strip(), "no served text found -- the arm is measuring nothing"

    limit = _ENTRY_CLS._RPC_WHOLE_MESSAGE_MAX_BYTES
    claims = [
        int(m.group(1).replace(",", ""))
        for m in re.finditer(
            r"(?:up to|under|above|exceeds?|fits in|limit of|over)\s+"
            r"(?:CHUNK_SIZE \+ 1024 = )?([\d][\d,]{4,})\s*bytes",
            text,
        )
    ]
    assert claims, (
        "the served text states no size as the inline/URL boundary, so a caller "
        "cannot tell where it is"
    )
    wrong = sorted({c for c in claims if c != limit})
    assert not wrong, (
        f"served text offers {wrong} as the boundary but the shipped limit is "
        f"{limit}: a caller would size their result against the wrong number"
    )

    direct = {int(n) << 20 for n in re.findall(r"up to\s+(\d+) MB", text)}
    assert direct == {_ENTRY_CLS._DIRECT_RESULT_MAX_BYTES}

    lowered = text.lower()
    for promise in ("always come back as presigned", "always returned as url"):
        assert promise not in lowered, f"served text still promises {promise!r}"
    assert "estimated encoded size" not in lowered, (
        "served text still calls the size an ESTIMATE; it is the result's real "
        "msgpack encoding"
    )


@pytest.mark.asyncio
async def test_a_result_past_the_budget_is_not_packed_at_all(tmp_path):
    """Deciding from raw bytes must not cost a full encode of the result.

    `_wire` copies every array with ``tobytes()`` and ``packb`` copies again,
    both on the event loop. Measured on this code path: 256 MB of output blocks
    for ~563 ms and adds ~704 MB RSS. On a 4 GB replica serving
    ``max_ongoing_requests=10`` that is an OOM risk, and it buys nothing --
    msgpack never shrinks an ndarray, so raw bytes over the budget already
    settle the answer.

    The stub RAISES, so the arm fails if the encoder is reached at all. The
    control below is what makes that meaningful.
    """
    e = _Entry(tmp_path)

    def _must_not_be_called(job):
        raise AssertionError(
            "packed the result even though raw bytes already exceeded the budget"
        )

    e._encoded_progress_size = _must_not_be_called

    budget = (
        _ENTRY_CLS._RPC_WHOLE_MESSAGE_MAX_BYTES
        - _ENTRY_CLS._RPC_OUTER_FRAME_MARGIN_BYTES
    )
    job = _job(request_id="past-budget")
    out = tmp_path / job["job_id"] / "output"
    out.mkdir(parents=True)
    np.save(str(out / "output0.npy"), np.zeros(budget + 1, dtype="uint8"))

    await _m("_materialize_infer_result", e)(job)

    assert isinstance(
        job["result"]["output0"], str
    ), "a result past the budget must come back as a URL"

    # ...and the same stub on a result that asked for URLs outright: the size
    # cannot change that answer either, so it must not be packed.
    e2 = _Entry(tmp_path)
    e2._encoded_progress_size = _must_not_be_called
    job2 = _job(request_id="asked-for-urls", return_download_url=True)
    out2 = tmp_path / job2["job_id"] / "output"
    out2.mkdir(parents=True)
    np.save(str(out2 / "output0.npy"), np.zeros(_SMALL_ELEMS, dtype="float32"))
    await _m("_materialize_infer_result", e2)(job2)
    assert isinstance(job2["result"]["output0"], str)


@pytest.mark.asyncio
async def test_the_raising_stub_really_is_wired(tmp_path):
    """CONTROL for the arm above.

    Without this, a stub that is never reached for some unrelated reason -- a
    renamed attribute, a changed call site, an early return -- would make that
    arm pass while proving nothing. Here the encoder IS needed, because the
    result sits under the budget and `return_download_url` is False, so the
    same stub must blow up.
    """
    e = _Entry(tmp_path)

    def _must_not_be_called(job):
        raise AssertionError("reached the encoder")

    e._encoded_progress_size = _must_not_be_called
    job = _job(request_id="under-budget")
    out = tmp_path / job["job_id"] / "output"
    out.mkdir(parents=True)
    np.save(str(out / "output0.npy"), np.zeros(_SMALL_ELEMS, dtype="float32"))

    with pytest.raises(AssertionError, match="reached the encoder"):
        await _m("_materialize_infer_result", e)(job)
