"""A completed array-output inference was unreadable through the poll loop.

``get_infer_status`` returned the raw ndarrays, and neither transport can carry
them: the HTTP route answers
``500 TypeError: Object of type bytes is not JSON serializable`` and the RPC
route stalls on the payload size. So an agent following the documented
submit-and-poll contract could not read its own result by either route.

The outputs are now materialised as presigned download URLs on BOTH paths.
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


def _write_outputs(tmp_path, request_id, keys=("mask", "prob")):
    out = tmp_path / request_id / "output"
    out.mkdir(parents=True)
    for i, k in enumerate(keys):
        np.save(str(out / f"{k}.npy"), np.arange(4, dtype="float32").reshape(2, 2) + i)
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
