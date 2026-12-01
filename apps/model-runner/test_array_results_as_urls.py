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

**On the re-sign, and why one of these arms is labelled rather than live.**
A presigned URL dies after an hour. Measured 2026-12-01 against
``public/s3-storage``: ``get_file(file_path=..., use_proxy=True)`` returns
``X-Amz-Expires=3600``, and passing ``ttl`` to it is REJECTED, so the lifetime
is the service's and not ours to shorten. The job record is swept at
``completed_at + _INFER_JOBS_TTL_SEC`` (also 3600), and a URL is minted at or
after completion. So the job always disappears at or before its URL expires, and
a poll CANNOT today see a live job with a dead URL.

``test_a_poll_past_expiry_re_mints_the_urls`` therefore INJECTS the expiry by
ageing the stored mint timestamp. It guards a TTL change -- the moment either
number moves, a missing re-mint becomes a silent 403 for the caller -- and it
does not reproduce a state production can currently reach. That is stated here
rather than implied, because an arm that manufactures an impossible state is
not evidence about today's behaviour.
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
        return f"https://example.invalid/{fp}?sig=mint{self.mints}", fp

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
        return f"https://example.invalid/{file_path}?sig=mint{self.mints}"

    async def _persist_infer_job(self, job):
        self.persisted += 1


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
    assert set(job["_result_url_paths"]) == {"mask", "prob"}
    assert job["_result_urls_minted_at"] is not None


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
async def test_a_poll_past_expiry_re_mints_the_urls(tmp_path):
    """GUARDS A TTL CHANGE — not a state production can reach today.

    The expiry is INJECTED by ageing the stored mint timestamp, because the
    window cannot occur while the job TTL and the URL lifetime are both 3600s
    (see the module docstring). If either number moves, a missing re-mint turns
    into a silent 403 for the caller, which is what this arm exists to catch.
    """
    e = _Entry(tmp_path)
    job = _job()
    _write_outputs(tmp_path, job["job_id"])
    await _m("_materialize_infer_result", e)(job)
    before, uploads_before = dict(job["result"]), e.uploads

    # inject: pretend the URLs were minted a full lifetime ago
    job["_result_urls_minted_at"] = time.time() - e._RESULT_URL_TTL_SEC - 1
    await _m("_resign_result_urls_if_stale", e)(job)

    assert job["result"] != before, "an expired URL set must be replaced"
    assert set(job["result"]) == {"mask", "prob"}, job["result"]
    assert e.uploads == uploads_before, "re-minting must NOT re-upload the array"
    assert job["_result_urls_minted_at"] > time.time() - 10


@pytest.mark.asyncio
async def test_the_margin_re_mints_before_expiry_not_at_it(tmp_path):
    """A URL handed out at the very last second is useless to the caller."""
    e = _Entry(tmp_path)
    job = _job()
    _write_outputs(tmp_path, job["job_id"])
    await _m("_materialize_infer_result", e)(job)
    before = dict(job["result"])
    # inside the margin, but NOT yet expired
    job["_result_urls_minted_at"] = (
        time.time() - e._RESULT_URL_TTL_SEC + e._RESULT_URL_RESIGN_MARGIN_SEC - 5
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
