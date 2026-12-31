"""contribute() and aggregate() send their weights through the multipart path.

``test_weights_upload.py`` pins the helpers. These arms drive the REAL ``contribute``
and ``aggregate`` coroutines against a pool artifact manager that offers multipart
upload, and assert three things for each:

* the runtime is handed a multipart target, not a single-PUT URL;
* the upload is completed with exactly the parts the runtime reported;
* it is completed BEFORE anything is committed, and a runtime that reports no parts
  (one older than the entry, during a rolling update) makes the call fail with
  nothing committed, rather than publishing a record whose weights are not there.

The stubs are the ones the existing contribute and merge arms already use, extended
only by the multipart calls.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List

import pytest


@pytest.fixture(autouse=True)
def _no_wait_after_the_commit(monkeypatch):
    import entry

    monkeypatch.setattr(entry, "SETTLE_S", 0.0)


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytest.importorskip("torch")

import test_merge_quarantine as mq  # noqa: E402
import test_pool_bootstrap_merge_e2e as e2e  # noqa: E402
import weights_upload  # noqa: E402
from test_pool_bootstrap_merge_e2e import fake_training  # noqa: E402,F401

_REPORTED = {
    "upload_id": "u-77",
    "parts": [{"part_number": 1, "etag": '"a"'}, {"part_number": 2, "etag": '"b"'}],
}


class _MultipartAm:
    """The calls a pool artifact manager gets, in order, into ``events``."""

    def __init__(self, events: List[tuple], base: Any) -> None:
        self._events = events
        self._base = base

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    async def put_file_start_multipart(self, **kw: Any) -> Dict[str, Any]:
        self._events.append(("start", kw))
        return {
            "upload_id": "u-77",
            "parts": [
                {"part_number": i, "url": f"https://s3.invalid/p/{i}"}
                for i in range(1, kw["part_count"] + 1)
            ],
        }

    async def put_file_complete_multipart(self, **kw: Any) -> Dict[str, Any]:
        self._events.append(("complete", kw))
        return {"success": True}


# === contribute ============================================================


class _ContribRuntime(e2e._Runtime):
    def __init__(self, report: bool) -> None:
        self.report = report
        self.targets: List[Any] = []

    async def prepare_contribution(
        self, session_id, weights_put_url, model_type="cpsam"
    ):
        self.targets.append(weights_put_url)
        out = await super().prepare_contribution(
            session_id, weights_put_url, model_type
        )
        if self.report:
            out["weights_upload"] = dict(_REPORTED)
        return out


class _ContribStub(e2e._Stub):
    def __init__(self, report: bool) -> None:
        super().__init__()
        self.events: List[tuple] = []
        self.rt = _ContribRuntime(report)

    def _runtime_for(self, model_type: str) -> object:
        return self.rt

    async def _pool_service(self, pool_token: str):
        am, client = await super()._pool_service(pool_token)
        return _MultipartAm(self.events, am), client

    async def _commit_with_retry(
        self, am: Any, pool_artifact_id: str, ours: Any = None
    ) -> None:
        self.events.append(("commit", pool_artifact_id))
        await super()._commit_with_retry(am, pool_artifact_id, ours=ours)


@pytest.mark.asyncio
async def test_contribute_sends_its_weights_in_parts_and_completes_before_committing(
    fake_training,
):
    stub = _ContribStub(report=True)
    await e2e._deposit(stub)

    (target,) = stub.rt.targets
    assert weights_upload.is_multipart(target), target
    names = [e[0] for e in stub.events]
    assert names[0] == "start"
    assert stub.events[0][1]["file_path"].endswith("weights.pt")
    assert stub.events[0][1]["artifact_id"] == "bioimage-io/cpsam-e2e-pool"
    assert "complete" in names and "commit" in names
    assert names.index("complete") < names.index("commit")
    (done,) = [kw for n, kw in stub.events if n == "complete"]
    assert done == {
        "upload_id": "u-77",
        "parts": _REPORTED["parts"],
        "artifact_id": "bioimage-io/cpsam-e2e-pool",
    }
    # The weights themselves no longer go through the entry's single PUT.
    assert e2e._WEIGHTS_URL not in [u for u, _ in stub.puts]


@pytest.mark.asyncio
async def test_contribute_fails_and_commits_nothing_when_the_runtime_reports_no_parts(
    fake_training,
):
    stub = _ContribStub(report=False)
    with pytest.raises(RuntimeError, match="was not completed"):
        await e2e._deposit(stub)
    assert [e[0] for e in stub.events] == ["start"]
    assert stub.commits == []


# === aggregate =============================================================


@pytest.fixture
def coordinator(monkeypatch):
    """The merge arms below are driven as the pool's coordinator, as in
    ``test_merge_quarantine.py``; who may merge is not what this file is about."""
    import entry
    import pool_authority

    monkeypatch.setattr(
        entry, "_POOL_COORDINATORS", pool_authority.parse_env(mq.COORDINATOR)
    )


class _SoupRuntime(mq._Runtime):
    def __init__(self, report: bool) -> None:
        super().__init__(0.90)
        self.report = report
        self.targets: List[Any] = []

    async def materialize_soup(self, specs, url, base_commitment=None):
        self.targets.append(url)
        out = await super().materialize_soup(specs, url, base_commitment)
        if self.report:
            out["weights_upload"] = dict(_REPORTED)
        return out


class _Merging(mq._Merging):
    def __init__(self, report: bool) -> None:
        super().__init__(
            mq._index([mq._contrib("c-good", mq.SHA_GOOD)]), _SoupRuntime(report)
        )
        self.events: List[tuple] = []

    async def _pool_service(self, pool_token: str):
        am, client = await super()._pool_service(pool_token)
        return _MultipartAm(self.events, am), client

    async def _commit_with_retry(self, am, pool_artifact_id: str) -> None:
        self.events.append(("commit", pool_artifact_id))
        await super()._commit_with_retry(am, pool_artifact_id)


@pytest.mark.asyncio
async def test_aggregate_sends_the_soup_in_parts_and_completes_before_committing(
    coordinator,
):
    stub = _Merging(report=True)
    result = await mq._merge(stub)

    assert result["published_version"] == "v2"
    (target,) = stub._runtime.targets
    assert weights_upload.is_multipart(target), target
    names = [e[0] for e in stub.events]
    assert names[0] == "start"
    assert stub.events[0][1]["file_path"].endswith("weights.pt")
    assert names.index("complete") < names.index("commit")
    (done,) = [kw for n, kw in stub.events if n == "complete"]
    assert done == {
        "upload_id": "u-77",
        "parts": _REPORTED["parts"],
        "artifact_id": mq.POOL_ID,
    }


@pytest.mark.asyncio
async def test_aggregate_publishes_nothing_when_the_runtime_reports_no_parts(
    coordinator,
):
    stub = _Merging(report=False)
    with pytest.raises(RuntimeError, match="was not completed"):
        await mq._merge(stub)
    assert "commit" not in [e[0] for e in stub.events]
    assert stub.commits == 0
