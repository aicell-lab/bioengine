"""``start_push_export``: push a built package without one long RPC call.

Measured on the production service: ``push_export`` of a 1.13 GB Cellpose-SAM
package returned in 524.7 s to a Python client, and the proxy logged the same
success for a browser caller whose ``await`` never resolved. A call that lasts
~9 min is the fragile part, whatever drops its reply, so the push now has a
start-and-poll form: ``start_push_export`` returns at once and
``get_export_status`` reports ``push_status`` / ``push_pushed`` / ``push_error``.

These arms drive the real methods off the Serve-wrapped class with a stand-in
replica whose ``_put_file`` records what was streamed, so no network is used.
"""

from __future__ import annotations

import asyncio
import pathlib
import time

import pytest

import training

CREATOR = "github|111000"
STRANGER = "github|000111"


def ctx(uid):
    return {"user": {"id": uid, "is_anonymous": False}}


MINE = ctx(CREATOR)
THEIRS = ctx(STRANGER)


@pytest.fixture(autouse=True)
def _sandbox_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))


def _method(name, instance):
    import entry

    return getattr(entry.EntryApp.func_or_class, name).__get__(instance)


class _Replica:
    """Records each streamed file; ``fail_on`` makes that file's PUT fail and
    ``gate`` (an asyncio.Event) holds every PUT until it is set."""

    def __init__(self, fail_on=None, gate=None):
        self._export_tasks = {}
        self.streamed = []
        self.fail_on = fail_on
        self.gate = gate

    async def _put_file(self, url, path, timeout=None):
        if self.gate is not None:
            await self.gate.wait()
        name = pathlib.Path(path).name
        if name == self.fail_on:
            raise OSError(f"PUT of {name} failed")
        self.streamed.append(name)

        class _R:
            status_code = 200

            def raise_for_status(self):
                return None

        return _R()


def _plant(tmp_path, names=("a.pt", "b.pt")):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    for n in names:
        (pkg / n).write_bytes(b"x")
    training.write_export(
        "e-mine",
        status="READY",
        files=[{"name": n, "size": 1} for n in names],
        _owner=CREATOR,
        _owner_anonymous=False,
        _package_dir=str(pkg),
    )
    return {n: f"https://draft.example/{n}" for n in names}


async def _status(rep):
    return await _method("get_export_status", rep)("e-mine", context=MINE)


async def _until_settled(rep, limit=5.0):
    t0 = time.time()
    while time.time() - t0 < limit:
        st = await _status(rep)
        if st.get("push_status") in ("DONE", "FAILED"):
            return st
        await asyncio.sleep(0.01)
    raise AssertionError("the push never settled")


async def test_start_returns_BEFORE_the_push_finishes_and_the_status_reports_it(
    tmp_path,
):
    files = _plant(tmp_path)
    gate = asyncio.Event()
    rep = _Replica(gate=gate)
    # Bounded: a start that waited for the upload would hang on the gate below,
    # so it must fail here as a timeout rather than hang the suite.
    out = await asyncio.wait_for(
        _method("start_push_export", rep)("e-mine", files, context=MINE), timeout=2
    )
    assert out == {"export_id": "e-mine", "push_status": "PUSHING", "push_n_files": 2}
    # Nothing has been streamed yet: the call did not wait for the upload.
    assert rep.streamed == []
    st = await _status(rep)
    assert st["push_status"] == "PUSHING" and st["push_pushed"] == []
    gate.set()
    st = await _until_settled(rep)
    assert st["push_status"] == "DONE", st
    assert st["push_pushed"] == ["a.pt", "b.pt"] and st["push_n_files"] == 2
    assert rep.streamed == ["a.pt", "b.pt"]
    assert st["push_error"] is None


async def test_a_failed_PUT_reads_as_FAILED_with_the_error(tmp_path):
    files = _plant(tmp_path)
    rep = _Replica(fail_on="b.pt")
    await _method("start_push_export", rep)("e-mine", files, context=MINE)
    st = await _until_settled(rep)
    assert st["push_status"] == "FAILED"
    assert st["push_pushed"] == ["a.pt"], "the file that landed is not reported"
    assert "PUT of b.pt failed" in st["push_error"]


async def test_a_STRANGER_is_refused_before_anything_is_written_or_streamed(tmp_path):
    files = _plant(tmp_path)
    rep = _Replica()
    with pytest.raises(training.NotTheOwner):
        await _method("start_push_export", rep)("e-mine", files, context=THEIRS)
    await asyncio.sleep(0.05)
    assert rep.streamed == []
    assert "push_status" not in training.read_export("e-mine")


async def test_an_unannounced_name_fails_the_CALL_and_starts_nothing(tmp_path):
    files = _plant(tmp_path)
    files["../other/best.pt"] = "https://attacker.example/x"
    rep = _Replica()
    with pytest.raises(training.InvalidPackageMember):
        await _method("start_push_export", rep)("e-mine", files, context=MINE)
    await asyncio.sleep(0.05)
    assert rep.streamed == []
    assert "push_status" not in training.read_export("e-mine")


async def test_a_second_start_while_one_is_PUSHING_is_refused(tmp_path):
    files = _plant(tmp_path)
    gate = asyncio.Event()
    rep = _Replica(gate=gate)
    await _method("start_push_export", rep)("e-mine", files, context=MINE)
    with pytest.raises(RuntimeError, match="already running"):
        await _method("start_push_export", rep)("e-mine", files, context=MINE)
    gate.set()
    assert (await _until_settled(rep))["push_status"] == "DONE"
    # Once settled, a new push may start.
    await _method("start_push_export", rep)("e-mine", files, context=MINE)
    assert (await _until_settled(rep))["push_status"] == "DONE"


def test_a_push_whose_replica_died_reads_as_FAILED_after_the_stale_limit(tmp_path):
    _plant(tmp_path)
    training.write_export(
        "e-mine",
        push_status="PUSHING",
        push_updated_at=time.time() - training.STATUS_STALE_SECONDS - 5,
    )
    rec = training.get_export("e-mine")
    assert rec["push_status"] == "FAILED"
    assert "interrupted" in rec["push_error"]
    # A fresh heartbeat keeps it PUSHING: the control for the sweep above.
    training.write_export("e-mine", push_updated_at=time.time())
    assert training.get_export("e-mine")["push_status"] == "PUSHING"


async def test_the_blocking_push_export_still_works_unchanged(tmp_path):
    files = _plant(tmp_path)
    rep = _Replica()
    out = await _method("push_export", rep)("e-mine", files, context=MINE)
    assert out == {"pushed": ["a.pt", "b.pt"], "n_files": 2}
    assert "push_status" not in training.read_export("e-mine")
