"""A replica that is killed while it downloads the source does not block the next one.

It cannot release its claim then. The next replica had to wait until the claim was 15
minutes old, and the application was away for that time.
"""

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from bioengine._app import replica_init

ROOT = Path(__file__).parents[2]
LOG = logging.getLogger("replica")

# A replica that takes some time for one step, "list" or "download", and notes it.
REPLICA = """
import logging, os, sys, time
from pathlib import Path
from bioengine._app import replica_init
app, step, seconds = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
def work(name):
    if name == step:
        note = lambda what: os.write(notes, f"{what} {os.getpid()}\\n".encode())
        notes = os.open(app / "notes", os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        note("start"); time.sleep(seconds); note("end")
def list_files(*_args):
    work("list")
    return {"entry.py": "1"}
def download(files_url, relpath, version, token, dest, logger):
    work("download")
    dest.write_text("new")
replica_init._list_source_files = list_files
replica_init._download_file = download
replica_init._CLAIM_POLL_S = 0.05
replica_init._CLAIM_WAIT_S = 20
replica_init._ensure_source(app, "1", logging.getLogger("replica"))
"""


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOENGINE_ARTIFACT_ID", "ws/app")
    monkeypatch.setenv("BIOENGINE_ARTIFACT_FILES_URL", "https://example.invalid")
    monkeypatch.delenv("BIOENGINE_LOCAL_ARTIFACT_PATH", raising=False)
    monkeypatch.setattr(replica_init, "_CLAIM_POLL_S", 0.05)
    monkeypatch.setattr(replica_init, "_CLAIM_WAIT_S", 10)
    monkeypatch.setattr(replica_init, "_list_source_files", _list_files)
    monkeypatch.setattr(replica_init, "_download_file", _download)
    return tmp_path


def _list_files(*_args):
    return {"entry.py": "1"}


def _download(files_url, relpath, version, token, dest, logger):
    dest.write_text("new")


def _no_hypha(*_args):
    raise OSError("Hypha cannot be reached")


def _earlier_start(app):
    """The folder of an application that has run here before."""
    (app / ".version").write_text("ws/app@1")
    (app / "source").mkdir()
    (app / "source" / "entry.py").write_text("old")


def _replica(app, seconds, step="download"):
    return subprocess.Popen(
        [sys.executable, "-c", REPLICA, str(app), step, str(seconds)],
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    )


def _notes(app):
    path = app / "notes"
    return path.read_text().splitlines() if path.exists() else []


def _until(condition):
    end = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < end, "it did not happen"
        time.sleep(0.01)


def _killed_holder(app, step="download"):
    holder = _replica(app, 60, step)
    _until(lambda: _notes(app))
    holder.send_signal(signal.SIGKILL)
    return holder


def _claim_of(app, **changes):
    """A claim that somebody else holds."""
    owner = {
        "token": "t",
        "machine": "another one",
        "host": "node-2",
        "pid": 1,
        "started": "1",
        "beat": 1,
        **changes,
    }
    claim = app / ".claim"
    claim.mkdir(exist_ok=True)
    (claim / "new").write_text(json.dumps(owner))
    os.replace(claim / "new", claim / "owner.json")


def _left_over(app):
    return [path.name for path in app.glob(".claim*")]


def test_the_next_replica_goes_on_within_seconds(app, caplog):
    # The killed one may have left the folder half done, so the next one must not take
    # it as it is.
    _earlier_start(app)
    holder = _killed_holder(app)
    started = time.monotonic()
    replica_init._ensure_source(app, "1", LOG)
    assert time.monotonic() - started < 5
    assert (app / "source" / "entry.py").read_text() == "new"
    assert "that process has ended" in caplog.text
    assert _left_over(app) == []
    holder.wait()


def test_without_hypha_it_starts_from_what_is_on_the_disk(app, monkeypatch):
    """The killed one has only asked Hypha for the list, so nothing has changed."""
    _earlier_start(app)
    holder = _killed_holder(app, "list")
    monkeypatch.setattr(replica_init, "_list_source_files", _no_hypha)
    started = time.monotonic()
    replica_init._ensure_source(app, "1", LOG)
    assert time.monotonic() - started < 5
    assert (app / "source" / "entry.py").read_text() == "old"
    holder.wait()


def test_a_list_that_fails_leaves_the_application_as_it_is(app, monkeypatch):
    _earlier_start(app)
    monkeypatch.setattr(replica_init, "_list_source_files", _no_hypha)
    with pytest.raises(OSError, match="cannot be reached"):
        replica_init._ensure_source(app, "1", LOG)
    assert (app / ".version").read_text() == "ws/app@1"
    assert _left_over(app) == []
    # The one that has waited for it takes the application from the disk.
    claim, _ = replica_init._acquire_claim(app, LOG)
    threading.Timer(0.3, claim.release).start()
    assert replica_init._ensure_source(app, "1", LOG) == app / "source"


def test_of_several_waiting_replicas_one_takes_over_at_a_time(app):
    holder = _replica(app, 60)
    _until(lambda: _notes(app))
    waiting = [_replica(app, 0.2) for _ in range(6)]
    time.sleep(1.5)  # they look for the claim by now
    holder.kill()
    assert [replica.wait(timeout=30) for replica in waiting] == [0] * 6
    notes = [line.split() for line in _notes(app)][1:]
    assert len(notes) == 2  # the others use what the first one has downloaded
    assert notes[0][1] == notes[1][1]
    assert _left_over(app) == []
    holder.wait()


def test_a_slow_download_is_not_disturbed(app, monkeypatch):
    monkeypatch.setattr(replica_init, "_CLAIM_BEAT_S", 0.05)
    monkeypatch.setattr(replica_init, "_CLAIM_SILENT_S", 0.5)
    monkeypatch.setattr(replica_init, "_machine", lambda: "")  # only the signs count
    holder, waited = replica_init._acquire_claim(app, LOG)
    assert not waited
    threading.Timer(2, holder.release).start()
    started = time.monotonic()
    claim, waited = replica_init._acquire_claim(app, LOG)
    assert waited and time.monotonic() - started >= 1.9
    claim.release()
    assert not holder._thread.is_alive() and not claim._thread.is_alive()


def test_a_holder_on_another_machine_is_dead_when_it_is_silent(app, monkeypatch):
    monkeypatch.setattr(replica_init, "_CLAIM_SILENT_S", 1)
    _claim_of(app)
    # The clocks of the machines differ, so only new signs count and not their time.
    os.utime(app / ".claim", (0, 0))
    threading.Timer(0.5, _claim_of, [app], {"beat": 2}).start()
    started = time.monotonic()
    claim, _ = replica_init._acquire_claim(app, LOG)
    assert 1.4 < time.monotonic() - started < 4
    claim.release()
    assert _left_over(app) == []


def test_a_process_is_the_same_one_only_with_the_same_start(monkeypatch):
    me = {"machine": replica_init._machine(), "pid": os.getpid()}
    started = replica_init._process_started(os.getpid())
    assert me["machine"] and started
    assert replica_init._why_abandoned({**me, "started": started}, 0) is None
    assert "ended" in replica_init._why_abandoned({**me, "started": "1"}, 0)
    elsewhere = {**me, "machine": "another one", "started": "1"}
    assert replica_init._why_abandoned(elsewhere, 0) is None
    monkeypatch.setattr(replica_init, "_machine", lambda: "")  # not known
    assert replica_init._why_abandoned({**elsewhere, "machine": ""}, 0) is None


def test_a_process_that_cannot_be_read_is_not_taken_for_dead(monkeypatch):
    def refuse(*_args):
        raise PermissionError

    monkeypatch.setattr(os, "kill", refuse)
    monkeypatch.setattr(Path, "read_text", refuse)
    assert replica_init._process_started(1) == ""
    owner = {"machine": "here", "pid": 1, "started": "5"}
    monkeypatch.setattr(replica_init, "_machine", lambda: "here")
    assert replica_init._why_abandoned(owner, 0) is None


def test_a_holder_that_wakes_up_leaves_the_claim_of_the_next_one_alone(
    app, monkeypatch
):
    monkeypatch.setattr(replica_init, "_CLAIM_BEAT_S", 0.05)
    sleeper, _ = replica_init._acquire_claim(app, LOG)
    assert replica_init._break_claim(app, app / ".claim", sleeper._owner["token"])
    _claim_of(app)
    time.sleep(0.3)  # it still gives signs of life
    assert replica_init._owner_of(app / ".claim")["token"] == "t"
    sleeper.release()
    assert replica_init._owner_of(app / ".claim")["token"] == "t"


def test_only_one_removes_a_claim_and_only_that_one(app):
    _claim_of(app)
    claim = app / ".claim"
    assert not replica_init._break_claim(app, claim, "of an earlier holder")
    breaker = app / ".claim-breaker-t"
    breaker.mkdir()  # another replica is at it
    assert not replica_init._break_claim(app, claim, "t")
    assert claim.exists() and breaker.exists()
    os.utime(breaker, (0, 0))  # or was, and was killed
    assert not replica_init._break_claim(app, claim, "t")
    assert replica_init._break_claim(app, claim, "t")
    assert _left_over(app) == []


@pytest.mark.parametrize(
    "owner, text", [(True, "process 1 on node-2"), (False, "in about 600s")]
)
def test_a_waiting_replica_says_so(app, monkeypatch, caplog, owner, text):
    monkeypatch.setattr(replica_init, "_CLAIM_WAIT_S", 0.5)
    if owner:
        _claim_of(app)
    else:
        (app / ".claim").mkdir()  # of an older worker
        os.utime(app / ".claim", (time.time() - 300,) * 2)
    with pytest.raises(RuntimeError, match="timed out"):
        replica_init._acquire_claim(app, LOG)
    said = [r.getMessage() for r in caplog.records if "has waited" in r.getMessage()]
    assert len(said) == 1 and text in said[0]


def test_it_says_so_again_after_a_while(app, monkeypatch, caplog):
    monkeypatch.setattr(replica_init, "_CLAIM_WAIT_S", 0.7)
    monkeypatch.setattr(replica_init, "_CLAIM_LOG_S", 0.3)
    _claim_of(app)
    with pytest.raises(RuntimeError, match="timed out"):
        replica_init._acquire_claim(app, LOG)
    assert 2 <= caplog.text.count("has waited") <= 4
