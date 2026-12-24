"""Every export of a run has files of its own.

All exports of a run used to build in one folder. Seen on a production instance: a
second export of a run could not empty the folder the first was building in, and the
first then lost its test image and failed as well. The metadata lay in that folder
too, and a push of the first export would have sent the files of the second.

These drive the published methods with the real runtimes. Only the packaging process
is a stand-in, which does with the folder what the real ones do.
"""

from __future__ import annotations

import ast
import asyncio
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import training

OWNER = {"user": {"id": "github|1001", "is_anonymous": False}}
OTHER = {"user": {"id": "github|2002", "is_anonymous": False}}
HOUR = 3600
HERE = Path(__file__).parent


def _class(module):
    import importlib

    mod = importlib.import_module(module)
    name = {"entry": "EntryApp", "runtime": "RuntimeApp"}.get(module, "CellposeRuntime")
    return getattr(mod, name).func_or_class


class Packaging:
    """Stands in for the export process: empties ``package``, takes its time, and
    fails when its files are gone, as the real check of the package does."""

    def __init__(self):
        self.builds = []
        self.meet = None  # a barrier: every build waits here with half a package
        self.hold = None  # an event: every build waits for it

    def __call__(self, session_id, export_dir):
        out = Path(export_dir)
        name = json.loads((out / "request.json").read_text())["name"]
        self.builds.append(name)
        package = out / "package"
        if package.exists():
            shutil.rmtree(package)
        package.mkdir()
        (package / "input_sample.npy").write_text("image")
        if self.meet:
            self.meet.wait(10)
        if self.hold:
            self.hold.wait(10)
        if name == "bad" or not (package / "input_sample.npy").exists():
            return SimpleNamespace(returncode=1, stderr="the check failed", stdout="")
        name = json.loads((out / "request.json").read_text())["name"]
        (package / "rdf.yaml").write_text(f"name: {name}")
        (out / "p.zip").write_text(f"zip of {name}")
        files = [{"name": f.name, "size": 1} for f in sorted(package.iterdir())]
        result = {
            "package_dir": str(package),
            "zip": str(out / "p.zip"),
            "zip_size": 1,
            "files": files,
        }
        (out / "export_result.json").write_text(json.dumps(result))
        return SimpleNamespace(returncode=0, stderr="", stdout="")


@pytest.fixture(params=["microsam", "cellpose"])
def app(request, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(training, "require_caller_may_mutate", lambda *a: None)
    cls = _class("entry")
    inst = cls.__new__(cls)
    inst._export_tasks = {}
    inst._enabled_backends = {"microsam", "cellpose"}
    packaging = Packaging()
    runtimes = {}
    for name, module in (("microsam", "runtime"), ("cellpose", "runtime_cellpose")):
        runtime = _class(module)
        runtimes[name] = runtime.__new__(runtime)
        runtimes[name]._run_export_subprocess = packaging
    inst.runtime, inst.cellpose_runtime = runtimes["microsam"], runtimes["cellpose"]
    inst.packaging, inst.staged, inst.sent = packaging, [], {}

    async def _available(served=None):
        return None

    class _S3:
        async def put_file(self, file_path, ttl):
            return "put://" + file_path

    async def _put(url, path, timeout=None):
        text = await asyncio.to_thread(Path(path).read_text)
        inst.staged.append(text) if url.startswith("put://") else None
        inst.sent[url] = text
        return SimpleNamespace(raise_for_status=lambda: None)

    async def _link(path):
        return "get://" + path

    inst._check_runtime_available = _available
    inst._session_checkpoint = lambda sid: "/ckpt"
    inst._s3, inst._put_file, inst._get_download_url = _S3(), _put, _link

    def _run():
        sid = training.new_session_id()
        kind = "cpsam" if request.param == "cellpose" else "vit_t_lm"
        training.write_status(
            sid, status="COMPLETED", backend=request.param, model_type=kind
        )
        training.write_training_params(sid, {"model_type": kind})
        return sid

    async def _export(name="one", sid=None, context=OWNER, **more):
        given = {"description": "", "authors": None, "license": "x", **more}
        out = await inst.export_model(
            session_id=sid or inst.sid,
            name=name,
            provenance=None,
            context=context,
            **given,
        )
        return out["export_id"]

    async def _done(*ids):
        await asyncio.gather(*(inst._export_tasks[i] for i in ids))
        return [training.read_export(i) for i in ids]

    async def _push(export_id, names=("rdf.yaml",)):
        await inst.push_export(
            export_id=export_id, files={n: f"to://{n}" for n in names}, context=OWNER
        )
        return inst.sent["to://rdf.yaml"]

    inst.new_run, inst.export, inst.done, inst.push = _run, _export, _done, _push
    inst.sid = _run()
    return inst


def folder(app, export_id, sid=None):
    return training.export_dir(sid or app.sid, export_id)


def age(export_id, hours, **fields):
    rec = {**training.read_export(export_id), **fields}
    rec["updated_at"] = time.time() - hours * HOUR
    (training.exports_root() / f"{export_id}.json").write_text(json.dumps(rec))


def plant(app, export_id, hours, status="READY", sid=None):
    d = folder(app, export_id, sid)
    (d / "package").mkdir(parents=True)
    (d / "package" / "rdf.yaml").write_text(f"name: {export_id}")
    training.write_export(
        export_id,
        status=status,
        _owner="github|1001",
        _package_dir=str(d / "package"),
        files=["rdf.yaml"],
    )
    age(export_id, hours)
    return d


# ── two exports of one run ───────────────────────────────────────────────────


async def test_TWO_EXPORTS_AT_ONCE_are_both_READY_with_their_own_metadata(app):
    app.packaging.meet = threading.Barrier(2)
    one, two = await app.export("one"), await app.export("two")
    first, second = await app.done(one, two)
    assert (first["status"], second["status"]) == ("READY", "READY"), (first, second)
    assert await app.push(one) == "name: one"
    assert await app.push(two) == "name: two"
    assert sorted(app.staged) == ["zip of one", "zip of two"]


async def test_a_push_of_the_FIRST_after_the_second_sends_the_first(app):
    one = await app.export("one")
    await app.done(one)
    await app.done(await app.export("two"))
    assert await app.push(one) == "name: one"


async def test_the_SAME_request_while_it_builds_is_ONE_build(app):
    app.packaging.hold = threading.Event()
    ids = await asyncio.gather(app.export("one"), app.export("one"))
    await asyncio.sleep(0.05)
    ids.append(await app.export("one"))
    app.packaging.hold.set()
    assert len(set(ids)) == 1
    (rec,) = await app.done(ids[0])
    assert rec["status"] == "READY" and app.packaging.builds == ["one"]


@pytest.mark.parametrize("differ", ["caller", "run", "name", "authors", "no identity"])
async def test_ANOTHER_request_is_a_build_of_its_own(app, differ):
    app.packaging.hold = threading.Event()
    second = {
        "caller": {"context": OTHER},
        "run": {"sid": app.new_run()},
        "name": {"name": "two"},
        "authors": {"authors": [{"name": "A"}]},
        "no identity": {"context": None},
    }[differ]
    first = {"context": None} if differ == "no identity" else {}
    ids = [await app.export(**first), await app.export(**second)]
    app.packaging.hold.set()
    assert ids[0] != ids[1]
    assert [r["status"] for r in await app.done(*ids)] == ["READY", "READY"]


async def test_the_same_request_AFTER_the_build_ended_builds_again(app):
    one = await app.export("one")
    await app.done(one)
    two = await app.export("one")
    await app.done(two)
    assert one != two and app.packaging.builds == ["one", "one"]


# ── what is removed, and what never is ───────────────────────────────────────


async def test_the_ZIP_goes_once_it_is_staged_and_the_package_stays(app):
    one = await app.export("one")
    await app.done(one)
    left = sorted(p.name for p in folder(app, one).iterdir())
    assert left == ["export_result.json", "package", "request.json"]


async def test_a_FAILED_export_leaves_no_files_and_keeps_its_reason(app):
    bad = await app.export("bad")
    (rec,) = await app.done(bad)
    assert rec["status"] == "FAILED" and "the check failed" in rec["error"]
    assert not folder(app, bad).exists()


async def test_the_RULE(app):
    other = app.new_run()
    gone = [
        plant(app, "old1", 9),
        plant(app, "old2", 8),
        plant(app, "dead", 7, "BUILDING"),
    ]
    stay = [plant(app, "recent", 5), plant(app, "only", 900, sid=other)]
    new = await app.export("one")
    await app.done(new)
    assert [d.exists() for d in gone] == [False] * 3
    assert all(d.exists() for d in stay) and folder(app, new).exists()


async def test_the_clean_up_spares_an_export_that_is_BUILDING(app, monkeypatch):
    app.packaging.hold = threading.Event()
    slow = await app.export("slow")
    async with asyncio.timeout(5):
        while not (folder(app, slow) / "package").exists():
            await asyncio.sleep(0.01)
    plant(app, "newest", 1)
    # No age protects it: its being built does.
    monkeypatch.setattr(training, "EXPORT_KEEP_SECONDS", -1)
    assert await asyncio.to_thread(training.remove_old_export_dirs) == []
    monkeypatch.setattr(training, "EXPORT_KEEP_SECONDS", 6 * HOUR)
    app.packaging.hold.set()
    (rec,) = await app.done(slow)
    assert rec["status"] == "READY"


async def test_the_clean_up_spares_an_export_that_is_being_PUSHED(app):
    old = plant(app, "old", 9)
    plant(app, "new", 1)
    halfway, on = asyncio.Event(), asyncio.Event()
    real = app._put_file

    async def _slow(url, path, timeout=None):
        halfway.set()
        await on.wait()
        return await real(url, path)

    app._put_file = _slow
    push = asyncio.create_task(app.push("old"))
    await halfway.wait()
    assert await asyncio.to_thread(training.remove_old_export_dirs) == []
    on.set()
    assert await push == "name: old"
    # and it goes once the push is over
    assert await asyncio.to_thread(training.remove_old_export_dirs) == ["old"]
    assert not old.exists()


async def test_a_push_of_a_REMOVED_package_says_what_to_do(app):
    plant(app, "old", 9)
    plant(app, "new", 1)
    training.remove_old_export_dirs()
    with pytest.raises(RuntimeError, match="is gone.*Call export_model again"):
        await app.push("old")
    assert app.sent == {}


async def test_a_folder_WITHOUT_a_record_goes_when_it_is_old(app):
    new, old = folder(app, "unknown1"), folder(app, "unknown2")
    new.mkdir(parents=True)
    old.mkdir()
    os.utime(old, (1.0, 1.0))
    assert training.remove_old_export_dirs() == ["unknown2"]
    assert new.exists()


async def test_an_INTERRUPTED_removal_is_finished_later_and_never_pushed(app):
    old = plant(app, "old", 9)
    plant(app, "new", 1)
    (old / ".removing").touch()  # the process that was removing it died here
    os.utime(old / ".removing", (1.0, 1.0))
    with pytest.raises(RuntimeError, match="is gone"):
        await app.push("old")
    assert training.remove_old_export_dirs() == ["old"] and not old.exists()


async def test_files_that_could_NOT_be_removed_are_not_pushed(app, monkeypatch):
    old = plant(app, "old", 9)
    plant(app, "new", 1)
    monkeypatch.setattr(training.shutil, "rmtree", lambda *a, **k: None)
    assert training.remove_old_export_dirs() == []
    assert (old / "package").exists()
    with pytest.raises(RuntimeError, match="is gone"):
        await app.push("old")


# ── two entry processes, as during a redeploy ────────────────────────────────


def clean_up_elsewhere():
    """The clean-up in a process of its own, which shares nothing but the disk."""
    code = "import training; print(training.remove_old_export_dirs())"
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    return ast.literal_eval(out.stdout.strip().splitlines()[-1])


async def test_ANOTHER_PROCESS_spares_an_export_that_is_being_pushed(app):
    plant(app, "old", 9)
    (folder(app, "old") / "package" / "weights").write_text("w")
    age("old", 9, files=["rdf.yaml", "weights"])
    plant(app, "new", 1)
    real, removed = app._put_file, []

    async def _put(url, path, timeout=None):
        sent = await real(url, path)
        removed.append(clean_up_elsewhere())
        return sent

    app._put_file = _put
    await app.push("old", ("rdf.yaml", "weights"))
    assert removed == [[], []] and app.sent["to://weights"] == "w"
    assert clean_up_elsewhere() == ["old"]


def push_at_the_second_look(monkeypatch):
    """A push leaves its mark after a removal's first look and before its second."""
    looks, real = [], training._is_marked

    def _look(d, mark):
        if mark == training._PUSHING:
            looks.append(d.name)
            if len(looks) == 2:
                (d / ".pushing-x").touch()
        return real(d, mark)

    monkeypatch.setattr(training, "_is_marked", _look)


async def test_a_push_that_starts_WHILE_the_folder_is_being_claimed(app, monkeypatch):
    old = plant(app, "old", 9)
    plant(app, "new", 1)
    push_at_the_second_look(monkeypatch)
    assert training.remove_old_export_dirs() == []
    assert (old / "package" / "rdf.yaml").exists()
    assert not (old / ".removing").exists(), "a later push must find it"


async def test_the_mark_of_ANOTHER_removal_is_never_lifted(app, monkeypatch):
    """Files may be missing already, so no later push may take the folder for whole."""
    old = plant(app, "old", 9)
    plant(app, "new", 1)
    (old / ".removing").touch()
    os.utime(old / ".removing", (1.0, 1.0))
    push_at_the_second_look(monkeypatch)
    assert training.remove_old_export_dirs() == []
    assert (old / ".removing").exists()


async def test_only_ONE_removal_works_on_a_folder(app):
    old = plant(app, "old", 9)
    plant(app, "new", 1)
    (old / ".removing").touch()
    assert training.remove_old_export_dirs() == []
    assert (old / "package" / "rdf.yaml").exists() and (old / ".removing").exists()


async def test_a_mark_LIFTED_just_after_it_was_met_is_not_taken_over(app, monkeypatch):
    """The other removal met a push and gave up. Going on here would delete files with
    no mark on disk, so the next push would be let in and lose them."""
    old = plant(app, "old", 9)
    plant(app, "new", 1)
    (old / ".removing").touch()
    real, met = Path.touch, []

    def _touch(self, *a, **k):
        try:
            return real(self, *a, **k)
        except FileExistsError:
            met.append(self.name)
            self.unlink()
            raise

    monkeypatch.setattr(Path, "touch", _touch)
    assert training.remove_old_export_dirs() == [] and met == [".removing"]
    assert await app.push("old") == "name: old"


async def test_a_FULL_DISK_is_not_reported_as_a_removed_package(app, monkeypatch):
    plant(app, "new", 1)
    real = Path.touch

    def _touch(self, *a, **k):
        if self.name.startswith(".pushing"):
            raise OSError(28, "No space left on device")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "touch", _touch)
    with pytest.raises(OSError, match="No space left"):
        await app.push("new")


@pytest.mark.parametrize("link", ["entry", "exports"])
async def test_nothing_is_removed_THROUGH_A_LINK(app, link, tmp_path, capsys):
    """Someone moved files to another disk and left a link."""
    target = tmp_path / "elsewhere"
    thing = target / "thing"
    (thing / "sub").mkdir(parents=True)
    (thing / "f").write_text("f")
    (thing / "sub" / "f").write_text("f")
    os.utime(thing, (1.0, 1.0))
    exports = training.session_dir(app.sid) / "exports"
    if link == "exports":
        exports.symlink_to(target)
    else:
        old = plant(app, "old", 9)
        plant(app, "new", 1)
        (exports / "thing").symlink_to(thing)
    removed = training.remove_old_export_dirs()
    name = "exports" if link == "exports" else "thing"
    assert f"{name} of {app.sid} is a link" in capsys.readouterr().out
    assert not training.discard_export_dir(app.sid, "thing")
    assert (thing / "f").exists() and (thing / "sub" / "f").exists()
    assert not (thing / ".removing").exists()
    assert removed == ([] if link == "exports" else ["old"])


async def test_the_mark_of_a_push_that_DIED_does_not_keep_the_files(app):
    old = plant(app, "old", 9)
    plant(app, "new", 1)
    (old / ".pushing-dead").touch()
    os.utime(old / ".pushing-dead", (1.0, 1.0))
    assert training.remove_old_export_dirs() == ["old"]


async def test_the_mark_is_KEPT_FRESH_and_leaves_with_the_push(app):
    old = plant(app, "old", 9)
    async with training.pushing_export(old / "package", interval=0.01) as there:
        (mark,) = old.glob(".pushing-*")
        os.utime(mark, (1.0, 1.0))
        await asyncio.sleep(0.1)
        assert there and time.time() - mark.stat().st_mtime < 5
    assert list(old.glob(".pushing-*")) == []


async def test_an_export_from_the_SHARED_folder_can_still_be_pushed(app):
    package = training.session_dir(app.sid) / "export" / "package"
    package.mkdir(parents=True)
    (package / "rdf.yaml").write_text("name: before")
    training.write_export(
        "before",
        status="READY",
        _owner="github|1001",
        _package_dir=str(package),
        files=["rdf.yaml"],
    )
    assert await app.push("before") == "name: before"
    assert [p.name for p in package.parent.iterdir()] == ["package"]


# ── one bad entry must not keep everybody's files ────────────────────────────


@pytest.mark.parametrize("bad", ["link", "null", "[1]", "{", "folder"])
async def test_ONE_BAD_ENTRY_does_not_stop_the_clean_up(app, bad, tmp_path, capsys):
    # Runs are looked at in the order of their names: this one comes first.
    first = "2020-01-01-000000-aaaaaaaa"
    if bad == "link":
        (tmp_path / "outside").mkdir()
        (tmp_path / "outside" / "status.json").write_text("{}")
        os.symlink(tmp_path / "outside", training.sessions_root() / first)
    else:
        training.write_status(first, status="COMPLETED")
        if bad == "folder":
            (training.session_dir(first) / "exports").mkdir()
            (training.session_dir(first) / "exports" / "x").symlink_to("nowhere")
        else:
            plant(app, "odd", 9, sid=first)
            (training.exports_root() / "odd.json").write_text(bad)
        beside = plant(app, "beside", 9, sid=first)
        plant(app, "newer", 8, sid=first)
    old = plant(app, "old", 9)
    (rec,) = await app.done(await app.export("one"))
    assert rec["status"] == "READY" and not old.exists()
    if bad != "link":
        assert not beside.exists(), "the others of the same run go too"
    if bad == "link":
        assert first in capsys.readouterr().out, "the run that was skipped is named"


async def test_NOTHING_ELSE_of_a_run_is_touched(app):
    run = training.session_dir(app.sid)
    keep = [run / "export" / "package", run / "remote_export" / "x", run / "data"]
    for d in keep:
        d.mkdir(parents=True)
        os.utime(d, (1.0, 1.0))
    plant(app, "old", 9)
    plant(app, "new", 1)
    assert training.remove_old_export_dirs() == ["old"]
    assert all(d.exists() for d in keep)


async def test_a_clean_up_that_FAILS_does_not_fail_the_export(app, monkeypatch):
    def _breaks():
        raise OSError("disk")

    monkeypatch.setattr(training, "remove_old_export_dirs", _breaks)
    (rec,) = await app.done(await app.export("one"))
    assert rec["status"] == "READY"


# ── a trainer that runs outside the app ──────────────────────────────────────


async def test_a_REMOTE_trainer_refuses_a_folder_that_exists(tmp_path, monkeypatch):
    import trainers

    monkeypatch.setenv("HOME", str(tmp_path))
    sid = "2026-01-02-030405-abcdef01"
    training.write_status(sid, status="COMPLETED")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("rdf.yaml", "name: remote")

    class Service:
        async def export(self, **kw):
            return {"zip_bytes": buf.getvalue()}

    async def _svc():
        return Service()

    monkeypatch.setattr(trainers.RemoteTrainer, "name", "toy")
    remote = trainers.RemoteTrainer.__new__(trainers.RemoteTrainer)
    remote._svc = _svc
    call = dict(session_id=sid, request={"name": "remote"})
    await remote.export(**call, export_id="one")
    package = training.export_dir(sid, "one") / "package"
    assert (package / "rdf.yaml").read_text() == "name: remote"
    (package / "rdf.yaml").write_text("of the first")
    with pytest.raises(FileExistsError):
        await remote.export(**call, export_id="one")
    assert (package / "rdf.yaml").read_text() == "of the first"
