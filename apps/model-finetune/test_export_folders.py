"""Every export of a run has files of its own.

All exports of a run used to build in one folder. Seen on a production instance: a
second export of a run could not empty the folder the first was building in, and the
first then lost its test image and failed as well. The metadata lay in that folder
too, and a push of the first export would have sent the files of the second.

These drive the published methods with the real runtimes. Only the packaging process
is a stand-in, which does with the folder what the real ones do.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import training

OWNER = {"user": {"id": "github|1001", "is_anonymous": False}}
OTHER = {"user": {"id": "github|2002", "is_anonymous": False}}
HOUR = 3600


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


async def test_an_INTERRUPTED_removal_is_finished_later(app):
    d = folder(app, "x").parent / ".removing-old"
    (d / "package").mkdir(parents=True)
    training.remove_old_export_dirs()
    assert not d.exists()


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
