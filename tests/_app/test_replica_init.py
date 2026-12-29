"""Unit tests for :mod:`bioengine._app.replica_init` — the replica-side
artifact materialisation (per-file incremental sync from Hypha).

These tests exercise the pure-Python branches (exclude filtering, snapshot
diffing, deletion of removed files, HOME/TMPDIR/sys.path setup) without a live
Hypha server. The network-facing helpers are either monkey-patched at the
``_list_source_files`` / ``_download_file`` seam (sync-logic tests) or driven
through a fake ``urlopen`` (listing/download tests).
"""

from __future__ import annotations

import io
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple

import pytest

from bioengine._app import bootstrap, mixin, replica_init
from bioengine.apps.builder import AppBuilder

#: Canned artifact: ``{relpath: (content, last_modified)}``.
_ARTIFACT = {
    "entry.py": (b"def main(): return 42\n", "2026-01-01T00:00:00"),
    "subpkg/__init__.py": (b"", "2026-01-01T00:00:00"),
    "subpkg/util.py": (b"X = 1\n", "2026-01-01T00:00:00"),
    "config/settings.yaml": (b"key: value\n", "2026-01-01T00:00:00"),
}


@pytest.fixture
def fake_hypha(monkeypatch):
    """Fake ``_list_source_files`` + ``_download_file``.

    Returns a controller with a mutable ``remote`` map (``{rel: (content, lm)}``)
    and a ``downloads`` list recording every relpath fetched, so tests can
    mutate the remote between syncs and assert exactly what got re-downloaded.
    """
    remote = dict(_ARTIFACT)
    downloads: list = []

    def fake_list(files_url, version, token, logger):
        return {rel: lm for rel, (_content, lm) in remote.items()}

    def fake_download(files_url, relpath, version, token, dest, logger):
        downloads.append(relpath)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(remote[relpath][0])

    monkeypatch.setattr(replica_init, "_list_source_files", fake_list)
    monkeypatch.setattr(replica_init, "_download_file", fake_download)
    return {"remote": remote, "downloads": downloads}


@pytest.fixture
def replica_env(monkeypatch, tmp_path) -> Tuple[Path, dict]:
    app_dir = tmp_path / "bioimage-io-model-runner"
    env = {
        "BIOENGINE_APP_DIR": str(app_dir),
        "BIOENGINE_ARTIFACT_ID": "bioimage-io/model-runner",
        "BIOENGINE_ARTIFACT_VERSION": "1.2.0",
        "BIOENGINE_ARTIFACT_FILES_URL": (
            "https://hypha.aicell.io/bioimage-io/artifacts/model-runner/files"
        ),
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("BIOENGINE_ARTIFACT_DOWNLOAD_TOKEN", raising=False)
    monkeypatch.delenv("BIOENGINE_LOCAL_ARTIFACT_PATH", raising=False)
    return app_dir, env


# ───────────────────────────── exclude filter ─────────────────────────────


def test_is_excluded_drops_docs_frontend_and_dotfiles() -> None:
    assert replica_init._is_excluded("manifest.yaml")
    assert replica_init._is_excluded("README.md")
    assert replica_init._is_excluded("tutorial.ipynb")
    assert replica_init._is_excluded("frontend/index.html")
    assert replica_init._is_excluded("__pycache__/x.pyc")
    assert replica_init._is_excluded(".env")
    assert replica_init._is_excluded(".git/config")


def test_is_excluded_keeps_python_and_config() -> None:
    assert not replica_init._is_excluded("entry.py")
    assert not replica_init._is_excluded("subpkg/util.py")
    assert not replica_init._is_excluded("config/settings.yaml")
    assert not replica_init._is_excluded("model.json")


# ───────────────────────────── setup + sync ───────────────────────────────


def test_setup_creates_dirs_and_extends_sys_path(replica_env, fake_hypha) -> None:
    app_dir, _env = replica_env

    replica_init.setup_replica_environment()

    source = app_dir / "source"
    assert (source / "entry.py").is_file()
    assert (source / "subpkg" / "util.py").is_file()
    assert (source / "config" / "settings.yaml").is_file()

    assert (app_dir / "home").is_dir()
    assert (app_dir / "tmp").is_dir()
    assert os.environ["HOME"] == str(app_dir / "home")
    assert os.environ["TMPDIR"] == str(app_dir / "tmp")
    assert str(source) in sys.path

    snapshot = json.loads((app_dir / ".source_snapshot.json").read_text())
    assert set(snapshot) == set(_ARTIFACT)
    assert (
        app_dir / ".version"
    ).read_text().strip() == "bioimage-io/model-runner@1.2.0"


def test_initial_sync_downloads_all(replica_env, fake_hypha) -> None:
    replica_init.setup_replica_environment()
    assert sorted(fake_hypha["downloads"]) == sorted(_ARTIFACT)


def test_unchanged_timestamps_skip_download(replica_env, fake_hypha) -> None:
    replica_init.setup_replica_environment()
    fake_hypha["downloads"].clear()

    replica_init.setup_replica_environment()  # nothing changed remotely
    assert fake_hypha["downloads"] == []


def test_changed_timestamp_redownloads_only_that_file(replica_env, fake_hypha) -> None:
    app_dir, _env = replica_env
    replica_init.setup_replica_environment()
    fake_hypha["downloads"].clear()

    fake_hypha["remote"]["entry.py"] = (
        b"def main(): return 99\n",
        "2026-02-02T00:00:00",
    )
    replica_init.setup_replica_environment()

    assert fake_hypha["downloads"] == ["entry.py"]
    assert (app_dir / "source" / "entry.py").read_bytes() == b"def main(): return 99\n"


def test_removed_file_deleted_locally(replica_env, fake_hypha) -> None:
    app_dir, _env = replica_env
    replica_init.setup_replica_environment()
    assert (app_dir / "source" / "subpkg" / "util.py").is_file()

    del fake_hypha["remote"]["subpkg/util.py"]
    replica_init.setup_replica_environment()

    assert not (app_dir / "source" / "subpkg" / "util.py").exists()
    assert (app_dir / "source" / "entry.py").is_file()


def test_missing_local_file_redownloaded(replica_env, fake_hypha) -> None:
    """A file the snapshot claims is current is re-fetched if gone from disk."""
    app_dir, _env = replica_env
    replica_init.setup_replica_environment()
    fake_hypha["downloads"].clear()

    (app_dir / "source" / "entry.py").unlink()
    replica_init.setup_replica_environment()

    assert "entry.py" in fake_hypha["downloads"]
    assert (app_dir / "source" / "entry.py").is_file()


def test_setup_is_noop_without_app_dir(monkeypatch) -> None:
    monkeypatch.delenv("BIOENGINE_APP_DIR", raising=False)
    replica_init.setup_replica_environment()  # must not raise


def test_setup_raises_when_version_missing(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("BIOENGINE_APP_DIR", str(tmp_path / "app"))
    monkeypatch.delenv("BIOENGINE_ARTIFACT_VERSION", raising=False)
    with pytest.raises(RuntimeError, match="BIOENGINE_ARTIFACT_VERSION"):
        replica_init.setup_replica_environment()


def test_missing_files_url_raises(monkeypatch, tmp_path) -> None:
    app_dir = tmp_path / "app"
    monkeypatch.setenv("BIOENGINE_APP_DIR", str(app_dir))
    monkeypatch.setenv("BIOENGINE_ARTIFACT_VERSION", "1.2.0")
    monkeypatch.delenv("BIOENGINE_ARTIFACT_FILES_URL", raising=False)
    monkeypatch.delenv("BIOENGINE_LOCAL_ARTIFACT_PATH", raising=False)
    monkeypatch.delenv("BIOENGINE_ARTIFACT_ID", raising=False)
    with pytest.raises(RuntimeError, match="BIOENGINE_ARTIFACT_FILES_URL"):
        replica_init.setup_replica_environment()


def test_local_artifact_path_shortcircuits_sync(
    replica_env, monkeypatch, tmp_path
) -> None:
    app_dir, _env = replica_env
    local_root = tmp_path / "local-dev"
    artifact_subdir = local_root / "model-runner"
    artifact_subdir.mkdir(parents=True)
    for rel, (content, _lm) in _ARTIFACT.items():
        out = artifact_subdir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(content)

    monkeypatch.setenv("BIOENGINE_LOCAL_ARTIFACT_PATH", str(local_root))

    def boom(*a, **kw):
        raise AssertionError("Hypha sync must not run when local path exists")

    monkeypatch.setattr(replica_init, "_sync_source_from_hypha", boom)

    replica_init.setup_replica_environment()
    assert (app_dir / "source" / "entry.py").is_file()
    assert (
        app_dir / ".version"
    ).read_text().strip() == "bioimage-io/model-runner@1.2.0"


# ───────────────────────── network-facing helpers ─────────────────────────


class _FakeResp:
    def __init__(self, data: bytes) -> None:
        self._buf = io.BytesIO(data)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, *a) -> bool:
        return False


def test_list_source_files_walks_and_excludes(monkeypatch) -> None:
    tree = {
        "": [
            {"name": "entry.py", "type": "file", "size": 10, "last_modified": "t1"},
            {"name": "manifest.yaml", "type": "file", "size": 5, "last_modified": "t1"},
            {"name": "subpkg", "type": "directory"},
            {"name": "frontend", "type": "directory"},
        ],
        "subpkg/": [
            {"name": "util.py", "type": "file", "size": 3, "last_modified": "t2"},
        ],
    }

    def fake_urlopen(url, timeout=None):
        after = url.split("?")[0].split("/files", 1)[1].lstrip("/")
        return _FakeResp(json.dumps(tree.get(after, [])).encode())

    monkeypatch.setattr(replica_init.urllib.request, "urlopen", fake_urlopen)
    files = replica_init._list_source_files(
        "https://h/ws/artifacts/x/files", "1.0", None, logging.getLogger("t")
    )
    # manifest.yaml + frontend/ excluded; subpkg walked recursively.
    assert files == {"entry.py": "t1", "subpkg/util.py": "t2"}


def test_download_file_writes_content_and_builds_url(monkeypatch, tmp_path) -> None:
    seen = {}

    def fake_urlopen(url, timeout=None):
        seen["url"] = url
        return _FakeResp(b"hello world")

    monkeypatch.setattr(replica_init.urllib.request, "urlopen", fake_urlopen)
    dest = tmp_path / "a" / "b" / "f.py"
    replica_init._download_file(
        "https://h/ws/artifacts/x/files",
        "a/b/f.py",
        "1.0",
        "tok",
        dest,
        logging.getLogger("t"),
    )
    assert dest.read_bytes() == b"hello world"
    assert seen["url"].startswith("https://h/ws/artifacts/x/files/a/b/f.py?")
    assert "version=1.0" in seen["url"] and "token=tok" in seen["url"]


def test_artifact_url_appends_version_and_token() -> None:
    files = "https://h/ws/artifacts/x/files"
    url = replica_init._artifact_url(files, "entry.py", "1.2.0", "abc 123")
    assert url.startswith("https://h/ws/artifacts/x/files/entry.py?")
    assert "version=1.2.0" in url
    assert "token=abc%20123" in url


def test_artifact_url_public_no_token() -> None:
    files = "https://h/ws/artifacts/x/files"
    url = replica_init._artifact_url(files, "entry.py", "1.2.0", None)
    assert url == "https://h/ws/artifacts/x/files/entry.py?version=1.2.0"
    assert "token" not in url


# ───────────────── only the files it was deployed with ─────────────────


@pytest.fixture
def deployed(replica_env, fake_hypha, monkeypatch):
    """An application after its deployment: the files are there, their digest is known."""
    # What a process notes about itself; put back at the end.
    monkeypatch.setattr(replica_init, "REFUSED", None)
    monkeypatch.setattr(replica_init, "RUNS_FROM_ITS_COPY", False)
    app_dir, _ = replica_env
    source = replica_init._ensure_source(app_dir, "1.2.0", logging.getLogger())
    files = replica_init.source_files(source)
    (app_dir / replica_init._DEPLOYED_FILES).write_text(json.dumps(files))
    monkeypatch.setenv("BIOENGINE_SOURCE_DIGEST", replica_init.source_digest(files))
    fake_hypha["downloads"].clear()
    return app_dir, source


def _change(fake_hypha, name, content):
    fake_hypha["remote"][name] = (content, "2026-02-02T00:00:00")


def test_a_start_with_the_same_files_fetches_nothing(deployed, fake_hypha) -> None:
    replica_init.setup_replica_environment()
    assert fake_hypha["downloads"] == []
    assert mixin._baked_identity(object)["published_files_changed"] is False


def test_a_new_date_alone_is_no_change(deployed, fake_hypha) -> None:
    _change(fake_hypha, "entry.py", _ARTIFACT["entry.py"][0])
    replica_init.setup_replica_environment()
    assert fake_hypha["downloads"] == ["entry.py"]


def _publish(fake_hypha, what):
    """Somebody changes what is published under the version that was deployed."""
    if what == "removed":
        name = "subpkg/util.py"
        del fake_hypha["remote"][name]
    else:
        name = "entry.py" if what == "changed" else "added.py"
        _change(fake_hypha, name, b"other = 1\n")
    return name


@pytest.mark.parametrize("what", ["changed", "added", "removed"])
def test_a_replica_does_not_start_with_other_files(
    deployed, fake_hypha, monkeypatch, what
) -> None:
    monkeypatch.setattr(replica_init, "REFUSED", None)
    app_dir, source = deployed
    shutil.rmtree(source)  # As on a computer that never had them.
    name = _publish(fake_hypha, what)
    with pytest.raises(replica_init.SourceChangedError, match=name):
        replica_init.setup_replica_environment()
    assert replica_init.source_files(source) == {}
    assert not (app_dir / ".incoming").exists()

    # The import hook has only printed the error, so the part itself has to fail.
    started = []
    begin = mixin.wrap_init(object, lambda part: started.append(part))
    with pytest.raises(replica_init.SourceChangedError, match=name):
        begin(SimpleNamespace())
    assert started == []


@pytest.mark.parametrize("what", ["changed", "added", "removed"])
def test_it_starts_from_the_copy_of_the_deployment(
    deployed, fake_hypha, caplog, monkeypatch, what
) -> None:
    monkeypatch.setattr(replica_init, "RUNS_FROM_ITS_COPY", False)
    _, source = deployed
    before = replica_init.source_files(source)
    name = _publish(fake_hypha, what)
    for _ in range(2):
        caplog.clear()
        replica_init.setup_replica_environment()
        assert replica_init.source_files(source) == before
        errors = [r.message for r in caplog.records if r.levelname == "ERROR"]
        assert len(errors) == 1 and name in errors[0]
    assert mixin._baked_identity(object)["published_files_changed"] is True


def test_a_damaged_file_on_the_disk_is_fetched_again(deployed, fake_hypha) -> None:
    _, source = deployed
    (source / "entry.py").write_text("damaged")
    replica_init.setup_replica_environment()
    assert (source / "entry.py").read_bytes() == _ARTIFACT["entry.py"][0]


def test_no_start_from_a_changed_copy_without_hypha(deployed, monkeypatch) -> None:
    _, source = deployed
    (source / "entry.py").write_text("other = 1")

    def down(*args):
        raise OSError("Hypha is down")

    monkeypatch.setattr(replica_init, "_list_source_files", down)
    with pytest.raises(OSError, match="Hypha is down"):
        replica_init.setup_replica_environment()


def test_an_app_of_an_older_worker_starts_as_before(
    deployed, fake_hypha, monkeypatch
) -> None:
    _, source = deployed
    monkeypatch.delenv("BIOENGINE_SOURCE_DIGEST")
    _change(fake_hypha, "entry.py", b"new = 1\n")
    replica_init.setup_replica_environment()
    assert (source / "entry.py").read_bytes() == b"new = 1\n"


def test_names_and_contents_cannot_be_exchanged() -> None:
    one = {"a": "1", "b": "2"}
    assert replica_init.source_digest(one) != replica_init.source_digest(
        {"a": "2", "b": "1"}
    )
    assert replica_init.source_digest(one) == replica_init.source_digest(
        {"b": "2", "a": "1"}
    )


def test_the_first_look_notes_the_files_before_the_app_is_loaded(
    replica_env, fake_hypha, monkeypatch
) -> None:
    app_dir, env = replica_env
    monkeypatch.setattr(sys, "path", list(sys.path))

    def load(entry_id):  # An app may write beside its code when it is loaded.
        (app_dir / "source" / "cache.json").write_text("{}")
        return {"entry_id": entry_id}

    monkeypatch.setattr(bootstrap, "introspect_app", load)
    seen = bootstrap.introspect_app_in_ray_task("entry:main", env)
    monkeypatch.setenv("BIOENGINE_SOURCE_DIGEST", seen["source_digest"])
    fake_hypha["downloads"].clear()
    replica_init.setup_replica_environment()
    assert fake_hypha["downloads"] == []


@pytest.mark.asyncio
async def test_the_worker_hands_the_digest_to_every_part() -> None:
    from tests.apps.test_adoption_preserves_auto_redeploy import (
        _build_with_the_real_builder,
    )

    app = await _build_with_the_real_builder(True)
    assert app.replica_env_vars["BIOENGINE_SOURCE_DIGEST"] == "digest-1"
    assert replica_init.TASK_SYNCS_ITSELF not in app.replica_env_vars


@pytest.mark.asyncio
@pytest.mark.parametrize("kept", ["digest-1", None])
async def test_the_first_look_is_told_which_files_to_keep(kept) -> None:
    from tests.apps.test_adoption_preserves_auto_redeploy import (
        _build_with_the_real_builder,
    )

    told = []

    async def look(entry_id, env_vars, runtime_env):
        told.append(env_vars.get("BIOENGINE_SOURCE_DIGEST"))
        raise LookupError

    with pytest.raises(LookupError):
        await _build_with_the_real_builder(
            True, {"_introspect_via_ray_task": look}, source_digest=kept
        )
    assert told == [kept]


def test_the_start_of_a_task_of_the_worker_fetches_nothing(
    deployed, fake_hypha, monkeypatch
) -> None:
    """It does not know the digest yet, so it would put changed files over the copy."""
    app_dir, source = deployed
    monkeypatch.delenv("BIOENGINE_SOURCE_DIGEST")
    env = AppBuilder._build_submit_runtime_env(
        SimpleNamespace(setup_timeout_seconds=60), {}
    )["env_vars"]
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    _publish(fake_hypha, "changed")
    before = replica_init.source_files(source)
    replica_init.setup_replica_environment()
    assert replica_init.source_files(source) == before
    assert fake_hypha["downloads"] == []
    assert os.environ["HOME"] == str(app_dir / "home")


@pytest.fixture
def without_hypha(monkeypatch):
    def switch_off():
        def down(*args):
            raise OSError("Hypha is down")

        monkeypatch.setattr(replica_init, "_list_source_files", down)

    return switch_off


def test_a_download_that_fails_leaves_the_copy_usable(
    deployed, fake_hypha, monkeypatch, without_hypha
) -> None:
    _, source = deployed
    _change(fake_hypha, "entry.py", _ARTIFACT["entry.py"][0])

    def lost(*args):
        raise OSError("connection lost")

    monkeypatch.setattr(replica_init, "_download_file", lost)
    replica_init.setup_replica_environment()
    without_hypha()
    replica_init.setup_replica_environment()


def test_a_file_that_the_app_has_added_is_no_change(deployed, without_hypha) -> None:
    _, source = deployed
    (source / "cache.json").write_text("{}")
    without_hypha()
    replica_init.setup_replica_environment()


def test_each_computer_learns_the_names_with_its_first_sync(
    deployed, fake_hypha, monkeypatch
) -> None:
    """The first look at an app runs on one computer only."""
    app_dir, source = deployed
    shutil.rmtree(app_dir)
    replica_init.setup_replica_environment()
    shutil.rmtree(source)
    name = _publish(fake_hypha, "changed")
    monkeypatch.setattr(replica_init, "REFUSED", None)
    with pytest.raises(replica_init.SourceChangedError, match=name):
        replica_init.setup_replica_environment()


def test_names_of_another_deployment_are_not_said(deployed, fake_hypha) -> None:
    app_dir, source = deployed
    (app_dir / replica_init._DEPLOYED_FILES).write_text(json.dumps({"other.py": "1"}))
    shutil.rmtree(source)
    _publish(fake_hypha, "changed")
    with pytest.raises(replica_init.SourceChangedError) as refused:
        replica_init.setup_replica_environment()
    assert ".py" not in str(refused.value)


@pytest.mark.parametrize("intact", [True, False])
def test_a_part_that_has_waited_looks_at_the_files_too(
    deployed, fake_hypha, monkeypatch, intact
) -> None:
    _, source = deployed
    if not intact:
        (source / "entry.py").write_text("other = 1")
    acquire = replica_init._acquire_claim
    monkeypatch.setattr(
        replica_init, "_acquire_claim", lambda *args: (acquire(*args)[0], True)
    )
    replica_init.setup_replica_environment()
    assert (source / "entry.py").read_bytes() == _ARTIFACT["entry.py"][0]
    assert len(fake_hypha["downloads"]) == (0 if intact else len(_ARTIFACT))


def test_what_a_killed_download_left_is_not_used(deployed, fake_hypha) -> None:
    app_dir, source = deployed
    (app_dir / ".incoming").mkdir()
    (app_dir / ".incoming" / "entry.py").write_text("half")
    replica_init.setup_replica_environment()
    assert (source / "entry.py").read_bytes() == _ARTIFACT["entry.py"][0]
    assert fake_hypha["downloads"] == []


@pytest.mark.parametrize("known", [True, False], ids=["repair", "older worker"])
def test_the_build_of_a_repair_may_use_the_copy(monkeypatch, tmp_path, known) -> None:
    class Asked(Exception):
        pass

    def ensure(app_dir, version, logger, copy_will_do=False):
        raise Asked(copy_will_do)

    monkeypatch.setattr(replica_init, "_ensure_source", ensure)
    env = {"BIOENGINE_APP_DIR": str(tmp_path), "BIOENGINE_ARTIFACT_VERSION": "1"}
    if known:
        env["BIOENGINE_SOURCE_DIGEST"] = "digest-1"
    before = dict(os.environ)
    try:
        with pytest.raises(Asked) as asked:
            bootstrap.build_and_run_application(
                {}, {}, {}, "app", "/app", "gcs://b.zip", [], [], env, 0.5
            )
    finally:
        os.environ.clear()
        os.environ.update(before)
    assert asked.value.args == (known,)


@pytest.fixture
def first_look(deployed, monkeypatch):
    """The first look of a worker at the app, after a file of its version has changed."""
    app_dir, source = deployed
    digest = os.environ["BIOENGINE_SOURCE_DIGEST"]
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(bootstrap, "introspect_app", lambda entry_id: {})
    env = {
        name: os.environ[name]
        for name in os.environ
        if name.startswith("BIOENGINE_") and name != "BIOENGINE_SOURCE_DIGEST"
    }

    def look(**more):
        monkeypatch.delenv("BIOENGINE_SOURCE_DIGEST", raising=False)
        return bootstrap.introspect_app_in_ray_task("entry:main", {**env, **more})

    return look, digest


def test_a_restarting_worker_builds_from_the_copy(
    deployed, first_look, fake_hypha
) -> None:
    _, source = deployed
    look, digest = first_look
    before = look()
    (source / "cache.json").write_text("{}")  # Of the app itself.
    _publish(fake_hypha, "changed")
    assert look(BIOENGINE_SOURCE_DIGEST=digest) == before
    assert (source / "entry.py").read_bytes() == _ARTIFACT["entry.py"][0]


def test_without_a_copy_it_builds_nothing(deployed, first_look, fake_hypha) -> None:
    _, source = deployed
    look, digest = first_look
    shutil.rmtree(source)
    _publish(fake_hypha, "changed")
    with pytest.raises(replica_init.SourceChangedError):
        look(BIOENGINE_SOURCE_DIGEST=digest)


def test_a_deploy_app_takes_the_new_files(deployed, first_look, fake_hypha) -> None:
    _, source = deployed
    look, digest = first_look
    _publish(fake_hypha, "changed")
    assert look()["source_digest"] != digest
    assert (source / "entry.py").read_bytes() == b"other = 1\n"
