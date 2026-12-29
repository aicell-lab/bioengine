"""A replica fetches the token for its source, and can start without Hypha."""

import logging
import os
import sys
import types

import pytest

from bioengine._app import mixin, replica_init

TOKEN = "PLACEHOLDER-SOURCE-NOT-A-CREDENTIAL"
KEY = "BIOENGINE_ARTIFACT_DOWNLOAD_TOKEN"
LOGGER = logging.getLogger("replica")


class Actor:
    """Stands for the proxy actor and for Ray."""

    def __init__(self, stored):
        self.stored = stored
        self.get_app_secret_env_vars = self
        self.asked = []

    def remote(self, application_id):
        self.asked.append(application_id)
        return dict(self.stored)


@pytest.fixture
def replica(monkeypatch, tmp_path):
    """Environment of a replica of a private app, and what it asks Hypha for."""
    actor = Actor({KEY: TOKEN, mixin.PROXY_TOKEN_KEY: TOKEN, "MY_KEY": "x"})
    ray = types.SimpleNamespace(
        get_actor=lambda name, namespace: {("actor", "bioengine"): actor}[
            name, namespace
        ],
        get=lambda answer, timeout=None: answer,
    )
    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.delenv(KEY, raising=False)
    monkeypatch.delenv("BIOENGINE_LOCAL_ARTIFACT_PATH", raising=False)
    for name, value in {
        "BIOENGINE_APP_DIR": str(tmp_path),
        "BIOENGINE_ARTIFACT_ID": "ws/app",
        "BIOENGINE_ARTIFACT_VERSION": "1",
        "BIOENGINE_ARTIFACT_FILES_URL": "https://hypha/files",
        "BIOENGINE_ARTIFACT_TOKEN_STORED": "1",
        "BIOENGINE_PROXY_ACTOR_NAME": "actor",
        "BIOENGINE_APPLICATION_ID": "app",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "TMP": str(tmp_path),
        "TEMP": str(tmp_path),
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "path", list(sys.path))

    hypha = types.SimpleNamespace(tokens=[], answers=True, actor=actor, ray=ray)

    def list_files(url, version, token, logger):
        hypha.tokens.append(token)
        if not hypha.answers or token != TOKEN:
            raise OSError("HTTP 403")
        return {"main.py": f"changed in {version}"}

    def download(url, relpath, version, token, target, logger):
        if hypha.answers == "breaks off":
            raise OSError("connection lost")
        target.write_text(version)

    monkeypatch.setattr(replica_init, "_list_source_files", list_files)
    monkeypatch.setattr(replica_init, "_download_file", download)
    return hypha


def test_the_token_comes_from_the_proxy_actor_and_stays_out_of_the_environment(
    replica, tmp_path
):
    replica_init.setup_replica_environment()
    assert (tmp_path / "source/main.py").read_text() == "1"
    assert replica.tokens == [TOKEN]
    assert replica.actor.asked == ["app"]
    assert TOKEN not in os.environ.values()


def test_a_public_app_does_not_ask(replica, monkeypatch):
    monkeypatch.delenv("BIOENGINE_ARTIFACT_TOKEN_STORED")
    assert replica_init._download_token(LOGGER) is None
    assert not replica.actor.asked


def test_the_task_of_the_worker_uses_the_token_it_was_given(replica, monkeypatch):
    monkeypatch.setenv(KEY, "given")
    assert replica_init._download_token(LOGGER) == "given"
    assert not replica.actor.asked


@pytest.mark.parametrize("why", ["Hypha is down", "the actor forgot", "no actor"])
def test_a_replica_starts_again_from_the_disk(replica, tmp_path, why):
    replica_init.setup_replica_environment()
    if why == "Hypha is down":
        replica.answers = False
    elif why == "the actor forgot":
        replica.actor.stored = {}
    else:
        del replica.ray.get_actor
    replica_init.setup_replica_environment()
    assert (tmp_path / "source/main.py").read_text() == "1"
    assert not (tmp_path / ".claim").exists()


@pytest.mark.parametrize("why", ["the actor forgot", "no actor"])
def test_without_the_token_and_a_copy_it_says_what_to_do(replica, why):
    if why == "the actor forgot":
        replica.actor.stored = {}
    else:
        del replica.ray.get_actor
    with pytest.raises(RuntimeError, match="Deploy the app again") as error:
        replica_init.setup_replica_environment()
    assert "403" in str(error.value)


def test_not_from_another_version(replica, monkeypatch):
    replica_init.setup_replica_environment()
    monkeypatch.setenv("BIOENGINE_ARTIFACT_VERSION", "2")
    replica.answers = False
    with pytest.raises(OSError):
        replica_init.setup_replica_environment()


def test_a_download_that_breaks_off_leaves_the_copy_as_it_is(replica, monkeypatch):
    replica_init.setup_replica_environment()
    monkeypatch.setenv("BIOENGINE_ARTIFACT_VERSION", "2")
    replica.answers = "breaks off"
    with pytest.raises(OSError):
        replica_init.setup_replica_environment()
    monkeypatch.setenv("BIOENGINE_ARTIFACT_VERSION", "1")
    replica.answers = False
    replica_init.setup_replica_environment()


def test_not_from_a_copy_that_an_update_left_half_done(replica, monkeypatch, tmp_path):
    replica_init.setup_replica_environment()
    monkeypatch.setenv("BIOENGINE_ARTIFACT_VERSION", "2")

    def full(*args):
        raise OSError("no space left")

    with monkeypatch.context() as disk:
        disk.setattr(replica_init.os, "replace", full)
        with pytest.raises(OSError, match="no space left"):
            replica_init._sync_source_from_hypha(
                "url",
                "2",
                TOKEN,
                tmp_path / "source",
                tmp_path / ".source_snapshot.json",
                LOGGER,
            )
    monkeypatch.setenv("BIOENGINE_ARTIFACT_VERSION", "1")
    replica.answers = False
    with pytest.raises(OSError):
        replica_init.setup_replica_environment()


def test_the_secrets_of_the_app_come_without_it(replica, monkeypatch):
    monkeypatch.setenv("BIOENGINE_SECRET_KEYS", "MY_KEY")
    monkeypatch.setenv("MY_KEY", "")
    instance = types.SimpleNamespace(_bioengine_proxy_handle=replica.actor)
    mixin._install_secret_env_vars(instance, LOGGER)
    assert os.environ["MY_KEY"] == "x"
    assert TOKEN not in os.environ.values()
