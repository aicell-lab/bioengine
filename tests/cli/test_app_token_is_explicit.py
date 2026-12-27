"""The command line gives an app no token unless it is asked to."""

import pytest
from click.testing import CliRunner

from bioengine.cli import apps

OWN = "PLACEHOLDER-OWN-NOT-A-CREDENTIAL"
OTHER = "PLACEHOLDER-OTHER-NOT-A-CREDENTIAL"


class Worker:
    def __init__(self):
        self.calls = []

    async def upload_app(self, files):
        return "ws/app"

    async def deploy_app(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "application_id": "app",
            "version": "1.0.0",
            "version_source": "requested",
        }


@pytest.fixture(params=["run", "deploy"])
def invoke(request, monkeypatch, tmp_path):
    worker = Worker()

    async def connect(*_):
        return worker

    monkeypatch.setattr(apps, "connect_worker", connect)
    monkeypatch.setattr(apps, "_pack_app_directory_or_exit", lambda path: [])
    monkeypatch.setattr(
        apps, "_validate_manifest_or_exit", lambda path: {"version": "1.0.0"}
    )
    (tmp_path / "manifest.yaml").write_text("")
    target = "ws/app" if request.param == "run" else str(tmp_path)

    def call(*options, token=OWN):
        result = CliRunner().invoke(
            apps.apps_group,
            [request.param, target, "--worker", "ws/w", *options],
            env={"HYPHA_TOKEN": token, "BIOENGINE_TOKEN": None},
        )
        return result, worker.calls

    return call


def test_no_token_unless_asked(invoke):
    result, (call,) = invoke()
    assert result.exit_code == 0
    assert "hypha_token" not in call
    assert "The app gets no token." in result.output
    assert "--hypha-token same" in result.output


def test_an_update_leaves_the_token_to_the_worker(invoke):
    result, (call,) = invoke("--app-id", "app")
    assert "hypha_token" not in call
    assert "a running one keeps the token it has" in result.output


@pytest.mark.parametrize("given, sent", [("same", OWN), (OTHER, OTHER), ("", "")])
def test_what_is_asked_for_is_sent(invoke, given, sent):
    result, (call,) = invoke("--hypha-token", given)
    assert result.exit_code == 0
    assert call["hypha_token"] == sent
    assert "no --hypha-token" not in result.output
    assert OWN not in result.output


def test_same_needs_a_token(invoke):
    result, calls = invoke("--hypha-token", "same", token=None)
    assert result.exit_code != 0
    assert "HYPHA_TOKEN" in result.output
    assert not calls
