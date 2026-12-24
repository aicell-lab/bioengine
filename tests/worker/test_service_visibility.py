"""The worker service's Hypha visibility is a launch option.

A public worker is listed to every client of the Hypha server, anonymous ones
included, and its read-only methods answer them. An internal worker needs to be
reachable only from its own workspace, so the visibility the worker registers
with comes from ``--service-visibility`` rather than a constant.
"""

import inspect
import logging
import sys
from types import SimpleNamespace

import pytest

from bioengine.worker import BioEngineWorker
from bioengine.worker.__main__ import create_parser, get_args_by_group


async def _noop(*args, **kwargs):
    return None


class _RecordingServer:
    """Records the service definition the worker registers."""

    def __init__(self, workspace="ws-test", client_id="client-test"):
        self.registered = None
        self.service_id = f"{workspace}/{client_id}:bioengine-worker"

    async def register_service(self, api):
        self.registered = api
        return SimpleNamespace(id=self.service_id)


def _worker(visibility):
    worker = object.__new__(BioEngineWorker)
    worker.logger = logging.getLogger("test-service-visibility")
    worker.start_time = None  # keeps __del__ quiet on a hand-built instance
    worker.service_id = "bioengine-worker"
    worker.worker_name = "test-worker"
    worker.enable_access_requests = False
    worker.service_visibility = visibility
    worker.ray_cluster = SimpleNamespace(mode="slurm")
    worker.code_executor = SimpleNamespace(run_code=_noop)
    worker.apps_manager = SimpleNamespace(
        **{
            name: _noop
            for name in (
                "upload_app",
                "list_app_directories",
                "clear_app_directory",
                "list_apps",
                "get_app_manifest",
                "delete_app",
                "delete_app_version",
                "deploy_app",
                "stop_app",
                "stop_all_apps",
                "get_app_status",
            )
        }
    )
    worker.server = _RecordingServer()
    worker.full_service_id = worker.server.service_id
    return worker


def _core_options(monkeypatch, *extra):
    monkeypatch.setattr(
        sys, "argv", ["bioengine.worker", "--mode", "single-machine", *extra]
    )
    return get_args_by_group(create_parser())["Core Options"]


@pytest.mark.asyncio
@pytest.mark.parametrize("visibility", ["public", "protected"])
async def test_the_registered_service_carries_the_configured_visibility(visibility):
    worker = _worker(visibility)

    await worker._register_bioengine_worker_service()

    assert worker.server.registered["config"]["visibility"] == visibility
    # The other config keys are untouched by the option.
    assert worker.server.registered["config"]["require_context"] is True


def test_the_flag_defaults_to_public_so_existing_workers_do_not_change(monkeypatch):
    assert _core_options(monkeypatch)["service_visibility"] == "public"


def test_the_flag_reaches_the_constructor_as_protected(monkeypatch):
    core = _core_options(monkeypatch, "--service-visibility", "protected")

    assert core["service_visibility"] == "protected"
    # __main__ splats Core Options straight into the constructor.
    accepted = set(inspect.signature(BioEngineWorker.__init__).parameters)
    assert "service_visibility" in accepted


def test_the_flag_refuses_any_other_value(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _core_options(monkeypatch, "--service-visibility", "unlisted")
    assert "invalid choice" in capsys.readouterr().err


def test_the_constructor_default_is_public():
    default = (
        inspect.signature(BioEngineWorker.__init__)
        .parameters["service_visibility"]
        .default
    )
    assert default == "public"


def test_the_constructor_refuses_a_value_the_flag_would_refuse(tmp_path):
    with pytest.raises(ValueError, match="service_visibility"):
        BioEngineWorker(
            mode="single-machine",
            admin_users=["admin@example.org"],
            service_visibility="unlisted",
            workspace_dir="/tmp/be-vis-test",
            token="not-a-real-token",
            log_file="off",
            ray_cluster_config={"head_num_cpus": 1, "head_num_gpus": 0},
        )
