"""
bioengine apps — deploy and manage BioEngine Ray Serve applications.

All commands require a BioEngine worker service ID (e.g. 'my-workspace/bioengine-worker')
and a Hypha authentication token. These can be set via CLI flags or environment variables:
  BIOENGINE_WORKER_SERVICE_ID  — worker service ID
  HYPHA_TOKEN or BIOENGINE_TOKEN — auth token

API signatures verified against:
  bioengine-worker/bioengine/worker/worker.py
  bioengine-worker/bioengine/apps/manager.py
  bioengine-worker/scripts/upload_app.py
"""

from __future__ import annotations

import asyncio
import time
import json
import sys
from pathlib import Path
from typing import Optional

import click

from bioengine.apps.timeouts import APP_TEARDOWN_BUDGET_SECONDS
from bioengine.cli.utils import (
    connect_worker,
    error_exit,
    get_server_url,
    get_token,
    print_json,
    print_table,
)


def _get_worker_service_id(ctx_param: Optional[str]) -> Optional[str]:
    """Resolve worker service ID from CLI flag → env var."""
    import os

    return ctx_param or os.environ.get("BIOENGINE_WORKER_SERVICE_ID")


# ── Shared options ─────────────────────────────────────────────────────────────

_WORKER_OPTIONS = [
    click.option(
        "--worker",
        "worker_service_id",
        envvar="BIOENGINE_WORKER_SERVICE_ID",
        default=None,
        metavar="SERVICE_ID",
        help=(
            "BioEngine worker service ID "
            "(e.g. 'my-workspace/bioengine-worker'). "
            "Can also be set via BIOENGINE_WORKER_SERVICE_ID env var."
        ),
    ),
    click.option(
        "--token",
        envvar=["HYPHA_TOKEN", "BIOENGINE_TOKEN"],
        default=None,
        metavar="TOKEN",
        help="Hypha authentication token. Can also be set via HYPHA_TOKEN env var.",
    ),
    click.option(
        "--server-url", envvar="BIOENGINE_SERVER_URL", default=None, hidden=True
    ),
]


def add_worker_options(f):
    """Decorator to add worker connection options to a command."""
    for opt in reversed(_WORKER_OPTIONS):
        f = opt(f)
    return f


def require_worker(worker_service_id, token, server_url):
    """Validate and resolve required worker connection parameters."""
    server_url = get_server_url(server_url)
    worker_service_id = _get_worker_service_id(worker_service_id)
    token = get_token(token)

    if not worker_service_id:
        error_exit(
            "No BioEngine worker service ID specified.",
            "Pass --worker <service-id> or set BIOENGINE_WORKER_SERVICE_ID. "
            "Example: bioengine apps list --worker my-workspace/bioengine-worker",
        )

    return server_url, worker_service_id, token


# ── Local manifest validation ─────────────────────────────────────────────────


# The worker release boundary for a non-application id collision. `apps validate` is OFFLINE,
# so its text is decided by the INSTALLED CLI and says nothing about the worker the user will
# upload to. Stating the refusal unconditionally told a reader with a current CLI and an older
# worker that they were protected when they were not, which is the wrong direction: the older
# worker deletes their artifact. Named here so a test pins the boundary rather than the prose.
_FIRST_REFUSING_WORKER = "0.16.142"
_LAST_DELETING_WORKER = "0.16.141"


def _resolve_app_token(
    hypha_token: Optional[str], own_token: Optional[str], may_update: bool
) -> Optional[str]:
    """The token for the app. ``None`` leaves the choice to the worker: none for a new
    app, and the stored one for an app that is updated."""
    if hypha_token is None:
        click.echo(
            "Note: no --hypha-token was given. "
            + (
                "A new app gets no token, a running one keeps the token it has. "
                if may_update
                else "The app gets no token. "
            )
            + "To give it the token of this command: --hypha-token same"
        )
        return None
    if hypha_token == "same":
        if not own_token:
            error_exit("--hypha-token same needs --token or HYPHA_TOKEN.")
        return own_token
    return hypha_token


def _validate_manifest_or_exit(manifest_path: Path) -> dict:
    """Read ``manifest_path`` and run ``validate_manifest``, exit on failure."""
    import yaml

    from bioengine.utils.artifact_utils import validate_manifest

    try:
        manifest = yaml.safe_load(manifest_path.read_text())
    except Exception as exc:
        error_exit(f"Failed to parse {manifest_path}: {exc}")

    if not isinstance(manifest, dict):
        error_exit(f"{manifest_path} did not parse to a mapping.")

    try:
        validate_manifest(manifest)
    except ValueError as exc:
        error_exit(f"Invalid manifest at {manifest_path}:\n\n{exc}")

    return manifest


def _pack_app_directory_or_exit(app_path: Path) -> list:
    """Build the upload file list for ``app_path`` using the shared artifact packer.

    This used to be an inline walk in each command that skipped only ``__pycache__``.
    That published everything else the directory happened to contain: files the
    repository ignores, and the whole of ``.git`` -- including ``.git/config``, which
    carries remote URLs and therefore any credential embedded in one. A committed
    artifact version is immutable, so such a file cannot be withdrawn afterwards, only
    superseded.

    Deferring to ``create_file_list_from_directory`` is what keeps the two upload routes
    -- this CLI and the worker's own API -- from disagreeing about what gets published.
    The walk was duplicated verbatim in two commands, which is precisely how one of them
    came to be overlooked; there is now a single implementation to reason about.
    """
    from bioengine.utils.artifact_utils import create_file_list_from_directory

    try:
        return create_file_list_from_directory(app_path)
    except ValueError as exc:
        # The packer refuses when git ignores every file in the directory, naming the
        # paths and the deciding rule. Surfaced as a CLI error rather than a traceback.
        error_exit(str(exc))


# ── Group ─────────────────────────────────────────────────────────────────────


@click.group("apps")
def apps_group():
    """
    Deploy and manage BioEngine Ray Serve applications.

    BioEngine applications are Ray Serve classes packaged as Hypha artifacts.
    They run on BioEngine workers (remote GPU/CPU clusters) and expose services
    for model inference, training, data exploration, or custom processing.

    \b
    Typical workflow:
      bioengine apps upload ./my-app/
      bioengine apps run <artifact-id>
      bioengine apps list
      bioengine apps status <app-id>
      bioengine apps logs <app-id>
      bioengine apps stop <app-id>

    All commands require a BioEngine worker service ID. Set it once:
      export BIOENGINE_WORKER_SERVICE_ID=my-workspace/bioengine-worker
      export HYPHA_TOKEN=<your-token>
    """


# ── validate ──────────────────────────────────────────────────────────────────


@apps_group.command("validate")
@click.argument("app_dir", metavar="APP_DIR")
def validate(app_dir):
    """
    Validate a local BioEngine app directory's manifest.yaml.

    Runs the v0.6.0 manifest validator locally — checks for required fields,
    rejects legacy ``deployments:`` lists with a migration hint, and verifies
    that ``entry:`` matches ``package.module:ClassName``.

    Offline: it opens no connection, so it cannot tell you whether ``id`` is
    already taken in the workspace you upload to. The success output says so.

    \b
    Examples:
      bioengine apps validate ./my-app/
    """
    app_path = Path(app_dir).resolve()
    if not app_path.is_dir():
        error_exit(f"'{app_dir}' is not a directory.")

    manifest_path = app_path / "manifest.yaml"
    if not manifest_path.exists():
        error_exit(f"No manifest.yaml found in '{app_dir}'.")

    manifest = _validate_manifest_or_exit(manifest_path)
    app_id = manifest.get("id")

    click.echo(f"OK: {manifest_path} is a valid v0.6.0 BioEngine app manifest.")
    click.echo(
        f"\nChecked locally: structure, required fields, and `entry`.\n"
        f"NOT checked: whether the id '{app_id}' is free in the workspace you upload to. "
        f"This command opens no connection, so it cannot know. Upload resolves the id "
        f"against the WHOLE workspace, not just the application collection, and what "
        f"happens next depends on what already holds it there.\n"
        f"If an APPLICATION holds '{app_id}', `bioengine apps upload` refuses the bundle "
        f"unless the manifest version is higher than every version that id already "
        f"carries — and if the lineage is not yours, the id itself is what has to change.\n"
        f"If something that is NOT an application holds it — a dataset, a model — whether "
        f"the upload is refused depends on the WORKER you upload to: a worker at "
        f"{_FIRST_REFUSING_WORKER} or later refuses outright, at any manifest version, and "
        f"leaves the artifact alone. A worker at or below {_LAST_DELETING_WORKER} DELETES "
        f"that artifact and recreates it as an app. This command is offline, so it cannot "
        f"tell which you have: run `bioengine call <worker-service-id> get_status` and read "
        f"bioengine_version.\n"
        f"So `bioengine apps list` does not settle this on its own: it shows only the "
        f"application collection. The ids from `bioengine apps status` are APPLICATION ids "
        f"of running deployments, a different namespace again: an id absent there can "
        f"still be taken as an artifact."
    )


# ── upload ─────────────────────────────────────────────────────────────────────


@apps_group.command("upload")
@click.argument("app_dir", metavar="APP_DIR")
@click.option(
    "--public",
    is_flag=True,
    default=False,
    help="Make the uploaded artifact publicly readable (accessible without a token).",
)
@add_worker_options
def upload(app_dir, public, worker_service_id, token, server_url):
    """
    Upload a local BioEngine app directory to Hypha artifact storage.

    APP_DIR must contain a manifest.yaml and at least one Python deployment file.
    Uploads the files in the directory, skipping __pycache__, .git, and anything
    git ignores. Each git-ignored file is logged with the rule that excluded it;
    __pycache__ and .git are dropped without a log line. Filtering by git applies
    only inside a work tree. The artifact ID is printed on success — use it with
    `bioengine apps run`.

    \b
    Expected directory structure (v0.6.0 manifest format):
      my-app/
        manifest.yaml       (required: id, name, type: ray-serve,
                                       format_version: 0.6.0, entry)
        my_app/             (Python package — the only thing shipped to replicas)
          __init__.py
          deployment.py     (@bioengine.app class)
        README.md           (optional)

    \b
    Examples:
      bioengine apps upload ./my-app/
      bioengine apps upload ./my-pipeline/ --public
    """
    server_url, worker_service_id, token = require_worker(
        worker_service_id, token, server_url
    )
    app_path = Path(app_dir).resolve()

    if not app_path.is_dir():
        error_exit(f"'{app_dir}' is not a directory.")

    manifest_path = app_path / "manifest.yaml"
    if not manifest_path.exists():
        error_exit(
            f"No manifest.yaml found in '{app_dir}'.",
            "Every BioEngine app must have a manifest.yaml. "
            "See `bioengine apps --help` for the required structure.",
        )

    _validate_manifest_or_exit(manifest_path)

    async def _run():
        # Build file list (name, content, type)
        files = _pack_app_directory_or_exit(app_path)

        click.echo(f"Uploading {len(files)} file(s) from '{app_path.name}'...")

        try:
            worker = await connect_worker(server_url, worker_service_id, token)
            artifact_id = await worker.upload_app(files=files)
        except Exception as exc:
            error_exit(f"Upload failed: {exc}")

        click.echo(f"Uploaded. Artifact ID: {artifact_id}")
        click.echo(f"\nTo deploy: bioengine apps run {artifact_id}")

    asyncio.run(_run())


# ── run ───────────────────────────────────────────────────────────────────────


@apps_group.command("run")
@click.argument("artifact_id")
@click.option(
    "--app-id",
    "application_id",
    default=None,
    metavar="ID",
    help=(
        "Custom application instance ID. "
        "If omitted, a random unique ID is generated. "
        "Provide the same ID as a running app to update it in-place."
    ),
)
@click.option(
    "--version",
    default=None,
    metavar="VERSION",
    help="Specific artifact version to deploy. Default: latest.",
)
@click.option(
    "--no-gpu",
    "disable_gpu",
    is_flag=True,
    default=False,
    help="Disable GPU usage even if the worker has GPUs available.",
)
@click.option(
    "--env",
    "env_vars",
    multiple=True,
    metavar="KEY=VALUE",
    help=(
        "Environment variable to pass to the deployment "
        "(e.g. --env DEBUG=true). Repeat for multiple variables. "
        "Prefix with _ to mark as secret (hidden in status output). "
        "Note: use --hypha-token to pass HYPHA_TOKEN — --env HYPHA_TOKEN=... is overwritten "
        "by --hypha-token."
    ),
)
@click.option(
    "--hypha-token",
    "hypha_token",
    default=None,
    metavar="TOKEN",
    help=(
        "Hypha token to inject into the deployment as the HYPHA_TOKEN environment variable. "
        "Required for apps that connect back to Hypha (artifact access, dataset streaming, etc.). "
        "Default: no token for a new app, and an app that is updated keeps the one it "
        "has. Pass 'same' to give the app the token of this command (--token / "
        "HYPHA_TOKEN), or '' to also clear the token of an app that is updated."
    ),
)
@add_worker_options
def run_app(
    artifact_id,
    application_id,
    version,
    disable_gpu,
    env_vars,
    hypha_token,
    worker_service_id,
    token,
    server_url,
):
    """
    Deploy a BioEngine application from artifact storage.

    ARTIFACT_ID is the artifact identifier returned by `bioengine apps upload`
    (e.g. 'my-workspace/my-app'). The app is deployed asynchronously on the
    BioEngine worker; check status with `bioengine apps status <app-id>`.

    Apps that connect back to Hypha (to access artifacts, datasets, or other
    services) need HYPHA_TOKEN set inside the Ray actor. Without --hypha-token a
    new app gets no token. '--hypha-token same' gives it the token this command
    uses, and '--hypha-token TOKEN' any other one.

    \b
    Examples:
      bioengine apps run my-workspace/my-app
      bioengine apps run my-workspace/my-app --app-id production-v1
      bioengine apps run my-workspace/my-app --no-gpu --env DEBUG=true
      bioengine apps run my-workspace/my-app --hypha-token same
    """
    server_url, worker_service_id, token = require_worker(
        worker_service_id, token, server_url
    )

    hypha_token = _resolve_app_token(hypha_token, token, bool(application_id))

    # Parse KEY=VALUE env vars
    parsed_env: dict = {}
    for kv in env_vars:
        if "=" not in kv:
            error_exit(f"Invalid --env value '{kv}': must be KEY=VALUE format.")
        k, v = kv.split("=", 1)
        parsed_env[k] = v

    async def _run():
        try:
            worker = await connect_worker(server_url, worker_service_id, token)
            run_kwargs = {
                "artifact_id": artifact_id,
                "disable_gpu": disable_gpu,
            }
            if hypha_token is not None:
                run_kwargs["hypha_token"] = hypha_token
            if application_id:
                run_kwargs["application_id"] = application_id
            if version:
                run_kwargs["version"] = version
            if parsed_env:
                run_kwargs["application_env_vars"] = {"*": parsed_env}

            deployed = await worker.deploy_app(**run_kwargs)
        except Exception as exc:
            error_exit(f"Deployment failed: {exc}")

        deployed_id = deployed["application_id"]
        click.echo(
            f"Deployment started. Application ID: {deployed_id} "
            f"(version {deployed['version']})"
        )
        if deployed["version_source"] == "inherited":
            click.echo(
                f"Note: no --version was given, so this redeployed the version "
                f"'{deployed['version']}' that application '{deployed_id}' was "
                f"already running. Pass --version to roll forward."
            )
        click.echo(f"\nCheck status:  bioengine apps status {deployed_id}")
        click.echo(f"View logs:     bioengine apps logs {deployed_id}")
        click.echo(f"Stop:          bioengine apps stop {deployed_id}")

    asyncio.run(_run())


# ── list ──────────────────────────────────────────────────────────────────────


@apps_group.command("list")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
@add_worker_options
def list_apps(as_json, worker_service_id, token, server_url):
    """
    List all available BioEngine application artifacts in the current workspace.

    Shows artifacts that have been uploaded (via `bioengine apps upload`) but
    not necessarily deployed. Use `bioengine apps status` to see running apps.

    \b
    Examples:
      bioengine apps list
      bioengine apps list --json
    """
    server_url, worker_service_id, token = require_worker(
        worker_service_id, token, server_url
    )

    async def _run():
        try:
            worker = await connect_worker(server_url, worker_service_id, token)
            result = await worker.list_apps()
        except Exception as exc:
            error_exit(f"Failed to list applications: {exc}")

        if as_json:
            print_json(result)
            return

        # result is Dict[str, List[str]]: {artifact_id: [files...]} or similar
        if isinstance(result, dict):
            artifacts = list(result.keys())
        elif isinstance(result, list):
            artifacts = result
        else:
            artifacts = [str(result)]

        if not artifacts:
            click.echo("No application artifacts found in this workspace.")
            return

        click.echo(f"\n{len(artifacts)} artifact(s):\n")
        for art_id in artifacts:
            click.echo(f"  {art_id}")

        click.echo(f"\nDeploy one:  bioengine apps run <artifact-id>")

    asyncio.run(_run())


# ── status ────────────────────────────────────────────────────────────────────


@apps_group.command("status")
@click.argument("app_ids", nargs=-1, metavar="APP_ID...")
@click.option(
    "--logs",
    "logs_tail",
    default=10,
    show_default=True,
    metavar="N",
    help=(
        "Number of log lines to show per replica. Use -1 for the whole stream "
        "(reads the entire log file, so it can be slow; at most 4 MiB per stream "
        "comes back and it says so when it trims), 0 for none, or a positive "
        "count; anything below -1 is refused from worker 0.16.172 and "
        "answered with a 500 in both streams by an older one. What the two "
        "special values MEAN is the worker's behaviour and not this CLI's, so "
        "it depends on the version you are talking to: 0 means no lines from "
        "worker 0.16.164 and about a thousand of them before it, and -1 means "
        "the whole stream from 0.16.166 and the OLDEST 64 KiB before it."
    ),
)
@click.option("--json", "as_json", is_flag=True, help="Output full status as JSON.")
@add_worker_options
def status(app_ids, logs_tail, as_json, worker_service_id, token, server_url):
    """
    Show status of deployed BioEngine applications.

    If APP_ID(s) are given, show status for those specific deployments.
    If no APP_ID is given, show status for all running deployments.

    \b
    Examples:
      bioengine apps status
      bioengine apps status my-app-id-123
      bioengine apps status app-a app-b --json
    """
    server_url, worker_service_id, token = require_worker(
        worker_service_id, token, server_url
    )

    async def _run():
        try:
            worker = await connect_worker(server_url, worker_service_id, token)
            ids = list(app_ids) if app_ids else None
            result = await worker.get_app_status(
                application_ids=ids,
                logs_tail=logs_tail,
            )
        except Exception as exc:
            error_exit(f"Failed to get application status: {exc}")

        if as_json:
            print_json(result)
            return

        _print_status(result)

    asyncio.run(_run())


def _print_status(result) -> None:
    """Pretty-print application status."""
    if not result:
        click.echo("No running applications.")
        return

    # If a single app was queried, result may be a single dict
    if isinstance(result, dict) and "status" in result:
        result = {"single": result}

    if isinstance(result, dict):
        for app_id, app_info in result.items():
            _print_single_status(app_id, app_info)
    else:
        click.echo(str(result))


def _print_single_status(app_id: str, info: dict) -> None:
    click.echo(f"\n{'─'*60}")
    click.echo(f"  Application: {app_id}")
    click.echo(f"  Status:      {info.get('status', 'unknown')}")

    artifact = info.get("artifact_id", info.get("artifact", ""))
    if artifact:
        click.echo(f"  Artifact:    {artifact}")

    deployments = info.get("deployments", {})
    if deployments:
        click.echo(f"  Deployments:")
        for dep_name, dep_info in deployments.items():
            dep_status = (
                dep_info.get("status", "?") if isinstance(dep_info, dict) else dep_info
            )
            click.echo(f"    [{dep_name}]  {dep_status}")

    if deployments:
        click.echo(f"\n  Recent logs:")
        for dep_name, dep_info in deployments.items():
            click.echo(f"    [{dep_name}]")
            _echo_deployment_logs(dep_info, indent="      ")


# ── logs ──────────────────────────────────────────────────────────────────────


@apps_group.command("logs")
@click.argument("app_id")
@click.option(
    "--tail",
    "-n",
    default=100,
    show_default=True,
    metavar="N",
    help=(
        "Number of log lines to retrieve. Use -1 for the whole stream (reads the "
        "entire log file, so it can be slow; at most 4 MiB per stream comes back "
        "and it says so when it trims), 0 for none, or a positive count; "
        "anything below -1 is refused from worker 0.16.172 and answered with "
        "a 500 in both streams by an older one. What the two "
        "special values MEAN is the worker's behaviour and not this CLI's, so "
        "it depends on the version you are talking to: 0 means no lines from "
        "worker 0.16.164 and about a thousand of them before it, and -1 means "
        "the whole stream from 0.16.166 and the OLDEST 64 KiB before it."
    ),
)
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
@add_worker_options
def logs(app_id, tail, as_json, worker_service_id, token, server_url):
    """
    Show logs for a deployed BioEngine application.

    APP_ID is the application instance ID returned when the app was deployed.

    \b
    Examples:
      bioengine apps logs my-app-id-123
      bioengine apps logs my-app-id-123 --tail 200
    """
    server_url, worker_service_id, token = require_worker(
        worker_service_id, token, server_url
    )

    async def _run():
        try:
            worker = await connect_worker(server_url, worker_service_id, token)
            result = await worker.get_app_status(
                application_ids=[app_id],
                logs_tail=tail,
                # Defaults to 0, which omits replica LOGS but still reports
                # every abnormal death_cause. Asking for 1 is what adds the
                # dead replica's stdout/stderr, which is where a Python
                # traceback lives — the cause alone names Ray's exit reason
                # (SYSTEM_ERROR), not the exception the replica raised.
                n_previous_replica=1,
            )
        except Exception as exc:
            error_exit(f"Failed to get logs for '{app_id}': {exc}")

        if as_json:
            print_json(result)
            return

        # Extract and print logs from status result
        if isinstance(result, dict):
            # Single-app result may be nested
            app_info = result.get(app_id, result)
            _print_logs(app_id, app_info)
        else:
            click.echo(str(result))

    asyncio.run(_run())


def _print_logs(app_id: str, info: dict) -> None:
    click.echo(f"Logs for '{app_id}':")
    deployments = info.get("deployments", {})
    if not deployments:
        click.echo(info.get("message") or "No deployments to show logs for.")
        return

    for dep_name, dep_info in deployments.items():
        click.echo(f"\n--- {dep_name} ---")
        _echo_deployment_logs(dep_info)


def _echo_deployment_logs(dep_info: dict, indent: str = "") -> None:
    """Print one deployment's replica logs from ``deployments.<name>.logs``.

    That field is a mapping of replica id to its ``stdout``/``stderr`` lines,
    already tailed to the requested number by the worker — so everything fetched
    is printed, and the caller's line count means what it says. Iterating it
    rather than the deployment's ``replicas`` is deliberate: the map keys
    recently dead replicas too, which the live replica list does not contain.
    ``apps logs`` passes ``n_previous_replica > 0`` and so gets their LOGS;
    ``apps status`` does not, because it fetches on every invocation and the logs
    are the expensive half. The death CAUSE is not: every dead actor is fetched
    in one state-API query regardless of how many there are, so ``apps status``
    reports an abnormal death — for every such replica — without its logs.

    Replicas stopped deliberately are not listed here at all. They arrive as a
    count in the deployment's ``deliberately_stopped_replicas`` field, printed
    above the per-replica lines.

    The field is *absent* rather than empty when the caller may not read it, so
    the withheld case must not print the same thing as "nothing logged yet".
    """
    if "logs" not in dep_info:
        click.echo(
            f"{indent}Logs withheld: reading replica logs requires worker admin "
            "rights or membership of this application's authorized_users."
        )
        return

    logs = dep_info["logs"] or {}
    if "error" in logs:
        click.echo(f"{indent}Log retrieval failed: {logs['error']}")
        return

    printed = False
    if dep_info.get("death_causes_unavailable"):
        # Otherwise a failed GCS query is indistinguishable from a healthy deployment: both
        # print no death lines. An empty answer and an unanswered question are different.
        click.echo(f"{indent}[deaths unavailable: the death-cause query failed]")
        printed = True
    stopped = dep_info.get("deliberately_stopped_replicas")
    if stopped:
        click.echo(
            f"{indent}{stopped} replica(s) stopped deliberately (scale-down or redeploy); "
            "not shown."
        )
        printed = True
    for replica_id, streams in logs.items():
        # Defensive, and the reason is worth stating: the count above used to be delivered
        # INSIDE this map as a bare int, and `streams.get(...)` on it raised AttributeError and
        # took the whole command down. It is lifted to a sibling field now, but a worker on an
        # older build still returns the old shape, and a status command must not crash on it.
        if not isinstance(streams, dict):
            continue
        if "death_cause" in streams and not streams["death_cause"]:
            # A dead replica whose cause Ray no longer holds. `if cause:` alone skipped
            # it entirely, so the replica that died left NO trace in the output at all —
            # indistinguishable from a deployment where nothing had died. The presence of
            # the key is what marks a dead replica; its value is what Ray could still tell
            # us, and "we know it died, we no longer know why" is a different statement
            # from silence.
            click.echo(
                f"{indent}[{replica_id}] died: cause unknown (no longer held by Ray)"
            )
            printed = True
        cause = streams.get("death_cause")
        if cause:
            # A replica killed mid-request writes no traceback, so its streams
            # just stop; the reason is only in this field. First line only —
            # Ray's OOM text runs to kilobytes and `--json` still has it whole.
            message = (cause.get("message") or "").strip().splitlines()
            click.echo(
                f"{indent}[{replica_id}] died: {cause.get('reason') or 'UNKNOWN'}"
                + (f" — {message[0]}" if message else "")
            )
            printed = True
        for stream in ("stdout", "stderr"):
            lines = streams.get(stream) or []
            if isinstance(lines, str):
                lines = lines.splitlines()
            if not lines:
                continue
            click.echo(f"{indent}[{replica_id}] {stream}")
            for line in lines:
                click.echo(f"{indent}  {line}")
            printed = True

    if not printed:
        click.echo(f"{indent}No logs recorded yet.")


# ── stop ──────────────────────────────────────────────────────────────────────


#: Indirection so a test can advance the clock without waiting. Named rather than patching the
#: `time` module globally, which would reach every other user of it in the same process.
def _monotonic() -> float:
    return time.monotonic()


async def _sleep(seconds: float) -> None:
    """Seam beside _monotonic: patching the clock alone still leaves the real sleeps."""
    await asyncio.sleep(seconds)


@apps_group.command("stop")
@click.argument("app_id")
@click.option(
    "--yes",
    "-y",
    is_flag=True,
    default=False,
    help="Skip confirmation prompt.",
)
@click.option(
    "--wait/--no-wait",
    default=True,
    show_default=True,
    help="Wait until the worker reports the application gone before returning.",
)
@click.option(
    "--timeout",
    type=float,
    # The worker's own budget, not a round number chosen here. A CLI that gives up before the
    # worker is required to is worse than the bug this command fixes: the manager records a
    # MEASURED 60.09 s `serve.delete` on a Kubernetes site plus a confirmation window after it,
    # so a 60 s default would turn an ordinary slow teardown into a reported failure on exactly
    # the slow path this wait exists for. Imported rather than copied so the two cannot drift.
    default=float(APP_TEARDOWN_BUDGET_SECONDS),
    show_default=True,
    help="Seconds to wait for the application to disappear when --wait is set.",
)
@add_worker_options
def stop(app_id, yes, wait, timeout, worker_service_id, token, server_url):
    """
    Stop and remove a deployed BioEngine application.

    APP_ID is the application instance ID. This operation is irreversible —
    the running application will be stopped and its resources released.
    The artifact in storage is NOT deleted.

    \b
    Examples:
      bioengine apps stop my-app-id-123
      bioengine apps stop my-app-id-123 --yes
    """
    server_url, worker_service_id, token = require_worker(
        worker_service_id, token, server_url
    )

    if not yes:
        click.confirm(f"Stop application '{app_id}'?", abort=True)

    async def _run():
        try:
            worker = await connect_worker(server_url, worker_service_id, token)
            await worker.stop_app(application_id=app_id)
        except Exception as exc:
            error_exit(f"Failed to stop application '{app_id}': {exc}")

        # stop_app returns as soon as the undeployment is SCHEDULED -- it creates a task and
        # returns, as its own docstring says. Printing "stopped." here would be a claim the
        # command never checked, and the next call a caller makes (delete_app_version) refuses
        # with "currently deployed", which reads as the stop having failed.
        if not wait:
            click.echo(
                f"Stop requested for application '{app_id}'. The worker undeploys "
                "asynchronously, so it may still be shutting down; this command did not wait "
                "and is not reporting whether it finished. Check with "
                f"`bioengine apps status {app_id}`."
            )
            return

        deadline = _monotonic() + timeout
        last_status = None
        while True:
            try:
                # This poll reads one key, `status`, so it asks for the smallest log tail it
                # can rather than the default 30 per stream per replica. At the 180s default
                # that is up to ninety reads for one stop, none of which anything looks at.
                #
                # **1, NOT 0 -- and deliberately so even though 0 now works.** A worker
                # carrying the `logs_tail == 0` short-circuit returns no log lines for 0,
                # which is what this poll wants. An OLDER worker does not: it forwards the
                # value to Ray's log agent, which computes
                # `lines = request.lines if request.lines else 1000`, so a falsy value
                # becomes ONE THOUSAND lines -- about 33x the default this is trying to
                # reduce. Measured against ray 2.55.1: tail=30 -> 30 lines, tail=0 -> 1000,
                # tail=-1 -> everything.
                #
                # This CLI talks to whatever worker is deployed, which is routinely older
                # than the CLI, so 0 here would be fast against a new worker and 33x worse
                # against an old one. 1 costs one line per stream and is correct against
                # both. Revisit only when no supported worker predates that short-circuit.
                result = await worker.get_app_status(
                    application_ids=[app_id], logs_tail=1
                )
            except Exception as exc:
                error_exit(
                    f"Stop was requested for '{app_id}', but its status could not be read "
                    f"afterwards, so whether it finished is unknown: {exc}"
                )
            entry = (result or {}).get(app_id)
            # The worker returns a simplified {"status": "NOT_RUNNING", ...} for an application
            # it no longer has, rather than omitting the key -- so absence and NOT_RUNNING both
            # mean gone, and anything else means it is still there.
            last_status = (entry or {}).get("status")
            if entry is None or last_status == "NOT_RUNNING":
                click.echo(f"Application '{app_id}' stopped.")
                return
            if _monotonic() >= deadline:
                break
            await _sleep(min(2.0, max(0.1, timeout / 20)))

        # Deliberately NOT "retry with a longer --timeout": by the time the user reads this the
        # app has usually gone, and `stop_app` refuses an application the worker no longer has
        # ("is not currently deployed"). The advice would therefore fail precisely when the stop
        # had in fact succeeded. Point at the read-only command, which answers in both cases.
        error_exit(
            f"Stop was requested for application '{app_id}' and accepted, but after "
            f"{timeout:g}s the worker still reports it as "
            f"{last_status or 'present'}. It may still be shutting down. This command is NOT "
            "reporting it as stopped, because it was not observed to stop. Check with "
            f"`bioengine apps status {app_id}`: if the worker no longer has the application, "
            "the stop finished. Re-running `apps stop` does not extend this wait — it either "
            "schedules a second undeployment of an application that is already shutting down, "
            "or is refused outright once the worker no longer has it."
        )

    asyncio.run(_run())


# ── deploy (combined upload + run convenience command) ─────────────────────────


@apps_group.command("deploy")
@click.argument("app_dir", metavar="APP_DIR")
@click.option(
    "--app-id",
    "application_id",
    default=None,
    metavar="ID",
    help="Custom application instance ID. Default: auto-generated.",
)
@click.option("--no-gpu", "disable_gpu", is_flag=True, default=False)
@click.option(
    "--env",
    "env_vars",
    multiple=True,
    metavar="KEY=VALUE",
    help=(
        "Environment variable for the deployment (repeat for multiple). "
        "Note: use --hypha-token to pass HYPHA_TOKEN — --env HYPHA_TOKEN=... is overwritten "
        "by --hypha-token."
    ),
)
@click.option(
    "--hypha-token",
    "hypha_token",
    default=None,
    metavar="TOKEN",
    help=(
        "Hypha token to inject into the deployment as the HYPHA_TOKEN environment variable. "
        "Required for apps that connect back to Hypha (artifact access, dataset streaming, etc.). "
        "Default: no token for a new app, and an app that is updated keeps the one it "
        "has. Pass 'same' to give the app the token of this command (--token / "
        "HYPHA_TOKEN), or '' to also clear the token of an app that is updated."
    ),
)
@add_worker_options
def deploy(
    app_dir,
    application_id,
    disable_gpu,
    env_vars,
    hypha_token,
    worker_service_id,
    token,
    server_url,
):
    """
    Upload and immediately deploy a local BioEngine app directory.

    Combines `bioengine apps upload` and `bioengine apps run` into one step.
    APP_DIR must contain a manifest.yaml and at least one Python deployment file.
    The version from manifest.yaml is what gets deployed, so pointing --app-id at
    an already-running application rolls it forward to the newly uploaded code.

    Apps that connect back to Hypha (to access artifacts, datasets, or other
    services) need HYPHA_TOKEN set inside the Ray actor. Without --hypha-token a
    new app gets no token. '--hypha-token same' gives it the token this command
    uses, and '--hypha-token TOKEN' any other one.

    \b
    Examples:
      bioengine apps deploy ./my-app/
      bioengine apps deploy ./my-pipeline/ --app-id pipeline-v1 --no-gpu
      bioengine apps deploy ./my-app/ --hypha-token same
    """
    server_url, worker_service_id, token = require_worker(
        worker_service_id, token, server_url
    )
    app_path = Path(app_dir).resolve()

    if not app_path.is_dir():
        error_exit(f"'{app_dir}' is not a directory.")

    manifest_path = app_path / "manifest.yaml"
    if not manifest_path.exists():
        error_exit(
            f"No manifest.yaml found in '{app_dir}'.",
            "Every BioEngine app must have a manifest.yaml.",
        )

    manifest = _validate_manifest_or_exit(manifest_path)
    manifest_version = manifest.get("version")

    hypha_token = _resolve_app_token(hypha_token, token, bool(application_id))

    parsed_env: dict = {}
    for kv in env_vars:
        if "=" not in kv:
            error_exit(f"Invalid --env value '{kv}': must be KEY=VALUE format.")
        k, v = kv.split("=", 1)
        parsed_env[k] = v

    async def _run():
        # Upload
        files = _pack_app_directory_or_exit(app_path)

        click.echo(f"Uploading {len(files)} file(s) from '{app_path.name}'...")
        try:
            worker = await connect_worker(server_url, worker_service_id, token)
            artifact_id = await worker.upload_app(files=files)
        except Exception as exc:
            error_exit(f"Upload failed: {exc}")

        # manifest.yaml's version is optional, so it can genuinely be absent —
        # echoing the bare None read as a value the manifest had set to "None".
        version_label = (
            manifest_version if manifest_version else "unset in manifest.yaml"
        )
        click.echo(f"Uploaded. Artifact ID: {artifact_id} (version {version_label})")

        # Deploy
        click.echo(f"Deploying '{artifact_id}' (version {version_label})...")
        run_kwargs = {
            "artifact_id": artifact_id,
            "disable_gpu": disable_gpu,
            # Pin the version just uploaded. Without it, targeting a running
            # --app-id inherits that app's version, so this command would report
            # success while redeploying the code it just replaced.
            "version": manifest_version,
        }
        if hypha_token is not None:
            run_kwargs["hypha_token"] = hypha_token
        if application_id:
            run_kwargs["application_id"] = application_id
        if parsed_env:
            run_kwargs["application_env_vars"] = {"*": parsed_env}

        try:
            deployed = await worker.deploy_app(**run_kwargs)
        except Exception as exc:
            error_exit(f"Deployment failed (artifact was uploaded): {exc}")

        deployed_id = deployed["application_id"]
        # Defence-in-depth on this command's contract: it must deploy the code it
        # just uploaded, so an inherited version is an error here rather than the
        # provenance `apps run` treats it as. Not the common case — a version-less
        # manifest only uploads against a brand-new artifact, since
        # _enforce_version_increases rejects a falsy version once the artifact
        # exists, and a brand-new artifact has nothing running to inherit from.
        # The residual path is --app-id pointing at an app running a *different*
        # artifact.
        if deployed["version_source"] == "inherited":
            error_exit(
                f"Uploaded to '{artifact_id}', but the deployment inherited the "
                f"version '{deployed['version']}' that '{deployed_id}' was "
                f"already running — the code just uploaded is NOT deployed. "
                f"The redeploy of '{deployed['version']}' is already in flight.",
                "Set 'version' in manifest.yaml so this command can pin it.",
            )
        click.echo(
            f"Deployment started. Application ID: {deployed_id} "
            f"(version {deployed['version']})"
        )
        click.echo(f"\nCheck status:  bioengine apps status {deployed_id}")
        click.echo(f"View logs:     bioengine apps logs {deployed_id}")
        click.echo(f"Stop:          bioengine apps stop {deployed_id}")

    asyncio.run(_run())
