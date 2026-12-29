#!/usr/bin/env python3
"""
BioEngine Worker Command-Line Interface

Enterprise-grade command-line interface for deploying and managing BioEngine workers
across diverse computational environments. Supports HPC clusters with SLURM scheduling,
single-machine deployments, and external Ray cluster connections.

This module provides comprehensive configuration management, signal handling for graceful
shutdown, and structured logging for production deployments. It serves as the primary
entry point for BioEngine worker services in both development and production environments.

Key Features:
- Multi-environment deployment support (SLURM, single-machine, external clusters)
- Automatic data server detection for scientific dataset access
- HTTP-based dataset streaming for deployed applications
- Comprehensive command-line argument parsing with validation
- Graceful shutdown handling with signal management
- Structured logging with file output and debug modes
- Production-ready error handling and cleanup procedures
- Hypha server integration with authentication management

Usage:
    python -m bioengine.worker --mode slurm --admin-users admin@institution.edu
    python -m bioengine.worker --mode single-machine --head-num-cpus 2 --debug
    python -m bioengine.worker --mode external-cluster --server-url https://custom.hypha.io

Authentication:
    The Hypha token is taken from --token-file, then --token, then the
    HYPHA_TOKEN environment variable; with none of them the worker prompts for
    an interactive login. Unattended deployments should use --token-file or
    HYPHA_TOKEN — a token given with --token is world-readable in
    /proc/<pid>/cmdline for as long as the worker runs.

Example Deployment:
    # SLURM HPC environment with custom configuration
    python -m bioengine.worker \\
        --mode slurm \\
        --admin-users admin@institution.edu researcher@institution.edu \\
        --workspace-dir /shared/bioengine/workspace \\  # Will auto-detect data server here
        --max-workers 20 \\
        --default-num-gpus 2 \\
        --server-url https://hypha.aicell.io
        
    # To use with a dataset server (started separately)
    # 1. Start a datasets server in one terminal:
    #    python -m bioengine.datasets --data-dir /path/to/datasets --workspace-dir /shared/bioengine/workspace
    # 2. Start the worker with the same workspace directory to auto-detect the server:
    #    python -m bioengine.worker --mode single-machine --head-num-cpus 2 --workspace-dir /shared/bioengine/workspace

Author: BioEngine Development Team
License: MIT
"""

import argparse
import asyncio
import json
import os
import shlex
import signal
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from bioengine.worker.private_start import take_credentials

# Before the worker is imported: this may start the process once more.
_credentials = take_credentials() if __name__ == "__main__" else None

from bioengine.worker import BioEngineWorker


def create_parser() -> argparse.ArgumentParser:
    """
    Create and configure the comprehensive argument parser for BioEngine worker.

    Sets up command-line argument parsing with detailed help text, validation,
    and organized argument groups for different configuration categories.
    Provides extensive customization options for all deployment environments.

    Returns:
        Configured ArgumentParser instance with all BioEngine worker options

    Argument Groups:
        - Core Options: Basic worker configuration (mode, users, directories)
        - Hypha Options: Server connection and authentication settings
        - Ray Cluster Options: Cluster management and networking configuration
        - SLURM Job Options: HPC-specific deployment parameters
        - Ray Autoscaler Options: Autoscaling behavior and resource limits
    """
    parser = argparse.ArgumentParser(
        description="BioEngine Worker - Enterprise AI Model Deployment Platform",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # SLURM HPC deployment with autoscaling
  %(prog)s --mode slurm --max-workers 10 --admin-users admin@institution.edu

  # Single-machine development deployment
  # (--head-num-cpus is required in this mode: the head node runs the tasks)
  %(prog)s --mode single-machine --head-num-cpus 2 --debug --workspace-dir ./workspace

  # Connect to existing Ray cluster
  %(prog)s --mode external-cluster --head-node-address 10.0.0.100

  # Authenticate from a mounted secret instead of the command line
  %(prog)s --mode external-cluster --token-file /var/run/secrets/hypha/token

For detailed documentation, visit: https://github.com/aicell-lab/bioengine
""",
    )

    # Core configuration options
    core_group = parser.add_argument_group("Core Options", "Basic worker configuration")
    core_group.add_argument(
        "--mode",
        type=str,
        choices=["single-machine", "slurm", "external-cluster"],
        required=True,
        metavar="MODE",
        help="Deployment mode: 'single-machine' for local Ray cluster, "
        "'slurm' for HPC clusters with SLURM job scheduling, 'external-cluster' for connecting "
        "to an existing Ray cluster",
    )
    core_group.add_argument(
        "--admin-users",
        type=str,
        nargs="+",
        metavar="EMAIL",
        help="Space-separated list of user emails/IDs with administrative privileges for "
        "worker management. If not specified, defaults to the authenticated user from "
        "Hypha login. The users named here can never lose admin permissions on a running "
        "worker. Demoting one takes two steps: drop it from this flag and restart, which "
        "stops it being a starting user, then call 'remove_admin_user' for it. The restart "
        "alone does not revoke it — the persisted admin list overrides this flag and still "
        "carries it. SECURITY: '*' is no "
        "longer honoured and is dropped with a warning at startup. It used to make every "
        "caller that can reach the Hypha server a full admin, including unauthenticated "
        "anonymous ones, because the worker service is public — arbitrary Python on this "
        "deployment via 'run_code', 'deploy_app' or 'upload_app', and destruction via "
        "'stop_worker' or 'stop_all_apps'. Name the admins instead, or use "
        "--enable-access-requests so they can ask.",
    )
    core_group.add_argument(
        "--enable-access-requests",
        action="store_true",
        help="Let non-admins ask to become an admin of this worker. Adds "
        "'request_admin_access' and 'get_admin_access_request' to the worker's public "
        "Hypha service, plus 'list_access_requests' and 'resolve_access_request' for "
        "admins. One request per account, keyed on email; a denial stays in place until "
        "an admin clears it. Off by default: turning it on puts a method on a public "
        "service that any logged-in caller on the Hypha server can invoke.",
    )
    core_group.add_argument(
        "--no-location-lookup",
        action="store_false",
        dest="location_lookup",
        help="Do not ask public web services (ipwho.is, then others) for the region of "
        "this computer. The worker then reports no location. By default it asks once "
        "at the start, and again until it gets an answer.",
    )
    core_group.add_argument(
        "--service-visibility",
        type=str,
        choices=["public", "protected"],
        default="public",
        metavar="VISIBILITY",
        help="Hypha visibility of the worker service: 'public' (default) or 'protected'. "
        "A public worker is listed to every client of the Hypha server, including "
        "anonymous ones, and anyone can call its read-only methods such as 'get_status' "
        "and 'get_app_status'. A protected worker is visible and callable only by "
        "members of its own workspace, which suits an internal worker. That limit "
        "applies to every method, so under 'protected' an --admin-users entry who is "
        "not a workspace member cannot control the worker, and --enable-access-requests "
        "only reaches workspace members. It also refuses a tokenless call to "
        "'get_status', so a startup or liveness probe that curls it without a token "
        "fails: switch the probe to the heartbeat file or give it a token first. "
        "Deployed apps register their own services, which stay public; their callers "
        "are limited by each app's authorized_users.",
    )
    core_group.add_argument(
        "--workspace-dir",
        type=str,
        metavar="PATH",
        help="Directory for worker workspace, temporary files, and Ray data storage. "
        "Also used to detect running data servers for dataset access. "
        "Should be accessible across worker nodes in distributed deployments.",
    )
    core_group.add_argument(
        "--ray-workspace-dir",
        type=str,
        metavar="PATH",
        help="Directory for Ray cluster workspace when connecting to an external Ray cluster. "
        "Only used in 'external-cluster' mode. This allows the remote Ray cluster to use "
        "a different workspace directory than the local machine. If not specified, uses the "
        "same directory as --workspace-dir. Not applicable for 'single-machine' or 'slurm' modes.",
    )
    core_group.add_argument(
        "--startup-applications",
        type=str,
        nargs="+",
        metavar="JSON",
        help="List of applications to deploy automatically during worker startup. "
        "Each element should be a JSON string with deployment configuration. "
        'Example: \'{"artifact_id": "my_model", "application_id": "my_app"}\'',
    )
    core_group.add_argument(
        "--monitoring-interval-seconds",
        type=int,
        metavar="SECONDS",
        help="Interval in seconds for worker status monitoring and health checks. "
        "Lower values provide faster response but increase overhead.",
    )
    core_group.add_argument(
        "--dashboard-url",
        type=str,
        metavar="URL",
        help="Base URL of the BioEngine dashboard for worker management interfaces.",
    )
    core_group.add_argument(
        "--worker-name",
        type=str,
        metavar="NAME",
        help="Display name for the Hypha service registration. "
        "Defaults to 'BioEngine Worker'. Use this to distinguish multiple workers "
        "in the same workspace.",
    )
    core_group.add_argument(
        "--log-file",
        type=str,
        metavar="PATH",
        help="Path to the log file. If set to 'off', logging will only go to console. "
        "If not specified (None), a log file will be created in '<workspace_dir>/logs'. ",
    )
    core_group.add_argument(
        "--heartbeat-file",
        type=str,
        metavar="PATH",
        help="Path of the liveness heartbeat file the monitoring loop rewrites after "
        "every completed pass. Check it with 'python -m bioengine.heartbeat PATH', "
        "which exits non-zero once the loop has stopped completing passes and needs "
        "no network access. Defaults to 'bioengine_worker_heartbeat.json' in the "
        "system temporary directory, which is node-local; keep it off any network "
        "filesystem, including the workspace directory.",
    )
    core_group.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug-level logging for detailed troubleshooting and development. "
        "Increases log verbosity significantly.",
    )
    core_group.add_argument(
        "--graceful-shutdown-timeout",
        type=int,
        metavar="SECONDS",
        help="Timeout in seconds for graceful shutdown operations.",
    )

    # Hypha server connection options
    hypha_group = parser.add_argument_group(
        "Hypha Options", "Server connection and authentication"
    )
    hypha_group.add_argument(
        "--server-url",
        type=str,
        metavar="URL",
        help="URL of the Hypha server for service registration and remote access. "
        "Defaults to $BIOENGINE_SERVER_URL when unset. "
        "Used both by the worker itself and by deployed apps (HYPHA_SERVER_URL env "
        "var + ProxyDeployment's connection URL), so it must be reachable from every "
        "node hosting an app — including Ray worker pods.",
    )
    hypha_group.add_argument(
        "--workspace",
        type=str,
        metavar="NAME",
        help="Hypha workspace name for service isolation and organization. "
        "If not specified, uses the workspace associated with the authentication token.",
    )
    hypha_group.add_argument(
        "--token-file",
        type=str,
        metavar="PATH",
        help="Path to a file holding the Hypha authentication token. Preferred over "
        "--token for any unattended deployment: the value never reaches the process "
        "table, and it pairs directly with a mounted Kubernetes Secret.",
    )
    hypha_group.add_argument(
        "--token",
        type=str,
        metavar="TOKEN",
        help="Authentication token for Hypha server access. SECURITY: the value is "
        "world-readable in /proc/<pid>/cmdline for the lifetime of the process, so "
        "prefer --token-file or the HYPHA_TOKEN environment variable. Token sources "
        "in precedence order: --token-file, --token, HYPHA_TOKEN, interactive login. "
        "Recommend using a long-lived token for production deployments.",
    )
    hypha_group.add_argument(
        "--client-id",
        type=str,
        metavar="ID",
        help="Unique client identifier for Hypha connection. If not specified, "
        "an identifier will be generated automatically to ensure unique registration.",
    )

    # Ray cluster management options
    ray_cluster_group = parser.add_argument_group(
        "Ray Cluster Options", "Cluster networking and resource configuration"
    )
    ray_cluster_group.add_argument(
        "--head-node-address",
        type=str,
        metavar="ADDRESS",
        help="IP address of the Ray head node. For external-cluster mode, this specifies "
        "the cluster to connect to. If not set in other modes, uses the first available "
        "system IP address.",
    )
    ray_cluster_group.add_argument(
        "--head-node-port",
        type=int,
        metavar="PORT",
        help="Port for Ray head node and GCS (Global Control Service) server. "
        "Must be accessible from all worker nodes.",
    )
    ray_cluster_group.add_argument(
        "--node-manager-port",
        type=int,
        metavar="PORT",
        help="Port for Ray node manager services. Used for inter-node communication "
        "and coordination.",
    )
    ray_cluster_group.add_argument(
        "--object-manager-port",
        type=int,
        metavar="PORT",
        help="Port for Ray object manager service. Handles distributed object storage "
        "and transfer between nodes.",
    )
    ray_cluster_group.add_argument(
        "--redis-shard-port",
        type=int,
        metavar="PORT",
        help="Port for Redis sharding in Ray's internal metadata storage. "
        "Used for cluster state management.",
    )
    ray_cluster_group.add_argument(
        "--serve-port",
        type=int,
        metavar="PORT",
        help="Port for Ray Serve HTTP endpoint serving deployed models and applications. "
        "This is where model inference requests are handled.",
    )
    ray_cluster_group.add_argument(
        "--dashboard-port",
        type=int,
        metavar="PORT",
        help="Port for Ray dashboard web interface. Provides cluster monitoring "
        "and debugging capabilities.",
    )
    ray_cluster_group.add_argument(
        "--client-server-port",
        type=int,
        metavar="PORT",
        help="Port for Ray client server connections. Used by external Ray clients "
        "to connect to the cluster.",
    )
    ray_cluster_group.add_argument(
        "--head-num-cpus",
        type=int,
        metavar="COUNT",
        help="Number of CPU cores allocated to the head node for task execution. "
        "Set to 0 to reserve head node for coordination only. REQUIRED above 0 "
        "in --mode single-machine, where the head node is the only node that "
        "can run tasks; the default of 0 is refused there.",
    )
    ray_cluster_group.add_argument(
        "--head-num-gpus",
        type=int,
        metavar="COUNT",
        help="Number of GPU devices allocated to the head node for task execution. "
        "Typically 0 to reserve GPUs for worker nodes.",
    )
    ray_cluster_group.add_argument(
        "--head-memory-in-gb",
        type=int,
        metavar="GB",
        help="Memory allocation in GB for head node task execution. "
        "If not specified, Ray will auto-detect available memory. In SLURM mode the "
        "default is 70%% of the memory the head's job may use.",
    )
    ray_cluster_group.add_argument(
        "--head-object-store-memory-in-gb",
        type=float,
        metavar="GB",
        help="Shared memory in GB for the objects that Ray passes between processes on the "
        "head node. Objects beyond it are written to disk. If not specified, Ray decides "
        "by the memory of the whole machine; in SLURM mode the default is 10%% of the "
        "memory the head's job may use.",
    )
    ray_cluster_group.add_argument(
        "--head-memory-budget-fraction",
        type=float,
        metavar="FRACTION",
        help="Fraction of the host's total memory that --head-memory-in-gb plus the "
        "memory already held by other tenants of the same host may occupy before a "
        "warning is logged at startup. Default 0.9. Set to 0 to disable. The check "
        "only warns and never prevents the worker from starting.",
    )
    ray_cluster_group.add_argument(
        "--runtime-env-pip-cache-size-gb",
        type=int,
        metavar="GB",
        help="Size limit in GB for Ray runtime environment pip package cache. "
        "Larger cache improves environment setup time.",
    )
    ray_cluster_group.add_argument(
        "--runtime-env-setup-timeout-seconds",
        type=int,
        metavar="SECONDS",
        help="How long the installation of the packages of an application may take on one "
        "node. Ray ends a longer one, removes what is there and starts from nothing. "
        "Default 3600. Raise it where the connection is slow or packages are large.",
    )
    ray_cluster_group.add_argument(
        "--no-ray-cleanup",
        action="store_false",
        dest="force_clean_up",
        help="Skip cleanup of previous Ray cluster processes and data. "
        "Use with caution as it may cause port conflicts or resource issues.",
    )
    ray_cluster_group.add_argument(
        "--enable-container-runtime",
        action="store_true",
        help="Opt-in: allow apps declared with @bioengine.app(container_image=…) "
        "to run inside a prebuilt container image as their Ray Serve runtime "
        "(single-machine mode only). Requires a rootful worker with podman + "
        "nvidia-container-toolkit; the worker generates a podman-compatible CDI "
        "spec at startup for GPU passthrough. Pip remains the default runtime.",
    )

    # SLURM job configuration options (for HPC environments)
    slurm_job_group = parser.add_argument_group(
        "SLURM Job Options", "HPC job scheduling and worker deployment"
    )
    slurm_job_group.add_argument(
        "--image",
        type=str,
        metavar="IMAGE",
        help=f"Container image for SLURM worker jobs. Should include all required "
        f"dependencies and be accessible on compute nodes.",
    )
    slurm_job_group.add_argument(
        "--worker-workspace-dir",
        type=str,
        metavar="PATH",
        help="Workspace directory path mounted to worker containers in SLURM jobs. "
        "Must be accessible from compute nodes. Required for SLURM mode.",
    )
    slurm_job_group.add_argument(
        "--default-num-gpus",
        type=int,
        metavar="COUNT",
        help="Least number of GPU devices to request per SLURM worker job. A "
        "deployment that needs more gets more, one that needs fewer does not get fewer.",
    )
    slurm_job_group.add_argument(
        "--default-num-cpus",
        type=int,
        metavar="COUNT",
        help="Default number of CPU cores to request per SLURM worker job. "
        "Should match typical model inference requirements.",
    )
    slurm_job_group.add_argument(
        "--default-mem-in-gb-per-cpu",
        type=int,
        metavar="GB",
        help="Default memory allocation in GB per CPU core for SLURM workers. "
        "Total memory = num_cpus * mem_per_cpu.",
    )
    slurm_job_group.add_argument(
        "--default-time-limit",
        type=str,
        metavar="TIME",
        help='Default time limit for SLURM worker jobs in "HH:MM:SS" format. '
        "Jobs will be terminated after this duration.",
    )
    slurm_job_group.add_argument(
        "--further-slurm-args",
        type=str,
        metavar="ARGS",
        help="Additional SLURM sbatch arguments for specialized cluster configurations, "
        "passed as a single shell-style string attached with '='. Quoting alone does "
        "not work: the shell strips the quotes and a lone dash-leading value is then "
        "read as the next flag. "
        'Example: --further-slurm-args="-A <project> --reservation=<name>"',
    )
    slurm_job_group.add_argument(
        "--gpu-slurm-flag",
        type=str,
        metavar="TEMPLATE",
        help="Template for the GPU sbatch directive. The token '{n}' is replaced "
        "with the requested GPU count. Default: '--gpus={n}'. Use "
        "'--gres=gpu:{n}' on clusters that require gres syntax. Pass an empty "
        "string to omit the directive (e.g. when GPUs are requested via "
        "--further-slurm-args).",
    )
    slurm_job_group.add_argument(
        "--further-apptainer-args",
        type=str,
        metavar="ARGS",
        help="Additional CLI flags forwarded to the container runtime's 'exec' inside each "
        "SLURM worker job, passed as a single shell-style string attached with '=' "
        "(see --further-slurm-args). "
        'Example: --further-apptainer-args="--bind /proj/aicell:/proj/aicell".',
    )

    # Ray autoscaling configuration options
    ray_autoscaling_group = parser.add_argument_group(
        "Ray Autoscaler Options", "Automatic worker scaling behavior"
    )
    ray_autoscaling_group.add_argument(
        "--min-workers",
        type=int,
        metavar="COUNT",
        help="Minimum number of worker nodes to maintain in the cluster. "
        "Workers below this threshold will be started immediately.",
    )
    ray_autoscaling_group.add_argument(
        "--max-workers",
        type=int,
        metavar="COUNT",
        help="Maximum number of worker nodes allowed in the cluster. "
        "Prevents unlimited scaling and controls costs.",
    )
    ray_autoscaling_group.add_argument(
        "--scale-up-cooldown-seconds",
        type=int,
        metavar="SECONDS",
        help="Cooldown period in seconds between scaling up operations. "
        "Prevents rapid scaling oscillations.",
    )
    ray_autoscaling_group.add_argument(
        "--scale-down-check-interval-seconds",
        type=int,
        metavar="SECONDS",
        help="Interval in seconds between checks for scaling down idle workers. "
        "More frequent checks enable faster response to load changes.",
    )
    ray_autoscaling_group.add_argument(
        "--scale-down-threshold-seconds",
        type=int,
        metavar="SECONDS",
        help="Time threshold in seconds before scaling down idle worker nodes. "
        "Longer thresholds reduce churn but may waste resources.",
    )
    ray_autoscaling_group.add_argument(
        "--enable-gpu-churn-brake",
        action="store_true",
        help="Opt-in: stop re-provisioning a GPU worker for a replica that was "
        "given one and never used it. --mode slurm only. OFF by default: such a "
        "replica then waits at least twice --scale-down-threshold-seconds for "
        "its next GPU instead of about one turn. A GPU counts as used if it drew "
        "power, or if a request ran or finished on its node. Work an application "
        "starts in the background, and leaves running after its call has "
        "returned, is not seen while the GPU is idle.",
    )
    ray_autoscaling_group.add_argument(
        "--gpu-min-power-watts",
        type=float,
        metavar="WATTS",
        help="Opt-in, --mode slurm only: the floor of a site that cancels GPU jobs "
        "whose moving-average power per GPU falls below it (NSC Berzelius "
        "documents 100). When set, each GPU job's power is averaged every few "
        "seconds and the job is released before the site would cancel it; GPU "
        "utilization above 0 no longer counts as busy. A GPU that does not report "
        "its power (a MIG instance) is then never released for being idle. Unset "
        "by default, which keeps the instantaneous idle check.",
    )
    ray_autoscaling_group.add_argument(
        "--gpu-power-ema-seconds",
        type=float,
        metavar="SECONDS",
        help="Time constant of the moving average used with --gpu-min-power-watts "
        "(default 300). If the site does not publish its own, a shorter value "
        "releases earlier, which is the safe direction.",
    )
    ray_autoscaling_group.add_argument(
        "--gpu-power-grace-seconds",
        type=float,
        metavar="SECONDS",
        help="With --gpu-min-power-watts: how long after a job starts the site "
        "leaves it alone (default 3600, NSC's one hour). From shortly before then, "
        "a job below the floor is released at once.",
    )
    ray_autoscaling_group.add_argument(
        "--max-pending-workers",
        type=int,
        metavar="COUNT",
        help="--mode slurm only: most worker jobs submitted and not yet started at "
        "once (default 4). The worker submits one job per pending resource "
        "request, in parallel, up to this many, so several GPUs are queued for "
        "at the same time instead of one after another. With several "
        "--slurm-accounts the limit holds for each account: jobs that have waited "
        "past --account-overflow-after-seconds stay queued and make room for as "
        "many on the next account. Keep it within each account's queue limit.",
    )
    ray_autoscaling_group.add_argument(
        "--slurm-accounts",
        type=lambda value: [a.strip() for a in value.split(",") if a.strip()],
        metavar="ACCOUNT[,ACCOUNT...]",
        help="--mode slurm only: comma-separated SLURM accounts for worker jobs, in "
        "order of preference. A job goes to the first account unless one of this "
        "worker's jobs has waited there longer than "
        "--account-overflow-after-seconds, and then to the next. Do not also "
        "put --account/-A in --further-slurm-args.",
    )
    ray_autoscaling_group.add_argument(
        "--account-overflow-after-seconds",
        type=int,
        metavar="SECONDS",
        help="With --slurm-accounts: how long a worker job may wait on one account "
        "before new jobs go to the next (default 1800).",
    )

    return parser


def get_args_by_group(
    parser: argparse.ArgumentParser, args: Optional[List[str]] = None
) -> Dict[str, Dict[str, any]]:
    """
    Parse command-line arguments and organize them by argument group.

    Parses all command-line arguments and organizes them into dictionaries
    based on their argument group membership. This organization facilitates
    passing configuration to different components of the BioEngine worker.

    Arguments with None values are filtered out to allow component managers
    to use their default parameter values instead of overriding them with None.

    Args:
        parser: Configured ArgumentParser instance
        args: Arguments to parse. Default: those of this process.

    Returns:
        Dictionary mapping argument group names to their respective arguments:
            - "Core Options": Basic worker configuration
            - "Hypha Options": Server connection settings
            - "Ray Cluster Options": Cluster networking configuration
            - "SLURM Job Options": HPC job parameters
            - "Ray Autoscaler Options": Autoscaling configuration

        Only arguments with non-None values are included to preserve component
        manager defaults.

    Example:
        ```python
        parser = create_parser()
        groups = get_args_by_group(parser)
        worker_config = groups["Core Options"]
        hypha_config = groups["Hypha Options"]
        ```
    """
    args_dict = vars(parser.parse_args(args))

    group_configs = {}
    for group in parser._action_groups:
        # Skip built-in argument groups (positional arguments, options)
        if group.title in ["positional arguments", "options"]:
            continue

        group_keys = [a.dest for a in group._group_actions]
        group_configs[group.title] = {
            k: args_dict[k]
            for k in group_keys
            if k in args_dict and args_dict[k] is not None
        }

    return group_configs


def resolve_token(
    group_configs: Dict[str, Dict[str, any]],
) -> Dict[str, Dict[str, any]]:
    """Collapse the three token sources into ``Hypha Options["token"]``.

    Precedence, highest first: ``--token-file``, ``--token``, ``HYPHA_TOKEN``.
    Falling through all three leaves no token, and BioEngineWorker prompts for
    an interactive login.

    ``--token`` is ranked below the file because ``/proc/<pid>/cmdline`` is
    mode 0444: an argv-supplied token is readable by every uid that can run a
    process alongside the worker, and any routine "what is this running with?"
    diagnostic copies it into its own output.
    """
    hypha_options = group_configs.get("Hypha Options", {})
    token_file = hypha_options.pop("token_file", None)
    token = hypha_options.pop("token", None)

    if token_file is not None:
        # An unset Helm value renders as --token-file= rather than omitting it,
        # so an empty path is a misconfiguration, not a request to fall back.
        if not token_file:
            raise ValueError("--token-file was given an empty path")
        if token:
            print(
                "Both --token-file and --token given; --token is ignored, but its "
                "value is still world-readable in /proc/<pid>/cmdline. Drop it.",
                file=sys.stderr,
            )
        try:
            token = Path(token_file).read_text(encoding="utf-8").strip()
        except OSError as e:
            raise ValueError(f"Could not read --token-file '{token_file}': {e}")
        if not token:
            raise ValueError(f"--token-file '{token_file}' is empty")
        mode = group_configs.get("Core Options", {}).get("mode")
        if mode in ("single-machine", "slurm"):
            print(
                f"SECURITY WARNING: in {mode} mode, apps can run beside the worker, as "
                "the same user, and can open the file given with --token-file. Use the "
                "HYPHA_TOKEN environment variable instead: the worker keeps that "
                "token to itself.",
                file=sys.stderr,
            )
    elif token:
        print(
            "SECURITY WARNING: --token places the token in /proc/<pid>/cmdline, "
            "which is world-readable. Use --token-file or the HYPHA_TOKEN "
            "environment variable instead.",
            file=sys.stderr,
        )
    else:
        token = os.environ.get("HYPHA_TOKEN")

    if token:
        hypha_options["token"] = token

    return group_configs


def resolve_server_url(
    group_configs: Dict[str, Dict[str, any]],
) -> Dict[str, Dict[str, any]]:
    """Fall back to ``BIOENGINE_SERVER_URL`` when ``--server-url`` is absent.

    The container launcher puts the server in the container's environment and
    runs this module as the command (``cli/worker.py``), so without this the
    variable reaches the process and is ignored, the worker falls through to its
    own ``hypha.aicell.io`` default, and it registers against the wrong server
    while reporting healthy. Nothing else in the startup path reads it, so there
    is no later stage that could notice.

    The alternative is ``default=os.environ.get("BIOENGINE_SERVER_URL")`` on the
    argument itself, which is behaviourally identical and has one real advantage
    over this: a parser default cannot be left uncalled, so it is immune by
    construction to the bug being fixed here. A function has to be invoked, and
    this one is invoked from a block that cannot be imported, which is why it
    needs its own wiring test.

    It is a function anyway because of the empty-value rule below: an empty
    ``--server-url`` has to be rejected the way ``resolve_token`` rejects an
    empty ``--token-file``, and a parser default offers nowhere to do that.
    """
    hypha_options = group_configs.get("Hypha Options", {})
    server_url = hypha_options.get("server_url")

    if server_url is not None:
        # Same reasoning as resolve_token's empty --token-file: an unset Helm
        # value renders as --server-url= rather than omitting the flag, so an
        # empty one is a misconfiguration. Falling back to the environment here
        # would silently point the worker at whatever the host happens to
        # export, which is the failure this function exists to prevent.
        if not server_url.strip():
            raise ValueError("--server-url was given an empty URL")
        # Stored stripped: deciding a value is meaningful by its stripped form
        # and then handing connect_to_server the padded one turns a stray space
        # in a Helm value into a confusing connection failure.
        hypha_options["server_url"] = server_url.strip()
        return group_configs

    server_url = os.environ.get("BIOENGINE_SERVER_URL")
    if server_url and server_url.strip():
        hypha_options["server_url"] = server_url.strip()
        group_configs["Hypha Options"] = hypha_options

    return group_configs


def _expand_env_in_config(value: Any) -> Any:
    """Recursively expand ``${VAR}`` / ``$VAR`` from the worker's own
    environment in every string within a startup-application config.

    This runs ONLY on operator-supplied ``--startup-applications`` config
    (never on a tenant's ``deploy_app`` call), so it is safe to source
    values from the worker's environment — including secrets mounted via
    ``valueFrom.secretKeyRef`` (the same way ``HYPHA_TOKEN`` reaches the
    worker). It lets a startup app pull a k8s secret into an app's env
    without writing the secret value into git-tracked helm values, e.g.::

        "application_env_vars": {"*": {"_HF_READ_TOKEN": "${HF_READ_TOKEN}"}}

    An unset ``${VAR}`` is left verbatim (``os.path.expandvars`` semantics).
    """
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {k: _expand_env_in_config(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env_in_config(v) for v in value]
    return value


def read_startup_applications(
    group_configs: Dict[str, Dict[str, any]],
) -> Dict[str, Dict[str, any]]:
    """
    Parse and validate startup application configurations from JSON strings.

    Processes startup application specifications from command-line arguments,
    parsing JSON configuration strings and validating their format. Each
    application configuration should specify deployment parameters. The parsed
    dictionaries are passed to BioEngineWorker, replacing the original JSON strings.

    Args:
        group_configs: Dictionary of grouped command-line arguments

    Returns:
        Updated group_configs with parsed startup_applications as list of dictionaries

    Raises:
        ValueError: If JSON configuration is malformed or invalid

    Example:
        Valid startup application JSON:
        ```json
        {"artifact_id": "my_artifact", "num_gpus": 1}
        ```
    """
    # Use startup_applications from Core Options group
    core_options = group_configs.get("Core Options", {})
    startup_apps_raw = core_options.get("startup_applications")

    if not startup_apps_raw:
        return group_configs

    startup_applications = []
    for json_str in startup_apps_raw:
        try:
            application_config = json.loads(json_str.strip())
            if not isinstance(application_config, dict):
                raise ValueError("Application configuration must be a JSON object")

            # Resolve ${VAR} references (e.g. secrets injected into the
            # worker env via valueFrom.secretKeyRef) so a startup app can
            # carry a secret in its env without the value living in git.
            application_config = _expand_env_in_config(application_config)

            # Validate required fields
            if "artifact_id" not in application_config:
                raise ValueError(
                    "Application configuration must include 'artifact_id' field"
                )

            startup_applications.append(application_config)

        except json.JSONDecodeError as e:
            raise ValueError(
                f"Invalid JSON format for startup application: {e}. "
                "A valid format would be: "
                '\'{"artifact_id": "my_artifact", "num_gpus": 1}\'. '
                f"Received: '{json_str}'"
            )

    group_configs["Core Options"]["startup_applications"] = startup_applications
    return group_configs


def split_slurm_string_args(group_configs):
    """Split shell-style string args into List[str] for SlurmWorkers.

    ``--further-slurm-args`` and ``--further-apptainer-args`` take a single
    ``--opt=value`` string on the CLI (argparse rejects ``nargs="+"`` values
    that look like flags, and rejects a lone dash-leading value for a plain
    ``store`` action too unless it happens to contain a space). Split here so
    downstream code keeps its List[str] API.
    """
    slurm_options = group_configs.get("SLURM Job Options", {})
    for key in ("further_slurm_args", "further_apptainer_args"):
        raw = slurm_options.get(key)
        if isinstance(raw, str):
            slurm_options[key] = shlex.split(raw)
    return group_configs


def create_option_dirs(group_configs):
    """Create the directory options this process owns, naming the option on failure.

    Without this, an uncreatable directory surfaced only as the OS reason -- e.g.
    ``Failed to start BioEngine worker: [Errno 2] No such file or directory:
    '/proc/x'`` -- which tells the reader what went wrong but not WHICH of the
    options they typed produced it (#0583). The click surface already does this
    via ``_create_option_dir`` in ``bioengine/cli/worker.py``; this is the same
    behaviour on the ``python -m bioengine.worker`` surface, which is the one
    most agents actually invoke.

    ONLY ``--workspace-dir`` is handled here, and the omission of the other two
    directory options is deliberate and measured, not an oversight:

        --ray-workspace-dir      the workspace the REMOTE Ray cluster should use,
                                 explicitly "a different workspace directory than
                                 the local machine" (external-cluster mode only)
        --worker-workspace-dir   mounted into worker containers in SLURM jobs and
                                 "must be accessible from compute nodes"; SLURM
                                 creates it remotely inside the sbatch script
                                 (bioengine/cluster/slurm_workers.py)

    Both name paths on a filesystem this process may not have, so pre-creating
    them here would refuse a value that is perfectly valid at the far end and
    break external-cluster and SLURM startup. Measured 2026-11-15 on the unfixed
    code, with a control: a bad ``--ray-workspace-dir`` and a bad
    ``--worker-workspace-dir`` both start normally and proceed past init, while a
    bad ``--workspace-dir`` fails -- so the local process really does create only
    the one.

    ``--workspace-dir`` is safe to create early because the worker already does
    it unconditionally: ``BioEngineWorker.__init__`` builds
    ``<workspace_dir>/logs`` before any mode branching. So this moves WHO reports
    the failure, not WHETHER it fails.
    """
    core_options = group_configs.get("Core Options", {})
    workspace_dir = core_options.get("workspace_dir")
    # An absent key and an explicit None are the same here: get_args_by_group
    # filters None values out so component defaults survive, and a default the
    # user did not type is not an option this message should blame.
    if workspace_dir:
        path = Path(workspace_dir).expanduser()
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ValueError(
                f"--workspace-dir {path} could not be created: "
                f"{exc.strerror or exc.__class__.__name__}. "
                "Point it at a path this user can create, or create it beforehand."
            )
    return group_configs


async def main(group_configs):
    """Main function to initialize and register BioEngine worker"""
    # Create BioEngine worker instance
    bioengine_worker = BioEngineWorker(
        **group_configs["Core Options"],
        **group_configs["Hypha Options"],
        ray_cluster_config={
            **group_configs["Ray Cluster Options"],
            **group_configs["SLURM Job Options"],
            **group_configs["Ray Autoscaler Options"],
        },
    )

    # Route k8s SIGTERM (and SIGINT) through the worker's own graceful
    # shutdown path — otherwise the process exits without running
    # BioEngineWorker._cleanup(), leaving the Hypha connection registered
    # under this pod's client_id until the server's stale-client TTL sweeps
    # it. That stranded registration blocks any future pod (rolling update,
    # crash-restart) that tries to reconnect with the same stable client_id.
    loop = asyncio.get_running_loop()

    def _request_shutdown(signame: str) -> None:
        print(f"Received {signame}, initiating graceful worker shutdown...")
        asyncio.create_task(bioengine_worker._stop(blocking=False))

    for signame in ("SIGTERM", "SIGINT"):
        try:
            loop.add_signal_handler(
                getattr(signal, signame), _request_shutdown, signame
            )
        except (NotImplementedError, RuntimeError):
            # add_signal_handler is not supported on Windows and inside
            # some embedded event loops. The KeyboardInterrupt path in
            # BioEngineWorker.start covers those cases.
            pass

    # Start the worker and wait until shutdown is triggered
    await bioengine_worker.start(blocking=True)


if __name__ == "__main__":
    """
    Entry point for BioEngine worker command-line interface.

    Parses command-line arguments, validates configuration, and starts the worker.
    """
    try:
        parser = create_parser()
        group_configs = get_args_by_group(parser, _credentials.args)

        with _credentials.in_environment():
            group_configs = resolve_token(group_configs)

            # Process startup applications if provided
            group_configs = read_startup_applications(group_configs)

        group_configs = resolve_server_url(group_configs)

        # Split shell-style SLURM args into List[str]
        group_configs = split_slurm_string_args(group_configs)

        # Create the directory options this process owns, so a path that cannot
        # be created names the option that carried it (#0583).
        group_configs = create_option_dirs(group_configs)

        # Start the main worker process
        asyncio.run(main(group_configs))

    except Exception as e:
        print(f"Failed to start BioEngine worker: {e}")
        sys.exit(1)
