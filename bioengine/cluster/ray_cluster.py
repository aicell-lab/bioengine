import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import ray
from ray import serve

import bioengine
from bioengine._app.mixin import PROXY_ACTOR_NAME_PREFIX
from bioengine.cluster._ray_compat import RAY_PROCESSES, psutil
from bioengine.cluster.head_preference import HEAD_LABEL_ARG
from bioengine.cluster.job_memory import ray_memory_of_job
from bioengine.cluster.proxy_actor import BioEngineProxyActor
from bioengine.cluster.slurm_workers import SlurmWorkers
from bioengine.utils import (
    CLUSTER_STATE_TIMEOUT_S,
    LOCAL_RAY_CALL_TIMEOUT_S,
    LOCAL_RAY_DELETE_TIMEOUT_S,
    RECONNECT_BUDGET_S,
    STARTUP_CONNECT_BUDGET_S,
    acquire_free_port,
    cgroup_memory_limit,
    connect_with_retry,
    create_logger,
    date_format,
    get_internal_ip,
    head_memory_budget_warning,
    host_census,
    read_meminfo,
    stream_logging_format,
)

# The pip cache size BioEngine applies where it starts Ray itself. Ray's own default is 10 GB,
# which is smaller than two of the app environments seen in practice, so the whole cache can be
# evicted by a single deploy.
DEFAULT_RUNTIME_ENV_PIP_CACHE_SIZE_GB = 30

#: The packages of an application may take an hour to install. Ray itself allows 600 s.
DEFAULT_RUNTIME_ENV_SETUP_TIMEOUT_SECONDS = 3600

# The modes in which this process starts Ray, and therefore the only modes in which exporting
# RAY_RUNTIME_ENV_PIP_CACHE_SIZE_GB here can reach the Ray processes that read it.
SELF_STARTED_MODES = ("single-machine", "slurm")

#: Where Ray sends its reports when they are switched off: to the discard port of this computer.
NO_REPORTS_URL = "http://127.0.0.1:9/"

# WHICH NODES that export actually reaches, which is NOT the same question as whether this
# process starts Ray. Ray reads the cap per node, out of each runtime_env agent's own
# environment, so exporting it here governs exactly the processes that inherit this environment:
#
#   single-machine   the whole cluster, because the cluster is this one host
#   slurm            the HEAD ONLY. The compute-node raylets are launched by
#                    `slurm_workers.py` under `apptainer exec --cleanenv`, which starts from an
#                    empty environment and is handed back only SLURM_JOB_ID and
#                    PYTHONNOUSERSITE. The cap is not among them, so every compute node keeps
#                    Ray's own default of 10 GB however large a value the operator passed.
#   external-cluster nothing. The Ray pods are created by the cluster operator and this worker
#                    neither sets nor reads their environment.
#
# Reporting a bare boolean here told a SLURM operator the cap was applied while their replicas ran
# on a different one, which is the same defect — a value reported as in force where it is not —
# that the external-cluster case was fixed for.
# The value set is CLOSED: "cluster" | "head-only" | "none", and `status`'s `scope` key reports
# one of exactly these three. A renderer may switch on it. If a fourth is ever added, consumers
# are expected to show the raw string rather than blank, so the new value degrades visibly.
PIP_CACHE_SCOPES = {
    "single-machine": "cluster",
    "slurm": "head-only",
    "external-cluster": "none",
}


class ProxyHandleAbsentError(RuntimeError):
    """The cached ``proxy_actor_handle`` is ``None``, so there is nothing to call.

    Raised instead of letting a bare dereference produce
    ``AttributeError: 'NoneType' object has no attribute ...``. That shape is
    unclassifiable by ``_is_stale_handle_error``, so the reconnect that would
    re-acquire the handle was skipped and the real cause — an unreachable head
    — was reported as a worker bug.
    """


def _is_stale_handle_error(exc: BaseException) -> bool:
    """Detect a Ray Client stale-handle error.

    When a detached actor we hold a handle for (e.g. the Ray Serve controller)
    is restarted on the cluster side, the server no longer knows about the
    handle registered for our gRPC session. The next remote call surfaces a
    plain ``Exception`` whose message contains "doesn't have a handle for".
    Ray Client does not auto-recover this; we have to reconnect to register
    fresh handles. Match on substring because the exception type is generic.
    """
    return "doesn't have a handle for" in str(exc)


class RayCallTimeoutError(RuntimeError):
    """A call into Ray did not return in time, or was not started because of that."""


class LocalRayLostError(RuntimeError):
    """The Ray that this worker started itself is gone and cannot come back."""


# A call that ran into its limit leaves a blocked thread behind, because a thread cannot
# be cancelled. This many may be left. After that, one new call per interval is tried, so
# that a Ray which answers again is noticed, up to the maximum. This holds for calls one
# after the other, as in the monitoring loop. Calls that run at the same time are not
# held back, because none of them has reached its limit yet.
_ABANDONED_CALLS_FREE = 4
_ABANDONED_CALLS_MAX = 20
_ABANDONED_CALL_RETRY_S = 300.0


async def _run_in_daemon_thread(fn, *args, **kwargs):
    """Like ``asyncio.to_thread``, but a call that never returns blocks nobody else.

    The shared thread pool has few threads and the interpreter waits for them at exit.
    """
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def deliver(result, error):
        if future.done():
            return
        if error is None:
            future.set_result(result)
        else:
            future.set_exception(error)

    def run():
        result, error = None, None
        try:
            result = fn(*args, **kwargs)
        except BaseException as exc:
            error = exc
        try:
            loop.call_soon_threadsafe(deliver, result, error)
        except RuntimeError:
            pass  # the loop is closed: nobody waits for the answer any more

    threading.Thread(
        target=run, name=f"ray-{getattr(fn, '__name__', 'call')}", daemon=True
    ).start()
    return await future


class RayCluster:
    """
    Manages Ray cluster lifecycle across different deployment environments.

    This class provides a unified interface for managing Ray clusters in various environments:
    - SLURM-managed HPC systems with automatic worker scaling
    - Single-machine deployments for local development
    - Connection to existing Ray clusters

    The class handles the complete lifecycle from cluster initialization through
    worker management to graceful shutdown, with robust error handling and
    logging throughout. It includes intelligent autoscaling for SLURM environments,
    automatic port allocation to avoid conflicts, and comprehensive monitoring.

    Key Features:
    - Multi-environment support (SLURM, single-machine, external-cluster)
    - Dynamic port allocation with conflict resolution
    - Container-based worker deployment via SLURM with Apptainer/Singularity
    - Automatic scaling based on resource utilization and task demand
    - Ray Serve integration for model serving capabilities
    - Comprehensive cluster monitoring with historical status tracking
    - Graceful shutdown with proper resource cleanup
    - Robust error handling with automatic reconnection

    Attributes:
        mode (str): Deployment mode ('slurm', 'single-machine', 'external-cluster')
        ray_cluster_config (dict): Configuration for Ray head node
        slurm_worker_config (dict): Configuration for SLURM workers (if applicable)
        is_ready (asyncio.Event): Whether the cluster is currently active
        start_time (float): Timestamp when cluster was started
        max_status_history_length (int): Maximum entries in status history
        cluster_status_history (OrderedDict): Historical status of cluster
        slurm_workers (SlurmWorkers): SLURM worker manager instance
        logger: Logger instance for cluster operations
    """

    def __init__(
        self,
        mode: Literal["single-machine", "slurm", "external-cluster"],
        # Ray Head Node Configuration parameters
        head_node_address: Optional[str] = None,
        head_node_port: int = 6379,
        node_manager_port: int = 6700,
        object_manager_port: int = 6701,
        redis_shard_port: int = 6702,
        serve_port: int = 8000,
        dashboard_port: int = 8265,
        client_server_port: int = 10001,
        ray_temp_dir: Union[str, Path] = f"{os.environ['HOME']}/.bioengine/ray",
        head_num_cpus: int = 0,
        head_num_gpus: int = 0,
        head_memory_in_gb: Optional[int] = None,
        head_object_store_memory_in_gb: Optional[float] = None,
        head_memory_budget_fraction: float = 0.9,
        # `None` means "not passed", which is NOT the same as `DEFAULT_RUNTIME_ENV_PIP_CACHE_SIZE_GB`
        # and is why this default is not that number: the two have to be told apart so the worker
        # can be loud about a value an operator chose and cannot get, without alarming every
        # operator who never chose one. The effective value is the same either way.
        runtime_env_pip_cache_size_gb: Optional[
            int
        ] = None,  # Ray's own default is 10 GB
        runtime_env_setup_timeout_seconds: Optional[int] = None,
        force_clean_up: bool = True,
        enable_container_runtime: bool = False,
        location_lookup: bool = True,
        # SLURM Worker Configuration parameters
        image: str = f"ghcr.io/aicell-lab/bioengine-worker:{bioengine.__version__}",
        worker_workspace_dir: Optional[str] = None,
        default_num_gpus: int = 1,
        default_num_cpus: int = 8,
        default_mem_in_gb_per_cpu: int = 16,
        default_time_limit: str = "4:00:00",
        further_slurm_args: Optional[List[str]] = None,
        gpu_slurm_flag: str = "--gpus={n}",
        further_apptainer_args: Optional[List[str]] = None,
        # Autoscaling configuration parameters
        min_workers: int = 0,
        max_workers: int = 4,
        scale_up_cooldown_seconds: int = 60,
        scale_down_check_interval_seconds: int = 60,
        scale_down_threshold_seconds: int = 300,
        enable_gpu_churn_brake: bool = False,
        gpu_min_power_watts: Optional[float] = None,
        gpu_power_ema_seconds: float = 300.0,
        gpu_power_grace_seconds: float = 3600.0,
        max_pending_workers: int = 4,
        slurm_accounts: Optional[List[str]] = None,
        account_overflow_after_seconds: int = 1800,
        # Logger configuration
        log_file: Optional[Union[str, Path]] = None,
        debug: bool = False,
    ):
        """Initialize cluster manager with networking and resource configurations.

        Ray ports configuration: https://docs.ray.io/en/latest/ray-core/configure.html#ports-configurations
        SLURM networking caveats: https://github.com/ray-project/ray/blob/1000ae9671967994f7bfdf7b1e1399223ad4fc61/doc/source/cluster/vms/user-guides/community/slurm.rst#id22

        Args:
            mode: Mode of operation ('single-machine', 'slurm', or 'external-cluster').
            head_node_address: IP address for head node. Uses first system IP if None.
            head_node_port: Port for Ray head node and GCS server. Default 6379.
            node_manager_port: Base port for Ray node manager services. Default 6700.
            object_manager_port: Port for object manager service. Default 6701.
            redis_shard_port: Port for Redis sharding. Default 6702.
            serve_port: Port for Ray Serve HTTP server. Default 8000.
            dashboard_port: Port for Ray dashboard. Default 8265.
            client_server_port: Base port for Ray client services. Default 10001.
            ray_temp_dir: Temporary directory for Ray. Default '/home/<user>/.bioengine/ray'.
            head_num_cpus: Number of CPUs for head node (single-machine mode). Default 0,
                which is REFUSED in single-machine mode -- that mode runs tasks on the
                head node, so it needs a value above 0 and has no usable default.
            head_num_gpus: Number of GPUs for head node (single-machine mode). Default 0.
            head_memory_in_gb: Memory limit for head node in GB. If not set, Ray will auto-detect available memory;
                in SLURM mode it is a share of what the job may use.
            head_object_store_memory_in_gb: Size of Ray's object store on the head node in GB, with the same
                default. Objects beyond it are written to disk.
            head_memory_budget_fraction: Fraction of the host's MemTotal that the head
                memory reservation plus the memory already held by other tenants of the
                host may occupy before a startup warning is logged. Default 0.9. Set to
                0 to disable the check. Never blocks startup.
            runtime_env_setup_timeout_seconds: How long the packages of an application may
                take to install on one node, in every mode. Default 3600.
            runtime_env_pip_cache_size_gb: Size of pip cache for runtime environments in GB.
                Applied by exporting RAY_RUNTIME_ENV_PIP_CACHE_SIZE_GB, which Ray reads PER NODE
                out of each runtime_env agent's own environment. So which nodes it reaches depends
                on the mode, and `status`'s `runtime_env_pip_cache.scope` reports which:
                  - single-machine: the whole cluster ("cluster", state "applied").
                  - slurm: THE HEAD NODE ONLY ("head-only", state "applied on the head node
                    only"). The compute-node raylets are launched under
                    `apptainer exec --cleanenv`, which is not given this variable, so they keep
                    Ray's own default of 10 GB — the figure to size compute-node scratch from.
                    Passing the variable yourself through `further_apptainer_args` would change
                    that, and `status` would not know: it reports what this worker exports, not
                    what the job script was told to forward.
                  - external-cluster: nowhere ("none", state "not applied"), because the Ray pods
                    are created by the cluster operator and the value has to be set on those pods
                    instead. Passing it in that mode logs an error at startup.
                None (the default) means not passed, and DEFAULT_RUNTIME_ENV_PIP_CACHE_SIZE_GB is
                used.
            force_clean_up: Force cleanup of previous Ray cluster on start. Default True.
            location_lookup: Ask public web services for the region of the head node.
            enable_container_runtime: Opt-in container-as-runtime for apps
                using ``@bioengine.app(container_image=…)`` (single-machine
                mode). Generates a podman-compatible CDI spec at startup for
                nested-GPU passthrough. Default False.
            image: Container image for workers (SLURM mode). Default bioengine-worker.
            worker_workspace_dir: Workspace directory mounted to worker containers (SLURM mode).
            default_num_gpus: Default GPU count per worker. Default 1.
            default_num_cpus: Default CPU count per worker. Default 8.
            default_mem_in_gb_per_cpu: Default memory per CPU in GB. Default 16.
            default_time_limit: Default SLURM job time limit. Default '4:00:00'.
            further_slurm_args: Additional SLURM arguments for job submission.
            gpu_slurm_flag: Template for the GPU sbatch directive (default
                "--gpus={n}"). Use "--gres=gpu:{n}" on clusters that require gres,
                or "" to omit and supply via ``further_slurm_args``.
            further_apptainer_args: Extra CLI flags forwarded to the container runtime's ``exec``
                inside each SLURM worker job (e.g. additional ``--bind`` mounts).
            min_workers: Minimum number of workers for autoscaling. Default 0.
            max_workers: Maximum number of workers for autoscaling. Default 4.
            scale_up_cooldown_seconds: Cooldown between scale-up operations. Default 60.
            scale_down_check_interval_seconds: Interval between scale-down checks. Default 60.
            scale_down_threshold_seconds: Idle time before scaling down. Default 300.
            enable_gpu_churn_brake: Arm the SLURM GPU-churn brake. Default False
                and expected to stay off; see ``SlurmWorkers.__init__`` for why.
                ``slurm`` mode only -- the other two modes do not provision
                worker nodes themselves, so there is nothing to brake.
            gpu_min_power_watts: Opt-in SLURM site power policy: release a GPU job
                before its moving-average power per GPU falls below this floor.
                Default None (off). ``slurm`` mode only; see
                ``SlurmWorkers.__init__``.
            gpu_power_ema_seconds: Time constant of that average. Default 300.
            gpu_power_grace_seconds: Time after a job starts during which the
                site does not cancel it. Default 3600.
            max_pending_workers: Most SLURM worker jobs pending at once; the
                scaler submits one per pending request, in parallel, up to
                this, for each of ``slurm_accounts``. Default 4. ``slurm``
                mode only.
            slurm_accounts: Ordered SLURM accounts for worker jobs; a job
                spills over to the next account when one of the worker's jobs
                has waited on the previous one longer than
                ``account_overflow_after_seconds`` (default 1800). Default None:
                the account comes from ``further_slurm_args``.
            log_file: File path for logging output. Uses console if None.
            debug: Enable debug-level logging. Default False.

        Raises:
            ValueError: If mode is invalid or configuration is inconsistent.
            RuntimeError: If SLURM is required but not available.
            FileNotFoundError: If Ray executable is not found.
        """
        # Set up logging
        self.logger = create_logger(
            name="RayCluster",
            level=logging.DEBUG if debug else logging.INFO,
            log_file=log_file,
        )

        # Check mode
        if mode not in ["single-machine", "slurm", "external-cluster"]:
            raise ValueError(
                f"Unsupported Ray cluster mode: '{mode}'. "
                "Supported modes are 'slurm', 'single-machine' and 'external-cluster'."
            )
        self.mode = mode
        self.enable_container_runtime = bool(enable_container_runtime)

        # Initialize cluster state and monitoring attributes
        self.address = None
        self.serve_http_url = None
        self.proxy_actor_handle = None
        # Serializes reconnect paths; concurrent callers each racing into
        # ray.init() trigger "Ray Client is already connected".
        self._connect_lock = asyncio.Lock()

        # The raylet and GCS processes of the Ray this worker started, and since when one
        # of them has been missing. See `local_ray_lost_seconds`.
        self._local_ray_processes: List["psutil.Process"] = []
        self._local_ray_lost_at: Optional[float] = None
        self._abandoned_calls: List["asyncio.Task"] = []
        self._last_abandoned_at = 0.0
        # Version-suffix the actor name so workers on different BioEngine
        # versions get their own detached actor — they don't fight over the
        # same one. Strip characters that aren't safe in a Ray actor name.
        _safe_version = re.sub(
            r"[^a-zA-Z0-9_]", "_", bioengine.__version__ or "unknown"
        )
        self.proxy_actor_name = f"{PROXY_ACTOR_NAME_PREFIX}{_safe_version}"
        self.cluster_status_history = OrderedDict()
        self.max_status_history_length = 100
        self.is_ready = asyncio.Event()
        # Distinct from the worker process's own geo in external-cluster mode.
        self.head_geo_location: Optional[Dict] = None
        self.location_lookup = location_lookup

        self.start_time = None
        self.lock_file = None
        self._owns_lock = False
        # Set by `_set_cluster_ports`. False means `ports` still holds the
        # configured defaults, which every worker on a node shares, so the GCS
        # address built from them identifies nobody.
        self._ports_resolved = False
        self.slurm_workers = None
        self._last_slurm_jobs: Optional[Dict[str, List[Dict[str, Any]]]] = None

        # Host co-tenancy census. The deadline is the same quantity as the
        # liveness heartbeat's — both say "this long without a monitoring pass
        # means gone" — so the worker sets it from the value it already
        # computes for the heartbeat once the monitoring interval is known.
        self.census_stale_after_seconds = host_census.STARTUP_STALE_AFTER_SECONDS
        self._co_tenancy_warnings: List[str] = []

        # Base configuration for connecting to Ray cluster
        self.ray_cluster_config = {
            "head_node_address": str(head_node_address or get_internal_ip()),
            "ports": {
                "head_node": int(head_node_port),  # GCS server port
                "client_server": int(client_server_port),
                "serve": int(serve_port),
            },
            "slurm": {},
        }

        # `runtime_env_pip_cache_size_gb` is validated in EVERY mode. A value of zero or less is
        # wrong regardless of who starts Ray, and validating it only on the paths that use it let an
        # external-cluster caller pass nonsense and hear nothing.
        #
        # Only a PASSED value is validated: `None` is "not passed", and the default below is this
        # module's own, never the caller's mistake.
        if runtime_env_setup_timeout_seconds is None:
            runtime_env_setup_timeout_seconds = (
                DEFAULT_RUNTIME_ENV_SETUP_TIMEOUT_SECONDS
            )
        if runtime_env_setup_timeout_seconds <= 0:
            raise ValueError("runtime_env_setup_timeout_seconds must be greater than 0")
        self.runtime_env_setup_timeout_seconds = int(runtime_env_setup_timeout_seconds)
        self._runtime_env_pip_cache_requested = runtime_env_pip_cache_size_gb
        if runtime_env_pip_cache_size_gb is not None:
            if runtime_env_pip_cache_size_gb <= 0:
                raise ValueError("runtime_env_pip_cache_size_gb must be greater than 0")
            self._runtime_env_pip_cache_size_gb = int(runtime_env_pip_cache_size_gb)
        else:
            self._runtime_env_pip_cache_size_gb = DEFAULT_RUNTIME_ENV_PIP_CACHE_SIZE_GB

        # ...but it can only TAKE EFFECT where this process starts Ray. In external-cluster mode the
        # Ray pods already exist and were created by the cluster operator, so an environment
        # variable exported here never reaches them: the pods run on Ray's own default cache size.
        #
        # Say so, because the silence is the defect. Measured on an external-cluster site: the Ray
        # workers held app environments of 5.7-7.9 GB each and evicted one another continuously
        # (21-22 cache deletes and 29-31 adds per pod over one session), so a freshly deployed app's
        # replicas sat in STARTING indefinitely while gigabytes were installed and discarded. The
        # operator had configured this parameter and had no way to learn it did nothing.
        #
        # ERROR level, and only for a value the caller actually PASSED. Those two go together: an
        # alarm that fires on every external-cluster worker, including the ones whose pods are
        # configured correctly, is an alarm operators learn to scroll past — and then it no longer
        # reports the case it exists for. the `status` property states the unapplied value either way, so
        # nothing is hidden by staying quiet about a default nobody chose.
        # Whether THIS PROCESS exports the value at all, which is what decides the startup
        # message below. It is NOT the same as the status field's `applied`: slurm exports it
        # (so no error here) yet governs only the head node (so status says "head-only").
        self._runtime_env_pip_cache_applied = mode in SELF_STARTED_MODES
        if not self._runtime_env_pip_cache_applied:
            # The wording stops short of claiming what the pods' cache size IS. This worker can
            # neither read nor set their environment, so an operator who HAS set
            # RAY_RUNTIME_ENV_PIP_CACHE_SIZE_GB on the pods would otherwise be told a falsehood
            # about their own cluster by a message whose whole purpose is to be believed.
            unapplied = (
                "runtime_env_pip_cache_size_gb=%s is IGNORED in %s mode: the Ray pods are created "
                "by the cluster operator, so RAY_RUNTIME_ENV_PIP_CACHE_SIZE_GB has to be set on "
                "those pods and cannot be applied from here. This worker cannot see their "
                "environment, so it cannot report the size in force; where that variable is "
                "unset, Ray's own default of 10 GB applies, and app environments larger than half "
                "of it evict one another and leave replicas stuck in STARTING."
            )
            if self._runtime_env_pip_cache_requested is not None:
                self.logger.error(
                    unapplied, self._runtime_env_pip_cache_requested, mode
                )
            else:
                # Nobody asked for this value, so it is not an operator error and must not shout.
                # It is still reported by `status()` as not applied.
                self.logger.debug(unapplied, self._runtime_env_pip_cache_size_gb, mode)

        # Additional configuration for starting a Ray cluster
        if mode in SELF_STARTED_MODES:
            # Find and store Ray executable path
            self.ray_exec_path = self._find_ray_executable()
            self.serve_exec_path = self._find_serve_executable()

            # Check if Ray temp dir does not exceed length of 107 bytes
            ray_temp_dir = Path(ray_temp_dir).resolve()
            self._check_ray_temp_dir_length(ray_temp_dir)

            # Check number of CPUs if in single-machine mode
            if self.mode == "single-machine" and head_num_cpus <= 0:
                # Name the thing the caller has to change, not the attribute
                # this code happens to read it from. The default is 0, and 0
                # is refused here, so in this mode the value is required --
                # which the old message did not say either. Both callers are
                # addressed because both reach this line: `--head-num-cpus` on
                # the command line, `head_num_cpus=` when constructing
                # ``RayCluster`` directly.
                raise ValueError(
                    "In single-machine mode the head node runs your tasks, so it "
                    "needs CPUs: pass --head-num-cpus with a value above 0 "
                    "(--head-num-cpus 2 is enough to start), or head_num_cpus="
                    "<count> if you are constructing RayCluster directly. There "
                    "is no usable default -- the default of 0 reserves the head "
                    "node for coordination only, and in this mode there is no "
                    "other node to run tasks. The other two modes get their "
                    "workers elsewhere and are unaffected."
                )

            if self.mode == "slurm":
                replicas_in_gb, object_store_in_gb = self._head_memory_of_job()
                if head_memory_in_gb is None:
                    head_memory_in_gb = replicas_in_gb
                if head_object_store_memory_in_gb is None:
                    head_object_store_memory_in_gb = object_store_in_gb

            # Set cluster configuration
            self.ray_cluster_config.update(
                {
                    "ray_temp_dir": ray_temp_dir,
                    "head_num_cpus": int(head_num_cpus),
                    "head_num_gpus": int(head_num_gpus),
                    "head_memory_in_gb": (
                        int(head_memory_in_gb)
                        if head_memory_in_gb is not None
                        else None
                    ),
                    "head_object_store_memory_in_gb": head_object_store_memory_in_gb,
                    "head_memory_budget_fraction": float(head_memory_budget_fraction),
                    "force_clean_up": bool(force_clean_up),
                }
            )

            # Set cluster ports
            self.ray_cluster_config["ports"].update(
                {
                    "node_manager": int(node_manager_port),
                    "object_manager": int(object_manager_port),
                    "redis_shard": int(redis_shard_port),
                    "dashboard": int(dashboard_port),
                }
            )

            # Ray sends reports about its use to its makers unless it is told not to. A site
            # that wants them sets the variable to 1.
            os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")
            if os.environ["RAY_USAGE_STATS_ENABLED"] == "0":
                # Ray still sends one empty report to say that they are off. This address
                # is this computer itself, where nothing listens.
                os.environ.setdefault("RAY_USAGE_STATS_REPORT_URL", NO_REPORTS_URL)

            # Set runtime environment pip cache size (validated above, for every mode). This is
            # the only place the value is applied, which is why it has no effect anywhere else.
            os.environ["RAY_RUNTIME_ENV_PIP_CACHE_SIZE_GB"] = str(
                self._runtime_env_pip_cache_size_gb
            )
            self.logger.debug(
                f"Setting RAY_RUNTIME_ENV_PIP_CACHE_SIZE_GB to {self._runtime_env_pip_cache_size_gb}"
            )

            # Set SLURM worker configuration if in slurm mode
            if self.mode == "slurm":
                self._check_slurm_available()

                if worker_workspace_dir is None:
                    raise ValueError(
                        "worker_workspace_dir must be provided when mode is 'slurm'"
                    )
                self.ray_cluster_config["slurm"].update(
                    {
                        "image": image,
                        "worker_workspace_dir": str(worker_workspace_dir),
                        "default_num_gpus": int(default_num_gpus),
                        "default_num_cpus": int(default_num_cpus),
                        "default_mem_in_gb_per_cpu": int(default_mem_in_gb_per_cpu),
                        "default_time_limit": str(default_time_limit),
                        "further_slurm_args": further_slurm_args or [],
                        "gpu_slurm_flag": str(gpu_slurm_flag),
                        "further_apptainer_args": further_apptainer_args or [],
                        "min_workers": int(min_workers),
                        "max_workers": int(max_workers),
                        "scale_up_cooldown_seconds": int(scale_up_cooldown_seconds),
                        "scale_down_check_interval_seconds": int(
                            scale_down_check_interval_seconds
                        ),
                        "scale_down_threshold_seconds": int(
                            scale_down_threshold_seconds
                        ),
                        "enable_gpu_churn_brake": bool(enable_gpu_churn_brake),
                        "gpu_min_power_watts": (
                            float(gpu_min_power_watts)
                            if gpu_min_power_watts is not None
                            else None
                        ),
                        "gpu_power_ema_seconds": float(gpu_power_ema_seconds),
                        "gpu_power_grace_seconds": float(gpu_power_grace_seconds),
                        "max_pending_workers": int(max_pending_workers),
                        "slurm_accounts": list(slurm_accounts or []),
                        "account_overflow_after_seconds": int(
                            account_overflow_after_seconds
                        ),
                        "log_file": log_file,
                        "debug": bool(debug),
                    }
                )

    def __del__(self):
        """Cleanup lock file when the RayCluster instance is destroyed."""
        if (
            getattr(self, "_owns_lock", False)
            and self.lock_file
            and self.lock_file.exists()
        ):
            try:
                self.lock_file.unlink()
            except (OSError, IOError):
                pass  # Ignore errors during cleanup
        self.lock_file = None

    @property
    def status(self) -> Dict[str, Union[str, dict]]:
        """Get current cluster status.

        Returns a dictionary containing the head node address, start time,
        uptime, and the most recent worker nodes status from the monitoring history.

        Returns:
            Dict containing:
                - head_address: Head node IP address
                - start_time_s: Start time as Unix timestamp
                - start_time: Formatted start time string
                - uptime: Human-readable uptime string
                - nodes: Most recent worker nodes status grouped by state
                - last_cluster_update: Unix timestamp the newest snapshot was
                  written, or None if the monitor has not ticked yet
                - runtime_env_pip_cache: {size_gb, requested, applied, scope, state, detail} —
                  whether the pip cache size was applied, and where. `scope` is one of a
                  CLOSED set -- "cluster" | "head-only" | "none" -- and is the key to switch
                  on; `state` is prose and may be reworded. `applied` is DEFINED as
                  `scope == "cluster"`, so the two cannot drift;
                  `state` is the words ("applied" / "applied on the head node only" /
                  "not applied"); `requested` is None when no value was passed. Never
                  applied in external-cluster mode, where the Ray pods are the cluster
                  operator's, and only on the head in slurm mode.
        """
        status = {
            "head_address": self.address,
            "start_time": self.start_time if self.mode != "external-cluster" else "N/A",
            "mode": self.mode,
            "geo_location": self.head_geo_location,
        }

        # History is keyed by the time.time() of the write and the newest entry is
        # served regardless of age, so the key travels with it. A monitoring loop
        # hung mid-pass writes no new entry while raising nothing, which makes age
        # the only in-process signal that these totals have stopped tracking
        # reality. None means the monitor has not ticked yet.
        last_update, last_status = (
            next(reversed(self.cluster_status_history.items()))
            if self.cluster_status_history
            else (None, None)
        )
        status["last_cluster_update"] = last_update
        status["cluster"] = last_status["cluster"] if last_status else {}
        status["nodes"] = last_status["nodes"] if last_status else {}

        # SLURM job snapshot (only populated in slurm mode). Always present as
        # empty lists so UI code can render unconditionally.
        status["slurm_jobs"] = getattr(self, "_last_slurm_jobs", None) or {
            "queued": [],
            "running": [],
            "other": [],
            "error": None,
            "last_refusal": None,
        }

        # Co-tenancy warnings from the host census. Always present as a list so
        # UI code can render unconditionally; empty is the normal case, and is
        # also what an unmounted census directory produces.
        status["co_tenancy_warnings"] = list(getattr(self, "_co_tenancy_warnings", []))

        # Whether the pip cache size was APPLIED, and to WHICH NODES. Always present, with
        # `state` carrying the words rather than leaving a reader to infer them from a bare
        # boolean: a startup log line scrolls away, and the operator asking "did my setting
        # take?" is reading status, often long afterwards. `applied` is true only when the cap
        # governs the whole cluster, so a consumer that keys off it cannot print "applied" for a
        # SLURM cluster whose compute nodes are on a different cap.
        #
        # `requested` is None when nobody passed a value, which is NOT the same as having
        # passed the default — telling those apart is what lets the startup message be an
        # error for a value somebody chose and silence for one nobody did.
        #
        # Read through `getattr`, for the same reason the `co_tenancy_warnings` line above
        # does: this property is also called on instances built with `RayCluster.__new__`,
        # which never ran `__init__` and so carry none of these attributes. Reading them
        # directly turned two unrelated tests into AttributeErrors. `scope` is derived from
        # `self.mode` rather than stored, so it needs no fallback and cannot go stale against
        # the mode.
        # `scope` says WHICH NODES the cap governs, and `applied` now means "in force for the
        # whole cluster" — the question an operator is really asking. They differ on SLURM, where
        # the export reaches the head and no compute node, and where a bare `applied: true` was
        # therefore a falsehood about the nodes the replicas run on.
        pip_cache_scope = PIP_CACHE_SCOPES.get(self.mode, "none")
        pip_cache_applied = pip_cache_scope == "cluster"
        pip_cache_detail = {
            "cluster": None,
            "head-only": (
                "the cap governs the head node only: the compute-node raylets are launched under "
                "`apptainer exec --cleanenv`, which is not given "
                "RAY_RUNTIME_ENV_PIP_CACHE_SIZE_GB, so they keep Ray's own default of 10 GB and "
                "that is the figure to size compute-node scratch from"
            ),
            "none": (
                f"the Ray pods in {self.mode} mode are created by the cluster operator, so "
                "RAY_RUNTIME_ENV_PIP_CACHE_SIZE_GB has to be set on those pods and cannot be "
                "applied from here; this worker cannot see their environment, and where that "
                "variable is unset Ray's own default of 10 GB applies"
            ),
        }[pip_cache_scope]
        status["runtime_env_pip_cache"] = {
            "size_gb": getattr(
                self,
                "_runtime_env_pip_cache_size_gb",
                DEFAULT_RUNTIME_ENV_PIP_CACHE_SIZE_GB,
            ),
            "requested": getattr(self, "_runtime_env_pip_cache_requested", None),
            "applied": pip_cache_applied,
            "scope": pip_cache_scope,
            "state": {
                "cluster": "applied",
                "head-only": "applied on the head node only",
                "none": "not applied",
            }[pip_cache_scope],
            "detail": pip_cache_detail,
        }

        return status

    def _find_ray_executable(self) -> str:
        """
        Find the Ray executable path in the current Python environment.

        Returns:
            str: Path to the Ray executable

        Raises:
            FileNotFoundError: If Ray executable can not be found with 'which' command
        """
        try:
            ray_path = subprocess.run(
                ["which", "ray"], capture_output=True, text=True, check=True
            ).stdout.strip()
        except FileNotFoundError:
            raise FileNotFoundError("Ray executable not found")

        self.logger.debug(f"Ray executable found at: {ray_path}")
        return str(ray_path)

    def _find_serve_executable(self) -> str:
        """
        Find the Ray Serve executable path in the current Python environment.

        Returns:
            str: Path to the Ray Serve executable

        Raises:
            FileNotFoundError: If Ray Serve executable can not be found with 'which' command
        """
        try:
            serve_path = subprocess.run(
                ["which", "serve"], capture_output=True, text=True, check=True
            ).stdout.strip()
        except FileNotFoundError:
            raise FileNotFoundError("Ray Serve executable not found")

        self.logger.debug(f"Ray Serve executable found at: {serve_path}")
        return str(serve_path)

    def _check_slurm_available(self) -> None:
        """
        Check if SLURM is available on the system.

        Verifies that the SLURM workload manager is installed and accessible
        by attempting to run the 'sinfo' command.

        Raises:
            RuntimeError: If SLURM is not available or 'sinfo' command fails
        """
        try:
            subprocess.run(["sinfo"], capture_output=True, text=True, check=True)
        except FileNotFoundError:
            self.logger.error(
                "SLURM is not available. Please ensure you are running this on a SLURM-managed HPC system."
            )
            raise RuntimeError("SLURM is not available")

    def _check_ray_temp_dir_length(self, ray_temp_dir: Path) -> None:
        # Simulate the longest possible session directory name
        session_name = datetime.now().strftime(
            "session_%Y-%m-%d_%H-%M-%S_999999_9999999"
        )
        full_path = str(ray_temp_dir / session_name / "sockets" / "plasma_store")
        path_length = len(full_path.encode("utf-8"))

        if path_length > 107:
            self.logger.debug(f"Simulated path: {full_path}")
            self.logger.debug(f"Path length in bytes: {path_length}")
            raise ValueError(
                "Plasma store path length would exceed 107 bytes (current length: "
                f"{path_length}) with the specified Ray temp directory configuration "
                f"'{ray_temp_dir}'. Please choose a shorter path for the Ray temp directory."
            )

    def _acquire_lock(self, ray_temp_dir: Path) -> None:
        """
        Acquire an exclusive lock for the Ray temp directory using filesystem-based
        atomic operations.

        Uses atomic file creation to prevent multiple BioEngine workers from using
        the same Ray temp directory.

        Args:
            ray_temp_dir: Path to the Ray temporary directory

        Raises:
            RuntimeError: If another BioEngine worker is already using this directory
        """
        self.lock_file = ray_temp_dir / "bioengine.lock"
        process_info = (
            f"pid:{os.getpid()},uid:{uuid.uuid4().hex[:8]},started:{time.time()}"
        )

        if self.lock_file.exists():
            # Lock file exists, check if it's from a stale process
            self.logger.info(f"Lock file already exists: {self.lock_file}")

            # Attempt to read and validate the existing lock file
            try:
                with self.lock_file.open("r") as f:
                    existing_info = f.read().strip()

                # Try to extract PID from lock file content
                if existing_info.startswith("pid:"):
                    try:
                        pid_str = existing_info.split(",")[0].split(":")[1]
                        existing_pid = int(pid_str)

                        # Check if the process is still running
                        try:
                            # In container restarts, PID values (especially PID 1) can be reused.
                            # If the lock PID equals our current PID, treat the lock as stale.
                            if existing_pid == os.getpid():
                                self.logger.info(
                                    "Lock file PID matches current process PID; treating lock as stale."
                                )
                                raise ProcessLookupError()

                            os.kill(
                                existing_pid, 0
                            )  # Signal 0 checks if process exists
                            # Process is still running - cannot acquire lock
                            raise RuntimeError(
                                f"Ray session is already active in '{ray_temp_dir}' "
                                f"(PID: {existing_pid}). Please stop the existing Ray cluster "
                                "before starting a new one."
                            )
                        except ProcessLookupError:
                            # Process no longer exists, remove stale lock and retry
                            self.logger.info(
                                f"Removing stale lock file from non-existent process {existing_pid}"
                            )

                    except (ValueError, IndexError):
                        # Cannot parse PID, treat as stale lock
                        self.logger.info(
                            f"Removing malformed lock file: {existing_info}"
                        )
                else:
                    # Not standard format, treat as potentially stale
                    self.logger.info(
                        f"Removing potentially stale lock file: {existing_info}"
                    )

            except (OSError, IOError) as e:
                # Error reading lock file, assume it's corrupted
                self.logger.info(f"Removing corrupted lock file due to error: {e}")

            # Remove stale lock file before creating new one
            self.lock_file.unlink(missing_ok=True)

        # Try to create lock file atomically (exclusive creation)
        with self.lock_file.open("x") as f:
            f.write(process_info)
            f.flush()
            os.fsync(f.fileno())

        self._owns_lock = True
        self.logger.info(f"Successfully acquired lock: {self.lock_file}")

    def _set_cluster_ports(self) -> None:
        """
        Update cluster configuration with available ports.

        Checks for port availability and updates the ray_cluster_config
        dictionary with the next available ports for all Ray services.
        Also sets worker port ranges based on the client server port.
        """

        search_steps = {
            "head_node": 1,
            "node_manager": 100,
            "object_manager": 100,
            "redis_shard": 100,
            "serve": 1,
            "dashboard": 1,
            "client_server": 10000,
        }

        # Find free ports for all services; keep sockets until all ports are found
        sockets = []
        for port_name, step in search_steps.items():
            desired_port = self.ray_cluster_config["ports"][port_name]
            # Dashboard always binds to localhost, so check against 127.0.0.1
            check_ip = (
                "127.0.0.1"
                if port_name == "dashboard"
                else self.ray_cluster_config["head_node_address"]
            )
            free_port, s = acquire_free_port(
                port=desired_port,
                step=step,
                ip=check_ip,
                keep_open=True,
            )
            sockets.append(s)

            if free_port != desired_port:
                self.logger.warning(
                    f"Port {desired_port} for '{port_name}' is not available. Using {free_port} instead."
                )
            self.ray_cluster_config["ports"][port_name] = free_port

        # After finding all ports, close the sockets
        for s in sockets:
            s.close()

        self.ray_cluster_config["ports"]["min_worker"] = (
            self.ray_cluster_config["ports"]["client_server"] + 1
        )
        self.ray_cluster_config["ports"]["max_worker"] = (
            self.ray_cluster_config["ports"]["client_server"] + 9998
        )
        # Until this runs, ``ports`` holds the CONFIGURED values, which are
        # defaults every worker on the node shares. ``_find_cluster_processes``
        # reads this before attributing a process by GCS address.
        self._ports_resolved = True

    def _update_symlink(self, ray_temp_dir: Path) -> None:
        """
        Update the 'session_latest' symlink to use a relative path.

        Raises an error if the symlink does not exist or is not a symlink.
        """
        symlink_path = ray_temp_dir / "session_latest"
        if symlink_path.is_symlink():
            # Get the target of the symlink
            symlink_target = symlink_path.readlink()
            relative_symlink_target = Path(symlink_target.name)
            self.logger.debug(
                f"Changing symlink target from '{symlink_target}' to '{relative_symlink_target}'"
            )
            symlink_path.unlink()
            symlink_path.symlink_to(relative_symlink_target)
        else:
            self.logger.error(f"Symlink '{symlink_path}' does not exist")
            raise FileNotFoundError(f"Symlink '{symlink_path}' does not exist")

    async def _generate_cdi_spec(self) -> None:
        """Emit a podman-4.9.3-compatible CDI spec for nested-GPU passthrough.

        Container-as-runtime replicas run in a nested podman container; the
        only GPU injector that works there is native podman CDI
        (``--device nvidia.com/gpu=all``). Two host-specific fixups are baked
        in because the recipe was validated on a double-nested cgroup-v1 host:

        * ``--disable-hook update-ldcache`` — the ldcache hook runs ``ldconfig``
          via a mount op that fails in the nested container; the driver libs
          are reached via ``LD_LIBRARY_PATH`` instead (exported below and read
          by ``bootstrap._with_pkg`` as a podman ``-e`` run option).
        * down-version to ``cdiVersion: 0.6.0`` and strip the 0.7.0-only
          ``additionalGids`` field — podman 4.9.3's CDI parser predates 0.7.0.

        No-op with a warning if ``nvidia-ctk`` is absent or the process is not
        root (a rootless worker can't write ``/etc/cdi`` nor create a usable
        CUDA context anyway).
        """
        if os.geteuid() != 0:
            self.logger.warning(
                "enable_container_runtime is set but the worker is not running "
                "as root; skipping CDI generation. GPU container apps will fail."
            )
            return

        nvidia_ctk = shutil.which("nvidia-ctk")
        if not nvidia_ctk:
            self.logger.warning(
                "enable_container_runtime is set but 'nvidia-ctk' was not found; "
                "skipping CDI generation. GPU container apps will fail."
            )
            return

        cdi_path = "/etc/cdi/nvidia.yaml"
        await asyncio.to_thread(
            lambda: Path(cdi_path).parent.mkdir(parents=True, exist_ok=True)
        )

        proc = await asyncio.create_subprocess_exec(
            nvidia_ctk,
            "cdi",
            "generate",
            f"--output={cdi_path}",
            "--disable-hook",
            "update-ldcache",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await proc.communicate()
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(
                proc.returncode,
                "nvidia-ctk cdi generate",
                stderr=stderr.decode() if stderr else "Unknown error",
            )

        def _downversion_spec() -> None:
            lines = Path(cdi_path).read_text().splitlines()
            out = []
            for line in lines:
                if "additionalgids" in line.lower():
                    continue
                # additionalGids' numeric list items (e.g. `- 44`) would otherwise
                # orphan into the preceding deviceNodes list once the key is gone,
                # producing a bare number where podman expects a DeviceNode. No
                # other list entry in the spec is a bare integer, so drop them.
                if re.fullmatch(r"\s*-\s*\d+\s*", line):
                    continue
                if line.startswith("cdiVersion:"):
                    line = "cdiVersion: 0.6.0"
                out.append(line)
            Path(cdi_path).write_text("\n".join(out) + "\n")

        await asyncio.to_thread(_downversion_spec)

        # Point replicas' LD_LIBRARY_PATH at the host dir holding libcuda.so.1
        # (CDI mounts driver libs at their host paths inside the container).
        ld_dir = "/usr/lib64"
        ldconfig = shutil.which("ldconfig")
        if ldconfig:
            proc = await asyncio.create_subprocess_exec(
                ldconfig,
                "-p",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            stdout, _ = await proc.communicate()
            for line in stdout.decode().splitlines():
                if "libcuda.so.1" in line and "=>" in line:
                    ld_dir = str(Path(line.split("=>")[-1].strip()).parent)
                    break
        os.environ["BIOENGINE_CONTAINER_LD_LIBRARY_PATH"] = ld_dir

        self.logger.info(
            f"Generated CDI spec at {cdi_path} (cdiVersion 0.6.0); "
            f"container GPU LD_LIBRARY_PATH={ld_dir}"
        )

    def _detect_gpu_vram_mb(self) -> Optional[int]:
        """Return the managed GPU's VRAM in MB via nvidia-smi, or None.

        Only meaningful for a single-GPU head, where node-level ``VRAM_MB``
        equals the device's VRAM (the caller gates on that). Honours
        ``CUDA_VISIBLE_DEVICES`` so a worker pinned to a subset sees only the
        GPUs Ray manages. Returns None — deferring to the deploy-time fraction
        path, which reads the real managed GPU from the Ray dashboard — when
        nvidia-smi is unavailable or the visible GPUs differ in size (we can't
        tell which one Ray picked, so advertising either is unsafe).
        """
        query = [
            "nvidia-smi",
            "--query-gpu=memory.total",
            "--format=csv,noheader,nounits",
        ]
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible:
            query.append(f"--id={visible}")
        try:
            result = subprocess.run(query, capture_output=True, text=True, timeout=15)
        except (FileNotFoundError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        mems = [int(float(l)) for l in result.stdout.splitlines() if l.strip()]
        if not mems or len(set(mems)) != 1:
            return None
        return mems[0]

    def _head_memory_of_job(self) -> Tuple[Optional[int], Optional[float]]:
        """What Ray may use on the head of a SLURM cluster, see job_memory.py.

        Returns the memory for replicas and for the object store in GB, or None for
        both, and with it Ray's own guess, if the job has no limit.
        """
        limit = cgroup_memory_limit()
        if limit is None:
            return None, None
        replicas, object_store = ray_memory_of_job(limit)
        memory_in_gb = max(1, int(replicas / 1024**3))
        self.logger.info(
            f"This job may use {limit / 1024**3:.1f} GB of memory. By default Ray books "
            f"at most {memory_in_gb} GB of it on the head node for replicas "
            f"(--head-memory-in-gb) and uses {object_store / 1024**3:.1f} GB for its "
            "object store (--head-object-store-memory-in-gb)."
        )
        return memory_in_gb, object_store / 1024**3

    def _check_head_memory_budget(self) -> None:
        """Log a warning if the head memory reservation does not fit the host.

        Advisory only: any failure to read or compare is swallowed, and a
        warning never stops the cluster from starting.
        """
        reserved_gb = self.ray_cluster_config["head_memory_in_gb"]
        if reserved_gb is None:
            return
        try:
            meminfo = read_meminfo()
            warning = head_memory_budget_warning(
                reserved_gb=reserved_gb,
                mem_total_bytes=meminfo["MemTotal"],
                mem_available_bytes=meminfo["MemAvailable"],
                budget_fraction=self.ray_cluster_config["head_memory_budget_fraction"],
            )
        except Exception as e:
            self.logger.debug(f"Could not check the head memory budget: {e}")
            return

        if warning:
            self.logger.warning(warning)

    def _own_advertisement(self) -> Dict[str, Any]:
        """This worker's resource claim, as the census publishes it."""
        shm_size = host_census.shm_size_bytes()
        object_store_in_gb = self.ray_cluster_config["head_object_store_memory_in_gb"]
        if object_store_in_gb is not None:
            # A size of its own is all that Ray uses of the mount.
            object_store = int(object_store_in_gb * 1024**3)
            shm_size = object_store if shm_size is None else min(shm_size, object_store)
        return {
            "head_memory_in_gb": self.ray_cluster_config["head_memory_in_gb"],
            "shm_size_bytes": shm_size,
            "head_num_cpus": self.ray_cluster_config["head_num_cpus"],
            "head_num_gpus": self.ray_cluster_config["head_num_gpus"],
            "gpu_device_ids": host_census.visible_gpu_device_ids(),
            "mode": self.mode,
        }

    def _publish_host_census(self, stale_after_seconds: float) -> None:
        """Publish or refresh this worker's claim in the shared census.

        Advisory: a census directory that is missing, read-only or not mounted
        at all leaves the feature inert rather than failing the worker.
        """
        directory = host_census.census_dir()
        if directory is None or self.mode == "external-cluster":
            # In external-cluster mode the head is not ours to size, so this
            # worker holds no host reservation worth advertising.
            return
        try:
            host_census.write_advertisement(
                directory=directory,
                worker_id=host_census.worker_id(),
                stale_after_seconds=stale_after_seconds,
                resources=self._own_advertisement(),
            )
        except Exception as e:
            self.logger.debug(f"Could not publish the host census entry: {e}")

    def _withdraw_host_census(self) -> None:
        """Remove this worker's claim so co-tenants stop counting it."""
        directory = host_census.census_dir()
        if directory is None:
            return
        try:
            host_census.remove_advertisement(directory, host_census.worker_id())
        except Exception as e:
            self.logger.debug(f"Could not withdraw the host census entry: {e}")

    def _check_host_co_tenancy(self) -> List[str]:
        """Warnings about workers on this host whose claims collide with ours.

        Returns the warnings so the worker status can carry them too; logging
        them is the caller's job, because the status read must not log on every
        poll.
        """
        directory = host_census.census_dir()
        if directory is None or self.mode == "external-cluster":
            return []
        try:
            co_tenants = host_census.read_co_tenants(directory, host_census.worker_id())
            if not co_tenants:
                return []
            return host_census.co_tenancy_warnings(
                own=self._own_advertisement(),
                co_tenants=co_tenants,
                mem_total_bytes=read_meminfo()["MemTotal"],
                budget_fraction=self.ray_cluster_config["head_memory_budget_fraction"],
            )
        except Exception as e:
            self.logger.debug(f"Could not check host co-tenancy: {e}")
            return []

    async def _start_cluster(self) -> None:
        """Start Ray cluster head node with configured ports and resources.

        Initializes the Ray cluster head node with all configured settings,
        starts Ray Serve for model serving, and optionally starts the
        autoscaling system for SLURM environments. Handles port allocation,
        directory setup, and symlink management for containerized environments.

        Raises:
            RuntimeError: If Ray is already initialized.
            subprocess.CalledProcessError: If Ray startup command fails.
            Exception: For other initialization errors.
        """
        if self.ray_cluster_config["force_clean_up"]:
            self.logger.info("Forcing Ray cleanup...")
            try:
                await self._shutdown_head_node()
            except Exception as e:
                self.logger.error(f"Error during Ray cleanup: {e}")
        try:
            self.logger.info("Starting Ray cluster...")

            # Make sure the temporary directory exists (triggers better error message than Ray)
            ray_temp_dir = self.ray_cluster_config["ray_temp_dir"]
            await asyncio.to_thread(ray_temp_dir.mkdir, parents=True, exist_ok=True)

            # Check if a Ray cluster is already running using this temporary directory
            self._acquire_lock(ray_temp_dir)

            # Check and set cluster ports
            await asyncio.to_thread(self._set_cluster_ports)

            # Opt-in container-as-runtime: emit a podman-compatible CDI spec so
            # GPU apps can run inside their image (single-machine mode only).
            if self.enable_container_runtime:
                await self._generate_cdi_spec()

            self._check_head_memory_budget()

            # Advertise before reading, so two workers starting at once still
            # see each other rather than both finding an empty census.
            self._publish_host_census(host_census.STARTUP_STALE_AFTER_SECONDS)
            for warning in self._check_host_co_tenancy():
                self.logger.warning(warning)

            # Start ray as the head node with the specified parameters
            args = [
                "start",
                "--head",
                f"--num-cpus={self.ray_cluster_config['head_num_cpus']}",
                f"--num-gpus={self.ray_cluster_config['head_num_gpus']}",
                f"--node-ip-address={self.ray_cluster_config['head_node_address']}",
                f"--port={self.ray_cluster_config['ports']['head_node']}",
                f"--node-manager-port={self.ray_cluster_config['ports']['node_manager']}",
                f"--object-manager-port={self.ray_cluster_config['ports']['object_manager']}",
                f"--redis-shard-ports={self.ray_cluster_config['ports']['redis_shard']}",
                f"--ray-client-server-port={self.ray_cluster_config['ports']['client_server']}",
                f"--min-worker-port={self.ray_cluster_config['ports']['min_worker']}",
                f"--max-worker-port={self.ray_cluster_config['ports']['max_worker']}",
                "--include-dashboard=True",
                f"--dashboard-port={self.ray_cluster_config['ports']['dashboard']}",
                f"--temp-dir={ray_temp_dir}",
            ]

            # Replicas without a GPU ask for this label, see head_preference.py.
            if self.mode == "slurm":
                args.append(HEAD_LABEL_ARG)

            # Add memory limit if specified
            if self.ray_cluster_config["head_memory_in_gb"] is not None:
                memory_limit = self.ray_cluster_config["head_memory_in_gb"] * 1024**3
                args.append(f"--memory={memory_limit}")

            object_store_in_gb = self.ray_cluster_config[
                "head_object_store_memory_in_gb"
            ]
            if object_store_in_gb is not None:
                object_store_memory = int(object_store_in_gb * 1024**3)
                args.append(f"--object-store-memory={object_store_memory}")

            # Advertise real VRAM as a custom resource so apps declaring
            # gpu_memory_mb pack by memory. Only for a single-GPU head, where
            # the node-level VRAM_MB equals the device's VRAM; multi-GPU heads
            # fall through to the deploy-time fraction path, which Ray's
            # fractional GPU scheduler spreads across devices correctly.
            if self.ray_cluster_config["head_num_gpus"] == 1:
                vram_mb = await asyncio.to_thread(self._detect_gpu_vram_mb)
                if vram_mb:
                    args.append(f"--resources={json.dumps({'VRAM_MB': vram_mb})}")

            self.logger.debug(
                f"Ray start command: {self.ray_exec_path} {' '.join(args)}"
            )

            proc = await asyncio.create_subprocess_exec(
                self.ray_exec_path,
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()

            if proc.returncode != 0:
                error_msg = stderr.decode() if stderr else "Unknown error"
                raise subprocess.CalledProcessError(
                    proc.returncode, f"ray start", stderr=error_msg
                )

            self.logger.debug(
                f"Ray start command output:\n----------\n{stdout.decode()}"
            )

            # Start Ray Serve
            ray_address = f"{self.ray_cluster_config['head_node_address']}:{self.ray_cluster_config['ports']['head_node']}"
            args = [
                "start",
                "--address",
                ray_address,
                "--http-host",
                "0.0.0.0",
                "--http-port",
                str(self.ray_cluster_config["ports"]["serve"]),
            ]
            proc = await asyncio.create_subprocess_exec(
                self.serve_exec_path,
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()

            if proc.returncode != 0:
                error_msg = stderr.decode() if stderr else "Unknown error"
                raise subprocess.CalledProcessError(
                    proc.returncode, f"serve start", stderr=error_msg
                )

            # Change '<ray_temp_dir>/session_latest' symlink to use relative path instead of absolute (container) path
            # (needed when starting ray in container)
            await asyncio.to_thread(self._update_symlink, ray_temp_dir)

            # If running on a HPC system, use SlurmWorkers to manage worker nodes
            if self.mode == "slurm":
                # Initialize SlurmWorkers
                self.slurm_workers = SlurmWorkers(
                    ray_cluster=self, **self.ray_cluster_config["slurm"]
                )

            self.logger.info(f"Ray cluster with Ray Serve started on '{ray_address}'")

        except subprocess.CalledProcessError as e:
            self.logger.error(
                f"Ray start command failed with error code {e.returncode}:\n{e.stderr}"
            )
            raise e
        except Exception as e:
            self.logger.error(f"Error starting Ray cluster: {e}")
            raise e

    def _set_head_node_address(self) -> None:
        """Set the head node address based on the cluster configuration."""
        head_node_address = str(self.ray_cluster_config["head_node_address"])
        if head_node_address.startswith("ray://"):
            # Choose client server port for remote head node
            port = self.ray_cluster_config["ports"]["client_server"]
        else:
            # Choose GCS server port for local head node
            port = self.ray_cluster_config["ports"]["head_node"]
        self.address = f"{head_node_address}:{port}"
        self.logger.info(f"Ray head node address: {self.address}")

    def _set_serve_http_url(self) -> None:
        """Set the Ray Serve HTTP API base URL based on the head node address and port."""
        address = self.ray_cluster_config["head_node_address"].split("://")[-1]
        self.serve_http_url = (
            f"http://{address}:{self.ray_cluster_config['ports']['serve']}"
        )
        self.logger.info(f"Ray Serve HTTP URL: {self.serve_http_url}")

    async def _connect_to_cluster(
        self, retry_budget_seconds: float = RECONNECT_BUDGET_S
    ) -> ray.client_builder.ClientContext:
        """Connect to the Ray cluster using the configured head node address.

        Establishes a connection to an existing Ray cluster using the head node
        address. This method is used both for connecting to external clusters
        and for verifying connections after starting a new cluster.

        Args:
            retry_budget_seconds: How long to keep retrying a connection-level
                failure. Defaults to the reconnect budget so a reconnect from
                the monitoring loop fits inside one pass.

        Returns:
            ray.client_builder.ClientContext: Ray client context for the connected cluster

        Raises:
            RuntimeError: If Ray is already initialized.
            Exception: If connection to the Ray cluster fails.
        """
        try:
            # bootstrap.py references this upload via a content-hashed GCS URI
            # in every replica's py_modules; required in all cluster modes.
            context = await connect_with_retry(
                lambda: asyncio.to_thread(
                    ray.init,
                    address=self.address,
                    namespace="bioengine",
                    logging_format=stream_logging_format,
                    runtime_env={
                        "py_modules": [os.path.dirname(bioengine.__file__)],
                    },
                ),
                description=f"Connection to Ray cluster at '{self.address}'",
                logger=self.logger,
                total_seconds=retry_budget_seconds,
            )

            # Update Ray's logger formatters to use timezone-aware date format
            for handler in logging.getLogger("ray").handlers:
                if handler.formatter:
                    handler.formatter.datefmt = date_format

            # Create BioEngineProxy to access cluster state
            # TODO: Check 'exclude_head_node' setting when head cpus and gpus are set
            exclude_head_node = self.mode == "slurm"
            check_pending_resources = self.mode == "slurm"

            # In single-machine and SLURM modes, BioEngine starts the Ray
            # cluster and knows the dashboard port — pass the URL through
            # so the proxy actor does not need to look it up via private API.
            # The dashboard always binds to localhost; the proxy actor runs
            # on the head node so localhost resolves correctly there.
            if self.mode == "external-cluster":
                dashboard_url = None  # proxy actor will fall back internally
            else:
                dashboard_port = self.ray_cluster_config["ports"]["dashboard"]
                dashboard_url = f"http://127.0.0.1:{dashboard_port}"

            # Each BioEngine version gets its own detached proxy actor (the
            # name is version-suffixed in ``__init__``). Workers on the same
            # version share an actor; workers on different versions never
            # collide. Older actors self-evict after a long idle period.
            proxy_actor = BioEngineProxyActor.options(
                name=self.proxy_actor_name,
                namespace="bioengine",
                lifetime="detached",
                get_if_exists=True,
            )
            self.proxy_actor_handle = proxy_actor.remote(
                bioengine_version=bioengine.__version__,
                exclude_head_node=exclude_head_node,
                check_pending_resources=check_pending_resources,
                dashboard_url=dashboard_url,
            )

            # Test the connection by getting the cluster state
            await self._get_cluster_state_bounded()
            self.logger.info(
                f"Connected to Ray cluster at '{self.address}' with Serve HTTP URL {self.serve_http_url}"
            )

            await self._look_up_head_location(logging.WARNING)

            return context
        except Exception as e:
            self.logger.error(f"Failed to connect to existing Ray cluster: {e}")
            raise e

    async def _look_up_head_location(self, level: int) -> None:
        """Ask for the region of the head node until a country is known, if that is allowed.

        The actor there caches an answer, and never raises for a failed one.
        """
        if not self.location_lookup or (self.head_geo_location or {}).get(
            "country_name"
        ):
            return
        try:
            self.head_geo_location = await asyncio.wait_for(
                self.proxy_actor_handle.get_geo_location.remote(), timeout=15.0
            )
        except Exception as e:
            self.logger.log(level, f"No location of the Ray head node: {e}")

    def _own_ray_session_dirs(self) -> List[str]:
        """Names of the Ray session directories that exist under THIS worker's temp dir.

        This is the discriminator the process attribution actually needs, and
        the reason it is read off the filesystem instead of built from the
        configured path. The container launcher binds each worker's own host
        workspace directory to the *same* in-container path and rewrites
        ``--workspace-dir`` to match, so two workers on one node present an
        identical temp dir *string* while pointing at different directories.
        Listing the directory therefore sees this worker's sessions and not a
        co-tenant's, because the bind mount is what makes them different.

        ``bioengine.lock`` already relies on exactly this: it is keyed on the
        directory rather than on the path string, which is why two workers
        whose temp dir strings collide both acquire their lock and start
        instead of one refusing. Attribution now uses the same notion of
        identity the lock does.

        Returns an empty list when the directory cannot be read, which makes
        the caller claim nothing. That is deliberate: a worker that cannot
        read its own temp dir does not know what it owns, and the failure this
        guards against is terminating a process that belongs to someone else.
        """
        try:
            entries = os.listdir(str(self.ray_cluster_config["ray_temp_dir"]))
        except OSError:
            return []
        # 'session_latest' is Ray's symlink to the newest session, not a
        # session of its own; no Ray process names it on its command line.
        return [
            entry
            for entry in entries
            if entry.startswith("session_") and entry != "session_latest"
        ]

    def _find_cluster_processes(self) -> List[List["psutil.Process"]]:
        """Ray processes belonging to THIS cluster, in Ray's own kill order.

        Returns three buckets — raylet, everything else, gcs_server — because
        Ray requires that order: the raylet has to exit before the agents that
        fate-share with it, and the GCS has to exit last.

        A process is claimed only if it both matches one of Ray's own
        ``RAY_PROCESSES`` keywords and is attributable to this cluster. Ray's
        processes name this cluster's temp dir on their command line *and* the
        session directory under it, and both are required — see
        ``_own_ray_session_dirs`` for why the temp dir alone is not a cluster
        identity under the shipped container launcher. Task and actor workers
        are renamed ``ray::...`` and name neither, so they are claimed through
        their parent raylet.

        The Ray client server is the exception, and it is a weak one: it
        carries ``--address`` and no temp dir or session at all, so the GCS
        address is the only thing that can speak for it. **That address is not
        an identity by itself.** Both halves of it are shared — the configured
        port defaults to the same number for every worker, and under Apptainer
        the host network namespace is too — so it only distinguishes this
        worker once ``_set_cluster_ports`` has picked a free port AND this
        worker owns a session. Until then a process matching it is left alone
        and logged, because a starting worker that trusted the address claimed
        the co-tenant's client server.
        """
        # Trailing separator on purpose: a bare prefix match would claim a
        # sibling cluster at '<temp_dir>-other', and the second worker on a
        # node is exactly the one named that way.
        temp_dir = os.path.join(str(self.ray_cluster_config["ray_temp_dir"]), "")
        gcs_argument = (
            f"--address={self.ray_cluster_config['head_node_address']}:"
            f"{self.ray_cluster_config['ports']['head_node']}"
        )
        own_sessions = self._own_ray_session_dirs()
        # Anchored on a non-digit so that one session name cannot be a prefix
        # of another. Ray names them `session_<ts>_<usec>_<pid>`, so the only
        # way one is a prefix of a second is a trailing-digit difference --
        # owning `..._5` must not claim a co-tenant's `..._50`. It needs the
        # same microsecond to arise at all, so this guards the name format
        # rather than a live hazard.
        #
        # Anchoring on a trailing '/' would work equally well *today*, because
        # the temp-dir gate below already requires `<temp_dir>/`, so every
        # claimable process carries a slash-terminated session path. The digit
        # anchor is used because it does not depend on that coupling: it stays
        # correct if the gate is ever loosened, and it keeps matching the
        # `--session-name=session_X` and `--session_dir=<temp>/session_X`
        # forms, where the name ends the token.
        own_session_patterns = [
            re.compile(re.escape(session) + r"(?![0-9])") for session in own_sessions
        ]

        candidates = []
        for process in psutil.process_iter(["name", "cmdline", "ppid"]):
            try:
                name = process.info["name"] or ""
                argv = process.info["cmdline"] or []
            except psutil.Error:
                continue
            cmdline = subprocess.list2cmdline(argv)
            for index, (keyword, filter_by_cmd) in enumerate(RAY_PROCESSES):
                if keyword in (name if filter_by_cmd else cmdline):
                    candidates.append((process, index, cmdline, argv))
                    break

        # The GCS address is only an identity once this worker has resolved its
        # own ports AND owns a session. Before `_set_cluster_ports` runs,
        # `ports` holds the configured defaults -- 6379 for every worker -- and
        # under Apptainer the host network namespace is shared, so
        # `get_internal_ip()` agrees too. The address a starting worker builds
        # is then character-for-character the address the worker that already
        # owns 6379 is running on. The Ray client server carries `--address`
        # and NO temp dir or session (see Ray's `start_ray_client_server`), so
        # the session check below cannot exclude it, and a starting worker's
        # forced cleanup -- which runs BEFORE `_set_cluster_ports` -- would
        # terminate the co-tenant's client server and then report "All Ray
        # processes stopped successfully" having owned nothing.
        address_identifies_us = bool(own_sessions) and getattr(
            self, "_ports_resolved", False
        )

        claimed = set()
        disowned = []
        unattributable = []
        for process, _, cmdline, argv in candidates:
            # Compared whole, not as a substring: ':6379' is a prefix of
            # ':63790', and the Ray client server is the only process that
            # identifies its cluster by address rather than by temp dir.
            if gcs_argument in argv:
                if address_identifies_us:
                    claimed.add(process.pid)
                else:
                    unattributable.append(process.pid)
                continue
            if temp_dir not in cmdline:
                continue
            if any(pattern.search(cmdline) for pattern in own_session_patterns):
                claimed.add(process.pid)
            else:
                disowned.append(process.pid)

        if unattributable:
            # Deliberately not claimed, and deliberately loud. One of these is
            # a co-tenant's client server, which must not be touched. Another
            # is this worker's OWN client server orphaned by a previous run,
            # which is then leaked: it names no session, so nothing here can
            # tell the two apart. Leaking a port is recoverable --
            # `acquire_free_port` simply picks another -- and killing another
            # worker's client server is not, so the tie is broken that way.
            self.logger.warning(
                f"Left {len(unattributable)} Ray process(es) alone that match "
                f"this cluster's GCS address '{gcs_argument}': pids "
                f"{sorted(unattributable)}. The address is not yet this "
                "worker's own identity (ports resolved: "
                f"{getattr(self, '_ports_resolved', False)}, own Ray sessions: "
                f"{len(own_sessions)}), so it cannot be told from a co-tenant's. "
                "If one of these is an orphaned client server of this worker's, "
                "it is leaking a port and can be stopped by hand."
            )

        if disowned:
            # Not an error. On a node where another worker's container binds a
            # different host directory to the same in-container path, these
            # are that worker's processes and leaving them alone is the whole
            # point. It is logged because it is also what a worker would
            # report if its own session directory had been removed from under
            # a running cluster, and the two are worth telling apart by hand.
            self.logger.info(
                f"Left {len(disowned)} Ray process(es) alone: pids "
                f"{sorted(disowned)} name this worker's Ray temp dir "
                f"'{temp_dir}' but none of its own Ray sessions "
                f"{sorted(own_sessions)}. Most likely another worker that binds "
                "a different host directory to the same in-container path; the "
                "other way to reach this state is one of this worker's own "
                "session directories having been removed while its cluster ran."
            )

        # Workers are renamed, so they identify no cluster themselves; the
        # raylet that owns them does. Repeat until nothing new is claimed, so
        # a worker that respawned a child is not left behind.
        while True:
            adopted = {
                process.pid
                for process, _, _, _ in candidates
                if process.pid not in claimed and process.info["ppid"] in claimed
            }
            if not adopted:
                break
            claimed |= adopted

        buckets = [[], [], []]
        last_index = len(RAY_PROCESSES) - 1
        for process, index, _, _ in candidates:
            if process.pid not in claimed:
                continue
            bucket = 0 if index == 0 else (2 if index == last_index else 1)
            buckets[bucket].append(process)
        return buckets

    async def _shutdown_head_node(self, grace_period: int = 30) -> None:
        """Shutdown the Ray cluster head node.

        Only this cluster's processes are stopped. ``ray stop`` is deliberately
        not used: it takes no cluster selector and kills every Ray process the
        user owns on the node, which on a shared login node means stopping one
        worker silently kills every other worker of the same account.

        What makes that true is ``_find_cluster_processes`` attributing by the
        Ray session directories that exist under this worker's own temp dir,
        not by the temp dir path alone, and declining to attribute by GCS
        address until that address is this worker's own. Read that docstring
        before weakening either rule: under the shipped container launcher
        every worker on a node presents the identical temp dir string, and
        before ``_set_cluster_ports`` runs they present the identical GCS
        address too. A selector that trusted the string claimed a co-tenant's
        Ray processes, and one that trusted the address claimed its client
        server — both terminated here, and both the precise failure the
        paragraph above promises is designed out.

        One gap is accepted rather than closed: a client server orphaned by a
        previous run of THIS worker names no session, so a startup cleanup
        cannot recognise it either and leaves it running. That leaks a port,
        which ``acquire_free_port`` routes around, and it is logged.

        Args:
            grace_period: Grace period in seconds for graceful shutdown.
                         If negative, performs force shutdown instead.
        """
        self.logger.info(
            f"Starting graceful shutdown of Ray head node (grace period: {grace_period}s)..."
        )
        buckets = await asyncio.to_thread(self._find_cluster_processes)

        found = sum(len(bucket) for bucket in buckets)
        if not found:
            self.logger.info("Did not find any active Ray processes.")
            return

        force = grace_period < 0
        bucket_grace = max(grace_period, 0) / len(buckets)
        remaining = []
        for bucket in buckets:
            for process in bucket:
                try:
                    process.kill() if force else process.terminate()
                except psutil.Error:
                    pass
            _, alive = await asyncio.to_thread(
                psutil.wait_procs, bucket, timeout=bucket_grace
            )
            for process in alive:
                try:
                    process.kill()
                except psutil.Error:
                    pass
            await asyncio.to_thread(psutil.wait_procs, alive, timeout=2)
            remaining.extend(process for process in alive if process.is_running())

        if remaining:
            self.logger.warning(
                f"Some Ray processes could not be stopped: "
                f"{found - len(remaining)} of {found} exited within the grace "
                f"period {grace_period}s; the rest were killed."
            )
        else:
            self.logger.info("All Ray processes stopped successfully")

    async def check_connection(self) -> None:
        """Check if Ray cluster is initialized and connected.

        Raises:
            RuntimeError: If Ray is not initialized.
        """
        # Initialize Ray if RayCluster is running and Ray is not initialized
        if not self.is_ready.is_set():
            raise RuntimeError("Ray cluster is not running")

        if ray.is_initialized():
            return

        async with self._connect_lock:
            # Re-check: a peer may have reconnected while we waited.
            if ray.is_initialized():
                return
            self.logger.warning("Ray client disconnected. Reconnecting...")
            # In external-cluster mode the Ray Client global state retains
            # `allow_multiple=True` from the previous gRPC session even after
            # is_initialized() returns False — a bare ray.init() then raises
            # "client has already connected with allow_multiple=True" and
            # the auto-recovery loop wedges. Shut down first to clear it.
            # Skip the shutdown in single-machine / SLURM modes where it
            # would stop the local cluster itself.
            if self.mode == "external-cluster":
                try:
                    await asyncio.to_thread(ray.shutdown)
                except Exception as e:
                    self.logger.debug(f"ray.shutdown() during reconnect raised: {e}")
                self.proxy_actor_handle = None
            await self._connect_to_cluster()

    async def reconnect(self) -> None:
        """Tear down the Ray Client session and re-run the connection sequence.

        Re-acquires every detached actor handle the worker holds:
        ``BioEngineProxyActor`` (re-attached via ``get_if_exists=True``), and
        — implicitly, on the next ``serve.*`` call — the Ray Serve controller.
        Use this when a server-side actor restart has invalidated our handles
        (see ``_is_stale_handle_error``); Ray Client does not auto-recover.

        Notes:
            ``ray.shutdown()`` only tears down our gRPC session, not the
            cluster, so this is safe in external-cluster mode. For
            single-machine/SLURM modes ``ray.shutdown()`` would stop the
            cluster itself, so reconnect is only valid when the worker is a
            Ray Client (i.e. external-cluster mode).
        """
        if self.mode != "external-cluster":
            raise RuntimeError(
                "RayCluster.reconnect() is only safe in external-cluster mode; "
                f"current mode is '{self.mode}'."
            )

        async with self._connect_lock:
            self.logger.warning("Reconnecting Ray Client to refresh stale handles...")
            try:
                await asyncio.to_thread(ray.shutdown)
            except Exception as e:
                self.logger.debug(f"ray.shutdown() during reconnect raised: {e}")
            # Drop the stale proxy actor handle before re-acquiring it; otherwise
            # callers racing against the reconnect could hold and use it.
            self.proxy_actor_handle = None
            await self._connect_to_cluster()
            # Ray Serve caches a module-global client bound to the previous
            # session's controller actor; ray.shutdown()/reconnect does not
            # reset it, so the next serve.* call keeps hitting the dead
            # controller ("doesn't have a handle for"). Drop it so serve.*
            # re-resolves the live controller, or cleanly reports that no
            # instance is running (which triggers in-place app recovery).
            try:
                from ray import serve as _serve

                _serve.context._set_global_client(None)
            except Exception as e:
                self.logger.debug(
                    f"Could not reset Ray Serve global client during reconnect: {e}"
                )
            self.logger.info("Ray Client reconnected; handles refreshed.")

    async def call_with_reconnect(self, fn, *args, **kwargs):
        """Run a blocking Ray API call with one automatic stale-handle recovery.

        Executes ``fn(*args, **kwargs)`` on a thread (Ray's public ``serve.*``
        functions are synchronous). If the call raises a stale-handle error
        the worker reconnects and retries once. Any other exception, or a
        second stale-handle error after reconnect, propagates to the caller.

        Args:
            fn: A blocking callable that performs a Ray operation
                (e.g. ``ray.serve.status``, ``ray.serve.run``,
                ``ray.serve.delete``, ``ray.serve.get_app_handle``).
            *args, **kwargs: Forwarded to ``fn``.

        Returns:
            Whatever ``fn`` returns.

        Raises:
            The exception ``fn`` raises if it is not a stale-handle error, or
            if the retry after reconnect also fails.
        """
        if getattr(self, "mode", None) in ("single-machine", "slurm"):
            return await self._call_local_ray(fn, *args, **kwargs)

        try:
            return await asyncio.to_thread(fn, *args, **kwargs)
        except Exception as exc:
            if not _is_stale_handle_error(exc):
                raise
            self.logger.warning(
                f"Stale Ray Client handle detected calling "
                f"{getattr(fn, '__name__', repr(fn))!r}: {exc!s}. "
                f"Reconnecting Ray Client and retrying once."
            )
            await self.reconnect()
            return await asyncio.to_thread(fn, *args, **kwargs)

    async def _call_local_ray(self, fn, *args, **kwargs):
        """Run a blocking call into the Ray this worker started, with a time limit.

        There is no reconnect here: ``ray.shutdown()`` would stop the cluster itself.

        Raises:
            RayCallTimeoutError: The call did not return in time, or earlier calls are
                still stuck and no new one is started.
        """
        name = getattr(fn, "__name__", repr(fn))
        self._abandoned_calls = [t for t in self._abandoned_calls if not t.done()]
        stuck = len(self._abandoned_calls)
        waited = time.monotonic() - self._last_abandoned_at
        if stuck >= _ABANDONED_CALLS_MAX or (
            stuck >= _ABANDONED_CALLS_FREE and waited < _ABANDONED_CALL_RETRY_S
        ):
            raise RayCallTimeoutError(
                f"Not calling {name!r}: {stuck} earlier calls into Ray have not returned."
            )

        timeout = (
            LOCAL_RAY_DELETE_TIMEOUT_S if name == "delete" else LOCAL_RAY_CALL_TIMEOUT_S
        )
        task = asyncio.ensure_future(_run_in_daemon_thread(fn, *args, **kwargs))
        # Read the outcome in any case, so that a late failure is not reported as unhandled.
        task.add_done_callback(lambda t: t.cancelled() or t.exception())
        done = ()
        try:
            done, _ = await asyncio.wait({task}, timeout=timeout)
        finally:
            if not task.done():
                self._abandoned_calls.append(task)
                self._last_abandoned_at = time.monotonic()
        if not done:
            raise RayCallTimeoutError(
                f"Ray did not answer {name!r} within {timeout:.0f}s."
            )
        return task.result()

    def _remember_local_ray_processes(self) -> None:
        """Keep hold of the raylet and the GCS server that this worker just started.

        The processes themselves are remembered, not how to find them: a lookup by
        session directory comes back empty for a healthy cluster whose directory in the
        temp folder was cleaned away.
        """
        try:
            raylets, _, gcs = self._find_cluster_processes()
        except Exception as e:  # must not stop a worker whose Ray just started
            self.logger.warning(f"Could not list the processes of this Ray: {e}")
            return
        if len(raylets) == 1 and len(gcs) == 1:
            self._local_ray_processes = [raylets[0], gcs[0]]
        else:
            self.logger.warning(
                f"Found {len(raylets)} raylet and {len(gcs)} GCS processes of this "
                "worker, expected one of each. The worker will not notice by itself if "
                "its Ray is lost."
            )

    def local_ray_lost_seconds(self) -> Optional[float]:
        """For how long the Ray this worker started has been gone. None if it is alive.

        Gone means that its raylet or its GCS server no longer exists as a process. Ray
        starts neither of them again, so this cannot be confused with a slow answer. None
        also stands for "not known": an external cluster, or processes never found.
        """
        for process in self._local_ray_processes:
            try:
                alive = (
                    process.is_running() and process.status() != psutil.STATUS_ZOMBIE
                )
            except psutil.NoSuchProcess:
                alive = False
            except psutil.Error:
                continue
            if not alive:
                now = time.monotonic()
                if self._local_ray_lost_at is None:
                    self._local_ray_lost_at = now
                return now - self._local_ray_lost_at
        self._local_ray_lost_at = None
        return None

    async def discard_lost_local_ray(self) -> None:
        """Clean up after a lost local Ray without calling into it, before an exit."""
        self.is_ready.clear()
        self._withdraw_host_census()
        try:
            await self._shutdown_head_node(grace_period=-1)
        finally:
            if self.lock_file and self.lock_file.exists():
                self.lock_file.unlink()

    async def _get_cluster_state_bounded(self):
        """Fetch cluster state with a ceiling on the round trip.

        A head node that has stopped answering without dying leaves this call
        pending forever, and because the monitoring steps are sequential
        awaits that one wait stops the whole pass — app recovery and
        proxy-token renewal included. ``TimeoutError`` is not a stale-handle
        error, so it propagates to the per-step error path and counts towards
        ``_monitor_consecutive_errors`` rather than triggering a reconnect.
        """
        # Read the handle once: ``reconnect()`` nulls it without holding
        # anything this helper waits on, so a check against the attribute
        # could still be followed by a dereference of ``None``.
        handle = self.proxy_actor_handle
        if handle is None:
            raise ProxyHandleAbsentError(
                "No proxy actor handle — the Ray Client session is not connected"
            )
        return await asyncio.wait_for(
            handle.get_cluster_state.remote(),
            timeout=CLUSTER_STATE_TIMEOUT_S,
        )

    def _is_recoverable_handle_error(self, exc: BaseException) -> bool:
        """Can a reconnect plausibly fix this, for this worker?

        An absent handle and a stale one are both re-acquired by
        ``_connect_to_cluster()``, so both route to ``reconnect()`` — but only
        for a Ray Client. In single-machine / SLURM modes the handle is set
        during startup and never dropped, so a ``None`` there means the
        cluster was never connected, which a reconnect cannot fix and
        ``reconnect()`` refuses to attempt.
        """
        if isinstance(exc, ProxyHandleAbsentError):
            return self.mode == "external-cluster"
        return _is_stale_handle_error(exc)

    async def _get_cluster_state_with_reconnect(self):
        """Fetch cluster state, recovering once from a stale or absent handle.

        The cached ``proxy_actor_handle`` is invalidated when the head node /
        proxy actor is recycled, and dropped outright while a reconnect is in
        flight; reconnect re-acquires it via ``get_if_exists=True`` so the
        retry lands on a live actor. Exactly one retry — a reconnect that
        keeps failing propagates to the per-step error path and counts towards
        ``_monitor_consecutive_errors``, same as a timeout.
        """
        try:
            return await self._get_cluster_state_bounded()
        except Exception as exc:
            if not self._is_recoverable_handle_error(exc):
                raise
            self.logger.warning(
                f"Unusable proxy actor handle in monitor_cluster: {exc!s}. "
                f"Reconnecting and retrying once."
            )
            await self.reconnect()
            return await self._get_cluster_state_bounded()

    async def monitor_cluster(self) -> None:
        """Monitor cluster status and update worker nodes history."""
        try:
            # Refresh first: an unrefreshed advertisement ages out and this
            # worker's claim silently stops counting for its co-tenants.
            try:
                self._publish_host_census(self.census_stale_after_seconds)
                self._co_tenancy_warnings = self._check_host_co_tenancy()
                self._census_failure = None
            except Exception as e:
                # Not a reason to leave out the rest, scaling among it. Said once.
                if getattr(self, "_census_failure", None) != repr(e):
                    self._census_failure = repr(e)
                    self.logger.warning(
                        f"Failed to look for other workers on this computer: {e!r}"
                    )

            # Get the current status of the cluster from the BioEngineProxy
            cluster_status = await self._get_cluster_state_with_reconnect()

            self.cluster_status_history[time.time()] = cluster_status

            # Limit the history size
            if len(self.cluster_status_history) > self.max_status_history_length:
                self.cluster_status_history.popitem(last=False)

            await self._look_up_head_location(logging.DEBUG)

            # Check if SLURM workers need to scale
            if self.slurm_workers:
                # Snapshot the squeue state so the public status response can
                # surface queued/running job timing without ever doing IO on
                # the read path.
                try:
                    self._last_slurm_jobs = await self.slurm_workers.get_job_status()
                except Exception as e:
                    self.logger.warning(f"Failed to snapshot SLURM job status: {e}")
                await self.slurm_workers.check_scaling()
        except Exception as e:
            self.logger.error(f"Error monitoring cluster: {e}")
            raise e

    async def start(self) -> None:
        """Start the Ray cluster based on the configured mode.

        Depending on the mode, this method will either start a new Ray cluster
        head node, connect to an existing cluster, or perform no action if already
        connected. After starting the cluster, it launches a background monitoring
        task to continuously track cluster status.

        Raises:
            RuntimeError: If the cluster is already running.
            Exception: For other startup errors.
        """
        if self.is_ready.is_set():
            raise RuntimeError("Ray cluster is already running")

        if ray.is_initialized():
            raise RuntimeError(
                "Ray is already initialized. Please stop the existing Ray instance before starting the cluster."
            )

        try:
            # If cluster is not an already running external cluster, start the Ray cluster head node
            if self.mode != "external-cluster":
                await self._start_cluster()

            self.start_time = time.time()

            # Connect a client to the Ray cluster
            self._set_head_node_address()
            self._set_serve_http_url()
            await self._connect_to_cluster(STARTUP_CONNECT_BUDGET_S)
            if self.mode != "external-cluster":
                await asyncio.to_thread(self._remember_local_ray_processes)

            # Do a first cluster status check
            await self.monitor_cluster()

            self.is_ready.set()

            self.logger.info("Ray cluster started successfully.")

        except Exception as e:
            self.logger.error(f"Error in cluster startup: {e}")
            await self.stop()
            raise e

    async def stop(self) -> None:
        """Stop Ray cluster and all worker nodes.

        Performs a graceful shutdown of the Ray cluster including stopping
        all workers (if running in SLURM mode), disconnecting from the
        cluster, stopping Ray Serve, and canceling any remaining SLURM jobs.

        Raises:
            OSError: If Ray executable is not reachable.
            subprocess.CalledProcessError: If Ray stop command fails.
            Exception: For other shutdown errors.
        """
        try:
            self.is_ready.clear()
            self.start_time = None

            # Withdraw the census claim before the slow part of shutdown, so a
            # co-tenant starting during it does not count memory we are giving
            # back.
            self._withdraw_host_census()

            # Shutdown all SLURM workers if running in SLURM mode
            if self.slurm_workers:
                try:
                    await self.slurm_workers.close_all()
                except Exception as e:
                    # Log the error but do not raise, as we still want to attempt Ray shutdown
                    self.logger.error(f"Error shutting down SLURM workers: {e}")

            # Shutdown the Ray cluster head node if it is not in external-cluster mode
            if self.mode != "external-cluster":
                # Shutdown Ray Serve first while Ray client is still connected
                self.logger.info("Shutting down Ray Serve...")
                try:
                    await asyncio.to_thread(serve.shutdown)
                    self.logger.info("Ray Serve shut down successfully.")
                except Exception as e:
                    # Log the error but do not raise, as we still want to attempt Ray shutdown
                    self.logger.error(f"Error shutting down Ray Serve: {e}")

                # Disconnect from Ray cluster
                if ray.is_initialized():
                    self.logger.info("Disconnecting from Ray cluster...")
                    try:
                        await asyncio.to_thread(ray.shutdown)
                        self.logger.info("Ray cluster disconnected successfully.")
                    except Exception as e:
                        self.logger.error(f"Error disconnecting from Ray cluster: {e}")

                # Shutdown the Ray cluster head node
                try:
                    await self._shutdown_head_node(grace_period=30)
                except OSError as e:
                    if (
                        e.errno == 107
                        and os.environ.get("APPTAINER_BIND", None) is not None
                    ):
                        self.logger.warning(
                            "Ray executable is not reachable. This may be due to the container's overlay filesystem being torn down."
                        )
            else:
                # Just disconnect from Ray cluster for external clusters
                if ray.is_initialized():
                    self.logger.info("Disconnecting from Ray cluster...")
                    await asyncio.to_thread(ray.shutdown)
                    self.logger.info("Ray cluster disconnected successfully.")

        except Exception as e:
            self.logger.error(f"Error shutting down Ray cluster: {e}")
            raise e
        finally:
            # Release the lock file
            if self.lock_file and self.lock_file.exists():
                try:
                    self.lock_file.unlink()
                    self.logger.debug(f"Released lock file: {self.lock_file}")
                except (OSError, IOError) as e:
                    self.logger.warning(f"Failed to remove lock file: {e}")
            self.lock_file = None
            self.cluster_status_history.clear()
