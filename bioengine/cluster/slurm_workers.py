import asyncio
import hashlib
import logging
import math
import os
import re
import subprocess
import tempfile
import time
import weakref
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Union

import ray

from bioengine import __version__
from bioengine.cluster.job_memory import ray_memory_of_job
from bioengine.utils import create_logger

# A GPU drawing at least this much is doing real work by the same rule HPC sites
# use to reap allocations: NSC/Berzelius terminates a job whose moving-average
# power stays below 90 W (their measured idle level is ~52 W). Above that floor
# the node is not at risk, so there is no reason to take it away.
GPU_BUSY_POWER_WATTS = 90.0

# Where a worker records the SLURM job name it submits under, inside its own
# ``--worker-workspace-dir``. The launcher's exit-time cleanup reads it so that
# the name is computed in exactly one place; see ``_publish_job_name``.
SLURM_JOB_NAME_FILE = ".bioengine_slurm_job_name"

# Upper bound for a single nvidia-smi probe on a worker node. Generous because
# the task has to be scheduled through the raylet first; a node too wedged to
# answer within this is reported as unmeasurable, never as idle.
GPU_PROBE_TIMEOUT_SECONDS = 30

# Ray Serve's per-replica request counter, as exported by each node's own
# metrics agent. It is CUMULATIVE, which is the property this signal is chosen
# for: a request that starts and finishes between two sampling turns still
# leaves the count higher than it was, whereas an instantaneous GPU power
# reading misses it entirely. The series carries a ``replica`` label that is
# byte-equal to ``ReplicaDetails.replica_id``, which is how a count is
# attributed to the node Serve says the replica runs on.
#
# It rises only when a request ENDS, so it cannot show one that is still running.
# That is asked of the replica itself, see ``_serve_request_running``.
#
# ``ray_serve_replica_processing_queries`` is NOT used for either. It is a gauge,
# so a short call slips past it, and it does not show a long one reliably: Ray
# exports it only about every 10 s and it is absent from the endpoint in between
# (measured on Ray 2.55.1: present in 4 of 36 one-second scrapes of a running call).
SERVE_REQUEST_COUNTER_METRIC = "ray_serve_deployment_request_counter_total"

# Upper bound for one node-local read of that counter. Shorter than the GPU
# probe: this is an HTTP GET against a loopback port on the node itself, with no
# driver call behind it. A node that cannot answer in this window is reported as
# unmeasurable, never as idle.
SERVE_COUNTER_PROBE_TIMEOUT_SECONDS = 15

# Waits after a job that SLURM refused: 1, 2, 4, 8 minutes, then 10 each time.
# A refusal is forgotten when 10 more minutes pass without another attempt.
REFUSAL_WAIT_SECONDS = 60
REFUSAL_WAIT_MAX_SECONDS = 600

# States of a job that has ended or is ending. It holds nothing worth waiting for.
ENDED_JOB_STATES = frozenset(
    "BOOT_FAIL CANCELLED COMPLETED COMPLETING DEADLINE FAILED NODE_FAIL "
    "OUT_OF_MEMORY REVOKED SPECIAL_EXIT TIMEOUT".split()
)

# SLURM's own texts for "nobody answered". They say nothing about the account.
SLURM_IS_SILENT = (
    "Unable to contact slurm controller",
    "Socket timed out",
    "Zero Bytes",
)


def sbatch_directive(arg: str) -> str:
    """One ``#SBATCH`` line that hands ``arg`` to SLURM as a single argument.

    sbatch splits such a line at spaces, starts a comment at ``#`` and drops a
    backslash even inside single quotes, so ``shlex.quote`` is not enough. An
    argument without any of these characters is written as it is.
    """
    if re.search(r"[\s'\"#\\]", arg):
        escaped = arg.replace("\\", "\\\\").replace("'", "\\'")
        arg = f"'{escaped}'"
    return f"#SBATCH {arg}"


def slurm_error_reason(stderr: str) -> Optional[str]:
    """The reason in SLURM's own words, or None if the text is not SLURM's.

    The status of the worker is readable by its users, and an error text can name an
    account or a path. The part after these two prefixes is a fixed text of the SLURM
    library, so it is the only part that is passed on.
    """
    match = re.search(
        r"(?:Batch job submission failed|slurm_load_jobs error): *([^\n]+)",
        stderr or "",
    )
    return match.group(1).strip()[:200] if match else None


# How long a job may run without joining Ray before it is given up. Joining takes
# about 20 s with the container image on disk; a first pull of it takes minutes.
WORKER_JOIN_LIMIT_SECONDS = 900

# A job that is given up is cancelled again until SLURM answers. The breaks add up
# to 10 minutes, which covers a restart of the SLURM controller.
CANCEL_ATTEMPTS = 21
CANCEL_RETRY_SECONDS = 30

# Ray namespace Serve creates its replica actors in.
SERVE_ACTOR_NAMESPACE = "serve"

# Longest the GPU-churn brake will hold a scale-up back. The brake exists because
# a request that has already been satisfied and then released as never-used says
# nothing about whether satisfying it again will help, so asking SLURM at full
# speed spends allocation on nothing. It is deliberately a delay and not a
# refusal: a deployment nobody has called YET is indistinguishable from one
# nobody will ever call, so the first caller to arrive -- even hours later --
# must still get a GPU. One hour bounds the wait for that caller while cutting
# an unbounded loop to a handful of submissions.
GPU_CHURN_BACKOFF_MAX_SECONDS = 3600

# How often the per-job power sampler reads ``nvidia-smi``. A site that reaps on
# a moving average of power sees every second of a short call, so the sampler
# has to see it too: one reading per 60 s monitoring turn misses a call that
# starts and ends between two turns. Five seconds keeps the cost negligible (one
# ``nvidia-smi`` per GPU job every 5 s) while a call of a few seconds still moves
# the average.
GPU_POWER_SAMPLE_INTERVAL_SECONDS = 5.0

# A sampler whose newest reading is older than this is not describing the GPU
# any more (the thread died, ``nvidia-smi`` hangs), so its node is unmeasurable.
GPU_POWER_SAMPLE_STALE_SECONDS = 60.0


def update_power_ema(
    ema: Optional[float], sample: float, dt: float, tau: float
) -> float:
    """Advance an exponential moving average of power by one reading.

    The weight depends on the time since the previous reading, not on a fixed
    per-sample factor, so the average decays at the same rate however irregular
    the sampling is: ``tau`` is the time constant in seconds, and after ``tau``
    seconds at a new constant power the average has covered 63% of the step.
    The first reading seeds the average.
    """
    if ema is None:
        return float(sample)
    alpha = 1.0 - math.exp(-max(dt, 0.0) / tau)
    return ema + alpha * (float(sample) - ema)


def project_power_ema(ema: float, latest: float, horizon: float, tau: float) -> float:
    """Where the average will be ``horizon`` seconds from now if power stays at ``latest``.

    The worker cannot release a node instantly -- it drains, cancels, and waits
    for the next monitoring turn first -- so comparing the average as it is NOW
    against a site's floor answers too late. Projecting over that lead time
    answers the question that matters: will the average still be above the floor
    by the time the node is actually gone?
    """
    return latest + (ema - latest) * math.exp(-max(horizon, 0.0) / tau)


class GpuPowerSampler:
    """Ray actor that keeps a moving average of the power of the GPUs in one job.

    It runs inside the worker job, pinned there by the job's
    ``slurm_job_id:<id>`` resource, so ``nvidia-smi`` sees only the devices
    SLURM's gres cgroup gave this allocation. A daemon thread samples every
    ``interval`` seconds; ``read`` returns a snapshot. It books no CPU, so a
    node whose CPUs are fully reserved still gets measured.
    """

    def __init__(self, interval: float, tau: float):
        import threading

        self.interval = float(interval)
        self.tau = float(tau)
        self.started = time.time()
        self.ema: Dict[str, float] = {}
        self.latest: Dict[str, float] = {}
        self.samples = 0
        self.last_sample_time: Optional[float] = None
        self.last_error: Optional[str] = None
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            try:
                output = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=True,
                ).stdout
                self.ingest(output, time.time())
            except Exception as e:  # keep sampling; ``read`` reports the error
                with self._lock:
                    self.last_error = f"{type(e).__name__}: {e}"
            time.sleep(self.interval)

    def ingest(self, output: str, now: float) -> None:
        """Fold one ``nvidia-smi`` reading into the averages."""
        readings = {}
        for line in output.strip().splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) != 2:
                continue
            try:
                readings[fields[0]] = float(fields[1])
            except ValueError:
                # MIG instances report "[N/A]"; such a GPU is simply not measured.
                continue
        with self._lock:
            if not readings:
                self.last_error = f"no usable power reading: {output.strip()!r}"
                return
            dt = 0.0 if self.last_sample_time is None else now - self.last_sample_time
            for gpu, watts in readings.items():
                self.ema[gpu] = update_power_ema(self.ema.get(gpu), watts, dt, self.tau)
                self.latest[gpu] = watts
            self.samples += 1
            self.last_sample_time = now
            self.last_error = None

    def read(self) -> Dict[str, Any]:
        with self._lock:
            # The age is computed here, on the sampler's own clock, so a clock
            # offset between the head and the worker node cannot make a live
            # sampler look stale or a dead one look fresh.
            sample_age = (
                None
                if self.last_sample_time is None
                else time.time() - self.last_sample_time
            )
            return {
                "ema": dict(self.ema),
                "latest": dict(self.latest),
                "samples": self.samples,
                "sample_age": sample_age,
                "error": self.last_error,
            }


# Root of each worker job's Ray temp dir; the job id is appended. Shared by the
# job script and the scoped stop below, which finds a job's processes by it.
RAY_JOB_TEMP_ROOT = "/tmp/ray-"

# Job-script fragment that gives each worker job its own Ray ports and temp dir.
# A GPU node on an HPC site usually runs several jobs at once -- several of this
# worker's own 1-GPU jobs, or other users' Ray -- and they share one network
# namespace and one /tmp. `ray start` binds some agent ports at FIXED defaults
# (the dashboard agent's HTTP port is 52365), so the second raylet on a node
# failed with "bind: Address already in use" and the job ended within a minute.
# Measured on a SLURM site: two of this worker's jobs on one node, the second
# exiting after 38 s. Each port is drawn at random and checked free on this
# node; the temp dir is per job so two raylets never share a session directory.
# Plain bash on purpose: it runs on the compute node before the container.
RAY_PORT_SELECTION = r"""
RAY_PORTS_TAKEN=" "
RAY_NODE_IP=$(hostname -i 2>/dev/null | awk '{print $1}')
for RAY_PORT_NAME in NODE_MANAGER OBJECT_MANAGER DASHBOARD_AGENT_LISTEN DASHBOARD_AGENT_GRPC RUNTIME_ENV_AGENT METRICS_EXPORT; do
    RAY_PORT=""
    for RAY_PORT_TRY in $(seq 1 200); do
        # Below Linux's default ephemeral range (32768-60999), where an outbound
        # connection's source port would be invisible to the probe below.
        RAY_CANDIDATE=$(( 20000 + RANDOM % 12000 ))
        case "$RAY_PORTS_TAKEN" in *" $RAY_CANDIDATE "*) continue ;; esac
        # A connect that succeeds means something already listens there. Ray
        # binds some listeners to the node IP only, so probe that too.
        if ! (exec 3<>"/dev/tcp/127.0.0.1/$RAY_CANDIDATE") 2>/dev/null \
            && { [ -z "$RAY_NODE_IP" ] || ! (exec 3<>"/dev/tcp/$RAY_NODE_IP/$RAY_CANDIDATE") 2>/dev/null; }; then
            RAY_PORT=$RAY_CANDIDATE
            break
        fi
    done
    if [ -z "$RAY_PORT" ]; then
        echo "Could not find a free port for Ray's $RAY_PORT_NAME on $(hostname)" >&2
        exit 1
    fi
    RAY_PORTS_TAKEN="$RAY_PORTS_TAKEN$RAY_PORT "
    eval "RAY_${RAY_PORT_NAME}_PORT=$RAY_PORT"
done
RAY_TEMP_DIR="/tmp/ray-$SLURM_JOB_ID"
mkdir -p "$RAY_TEMP_DIR"
# Removed however the job ends short of SIGKILL: it holds the job's pip
# runtime environments, which can be gigabytes.
trap 'rm -rf "$RAY_TEMP_DIR"' EXIT
trap 'exit 143' TERM
echo "Ray ports:$RAY_PORTS_TAKEN temp dir: $RAY_TEMP_DIR"
""".strip()


# Stops only the Ray processes of ONE worker job, found by that job's temp dir
# in their command line. `ray stop` takes no selector and kills every Ray
# process the user owns on the node; two worker jobs of one user on one node
# share the PID namespace, so it killed the neighbour job's raylet and the
# replica on it. Runs detached, after a short pause, so the task that starts it
# can return before its own process is stopped with the rest of the job.
# It does not end the job: `ray start --block` names the temp dir without the
# trailing slash and is left alone. `_close_worker` cancels the job right after,
# and must keep doing so, or the job would hold its node until its time limit.
SCOPED_RAY_STOP = r"""
import os, signal, sys, time
marker = sys.argv[1]
time.sleep(float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
me = os.getpid()

def targets():
    found = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if marker in cmd:
            found.append(int(pid))
    return found

for sig, wait in ((signal.SIGTERM, 10.0), (signal.SIGKILL, 2.0)):
    pids = targets()
    for pid in pids:
        try:
            os.kill(pid, sig)
        except OSError:
            pass
    deadline = time.time() + wait
    while time.time() < deadline and targets():
        time.sleep(0.2)
""".strip()


def scoped_ray_stop_argv(
    job_id: str, python: str = "python", delay: float = 1.0
) -> List[str]:
    """Command that stops the Ray processes of worker job ``job_id`` only."""
    return [python, "-c", SCOPED_RAY_STOP, f"{RAY_JOB_TEMP_ROOT}{job_id}/", str(delay)]


def _choose_unused(
    unused: Iterable[str],
    empty: Sequence[str],
    released: Set[str],
    allowance: float,
    worker_nodes: Dict[str, dict],
) -> Set[str]:
    """Which of the ``unused`` nodes may go, if ``allowance`` is not enough for all.

    A node at the site's deadline is in ``released`` already and counts first: the
    site ends it whatever this worker wants to keep. Then come the nodes that hold
    nothing, and only then those with a replica nobody uses, because that replica
    has to start again elsewhere. ``empty`` are nodes the caller is about to close
    for holding nothing, in its order; they need not be in ``unused``.
    """

    def holds_something(node_id: str) -> bool:
        node = worker_nodes[node_id]
        return bool(node.get("used_cpu") or node.get("used_gpu"))

    chosen = set(released)
    for node_id in [*empty, *sorted(unused, key=holds_something)]:
        if len(chosen) >= allowance:
            break
        chosen.add(node_id)
    return chosen & set(unused)


class SlurmWorkers:
    """
    Manages SLURM workers for BioEngine with intelligent autoscaling capabilities.

    This class provides comprehensive management of Ray worker nodes running as SLURM jobs
    within containerized environments using Apptainer/Singularity. It includes intelligent
    autoscaling that automatically adjusts the number of workers based on pending tasks,
    resource utilization, and configurable policies.

    The autoscaling system continuously monitors the Ray cluster state and makes scaling decisions based on:
    - Number of pending tasks requiring node assignment
    - Current worker node utilization (CPU/GPU usage patterns)
    - Configurable cooldown periods to prevent oscillations
    - Min/max worker limits for cost control
    - Historical idle time patterns for efficient scale-down decisions

    Key Features:
    - Automatic worker scaling with intelligent demand prediction
    - Containerized worker execution with Apptainer/Singularity support
    - Graceful worker shutdown with proper job lifecycle management
    - Comprehensive error handling with retry mechanisms
    - Customizable SLURM job parameters and resource allocation
    - Real-time monitoring and logging for operational visibility
    """

    def __init__(
        self,
        ray_cluster,
        # Slurm job configuration parameters
        worker_workspace_dir: str,
        image: str = f"ghcr.io/aicell-lab/bioengine-worker:{__version__}",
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
        scale_up_cooldown_seconds: int = 60,  # 1 minute between scale ups
        scale_down_check_interval_seconds: int = 60,  # Check for idle workers every 60 seconds
        scale_down_threshold_seconds: int = 300,  # 5 minutes of idleness before scale down
        grace_period: int = 60,  # Grace period for job cancellation
        enable_gpu_churn_brake: bool = False,  # OFF: see _note_gpu_release
        gpu_min_power_watts: Optional[float] = None,  # OFF: no site power policy
        gpu_power_ema_seconds: float = 300.0,
        gpu_power_grace_seconds: float = 3600.0,
        max_pending_workers: int = 4,
        slurm_accounts: Optional[List[str]] = None,
        account_overflow_after_seconds: int = 1800,
        # Logger configuration
        log_file: Optional[Union[str, Path]] = None,
        debug: bool = False,
    ):
        """
        Initialize the SlurmWorkers with the given configuration.

        Args:
            ray_cluster: Ray cluster manager instance
            worker_workspace_dir: Workspace directory mounted to the container when starting a worker
            image: BioEngine remote docker image or path to the image file
            default_num_gpus: Default number of GPUs to allocate per worker
            default_num_cpus: Default number of CPUs to allocate per worker
            default_mem_in_gb_per_cpu: Default memory (GB) to allocate per CPU
            default_time_limit: Default SLURM job time limit (HH:MM:SS format)
            further_slurm_args: Additional SLURM arguments to include in job submissions
                (e.g. ["--account=<project>", "--partition=<partition>", "-C",
                "<constraint>"]). Every token is a placeholder on purpose: partition
                and constraint names are site-specific, so a concrete one reads as a
                value that works everywhere and fails on any cluster that does not
                happen to define it.
            gpu_slurm_flag: Template for the SLURM GPU directive. The literal token
                "{n}" is replaced with the requested GPU count. Common values:
                "--gpus={n}" (default; Berzelius, generic clusters) or
                "--gres=gpu:{n}" (clusters that require the gres syntax). Set to an
                empty string to omit the directive (e.g. when GPUs are requested via
                ``further_slurm_args``).
            further_apptainer_args: Additional CLI flags passed to the container runtime's ``exec``
                between the built-in flags and the container image. Use for extra
                bind mounts (e.g. ["--bind", "/proj/aicell:/proj/aicell"]) or to
                forward host env vars.
            min_workers: Minimum number of workers to maintain
            max_workers: Maximum number of workers allowed
            scale_up_cooldown_seconds: Cooldown period in seconds between scale-ups
            scale_down_check_interval_seconds: Interval in seconds between scaling checks
            scale_down_threshold_seconds: Idle time in seconds before scaling down
            grace_period: Grace period in seconds for job cancellation
            enable_gpu_churn_brake: Arm the GPU-churn brake. **Defaults to False
                and is expected to stay off.** The brake stops the autoscaler
                re-provisioning a GPU for a replica that was given one and never
                used it, which saves real allocation on a parked deployment. The
                reason it is off is that the "was it used" evidence is a single
                instantaneous GPU-power sample per monitoring turn, so a call
                that starts and finishes between two samples is never seen. For
                an interactive app that is the normal case, and with the brake
                armed such an app waits at least twice the scale-down threshold
                for its next GPU instead of about one turn. Arming it needs a
                busy signal a short call cannot slip between -- Ray Serve
                request counts mapped to the node -- which does not exist yet.
                With this off the scaler's submit decisions are the ones it made
                before the brake existed; ``test_the_disarmed_brake_changes_no_submit_decision``
                is what holds that true.
            gpu_min_power_watts: Opt-in site power policy. Set it on a cluster
                that cancels GPU jobs whose moving-average power per GPU falls
                below a floor (NSC Berzelius documents 100 W). When set, a GPU
                job is released by the worker BEFORE the site would cancel it:
                each job gets a sampler that averages power every few seconds,
                and the job is judged by its weakest GPU. Utilization above 0
                no longer counts as busy, because a site reaping on power does
                not count it either. Unset (the default) keeps the
                instantaneous rule and changes nothing.
            gpu_power_ema_seconds: Time constant of that moving average, in
                seconds. Sites do not always publish theirs; a SHORTER value
                makes the worker release earlier, which is the safe direction.
            gpu_power_grace_seconds: How long after a job starts the site
                leaves it alone (NSC: one hour). Before this the worker
                releases a low-power job only after
                ``scale_down_threshold_seconds``; from shortly before it on,
                at once, since the site may cancel the job at any check.
            max_pending_workers: Most worker jobs submitted and not yet joined
                to Ray at any one time. The scaler submits one job per pending
                resource request, in parallel, up to this many, so a round that
                needs eight GPUs waits in the queue once rather than eight times
                in a row. Every pending job counts toward a site's queue limits,
                so keep it at or below the share the account may hold pending.
                With several ``slurm_accounts`` it bounds each account: a job
                waiting past ``account_overflow_after_seconds`` stays queued
                and no longer holds a slot, so the next account can take as
                many again.
            slurm_accounts: Ordered SLURM accounts to submit worker jobs under.
                Each job goes to the first one, unless a job on that account has
                been pending longer than ``account_overflow_after_seconds``, in
                which case it goes to the next, and so on. Unset: the account
                is whatever ``further_slurm_args`` says, as before. Must not be
                combined with an ``--account``/``-A`` in ``further_slurm_args``.
            account_overflow_after_seconds: How long a job may wait on one
                account before new jobs spill over to the next.
            log_file: Optional log file to write logs to
            debug: Enable debug logging

        Raises:
            ValueError: If worker_workspace_dir is None, or if gpu_slurm_flag is
                non-empty but does not contain the "{n}" placeholder.
        """
        # Set up logging
        self.logger = create_logger(
            name="SlurmWorkers",
            level=logging.DEBUG if debug else logging.INFO,
            log_file=log_file,
        )

        if worker_workspace_dir is None:
            raise ValueError(
                "Mountable worker workspace directory ('--worker-workspace-dir') must be set in 'SLURM' mode"
            )

        self.ray_cluster = ray_cluster

        # SLURM job configuration parameters
        # Apptainer accepts three image-reference styles: docker:// URI,
        # local *.sif file, or local sandbox directory. Only prepend
        # docker:// for bare docker references — without the isdir guard
        # a sandbox-dir path was getting docker:// pasted in front, which
        # apptainer rejects with "invalid reference format".
        if (
            image.startswith("docker://")
            or image.endswith(".sif")
            or os.path.isdir(image)
        ):
            self.image = image
        else:
            self.image = f"docker://{image}"
        self.worker_workspace_dir = str(worker_workspace_dir)
        # The job name is this worker's IDENTITY, not a label. Every job this
        # worker submits carries it, and every job it claims as its own is
        # matched by it -- `_get_jobs` and the per-job `squeue -n` below both
        # filter on this one string, and the launcher's cleanup reads it back
        # from the file written here.
        #
        # It used to be the constant "ray_worker", shared by every worker on
        # the cluster. Two workers under one unix account were then
        # indistinguishable: each counted the other's jobs toward its own
        # max_workers, each could cancel the other's on an ordinary scale-down,
        # and the launcher's exit cancelled every job of that name regardless
        # of who submitted it. Deriving it per worker and matching on the SAME
        # derived value is what separates them -- making the names unique while
        # still matching the old constant would find none of our own jobs.
        self.job_name = self._derive_job_name(self.worker_workspace_dir)
        self._publish_job_name()
        self.default_num_gpus = default_num_gpus
        self.default_num_cpus = default_num_cpus
        self.default_mem_in_gb_per_cpu = default_mem_in_gb_per_cpu
        self.default_time_limit = default_time_limit
        self.further_slurm_args = further_slurm_args if further_slurm_args else []
        if gpu_slurm_flag and "{n}" not in gpu_slurm_flag:
            raise ValueError(
                "gpu_slurm_flag must be empty or contain the '{n}' placeholder "
                f"(got: {gpu_slurm_flag!r})"
            )
        self.gpu_slurm_flag = gpu_slurm_flag
        self.further_apptainer_args = (
            further_apptainer_args if further_apptainer_args else []
        )

        # Autoscaling configuration parameters
        self.min_workers = min_workers
        self.max_workers = max_workers
        self.scale_up_cooldown = scale_up_cooldown_seconds
        self.scale_down_check_interval = scale_down_check_interval_seconds
        self.scale_down_threshold = scale_down_threshold_seconds
        self.grace_period = grace_period
        self.enable_gpu_churn_brake = bool(enable_gpu_churn_brake)

        # Site power policy (opt-in). See ``_find_power_policy_nodes``.
        if gpu_min_power_watts is not None and gpu_min_power_watts <= 0:
            raise ValueError(
                f"gpu_min_power_watts must be positive (got: {gpu_min_power_watts!r})"
            )
        if gpu_power_ema_seconds <= 0:
            raise ValueError(
                f"gpu_power_ema_seconds must be positive (got: {gpu_power_ema_seconds!r})"
            )
        if gpu_power_grace_seconds < 0:
            raise ValueError(
                "gpu_power_grace_seconds must not be negative "
                f"(got: {gpu_power_grace_seconds!r})"
            )
        self.gpu_min_power_watts = (
            float(gpu_min_power_watts) if gpu_min_power_watts is not None else None
        )
        self.gpu_power_ema_seconds = float(gpu_power_ema_seconds)
        self.gpu_power_grace_seconds = float(gpu_power_grace_seconds)
        #: node_id -> (slurm job id, sampler actor handle)
        self.gpu_power_samplers = {}
        #: node_id -> wall-clock time the power average was first seen low
        self.gpu_power_low_since = {}
        #: node_id -> first time the node was seen, the age fallback when
        #: ``squeue`` cannot report the job's elapsed time
        self.gpu_node_first_seen = {}
        if max_pending_workers < 1:
            raise ValueError(
                f"max_pending_workers must be at least 1 (got: {max_pending_workers!r})"
            )
        self.max_pending_workers = int(max_pending_workers)
        self.slurm_accounts = [a for a in (slurm_accounts or []) if a]
        if self.slurm_accounts and any(
            token == "-A" or token.startswith(("--account", "-A"))
            for token in self.further_slurm_args
        ):
            raise ValueError(
                "slurm_accounts and an --account/-A in further_slurm_args both "
                "choose the account; set only one of them"
            )
        if account_overflow_after_seconds < 0:
            raise ValueError(
                "account_overflow_after_seconds must not be negative "
                f"(got: {account_overflow_after_seconds!r})"
            )
        self.account_overflow_after = int(account_overflow_after_seconds)
        #: slurm job id -> the account it was submitted under (``slurm_accounts``)
        self.submitted_accounts = {}

        # Initialize state variables
        self.last_scale_up_time = 0
        self.last_scale_down_check = 0
        self.last_gpu_sample_time = 0
        self.gpu_idle_since = {}
        #: worker jobs being started: submitted, or about to be, and not yet
        #: joined to Ray. Several run at once, up to ``max_pending_workers``.
        self.worker_creation_tasks = set()
        # What the job of each of these tasks asks for.
        self.creation_shapes = weakref.WeakKeyDictionary()
        self.worker_deletion_tasks = {}

        #: Ray node id -> the cumulative Serve request count last read from the
        #: replicas on that node. Deliberately NOT cleared when sampling skips a
        #: turn, unlike ``gpu_idle_since``: the counter is cumulative, so a
        #: request served during an unobserved interval still shows up in the
        #: next reading. That is the whole reason this signal exists -- an
        #: instantaneous GPU sample cannot see a call that began and ended
        #: between two turns, and a cumulative counter can.
        self.serve_requests_seen = {}

        # GPU-churn brake. A replica that is deployed and never called keeps a
        # GPU requested, so the request is pending the instant the GPU-idle
        # release takes its node away, and the scale-up satisfies it again --
        # for ever, at two allocation hours per GPU hour. These three fields
        # make the loop give up progressively instead of settling at full
        # speed. See ``_note_unused_gpu_release``.
        self.gpu_observed_busy = set()
        #: slurm job id -> the resource shape that job was submitted with.
        #: Recorded at submission, which is the only place the pairing is
        #: known, and consumed when that job's node is released.
        self.submitted_shapes = {}
        #: shape -> consecutive releases of that shape that never used a GPU.
        self.shape_unused_releases = {}
        #: shape -> wall-clock time before which that shape is not provisioned.
        self.shape_backoff_until = {}
        #: shape -> whether this brake has already been announced at INFO.
        self.shape_backoff_logged = {}

        # Jobs that SLURM refused, by (account, shape). The key None is for a SLURM
        # that did not answer, which holds back every job.
        self.refusals: Dict[Optional[tuple], Dict[str, Any]] = {}

    @staticmethod
    def _derive_job_name(worker_workspace_dir: Union[str, Path]) -> str:
        """This worker's SLURM job name, derived from its workspace directory.

        Two properties are load-bearing, and they pull in opposite directions:

        * **Distinct** between workers, or the attribution this name drives is
          wrong across workers. ``--worker-workspace-dir`` is the host path the
          launcher resolves with ``realpath`` and passes through unchanged (it
          is deliberately NOT the fixed in-container mount that
          ``--workspace-dir`` is rewritten to).

          **This is an assumption about how workers are started, not an
          invariant this class enforces**, and it is worth knowing where it
          stops holding. What does push back on a shared directory is
          ``<workspace_dir>/ray/bioengine.lock``: a second worker on the same
          host with the same ``--workspace-dir`` is refused with "Ray session
          is already active". That is a weaker guarantee than it looks, in two
          ways. The lock is keyed on ``--workspace-dir`` while this name is
          keyed on ``--worker-workspace-dir``, so two workers given different
          ``--workspace-dir`` and an explicitly shared
          ``--worker-workspace-dir`` both start and share a name. And the
          lock's staleness test is ``os.kill(pid, 0)``, which is host-local, so
          a worker on a second login node sharing ``$HOME`` reads the first
          worker's pid as dead, removes the lock and starts.

          Both are operator-reachable configurations rather than defaults.
          Two workers that do share the directory share a job set exactly as
          the old constant made every worker do, and the test suite pins that
          rather than leaving it as prose.
        * **Stable** across restarts of the SAME worker, or the fix would trade
          a cross-worker collision for orphaned jobs: a restarted worker with a
          fresh random name would no longer recognise the jobs its predecessor
          left behind, and nothing would ever reap them. A pure function of the
          directory restarts to the same name and re-adopts them.

        The digest is truncated only to keep ``--job-name`` and the ``%x``-based
        log filenames readable; it is an identifier, not a security boundary.
        """
        resolved = os.path.realpath(str(worker_workspace_dir))
        digest = hashlib.sha256(resolved.encode()).hexdigest()[:12]
        return f"ray_worker-{digest}"

    def _publish_job_name(self) -> None:
        """Write the job name where the launcher's cleanup can read it.

        ``scripts/start_hpc_worker.sh`` cannot evaluate the expression above --
        it is a shell script on a login node, and reimplementing the derivation
        there would make the name and the attribution two separate facts that
        can drift apart. So it is computed here only, and the launcher reads
        this file.

        Non-fatal, but logged as an ERROR rather than a warning, because the
        consequence is not cosmetic: if the launcher cannot read this name it
        cancels nothing, and GPU jobs this worker really did submit run on to
        their time limit and bill for it.

        It is not fatal because the head worker is otherwise perfectly
        functional without it -- refusing to start would turn a degraded
        cleanup path into an outage. The launcher now binds this directory
        explicitly (``add_bind $WORKER_WORKSPACE_DIR``), which is what makes the
        write work on a site that binds neither ``$HOME`` nor the workspace
        path; before that, this failed silently on such a site.
        """
        path = Path(self.worker_workspace_dir) / SLURM_JOB_NAME_FILE
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{self.job_name}\n")
        except OSError as e:
            self.logger.error(
                f"Could not record the SLURM job name at '{path}': {e}. "
                f"This worker submits its jobs as '{self.job_name}', and the "
                "launcher reads that name from this file to cancel them when it "
                "exits. Without it NOTHING will be cancelled on exit and any "
                "GPU jobs will run to their time limit. Make sure the worker "
                "workspace directory is writable and bound into the container, "
                f"then cancel leftovers by hand: scancel -n {self.job_name}"
            )

    def _create_sbatch_script(
        self,
        num_gpus: int,
        num_cpus: int,
        mem_in_gb_per_cpu: int,
        time_limit: str,
        further_slurm_args: List[str],
        replica_memory: int = 0,
    ) -> str:
        # Ray reports resources as floats; sbatch directives need integers.
        num_gpus = int(num_gpus)
        num_cpus = int(num_cpus)
        mem_in_gb_per_cpu = max(1, int(mem_in_gb_per_cpu))
        """
        Create a SLURM batch script for launching a Ray worker in a container.

        Generates a temporary batch script with SLURM directives and Apptainer commands
        to launch a containerized Ray worker with specified resource allocation.

        Args:
            num_gpus: Number of GPUs to allocate
            num_cpus: Number of CPUs to allocate
            mem_in_gb_per_cpu: Memory (GB) to allocate per CPU
            time_limit: SLURM job time limit (HH:MM:SS format)
            further_slurm_args: Additional SLURM arguments to include
            replica_memory: Bytes the replica needs that this job is for

        Returns:
            Path to the created temporary batch script file

        Raises:
            Exception: If script creation fails
        """
        try:
            # Define the container command with the Ray worker command.
            # The binary is resolved by the batch script at job time rather than
            # named here: this runs on a compute node whose toolchain the head
            # node cannot see, so a submit-time choice would report the wrong
            # host's answer. The rest of this script is already runtime-agnostic
            # (it resets both *_BIND and exports both *_CACHEDIR); only the exec
            # was pinned.
            apptainer_args = [
                '"$CONTAINER_CMD" exec',
                "--nv",
                "--cleanenv",
                # In double quotes, or the container gets the text ${SLURM_JOB_ID},
                # which apptainer expands to nothing.
                '--env=SLURM_JOB_ID="${SLURM_JOB_ID}"',
                # Without this, Ray's runtime_env pip step resolves against the
                # submitting user's ~/.local and skips as "already satisfied"
                # packages the replica cannot import — its HOME is rebound per
                # app, to a directory with no .local.
                "--env=PYTHONNOUSERSITE=1",
                "--pwd /app",
                f"--bind {self.worker_workspace_dir}:${{HOME}}/.bioengine",
            ]
            apptainer_args.extend(arg for arg in self.further_apptainer_args if arg)
            apptainer_cmd = " ".join(apptainer_args)
            self.logger.info(
                f"Binding workspace directory '{self.worker_workspace_dir}' to container directory '{os.environ['HOME']}/.bioengine'"
            )
            if self.further_apptainer_args:
                self.logger.info(
                    f"Additional apptainer args: {self.further_apptainer_args}"
                )

            # Define the Ray worker command that will run inside the container and add it to the command.
            # RAY_RESOURCES is assembled by the job script so it can include the
            # node's real VRAM (see vram_detection below).
            replicas, object_store = ray_memory_of_job(
                num_cpus * mem_in_gb_per_cpu * 1024**3, replica_memory
            )
            ray_worker_cmd = (
                "ray start "
                f"--address={self.ray_cluster.address} "
                f"--num-cpus={num_cpus} "
                f"--num-gpus={num_gpus} "
                f"--memory={replicas} "
                f"--object-store-memory={object_store} "
                '--resources="$RAY_RESOURCES" '
                # Per-job ports and temp dir, chosen by RAY_PORT_SELECTION.
                '--node-manager-port="$RAY_NODE_MANAGER_PORT" '
                '--object-manager-port="$RAY_OBJECT_MANAGER_PORT" '
                '--dashboard-agent-listen-port="$RAY_DASHBOARD_AGENT_LISTEN_PORT" '
                '--dashboard-agent-grpc-port="$RAY_DASHBOARD_AGENT_GRPC_PORT" '
                '--runtime-env-agent-port="$RAY_RUNTIME_ENV_AGENT_PORT" '
                '--metrics-export-port="$RAY_METRICS_EXPORT_PORT" '
                '--temp-dir="$RAY_TEMP_DIR" '
                "--block"
            )
            # Example: ray start --address='10.81.254.11:6379' --num-cpus=8 --num-gpus=1 --resources='{"slurm_job_id:12345": 1, "VRAM_MB": 40960}' --block

            # VRAM_MB lets the AppBuilder pack several replicas onto one GPU by
            # real memory instead of falling back to whole-GPU reservations.
            # Only nvidia-smi on the allocated node knows the true GPU size, so
            # it is resolved inside the job rather than at submission time.
            # Single-GPU workers only, matching the head: on a multi-GPU node the
            # node-level VRAM_MB would be a sum Ray could satisfy across devices,
            # letting a replica claim more memory than any one GPU has.
            vram_detection = (
                f"""
            VRAM_RESOURCE=""
            if [ {num_gpus} -eq 1 ] && command -v nvidia-smi >/dev/null 2>&1; then
                VRAM_PER_GPU=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9')
                if [ -n "$VRAM_PER_GPU" ] && [ "$VRAM_PER_GPU" -gt 0 ] 2>/dev/null; then
                    VRAM_RESOURCE=", \\"VRAM_MB\\": $VRAM_PER_GPU"
                else
                    echo "Could not detect GPU VRAM; VRAM-based packing will be unavailable on this node."
                fi
            fi
            RAY_RESOURCES="{{\\"slurm_job_id:${{SLURM_JOB_ID}}\\": 1${{VRAM_RESOURCE}}}}"
            """
            ).strip()

            # Add the container image and Ray worker command to the apptainer command
            apptainer_cmd += f" {self.image} {ray_worker_cmd}"

            # Define further SLURM arguments if provided
            further_slurm_args = (
                "\n".join(sbatch_directive(arg) for arg in further_slurm_args if arg)
                if further_slurm_args
                else ""
            )

            # Optional GPU directive — some clusters use "--gres=gpu:N" instead of "--gpus=N"
            gpu_directive = (
                f"#SBATCH {self.gpu_slurm_flag.format(n=num_gpus)}"
                if self.gpu_slurm_flag and num_gpus > 0
                else ""
            )

            # Define content of batch script with SLURM directives
            batch_script = f"""#!/bin/bash
            #SBATCH --job-name={self.job_name}
            #SBATCH --ntasks=1
            #SBATCH --nodes=1
            {gpu_directive}
            #SBATCH --cpus-per-task={num_cpus}
            #SBATCH --mem-per-cpu={mem_in_gb_per_cpu}G
            #SBATCH --time={time_limit}
            #SBATCH --chdir={self.worker_workspace_dir}
            #SBATCH --output={self.worker_workspace_dir}/slurm_logs/%x_%j.out
            #SBATCH --error={self.worker_workspace_dir}/slurm_logs/%x_%j.err
            {further_slurm_args}

            {vram_detection}

            {RAY_PORT_SELECTION}

            # Print some diagnostic information
            echo "Host: $(hostname)"
            echo "Date: $(date)"
            echo "GPUs: {num_gpus}, CPUs: {num_cpus}"
            echo "GPU info: $(nvidia-smi -L)"
            echo "Job ID: $SLURM_JOB_ID"
            echo "Working directory: $(pwd)"
            echo "Ray resources: $RAY_RESOURCES"
            echo ""
            echo "========================================"
            echo ""

            if [ -z "$SLURM_JOB_ID" ]; then
                echo "SLURM_JOB_ID is not set. This script may not be running in a SLURM job."
                exit 1
            fi

            # Create the log directory if it doesn't exist
            mkdir -p {self.worker_workspace_dir}/slurm_logs

            # Reset bound in paths in case of submission from a container
            APPTAINER_BIND=
            SINGULARITY_BIND=

            # Set the cache directory for Apptainer
            export APPTAINER_CACHEDIR="{self.worker_workspace_dir}/images"
            export SINGULARITY_CACHEDIR="{self.worker_workspace_dir}/images"

            # Resolve the container runtime HERE, on the compute node. The head
            # node that generated this script cannot see what this node has, and
            # sites commonly differ between the two. Same order as
            # scripts/start_hpc_worker.sh.
            if command -v apptainer > /dev/null 2>&1; then
                CONTAINER_CMD=apptainer
            elif command -v singularity > /dev/null 2>&1; then
                CONTAINER_CMD=singularity
            else
                echo "Neither apptainer nor singularity found on $(hostname). Install one on the compute nodes." >&2
                exit 1
            fi
            echo "Container runtime: $CONTAINER_CMD ($(command -v $CONTAINER_CMD))"

            {apptainer_cmd}

            # Print completion status
            RAY_EXIT=$?
            echo "Job completed with status $RAY_EXIT"
            """

            # Create a temporary batch script
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".sh", delete=False
            ) as batch_file:
                for line in batch_script.split("\n"):
                    # Remove leading whitespace
                    line = line.strip()
                    batch_file.write(line + "\n")

                self.logger.debug(
                    f"Created sbatch script '{batch_file.name}':\n{batch_script}"
                )

            return batch_file.name
        except Exception as e:
            self.logger.error(f"Failed to create sbatch script: {e}")
            raise e

    async def _submit_job(self, sbatch_script: str, delete_script: bool = False) -> str:
        """
        Submit a SLURM job using the provided batch script.

        Executes the sbatch command to submit a job to the SLURM scheduler and parses
        the job ID from the output.

        Args:
            sbatch_script: Path to the batch script file to submit
            delete_script: Whether to delete the script file after submission

        Returns:
            The SLURM job ID of the submitted job

        Raises:
            subprocess.CalledProcessError: If sbatch command fails
            RuntimeError: If job ID cannot be parsed from output
            Exception: If job submission fails for any other reason
        """
        try:
            # Submit the job with sbatch
            proc = await asyncio.create_subprocess_exec(
                "sbatch",
                sbatch_script,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()

            if proc.returncode != 0:
                error_msg = stderr.decode() if stderr else "Unknown error"
                self.logger.error(
                    f"sbatch returned exit {proc.returncode}: {error_msg.strip()}"
                )
                raise subprocess.CalledProcessError(
                    proc.returncode, "sbatch", stderr=error_msg
                )

            output = stdout.decode().strip()
            self.logger.info(output)

            # Parse job ID from SlurmManager output (usually "Submitted batch job 12345")
            if output and "Submitted batch job" in output:
                job_id = output.split()[-1]
            else:
                raise RuntimeError(f"Failed to get job ID - stdout: {output}")

            return job_id
        except Exception as e:
            self.logger.error(f"Failed to submit job: {e}")
            raise e
        finally:
            # Also after a refusal, which is repeated for as long as work waits.
            if delete_script:
                try:
                    await asyncio.to_thread(os.remove, sbatch_script)
                except Exception:
                    self.logger.warning(
                        f"Failed to remove temporary script: {sbatch_script}"
                    )

    # Whether the last read of the queue failed.
    _job_read_failing = False

    async def _get_jobs(self) -> Dict[str, Dict[str, str]]:
        """
        Query SLURM for status of all BioEngine worker jobs.

        Executes squeue command to retrieve information about all jobs for the current user,
        filters for BioEngine worker jobs, and returns their status information.

        Returns:
            Dict mapping job_id to dict containing name, state, runtime, time_limit

        Raises:
            subprocess.CalledProcessError: If squeue command fails
            Exception: If job status retrieval fails for any other reason
        """
        try:
            # Run squeue command to get all jobs for the current user
            # Format: JobID, Name, State, Time, TimeLimit
            proc = await asyncio.create_subprocess_exec(
                "squeue",
                "-u",
                os.environ["USER"],
                "-o",
                "%i %j %T %M %L",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()

            if proc.returncode != 0:
                error_msg = stderr.decode() if stderr else "Unknown error"
                raise subprocess.CalledProcessError(
                    proc.returncode, "squeue", stderr=error_msg
                )

            # Parse the output
            lines = stdout.decode().strip().split("\n")

            # Skip the header line if present
            if len(lines) > 0 and not lines[0][0].isdigit():
                lines = lines[1:]

            jobs = {}
            for line in lines:
                if line.strip():
                    parts = line.split()
                    if len(parts) >= 5:
                        job_id, job_name, state, runtime, time_limit = (
                            parts[0],
                            parts[1],
                            parts[2],
                            parts[3],
                            parts[4],
                        )

                        # Only include BioEngine worker jobs
                        if job_name == self.job_name:
                            jobs[job_id] = {
                                "name": job_name,
                                "state": state,
                                "runtime": runtime,
                                "time_limit": time_limit,
                            }

            self._job_read_failing = False
            return jobs
        except Exception as e:
            # Read every few seconds while a job starts, so say it once per outage.
            log = self.logger.debug if self._job_read_failing else self.logger.error
            log(f"Failed to get jobs: {e}")
            self._job_read_failing = True
            raise e

    async def _get_job_ids(self) -> List[str]:
        """
        Get a list of all running BioEngine worker job IDs.

        Returns:
            List of job IDs for all running BioEngine worker jobs

        Raises:
            Exception: If job retrieval fails for any reason
        """
        jobs = await self._get_jobs()
        return list(jobs.keys())

    async def _cancel_jobs(self, job_ids: Optional[List[str]] = None) -> List[str]:
        """
        Cancel running SLURM jobs.

        Executes the scancel command to cancel SLURM jobs and waits for them
        to be properly terminated within the grace period.

        Args:
            job_ids: Specific job IDs to cancel. If None, cancels all BioEngine worker jobs

        Returns:
            List of job IDs that were cancelled

        Raises:
            ValueError: If no matching jobs found to cancel when job_ids are specified
            subprocess.CalledProcessError: If scancel command fails
            Exception: If job cancellation fails for any other reason
        """
        # First get all ray worker jobs
        jobs_to_cancel = await self._get_job_ids()

        if not jobs_to_cancel:
            self.logger.info("No running BioEngine worker jobs found")
            return []

        try:
            # Filter jobs if specific job_ids were provided
            if job_ids:
                jobs_to_cancel = [
                    str(job_id) for job_id in job_ids if str(job_id) in jobs_to_cancel
                ]
                if not jobs_to_cancel:
                    self.logger.warning(f"No matching jobs found to cancel: {job_ids}")
                    raise ValueError(
                        f"No matching jobs found to cancel. Provided job IDs: {job_ids} - Running jobs: {jobs_to_cancel}"
                    )

            # Cancel the jobs
            self.logger.info(
                f"Cancelling {len(jobs_to_cancel)} job(s): {jobs_to_cancel}"
            )
            proc = await asyncio.create_subprocess_exec(
                "scancel",
                *jobs_to_cancel,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()

            if proc.returncode != 0:
                error_msg = stderr.decode() if stderr else "Unknown error"
                raise subprocess.CalledProcessError(
                    proc.returncode, "scancel", stderr=error_msg
                )

            # Check if jobs were successfully cancelled
            start_time = time.time()
            while time.time() - start_time < self.grace_period:
                await asyncio.sleep(1)
                running_jobs = await self._get_job_ids()
                if not any(job_id in running_jobs for job_id in jobs_to_cancel):
                    self.logger.info(
                        f"Successfully cancelled {len(jobs_to_cancel)} job(s)"
                    )
                    return jobs_to_cancel

            cancelled_jobs = [
                job_id for job_id in jobs_to_cancel if job_id not in running_jobs
            ]
            self.logger.warning(
                f"Failed to cancel all jobs within {self.grace_period} seconds. Cancelled jobs: {cancelled_jobs}"
            )
            return cancelled_jobs
        except Exception as e:
            self.logger.error(f"Failed to cancel jobs: {e}")
            raise e

    def _note_failed_wait(self, job_id: str, error: Exception, failing: bool) -> bool:
        """Log a failed read for a job that has not joined, once per outage."""
        (self.logger.debug if failing else self.logger.warning)(
            f"Could not tell whether job {job_id} has joined the cluster; it is kept, "
            f"and this is asked again every few seconds: {error}"
        )
        return True

    async def _cancel_given_up_job(self, job_id: str) -> None:
        """Cancel a job that nothing watches any more, until SLURM has answered.

        One attempt is not enough: it begins with a read of the queue, and if that
        fails, the job would keep its GPU until its time limit.
        """
        for attempt in range(CANCEL_ATTEMPTS):
            if attempt:
                await asyncio.sleep(CANCEL_RETRY_SECONDS)
            try:
                # Without a result, the job is gone, or it is still listed at the end
                # of the grace period although SLURM took the cancel.
                if await self._cancel_jobs([job_id]) or job_id not in (
                    await self._get_jobs()
                ):
                    return
                error = "SLURM still lists it"
            except ValueError:
                return  # SLURM does not list the job any more.
            except Exception as e:
                error = e
        self.logger.error(
            f"Could not cancel job {job_id}, which was given up: {error}. It may hold "
            f"its GPU until its time limit; cancel it by hand: scancel {job_id}"
        )

    async def _add_worker(
        self,
        num_gpus: Optional[int] = None,
        num_cpus: Optional[int] = None,
        mem_in_gb_per_cpu: Optional[int] = None,
        time_limit: Optional[str] = None,
        further_slurm_args: Optional[List[str]] = None,
        account: Optional[str] = None,
        replica_memory: int = 0,
    ) -> str:
        """
        Start a new SLURM worker as a Ray worker node.

        Creates a temporary batch script to launch a containerized Ray worker
        with the specified resources. Submits the job to SLURM and waits for
        the worker to join the Ray cluster.

        Args:
            num_gpus: Number of GPUs to allocate per worker. Uses default if None
            num_cpus: Number of CPUs to allocate per worker. Uses default if None
            mem_in_gb_per_cpu: Memory (GB) to allocate per CPU. Uses default if None
            time_limit: SLURM job time limit (HH:MM:SS format). Uses default if None
            further_slurm_args: Additional SLURM arguments. Uses default if None
            account: SLURM account to submit under, from ``slurm_accounts``.
                None leaves the account to ``further_slurm_args``.
            replica_memory: Bytes the replica needs that this job is for, so that
                Ray offers at least that much of the job.

        Returns:
            The Ray node ID of the started worker

        Raises:
            RuntimeError: If Ray is not initialized or worker fails to start
            Exception: If worker creation fails for any other reason
        """
        try:
            submitted_job_id = None

            # Set default values if not provided. Ray reports resources as
            # floats (e.g. 1.0); coerce here so log lines, the sbatch GPU
            # directive, and downstream consumers all see plain ints.
            num_gpus = int(num_gpus if num_gpus is not None else self.default_num_gpus)
            num_cpus = int(num_cpus if num_cpus is not None else self.default_num_cpus)
            mem_in_gb_per_cpu = int(
                mem_in_gb_per_cpu
                if mem_in_gb_per_cpu is not None
                else self.default_mem_in_gb_per_cpu
            )
            time_limit = (
                time_limit if time_limit is not None else self.default_time_limit
            )
            further_slurm_args = (
                further_slurm_args
                if further_slurm_args is not None
                else self.further_slurm_args
            )
            if account:
                further_slurm_args = [*further_slurm_args, f"--account={account}"]

            # Create sbatch script using SlurmManager
            sbatch_script = await asyncio.to_thread(
                self._create_sbatch_script,
                num_gpus=num_gpus,
                num_cpus=num_cpus,
                mem_in_gb_per_cpu=mem_in_gb_per_cpu,
                time_limit=time_limit,
                further_slurm_args=further_slurm_args,
                replica_memory=replica_memory,
            )

            # Submit the job
            shape = self._worker_shape(num_gpus, num_cpus, mem_in_gb_per_cpu)
            try:
                submitted_job_id = await self._submit_job(
                    sbatch_script, delete_script=True
                )
            except Exception as e:
                self._note_refusal(account, shape, e)
                raise
            self._note_accepted(account, shape)
            # Remember what this job was asked for. This is the only point
            # where the job id and the shape are both known, and
            # ``_note_gpu_release`` needs the pairing to aim a GPU-churn brake
            # at the shape of the node being released rather than at whatever
            # happened to be submitted last.
            if account:
                self.submitted_accounts[submitted_job_id] = account
            self.submitted_shapes[submitted_job_id] = shape
            self.logger.info(
                f"Worker job submitted successfully. Worker & Job ID: {submitted_job_id}, Resources: {num_gpus} GPU(s), "
                f"{num_cpus} CPU(s), {mem_in_gb_per_cpu}G mem/CPU, {time_limit} time limit"
            )

            # Wait for the worker to be added to the Ray cluster
            node_is_pending = True
            failing = False
            while node_is_pending:
                await asyncio.sleep(5)

                # A read that fails says nothing about the job, which may have
                # waited in the queue for hours. Giving up here would cancel it.
                try:
                    jobs = await self._get_jobs()
                except Exception as e:
                    failing = self._note_failed_wait(submitted_job_id, e, failing)
                    continue

                # Check if the job is still running
                if submitted_job_id not in jobs:
                    raise RuntimeError(
                        f"Job {submitted_job_id} is no longer running. Worker may not have started successfully."
                    )

                # Drop pairings for jobs SLURM no longer lists. Only a GPU-idle
                # release consumes an entry, so a job that ended any other way
                # -- ordinary scale-down, a SLURM time limit, a failed start --
                # would otherwise sit in the dict until the cluster went fully
                # quiet, and on a cluster that never does that is unbounded
                # growth. This list covers pending and configuring jobs too, so
                # a worker that has not joined Ray yet keeps its pairing; and it
                # is the read the loop above already makes, so pruning here
                # costs no extra query.
                live_jobs = set(jobs)
                self.submitted_shapes = {
                    job: shape
                    for job, shape in self.submitted_shapes.items()
                    if job in live_jobs
                }
                self.submitted_accounts = {
                    job: account
                    for job, account in self.submitted_accounts.items()
                    if job in live_jobs
                }

                # Check if the worker node has already been added to the Ray cluster
                # Bounded, like every other read of this call: an unbounded await here
                # never returns and never raises, so the `finally` below never clears
                # its entry in ``worker_creation_tasks``, which then counts toward
                # ``max_pending_workers`` for ever; with every slot held so, the scaler refuses every
                # future scale-up for the lifetime of the worker. The submitted job
                # stays submitted and nothing logs, retries or recovers.
                try:
                    cluster_state = await self.ray_cluster._get_cluster_state_bounded()
                except Exception as e:
                    failing = self._note_failed_wait(submitted_job_id, e, failing)
                    continue
                failing = False
                node_id = None
                for candidate_id, node_resources in cluster_state["nodes"].items():
                    if node_resources["slurm_job_id"] == submitted_job_id:
                        node_id = candidate_id
                        self.logger.info(
                            f"Worker node with ID '{node_id}' is now running in the Ray cluster"
                        )
                        node_is_pending = False
                        break

                # Such a job holds its GPU until its time limit, and a pending slot
                # with it. Only after a good read of the nodes, and by the time it
                # has run: how long it was queued does not count.
                job = jobs[submitted_job_id]
                runtime = self._parse_slurm_duration(job["runtime"])
                if (
                    node_is_pending
                    and job["state"] == "RUNNING"
                    and runtime is not None
                    and runtime > WORKER_JOIN_LIMIT_SECONDS
                ):
                    raise RuntimeError(
                        f"Job {submitted_job_id} has run for {runtime} s without joining "
                        "the Ray cluster. Its log in the slurm_logs folder of the worker says "
                        "what it did."
                    )

            return node_id

        except asyncio.CancelledError:
            self.logger.info("Worker creation task was cancelled")
            if submitted_job_id:
                await self._cancel_jobs([submitted_job_id])
        except Exception as e:
            self.logger.error(f"Error starting worker: {e}")
            if submitted_job_id:
                await self._cancel_given_up_job(submitted_job_id)
        finally:
            self.worker_creation_tasks.discard(asyncio.current_task())

    async def _close_worker(self, node_id: str, job_id: str) -> None:
        """
        Shut down an existing SLURM worker node from the Ray cluster.

        Gracefully stops the worker by sending a stop command to the node,
        then cancels the corresponding SLURM job.

        Args:
            node_id: The Ray node ID of the worker to stop

        Raises:
            RuntimeError: If Ray is not initialized, worker not found, or shutdown fails
            Exception: If worker shutdown fails for any other reason
        """
        try:
            self.logger.info(
                f"Removing worker '{node_id}' (job_id='{job_id}') from cluster status..."
            )

            self.logger.info(f"Stopping all processes on worker '{node_id}'...")

            # num_cpus=0 because a node is now also removed while its CPUs are
            # reserved — booking one for the shutdown task would leave it queued
            # behind the very reservations it is there to release.
            @ray.remote(num_cpus=0, resources={f"slurm_job_id:{job_id}": 0.1})
            def stop_worker(argv):
                """Stops this job's Ray processes, and no other job's."""
                import subprocess
                import sys

                # This node's own interpreter, not the head's.
                argv = [sys.executable] + argv[1:]
                subprocess.Popen(
                    argv,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )

            obj_ref = stop_worker.remote(scoped_ray_stop_argv(job_id))
            stopped_gracefully = True
            try:
                await asyncio.wait_for(obj_ref, timeout=self.grace_period)
            except Exception as e:
                # Falling through to scancel is the point: a node that cannot be
                # asked to leave is exactly the one whose allocation would
                # otherwise be held until the site reaps it.
                ray.cancel(obj_ref, force=True)
                stopped_gracefully = False
                self.logger.error(
                    f"Failed to send shutdown command to worker '{node_id}' within {self.grace_period} seconds ({e}). Cancelling job..."
                )

            # Wait for worker node to be removed from the cluster
            start_time = time.time()
            while stopped_gracefully and time.time() - start_time < self.grace_period:
                await asyncio.sleep(3)
                worker_nodes = self.ray_cluster.status["nodes"]
                if node_id not in worker_nodes:
                    break

            cancelled_jobs = await self._cancel_jobs([job_id])
            if cancelled_jobs == [job_id]:
                self.logger.info(f"Successfully removed worker '{node_id}'")
            else:
                raise RuntimeError(
                    f"Failed to cancel job '{job_id}' from worker '{node_id}'"
                )

        except Exception as e:
            self.logger.error(f"Error shutting down worker {node_id}: {e}")
            raise e
        finally:
            self.worker_deletion_tasks.pop(node_id, None)

    async def _check_scale_up(self) -> None:
        """
        Attempt to scale up the cluster by adding a new worker.

        Checks if scaling up is allowed based on cooldown periods and worker limits.
        If conditions are met, submits a new SLURM job with default resource allocation.

        Args:
            n_worker_jobs: Current number of worker jobs in SLURM

        Returns:
            None

        Raises:
            Exception: If worker creation fails
        """
        # SCALE UP LOGIC
        self.logger.debug("Checking scale up conditions...")
        current_time = time.time()
        n_worker_jobs = await self.get_num_worker_jobs()

        self.worker_creation_tasks = {
            task for task in self.worker_creation_tasks if not task.done()
        }
        in_flight = len(self.worker_creation_tasks)
        can_scale_up = (
            # Cooldown period has passed
            (current_time - self.last_scale_up_time) > self.scale_up_cooldown
            # Not at max worker limit
            and n_worker_jobs < self.max_workers
        )
        if not can_scale_up:
            return

        # A job that has waited past ``account_overflow_after`` on an account
        # with another one after it neither covers its request nor holds a
        # pending slot. Its creation task never ends while SLURM still lists the
        # job, so counting it held its request, and with a full set of stuck
        # jobs every slot, for as long as that account's queue did: measured,
        # four hours without a new job while SLURM put the stuck job's start a
        # day out. The stuck job is left queued, and whichever of the two starts
        # first serves the request; the other joins idle and is scaled down.
        #
        # So ``max_pending_workers`` bounds the pending jobs of each account: no
        # new job goes to an account that has a stuck one, and on the last
        # account every job counts.
        # Read once per turn, for this and for the choice of account below: two
        # readings can disagree, and then new jobs go to the full account.
        stuck = await self._jobs_past_overflow() if in_flight else None
        covering = in_flight - min(
            in_flight, sum(len(jobs) for jobs in (stuck or {}).values())
        )
        if covering >= self.max_pending_workers:
            return

        # The GPU-churn brake is applied further down, once the shape of this
        # request is known: it only holds back a request that asks for the same
        # shape as the one that churned, so unrelated pending work -- CPU-only
        # work above all -- is never held up by it.

        # Get the required resources of EVERY pending item that carries them
        # (some pending items — e.g. jobs — do not carry a
        # `required_resources` field, so probe each candidate).
        #
        # All of them, not just the first: a brake only holds back its own
        # shape, so the walk has to be able to step PAST a braked candidate and
        # provision the next one. Reading one candidate and returning if it was
        # braked made one parked GPU replica stall every other pending shape for
        # the whole brake, because the function's single pick happened to be the
        # braked one. The order is the order that was preferred before -- the
        # last item of `actors`, then `tasks`, then `jobs` -- so when nothing is
        # braked the choice is exactly what it was.
        pending_view = self.ray_cluster.status["cluster"]["pending_resources"]
        demands = pending_view.get("demands")
        if demands is not None:
            # Ray's own list of requests no current node can take. A replica
            # that already holds its node and is building its runtime
            # environment is pending in the lists below but NOT here, so
            # scaling on those lists gave such a replica one new GPU node per
            # turn for as long as the build ran.
            candidates = [
                item["required_resources"]
                for item in reversed(demands)
                if item and item.get("required_resources")
            ]
            if not candidates:
                self.logger.debug(
                    "Work is pending, but none of it is waiting for a node (for "
                    "example a replica building its runtime environment on the "
                    "node it already holds); not scaling up."
                )
                return
        else:
            candidates = []
            for resource_type in ("actors", "tasks", "jobs"):
                pending_items = pending_view.get(resource_type, [])
                for item in reversed(pending_items):
                    candidate = item.get("required_resources") if item else None
                    if candidate:
                        candidates.append(candidate)
        if not candidates:
            self.logger.info(
                "No pending resources with explicit requirements found; "
                "scaling up with defaults."
            )
            candidates = [{}]

        # TODO: Check how to pass time limit and further SLURM args
        time_limit = self.default_time_limit
        further_slurm_args = self.further_slurm_args

        # The GPU-churn brake. There is ONE BRAKE PER SHAPE, and the shape a
        # brake belongs to is the one the RELEASED NODE was submitted with --
        # looked up from that node's own job id, not from whatever was
        # submitted most recently. Aiming it at the latest submission instead
        # let an unrelated request that happened to come after the churning one
        # inherit the brake, while the churning request went free.
        chosen = []
        braked = {}
        for required_resources in candidates:
            requested = self._requested_resources(required_resources)
            replica_memory = int(required_resources.get("memory", 0) or 0)
            shape = self._worker_shape(*requested)
            until = self.shape_backoff_until.get(shape, 0)
            if current_time < until:
                # Keep the longest-held one for the log, so a message about
                # holding off never understates how long the hold is.
                braked[shape] = max(braked.get(shape, 0), until)
                continue
            chosen.append((shape, replica_memory))

        if not chosen:
            # Every pending shape is braked, so there is nothing to provision
            # this turn. Report the one with the longest remaining hold.
            shape, until = max(braked.items(), key=lambda kv: kv[1])
            releases = self.shape_unused_releases.get(shape, 0)
            log = (
                self.logger.info
                if not self.shape_backoff_logged.get(shape)
                else self.logger.debug
            )
            self.shape_backoff_logged[shape] = True
            others = (
                ""
                if len(braked) == 1
                else f" {len(braked)} pending resource shapes are held; this is "
                "the longest."
            )
            log(
                f"Holding off scaling up for another {until - current_time:.0f}s: "
                f"the last {releases} GPU worker(s) provisioned for this same "
                "resource shape were released again without the GPU ever being "
                "seen in use. Deploying an application reserves a GPU replica "
                "even before anything calls it, so an application that is "
                "deployed and then never called looks exactly like this. "
                "Stopping it clears the brake once the cluster goes quiet; so "
                "does the next worker of this shape that is seen using its GPU. "
                "Pending work asking for any other resource shape is "
                f"unaffected.{others}"
            )
            return

        # One job per pending request, in parallel. A request stays pending
        # until the node submitted for it joins Ray, so the jobs already being
        # started cover the first ``covering`` of them; only the rest are new.
        # But a job of a size that SLURM also refused covers only requests of that
        # size. Any other request would wait for as long as the refusals go on.
        in_flight_shapes = Counter(
            self.creation_shapes.get(task) for task in self.worker_creation_tasks
        )
        in_flight_shapes -= Counter(
            self.submitted_shapes.get(job)
            for jobs in (stuck or {}).values()
            for job in jobs
        )
        cover = {
            key[1]: in_flight_shapes[key[1]]
            for key, refusal in self.refusals.items()
            if key and not refusal["served"]
        }
        cover[None] = covering - sum(cover.values())  # for all other sizes
        uncovered = []
        for shape, _ in chosen:
            size = shape if shape in cover else None
            if cover[size] > 0:
                cover[size] -= 1
            else:
                uncovered.append(shape)
        if not uncovered:
            return

        # Which account takes which shape. A shape that SLURM refused waits without
        # holding back the others.
        accounts = dict.fromkeys(uncovered)
        if self.slurm_accounts:
            if stuck is None:
                stuck = await self._jobs_past_overflow()
            for shape in accounts:
                accounts[shape] = self._choose_account(stuck, shape)
        new = [
            shape
            for shape in uncovered
            if (accounts[shape] or not self.slurm_accounts)
            and not self._is_held(accounts[shape], shape)
        ]
        # Bounded by the free pending slots and by ``max_workers``, which
        # counts every pending job, stuck ones too.
        n_submit = min(
            len(new),
            self.max_pending_workers - covering,
            self.max_workers - n_worker_jobs,
        )
        if n_submit <= 0:
            return

        # Ray decides which request a node takes, so a job can end up with another one
        # than it was made for. Each job therefore offers what the largest needs that
        # fits into it, also of those that have a job or wait after a refusal.
        replica_sizes = [replica_memory for _, replica_memory in chosen]

        # Update last scale up time
        self.last_scale_up_time = current_time
        for slot, shape in enumerate(new[:n_submit], start=covering + 1):
            num_gpus, num_cpus, mem_in_gb_per_cpu = shape
            account = accounts[shape]
            job_memory = num_cpus * mem_in_gb_per_cpu * 1024**3
            replica_memory = max(
                (size for size in replica_sizes if size <= job_memory), default=0
            )
            self.logger.info(
                f"Scaling up with {num_gpus} GPU(s) and {num_cpus} CPU(s) due to "
                f"pending resources ({slot} of at most "
                f"{self.max_pending_workers} pending worker jobs"
                + (f", account {account})" if account else ")")
            )
            task = asyncio.create_task(
                self._add_worker(
                    num_gpus=num_gpus,
                    num_cpus=num_cpus,
                    mem_in_gb_per_cpu=mem_in_gb_per_cpu,
                    time_limit=time_limit,
                    further_slurm_args=further_slurm_args,
                    account=account,
                    replica_memory=replica_memory,
                ),
                name="WorkerScaleUpTask",
            )
            self.worker_creation_tasks.add(task)
            self.creation_shapes[task] = shape

    def _note_refusal(
        self, account: Optional[str], shape: tuple, error: Exception
    ) -> None:
        """Wait longer after each refusal of the same resources on the same account.

        Per shape too, because one request that no node can hold would otherwise delay
        all others.
        """
        self._drop_old_refusals()
        stderr = getattr(error, "stderr", None) or ""
        # A silent SLURM is no fault of one account or shape: no other would help.
        silent = any(text in stderr for text in SLURM_IS_SILENT)
        key = None if silent else (account, shape)
        now = time.time()
        last = self.refusals.get(key)
        if last and now < last["next_attempt"]:
            return  # Submitted in the same turn as the job that was counted.
        count = last["count"] + 1 if last else 1
        wait = min(
            REFUSAL_WAIT_SECONDS * 2 ** min(count - 1, 10), REFUSAL_WAIT_MAX_SECONDS
        )
        self.refusals[key] = {
            "count": count,
            "served": False,
            "time": now,
            "reason": slurm_error_reason(stderr)
            or "sbatch did not accept the job; the log of the worker says why",
            "next_attempt": now + wait,
            "num_gpus": shape[0],
            "num_cpus": shape[1],
        }
        if not all(
            self._is_held(name, shape) for name in self.slurm_accounts or [None]
        ):
            # Nothing was submitted, so the next account need not wait either.
            self.last_scale_up_time = 0

    def _note_accepted(self, account: Optional[str], shape: tuple) -> None:
        """End the waits that an accepted job has proven wrong."""
        self.refusals.pop(None, None)
        self.refusals.pop((account, shape), None)
        # Another account that refused this shape keeps its wait, but it is no longer
        # the reason why no job comes.
        for key, refusal in self.refusals.items():
            if key[1] == shape:
                refusal["served"] = True

    def _drop_old_refusals(self) -> None:
        """Forget a refusal when nothing asks for the same resources any more."""
        now = time.time()
        self.refusals = {
            key: refusal
            for key, refusal in self.refusals.items()
            if now < refusal["next_attempt"] + REFUSAL_WAIT_MAX_SECONDS
        }

    def _is_held(self, account: Optional[str], shape: Optional[tuple]) -> bool:
        """Whether a job of this shape has to wait on this account after a refusal."""
        refusals = (self.refusals.get(None), self.refusals.get((account, shape)))
        return any(r and time.time() < r["next_attempt"] for r in refusals)

    def _last_refusal(self) -> Optional[Dict[str, Any]]:
        """The newest refusal of resources that no account has accepted since."""
        self._drop_old_refusals()
        refusals = [r for r in self.refusals.values() if not r["served"]]
        if not refusals:
            return None
        last = dict(max(refusals, key=lambda refusal: refusal["time"]))
        last["next_attempt"] = max(last["next_attempt"], time.time())  # never past
        return {key: last[key] for key in last if key not in ("count", "served")}

    async def _jobs_past_overflow(self) -> Dict[str, List[str]]:
        """This worker's queued jobs that have waited past
        ``account_overflow_after``, by account, for every account but the last.

        Those are the jobs new ones spill away from. The last account is left
        out: there is nowhere further to spill to, so a long wait there must not
        bring a duplicate on the same account. Only jobs this worker submitted
        under an account count, so another user's queue never decides anything.
        """
        if len(self.slurm_accounts) < 2:
            return {}
        try:
            queued = (await self.get_job_status())["queued"]
        except Exception as e:
            self.logger.warning(f"Could not read the queue to find stuck jobs: {e}")
            queued = []
        return {
            account: [
                job["job_id"]
                for job in queued
                if self.submitted_accounts.get(job["job_id"]) == account
                and (job.get("pending_seconds") or 0) > self.account_overflow_after
            ]
            for account in self.slurm_accounts[:-1]
        }

    def _choose_account(
        self, stuck: Dict[str, List[str]], shape: Optional[tuple] = None
    ) -> Optional[str]:
        """Pick the account for the next worker job from ``slurm_accounts``.

        The first account, unless one of this worker's jobs has waited on it for
        longer than ``account_overflow_after_seconds`` or SLURM refused the same
        shape there; then the next, and so on, ending at the last. None if the
        last one has to wait after a refusal as well.

        Args:
            stuck: The result of ``_jobs_past_overflow``
            shape: What the job asks for, see ``_worker_shape``
        """
        for account in self.slurm_accounts[:-1]:
            if self._is_held(account, shape):
                continue
            if not stuck.get(account):
                return account
            self.logger.info(
                f"Job(s) {', '.join(stuck[account])} have waited on account "
                f"'{account}' for over {self.account_overflow_after}s; trying the "
                "next account"
            )
        last = self.slurm_accounts[-1]
        return None if self._is_held(last, shape) else last

    async def _check_is_idle(self, node_resources: Dict) -> bool:
        """
        Check if a worker node is idle based on its Ray resource reservations.

        A node is considered idle if Ray has booked none of its CPUs or GPUs. Note
        that a reservation is a promise, not work: see ``_find_gpu_idle_nodes``
        for the hardware-side check that catches a node booked but unused.

        Args:
            node_resources: Dictionary containing node resource information with
                keys 'total_cpu', 'used_cpu', 'total_gpu', 'used_gpu'
                (as produced by ``BioEngineProxyActor.get_cluster_state``).

        Returns:
            True if the node is completely idle (no used CPUs or GPUs), False otherwise
        """
        used_cpus = node_resources["used_cpu"]
        used_gpus = node_resources["used_gpu"] if node_resources["total_gpu"] > 0 else 0

        # Node is idle if no GPUs or CPUs are used
        return used_gpus == 0 and used_cpus == 0

    async def _find_idle_nodes(self, worker_nodes: Dict[str, dict]) -> Set[str]:
        """
        Find idle worker nodes based on GPU and CPU utilization metrics.

        Iterates through all running nodes and identifies those that are completely idle
        (no GPU or CPU usage).

        Args:
            running_nodes: List of node information dictionaries from Ray cluster

        Returns:
            Set of node_ids that are currently idle
        """
        idle_nodes = set()
        for node_id, node_resources in worker_nodes.items():
            is_idle = await self._check_is_idle(node_resources)
            if is_idle:
                idle_nodes.add(node_id)

        return idle_nodes

    async def _sample_gpu_is_busy(self, job_id: str) -> Optional[bool]:
        """
        Sample what the GPUs of a worker node are actually doing.

        ``nvidia-smi`` runs inside the job, where SLURM's gres cgroup restricts it
        to the devices this allocation owns, so the reading describes the worker
        and not the shared compute node.

        Args:
            job_id: SLURM job ID of the worker node to sample

        Returns:
            True if any GPU is working, False if all of them are idle, or None if
            the node could not be measured. Callers must not treat None as idle.
        """

        @ray.remote(num_cpus=0, resources={f"slurm_job_id:{job_id}": 0.01})
        def query_gpus() -> str:
            import subprocess

            return subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            ).stdout

        obj_ref = query_gpus.remote()
        try:
            output = await asyncio.wait_for(obj_ref, timeout=GPU_PROBE_TIMEOUT_SECONDS)
        except Exception as e:
            # A probe left pending on a wedged node would hold its share of that
            # node's slurm_job_id resource until the node goes away.
            ray.cancel(obj_ref, force=True)
            self.logger.warning(f"Could not sample GPUs of job '{job_id}': {e}")
            return None

        utilization = None
        power = None
        for line in output.strip().splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) != 2:
                continue
            # Either field can come back as "[N/A]" (MIG instances report no
            # power); take whichever the driver did answer.
            try:
                utilization = max(utilization or 0.0, float(fields[0]))
            except ValueError:
                pass
            try:
                power = max(power or 0.0, float(fields[1]))
            except ValueError:
                pass

        if utilization is None and power is None:
            self.logger.warning(
                f"No usable GPU metrics from job '{job_id}': {output.strip()!r}"
            )
            return None

        is_busy = (utilization or 0.0) > 0 or (power or 0.0) >= GPU_BUSY_POWER_WATTS
        self.logger.debug(
            f"GPUs of job '{job_id}' are {'busy' if is_busy else 'idle'} "
            f"(utilization: {utilization}%, power: {power}W)"
        )
        return is_busy

    async def _read_serve_details(self) -> Optional[Dict[str, Any]]:
        """The Serve controller's details, or None if they could not be read.

        Anything but None has an ``applications`` key, empty if there are none.
        """
        handle = self.ray_cluster.proxy_actor_handle
        if handle is None:
            return None
        try:
            details = await asyncio.wait_for(
                handle.get_serve_instance_details.remote(),
                timeout=SERVE_COUNTER_PROBE_TIMEOUT_SECONDS,
            )
        except Exception as e:
            self.logger.warning(f"Could not read Serve replica placement: {e}")
            return None

        if not isinstance(details, dict) or "applications" not in details:
            self.logger.warning(
                "Serve replica placement came back without an 'applications' key, "
                "so this turn cannot say what any node was serving"
            )
            return None
        return details

    async def _serve_replicas_by_node(
        self,
    ) -> Optional[Dict[str, Dict[str, Optional[str]]]]:
        """
        Map Ray node ID -> the Serve replicas the controller places on it, each
        replica ID with the name of its actor.

        The join is the documented one: the ``replica`` label on
        ``SERVE_REQUEST_COUNTER_METRIC`` is byte-equal to
        ``ReplicaDetails.replica_id``, and ``ReplicaDetails.node_id`` is the
        scaler's own node key. No name parsing and no actor-ID arithmetic.

        Returns:
            The map, ``{}`` if Serve is running no replicas at all, or None if
            the placement could not be read. None is NOT "no replicas": a node
            whose replicas are unknown cannot be shown to have served nothing,
            so callers must treat None as unmeasurable.
            The actor name is ``""`` for a replica that is still starting, which
            cannot have a request yet, and None if Serve did not report one.
            Serve reports no node for a replica whose environment is still being
            built, so that one is not in the map. Ray lists it as a pending actor,
            and this whole check is skipped while anything is pending.

        ``BioEngineProxyActor.get_serve_instance_details`` reports its own
        failure as an empty dict, which is why the test here is for the
        ``applications`` KEY and not for a truthy value: a controller that
        answered with no applications has the key present and empty, and a
        failed read has no key at all. Collapsing those two would release a
        node on the strength of a read that never happened.
        """
        details = await self._read_serve_details()
        if details is None:
            return None

        by_node: Dict[str, Dict[str, Optional[str]]] = {}
        for application in (details["applications"] or {}).values():
            deployments = (application or {}).get("deployments") or {}
            for deployment in deployments.values():
                for replica in (deployment or {}).get("replicas") or []:
                    node_id = (replica or {}).get("node_id")
                    replica_id = (replica or {}).get("replica_id")
                    if not node_id or not replica_id:
                        continue
                    state = replica.get("state")
                    starting = getattr(state, "value", state) == "STARTING"
                    by_node.setdefault(node_id, {})[replica_id] = (
                        "" if starting else replica.get("actor_name")
                    )
        return by_node

    async def _sample_serve_requests(
        self, job_id: str, replica_ids: Set[str]
    ) -> Optional[float]:
        """
        Read the cumulative Serve request count of this node's own replicas.

        Route (i): a short-lived task pinned to the node reads that node's own
        metrics agent over loopback, so nothing is assumed about head->worker
        reachability of the agent port. A node that cannot run the task, or
        cannot answer it, is unmeasurable.

        Args:
            job_id: SLURM job ID of the worker node to read
            replica_ids: Replica IDs Serve places on that node; only these are
                counted, so a series belonging to some other node's replica
                cannot be credited here

        Returns:
            The summed counter, or None if it could not be read.
        """
        try:
            metrics_port = self._metrics_port_for_job(job_id)
        except Exception as e:
            self.logger.warning(
                f"Could not resolve the metrics port for '{job_id}': {e}"
            )
            return None
        if not metrics_port:
            self.logger.warning(
                f"No metrics port known for job '{job_id}', so its Serve request "
                "counters cannot be read this turn"
            )
            return None

        @ray.remote(num_cpus=0, resources={f"slurm_job_id:{job_id}": 0.01})
        def read_serve_counter(port: int, metric: str) -> str:
            import urllib.request

            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/metrics", timeout=10
            ) as response:
                text = response.read().decode("utf-8", "replace")
            # Return only the series asked for: the full endpoint is well over a
            # thousand lines, and the rest of it is nothing to do with this.
            return "\n".join(
                line for line in text.splitlines() if line.startswith(metric)
            )

        obj_ref = read_serve_counter.remote(metrics_port, SERVE_REQUEST_COUNTER_METRIC)
        try:
            output = await asyncio.wait_for(
                obj_ref, timeout=SERVE_COUNTER_PROBE_TIMEOUT_SECONDS
            )
        except Exception as e:
            # Same reasoning as the GPU probe: a task left pending on a wedged
            # node would hold its share of that node's slurm_job_id resource.
            ray.cancel(obj_ref, force=True)
            self.logger.warning(
                f"Could not read Serve request counters of job '{job_id}': {e}"
            )
            return None

        total = 0.0
        for line in output.splitlines():
            match = re.search(r'replica="([^"]*)"', line)
            if not match or match.group(1) not in replica_ids:
                continue
            try:
                total += float(line.rsplit("}", 1)[-1].strip())
            except (IndexError, ValueError):
                continue
        return total

    async def _serve_request_running(
        self, node_id: str, replicas: Optional[Dict[str, Optional[str]]]
    ) -> Optional[bool]:
        """
        Is a Serve replica on this node working on a request right now?

        The request counter rises only when a request ends. A long call, or a
        training that runs inside one, leaves it still for its whole length, and
        in a phase that does not use the GPU nothing else says the node is busy.

        Each replica actor is asked for its number of ongoing requests. Serve's
        own router uses the same method, and it runs in a separate concurrency
        group, so application code that blocks the replica does not block the
        answer. It is not a public Ray API: if a Ray upgrade removes it, every
        node reads as unmeasurable and is kept, with a warning on each turn.

        A replica that is still starting (its constructor runs) is not asked. It
        has no request yet, and it may not be able to answer. Its node is kept:
        loading a model from disk leaves the GPU idle, and releasing the node then
        would end the start and begin it again on another node. It does not count
        as use, though. Every replica starts once, so counting it would clear the
        churn brake for replicas that are never called.

        Args:
            node_id: Ray node ID, for the log
            replicas: Replica ID -> actor name on that node, or None if the
                placement could not be read

        Returns:
            True if any replica has a request, False if all of them answered and
            none has, or None if that cannot be told or a replica is starting.
        """
        if replicas is None:
            return None

        async def ongoing(replica_id: str, actor_name: Optional[str]) -> Optional[int]:
            if actor_name == "":
                return None  # still starting: keep the node, but it is not in use
            try:
                actor = ray.get_actor(actor_name, namespace=SERVE_ACTOR_NAMESPACE)
                return int(
                    await asyncio.wait_for(
                        actor.get_num_ongoing_requests.remote(),
                        timeout=SERVE_COUNTER_PROBE_TIMEOUT_SECONDS,
                    )
                )
            except Exception as e:
                self.logger.warning(
                    f"Could not read the ongoing requests of replica '{replica_id}' "
                    f"on '{node_id}': {type(e).__name__}: {e}"
                )
                return None

        counts = await asyncio.gather(
            *(ongoing(replica_id, name) for replica_id, name in replicas.items())
        )
        if any(count for count in counts):
            return True
        return None if None in counts else False

    def _metrics_port_for_job(self, job_id: str) -> Optional[int]:
        """Metrics-agent port of the node running ``job_id``, from ``ray.nodes()``.

        The port is per node and assigned by Ray, so it is read rather than
        assumed. The node is identified by the same ``slurm_job_id`` custom
        resource the probe tasks are pinned to, which is the only identifier
        the scaler and Ray agree on here.
        """
        for node in ray.nodes():
            if not node.get("Alive"):
                continue
            if f"slurm_job_id:{job_id}" not in (node.get("Resources") or {}):
                continue
            port = node.get("MetricsExportPort")
            return int(port) if port else None
        return None

    async def _serve_traffic_rose(
        self, node_id: str, job_id: str, replica_ids: Optional[Set[str]]
    ) -> Optional[bool]:
        """
        Did this node's Serve replicas serve a request since the last turn?

        Args:
            node_id: Ray node ID, the key the previous reading is stored under
            job_id: SLURM job ID of that node
            replica_ids: Replicas Serve places there, or None if the placement
                could not be read

        Returns:
            True if the cumulative count rose, False if it did not move, or
            None if this turn cannot tell -- the placement or the counter could
            not be read, there is no earlier reading to compare against, or the
            count went DOWN, which means replicas were replaced and an
            increment was lost with them.
        """
        if replica_ids is None:
            return None
        if not replica_ids:
            # No Serve replica here, so no request can have been served on this
            # node. That is a measurement, not a failure: it leaves the GPU
            # sample to decide, exactly as before this signal existed.
            self.serve_requests_seen.pop(node_id, None)
            return False

        total = await self._sample_serve_requests(job_id, replica_ids)
        if total is None:
            return None

        previous = self.serve_requests_seen.get(node_id)
        self.serve_requests_seen[node_id] = total
        if previous is None:
            # A cumulative counter says nothing about the past on its own: the
            # first reading establishes the baseline the next one is compared
            # against. Reporting False here would credit an unobserved interval
            # as idle, which is the bug this signal exists to fix.
            return None
        if total < previous:
            self.logger.debug(
                f"Serve request counter of '{node_id}' fell from {previous} to "
                f"{total}; replicas were replaced, so this turn is unmeasurable"
            )
            return None
        return total > previous

    async def _read_gpu_power(self, node_id: str, job_id: str) -> Optional[Dict]:
        """Read the power sampler of one GPU job, starting it on first use.

        Returns the sampler's snapshot, or None if it could not be read. A node
        whose sampler cannot be read is unmeasurable, and callers must not treat
        that as idle.
        """
        entry = self.gpu_power_samplers.get(node_id)
        if entry is None or entry[0] != job_id:
            sampler_cls = ray.remote(
                num_cpus=0, resources={f"slurm_job_id:{job_id}": 0.01}
            )(GpuPowerSampler)
            handle = sampler_cls.remote(
                GPU_POWER_SAMPLE_INTERVAL_SECONDS, self.gpu_power_ema_seconds
            )
            self.gpu_power_samplers[node_id] = (job_id, handle)
        else:
            handle = entry[1]

        obj_ref = handle.read.remote()
        try:
            return await asyncio.wait_for(obj_ref, timeout=GPU_PROBE_TIMEOUT_SECONDS)
        except Exception as e:
            self.logger.warning(
                f"Could not read the GPU power of job '{job_id}': {e}; "
                "restarting its sampler next turn"
            )
            # Drop it so the next turn starts a fresh one, and kill this one so
            # it does not keep holding its share of the job's resource.
            self.gpu_power_samplers.pop(node_id, None)
            try:
                ray.kill(handle, no_restart=True)
            except Exception:
                pass
            return None

    async def _find_power_policy_nodes(
        self,
        worker_nodes: Dict[str, dict],
        deadline_only: bool,
        allowance: float = math.inf,
        empty: Sequence[str] = (),
    ) -> Set[str]:
        """
        Find GPU jobs to release before the site's power policy cancels them.

        Used instead of ``_find_gpu_idle_nodes`` when ``gpu_min_power_watts`` is
        set. The site judges each allocated GPU by an exponential moving average
        of its power. A single reading per turn cannot reproduce that, so each
        job has a ``GpuPowerSampler`` averaging every few seconds with the same
        kind of average, and the job is judged by its weakest GPU.

        A job is low when its average, projected forward over the time a
        release takes (one monitoring turn plus the cancellation grace period),
        falls below the floor. A low job is released:

        - at once, if it is so close to the site's grace period that a slow
          release would only just end it in time, because after that the site
          may cancel it at any check;
        - otherwise, only if it holds no replica, after it has been empty and
          low for ``scale_down_threshold``: the ordinary idle release. This one
          is skipped when ``deadline_only`` is set, which the caller does while
          work is pending: a replica still building its runtime draws idle
          power, and only the site's deadline is a reason to take its node
          away mid-build. A node holding a replica is released by the deadline
          rule alone, since releasing it earlier only moves the replica.

        Neither GPU utilization nor request traffic keeps a low job: the site
        counts neither, so a node held for them is cancelled by the site anyway.
        An unmeasurable job is never released by this check.

        Args:
            worker_nodes: Current per-node resources, keyed by Ray node ID
            deadline_only: Apply only the site-deadline rule

        Returns:
            Set of node_ids to release
        """
        now = time.time()
        floor = self.gpu_min_power_watts
        tau = self.gpu_power_ema_seconds
        lead_time = self.scale_down_check_interval + self.grace_period
        # How long before the site's grace period a low job must be decided on, so
        # that the slowest release still ends it in time: a turn may just have
        # missed the mark and the next one may run late, and ``_close_worker``
        # waits up to ``grace_period`` for Ray to stop and again for the node to
        # leave before it cancels the job.
        deadline_lead = 2 * self.scale_down_check_interval + 2 * self.grace_period

        # Job age as the site counts it: time since the job STARTED, not since
        # its node joined Ray, which is later by the container's start-up.
        elapsed_by_job = {}
        try:
            job_status = await self.get_job_status()
            elapsed_by_job = {
                job["job_id"]: job["elapsed_seconds"] for job in job_status["running"]
            }
        except Exception as e:
            self.logger.warning(f"Could not read worker job ages: {e}")

        nodes_to_release = set()
        unused = {}

        def release(node_id: str, facts: str, reason: str) -> None:
            job_id = worker_nodes[node_id]["slurm_job_id"]
            self.logger.info(
                f"Worker '{node_id}' (job_id='{job_id}') releases its GPUs before the "
                f"site's power policy would cancel it: {facts}, and {reason}"
            )
            nodes_to_release.add(node_id)
            self._note_gpu_release(node_id, job_id, now)

        for node_id, node_resources in worker_nodes.items():
            if not node_resources["total_gpu"] or node_id in self.worker_deletion_tasks:
                self.gpu_power_low_since.pop(node_id, None)
                continue

            job_id = node_resources["slurm_job_id"]
            first_seen = self.gpu_node_first_seen.setdefault(node_id, now)
            # A node holding a replica is released by the site's deadline only.
            # The ordinary idle threshold is for EMPTY nodes, and counts from
            # when the node became empty. Releasing an occupied low node at the
            # threshold only restarts its replica on another node every few
            # minutes, long before the site would act -- measured: a replica
            # serving one call a minute was moved every ~10 min, and a replica
            # placed on a node already low for the threshold lived 31-43 s.
            used_gpu = node_resources.get("used_gpu", 0) or 0
            occupied = used_gpu > 0
            if occupied:
                self.gpu_power_low_since.pop(node_id, None)
            reading = await self._read_gpu_power(node_id, job_id)
            sample_age = reading.get("sample_age") if reading else None
            if (
                not reading
                or not reading.get("ema")
                or sample_age is None
                or sample_age > GPU_POWER_SAMPLE_STALE_SECONDS
            ):
                if reading is not None:
                    self.logger.warning(
                        f"GPU power of job '{job_id}' is unmeasurable "
                        f"(sample age: {sample_age}, error: {reading.get('error')}); "
                        "not releasing it on power"
                    )
                self.gpu_power_low_since.pop(node_id, None)
                continue

            ema_by_gpu = reading["ema"]
            weakest = min(ema_by_gpu, key=ema_by_gpu.get)
            ema = ema_by_gpu[weakest]
            latest = reading["latest"].get(weakest, ema)
            projected = project_power_ema(ema, latest, lead_time, tau)

            if max(ema, latest) >= floor:
                # Real work reached this node; evidence for the churn brake.
                self.gpu_observed_busy.add(node_id)
            if projected >= floor:
                self.gpu_power_low_since.pop(node_id, None)
                continue

            low_since = self.gpu_power_low_since.setdefault(node_id, now)
            age = elapsed_by_job.get(job_id)
            if age is None:
                age = now - first_seen
                self.logger.warning(
                    f"SLURM did not report the age of job '{job_id}'; counting "
                    f"{age:.0f}s from when this worker first saw it, which is too "
                    "young if the worker was restarted since"
                )
            near_deadline = age + deadline_lead >= self.gpu_power_grace_seconds
            low_for = now - low_since

            facts = (
                f"GPU {weakest} average {ema:.1f}W (latest {latest:.1f}W, projected "
                f"{projected:.1f}W in {lead_time:.0f}s) is below {floor:.1f}W"
            )
            if near_deadline:
                release(
                    node_id,
                    facts,
                    f"job age {age:.0f}s is within {deadline_lead:.0f}s of the site's "
                    f"{self.gpu_power_grace_seconds:.0f}s grace period",
                )
            elif not deadline_only and low_for > self.scale_down_threshold:
                reason = (
                    f"it has held no GPU replica and been below the floor for "
                    f"{low_for:.1f}s"
                )
                unused[node_id] = (facts, reason)

        for node_id in _choose_unused(
            unused, empty, nodes_to_release, allowance, worker_nodes
        ):
            release(node_id, *unused[node_id])

        for state in (
            self.gpu_power_samplers,
            self.gpu_power_low_since,
            self.gpu_node_first_seen,
        ):
            for node_id in set(state) - set(worker_nodes):
                state.pop(node_id)
        self.gpu_observed_busy &= set(worker_nodes)

        return nodes_to_release

    async def _find_gpu_idle_nodes(
        self,
        worker_nodes: Dict[str, dict],
        allowance: float = math.inf,
        empty: Sequence[str] = (),
    ) -> Set[str]:
        """
        Find GPU worker nodes whose GPUs have gone unused for longer than the threshold.

        ``_check_is_idle`` only sees what Ray has promised a node, and a Ray Serve
        replica that is alive but serving nothing keeps its CPU and GPU reserved.
        Such a node is never a scale-down candidate there, while the physical GPU
        draws idle power until the site reaps the allocation. Measuring the
        hardware instead is what closes that gap.

        THREE signals decide "was this node used", because none of them can do
        it alone. ``_sample_gpu_is_busy`` reads ``nvidia-smi`` once per turn, so
        a call that starts and finishes between two turns is never observed --
        the normal case for an interactive app, not an edge case.
        ``_serve_traffic_rose`` reads Ray Serve's cumulative per-replica request
        counter, which such a call still increments once it has ended.
        ``_serve_request_running`` asks the replicas for a request in progress,
        which the counter cannot show: a long call or a training in a phase that
        does not use the GPU. The GPU sample is kept because a node can be
        working without Serve traffic at all. The combining rule is in the loop
        below.

        What none of them sees is work an application starts in the background
        and leaves running after its call has returned, while the GPU is idle.

        Args:
            worker_nodes: Current per-node resources, keyed by Ray node ID

        Returns:
            Set of node_ids whose GPUs have been idle past the scale down threshold
        """
        if self.gpu_min_power_watts is not None:
            return await self._find_power_policy_nodes(
                worker_nodes, deadline_only=False, allowance=allowance, empty=empty
            )

        current_time = time.time()

        # This probe is skipped while work is pending (see `check_scaling`), so a
        # gap in sampling is expected rather than exceptional -- and a gap says
        # nothing about what the GPUs did meanwhile. Clearing restarts the idle
        # count from now instead of crediting the unobserved interval as idle.
        sampling_gap = current_time - self.last_gpu_sample_time
        if sampling_gap > 2 * self.scale_down_check_interval:
            self.gpu_idle_since.clear()
        self.last_gpu_sample_time = current_time

        # One read for the whole turn: the placement is cluster-wide, and asking
        # the controller once per node would multiply the same answer. None here
        # makes every node unmeasurable this turn, which is the conservative
        # direction -- it delays releases, it never causes one.
        replicas_by_node = await self._serve_replicas_by_node()

        unused = {}
        for node_id, node_resources in worker_nodes.items():
            if not node_resources["total_gpu"] or node_id in self.worker_deletion_tasks:
                self.gpu_idle_since.pop(node_id, None)
                continue

            job_id = node_resources["slurm_job_id"]
            replicas = (
                None if replicas_by_node is None else replicas_by_node.get(node_id, {})
            )
            # Concurrently, because the probes are independent and each has
            # its own timeout. Serially they ADD, and the sum matters: this
            # function clears every node's idle clock once a turn overruns twice
            # the check interval (see the sampling_gap reset above), so stretching
            # a turn does not merely delay the decision, it stops idle time
            # accumulating at all. Serial probes would lower the number of
            # wedged nodes needed to trigger that, which would be a regression in
            # the very release path this signal is here to improve.
            #
            # They are NOT collapsed into "skip the Serve read when the GPU probe
            # could not answer": an unmeasurable GPU with a counter that rose is
            # BUSY by the table below -- traffic wins over a GPU reading nobody
            # obtained -- so short-circuiting on the GPU probe would discard the
            # one signal that can still decide.
            signals = await asyncio.gather(
                self._sample_gpu_is_busy(job_id),
                self._serve_traffic_rose(
                    node_id, job_id, None if replicas is None else set(replicas)
                ),
                self._serve_request_running(node_id, replicas),
            )

            # Three signals, and they answer different questions. The GPU sample
            # is instantaneous, so it misses a call that began and ended between
            # two turns. The Serve counter is cumulative, so it sees that call but
            # not one that is still running. The replicas know about the running
            # one. None subsumes the others, so any of them is enough for "busy",
            # and "idle" takes all three:
            #
            #   | any signal says busy                    | busy               |
            #   | no counter rise, no request, GPU idle   | IDLE, may release  |
            #   | none busy, at least one could not tell, | kept, but not      |
            #   |   or a replica is still starting        |   counted as used  |
            #
            # ``None`` from a probe means "could not tell", never "idle": a node
            # that cannot be measured must not be released on the strength of a
            # reading nobody obtained.
            if any(signal is True for signal in signals):
                # Real work reached this node, so the request it was provisioned
                # for was worth satisfying. Only a genuine busy reading counts:
                # an unmeasurable node reads ``None``, which is not evidence of
                # work and must not clear the churn brake.
                self.gpu_observed_busy.add(node_id)
                self.gpu_idle_since.pop(node_id, None)
                continue
            if any(signal is None for signal in signals):
                # None says busy, but one could not be read or a replica starts.
                self.gpu_idle_since.pop(node_id, None)
                continue

            idle_time = current_time - self.gpu_idle_since.setdefault(
                node_id, current_time
            )
            if idle_time > self.scale_down_threshold:
                unused[node_id] = idle_time

        gpu_idle_nodes = _choose_unused(unused, empty, set(), allowance, worker_nodes)
        for node_id in gpu_idle_nodes:
            job_id = worker_nodes[node_id]["slurm_job_id"]
            self.logger.info(
                f"Worker '{node_id}' (job_id='{job_id}') has held its GPUs without "
                f"using them for {unused[node_id]:.1f}s"
            )
            self._note_gpu_release(node_id, job_id, current_time)

        for node_id in set(self.gpu_idle_since) - set(worker_nodes):
            self.gpu_idle_since.pop(node_id)
        for node_id in set(self.serve_requests_seen) - set(worker_nodes):
            self.serve_requests_seen.pop(node_id)
        self.gpu_observed_busy &= set(worker_nodes)

        return gpu_idle_nodes

    def _requested_resources(self, required_resources: Dict) -> tuple:
        """Turn one pending item's requirements into the worker to submit.

        Extracted so that ``_check_scale_up`` can cost out EVERY pending
        candidate against the GPU-churn brakes before it commits to one. It was
        inline when the function only ever looked at a single candidate; a
        braked candidate then ended the turn, and other pending shapes waited
        out a brake that was never about them.

        Returns:
            ``(num_gpus, num_cpus, mem_in_gb_per_cpu)``, already floored to this
            worker's configured defaults -- so two different requests that floor
            to the same worker share one brake, which is what makes the brake a
            statement about the hardware rather than about the request.
        """
        num_cpus = required_resources.get("CPU", 1) or 1
        num_gpus = required_resources.get("GPU", 0)
        # VRAM-packed replicas carry their GPU demand as a custom resource and
        # only a sub-1 num_gpus to bind a device, so a VRAM request alone must
        # still provision a GPU worker.
        if required_resources.get("VRAM_MB", 0) and num_gpus < 1:
            num_gpus = 1

        if num_cpus < self.default_num_cpus:
            num_cpus = self.default_num_cpus
        # SLURM is asked per CPU, so divide by the CPUs the job really gets.
        memory = required_resources.get("memory", 0) / 1024**3
        mem_in_gb_per_cpu = math.ceil(memory / int(num_cpus))
        if num_gpus < self.default_num_gpus:
            num_gpus = self.default_num_gpus
        if mem_in_gb_per_cpu < self.default_mem_in_gb_per_cpu:
            mem_in_gb_per_cpu = self.default_mem_in_gb_per_cpu

        return num_gpus, num_cpus, mem_in_gb_per_cpu

    @staticmethod
    def _worker_shape(num_gpus, num_cpus, mem_in_gb_per_cpu) -> tuple:
        """The key a GPU-churn brake is filed under: one submitted worker shape.

        Exists so the two sides cannot disagree. Ray reports resources as
        floats, so the figures ``_check_scale_up`` derives from
        ``pending_resources`` can be ``1.0`` where the ones ``_add_worker``
        coerces are ``1`` -- and ``(1.0, 1, 1) != (1, 1, 1)``, so a brake filed
        by one side would never be found by the other. That failure is silent
        and reads as "the brake simply never fires", which is the pre-brake
        behaviour, so nothing would have gone red.
        """
        return (int(num_gpus), int(num_cpus), int(mem_in_gb_per_cpu))

    def _note_gpu_release(self, node_id: str, job_id: str, current_time: float) -> None:
        """Record a GPU-idle release and brake the next scale-up if it churned.

        The discriminator is whether this node's GPU was ever *observed busy*,
        not which application or request it was provisioned for. That matters
        for two opposite reasons:

        * A node that did real work and then went quiet is an ordinary
          scale-down. Its request deserves to be satisfied again the moment it
          comes back, so a release like that clears the brake outright --
          otherwise an application in genuine use would be denied the GPU it
          just earned.
        * A node that never drew power was provisioned for a request that
          satisfying did not help. Doing it again at full speed is the loop
          this brake exists to bound.

        What the brake is then *aimed* at is the shape THIS node was submitted
        with, read from ``submitted_shapes`` under this node's own job id, and
        there is one brake per shape. Aiming it at the most recent submission
        instead was wrong in both directions at once: an unrelated request
        submitted after the churning one inherited the brake, and the churning
        request, no longer the latest, went free.

        Two apps that happen to request the identical shape do still share one
        brake: nothing at this layer can tell their pending requests apart,
        because ``pending_resources`` carries resource demands and no
        application identity (see ``RayCluster``'s status payload). That is a
        known limitation of braking here, not an oversight.

        A node whose shape was never recorded -- one the worker adopted rather
        than submitted -- brakes nothing. There is no shape to file the brake
        under, and guessing one would aim it at an unrelated request.
        """
        shape = self.submitted_shapes.pop(job_id, None)

        # DISARMED unless a site opted in. The pop above still runs, so the
        # pairing is cleaned up either way and the dict cannot grow just because
        # the brake is off; what is skipped is FILING a brake. Returning here
        # rather than checking the flag at the consult site is deliberate: no
        # brake is ever recorded, so there is no state for a later code path to
        # read by mistake, and ``shape_backoff_until`` stays empty on a disarmed
        # worker -- which is the invariant the equivalence test asserts.
        if not self.enable_gpu_churn_brake:
            return

        if node_id in self.gpu_observed_busy:
            if shape is not None:
                self.shape_unused_releases.pop(shape, None)
                self.shape_backoff_until.pop(shape, None)
                self.shape_backoff_logged.pop(shape, None)
            return

        if shape is None:
            self.logger.debug(
                f"Worker '{node_id}' (job_id='{job_id}') was released without "
                "having used its GPU, but this worker has no record of the "
                "resources it was submitted with, so no scale-up is held back."
            )
            return

        releases = self.shape_unused_releases.get(shape, 0) + 1
        self.shape_unused_releases[shape] = releases
        # Double each time, starting at twice the release threshold, so the
        # brake is always longer than the idle interval that earned it.
        backoff = min(
            self.scale_down_threshold * 2**releases,
            GPU_CHURN_BACKOFF_MAX_SECONDS,
        )
        self.shape_backoff_until[shape] = current_time + backoff
        self.shape_backoff_logged[shape] = False
        self.logger.info(
            f"Worker '{node_id}' never used the GPU it was given. Waiting "
            f"{backoff}s before provisioning another {shape[0]} GPU(s) / "
            f"{shape[1]} CPU(s) / {shape[2]}G-per-CPU worker (unused releases "
            f"of that shape in a row: {releases}). Other shapes are unaffected."
        )

    def _reset_gpu_churn_state(self) -> None:
        """Forget the churn history once the cluster has gone quiet.

        Called when nothing is pending and no worker job is left, which means
        whatever was churning is gone -- the application was stopped, or it
        finally got called and finished. The next application to ask for a GPU
        is a different question and must not inherit a brake it did not earn.
        """
        if self.shape_unused_releases or self.shape_backoff_until:
            self.logger.debug(
                "Cluster is quiet with no pending work; clearing the GPU-churn "
                f"backoff for {len(self.shape_backoff_until)} shape(s) "
                f"({sum(self.shape_unused_releases.values())} unused "
                "release(s) in total)."
            )
        self.gpu_observed_busy.clear()
        self.submitted_shapes.clear()
        self.shape_unused_releases.clear()
        self.shape_backoff_until.clear()
        self.shape_backoff_logged.clear()

    async def _log_replicas_that_stop(
        self, node_ids: Set[str], worker_nodes: Dict[str, dict]
    ) -> None:
        """
        Name the Serve replicas that stop with the nodes about to be given back.

        A node counts as unused when its GPU is, and a replica without a GPU may
        still run there, for example because the head node had no room for it. Its
        application is then without it until Serve has started it elsewhere.
        """
        details = await self._read_serve_details()
        if details is None:
            self.logger.warning(
                "Could not read which replicas run on the "
                f"{len(node_ids)} worker(s) about to be released"
            )
            return
        stopping: Dict[str, List[str]] = {}
        for app_name, application in (details["applications"] or {}).items():
            deployments = (application or {}).get("deployments") or {}
            for deployment_name, deployment in deployments.items():
                config = (deployment or {}).get("deployment_config") or {}
                options = config.get("ray_actor_options") or {}
                kind = "GPU" if options.get("num_gpus") else "no GPU"
                for replica in (deployment or {}).get("replicas") or []:
                    if (replica or {}).get("node_id") in node_ids:
                        stopping.setdefault(replica["node_id"], []).append(
                            f"{app_name}/{deployment_name}/{replica.get('replica_id')} "
                            f"({kind})"
                        )
        for node_id, replicas in stopping.items():
            self.logger.warning(
                f"Releasing worker '{node_id}' "
                f"(job_id='{worker_nodes[node_id]['slurm_job_id']}') stops "
                f"{len(replicas)} replica(s) running there: "
                f"{', '.join(sorted(replicas))}. Ray Serve starts them again on "
                "another node."
            )

    async def _check_scale_down(self, probe_gpus: bool = True) -> None:
        """
        Attempt to scale down the cluster by removing idle workers.

        Checks if scaling down is allowed based on cooldown periods and worker limits.
        If conditions are met, identifies the longest idle node and removes it.

        Args:
            probe_gpus: Also release nodes whose GPUs are physically idle. Off while
                the cluster has pending demand: a replica still building its runtime
                environment holds a reservation but draws no power, so the hardware
                probe cannot tell it from a parked one and would tear it down mid-build.

        Raises:
            Exception: If worker removal fails
        """
        # SCALE DOWN LOGIC
        current_time = time.time()
        n_worker_jobs = await self.get_num_worker_jobs()

        # Nothing pending (`probe_gpus` is the caller's `not pending`) and no
        # worker job left: whatever was churning is over, so a GPU-churn brake
        # earned by it must not be charged to the next application to ask.
        if probe_gpus and n_worker_jobs == 0:
            self._reset_gpu_churn_state()

        # How many workers may go without falling below the minimum. A job that the
        # site is about to cancel goes even then, so that rule runs at the minimum too.
        allowance = max(0, n_worker_jobs - self.min_workers)
        site_ends_jobs = self.gpu_min_power_watts is not None and n_worker_jobs > 0

        # Check if we can scale down based on cooldown and worker limits
        can_scale_down = (
            # Ray cluster has status history available
            self.ray_cluster.cluster_status_history is not None
            # Idle node check interval has passed
            and (current_time - self.last_scale_down_check)
            > self.scale_down_check_interval
            # Not at min worker limit
            and (allowance > 0 or site_ends_jobs)
        )
        if not can_scale_down:
            return

        self.logger.debug("Checking for idle workers to scale down...")
        self.last_scale_down_check = current_time

        # Find nodes that have been idle for at least the threshold duration
        nodes_to_remove = None
        max_idle_time = 0

        for i, (timepoint, cluster_status) in enumerate(
            reversed(self.ray_cluster.cluster_status_history.items())
        ):
            idle_nodes = await self._find_idle_nodes(cluster_status["nodes"])
            idle_time = current_time - timepoint

            # If no idle nodes found at this timepoint, stop checking further back
            if not idle_nodes:
                break

            # If this is the first iteration, initialize nodes_to_remove
            if i == 0:
                nodes_to_remove = idle_nodes
                max_idle_time = idle_time
            else:
                # Find intersection of nodes to remove and current idle nodes
                overlap = nodes_to_remove & idle_nodes
                if len(overlap) == 0:
                    # No overlap means no persistently idle nodes, stop checking
                    break

                nodes_to_remove = overlap
                max_idle_time = idle_time

                # If we've found nodes idle for longer than threshold, we can stop
                if idle_time > self.scale_down_threshold:
                    break

        worker_nodes = self.ray_cluster.status["nodes"]

        # Collect the nodes that have been idle for at least the threshold
        empty = []
        if nodes_to_remove and max_idle_time > self.scale_down_threshold:
            for idle_node_id in sorted(
                nodes_to_remove - set(self.worker_deletion_tasks)
            ):
                # Double-check current worker status to ensure it's still idle
                worker_resources = worker_nodes.get(idle_node_id)
                if worker_resources and await self._check_is_idle(worker_resources):
                    empty.append(idle_node_id)

            if not empty:
                self.logger.debug(
                    "No workers met the criteria for removal after final validation"
                )
        else:
            self.logger.debug(
                f"No idle workers found to scale down. Max idle time: {max_idle_time:.1f}s (threshold: {self.scale_down_threshold}s)"
            )

        # Reservations alone keep a node with a parked replica out of the set above
        # forever, so ask the hardware as well.
        #
        # Under a site power policy the check runs even while work is pending:
        # the site cancels a low-power job whatever else the cluster is waiting
        # for, so the deadline rule cannot wait for the queue to clear.
        nodes_to_close = set()
        if self.gpu_min_power_watts is not None:
            nodes_to_close = await self._find_power_policy_nodes(
                worker_nodes,
                deadline_only=not probe_gpus,
                allowance=allowance,
                empty=empty,
            )
        elif probe_gpus:
            nodes_to_close = await self._find_gpu_idle_nodes(
                worker_nodes, allowance=allowance, empty=empty
            )

        for node_id in empty:
            if node_id in nodes_to_close or len(nodes_to_close) < allowance:
                self.logger.info(
                    f"Scaling down worker '{node_id}' due to inactivity for at least {max_idle_time:.1f}s"
                )
                nodes_to_close.add(node_id)

        nodes_to_close = {
            node_id
            for node_id in nodes_to_close
            if node_id not in self.worker_deletion_tasks
        }
        if nodes_to_close:
            await self._log_replicas_that_stop(nodes_to_close, worker_nodes)
        for node_id in nodes_to_close:
            job_id = worker_nodes[node_id]["slurm_job_id"]
            self.worker_deletion_tasks[node_id] = asyncio.create_task(
                self._close_worker(node_id=node_id, job_id=job_id),
                name=f"WorkerScaleDownTask_{node_id}",
            )

    async def get_num_worker_jobs(self) -> int:
        """
        Get number of SLURM workers in the cluster (configuring, pending or running).

        Queries SLURM for all BioEngine worker jobs regardless of their current state.
        This includes jobs that are pending in the queue, configuring, or actively running.

        Returns:
            Total count of BioEngine worker jobs in all states

        Raises:
            Exception: If job query fails due to SLURM connection issues
        """
        return len(await self._get_jobs()) - len(self.worker_deletion_tasks)

    @staticmethod
    def _parse_slurm_duration(value: str) -> Optional[int]:
        """Parse a SLURM duration string into seconds.

        SLURM emits durations as ``[D-]HH:MM:SS`` or ``MM:SS`` (the leading
        ``D-`` is days). ``UNLIMITED`` / ``INVALID`` / ``NOT_SET`` collapse to
        ``None`` so callers can skip "remaining time" calculations gracefully.
        """
        if not value or value in {"UNLIMITED", "INVALID", "NOT_SET", "N/A"}:
            return None
        days = 0
        rest = value
        if "-" in value:
            d, _, rest = value.partition("-")
            try:
                days = int(d)
            except ValueError:
                return None
        parts = rest.split(":")
        try:
            parts_int = [int(p) for p in parts]
        except ValueError:
            return None
        if len(parts_int) == 3:
            h, m, s = parts_int
        elif len(parts_int) == 2:
            h, m, s = 0, parts_int[0], parts_int[1]
        else:
            return None
        return days * 86400 + h * 3600 + m * 60 + s

    @staticmethod
    def _parse_slurm_timestamp(value: str) -> Optional[float]:
        """Parse a SLURM ISO-ish timestamp (``YYYY-MM-DDTHH:MM:SS``) → epoch seconds."""
        if not value or value in {"N/A", "Unknown", "None"}:
            return None
        try:
            return time.mktime(time.strptime(value, "%Y-%m-%dT%H:%M:%S"))
        except (ValueError, OverflowError):
            return None

    async def get_job_status(self) -> Dict[str, List[Dict[str, Any]]]:
        """Snapshot of BioEngine worker SLURM jobs split into queued vs running.

        Each entry carries the timing information needed by the dashboard to
        render "waited for / remaining in" badges:

        - **queued** (pending in the SLURM queue, state ``PD``/``CF``):
          ``job_id``, ``state``, ``submit_time`` (epoch s, may be ``None``),
          ``pending_seconds`` (int, may be ``None``), ``reason`` (str),
          ``estimated_start_time`` (epoch s, SLURM's estimate, ``None`` when
          SLURM has none) and ``estimated_start_in_seconds`` (int, may be
          ``None``; 0 once the estimate has passed).
        - **running** (state ``R``): ``job_id``, ``state``, ``node``,
          ``start_time`` (epoch s, may be ``None``), ``time_limit_seconds``
          (int, may be ``None``), ``elapsed_seconds`` (int),
          ``remaining_seconds`` (int, may be ``None`` if no time limit).

        - **other** (neither waiting nor running nor ended, such as ``SUSPENDED``):
          ``job_id``, ``state``, ``reason``.

        Two more fields tell "no jobs" from "nobody can say" and "none accepted":

        - **error** (str or ``None``): why the queue could not be read. The lists are
          empty then, which says nothing about the jobs.
        - **last_refusal** (or ``None``): the last job that SLURM did not accept:
          ``time`` (epoch s), ``reason``, ``next_attempt`` (epoch s, the earliest
          one, never in the past), ``num_gpus``, ``num_cpus``. It ends when a job with the same resources
          is accepted on any account, or 10 minutes after ``next_attempt`` if nothing
          asked for them again.

        All durations are accurate to the second, but the UI should round to
        the minute when displaying — per-second updates would be churny.
        """

        def result(queued=(), running=(), other=(), error=None):
            return {
                "queued": list(queued),
                "running": list(running),
                "other": list(other),
                "error": error,
                "last_refusal": self._last_refusal(),
            }

        try:
            proc = await asyncio.create_subprocess_exec(
                "squeue",
                "-u",
                os.environ["USER"],
                "-n",
                self.job_name,
                "-h",
                # By default squeue leaves out suspended and other rare states.
                "--states=all",
                "-o",
                "%i|%T|%V|%S|%l|%M|%R|%N",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()
            if proc.returncode != 0:
                err = (stderr.decode() if stderr else "").strip()
                self.logger.warning(f"squeue failed (exit {proc.returncode}): {err}")
                return result(
                    error=slurm_error_reason(err)
                    or "squeue failed; the log of the worker says why"
                )
        except FileNotFoundError:
            # squeue not available (e.g. running unit tests without SLURM)
            return result(error="squeue is not installed on this machine")

        now = time.time()
        queued: List[Dict[str, Any]] = []
        running: List[Dict[str, Any]] = []
        other: List[Dict[str, Any]] = []
        for line in stdout.decode().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("|")
            if len(parts) < 8:
                continue
            job_id, state, submit_s, start_s, time_limit_s, elapsed_s, reason, node = (
                parts
            )
            submit_t = self._parse_slurm_timestamp(submit_s)
            start_t = self._parse_slurm_timestamp(start_s)
            time_limit = self._parse_slurm_duration(time_limit_s)
            elapsed = self._parse_slurm_duration(elapsed_s) or 0

            if state == "RUNNING":
                remaining: Optional[int]
                if time_limit is not None:
                    remaining = max(0, time_limit - elapsed)
                else:
                    remaining = None
                running.append(
                    {
                        "job_id": job_id,
                        "state": state,
                        "node": node or None,
                        "start_time": start_t,
                        "time_limit_seconds": time_limit,
                        "elapsed_seconds": elapsed,
                        "remaining_seconds": remaining,
                    }
                )
            elif state in ("PENDING", "CONFIGURING"):
                # Only states that have not yet started the user payload.
                pending_secs: Optional[int]
                if submit_t is not None:
                    pending_secs = max(0, int(now - submit_t))
                else:
                    pending_secs = None
                # For a pending job squeue's %S is SLURM's own estimate of when
                # it will start (the backfill scheduler's answer, as with
                # `squeue --start`), or N/A when it has none. Without it a
                # caller cannot tell a job queued until tomorrow from a broken
                # worker: both read as "0 GPUs, one job pending".
                starts_in: Optional[int]
                if start_t is not None:
                    starts_in = max(0, int(start_t - now))
                else:
                    starts_in = None
                queued.append(
                    {
                        "job_id": job_id,
                        "state": state,
                        "submit_time": submit_t,
                        "pending_seconds": pending_secs,
                        "reason": reason,
                        "estimated_start_time": start_t,
                        "estimated_start_in_seconds": starts_in,
                    }
                )
            elif state not in ENDED_JOB_STATES:
                other.append({"job_id": job_id, "state": state, "reason": reason})
            # Ended states are intentionally dropped: the job's resources are being
            # released and the dashboard shouldn't render it as "waiting" any more.
        return result(queued, running, other)

    async def check_scaling(self) -> None:
        """
        Make scaling decisions based on resource utilization and pending tasks.

        Evaluates the current cluster state including pending tasks and worker jobs,
        then decides whether to scale up (if there are pending tasks) and whether to
        scale down (if workers are idle). Updates the last scaling decision timestamp.

        Raises:
            Exception: If Ray is not initialized or scaling decision fails
        """
        view = self.ray_cluster.status["cluster"]["pending_resources"]
        # The requests that Ray cannot place count too. Ray keeps them apart from its
        # records of tasks, so they are there when the lists behind "total" are not
        # complete (see "incomplete").
        demands = view.get("demands")
        pending = view["total"] > 0 or bool(demands)
        if pending:
            await self._check_scale_up()
        incomplete = view.get("incomplete") or ()
        if "actors" in incomplete or (incomplete and demands is None):
            # A replica that builds its environment already has its node, so Ray has no
            # request for it. Only the list of actors shows it, and its GPU draws no
            # power. Without that list do not end a job for a quiet GPU. A job that Ray
            # reports as idle still ends.
            pending = True
        # Scale-down is checked either way. Pending demand that no permitted worker
        # can satisfy — a request above `max_workers`, or above what one node holds —
        # never clears, and while it stood this check was skipped, so an idle worker
        # was held until the site reaped it. Measured on Berzelius: job 18634431 sat
        # idle for 733s with one unsatisfiable pending actor and was not released,
        # then went 2s after that actor was killed, reporting 302.3s of accumulated
        # idleness it had already had all along.
        await self._check_scale_down(probe_gpus=not pending)

    async def close_all(self):
        """
        Shut down all SLURM worker nodes from the Ray cluster.

        Gracefully stops each worker by sending a stop command to the node,
        then cancels the corresponding SLURM job.

        Raises:
            RuntimeError: If Ray is not initialized or shutdown fails
            Exception: If worker shutdown fails for any other reason
        """
        try:
            # Stop current worker creation task if it exists
            for task in list(self.worker_creation_tasks):
                if not task.done():
                    task.cancel()

            # Get all worker nodes
            worker_nodes = self.ray_cluster.status["nodes"]

            if worker_nodes:
                self.logger.info(f"Found {len(worker_nodes)} active worker nodes")

                # Stop each worker node
                graceful_stops = []
                for node_id, node_resources in worker_nodes.items():
                    job_id = node_resources["slurm_job_id"]
                    task = asyncio.create_task(
                        self._close_worker(node_id=node_id, job_id=job_id),
                        name=f"WorkerScaleDownTask_{node_id}",
                    )
                    self.worker_deletion_tasks[node_id] = task
                    graceful_stops.append(task)

                await asyncio.gather(*graceful_stops, return_exceptions=True)
            else:
                self.logger.info("No active worker nodes found")

            # Always sweep SLURM: jobs that are still queued, or started but not
            # yet joined to Ray, have no node entry and would otherwise survive
            # the worker's shutdown and burn allocation until their time limit.
            remaining_jobs = await self._get_job_ids()
            if remaining_jobs:
                self.logger.warning(
                    f"Some jobs are still running after shutdown: {remaining_jobs}. Cancelling them..."
                )
                cancelled_jobs = await self._cancel_jobs(remaining_jobs)
                if cancelled_jobs:
                    self.logger.warning(
                        f"Cancelled jobs after shutdown: {cancelled_jobs}"
                    )
                else:
                    self.logger.info("All jobs cancelled successfully")

        except Exception as e:
            self.logger.error(f"Error shutting down all workers: {e}")
            raise e
