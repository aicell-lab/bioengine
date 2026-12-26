"""
bioengine worker — start, stop and follow a BioEngine worker container.

Wraps the container invocation from docs/deployment-guide.md. Worker arguments
are forwarded verbatim to ``python -m bioengine.worker`` inside the image, so
this module never has to know what they are.

Examples:
  bioengine worker start -- --mode single-machine --head-num-cpus 4
  bioengine worker start --dry-run -- --mode single-machine
  bioengine worker logs -f
  bioengine worker stop
"""

from __future__ import annotations

import glob
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import click

from bioengine import __version__
from bioengine.cli.utils import error_exit
from bioengine.utils import read_meminfo

DEFAULT_IMAGE_REPO = "ghcr.io/aicell-lab/bioengine-worker"
DEFAULT_CONTAINER_NAME = "bioengine-worker"
DEFAULT_WORKSPACE_DIR = Path.home() / ".bioengine"
# The path the image mounts the workspace at — see docs/deployment-guide.md.
CONTAINER_WORKSPACE_DIR = "/.bioengine"
DEFAULT_SHM_SIZE = "8g"
# Marks a container that ``worker start --restart`` keeps after its end, so that
# ``worker stop`` removes it, and only it.
RESTART_LABEL = "bioengine.restart"
RESTART_POLICY = "on-failure"
RESTART_PAUSE_SECONDS = 60

# Workers on one host advertise their configured resources here so each can see
# what its co-tenants were promised. A worker cannot read a sibling's cgroup or
# argv from inside its own container, so this shared directory is the only way
# those reservations become comparable. Sibling of the per-worker workspace
# directory, so one host's workers share it however they name their own.
DEFAULT_CENSUS_DIR = Path.home() / ".bioengine-hosts"
CONTAINER_CENSUS_DIR = "/.bioengine-hosts"
# Share of host memory the container may use when --memory is left at "auto".
# Deliberately generous: the point of a default is to give Ray a cgroup number
# to budget against instead of the host's total, which it gets at any cap. A
# tight default would instead turn working single-machine deployments into
# crash loops, because exceeding a cgroup limit kills processes inside the
# container. Bounding BioEngine's share of a *shared* host is a separate
# problem that a number chosen here cannot solve — see the co-tenancy census.
DEFAULT_MEMORY_FRACTION = 0.9
AUTO_MEMORY = "auto"
_MEMORY_DISABLED = ("none", "0", "")


def _auto_memory_limit() -> Optional[str]:
    """Container limit for ``--memory auto``, or None if it can't be computed."""
    try:
        mem_total = read_meminfo()["MemTotal"]
    except Exception:
        # Advisory: a host whose meminfo cannot be read simply gets no limit,
        # which is the behaviour from before this flag existed.
        return None
    gib = int(mem_total * DEFAULT_MEMORY_FRACTION) // (1024**3)
    return f"{gib}g" if gib > 0 else None


def resolve_memory(memory: str) -> Optional[str]:
    """Turn the ``--memory`` option into a runtime value, or None for no limit."""
    value = (memory or "").strip().lower()
    if value in _MEMORY_DISABLED:
        return None
    if value == AUTO_MEMORY:
        return _auto_memory_limit()
    return memory.strip()


# Only the GPU flag differs between docker and podman (deployment-guide.md).
_GPU_FLAGS = {
    "docker": ["--gpus=all"],
    "podman": ["--device", "nvidia.com/gpu=all"],
    "apptainer": ["--nv"],
    "singularity": ["--nv"],
}

# Singularity is apptainer's predecessor and the CLI surface this launcher uses
# is identical, so both take the same command shape. They differ only in the
# prefix each one honours for forwarding host variables into the container.
_SIF_RUNTIMES = ("apptainer", "singularity")
_SIF_ENV_PREFIX = {"apptainer": "APPTAINERENV_", "singularity": "SINGULARITYENV_"}

# Only the nodes the prestart hook actually injects. Measured against a running
# container: `--gpus=all` alone grants nvidia0..N, nvidiactl, nvidia-uvm and
# nvidia-uvm-tools. It does NOT grant the /dev/nvidia-caps nodes, so naming them
# would not protect anything — it would hand out the MIG-configuration
# capability the toolkit gates behind NVIDIA_MIG_CONFIG_DEVICES. nvidia-modeset
# IS injected once NVIDIA_DRIVER_CAPABILITIES asks for graphics or display, and
# is exactly the kind of node a cgroup rebuild drops, so it stays.
_NVIDIA_DEV_GLOBS = (
    "/dev/nvidia[0-9]*",
    "/dev/nvidiactl",
    "/dev/nvidia-modeset",
    "/dev/nvidia-uvm",
    "/dev/nvidia-uvm-tools",
)


def _nvidia_device_flags() -> List[str]:
    """``--device`` for every NVIDIA node present on the host.

    ``--gpus=all`` records only a *DeviceRequest*; the nvidia-container-runtime
    prestart hook injects the nodes and patches the device cgroup afterwards, so
    the OCI spec never names them. Anything that makes runc re-apply the cgroup
    (a ``systemctl daemon-reload`` under cgroup v2 + the systemd driver) rebuilds
    the allowlist from that spec and drops the hook's patch: the container keeps
    running but can no longer open a graphics device, and only the next process
    to need one finds out. Naming the nodes puts them where the rebuild looks.

    These are additive. ``--gpus`` still has to be passed — the driver libraries
    come from the hook, and a container given the nodes without it fails at
    ``libcuda.so.1: cannot open shared object file``.
    """
    return [
        f"--device={node}"
        for pattern in _NVIDIA_DEV_GLOBS
        for node in sorted(glob.glob(pattern))
        # Character devices only, matching the `[ -c ]` the deployment guide
        # documents. Anything else matching the glob makes `docker run` hard-fail
        # with "not a device node".
        if stat.S_ISCHR(os.stat(node).st_mode)
    ]


_RUNTIME_PREFERENCE = ("docker", "podman", "apptainer", "singularity")


def _passthrough_env(
    token: Optional[str],
    server_url: Optional[str],
    container_name: Optional[str] = None,
    census: bool = False,
) -> dict:
    """The variables the container needs, keyed by name.

    Built from the resolved option values, not from ``os.environ`` — ``--token``
    only reaches the environment later, in ``_subprocess_env``.
    """
    resolved = [
        ("HYPHA_TOKEN", token),
        ("BIOENGINE_SERVER_URL", server_url),
    ]
    if census:
        # The container name is what an operator recognises in a co-tenancy
        # warning; without it the worker falls back to its own hostname, which
        # is the container id.
        resolved += [
            ("BIOENGINE_HOST_CENSUS_DIR", CONTAINER_CENSUS_DIR),
            ("BIOENGINE_WORKER_ID", container_name),
        ]
    return {name: value for name, value in resolved if value}


def _detect_runtime() -> Optional[str]:
    for runtime in _RUNTIME_PREFERENCE:
        if shutil.which(runtime):
            return runtime
    return None


def _has_gpu() -> bool:
    """Whether to pass a GPU flag by default.

    Passing ``--gpus=all`` on a host without the NVIDIA container toolkit makes
    the runtime refuse to start, so it cannot simply be on by default.
    """
    return shutil.which("nvidia-smi") is not None


def build_command(
    runtime: str,
    image: str,
    worker_args: Tuple[str, ...],
    workspace_dir: Path,
    container_name: str,
    shm_size: str,
    memory: Optional[str],
    gpus: bool,
    detach: bool,
    tty: bool,
    token: Optional[str],
    server_url: Optional[str],
    census_dir: Optional[Path] = None,
    restart: bool = False,
) -> List[str]:
    """Build the container invocation. Secrets travel in the environment, never argv."""
    entrypoint = ["python", "-m", "bioengine.worker", *worker_args]

    if runtime == "native":
        return entrypoint

    if runtime in _SIF_RUNTIMES:
        command = [runtime, "exec"]
        if gpus:
            command += _GPU_FLAGS[runtime]
        command += ["--bind", f"{workspace_dir}:{CONTAINER_WORKSPACE_DIR}"]
        if census_dir:
            command += ["--bind", f"{census_dir}:{CONTAINER_CENSUS_DIR}"]
        return command + [f"docker://{image}", *entrypoint]

    # ``--memory`` is not forwarded on the SIF path above: that command is a bare
    # ``exec``. Apptainer is NOT short of a flag — ``apptainer exec --memory`` exists
    # (1.5.5: one of exec's 66 options, beside ``--memory-reservation`` and
    # ``--apply-cgroups``), so the TOML file is one route of several, not the only one.
    # What it is short of is somewhere to apply the limit: per apptainer's cgroups guide
    # (apptainer.org/docs/user/main/cgroups.html) a non-root user needs cgroups v2 with
    # systemd delegation, and on cgroups v1 only root can use these flags at all. The
    # launcher cannot know that about a compute node, so the handler refuses the flag
    # instead of forwarding one that may go unenforced.

    command = [runtime, "run"]
    if restart:
        # Docker refuses the policy together with --rm.
        command += ["--restart", RESTART_POLICY]
        command += ["--label", f"{RESTART_LABEL}={RESTART_POLICY}"]
        # The worker waits so long after a failed start, see bioengine.worker.__main__.
        command += ["-e", f"BIOENGINE_RESTART_PAUSE={RESTART_PAUSE_SECONDS}"]
        if runtime == "docker":
            # Rotates. Docker's default keeps every line of every start.
            command += ["--log-driver", "local"]
    else:
        command += ["--rm"]
    command += ["--detach"] if detach else ["-it" if tty else "-i"]
    command += ["--name", container_name]
    command += ["--user", f"{os.getuid()}:{os.getgid()}"]
    command += ["--shm-size", shm_size]
    if memory:
        command += ["--memory", memory]
    if gpus:
        command += _GPU_FLAGS[runtime]
        if runtime == "docker":
            command += _nvidia_device_flags()
    command += ["-v", f"{workspace_dir}:{CONTAINER_WORKSPACE_DIR}"]
    if census_dir:
        command += ["-v", f"{census_dir}:{CONTAINER_CENSUS_DIR}"]
    for name in _passthrough_env(
        token, server_url, container_name, census=bool(census_dir)
    ):
        command += ["-e", name]
    return command + [image, *entrypoint]


_SECRET_OPTION_HINTS = ("token", "password", "secret")


def _is_secret_option(arg: str) -> bool:
    return arg.startswith("-") and any(
        hint in arg.lower() for hint in _SECRET_OPTION_HINTS
    )


def redact_secrets(command: List[str]) -> List[str]:
    """Mask credential-bearing option values so the command can be printed."""
    redacted = []
    mask_next = False
    for arg in command:
        if mask_next:
            redacted.append("<redacted>")
            mask_next = False
            continue
        name, separator, _ = arg.partition("=")
        if separator and _is_secret_option(name):
            redacted.append(f"{name}=<redacted>")
            continue
        if _is_secret_option(arg):
            mask_next = True
        redacted.append(arg)
    return redacted


def _container_exists(
    runtime: str, container_name: str, if_unknown: bool = False
) -> bool:
    """Whether the runtime has this container, ``if_unknown`` if it cannot be asked."""
    result = subprocess.run(
        [runtime, "ps", "--all", "--quiet", "--filter", f"name=^{container_name}$"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return if_unknown
    return bool(result.stdout.strip())


def _is_kept_after_its_end(runtime: str, container_name: str) -> bool:
    """Whether the container was started with ``worker start --restart``."""
    label = f'{{{{index .Config.Labels "{RESTART_LABEL}"}}}}'
    result = subprocess.run(
        [runtime, "inspect", "--format", label, container_name],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() == RESTART_POLICY


def _subprocess_env(
    runtime: str,
    token: Optional[str],
    server_url: Optional[str],
    container_name: Optional[str] = None,
    census: bool = False,
) -> dict:
    passthrough = _passthrough_env(token, server_url, container_name, census)
    env = dict(os.environ)
    env.update(passthrough)
    if runtime in _SIF_RUNTIMES:
        # These only forward host variables they are told about explicitly, and
        # each honours its own prefix.
        prefix = _SIF_ENV_PREFIX[runtime]
        env.update({f"{prefix}{name}": value for name, value in passthrough.items()})
    return env


def _resolve_runtime(runtime: str, require_available: bool = True) -> str:
    """Resolve 'auto'. ``require_available`` is off for --dry-run, whose whole
    point is producing a command to run somewhere else."""
    if runtime != "auto":
        if require_available and runtime != "native" and not shutil.which(runtime):
            error_exit(
                f"Container runtime '{runtime}' is not on PATH.",
                "Install it, or pass --runtime native to run the worker in this environment.",
            )
        return runtime

    detected = _detect_runtime()
    if not detected:
        if not require_available:
            return _RUNTIME_PREFERENCE[0]
        error_exit(
            f"No container runtime found (looked for {', '.join(_RUNTIME_PREFERENCE)}).",
            "Install one, or pass --runtime native to run the worker in this environment.",
        )
    return detected


def _create_option_dir(path: Path, option: str) -> None:
    """Create a directory named by a CLI option, reporting which one on failure."""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        error_exit(
            f"{option} {path} could not be created: "
            f"{exc.strerror or exc.__class__.__name__}.",
            "Point it at a path this user can create, or create it beforehand.",
        )


@click.group("worker")
def worker_group():
    """Start, stop and follow a BioEngine worker container."""


@worker_group.command(
    "start",
    context_settings={"ignore_unknown_options": True},
)
@click.argument("worker_args", nargs=-1, type=click.UNPROCESSED)
@click.option(
    "--runtime",
    type=click.Choice(["auto", *_RUNTIME_PREFERENCE, "native"]),
    default="auto",
    help=f"Container runtime. 'auto' picks the first of {', '.join(_RUNTIME_PREFERENCE)} "
    "on PATH. 'native' runs the worker in this environment instead (requires the "
    "'worker' extra).",
)
@click.option(
    "--image",
    default=None,
    metavar="IMAGE",
    help=f"Worker image (default: {DEFAULT_IMAGE_REPO}:<installed bioengine version>).",
)
@click.option(
    "--workspace-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=DEFAULT_WORKSPACE_DIR,
    show_default=True,
    help="Host directory mounted as the worker workspace.",
)
@click.option(
    "--census-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=DEFAULT_CENSUS_DIR,
    show_default=True,
    help="Host directory where workers advertise their configured resources so "
    "each can warn when this host has been promised more memory or the same GPU "
    "twice. Shared by every worker on the host; pass --no-census to opt out.",
)
@click.option(
    "--census/--no-census",
    default=True,
    show_default=True,
    help="Join the host resource census. Advisory only — it adds startup "
    "warnings and a worker-status field, and changes nothing about scheduling.",
)
@click.option(
    "--name",
    "container_name",
    default=DEFAULT_CONTAINER_NAME,
    show_default=True,
    help="Container name, used by 'bioengine worker stop' and 'logs'.",
)
@click.option(
    "--shm-size",
    default=DEFAULT_SHM_SIZE,
    show_default=True,
    help="Shared memory size.",
)
@click.option(
    "--memory",
    default=AUTO_MEMORY,
    show_default=True,
    metavar="LIMIT",
    help="Container memory limit, passed to the runtime as --memory. 'auto' is "
    f"{DEFAULT_MEMORY_FRACTION:.0%} of this host's total memory; give a size "
    "(e.g. 32g) to set it yourself, or 'none' for no limit. It exists because "
    "Ray sizes its own memory monitor from the cgroup limit when there is one "
    "and from the host's total when there is not — so an unlimited worker only "
    "starts shedding its own tasks once the whole machine is nearly gone, by "
    "which point the kernel's OOM killer has usually acted, and it kills Ray's "
    "workers first. Keep the limit above --head-memory-in-gb, which is a Ray "
    "scheduling reservation rather than a cap. Docker and podman only.",
)
@click.option(
    "--gpus/--no-gpus",
    default=None,
    help="Request GPUs. Defaults to on when nvidia-smi is present.",
)
@click.option(
    "--detach", "-d", is_flag=True, help="Run the container in the background."
)
@click.option(
    "--restart",
    is_flag=True,
    help="Start the worker again whenever it ends with an error. 'bioengine worker "
    "stop' ends it for good. The container is kept, so 'bioengine worker logs' also "
    "shows why it ended. Needs --detach. Docker and podman only.",
)
@click.option(
    "--token",
    envvar=["HYPHA_TOKEN", "BIOENGINE_TOKEN"],
    default=None,
    metavar="TOKEN",
    help="Hypha auth token (or HYPHA_TOKEN env var). Passed via the environment, not the command line.",
)
@click.option("--server-url", envvar="BIOENGINE_SERVER_URL", default=None, hidden=True)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Print the command instead of running it. Credential values are masked.",
)
def worker_start(
    worker_args,
    runtime,
    image,
    workspace_dir,
    census_dir,
    census,
    container_name,
    shm_size,
    memory,
    gpus,
    detach,
    restart,
    token,
    server_url,
    dry_run,
):
    """
    Start a BioEngine worker.

    Everything after ``--`` is forwarded verbatim to ``python -m bioengine.worker``
    inside the container, so every worker option is available without this command
    knowing about it. Run ``bioengine worker start -- --help`` to see them.

    \b
    Examples:
      bioengine worker start -- --mode single-machine --head-num-cpus 4
      bioengine worker start -d --no-gpus -- --mode single-machine --head-num-cpus 2
      bioengine worker start --dry-run -- --mode single-machine
    """
    runtime = _resolve_runtime(runtime, require_available=not dry_run)

    if restart and runtime not in ("docker", "podman"):
        error_exit(
            f"--restart is not supported with runtime '{runtime}'.",
            "Only docker and podman can start a container again. Let a service "
            "manager such as systemd restart this command instead.",
        )
    if restart and not detach:
        error_exit(
            "--restart needs --detach.",
            "A worker in the foreground ends together with the terminal.",
        )

    # Refuse rather than drop it: a memory limit that is silently ignored is
    # the exact failure this option exists to prevent, and the operator would
    # believe the worker was capped when it was not.
    #
    # Only an EXPLICIT limit is refused. The default must stay silent here, or
    # every apptainer and native run would fail on an option its operator never
    # typed.
    requested = (memory or "").strip().lower()
    cannot_apply_a_limit = runtime in (*_SIF_RUNTIMES, "native")
    if cannot_apply_a_limit and requested not in (AUTO_MEMORY, *_MEMORY_DISABLED):
        error_exit(
            f"--memory is not supported with runtime '{runtime}'.",
            "Docker and podman apply it as a cgroup limit. BioEngine does not "
            "pass one to apptainer or singularity — the command it builds is a "
            "bare 'exec' — and 'native' has no container to limit. Apptainer "
            "itself does accept --memory, but applies it only as root on "
            "cgroups v1, or as a normal user on cgroups v2 with systemd "
            "delegation. Drop --memory, or cap the worker from outside "
            "(systemd MemoryMax=, or a cgroup you place it in).",
        )

    memory_limit = None if cannot_apply_a_limit else resolve_memory(memory)

    if gpus is None:
        gpus = _has_gpu()

    # Pinned to the installed version so the CLI and the worker it starts cannot
    # silently diverge.
    image = image or f"{DEFAULT_IMAGE_REPO}:{__version__}"

    workspace_dir = workspace_dir.expanduser()
    if runtime != "native" and not dry_run:
        _create_option_dir(workspace_dir, "--workspace-dir")

    # Native runs read the host directly, so the census has nothing to bind.
    census_dir = census_dir.expanduser() if census and runtime != "native" else None
    if census_dir and not dry_run:
        _create_option_dir(census_dir, "--census-dir")

    command = build_command(
        runtime=runtime,
        image=image,
        worker_args=worker_args,
        workspace_dir=workspace_dir,
        container_name=container_name,
        shm_size=shm_size,
        memory=memory_limit,
        gpus=gpus,
        detach=detach,
        tty=sys.stdin.isatty(),
        token=token,
        server_url=server_url,
        census_dir=census_dir,
        restart=restart,
    )

    if dry_run:
        click.echo(" ".join(redact_secrets(command)))
        return

    if runtime in ("docker", "podman") and _container_exists(runtime, container_name):
        error_exit(
            f"A container named '{container_name}' already exists.",
            f"Stop it with 'bioengine worker stop --name {container_name}', "
            f"or start this one under a different --name.",
        )

    env = _subprocess_env(
        runtime, token, server_url, container_name, census=bool(census_dir)
    )
    try:
        raise SystemExit(subprocess.call(command, env=env))
    except FileNotFoundError:
        error_exit(f"Failed to execute '{command[0]}': not found on PATH.")


@worker_group.command("stop")
@click.option(
    "--runtime",
    type=click.Choice(["auto", "docker", "podman"]),
    default="auto",
    help="Container runtime. 'auto' picks the first of docker, podman on PATH.",
)
@click.option(
    "--name",
    "container_name",
    default=DEFAULT_CONTAINER_NAME,
    show_default=True,
    help="Container name.",
)
def worker_stop(runtime, container_name):
    """Stop a running BioEngine worker container."""
    runtime = _resolve_runtime(runtime)
    if runtime not in ("docker", "podman"):
        error_exit(
            f"'{runtime}' has no named containers to stop.",
            "Stop the worker process directly.",
        )
    kept = _is_kept_after_its_end(runtime, container_name)
    code = subprocess.call([runtime, "stop", container_name])
    if kept and code == 0:
        code = subprocess.call(
            [runtime, "rm", container_name], stdout=subprocess.DEVNULL
        )
    raise SystemExit(code)


@worker_group.command("logs")
@click.option(
    "--runtime",
    type=click.Choice(["auto", "docker", "podman"]),
    default="auto",
    help="Container runtime. 'auto' picks the first of docker, podman on PATH.",
)
@click.option(
    "--name",
    "container_name",
    default=DEFAULT_CONTAINER_NAME,
    show_default=True,
    help="Container name.",
)
@click.option("--follow", "-f", is_flag=True, help="Follow log output.")
@click.option("--tail", default=None, metavar="N", help="Show only the last N lines.")
def worker_logs(runtime, container_name, follow, tail):
    """Show the logs of a BioEngine worker container."""
    runtime = _resolve_runtime(runtime)
    if runtime not in ("docker", "podman"):
        error_exit(
            f"'{runtime}' has no named containers to read logs from.",
            "Read the worker's own log file under the workspace directory instead.",
        )
    # If the runtime cannot be asked, its own error is shown by the command below.
    if not _container_exists(runtime, container_name, if_unknown=True):
        error_exit(
            f"There is no container named '{container_name}'.",
            "A worker started without --restart is removed when it ends. Its own log "
            "files stay in the 'logs' folder of its --workspace-dir "
            f"(default: {DEFAULT_WORKSPACE_DIR / 'logs'}).",
        )
    command = [runtime, "logs"]
    if follow:
        command.append("-f")
    if tail:
        command += ["--tail", str(tail)]
    raise SystemExit(subprocess.call(command + [container_name]))
