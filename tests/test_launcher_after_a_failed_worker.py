"""What the SLURM launcher does when the worker ends with an error.

A worker whose own Ray is gone exits with code 1. The launcher then has to cancel the
worker's jobs, or they hold GPUs that nobody uses, and has to end with an error itself,
so that the job of this worker ends and a queued successor can start.

The whole script runs here. Only the container runtime and SLURM are stand-ins, and it
does not check that the directories of a SLURM installation exist.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[1] / "scripts" / "start_hpc_worker.sh"
JOB_NAME = "ray_worker-abc"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is required")


def _command(directory: Path, name: str, body: str) -> None:
    path = directory / name
    path.write_text(f"#!/bin/bash\n{body}\n")
    path.chmod(0o755)


@pytest.mark.parametrize("code", [1, 0])
def test_the_jobs_are_cancelled_and_the_exit_code_is_kept(tmp_path, code):
    commands, workspace = tmp_path / "bin", tmp_path / "workspace"
    commands.mkdir()
    workspace.mkdir()
    (workspace / ".bioengine_slurm_job_name").write_text(f"{JOB_NAME}\n")
    image = tmp_path / "worker.sif"
    image.touch()
    token = tmp_path / "token"
    token.write_text("not-a-token")
    calls = tmp_path / "calls"

    script, exists = LAUNCHER.read_text(), 'if [[ ! -e "$1" ]]; then'
    assert script.count(exists) == 1
    # Laid out like a checkout, so that it reads the version there and not from GitHub.
    (tmp_path / "scripts").mkdir()
    launcher = tmp_path / "scripts" / LAUNCHER.name
    shutil.copy(LAUNCHER.parents[1] / "pyproject.toml", tmp_path)
    launcher.write_text(script.replace(exists, "if false; then"))

    # `python -m bioengine.worker` is the worker, everything else succeeds.
    _command(
        commands,
        "apptainer",
        f'echo "apptainer $*" >> {calls}\n'
        f'[[ "$*" == *"-m bioengine.worker"* ]] && exit {code}\nexit 0',
    )
    _command(
        commands, "squeue", f'[[ "$*" == *"-n {JOB_NAME}"* ]] && printf "41\\n42\\n"'
    )
    _command(commands, "scancel", f'echo "scancel $*" >> {calls}')
    for name in ("sinfo", "sbatch"):
        _command(commands, name, "exit 0")

    run = subprocess.run(
        [
            "bash",
            str(launcher),
            *("--mode", "slurm"),
            *("--image", str(image)),
            *("--workspace-dir", str(workspace)),
            *("--worker-workspace-dir", str(workspace)),
            *("--token-file", str(token)),
        ],
        cwd=tmp_path,
        env={
            "PATH": f"{commands}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "USER": "someone",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )

    log = calls.read_text().splitlines()
    worker = [i for i, c in enumerate(log) if "-m bioengine.worker" in c]
    cancelled = [i for i, c in enumerate(log) if c.startswith("scancel")]
    assert len(worker) == 1, run.stdout + run.stderr
    assert [log[i] for i in cancelled] == ["scancel 41", "scancel 42"]
    assert min(cancelled) > worker[0]
    assert run.returncode == code, run.stdout + run.stderr
