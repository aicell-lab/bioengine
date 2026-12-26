"""What the job script of a SLURM worker tells the container and Ray about the job.

The scripts are run here, with stand-ins for ``nvidia-smi`` and ``apptainer``.
"""

import json
import os
import subprocess
import uuid
from types import SimpleNamespace

import pytest

from bioengine.cluster.slurm_workers import SlurmWorkers

SAYS_NOTHING = "VRAM-based packing will be unavailable"
# No number of a real job: the script makes and removes a folder in /tmp by this name.
JOB = f"test-{uuid.uuid4().hex}"


def _run(tmp_path, *, memory="81920", num_gpus=1):
    """Run the job script. Returns what it prints, Ray's resources and the job number."""
    workers = SlurmWorkers(
        ray_cluster=SimpleNamespace(address="10.0.0.1:6379"),
        worker_workspace_dir=str(tmp_path),
        image="worker.sif",
    )
    script = workers._create_sbatch_script(
        num_gpus=num_gpus,
        num_cpus=4,
        mem_in_gb_per_cpu=8,
        time_limit="1:00:00",
        further_slurm_args=[],
    )
    tools = tmp_path / "tools"
    tools.mkdir()
    # Like the real one, apptainer expands what it gets for a variable itself, with
    # nothing of the job in its environment.
    seen = tmp_path / "seen.json"
    stand_ins = {
        "nvidia-smi": f"""#!/bin/bash
case "$*" in
  *memory.total*) echo "{memory}" ;;
  *) echo "GPU 0: a GPU" ;;
esac
""",
        "apptainer": f"""#!/usr/bin/env python3
import json, os, sys
os.environ.pop("SLURM_JOB_ID", None)
given = [a.split("=", 2)[2] for a in sys.argv if a.startswith("--env=SLURM_JOB_ID=")]
job = os.path.expandvars(given[0])
job = "" if job.startswith("$") else job
resources = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--resources=")]
json.dump({{"job": job, "resources": json.loads(resources[0])}}, open("{seen}", "w"))
""",
    }
    for name, text in stand_ins.items():
        (tools / name).write_text(text)
        (tools / name).chmod(0o755)
    run = subprocess.run(
        ["bash", str(script)],
        env={
            "PATH": f"{tools}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "SLURM_JOB_ID": JOB,
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    os.unlink(script)
    assert seen.exists(), run.stdout + run.stderr
    return run.stdout, json.loads(seen.read_text())


def test_a_gpu_says_its_memory(tmp_path):
    output, seen = _run(tmp_path)
    assert seen["resources"] == {f"slurm_job_id:{JOB}": 1, "VRAM_MB": 81920}
    assert SAYS_NOTHING not in output


@pytest.mark.parametrize("memory", ["", "[N/A]"])
def test_a_memory_that_cannot_be_read_is_not_said(tmp_path, memory):
    output, seen = _run(tmp_path, memory=memory)
    assert seen["resources"] == {f"slurm_job_id:{JOB}": 1}
    assert SAYS_NOTHING in output


def test_several_gpus_say_no_sum(tmp_path):
    _, seen = _run(tmp_path, num_gpus=2)
    assert seen["resources"] == {f"slurm_job_id:{JOB}": 1}


def test_the_container_knows_the_number_of_its_job(tmp_path):
    _, seen = _run(tmp_path)
    assert seen["job"] == JOB
