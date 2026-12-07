"""Two SLURM workers under one unix account must not share a job set.

A worker attributes its SLURM jobs by job NAME in three places — the
``--job-name`` directive in the generated batch script, the ``_get_jobs``
filter, and the ``squeue -n`` query. While that name was a single shared
constant, two workers started by the same unix account were one pool: each
counted the other's jobs toward its own ``max_workers``, so scale-up stopped
provisioning, and the scale-down path would cancel a job it believed was its
own. That is the running autoscaler rather than a shutdown path, so it fires in
ordinary operation.

WHAT THIS FILE DOES AND DOES NOT COVER, stated because the difference matters.
It covers the attribution LOGIC: that two workers derive different names, that
a worker's own job is still recognised, that a foreign job of the old shared
name is not, and that the launcher script derives the same name the module
does. It does NOT cover "two real workers on a real queue keep disjoint job
sets" — that needs two workers that actually submitted jobs to one SLURM
account, which no unit test can stand in for. A canned ``squeue`` output
demonstrates that the filter filters; it is not evidence about two live
workers.

The pair of assertions in ``test_a_foreign_job_is_not_adopted`` is the point:
making the name unique while leaving attribution matching the old name would be
worse than the bug, because a worker would then own none of its own jobs. So the
own-job and foreign-job cases are asserted together, and both buckets are
non-empty.
"""

import asyncio
import hashlib
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from bioengine.cluster.slurm_workers import SlurmWorkers

LAUNCHER = Path(__file__).resolve().parents[1] / "scripts" / "start_hpc_worker.sh"

#: The name every worker used before job sets were separated. A foreign job
#: carrying it is the exact thing that used to be adopted.
LEGACY_SHARED_NAME = "ray_worker"


class _RayCluster:
    """The only attribute the batch-script builder reads off the cluster."""

    address = "ray://head.example:10001"


def _workers(workspace_dir) -> SlurmWorkers:
    return SlurmWorkers(
        ray_cluster=_RayCluster(),
        worker_workspace_dir=str(workspace_dir),
        image="ghcr.io/aicell-lab/bioengine-worker:test",
    )


def test_two_workers_with_different_workspaces_get_different_job_names(tmp_path):
    a = _workers(tmp_path / "lane-a")
    b = _workers(tmp_path / "lane-b")
    (tmp_path / "lane-a").mkdir()
    (tmp_path / "lane-b").mkdir()
    assert a.job_name != b.job_name, (
        "both workers claim the same SLURM job name, so each will count and can "
        f"cancel the other's jobs (both are {a.job_name!r})"
    )


def test_the_name_is_stable_across_restarts(tmp_path):
    # A random suffix would separate the two workers and then orphan every job
    # the worker had already submitted the moment it restarted.
    first = _workers(tmp_path).job_name
    second = _workers(tmp_path).job_name
    assert first == second


def test_the_same_workspace_deliberately_yields_the_same_name(tmp_path):
    # Not a gap: two workers on one workspace dir also share the Ray cluster lock
    # kept there and cannot both run, so there are no two job sets to separate.
    assert _workers(tmp_path).job_name == _workers(tmp_path).job_name


def test_the_submitted_job_carries_the_name_attribution_uses(tmp_path):
    # If the batch script submitted one name while the filter looked for another,
    # the worker would own nothing it had submitted.
    workers = _workers(tmp_path)
    path = workers._create_sbatch_script(
        num_gpus=1,
        num_cpus=4,
        mem_in_gb_per_cpu=8,
        time_limit="1:00:00",
        further_slurm_args=[],
    )
    script = Path(path).read_text(encoding="utf-8")
    assert f"--job-name={workers.job_name}" in script


def _canned_squeue(stdout: str, monkeypatch):
    """Make ``_get_jobs`` read ``stdout`` instead of running squeue."""

    class _Proc:
        returncode = 0

        async def communicate(self):
            return stdout.encode(), b""

    async def _exec(*_args, **_kwargs):
        return _Proc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _exec)


def test_a_foreign_job_is_not_adopted(tmp_path, monkeypatch):
    """Own job IN, foreign job OUT — asserted together, both buckets non-empty."""
    workers = _workers(tmp_path)
    other = _workers(tmp_path / "another-lane")
    (tmp_path / "another-lane").mkdir()
    # _get_jobs reads os.environ["USER"] to build the squeue argv, and that read
    # happens before the patched call, so an unset USER would KeyError here.
    monkeypatch.setenv("USER", "testuser")

    # One queue holding three jobs: this worker's, another worker's, and a job
    # still carrying the legacy shared name that nothing should now adopt.
    _canned_squeue(
        "JOBID NAME STATE TIME TIME_LIMIT\n"
        f"111 {workers.job_name} RUNNING 5:00 1:00:00\n"
        f"222 {other.job_name} RUNNING 5:00 1:00:00\n"
        f"333 {LEGACY_SHARED_NAME} RUNNING 5:00 1:00:00\n",
        monkeypatch,
    )

    jobs = asyncio.run(workers._get_jobs())

    assert "111" in jobs, "the worker does not recognise its OWN job"
    assert "222" not in jobs, "the worker adopted another worker's job"
    assert "333" not in jobs, (
        "the worker adopted a job carrying the legacy shared name; a worker that "
        "renames its jobs but still answers to the old name has not been separated"
    )
    assert len(jobs) == 1


@pytest.mark.skipif(
    shutil.which("sha256sum") is None,
    reason="sha256sum is needed to run the launcher's own expression",
)
def test_the_launcher_derives_the_same_name_as_the_module(tmp_path):
    """Run the launcher's OWN expression, not a copy of it.

    The name is the single fact the module and the launcher share. A test that
    reimplemented the shell side would pass while the two drifted apart, so the
    expression is extracted from the script and executed.

    The two sides canonicalise in different languages — ``os.path.realpath`` in
    the module, ``realpath`` in the launcher — so the shell is fed a path that
    is already canonical, exactly as the launcher feeds it (see the ordering
    assertion below). Hashing a raw path on one side and a resolved one on the
    other is precisely the drift this test exists to catch.
    """
    text = LAUNCHER.read_text(encoding="utf-8")
    lines = text.splitlines()

    # The launcher must resolve the path BEFORE it hashes it, or the two sides
    # hash different strings for the same directory whenever it is reached
    # through a symlink or with a trailing slash.
    resolve_at = [
        i
        for i, line in enumerate(lines)
        if re.search(r"WORKER_WORKSPACE_DIR=\$\(realpath", line)
    ]
    assert resolve_at, "the launcher no longer resolves the worker workspace dir"

    # The expression may itself contain double quotes, so match to the end of
    # the assignment rather than to the next quote.
    derive_at = [
        (i, m)
        for i, line in enumerate(lines)
        if (
            m := re.search(
                r'WORKER_JOB_NAME="(ray_worker_\$\(.*sha256sum.*\))"\s*$', line
            )
        )
    ]
    assert derive_at, (
        "the launcher no longer derives the job name with sha256sum; if the "
        "derivation moved, update this test deliberately rather than deleting it"
    )
    assert derive_at[0][0] > resolve_at[0], (
        "the launcher hashes the worker workspace dir before resolving it, so "
        "the name it cancels by can differ from the name the worker submits"
    )
    expression = derive_at[0][1].group(1)

    workspace = os.path.realpath(str(tmp_path))
    snippet = (
        f"WORKER_WORKSPACE_DIR={shlex.quote(workspace)}\n"
        f'printf "%s" "{expression}"\n'
    )
    result = subprocess.run(
        ["bash", "-c", snippet], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr

    expected = SlurmWorkers._derive_job_name(workspace)
    assert result.stdout == expected, (
        f"the launcher would cancel jobs named {result.stdout!r} while the worker "
        f"submits and owns {expected!r}"
    )

    # CONTROL: the comparison above must be capable of failing. A different
    # workspace must produce a different name through the very same shell path.
    other_snippet = (
        f"WORKER_WORKSPACE_DIR={shlex.quote(workspace + '-other')}\n"
        f'printf "%s" "{expression}"\n'
    )
    other = subprocess.run(
        ["bash", "-c", other_snippet], capture_output=True, text=True, timeout=60
    )
    assert other.returncode == 0, other.stderr
    assert other.stdout != result.stdout, (
        "the shell derivation returns the same name for different workspaces, so "
        "the equality asserted above says nothing"
    )


def test_the_same_directory_reached_two_ways_yields_one_name(tmp_path):
    # Why the module resolves the path, and why the launcher must resolve before
    # it hashes: a worker restarted with a trailing slash, or reached through a
    # symlink, would otherwise disown every job it had already submitted.
    real = tmp_path / "workspace"
    real.mkdir()
    link = tmp_path / "via-symlink"
    link.symlink_to(real)

    canonical = _workers(real).job_name
    assert _workers(str(real) + "/").job_name == canonical
    assert _workers(link).job_name == canonical


def test_the_derivation_is_a_short_sha256_of_the_canonical_path(tmp_path):
    # Pins the contract the launcher's sha256sum|cut must match, so a change to
    # either side has to change this line too.
    expected_digest = hashlib.sha256(
        os.path.realpath(str(tmp_path)).encode()
    ).hexdigest()[:8]
    assert SlurmWorkers._derive_job_name(tmp_path) == f"ray_worker_{expected_digest}"
