"""A queued SLURM worker job carries SLURM's estimated start.

Observed: an owner saw "0 GPUs, 1 job pending" on a worker whose GPU job SLURM
did not expect to start for two days, and could not tell that from a broken
worker. squeue's %S is that estimate for a pending job; it was parsed and then
dropped for queued jobs.
"""

import asyncio
import os
import textwrap
import time

import pytest

from bioengine.cluster.slurm_workers import SlurmWorkers


class _RayCluster:
    address = "ray://head.example:10001"


def _stub_squeue(bin_dir, lines):
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "squeue"
    script.write_text(
        textwrap.dedent(
            f"""\
            #!/usr/bin/env python3
            for line in {lines!r}:
                print(line)
            """
        )
    )
    script.chmod(0o755)


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.setenv("USER", "someone")
    return SlurmWorkers(
        ray_cluster=_RayCluster(),
        worker_workspace_dir=str(tmp_path / "ws"),
        image="ghcr.io/aicell-lab/bioengine-worker:test",
    )


def _status(worker, tmp_path, monkeypatch, lines):
    bin_dir = tmp_path / "bin"
    _stub_squeue(bin_dir, lines)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return asyncio.run(worker.get_job_status())


def _fmt(epoch):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(epoch))


def test_a_pending_job_reports_slurm_s_estimated_start(worker, tmp_path, monkeypatch):
    now = time.time()
    submit, start = _fmt(now - 600), _fmt(now + 2 * 86400)
    status = _status(
        worker,
        tmp_path,
        monkeypatch,
        [f"101|PENDING|{submit}|{start}|1:00:00|0:00|(Priority)|"],
    )
    (job,) = status["queued"]
    assert job["estimated_start_time"] == pytest.approx(
        time.mktime(time.strptime(start, "%Y-%m-%dT%H:%M:%S"))
    )
    # Two days ahead, within the second the test took to run.
    assert 2 * 86400 - 5 <= job["estimated_start_in_seconds"] <= 2 * 86400
    assert job["reason"] == "(Priority)"


def test_no_estimate_is_none_rather_than_a_guess(worker, tmp_path, monkeypatch):
    status = _status(
        worker,
        tmp_path,
        monkeypatch,
        [f"102|PENDING|{_fmt(time.time())}|N/A|1:00:00|0:00|(Priority)|"],
    )
    (job,) = status["queued"]
    assert job["estimated_start_time"] is None
    assert job["estimated_start_in_seconds"] is None


def test_an_estimate_in_the_past_counts_down_to_zero_not_below(
    worker, tmp_path, monkeypatch
):
    past = _fmt(time.time() - 120)
    status = _status(
        worker,
        tmp_path,
        monkeypatch,
        [f"103|PENDING|{past}|{past}|1:00:00|0:00|(Resources)|"],
    )
    assert status["queued"][0]["estimated_start_in_seconds"] == 0


def test_running_jobs_are_unchanged(worker, tmp_path, monkeypatch):
    now = time.time()
    status = _status(
        worker,
        tmp_path,
        monkeypatch,
        [f"104|RUNNING|{_fmt(now - 900)}|{_fmt(now - 600)}|1:00:00|10:00|None|node01"],
    )
    (job,) = status["running"]
    assert "estimated_start_time" not in job
    assert job["node"] == "node01" and job["remaining_seconds"] == 3000
