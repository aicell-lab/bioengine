"""Two SLURM workers under one unix account must not share a job set.

``SlurmWorkers`` identifies its GPU worker jobs by the SLURM job NAME and
nothing else: ``_get_jobs`` pulls the account's whole queue and keeps the rows
whose name matches, and the per-job view asks ``squeue -n <name>`` directly. So
the name is the worker's identity, and while it was the constant
``"ray_worker"`` two workers on one account were the same worker as far as both
were concerned -- each counted the other's jobs toward its own ``max_workers``,
each could cancel the other's on an ordinary scale-down, and the launcher's exit
cancelled every job of that name whoever submitted it.

**What these tests are and are not.** They are the regression test: they fail
against the constant and pass against a per-worker name. They are NOT a
substitute for watching two real workers submit into one real queue -- that
needs a SLURM site and is tracked separately. What is faithful here is the
shape of the input: ``_get_jobs`` really does receive ONE queue holding both
workers' jobs, because it queries the whole account, so partitioning that queue
is the actual operation under test rather than a stand-in for it. ``squeue`` is
a stub executable on PATH, so the real subprocess path runs.
"""

import asyncio
import logging
import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

from bioengine.cluster import slurm_workers as slurm_workers_module
from bioengine.cluster.slurm_workers import SlurmWorkers

# Read the constant off the module instead of importing it by name, so that
# against a tree WITHOUT the fix these tests FAIL on their real assertions
# rather than erroring at collection. An ImportError is a test that could not
# run, which is not the same claim as a test that decided against the code --
# and clause 3 of this work asks for the latter.
JOB_NAME_FILE_DEFAULT = ".bioengine_slurm_job_name"
SLURM_JOB_NAME_FILE = getattr(
    slurm_workers_module, "SLURM_JOB_NAME_FILE", JOB_NAME_FILE_DEFAULT
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = REPO_ROOT / "scripts" / "start_hpc_worker.sh"


class _RayCluster:
    address = "ray://head.example:10001"


def _worker(workspace_dir):
    return SlurmWorkers(
        ray_cluster=_RayCluster(),
        worker_workspace_dir=str(workspace_dir),
        image="ghcr.io/aicell-lab/bioengine-worker:test",
    )


def _stub_squeue(bin_dir, rows):
    """A ``squeue`` that prints ``rows`` for ``-o``, and filters for ``-n``.

    All three call sites are covered because all three are real: ``_get_jobs``
    asks for the whole account and filters in Python, while ``_get_job_ids``
    and ``get_job_status`` push the filter into ``squeue -n``. A stub that
    ignored ``-n`` would make the latter two look like the first.

    The pipe-separated branch emits **exactly the eight fields**
    ``%i|%T|%V|%S|%l|%M|%R|%N`` asks for, because ``get_job_status`` unpacks
    into eight names and a row of any other width is discarded or raises. It
    emitted nine until the dashboard view was first exercised, which is how
    that site turned out to be untested: the row never reached the unpacking.
    """
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "squeue"
    script.write_text(
        textwrap.dedent(
            f"""\
            #!/usr/bin/env python3
            import sys
            rows = {rows!r}
            argv = sys.argv[1:]
            wanted = None
            if "-n" in argv:
                wanted = argv[argv.index("-n") + 1]
            for job_id, name, state in rows:
                if wanted is not None and name != wanted:
                    continue
                if "%i|%T" in " ".join(argv):
                    # job_id|state|submit|start|time_limit|elapsed|reason|node
                    if state == "RUNNING":
                        fields = [job_id, state, "2026-01-01T00:00:00",
                                  "2026-01-01T00:01:00", "2:00:00", "1:00",
                                  "None", "node01"]
                    else:
                        fields = [job_id, state, "2026-01-01T00:00:00", "",
                                  "2:00:00", "0:00", "Resources", ""]
                    assert len(fields) == 8, fields
                    print("|".join(fields))
                else:
                    print(f"{{job_id}} {{name}} {{state}} 1:00 2:00:00")
            """
        )
    )
    script.chmod(0o755)
    return script


@pytest.fixture
def two_workers(tmp_path, monkeypatch):
    """Two workers with their own workspace dirs, and one shared queue."""
    monkeypatch.setenv("USER", "shared-account")
    a = _worker(tmp_path / "worker-a")
    b = _worker(tmp_path / "worker-b")

    # One queue, holding both workers' jobs plus an unrelated job of the
    # account's. This is what `squeue -u $USER` returns on the real site.
    rows = [
        ("1001", a.job_name, "RUNNING"),
        ("1002", a.job_name, "PENDING"),
        ("2001", b.job_name, "RUNNING"),
        ("3001", "someone-elses-analysis", "RUNNING"),
    ]
    bin_dir = tmp_path / "bin"
    _stub_squeue(bin_dir, rows)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return a, b


# --------------------------------------------------------------------------- #
# the identity itself
# --------------------------------------------------------------------------- #


def test_the_worker_module_defines_where_the_job_name_is_recorded():
    """Asserted rather than imported, so this is RED and not an error.

    See the note by the import: on a tree without the fix the constant does
    not exist, and an import would take the whole file out at collection.
    """
    assert hasattr(slurm_workers_module, "SLURM_JOB_NAME_FILE"), (
        "the module does not define SLURM_JOB_NAME_FILE, so nothing records "
        "the per-worker job name for the launcher to read"
    )


def test_two_workers_do_not_share_a_job_name(tmp_path):
    a = _worker(tmp_path / "worker-a")
    b = _worker(tmp_path / "worker-b")
    assert a.job_name != b.job_name, (
        "both workers submit and claim jobs under the same name, so each one's "
        "job set contains the other's jobs"
    )


def test_the_name_is_stable_across_a_restart(tmp_path):
    """A restarted worker must re-adopt the jobs it left behind.

    This is why the name is a function of the workspace directory rather than a
    per-process token: a fresh random name each start would leave every
    previous run's jobs unattributed, and nothing would ever reap them.
    """
    first = _worker(tmp_path / "worker-a").job_name
    second = _worker(tmp_path / "worker-a").job_name
    assert first == second


def test_the_worker_records_its_job_name_for_the_launcher(tmp_path):
    """The launcher cannot evaluate the derivation, so it reads this file."""
    worker = _worker(tmp_path / "worker-a")
    recorded = (tmp_path / "worker-a" / SLURM_JOB_NAME_FILE).read_text().strip()
    assert recorded == worker.job_name


def test_two_workers_sharing_a_workspace_dir_still_collide(tmp_path):
    """The PRECONDITION this fix rests on, pinned so it is not a claim in prose.

    Distinctness comes from the workspace directory, so two workers given the
    SAME `--worker-workspace-dir` still get the same name and still share a job
    set. Both flags default to `~/.bioengine`, so two workers started with
    default flags on one account hit this.

    Asserted rather than fixed, deliberately: the alternatives each cost more
    than the row asks for. A per-process token would break restart re-adoption
    (see the stability test above), and refusing to start on a shared directory
    is a new failure mode for a configuration that is merely unwise -- such
    workers already fight over Ray session state, SLURM logs and the image
    cache in that directory. Enforcing it is a design question raised on the
    row rather than something to decide silently here.
    """
    shared = tmp_path / "shared-workspace"
    assert _worker(shared).job_name == _worker(shared).job_name


def test_an_unrecordable_job_name_is_an_error_not_a_warning(tmp_path, caplog):
    """A failed write orphans GPU jobs, so it must not whisper.

    The launcher reads the name from this file; if it is absent the launcher
    cancels nothing, and jobs the worker really did submit bill until their
    time limit. That is an ERROR-level event, and the message has to name the
    job name so leftovers can be cancelled by hand.
    """
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("this is a file, so mkdir of a child path must fail")

    with caplog.at_level(logging.ERROR):
        worker = _worker(blocked / "workspace")

    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors, "a workspace directory that cannot be written was not reported"
    message = " ".join(r.getMessage() for r in errors)
    assert worker.job_name in message, (
        "the error does not name the job name, so leftover jobs cannot be "
        f"cancelled by hand from it: {message}"
    )


def test_the_launcher_binds_the_worker_workspace_dir(tmp_path):
    """Otherwise the write above fails on any site that binds neither $HOME
    nor the workspace path, and the failure is invisible to the launcher."""
    source = LAUNCHER.read_text(encoding="utf-8")
    assert "add_bind $WORKER_WORKSPACE_DIR" in source, (
        "the launcher does not bind the worker workspace directory, so the "
        "worker cannot record its job name and cleanup silently cancels nothing"
    )


def test_the_submitted_script_carries_the_same_name_it_claims_by(tmp_path):
    """Distinct names and working attribution have to be the SAME fact.

    A worker that renamed its jobs while still matching the old constant would
    find none of its own -- which is why this asserts the name in the generated
    batch script is the one the worker filters on, not merely that it is not
    "ray_worker".
    """
    worker = _worker(tmp_path / "worker-a")
    path = worker._create_sbatch_script(
        num_gpus=1,
        num_cpus=4,
        mem_in_gb_per_cpu=8,
        time_limit="1:00:00",
        further_slurm_args=[],
    )
    script = Path(path).read_text(encoding="utf-8")
    assert f"--job-name={worker.job_name}" in script


# --------------------------------------------------------------------------- #
# clause 1 -- the autoscaler's view partitions one shared queue
# --------------------------------------------------------------------------- #


def test_each_worker_sees_only_its_own_jobs_in_one_shared_queue(two_workers):
    a, b = two_workers

    a_jobs = asyncio.run(a._get_jobs())
    b_jobs = asyncio.run(b._get_jobs())

    assert set(a_jobs) == {"1001", "1002"}, f"worker A saw {sorted(a_jobs)}"
    assert set(b_jobs) == {"2001"}, f"worker B saw {sorted(b_jobs)}"
    assert not set(a_jobs) & set(b_jobs), (
        "the two workers' job sets overlap, so each is counting the other's "
        "jobs toward its own max_workers and can cancel them on scale-down"
    )
    # And neither adopts an unrelated job of the same account.
    assert "3001" not in a_jobs and "3001" not in b_jobs


def test_the_per_job_view_is_scoped_to_the_asking_worker(two_workers):
    """The second attribution site: the filter pushed into ``squeue -n``.

    Covered separately because it is a different code path from ``_get_jobs``
    -- fixing one and leaving the other is a half fix that the first test
    above would not notice.
    """
    a, b = two_workers
    a_ids = set(asyncio.run(a._get_job_ids()))
    b_ids = set(asyncio.run(b._get_job_ids()))
    assert a_ids == {"1001", "1002"}, f"worker A saw {sorted(a_ids)}"
    assert b_ids == {"2001"}, f"worker B saw {sorted(b_ids)}"


def test_the_dashboard_view_is_scoped_to_the_asking_worker(two_workers):
    """The THIRD attribution site: ``get_job_status``'s own ``squeue -n``.

    Lower stakes than the other two -- it feeds the status and dashboard view
    rather than cancellation or the ``max_workers`` count, so getting it wrong
    misreports rather than destroys. It is pinned anyway because the change
    claims three sites, and an unpinned one is the site a later edit reverts
    without anything going red: mutating this call back to the shared constant
    left the rest of this file at 8 passed.

    Asserted on the RETURNED snapshot and not on the argv, so it fails if the
    name reaches ``squeue`` and the rows are then mixed up anyway.
    """
    a, b = two_workers

    a_status = asyncio.run(a.get_job_status())
    b_status = asyncio.run(b.get_job_status())

    def ids(status):
        lists = (status[key] for key in ("queued", "running", "other"))
        return {entry["job_id"] for bucket in lists for entry in bucket}

    assert ids(a_status) == {"1001", "1002"}, f"worker A saw {sorted(ids(a_status))}"
    assert ids(b_status) == {"2001"}, f"worker B saw {sorted(ids(b_status))}"
    assert not ids(a_status) & ids(b_status), (
        "the two workers' dashboard views overlap, so each renders the other's "
        "jobs as its own"
    )
    # Neither adopts the unrelated job of the same account.
    assert "3001" not in ids(a_status) and "3001" not in ids(b_status)
    # And the split itself still works, so the assertions above are not being
    # satisfied by a snapshot that is empty for an unrelated reason.
    assert [e["job_id"] for e in a_status["running"]] == ["1001"]
    assert [e["job_id"] for e in a_status["queued"]] == ["1002"]


def test_the_dashboard_view_does_not_adopt_a_job_of_the_old_shared_name(
    tmp_path, monkeypatch
):
    """The same site, reddening on ADOPTION rather than on loss.

    The test above fails under the mutation with "worker A saw []", because no
    row in that fixture carries the old constant -- it shows the view losing
    its own jobs, which is a real fault but not the one that matters. The
    damage on the real site is the other direction: every worker asking for
    ``-n ray_worker`` gets the SAME rows, so one worker renders another's jobs
    as its own. This queue therefore holds a job named by the old constant
    that belongs to NEITHER worker, and the view must not show it.
    """
    monkeypatch.setenv("USER", "shared-account")
    worker = _worker(tmp_path / "worker-a")
    rows = [
        ("1001", worker.job_name, "RUNNING"),
        # A job of this account named by the pre-change shared constant: a
        # worker from an older release, or another tool entirely.
        ("9001", "ray_worker", "RUNNING"),
    ]
    bin_dir = tmp_path / "bin"
    _stub_squeue(bin_dir, rows)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    status = asyncio.run(worker.get_job_status())
    lists = (status[key] for key in ("queued", "running", "other"))
    seen = {entry["job_id"] for bucket in lists for entry in bucket}

    assert "9001" not in seen, (
        "the dashboard view adopted job 9001, which is named by the old shared "
        f"constant and belongs to no worker here; saw {sorted(seen)}"
    )
    # Positive control in the same shape: without this, a view that returned
    # nothing at all would satisfy the assertion above while measuring nothing.
    assert seen == {"1001"}, f"saw {sorted(seen)}"


# --------------------------------------------------------------------------- #
# clause 2 -- the launcher's exit-time cleanup
# --------------------------------------------------------------------------- #


def _run_launcher_cleanup(tmp_path, workspace_dir, recorded_name, foreign_name):
    """Run the launcher's cleanup() for real, with squeue/scancel stubbed.

    The function is extracted from the script rather than reimplemented, so
    this fails if the script stops reading the recorded name. Everything
    cleanup() touches besides SLURM is neutralised: CONTAINER_CMD is `true`.

    ``foreign_name`` must be whatever ANOTHER worker of the same vintage would
    call its jobs -- i.e. a second worker's ``job_name``, not a made-up string.
    That is the whole of what makes this discriminating: a foreign job with
    some other name is one the old launcher would never have matched either,
    so hardcoding one makes this test pass against the defect it is for.
    """
    source = LAUNCHER.read_text(encoding="utf-8")
    start = source.index("cleanup() {")
    end = source.index("\n}\n", start) + len("\n}\n")
    cleanup_fn = source[start:end]

    bin_dir = tmp_path / "cleanup-bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    # One queue, as the account really has: our job 5001, and job 9001 belonging
    # to a SECOND worker on the same account. Against the shared constant both
    # names are the same string and the lookup below returns BOTH ids for the
    # one name the old launcher asks for -- which is the defect, visible.
    (bin_dir / "squeue").write_text(
        textwrap.dedent(
            f"""\
            #!/usr/bin/env python3
            import sys
            argv = sys.argv[1:]
            wanted = argv[argv.index("-n") + 1] if "-n" in argv else None
            queue = [({recorded_name!r}, "5001"), ({foreign_name!r}, "9001")]
            for name, job_id in queue:
                if name == wanted:
                    print(job_id)
            """
        )
    )
    (bin_dir / "squeue").chmod(0o755)
    (bin_dir / "scancel").write_text(
        '#!/bin/sh\necho "SCANCELLED $*" >> "$SCANCEL_LOG"\n'
    )
    (bin_dir / "scancel").chmod(0o755)

    log = tmp_path / "scancel.log"
    log.write_text("")
    script = tmp_path / "drive_cleanup.sh"
    script.write_text(
        "set -u\n"
        "CONTAINER_CMD=true\nIMAGE=unused\nMODE=slurm\nUSER=shared-account\n"
        f"WORKER_WORKSPACE_DIR={workspace_dir}\n"
        f"{cleanup_fn}\ncleanup\n"
    )
    result = subprocess.run(
        ["bash", str(script)],
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "SCANCEL_LOG": str(log),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result, log.read_text()


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_a_launcher_exit_leaves_a_foreign_workers_jobs_alone(tmp_path):
    """Two workers, one account. A's launcher exits; B's job must survive."""
    workspace = tmp_path / "worker-a"
    worker = _worker(workspace)
    # A real second worker, so the foreign job is named exactly as the code
    # under test would name it -- against the shared constant that is the SAME
    # string as ours, and cleaning up A takes B's job down with it.
    other = _worker(tmp_path / "worker-b")

    result, cancelled = _run_launcher_cleanup(
        tmp_path, workspace, worker.job_name, other.job_name
    )

    assert result.returncode == 0, result.stderr
    assert "5001" in cancelled, (
        f"the launcher did not cancel its own job; it logged {cancelled!r}, "
        f"stdout was {result.stdout!r}"
    )
    assert "9001" not in cancelled, (
        "the launcher cancelled another worker's job on exit — this is the "
        f"defect: it logged {cancelled!r}"
    )


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_a_launcher_that_recorded_no_name_cancels_nothing(tmp_path):
    """No recorded name means no jobs were submitted under one.

    Guessing a name here is how a foreign worker's jobs used to die, so the
    safe direction is to cancel nothing rather than fall back to the constant.
    """
    workspace = tmp_path / "never-started"
    workspace.mkdir()
    # Nothing recorded for US, but another worker on the account is running.
    # Falling back to a guessed name is what used to kill its jobs.
    other = _worker(tmp_path / "worker-b")

    result, cancelled = _run_launcher_cleanup(
        tmp_path, workspace, "ray_worker-deadbeefdead", other.job_name
    )

    assert result.returncode == 0, result.stderr
    assert cancelled == "", (
        "a launcher with no recorded job name cancelled something anyway — "
        f"it logged {cancelled!r}"
    )
    # And it must not ASSERT that nothing was submitted. That sentence is false
    # exactly when it is most dangerous: a worker that submitted jobs and then
    # failed to record its name leaves them billing to their time limit.
    assert "submitted no jobs" not in result.stdout, (
        "the launcher claims this worker submitted no jobs, which it cannot "
        f"know: {result.stdout!r}"
    )
    assert "STILL RUNNING" in result.stdout, (
        "the launcher does not warn that jobs may still be running: "
        f"{result.stdout!r}"
    )


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_the_launcher_no_longer_cancels_by_the_shared_constant(tmp_path):
    """A text assertion, deliberately, and only as a backstop.

    The two tests above are the behavioural ones. This one catches the specific
    regression of someone reinstating the literal, which would silently restore
    the old blast radius while those tests still passed for a worker whose
    recorded name happened to be present.
    """
    source = LAUNCHER.read_text(encoding="utf-8")
    assert (
        '-n "ray_worker"' not in source
    ), "the launcher cancels by the shared constant name again"
    assert SLURM_JOB_NAME_FILE in source, (
        "the launcher no longer reads the worker's recorded job name, so the "
        "name it cancels by and the name the worker submits under can drift"
    )
