"""A refused job or a silent SLURM must not look like "no jobs".

``get_job_status`` feeds the status of the worker and the dashboard. When ``sbatch``
refused every job, or ``squeue`` failed, it showed the same empty lists as an idle worker,
and a refused job was submitted again every minute without end.

The SLURM commands are stand-ins, the rest is the real code.
"""

import asyncio
import os
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from bioengine.apps.manager import slurm_wait_note
from bioengine.cluster import slurm_workers as module
from bioengine.cluster.ray_cluster import RayCluster
from bioengine.cluster.slurm_workers import SlurmWorkers, slurm_error_reason
from tests.apps.test_service_id_registration_gate import APP_ID, _make_manager

NO_ACCOUNT = "Invalid account or account/partition combination specified"
REFUSED = f"sbatch: error: Batch job submission failed: {NO_ACCOUNT}"
IMPOSSIBLE = (
    "sbatch: error: Batch job submission failed: "
    "Requested node configuration is not available"
)
SILENT = "Unable to contact slurm controller (connect failure)"


class _Slurm:
    """`sbatch` and `squeue` for one test. Every submission is recorded."""

    def __init__(self, path):
        self.path = path
        self.accounts = path / "accounts"
        self.accounts.touch()
        self.sbatch(REFUSED)
        self.squeue([])
        self._command("scancel", "exit 0")

    def _command(self, name, body):
        command = self.path / name
        command.write_text(f"#!/bin/bash\n{body}\n")
        command.chmod(0o755)

    def sbatch(self, error=None, *, refused="*"):
        """Refuse the jobs of the accounts that match, accept the others."""
        self._command(
            "sbatch",
            'account=$(sed -n "s/^ *#SBATCH --account=//p" "$1")\n'
            f'echo "${{account:-none}}" >> {self.accounts}\n'
            f"case $account in {refused if error else 'nobody'}) "
            f'echo "{error}" >&2; exit 1;; esac\n'
            f'echo "Submitted batch job $(wc -l < {self.accounts})"',
        )

    def squeue(self, rows=(), error=None):
        """`rows` are (job id, state). Only asked for all states does it show them all."""
        lines = [
            f"{job}|{state}|2026-01-01T00:00:00|2026-01-01T00:00:00|1:00:00|10:00|"
            f"(Priority)|node{job}"
            for job, state in rows
        ]
        common = [
            line
            for line, (_, state) in zip(lines, rows)
            if state in ("PENDING", "RUNNING", "COMPLETING")
        ]
        text = lambda some: "\n".join(["cat <<'END'", *some, "END"])
        self._command(
            "squeue",
            (
                f'echo "{error}" >&2; exit 1'
                if error
                else 'if [[ "$*" != *" -h"* ]]; then echo "JOBID NAME STATE TIME LEFT"\n'
                f'elif [[ "$*" == *"--states=all"* ]]; then {text(lines)}\n'
                f"else {text(common)}\nfi"
            ),
        )

    def submitted(self):
        return self.accounts.read_text().split()


@pytest.fixture
def slurm(tmp_path, monkeypatch):
    commands = tmp_path / "bin"
    commands.mkdir()
    monkeypatch.setenv("PATH", f"{commands}:{os.environ['PATH']}")
    monkeypatch.setenv("USER", "someone")
    return _Slurm(commands)


@pytest.fixture
def clock(monkeypatch):
    """The time that the module sees."""
    now = SimpleNamespace(value=1_800_000_000.0)
    monkeypatch.setattr(
        module,
        "time",
        SimpleNamespace(**{**vars(module.time), "time": lambda: now.value}),
    )
    return now


def _workers(tmp_path, accounts=()):
    demand = {"required_resources": {"CPU": 1, "GPU": 1}}
    cluster = SimpleNamespace(
        address="head:6379",
        status={
            "cluster": {"pending_resources": {"total": 1, "demands": [demand]}},
            "nodes": {},
        },
    )
    workers = SlurmWorkers(
        ray_cluster=cluster,
        worker_workspace_dir=str(tmp_path),
        image="worker.sif",
        slurm_accounts=list(accounts),
    )
    return workers


async def _turn(workers):
    """One turn of the scaler, until every submission of it has been answered."""
    await workers._check_scale_up()
    for _ in range(200):
        if all(t.done() for t in workers.worker_creation_tasks):
            break
        if workers.submitted_shapes:  # accepted: the task now waits for the node
            break
        await asyncio.sleep(0.02)


async def _stop(workers):
    for task in list(workers.worker_creation_tasks):
        task.cancel()
    await asyncio.gather(*workers.worker_creation_tasks, return_exceptions=True)


# --- what the status says ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_refused_job_is_shown_until_one_is_accepted(tmp_path, slurm, clock):
    workers = _workers(tmp_path)
    assert (await workers.get_job_status())["last_refusal"] is None

    await _turn(workers)
    status = await workers.get_job_status()
    assert status["queued"] == status["running"] == []
    assert status["last_refusal"] == {
        "time": clock.value,
        "reason": NO_ACCOUNT,
        "next_attempt": clock.value + 60,
        "num_gpus": 1,
        "num_cpus": 8,
    }

    slurm.sbatch()
    clock.value += 61
    await _turn(workers)
    assert (await workers.get_job_status())["last_refusal"] is None
    await _stop(workers)


@pytest.mark.asyncio
async def test_a_queue_that_cannot_be_read_is_not_an_empty_queue(tmp_path, slurm):
    workers = _workers(tmp_path)
    assert (await workers.get_job_status())["error"] is None

    slurm.squeue(error=f"slurm_load_jobs error: {SILENT}")
    status = await workers.get_job_status()
    assert status["error"] == SILENT
    assert status["queued"] == status["running"] == status["other"] == []


@pytest.mark.asyncio
async def test_every_job_that_has_not_ended_is_shown(tmp_path, slurm):
    rows = ["PENDING", "RUNNING", "CONFIGURING", "SUSPENDED", "PREEMPTED", "REQUEUED"]
    ended = ["COMPLETING", "COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "NODE_FAIL"]
    slurm.squeue(list(enumerate(rows + ended)))

    status = await _workers(tmp_path).get_job_status()

    states = {key: [j["state"] for j in status[key]] for key in status if status[key]}
    assert states == {
        "queued": ["PENDING", "CONFIGURING"],
        "running": ["RUNNING"],
        "other": ["SUSPENDED", "PREEMPTED", "REQUEUED"],
    }


@pytest.mark.parametrize(
    "text, reason",
    [
        (REFUSED, NO_ACCOUNT),
        (f"slurm_load_jobs error: {SILENT}", SILENT),
        ("sbatch: error: Unable to open file /home/someone/job.sh", None),
        ("sbatch: error: Project secret-2026-1 has no hours left", None),
        (f"sbatch: error: Project secret-2026-1 is empty\n{REFUSED}", NO_ACCOUNT),
        ("", None),
    ],
)
def test_only_the_words_of_slurm_itself_are_public(text, reason):
    assert slurm_error_reason(text) == reason


@pytest.mark.asyncio
async def test_a_text_that_may_name_an_account_stays_in_the_log(
    tmp_path, slurm, caplog
):
    slurm.sbatch("sbatch: error: Project secret-2026-1 has no hours left")
    workers = _workers(tmp_path)
    workers.logger.addHandler(caplog.handler)  # this logger does not propagate
    try:
        await _turn(workers)
    finally:
        workers.logger.removeHandler(caplog.handler)

    assert "secret" not in str(await workers.get_job_status())
    assert "secret-2026-1" in caplog.text


@pytest.mark.asyncio
async def test_a_worker_without_a_reading_has_the_same_fields(tmp_path, slurm):
    cluster = object.__new__(RayCluster)
    cluster.cluster_status_history = {}
    cluster.address = "head:6379"
    cluster.start_time = None
    cluster.mode = "slurm"
    cluster.head_geo_location = None
    cluster.location_lookup = True

    empty = cluster.status["slurm_jobs"]
    assert empty == await _workers(tmp_path).get_job_status()


# --- how often the worker tries ---------------------------------------------------------


@pytest.mark.asyncio
async def test_the_waits_get_longer_and_an_accepted_job_ends_them(
    tmp_path, slurm, clock
):
    workers = _workers(tmp_path)
    start, tries = clock.value, []
    for _ in range(300):  # 50 minutes, a turn every 10 s
        before = len(slurm.submitted())
        await _turn(workers)
        if len(slurm.submitted()) > before:
            tries.append(round((clock.value - start) / 60))
        clock.value += 10
    assert tries == [0, 1, 3, 7, 15, 25, 35, 45]

    slurm.sbatch()
    clock.value += 600
    await _turn(workers)
    assert workers.refusals == {}
    await _stop(workers)


@pytest.mark.asyncio
async def test_jobs_refused_in_the_same_turn_count_once(tmp_path, slurm, clock):
    workers = _workers(tmp_path)
    workers.ray_cluster.status["cluster"]["pending_resources"]["demands"] *= 4
    await _turn(workers)

    assert len(slurm.submitted()) == 4
    assert workers._last_refusal()["next_attempt"] == clock.value + 60


@pytest.mark.asyncio
async def test_a_refusal_on_one_account_does_not_delay_another(tmp_path, slurm, clock):
    slurm.sbatch(REFUSED, refused="first")
    workers = _workers(tmp_path, ["first", "second"])
    await _turn(workers)
    assert (await workers.get_job_status())["last_refusal"]["reason"] == NO_ACCOUNT
    clock.value += 10  # the next turn of the worker
    await _turn(workers)

    assert slurm.submitted() == ["first", "second"]
    # The job has come, so nothing waits. The first account keeps its wait all the same.
    assert (await workers.get_job_status())["last_refusal"] is None
    assert workers._choose_account({}, workers._worker_shape(1, 8, 16)) == "second"
    await _stop(workers)


@pytest.mark.asyncio
async def test_a_silent_slurm_does_not_send_jobs_to_the_next_account(
    tmp_path, slurm, clock
):
    slurm.sbatch(f"sbatch: error: Batch job submission failed: {SILENT}")
    workers = _workers(tmp_path, ["first", "second"])
    await _turn(workers)
    clock.value += 30
    workers.last_scale_up_time = 0
    await _turn(workers)
    assert slurm.submitted() == ["first"]

    clock.value += 31
    slurm.sbatch()
    await _turn(workers)
    assert slurm.submitted() == ["first", "first"]
    assert (await workers.get_job_status())["last_refusal"] is None
    await _stop(workers)


def _ask_for(workers, *gpus):
    workers.ray_cluster.status["cluster"]["pending_resources"]["demands"] = [
        {"required_resources": {"CPU": 1, "GPU": count}} for count in gpus
    ]


def _only_small_jobs(slurm):
    """SLURM has no node with 8 GPUs. Records the GPUs instead of the account."""
    slurm._command(
        "sbatch",
        'gpus=$(sed -n "s/^ *#SBATCH --gpus=//p" "$1")\n'
        f"echo $gpus >> {slurm.accounts}\n"
        f'if [ "$gpus" = 8 ]; then echo "{IMPOSSIBLE}" >&2; exit 1; fi\n'
        f'echo "Submitted batch job $(wc -l < {slurm.accounts})"',
    )


@pytest.mark.asyncio
async def test_a_request_slurm_never_accepts_does_not_delay_the_others(
    tmp_path, slurm, clock
):
    _only_small_jobs(slurm)
    workers = _workers(tmp_path)
    _ask_for(workers, 8)
    for _ in range(100):
        await _turn(workers)
        clock.value += 10
    assert set(slurm.submitted()) == {"8"}

    async def _get_jobs():
        return {job: {"state": "PENDING"} for job in workers.submitted_shapes}

    workers._get_jobs = _get_jobs
    _ask_for(workers, 1, 8)  # the last one is served first
    await _turn(workers)
    assert slurm.submitted()[-1] == "1"
    refusal = (await workers.get_job_status())["last_refusal"]
    assert refusal["num_gpus"] == 8 and "not available" in refusal["reason"]

    # Later attempts are for the refused request. The other has its job already.
    before = len(slurm.submitted())
    try:
        for _ in range(200):
            await workers._check_scale_up()
            async with asyncio.timeout(5):  # one job goes on waiting for its node
                while sum(not t.done() for t in workers.worker_creation_tasks) > 1:
                    await asyncio.sleep(0.01)
            clock.value += 10
    finally:
        workers.submitted_shapes.clear()  # the job is gone once it is cancelled
        await _stop(workers)
    assert set(slurm.submitted()[before:]) == {"8"}


@pytest.mark.asyncio
@pytest.mark.parametrize("requests", [(1, 2, 2), (2, 1, 2), (2, 2, 1)])
async def test_a_queued_job_covers_only_requests_of_its_own_size(
    tmp_path, slurm, clock, requests
):
    """SLURM takes one job with 2 GPUs at a time. One waits, the second is refused."""
    workers = _workers(tmp_path)
    asked = []

    async def submit(script, delete_script):
        gpus = int(re.search(r"#SBATCH --gpus=(\d+)", Path(script).read_text())[1])
        asked.append(gpus)
        if gpus == 2 and (2, 8, 16) in workers.submitted_shapes.values():
            error = RuntimeError("sbatch")
            error.stderr = REFUSED
            raise error
        return str(len(asked))

    async def _get_jobs():
        return {job: {"state": "PENDING"} for job in workers.submitted_shapes}

    workers._submit_job, workers._get_jobs = submit, _get_jobs
    try:
        _ask_for(workers, 2, 2)
        for turn in range(20):
            if turn == 10:
                _ask_for(workers, *requests)
            await workers._check_scale_up()
            await asyncio.sleep(0.05)
            clock.value += 10
        assert asked.count(1) == 1
        assert list(workers.submitted_shapes.values()).count((2, 8, 16)) == 1
    finally:
        workers.submitted_shapes.clear()
        await _stop(workers)


BIG, SMALL = (2, 8, 16), (1, 8, 16)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refused, made", [(None, 2), ("other", 2), ("BIG", 1), ("served", 2)]
)
async def test_only_a_refusal_changes_which_requests_have_a_job(
    tmp_path, slurm, clock, refused, made
):
    """A big job is on the way. Jobs cover requests by number, unless it is refused."""
    workers = _workers(tmp_path)
    error = RuntimeError("sbatch")
    error.stderr = REFUSED
    if refused:
        workers._note_refusal(None, (4, 8, 16) if refused == "other" else BIG, error)
    if refused == "served":  # another account has taken such a job since
        workers._note_accepted("second", BIG)
    clock.value += 61
    on_the_way = asyncio.create_task(asyncio.sleep(60))
    workers.worker_creation_tasks = {on_the_way}
    workers.creation_shapes[on_the_way] = BIG
    asked = []

    async def add_worker(**kwargs):
        asked.append(kwargs["num_gpus"])

    workers._add_worker = add_worker
    _ask_for(workers, 2, 1)  # the last one is served first
    await workers._check_scale_up()
    await asyncio.sleep(0)
    on_the_way.cancel()
    assert asked == [made]


@pytest.mark.asyncio
async def test_a_stuck_job_of_a_refused_size_does_not_cover_its_request(
    tmp_path, slurm, clock
):
    """It waits too long on the first account, and the second refused one before."""
    slurm.sbatch()
    workers = _workers(tmp_path, ["first", "second"])
    error = RuntimeError("sbatch")
    error.stderr = REFUSED
    workers._note_refusal("second", SMALL, error)
    clock.value += 61
    stuck = asyncio.create_task(asyncio.sleep(60))
    workers.worker_creation_tasks = {stuck}
    workers.creation_shapes[stuck] = SMALL
    workers.submitted_shapes, workers.submitted_accounts = {"7": SMALL}, {"7": "first"}

    async def get_job_status():
        return {"queued": [{"job_id": "7", "pending_seconds": 7200}]}

    asked = []

    async def add_worker(**kwargs):
        asked.append(kwargs["account"])

    workers.get_job_status, workers._add_worker = get_job_status, add_worker
    await workers._check_scale_up()
    await asyncio.sleep(0)
    stuck.cancel()
    assert asked == ["second"]


@pytest.mark.asyncio
async def test_a_job_has_room_for_a_request_that_waits_after_a_refusal(
    tmp_path, slurm, clock
):
    """Ray may give the node to that request as well, so its memory counts too."""
    workers = _workers(tmp_path)
    large, small = 100 * 1024**3, 1024**3
    workers.ray_cluster.status["cluster"]["pending_resources"]["demands"] = [
        {"required_resources": {"CPU": 1, "GPU": gpus, "memory": memory}}
        for gpus, memory in ((1, small), (2, large))
    ]
    error = RuntimeError("sbatch")
    error.stderr = REFUSED
    workers._note_refusal(None, BIG, error)
    made = []

    async def add_worker(**kwargs):
        made.append((kwargs["num_gpus"], kwargs["replica_memory"]))

    workers._add_worker = add_worker
    await workers._check_scale_up()
    await asyncio.sleep(0)
    assert made == [(1, large)]


@pytest.mark.asyncio
async def test_a_refusal_is_forgotten_when_nothing_asks_any_more(
    tmp_path, slurm, clock
):
    workers = _workers(tmp_path)
    await _turn(workers)
    clock.value += 60 + 599
    refusal = (await workers.get_job_status())["last_refusal"]
    assert refusal["next_attempt"] == clock.value  # due, but never in the past
    clock.value += 1
    assert (await workers.get_job_status())["last_refusal"] is None
    assert workers.refusals == {}


@pytest.mark.asyncio
async def test_no_script_is_left_behind_by_a_refused_job(tmp_path, slurm, monkeypatch):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    monkeypatch.setattr(module.tempfile, "tempdir", str(scripts))
    await _turn(_workers(tmp_path))

    assert len(slurm.submitted()) == 1
    assert list(scripts.iterdir()) == []


# --- the two readers inside the scaler --------------------------------------------------


@pytest.mark.asyncio
async def test_the_scaler_reads_a_failed_queue_as_before(tmp_path, slurm):
    slurm.squeue(error=f"slurm_load_jobs error: {SILENT}")
    workers = _workers(tmp_path, ["first", "second"])
    workers.submitted_accounts = {"1": "first"}

    # No job is known to be stuck, so nothing spills to the second account.
    assert await workers._jobs_past_overflow() == {"first": []}
    assert workers._choose_account({"first": []}) == "first"

    # No job age is known, so the age is counted from when the worker saw the node.
    workers.gpu_min_power_watts = 90.0
    workers._read_gpu_power = lambda *_: _nothing()
    node = {"total_gpu": 1, "used_gpu": 0, "slurm_job_id": "1"}
    assert not await workers._find_power_policy_nodes({"n": node}, deadline_only=False)


async def _nothing():
    return None


# --- the message of a waiting application -----------------------------------------------


def _jobs(**fields):
    empty = {"queued": [], "running": [], "other": [], "error": None}
    return {**empty, "last_refusal": None, **fields}


@pytest.mark.parametrize("jobs", [None, _jobs(), _jobs(running=[{"job_id": "1"}])])
def test_nothing_is_said_when_nothing_is_known(jobs):
    assert slurm_wait_note(jobs) == ""


def test_the_message_names_what_the_worker_waits_for():
    job = {"job_id": "41", "state": "PENDING", "reason": "(Priority)"}
    refusal = {
        "time": 0,
        "reason": NO_ACCOUNT,
        "next_attempt": 4_000_000_000,
        "num_gpus": 8,
        "num_cpus": 2,
    }

    note = slurm_wait_note(_jobs(queued=[job], last_refusal=refusal))
    assert "wait to start: 41 (Priority)." in note
    assert "a job with 8 GPU(s) and 2 CPU(s) at 1970-01-01 00:00 UTC: " in note
    assert (
        f"{NO_ACCOUNT}. The next attempt is at 2096-10-02 07:06 UTC or later." in note
    )
    refusal["next_attempt"] = 120
    assert "is due now." in slurm_wait_note(_jobs(last_refusal=refusal))
    assert "cannot be read" in slurm_wait_note(_jobs(error=SILENT))


@pytest.mark.parametrize("serve_knows_it", [True, False])
async def test_a_deploying_application_says_what_it_waits_for(serve_knows_it):
    manager = _make_manager(replicas={}, registered=False)
    manager.ray_cluster._last_slurm_jobs = _jobs(error=SILENT)
    manager.ray_cluster.runtime_env_setup_timeout_seconds = 3600

    async def message(status):
        info = manager._deployed_applications[APP_ID]
        applications = {APP_ID: {"status": status, "deployments": {}}}
        if not serve_knows_it and status == "DEPLOYING":
            info["is_deployed"].clear()
            info["deployment_task"] = asyncio.get_running_loop().create_future()
            applications = {}
        read = await manager._get_app_status(
            application_id=APP_ID,
            instance_details={"applications": applications},
            n_previous_replica=0,
            logs_tail=0,
        )
        assert read["status"] == status
        return read["message"]

    assert SILENT not in await message("RUNNING")
    assert SILENT in await message("DEPLOYING")

    manager.ray_cluster._last_slurm_jobs = None
    assert "SLURM" not in await message("DEPLOYING")
