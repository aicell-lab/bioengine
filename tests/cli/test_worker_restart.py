"""``bioengine worker start --restart``: a worker that ends with an error comes back.

The last part runs the real command against real containers. Their image is a stand-in
whose ``python`` is a shell script, so no worker and no Ray are started.
"""

import subprocess
import sys
import time
import uuid
from types import SimpleNamespace

import pytest

from bioengine.cli.worker import RESTART_LABEL
from tests.cli.test_worker_cli import _build, _run

ARGS = ["--", "--mode", "single-machine"]


# --- the command ------------------------------------------------------------------------


@pytest.mark.parametrize("runtime", ["docker", "podman"])
def test_only_the_flag_changes_the_command(runtime):
    before = _build(runtime, detach=True)
    after = _build(runtime, detach=True, restart=True)
    assert "--rm" in before and not {"--restart", "--label"} & set(before)
    assert "--rm" not in after
    assert after[after.index("--restart") + 1] == "on-failure"

    log = ["--log-driver", "local"] if runtime == "docker" else []
    pause = ["-e", "BIOENGINE_RESTART_PAUSE=60"]
    label = ["--label", f"{RESTART_LABEL}=on-failure"]
    added = ["--restart", "on-failure", *label, *pause, *log]
    assert after == before[:2] + added + before[3:]


@pytest.mark.parametrize("runtime", ["apptainer", "singularity", "native"])
def test_a_runtime_that_cannot_restart_refuses_the_flag(runtime):
    result = _run(
        ["start", "--runtime", runtime, "-d", "--restart", "--dry-run", *ARGS]
    )
    assert result.exit_code == 1
    assert "--restart is not supported" in result.output


def test_the_flag_needs_a_worker_in_the_background():
    result = _run(["start", "--runtime", "docker", "--restart", "--dry-run", *ARGS])
    assert result.exit_code == 1
    assert "needs --detach" in result.output


@pytest.mark.parametrize(
    "label, stop_code, removed",
    [("on-failure", 0, True), ("", 0, False), ("on-failure", 1, False)],
)
def test_stop_removes_only_a_container_of_the_flag(
    monkeypatch, label, stop_code, removed
):
    monkeypatch.setattr("bioengine.cli.worker.shutil.which", lambda name: name)
    monkeypatch.setattr(
        "bioengine.cli.worker.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(stdout=f"{label}\n"),
    )
    calls = []
    monkeypatch.setattr(
        "bioengine.cli.worker.subprocess.call",
        lambda command, **kwargs: calls.append(command[1:]) or stop_code,
    )
    result = _run(["stop", "--runtime", "docker", "--name", "one"])
    assert result.exit_code == stop_code
    assert calls == [["stop", "one"]] + [["rm", "one"]] * removed


@pytest.mark.parametrize("ps_code, asked", [(0, False), (1, True)])
def test_a_runtime_that_does_not_answer_is_not_a_missing_container(
    monkeypatch, ps_code, asked
):
    """Docker is down, or the user may not use it: its own error has to be seen."""
    monkeypatch.setattr("bioengine.cli.worker.shutil.which", lambda name: name)
    monkeypatch.setattr(
        "bioengine.cli.worker.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(stdout="", returncode=ps_code),
    )
    calls = []
    monkeypatch.setattr(
        "bioengine.cli.worker.subprocess.call",
        lambda command, **kwargs: calls.append(command) or 1,
    )
    result = _run(["logs", "--runtime", "docker", "--name", "one"])
    assert result.exit_code == 1
    assert calls == [["docker", "logs", "one"]] * asked
    assert ("no container named" in result.output) is not asked


# --- real containers --------------------------------------------------------------------

STAND_IN = """FROM busybox
RUN printf '%s\\n' '#!/bin/sh' 'echo "start $*"' \\
  'case "$*" in *fail*) exit 1;; esac' "trap 'exit 1' TERM" 'sleep 600 & wait' > /bin/python \\
  && chmod +x /bin/python
"""


def _docker(*args, **kwargs):
    result = subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=120, **kwargs
    )
    return result.returncode, (result.stdout + result.stderr).strip()


@pytest.fixture(scope="module")
def image():
    tag = f"bioengine-restart-test:{uuid.uuid4().hex[:8]}"
    try:
        code, output = _docker("build", "-t", tag, "-", input=STAND_IN)
    except FileNotFoundError:
        pytest.skip("docker is not installed")
    if code:
        pytest.skip(f"docker cannot build the stand-in image: {output[-300:]}")
    yield tag
    _docker("rmi", "-f", tag)


@pytest.fixture
def worker(image, tmp_path):
    """Run ``bioengine worker <command>`` for one throwaway container."""
    name = f"bioengine-restart-test-{uuid.uuid4().hex[:8]}"

    def run(command, *args):
        options = ["--runtime", "docker", "--name", name]
        if command == "start":
            options += ["--image", image, "--no-gpus", "--no-census", "-d"]
            options += ["--memory", "64m", "--shm-size", "8m"]
            options += ["--workspace-dir", str(tmp_path)]
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "bioengine.cli.cli",
                "worker",
                command,
                *options,
                *args,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return process.returncode, process.stdout + process.stderr

    run.name = name
    yield run
    _docker("rm", "-f", name)


def _wait_for_restarts(name, count):
    for _ in range(100):
        code, restarts = _docker("inspect", "-f", "{{.RestartCount}}", name)
        if code == 0 and int(restarts) >= count:
            return
        time.sleep(0.1)
    pytest.fail(f"the container did not restart {count} times: {restarts}")


def test_a_worker_that_fails_comes_back_and_its_output_can_be_read(worker):
    code, output = worker("start", "--restart", "--", "--mode", "fail")
    assert code == 0, output
    _wait_for_restarts(worker.name, 2)
    code, log = worker("logs")
    assert code == 0 and log.count("start -m bioengine.worker --mode fail") >= 3


@pytest.mark.parametrize("mode", ["fail", "run"])
def test_a_stop_by_the_user_is_final_and_leaves_no_container(worker, mode):
    assert worker("start", "--restart", "--", "--mode", mode)[0] == 0
    if mode == "fail":
        _wait_for_restarts(worker.name, 1)
    code, output = worker("stop")
    assert code == 0, output
    time.sleep(1.5)
    assert _docker("ps", "-aq", "--filter", f"name={worker.name}") == (0, "")
    assert worker("start", "--restart", "--", "--mode", "run")[0] == 0


def test_a_container_that_was_not_started_with_the_flag_is_not_removed(worker, image):
    assert _docker("run", "-d", "--name", worker.name, image, "true")[0] == 0
    assert worker("stop")[0] == 0
    assert _docker("ps", "-aq", "--filter", f"name={worker.name}")[1]


def test_without_the_flag_the_logs_command_says_where_the_log_is(worker):
    assert worker("start", "--", "--mode", "fail")[0] == 0
    for _ in range(50):
        if not _docker("ps", "-aq", "--filter", f"name={worker.name}")[1]:
            break
        time.sleep(0.1)
    code, output = worker("logs")
    assert code == 1
    assert "no container named" in output and "/logs" in output
