"""Nothing that the worker starts gets the worker's own credentials."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from bioengine.worker.private_start import _secret_references, _without_credentials

ROOT = Path(__file__).resolve().parents[2]
SECRET = "PLACEHOLDER-NOT-A-CREDENTIAL"

# Does what ``python -m bioengine.worker`` does first, then reports about itself.
WORKER = """
import ctypes, json, os, subprocess, sys, time
from bioengine.worker.private_start import is_environment_token, take_credentials
c = take_credentials()
show = "import json, os; print(json.dumps(dict(os.environ)))"
child = json.loads(subprocess.check_output([sys.executable, "-c", show]))
with c.in_environment():
    given = {k: os.environ.get(k) for k in ("HYPHA_TOKEN", "MY_KEY")}
print(json.dumps({
    "pid": os.getpid(), "args": c.args, "argv": sys.argv, "given": given,
    "from environment": is_environment_token(given["HYPHA_TOKEN"]),
    "started as": sys.orig_argv,
    "closed": sys.platform == "linux" and ctypes.CDLL(None).prctl(3, 0, 0, 0, 0) == 0,
    "child": child, "after reading the options": sorted(os.environ),
}), flush=True)
time.sleep(float(os.environ.get("STAY", 0)))
sys.exit(7)
"""


def start(args, **variables):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("HYPHA_TOKEN", "BIOENGINE_TOKEN")
    }
    return subprocess.Popen(
        [sys.executable, "-c", WORKER, *args],
        env={**env, "PYTHONPATH": str(ROOT), **variables},
        cwd=ROOT,
        stdout=subprocess.PIPE,
        text=True,
    )


def app(**variables):
    return json.dumps({"artifact_id": "a", "application_env_vars": {"*": variables}})


@pytest.mark.parametrize(
    "args, variables",
    [
        ([], {"HYPHA_TOKEN": SECRET}),
        ([], {"BIOENGINE_TOKEN": SECRET}),
        (["--token", SECRET, "--debug"], {}),
        ([f"--token={SECRET}", "--debug"], {}),
        (["--startup-applications", app(_KEY="${MY_KEY}")], {"MY_KEY": SECRET}),
        (["--startup-applications", app(_KEY=SECRET), "--debug"], {}),
        ([f"--startup-applications={app(_KEY=SECRET)}"], {}),
    ],
)
def test_what_the_worker_starts_gets_no_credential(args, variables):
    process = start(args, **variables)
    out = json.loads(process.communicate(timeout=60)[0])

    assert SECRET not in json.dumps(out["child"])
    assert SECRET not in json.dumps(out["argv"])
    assert SECRET not in json.dumps(out["started as"])
    assert "BIOENGINE_CREDENTIALS_FD" not in out["child"]
    assert not set(variables) & set(out["after reading the options"])
    # The worker itself still has everything, and is still the same process.
    assert out["args"] == args
    for name in set(variables) - {"BIOENGINE_TOKEN"}:
        assert out["given"][name] == SECRET
    assert out["from environment"] == ("HYPHA_TOKEN" in variables)
    assert out["pid"] == process.pid
    assert process.returncode == 7


def test_the_rest_of_the_environment_stays():
    out = json.loads(
        start(
            ["--startup-applications", app(DIR="${HOME}/x", LEVEL="$LEVEL")],
            HYPHA_TOKEN=SECRET,
            LEVEL="info",
        ).communicate(timeout=60)[0]
    )
    assert out["child"]["HOME"] == os.environ["HOME"]
    assert out["child"]["LEVEL"] == "info"


def test_a_signal_reaches_the_worker():
    process = start([], HYPHA_TOKEN=SECRET, STAY="60")
    assert json.loads(process.stdout.readline())["pid"] == process.pid
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=10) == -signal.SIGTERM


@pytest.mark.skipif(sys.platform != "linux", reason="Linux only")
@pytest.mark.parametrize("variables", [{"HYPHA_TOKEN": SECRET}, {}])
def test_the_process_is_closed_to_others(variables):
    assert json.loads(start([], **variables).communicate(timeout=60)[0])["closed"]


def test_the_command_uses_it():
    """``python -m bioengine.worker`` reads its options from the credentials taken."""
    result = subprocess.run(
        [sys.executable, "-m", "bioengine.worker", "--mode", "single-machine"]
        + ["--token", SECRET, "--startup-applications", '{"no": "${MY_KEY}"}'],
        env={**os.environ, "PYTHONPATH": str(ROOT), "MY_KEY": "x"},
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 1
    assert "must include 'artifact_id'" in result.stdout
    assert "--token places the token" in result.stderr
    assert SECRET not in result.stdout + result.stderr


def test_only_variables_used_for_secrets_are_taken(monkeypatch):
    monkeypatch.setenv("SHAPED", "hf_" + "a" * 30)
    names = _secret_references(
        {
            "hypha_token": "${T}",
            "application_env_vars": {"*": {"_A": "$A", "B": "${B}", "C": "${SHAPED}"}},
            "list": ["${D}", 1, None],
        }
    )
    assert names == {"T", "A", "SHAPED"}


def test_other_options_are_left_alone():
    args = ["--token-file", "/t", "--mode", "slurm", "--further-slurm-args=-C x={y}"]
    assert _without_credentials(args) == args
