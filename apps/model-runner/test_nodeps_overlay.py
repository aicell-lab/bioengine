"""stupendous-sheep (MitoNet 2D) needs ``empanada``, whose every release
declares ``numpy==1.22`` and so cannot be resolved against the runtime's pins
(row 1651). The runtime installs such packages with ``--no-deps`` into an
overlay directory and appends it to ``PYTHONPATH`` for inference children that
run in the DEFAULT environment only. These tests pin that contract without a
network or a pip: ``subprocess.run`` is faked.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from packaging.requirements import Requirement

import runtime

HERE = Path(__file__).parent


def _impl(deployment):
    return getattr(deployment, "func_or_class", deployment)


def _bare():
    return object.__new__(_impl(runtime.RuntimeDeployment))


def _reqs():
    out = []
    for line in (HERE / "requirements-runtime-nodeps.txt").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(Requirement(line))
    return out


def test_empanada_is_pinned_exactly_in_the_overlay_not_the_runtime():
    reqs = {r.name.lower(): r for r in _reqs()}
    assert str(reqs["empanada-dl"].specifier) == "==0.1.7"
    runtime_txt = (HERE / "requirements-runtime.txt").read_text().lower()
    assert "empanada" not in runtime_txt, (
        "empanada-dl declares numpy==1.22; in requirements-runtime.txt it makes the "
        "whole runtime_env unresolvable"
    )


@pytest.fixture
def fake_pip(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        target = Path(cmd[cmd.index("--target") + 1])
        (target / "empanada").mkdir(parents=True, exist_ok=True)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def test_default_env_child_gets_the_overlay_appended(fake_pip, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/existing")
    d = _bare()
    env = d._inference_child_env(None)
    parts = env["PYTHONPATH"].split(":")
    assert parts[0] == "/existing", "the overlay must never shadow what the env has"
    assert parts[-1].endswith(
        runtime._alt_venv_dirname(
            "nodeps", (HERE / "requirements-runtime-nodeps.txt").read_bytes()
        )
    )
    assert (Path(parts[-1]) / ".ready").exists()
    (cmd,) = fake_pip
    assert "--no-deps" in cmd and "--target" in cmd


def test_built_once_then_reused(fake_pip):
    d = _bare()
    d._inference_child_env(None)
    d._inference_child_env(None)
    _bare()._inference_child_env(None)  # a second replica on the same HOME
    assert len(fake_pip) == 1


def test_an_alternate_venv_child_gets_no_overlay(fake_pip, monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    env = _bare()._inference_child_env("cellpose3")
    assert "PYTHONPATH" not in env
    assert fake_pip == []


def test_a_failed_build_fails_open_and_is_not_retried_per_call(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("PYTHONPATH", raising=False)
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        raise subprocess.CalledProcessError(1, cmd, stderr="no network")

    monkeypatch.setattr(subprocess, "run", run)
    d = _bare()
    env = d._inference_child_env(None)
    assert "PYTHONPATH" not in env
    d._inference_child_env(None)
    assert len(calls) == 1
    assert not any(
        p.name.startswith("nodeps-")
        for p in (tmp_path / ".model-runner-envs").iterdir()
    )


def test_tokens_are_still_scrubbed(fake_pip, monkeypatch):
    monkeypatch.setenv("HYPHA_TOKEN", "secret")
    assert "HYPHA_TOKEN" not in _bare()._inference_child_env(None)
