"""Review round 1 on row 1687, finding 2: the code that NAMES an env-build
failure, and the code that READS the resolved python, were untested where they
run. Two mutants stayed green:

- A: ``raise EnvBuildError(`` in ``_mamba_env_create`` back to ``raise RuntimeError(``.
  Every real build failure would again read as a model failure.
- B: the resolved-python assignment in ``_prebuild_conda_envs`` replaced by ``pass``.
  Every report would say ``python: null``.

These tests run the REAL ``_mamba_env_create`` against a fake conda binary that
fails the way the romantic-sheep build failed, and the REAL
``_prebuild_conda_envs`` against a fake built env whose ``conda-meta`` records
python 3.12.16. Only I/O around them is stubbed.
"""

from __future__ import annotations

import asyncio
import json
import stat
import sys
import types
from pathlib import Path

import pytest

import entry

_ENTRY_CLS = entry.EntryDeployment.func_or_class


def _method_of(cls, name: str, instance):
    attr = cls.__dict__[name]
    if isinstance(attr, staticmethod):
        return attr.__func__
    return attr.__get__(instance, type(instance))


_G_PLUS_PLUS = (
    "  error: [Errno 2] No such file or directory: 'g++'\n"
    "  ERROR: Failed building wheel for fill-voids\n"
)


class _Builder:
    def __init__(self, envs_dir: Path) -> None:
        self.envs_dir = envs_dir
        for name in (
            "_mamba_env_create",
            "_explain_env_create_failure",
            "_mark_env_complete",
            "_finished_mark",
            "_building_mark",
            "_prebuild_conda_envs",
            "_env_python_version",
            "_python_cap_note",
        ):
            setattr(self, name, _method_of(_ENTRY_CLS, name, self))
        self._split_pip = _ENTRY_CLS._split_pip
        self._run_build = _ENTRY_CLS._run_build
        self._CONDA_ENV_LOOK_S = _ENTRY_CLS._CONDA_ENV_LOOK_S
        self._conda_env_max_gb = _ENTRY_CLS._conda_env_max_gb
        envs_dir.mkdir(parents=True, exist_ok=True)
        self._env_build_lock = asyncio.Lock()
        self.exists = True

    def _conda_envs_dir(self) -> Path:
        return self.envs_dir

    def _conda_root_dir(self) -> Path:
        return self.envs_dir.parent

    async def _mamba_env_remove(self, env_name, env_vars) -> None:
        return None

    def _mamba_env_vars(self):
        return {"PATH": "/usr/bin:/bin"}

    async def _sweep_old_envs_if_due(self, env_vars) -> None:
        return None

    async def _evict_lru_if_over_budget(self, needed, env_vars) -> None:
        return None

    async def _mamba_env_exists(self, env_name, env_vars) -> bool:
        return self.exists

    def _env_is_ready(self, env_name) -> bool:
        return self.exists

    async def _du_bytes(self, *paths, changing=False):
        return 0

    def _touch_env(self, env_name) -> None:
        return None

    def _acquire_inuse_envs(self, names) -> None:
        return None

    def _compute_conda_env_name(self, wf, model):
        return "env456e555a", b"dependencies: []\n"


def _failing_conda(tmp_path: Path) -> str:
    exe = tmp_path / "fake-mamba"
    exe.write_text(
        "#!/bin/sh\n" f"printf %s {json.dumps(_G_PLUS_PLUS)} >&2\n" "exit 1\n"
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return str(exe)


async def test_a_failing_env_build_raises_env_build_error_from_the_real_create(
    tmp_path, monkeypatch
):
    """Mutant A goes RED here."""
    monkeypatch.setattr(entry, "resolve_conda_binary", lambda: _failing_conda(tmp_path))
    b = _Builder(tmp_path / "envs")
    with pytest.raises(entry.EnvBuildError) as info:
        await b._mamba_env_create(
            "env456e555a",
            b"dependencies: []\n",
            {"PATH": "/usr/bin:/bin"},
            wf="pytorch_state_dict",
        )
    assert info.value.weight_format == "pytorch_state_dict"
    assert info.value.env_name == "env456e555a"
    assert "g++" in str(info.value)


def _fake_descr(monkeypatch):
    """Stub ``bioimageio`` and ``bioimageio.spec`` in ``sys.modules``.

    The CI job runs in ghcr.io/aicell-lab/bioengine-worker:latest, which has no
    bioimageio (test-suite.yml leaves it out on purpose), so importing the real
    package made these tests fail there (review round 2 on row 1687). A stub is
    all ``_prebuild_conda_envs`` needs: it imports ``load_description`` from
    ``bioimageio.spec``, and ``_python_cap_note`` falls back to None when
    ``get_conda_env`` is absent. Not importorskip: the bundle gate allows 0 skips.
    """
    weights = types.SimpleNamespace(pytorch_state_dict=object())
    descr = types.SimpleNamespace(weights=weights)
    pkg = types.ModuleType("bioimageio")
    spec = types.ModuleType("bioimageio.spec")
    spec.load_description = lambda _p: descr
    pkg.spec = spec
    monkeypatch.setitem(sys.modules, "bioimageio", pkg)
    monkeypatch.setitem(sys.modules, "bioimageio.spec", spec)


async def test_the_resolved_python_is_read_from_the_built_envs_conda_meta(
    tmp_path, monkeypatch
):
    """Mutant B goes RED here: the version comes from the env on disk, through
    the real ``_prebuild_conda_envs``, not from a dict the test hands in."""
    _fake_descr(monkeypatch)
    meta = tmp_path / "envs" / "env456e555a" / "conda-meta"
    meta.mkdir(parents=True)
    (meta / "python-3.12.16-h7a1cb2a_0_cpython.json").write_text(
        json.dumps({"name": "python", "version": "3.12.16"})
    )
    b = _Builder(tmp_path / "envs")
    job = {"env_started_ts": None}
    names = await b._prebuild_conda_envs(rdf_path="rdf.yaml", model_id="m", job=job)
    assert names == ["env456e555a"]
    assert job["custom_env"]["pytorch_state_dict"]["python"] == "3.12.16"
    assert job["custom_env"]["pytorch_state_dict"]["env_name"] == "env456e555a"


async def test_a_build_failure_through_prebuild_keeps_the_env_meta_for_the_report(
    tmp_path, monkeypatch
):
    """End to end inside Entry: a failing build reaches the caller as an
    EnvBuildError, and the job already names the env it was building."""
    _fake_descr(monkeypatch)
    monkeypatch.setattr(entry, "resolve_conda_binary", lambda: _failing_conda(tmp_path))
    (tmp_path / "envs").mkdir()
    b = _Builder(tmp_path / "envs")
    b.exists = False
    job = {"env_started_ts": None}
    with pytest.raises(entry.EnvBuildError):
        await b._prebuild_conda_envs(rdf_path="rdf.yaml", model_id="m", job=job)
    assert job["custom_env"]["pytorch_state_dict"]["env_name"] == "env456e555a"
    assert job["custom_env"]["pytorch_state_dict"]["python"] is None
