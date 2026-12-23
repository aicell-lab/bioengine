"""The Cellpose-3 inference venv must be loadable, and a fix to it must reach
every HOME (#1502).

Measured 2026-12-09. A freshly built cellpose3 venv resolved pydantic 2.14.4,
and ``bioimageio.spec`` 0.5.12.0 cannot load a model description under
pydantic >= 2.14. #0497 measured this on the custom conda envs and bounded them
with ``CUSTOM_ENV_PYDANTIC_PIN``. So every Cellpose-3 model (famous-fish, ...)
failed in ``infer`` on any replica that built the venv fresh. The venv is built
without ``--system-site-packages``, so it does not inherit the worker's pinned
pydantic the way the runtime venv does.

Two things had to change, and each has a test here:

1. The requirements file bounds pydantic to the same literal as the custom envs.
2. The venv directory is keyed on the requirements file's content. Before, it
   was keyed on the name alone and reused for as long as its ``.ready`` marker
   existed, so fixing the file would not have repaired a HOME that already held
   a broken venv.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from packaging.requirements import Requirement

import runtime

HERE = Path(__file__).parent


def _impl(deployment):
    return getattr(deployment, "func_or_class", deployment)


def _requirements(path: Path):
    reqs = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            reqs.append(Requirement(line))
    return reqs


def test_the_cellpose3_venv_bounds_pydantic_exactly_like_the_custom_envs():
    pins = [
        r
        for r in _requirements(HERE / "requirements-cellpose3.txt")
        if r.name.lower() == "pydantic"
    ]
    assert len(pins) == 1, (
        "requirements-cellpose3.txt must bound pydantic exactly once; unbounded, "
        "pip takes >= 2.14 and bioimageio.spec 0.5.12 cannot load any model (#1502)"
    )
    assert str(pins[0]) == str(Requirement(runtime.CUSTOM_ENV_PYDANTIC_PIN))


def test_the_bound_excludes_the_measured_breaking_version():
    """The failing and the passing version measured on #1502, read against the
    bound actually in the file."""
    (pin,) = [
        r
        for r in _requirements(HERE / "requirements-cellpose3.txt")
        if r.name.lower() == "pydantic"
    ]
    assert not pin.specifier.contains("2.14.4")
    assert pin.specifier.contains("2.12.0")


def test_the_venv_directory_name_is_keyed_on_the_requirements():
    a = runtime._alt_venv_dirname("cellpose3", b"pydantic\n")
    b = runtime._alt_venv_dirname("cellpose3", b"pydantic<2.14\n")
    assert a != b
    assert a == runtime._alt_venv_dirname("cellpose3", b"pydantic\n")
    assert a.startswith("cellpose3-")


def test_a_comment_only_edit_does_not_rebuild_the_venv():
    """Review round 1 on #1502: hashing the whole file made a prose edit force
    a multi-gigabyte rebuild on every HOME."""
    base = b"# header\ncellpose==3.1.1.2\npydantic<2.14\n"
    edited = (
        b"# a reworded header\n\ncellpose==3.1.1.2   # inline note\npydantic<2.14\n"
    )
    changed = b"# header\ncellpose==3.1.1.2\npydantic<2.13\n"
    name = runtime._alt_venv_dirname
    assert name("cellpose3", base) == name("cellpose3", edited)
    assert name("cellpose3", base) != name("cellpose3", changed)


class _Builder:
    """The real ``_ensure_alt_venv``; only ``subprocess.run`` is stubbed."""

    def __init__(self) -> None:
        self._ensure_alt_venv = _impl(
            runtime.RuntimeDeployment
        )._ensure_alt_venv.__get__(self)


def _fake_build(calls):
    def _run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[1:3] == ["-m", "venv"]:
            target = Path(cmd[3])
            (target / "bin").mkdir(parents=True, exist_ok=True)
            (target / "bin" / "python").write_text("")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return _run


def test_a_fixed_requirements_file_builds_a_new_venv_on_a_home_that_has_one(
    tmp_path, monkeypatch
):
    """The live failure mode: a HOME already holds a ready venv built from the
    old file. After the file changes, the next request must build a new venv
    rather than reuse the broken one; the old one is left in place."""
    code = tmp_path / "code"
    code.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(runtime, "__file__", str(code / "runtime.py"))
    monkeypatch.setenv("HOME", str(home))
    calls: list = []
    monkeypatch.setattr(subprocess, "run", _fake_build(calls))
    builder = _Builder()

    req = code / "requirements-cellpose3.txt"
    req.write_text("cellpose==3.1.1.2\n")
    first = builder._ensure_alt_venv("cellpose3")
    n_first = len(calls)
    assert n_first == 2  # venv + pip install

    # Reused while the file is unchanged.
    assert builder._ensure_alt_venv("cellpose3") == first
    assert len(calls) == n_first

    req.write_text("cellpose==3.1.1.2\npydantic<2.14\n")
    second = builder._ensure_alt_venv("cellpose3")

    assert second != first
    assert len(calls) == n_first + 2
    assert Path(first).exists(), "a venv a warm child may still run from was removed"


def test_the_venv_builds_under_a_long_path_with_a_pipe_in_it(tmp_path, monkeypatch):
    """A real build, nothing stubbed. An app's HOME contains its workspace name,
    and a personal workspace is ``ws-user-<provider>|<id>``. For a path too long
    for a ``#!`` line, pip writes its script as a shell launcher that does not
    quote the interpreter, so the shell read the ``|`` as a pipe: no Cellpose-3
    model could run on any worker in such a workspace."""
    import zipfile

    code = tmp_path / "code"
    code.mkdir()
    home = tmp_path / ("ws-user-provider|12345678-" + "x" * 100) / "home"
    home.mkdir(parents=True)
    wheel = tmp_path / "tiny_probe-1.0-py3-none-any.whl"
    info = "tiny_probe-1.0.dist-info"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("tiny_probe.py", "VALUE = 42\n")
        z.writestr(
            f"{info}/METADATA",
            "Metadata-Version: 2.1\nName: tiny-probe\nVersion: 1.0\n",
        )
        z.writestr(
            f"{info}/WHEEL",
            "Wheel-Version: 1.0\nGenerator: t\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        z.writestr(f"{info}/RECORD", "")
    (code / "requirements-cellpose3.txt").write_text(f"--no-index\n{wheel}\n")
    monkeypatch.setattr(runtime, "__file__", str(code / "runtime.py"))
    monkeypatch.setenv("HOME", str(home))

    python = _Builder()._ensure_alt_venv("cellpose3")
    assert len(python) > 127 and "|" in python, "the path must be one that broke"
    out = subprocess.run(
        [python, "-c", "import tiny_probe; print(tiny_probe.VALUE)"],
        capture_output=True,
        text=True,
    )
    assert out.stdout.strip() == "42", out.stderr
