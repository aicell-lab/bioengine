"""An open ``python`` bound in a model's env must not solve to a python the zoo's
packages have no wheels for (row 1687).

Measured 2026-12-22: ``bioimage-io/romantic-sheep`` declares
``dependencies: [python>=3.11, pip, {pip: [cellpose==4.2.1.1]}]``. conda-forge's
newest python is 3.15, so the env solved to 3.15; ``fill-voids`` (via cellpose) and
``pydantic-core`` 2.46.5 (via ``CUSTOM_ENV_PYDANTIC_PIN``) publish no cp315 wheels,
pip built them from source, and the runner image has no ``g++``. The model was
reported as failing its test while nothing in it was wrong.

``pin_bioimageio_conda_env`` therefore caps an OPEN python bound below
``CUSTOM_ENV_PYTHON_CAP``. A bounded or pinned python is untouched, so those envs
keep their env-name hash and their cached build: asserted here on the exact list
the function assembles, which is what gets dumped and hashed.

Loaded with the same AST loader and ``BioimageioCondaEnv`` stub as
``test_custom_env_pydantic_pin.py``, so neither bioengine nor bioimageio is imported.
"""

import pathlib

import pytest

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "_pydantic_pin_helpers",
    pathlib.Path(__file__).with_name("test_custom_env_pydantic_pin.py"),
)
_h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_h)
_FakeEnv = _h._FakeEnv
_stub_bioimageio_conda_env = _h._stub_bioimageio_conda_env  # autouse fixture
ns = _h.ns  # fixture

APP = pathlib.Path(__file__).resolve().parents[3] / "apps" / "model-runner"


def _deps(result):
    return [d for d in result["dependencies"] if not isinstance(d, dict)]


def _pin(ns, deps):
    return ns["pin_bioimageio_conda_env"](_FakeEnv(deps), "0.11.0", "0.5.12.0")


def test_the_cap_is_the_measured_supported_minor(ns):
    assert ns["CUSTOM_ENV_PYTHON_CAP"] == "3.13"


def test_romantic_sheeps_open_bound_is_capped(ns):
    """The reported env, verbatim."""
    out = _pin(ns, ["python>=3.11", "pip", {"pip": ["cellpose==4.2.1.1"]}])
    assert "python>=3.11,<3.13" in _deps(out)
    assert "python>=3.11" not in _deps(out)


@pytest.mark.parametrize(
    "dep, expected",
    [
        ("python", "python<3.13"),
        ("python>=3.11", "python>=3.11,<3.13"),
        ("python>3.10", "python>3.10,<3.13"),
        ("conda-forge::python>=3.10", "conda-forge::python>=3.10,<3.13"),
        ("python!=3.12.0", "python!=3.12.0,<3.13"),
    ],
)
def test_open_bounds_are_capped(ns, dep, expected):
    deps, note = ns["cap_open_python"]([dep, "pip"])
    assert deps == [expected, "pip"]
    assert note and repr(dep) in note


@pytest.mark.parametrize(
    "dep",
    [
        "python=3.11",
        "python==3.10.4",
        "python 3.10.*",
        "python=3.9",
        "python<3.12",
        "python>=3.9,<3.12",
        "python>=3.9,<=3.11",
        "conda-forge::python=3.10",
        "python~=3.10",
    ],
)
def test_a_bounded_or_pinned_python_is_untouched(ns, dep):
    """These are the envs whose cached builds must survive: same list in, same
    list out, so the dump and the env-name hash cannot move."""
    before = [dep, "pip", "pytorch=2.1", {"pip": ["x==1"]}]
    out = _pin(ns, list(before))
    assert _deps(out) == [d for d in before if not isinstance(d, dict)]
    deps, note = ns["cap_open_python"]([dep, "pip"])
    assert deps == [dep, "pip"] and note is None


def test_a_floor_at_or_above_the_cap_is_left_alone(ns):
    """Capping python>=3.13 below 3.13 would make the env unsolvable."""
    for dep in ("python>=3.13", "python>=3.14"):
        deps, note = ns["cap_open_python"]([dep])
        assert deps == [dep] and note is None


def test_an_env_that_names_no_python_gets_a_capped_one(ns):
    """Its pip section pulls python in, and conda solves newest first."""
    out = _pin(ns, ["pip", "pytorch=2.1", {"pip": ["cellpose==4.2.1.1"]}])
    assert "python<3.13" in _deps(out)


def test_packages_named_like_python_are_not_python(ns):
    for dep in ("python-dateutil", "python_abi", "pythonnet>=3", "ipython"):
        deps, note = ns["cap_open_python"]([dep, "python=3.11"])
        assert deps == [dep, "python=3.11"] and note is None


def test_the_cap_runs_inside_the_pin_both_hash_sites_share():
    """Entry's ``_compute_conda_env_name`` and the RuntimeApp's ``get_conda_env``
    wrapper both hash what ``pin_bioimageio_conda_env`` returns, so a cap applied
    anywhere else would split the two hashes and no prebuilt env would be reused."""
    src = (APP / "runtime.py").read_text()
    start = src.index("def pin_bioimageio_conda_env(")
    body = src[start : src.index("\ndef ", start + 1)]
    assert "cap_open_python(" in body
    assert (
        "cap_open_python("
        not in (APP / "entry.py").read_text().split("def _python_cap_note")[0]
    )
