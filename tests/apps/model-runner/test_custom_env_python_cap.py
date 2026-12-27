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
    return ns["pin_bioimageio_conda_env"](_FakeEnv(deps), "0.11.0", "0.5.12.0", "m")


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
        # Review round 1 on row 1687: open forms that contain "<" or "~=" or a
        # bare major. Each solved to 3.15.3 uncapped (reviewer's builds and
        # dry-runs); the capped forms were dry-run solved to 3.12.16.
        ("python>=3.10,<4", "python>=3.10,<4,<3.13"),
        ("python~=3.10", "python>=3.10,<3.13"),
        ("python=3", "python=3,<3.13"),
        ("python 3.*", "python 3.*,<3.13"),
        ("python=*", "python<3.13"),
        ("python[version='>=3.11']", "python[version='>=3.11,<3.13']"),
    ],
)
def test_open_bounds_are_capped(ns, dep, expected):
    deps, note = ns["cap_open_python"]([dep, "pip"])
    assert deps == [expected, "pip"]
    assert note and "capped" in note


@pytest.mark.parametrize(
    "dep",
    [
        "python>=3.11",
        "python>=3.10,<4",
        "python~=3.10",
        "python=3",
        "python 3.*",
        "python=*",
        "python[version='>=3.11']",
        "python",
    ],
)
def test_the_capped_spec_admits_nothing_at_or_above_the_cap_and_something_below(
    ns, dep
):
    """The question the round-1 review asked: not "does it contain <", but
    "does it ADMIT a minor at or above the cap"."""
    (capped,) = ns["cap_open_python"]([dep])[0]
    name, spec, _ = ns["_python_dep_parts"](capped)
    above_before, _ = ns["_python_spec_admits_cap"](ns["_python_dep_parts"](dep)[1], 13)
    above, below = ns["_python_spec_admits_cap"](spec, 13)
    assert above_before is True
    assert above is False and below is True, (dep, capped)


@pytest.mark.parametrize(
    "dep",
    [
        "python=3.11",
        "python==3.10.4",
        "python 3.10.*",
        "python 3.10",
        "python=3.9",
        "python=3.12",
        "python==3.12.*",
        "python<3.12",
        "python>=3.9,<3.12",
        "python>=3.9,<=3.11",
        "conda-forge::python=3.10",
        "python~=3.10.0",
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


def test_a_floor_at_or_above_the_cap_is_left_alone_and_said_so(ns):
    """Lead ruling, row 1687: capping python>=3.13 below 3.13 would make the env
    unsolvable, so it is left as declared, and the note says why a build there
    may fail."""
    for dep in ("python>=3.13", "python>=3.14", "python>3.12.99"):
        deps, note = ns["cap_open_python"]([dep])
        assert deps == [dep]
        assert note and "at or above the supported cap" in note


@pytest.mark.parametrize("dep", ["python=3.13", "python=3.14", "python==3.13.2"])
def test_a_pin_at_or_above_the_cap_is_left_alone_and_called_a_pin(ns, dep):
    """Review round 2: these are pins, not minimums, and ==3.13.2 used to get no
    note at all because the probe grid only held patches 0, 5 and 99."""
    deps, note = ns["cap_open_python"]([dep])
    assert deps == [dep]
    assert note and "pins a python at or above the supported cap" in note


def test_a_minimum_at_or_above_the_cap_is_called_a_minimum(ns):
    deps, note = ns["cap_open_python"](["python>=3.13"])
    assert deps == ["python>=3.13"]
    assert "requests a minimum" in note


@pytest.mark.parametrize("dep", ["python=3.12|3.13", "python>=3.8|<3.0"])
def test_alternatives_are_left_alone_not_rewritten_into_an_unsolvable_spec(ns, dep):
    """Review round 2: "(=3.12|3.13),<3.13" is rejected by micromamba while the
    original solves, so a "|" spec is left as declared, with a note."""
    deps, note = ns["cap_open_python"]([dep, "pip"])
    assert deps == [dep, "pip"]
    assert note and "alternatives" in note


def test_an_upper_end_above_the_cap_is_capped(ns):
    """The CUSTOM_ENV_PYTHON_CAP comment says so: these change hash."""
    for dep, expected in (
        ("python>=3.10,<3.14", "python>=3.10,<3.14,<3.13"),
        ("python<=3.13", "python<=3.13,<3.13"),
    ):
        assert ns["cap_open_python"]([dep])[0] == [expected]


def test_an_unreadable_spec_is_left_alone(ns):
    deps, note = ns["cap_open_python"](["python>=3.1a", "pip"])
    assert deps == ["python>=3.1a", "pip"] and note is None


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
