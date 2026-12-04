"""``pin_bioimageio_conda_env`` must pin core/spec — and must leave everything else alone.

An ``as-described`` custom env otherwise solves ``bioimageio.core>=0.9.4`` fresh from
conda-forge, so the harness a custom-env test runs under drifts from the RuntimeApp's
own core/spec. Pinning makes the two agree. The RuntimeApp (wrapping ``get_conda_env``)
and the EntryApp pre-build (``_compute_conda_env_name``) apply it identically and both
hash the result, so the pre-built env is reused instead of cold-rebuilt.

WHAT THIS FILE REPLACED, AND WHY THE SECOND HALF EXISTS
-------------------------------------------------------
This was ``test_custom_env_pydantic_pin.py``, which guarded a third pin:
``CUSTOM_ENV_PYDANTIC_PIN = "pydantic<2.14"``. ``bioimageio.spec`` 0.5.12.0 — the
version ``bioimageio.core==0.11.0`` required exactly — called a pydantic wrap handler
as ``handler(value, info)`` when that handler's second positional parameter is
``index_key``; pydantic tolerated it through 2.13.x and VALIDATES it from 2.14.0, so
format validation of any description carrying a packaged ``FileDescr`` died. Upstream
fixed the call site in spec 0.5.14.3 (``handler(value)``), and that fix became
reachable when this app moved to ``bioimageio.core`` 0.12.0, which pins
``bioimageio.spec==0.5.15.0``. The bound is therefore deleted.

Deleting a workaround needs a guard of its own, because "the pin is gone" and "the pin
was never reached" look the same from a passing suite. The second half below asserts
the REMOVAL behaviourally: a model's own pydantic constraint now survives untouched,
and nothing pydantic is injected. If someone reinstates the bound, those go red and
say why it was removed rather than leaving the next reader to re-derive it.

The requirements-file pins themselves are NOT asserted here — ``apps/model-runner/
test_runtime_requirements_pins.py`` compares all three environments, which is one more
than this file ever did.

The function under test is pulled out of ``runtime.py`` with the AST loader this
directory already uses, so none of bioengine, ray or bioimageio is imported. The one
thing that cannot be loaded that way is the ``BioimageioCondaEnv`` round-trip at the
end of the function, so a stub stands in and the assertions are made against the
dependency list the function builds.
"""

import ast
import pathlib
import sys
import types

import pytest

APP = pathlib.Path(__file__).resolve().parents[3] / "apps" / "model-runner"
RUNTIME = APP / "runtime.py"

CORE = "0.12.0"
SPEC = "0.5.15.0"


def _load(path, *names):
    """Exec just the named top-level defs/assignments out of ``path``."""
    tree = ast.parse(path.read_text())
    wanted = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in names for t in node.targets)
        )
    ]
    found = {n.name if hasattr(n, "name") else n.targets[0].id for n in wanted}
    if found != set(names):
        pytest.fail(f"missing {sorted(set(names) - found)} in {path.name}")
    ns = {"List": __import__("typing").List}
    exec(  # noqa: S102 — the house pattern in this directory
        compile(ast.Module(body=wanted, type_ignores=[]), str(path), "exec"), ns
    )
    return ns


@pytest.fixture(scope="module")
def ns():
    return _load(RUNTIME, "pin_bioimageio_conda_env")


@pytest.fixture(autouse=True)
def _stub_bioimageio_conda_env():
    """Stand in for ``bioimageio.spec.conda_env.BioimageioCondaEnv``.

    ``model_validate`` returns the dict unchanged so the test can read the dependency
    list the function actually assembled. Only the modules this import needs are
    inserted, and they are removed afterwards so nothing leaks into another test.
    """

    class _Stub:
        @staticmethod
        def model_validate(data):
            return data

    added = []
    for name, attrs in (
        ("bioimageio", {}),
        ("bioimageio.spec", {}),
        ("bioimageio.spec.conda_env", {"BioimageioCondaEnv": _Stub}),
    ):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(mod, k, v)
            sys.modules[name] = mod
            added.append(name)
    yield
    for name in reversed(added):
        del sys.modules[name]


class _FakeEnv:
    """The smallest thing ``pin_bioimageio_conda_env`` accepts."""

    def __init__(self, dependencies, name="sam"):
        self._data = {
            "name": name,
            "channels": ["conda-forge"],
            "dependencies": dependencies,
        }

    def model_dump(self, mode="python"):
        import copy

        return copy.deepcopy(self._data)


def _pip_of(result):
    """Return the pip list out of the dependency list the function built."""
    for dep in result["dependencies"]:
        if isinstance(dep, dict) and "pip" in dep:
            return dep["pip"]
    pytest.fail(f"no pip section in {result['dependencies']!r}")


def _conda_of(result):
    """The non-pip dependency entries."""
    return [
        d for d in result["dependencies"] if not (isinstance(d, dict) and "pip" in d)
    ]


def _pin(ns, dependencies):
    return ns["pin_bioimageio_conda_env"](_FakeEnv(dependencies), CORE, SPEC)


def _names_in(requirements):
    """Lowercased distribution names out of a list of requirement strings."""
    out = []
    for req in requirements:
        if not isinstance(req, str):
            continue
        name = req.split("::", 1)[-1].strip()
        for sep in (" ", "=", "<", ">", "!", "~", "["):
            name = name.split(sep, 1)[0]
        out.append(name.lower())
    return out


# ------------------------------------------------------- what the function must pin


def test_core_and_spec_are_pinned_even_when_the_model_never_mentions_them(ns):
    """``faithful-chicken``'s own environment.yaml is literally ``- micro_sam``.

    Nothing in it names bioimageio at all, and the solver would then take core from
    the ``>=0.9.4`` floor. The pins have to be ADDED, not merely rewritten.
    """
    pip = _pip_of(_pin(ns, ["micro_sam"]))
    assert f"bioimageio.core=={CORE}" in pip, pip
    assert f"bioimageio.spec=={SPEC}" in pip, pip


def test_a_conda_level_bioimageio_is_replaced_not_left_to_be_solved(ns):
    """A conda-level ``bioimageio.core`` would be solved by conda and would defeat
    the pip pin, so it must be dropped from the conda section entirely."""
    result = _pin(ns, ["micro_sam", "conda-forge::bioimageio.core", "bioimageio.spec"])
    assert "bioimageio.core" not in _names_in(_conda_of(result)), _conda_of(result)
    assert "bioimageio.spec" not in _names_in(_conda_of(result)), _conda_of(result)
    assert f"bioimageio.core=={CORE}" in _pip_of(result)


def test_a_pip_level_bioimageio_from_the_model_is_replaced(ns):
    """The model asking for a DIFFERENT core must not survive alongside the pin —
    two conflicting requirements in one pip section is an unsolvable env, and the
    harness version is the one that has to win."""
    pip = _pip_of(_pin(ns, ["micro_sam", {"pip": ["bioimageio.core==0.9.4"]}]))
    assert "bioimageio.core==0.9.4" not in pip, pip
    assert f"bioimageio.core=={CORE}" in pip, pip


def test_each_bioimageio_distribution_appears_exactly_once(ns):
    """Guards the replacement above against being an ADDITION."""
    pip = _pip_of(
        _pin(
            ns,
            [
                "bioimageio.core",
                {"pip": ["bioimageio.core==0.9.4", "bioimageio.spec>=0.5.0"]},
            ],
        )
    )
    names = _names_in(pip)
    for dist in ("bioimageio.core", "bioimageio.spec"):
        assert names.count(dist) == 1, f"{dist} appears {names.count(dist)}x in {pip}"


def test_the_env_name_is_dropped_so_the_hash_is_over_deps_alone(ns):
    """Two models declaring the same deps under different ``environment.yaml`` names
    must resolve to the same env and share it."""
    a = _pin(ns, ["micro_sam"])
    b = ns["pin_bioimageio_conda_env"](
        _FakeEnv(["micro_sam"], name="other"), CORE, SPEC
    )
    assert a["name"] is None and b["name"] is None
    assert a["dependencies"] == b["dependencies"]


def test_the_model_s_other_dependencies_are_untouched(ns):
    """THE CONTROL for every assertion above.

    If the function dropped or rewrote arbitrary deps, the tests above would still
    pass — they only ever look at bioimageio. This is what says the function is
    surgical rather than destructive.
    """
    deps = ["micro_sam", "conda-forge::numpy=1.26.4", "python=3.11", {"pip": ["torch"]}]
    result = _pin(ns, deps)
    assert "torch" in _pip_of(result), _pip_of(result)
    for kept in ("micro_sam", "conda-forge::numpy=1.26.4", "python=3.11"):
        assert kept in _conda_of(result), f"{kept} was dropped: {_conda_of(result)}"


# --------------------------------------- the pydantic bound is GONE, asserted as such


def test_the_harness_does_not_inject_a_pydantic_requirement(ns):
    """The removal of ``CUSTOM_ENV_PYDANTIC_PIN``, made mechanical.

    The bound existed because spec 0.5.12.0 crashed under pydantic 2.14+; core 0.12.0
    pins spec 0.5.15.0, which carries the upstream fix, so the workaround is not
    merely unnecessary — carrying it would cap pydantic for every custom env forever
    with no live reason, and the reason is the only thing that makes a cap reviewable.
    """
    result = _pin(ns, ["micro_sam"])
    assert "pydantic" not in _names_in(_pip_of(result)), _pip_of(result)
    assert "pydantic" not in _names_in(_conda_of(result)), _conda_of(result)


@pytest.mark.parametrize(
    "declared",
    ["pydantic", "pydantic>=2.11", "pydantic==2.14.3", "conda-forge::pydantic"],
)
def test_a_model_s_own_pydantic_constraint_now_survives(ns, declared):
    """A model that names pydantic keeps what it asked for.

    While the bound existed these were stripped and replaced. The model is entitled
    to its own constraint again; the harness has no stake in pydantic any more.
    """
    result = _pin(ns, ["micro_sam", declared])
    assert declared in _conda_of(result), (
        f"{declared!r} was stripped from the conda section: {_conda_of(result)}. "
        "The pydantic bound was deleted with core 0.12.0 — if it has been "
        "reinstated, say why in runtime.py rather than silently capping models."
    )


def test_a_pip_level_pydantic_from_the_model_also_survives(ns):
    """Same property on the other side of the dependency list."""
    pip = _pip_of(_pin(ns, ["micro_sam", {"pip": ["pydantic==2.14.3"]}]))
    assert "pydantic==2.14.3" in pip, pip


def test_the_survival_check_can_actually_fail(ns):
    """THE DISCRIMINATION CONTROL for the three assertions above.

    They assert that something is PRESENT, which is exactly the shape that passes
    when the helper is broken and sees everything. Drive the same ``_names_in``
    comparison with a dependency that is genuinely stripped — bioimageio.core is
    removed by design — and require it to come out absent.
    """
    result = _pin(ns, ["micro_sam", "pydantic==2.14.3", "conda-forge::bioimageio.core"])
    conda = _conda_of(result)
    assert "pydantic==2.14.3" in conda, conda
    assert "conda-forge::bioimageio.core" not in conda, (
        "the conda section kept a dependency the function is supposed to strip, so "
        "the survival assertions above would pass no matter what the function did"
    )


def test_the_deleted_pin_is_not_still_referenced_as_code(ns):
    """``CUSTOM_ENV_PYDANTIC_PIN`` must not come back as a live symbol.

    runtime.py still NAMES it, deliberately, in the prose explaining why it went —
    so that grepping the dead symbol lands on the explanation. That is a docstring,
    not an assignment, and the difference is what this asserts: parse the module and
    require no top-level binding of that name.
    """
    tree = ast.parse(RUNTIME.read_text())
    bound = {
        t.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name)
    }
    assert "CUSTOM_ENV_PYDANTIC_PIN" not in bound, (
        "CUSTOM_ENV_PYDANTIC_PIN is assigned again in runtime.py. It was removed "
        "because bioimageio.core 0.12.0 pins spec 0.5.15.0, which carries the "
        "upstream serializer fix the bound was working around."
    )
    # THE CONTROL: an absence check whose walk found nothing would also pass. Name
    # a constant that must be there, so an extraction that stopped working is red.
    assert "CONDA_IMPLEMENTATIONS" in bound, (
        f"the AST walk did not find CONDA_IMPLEMENTATIONS among {len(bound)} "
        "top-level bindings, so the absence assertion above measured nothing"
    )
