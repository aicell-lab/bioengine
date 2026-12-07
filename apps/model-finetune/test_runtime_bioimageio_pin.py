"""The micro-SAM runtime's bioimageio stack is capped, and loosening a cap is red.

Exporting a fine-tuned micro-SAM model stopped producing a package at all —
every image size, both of micro-sam's paths — when ``bioimageio.core`` 0.12.0
and the ``bioimageio.spec`` 0.5.15.0 it requires arrived in this app's runtime.
Neither is named by micro-sam's pins, so nothing in this repository chose them
and nothing recorded the upgrade. ``requirements-runtime.txt`` now caps all
three of ``bioimageio.core``, ``bioimageio.spec`` and ``pydantic``, and this
file is what makes removing one of them fail rather than ship.

--- what each arm here is for ---

The caps are asserted BEHAVIOURALLY, by asking each specifier whether it admits
a version, rather than by comparing the written string. So rewriting ``<0.12``
as ``<=0.11.99`` or ``==0.11.0`` still passes, while widening it to ``<0.13``
goes red — which is the distinction a string comparison cannot make and the only
one that matters.

Each cap is asserted in BOTH directions: it must exclude the version measured to
break the export, and it must still admit the version measured to export. A cap
that excluded everything would otherwise satisfy the first half while making the
runtime unresolvable.

The list these arms read is not re-parsed here. It is produced by calling
``runtime.py``'s own ``_read_pip``, lifted out with ``ast`` because importing
``runtime`` needs Ray. A cap written into a comment, or into the Cellpose
runtime's file instead, would pass a test that read the file itself and is
caught here, because what is asserted is the list the Ray deployment is handed.
"""

from __future__ import annotations

import ast
import pathlib

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

HERE = pathlib.Path(__file__).resolve().parent

#: The version measured to break the micro-SAM export, and the one measured to
#: export, for each capped distribution. The breaking versions are what the
#: unpinned resolve produced; the exporting ones are what the caps resolve to.
#:
#: ``pydantic`` is in this table for a reason that is easy to lose: capping
#: ``core`` and ``spec`` alone resolves ``pydantic`` 2.14.4, and spec 0.5.12.0
#: with that pydantic dies inside its own serializer before any validation
#: runs. The three caps are one decision, not three.
PINNED = {
    "bioimageio.core": {"breaks": "0.12.0", "exports": "0.11.0"},
    "bioimageio.spec": {"breaks": "0.5.15.0", "exports": "0.5.12.0"},
    "pydantic": {"breaks": "2.14.4", "exports": "2.13.5"},
}

#: The Cellpose runtime is a SEPARATE Ray deployment with its own pip list, and
#: it pins ``bioimageio.core`` itself. The caps above cannot reach it, which is
#: why the Cellpose export was never affected. Asserted so that "unifying" the
#: two requirement files is a deliberate act rather than a tidy-up.
CELLPOSE_PIN = "bioimageio.core==0.10.4"


def _read_pip_from_runtime(module: str, filename: str):
    """Call ``module``'s OWN ``_read_pip`` on ``filename``.

    Lifted with ``ast`` and executed rather than imported, because importing
    either runtime module needs Ray, and rather than reimplemented, because a
    second copy of the parse could agree with the test and disagree with the
    deployment.
    """
    source = (HERE / module).read_text()
    tree = ast.parse(source)
    fn = next(
        (
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_read_pip"
        ),
        None,
    )
    assert fn is not None, (
        f"{module} no longer defines a top-level _read_pip, so this test cannot "
        "assert the list the deployment is handed. Find what replaced it."
    )
    ns = {"Path": pathlib.Path, "List": list, "__file__": str(HERE / module)}
    exec(compile(ast.Module([fn], []), module, "exec"), ns)  # noqa: S102
    return ns["_read_pip"](filename)


@pytest.fixture(scope="module")
def entries():
    return _read_pip_from_runtime("runtime.py", "requirements-runtime.txt")


@pytest.fixture(scope="module")
def requirements(entries):
    out = {}
    for line in entries:
        try:
            req = Requirement(line)
        except Exception:
            continue  # a direct URL or VCS entry; none of the caps are those
        out[req.name.lower()] = req
    return out


def test_the_PIP_LIST_WAS_ACTUALLY_READ(entries, requirements):
    """THE CONTROL FOR THIS FILE.

    Every arm below is "this specifier excludes that version". An empty list
    makes the presence arms fail loudly, but a list that parsed to nothing would
    make a future `in` test vacuous, so the raw counts come first — the same
    reason a scan that never ran prints the same zero as a clean one.
    """
    assert len(entries) >= 10, f"only {len(entries)} pip entries read: {entries}"
    assert len(requirements) >= 5, f"only {len(requirements)} parsed: {entries}"
    assert "micro-sam" in requirements, (
        "micro-sam is not in the list this runtime installs, so _read_pip read "
        "the wrong file"
    )


@pytest.mark.parametrize("name", sorted(PINNED))
def test_the_cap_is_PRESENT_in_the_list_the_deployment_installs(requirements, name):
    assert name.lower() in requirements, (
        f"{name} is not capped in requirements-runtime.txt. It arrives "
        "transitively through micro-sam, so without a cap here the version is "
        "whatever resolves on the day — which is how every micro-SAM export "
        "stopped producing a package."
    )
    assert str(
        requirements[name.lower()].specifier
    ), f"{name} is listed with no version specifier at all, which pins nothing"


@pytest.mark.parametrize("name", sorted(PINNED))
def test_the_cap_EXCLUDES_the_version_that_breaks_the_export(requirements, name):
    bad = PINNED[name]["breaks"]
    spec = requirements[name.lower()].specifier
    assert not spec.contains(Version(bad), prereleases=True), (
        f"{name}{spec} admits {bad}, which is measured to break the micro-SAM "
        "export before any package file is written. Lifting this cap needs the "
        "upstream question in requirements-runtime.txt settled first."
    )


@pytest.mark.parametrize("name", sorted(PINNED))
def test_the_cap_still_ADMITS_the_version_that_exports(requirements, name):
    good = PINNED[name]["exports"]
    spec = requirements[name.lower()].specifier
    assert spec.contains(Version(good), prereleases=True), (
        f"{name}{spec} excludes {good}, the version this app is measured to "
        "export with. A cap that admits nothing workable is not safer than one "
        "that is too wide; it just fails at install time instead."
    )


def test_the_CELLPOSE_runtime_keeps_its_OWN_bioimageio_pin():
    """The caps above are scoped to one of this app's two runtimes.

    Each runtime is its own Ray deployment with its own ``runtime_env`` pip
    list, and each export subprocess runs inside its own replica, so nothing in
    ``requirements-runtime.txt`` reaches the Cellpose export. That is why
    Cellpose exports kept working throughout, and it is also the reason a
    Cellpose export passing says nothing about the micro-SAM one.
    """
    cellpose = _read_pip_from_runtime(
        "runtime_cellpose.py", "requirements-runtime-cellpose.txt"
    )
    assert CELLPOSE_PIN in cellpose, (
        f"the Cellpose runtime no longer pins {CELLPOSE_PIN}; it now installs "
        f"{[e for e in cellpose if 'bioimageio' in e]}. If the two runtimes are "
        "being brought onto one version, that is a decision about both exports "
        "and this test is where it is recorded."
    )
    assert not any(e.startswith("bioimageio.spec") for e in cellpose), (
        "the Cellpose list now names bioimageio.spec directly; the micro-SAM "
        "caps were deliberately not copied here"
    )
