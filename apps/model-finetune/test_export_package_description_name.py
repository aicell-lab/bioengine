"""A built micro-SAM package must be readable under the name it actually has.

WHICH NAME THAT IS DEPENDS ON THE BIOIMAGEIO STACK, and the two measurements
say opposite things on purpose:

* under the core 0.12.0 stack that broke the export, a completed CPU export of
  the automatic path held ``bioimageio.yaml``, ``cover.jpeg``,
  ``documentation.md``, ``environment.yaml``, ``predictor_adaptor.py``, the
  test tensors and both weight files -- and no ``rdf.yaml`` at all;
* under the capped stack this app now installs, both micro-sam paths wrote
  ``rdf.yaml`` and no ``bioimageio.yaml``.

Two of this worker's three readers hardcoded ``rdf.yaml`` -- the provenance
bake and the self-test gate -- so under the first stack an export that had
already SUCCEEDED was reported as ``FileNotFoundError`` on a file the package
never contained, with the built package sitting on disk beside it. The third
reader, the resume-checkpoint filename, already tried both names, so the file
disagreed with itself about what a package is called.

Under the caps those two readers would work, so this is NOT what keeps the
micro-SAM export alive today. What it does is make the readers independent of
the resolve: the caps are meant to be lifted, and lifting them moves the name
back. A reader pinned to whichever name happens to be current is a defect
waiting for the next upgrade.

All three now go through ``_rdf_path``, which accepts either name and refuses —
naming what the package does hold — when neither is there.

--- what each arm here is for ---

The arms drive ``export_worker``'s own helpers against packages built on disk,
one holding each of the two names. They need no imaging dependency: the only
third-party module involved is ``bioimageio.core``, and the gate arm replaces it
with a recorder so that what the gate was HANDED is the thing being asserted,
rather than whether a real validator liked it.

The refusal arm asserts both the stable code and that the message names a file
the package holds, because a bare ``FileNotFoundError`` on a hardcoded name is
exactly the failure this change removes, and a refusal that did not say what IS
there would be no easier to diagnose.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

import export_worker as ew

#: Both names a packaged description is known by. Parameterised rather than
#: looped inside one case so a regression names WHICH name broke.
NAMES = ["bioimageio.yaml", "rdf.yaml"]


def _package_with(tmp_path, name):
    pkg = tmp_path / "package"
    pkg.mkdir(parents=True)
    (pkg / name).write_text(
        "name: t\nweights:\n  pytorch_state_dict:\n    source: best.pt\n"
    )
    return pkg


def test_the_helper_under_test_is_the_one_the_worker_USES():
    """THE CONTROL. Every arm below calls a private helper by name, so a rename
    would make them all fail for the wrong reason, and a helper that existed but
    was called nowhere would make them all pass while the worker still hardcoded
    a filename. Assert the wiring first."""
    source = Path(ew.__file__).read_text()
    assert ew._RDF_NAMES == ("bioimageio.yaml", "rdf.yaml"), ew._RDF_NAMES
    assert source.count("_rdf_path(pkg_dir)") >= 3, (
        "fewer than three readers resolve the description through _rdf_path; "
        "one of them is back to assuming a filename"
    )
    assert (
        'pkg_dir / "rdf.yaml"' not in source
    ), "a reader still builds the description path by hardcoding rdf.yaml"


@pytest.mark.parametrize("name", NAMES)
def test_provenance_is_baked_under_either_description_name(tmp_path, name):
    pkg = _package_with(tmp_path, name)
    ew._bake_provenance(pkg, {"run": "r1"})
    import yaml

    baked = yaml.safe_load((pkg / name).read_text())
    assert baked["config"]["microsam_provenance"] == {"run": "r1"}


@pytest.mark.parametrize("name", NAMES)
def test_the_gate_reads_the_description_under_either_name(tmp_path, name, monkeypatch):
    pkg = _package_with(tmp_path, name)
    seen = {}

    core = types.ModuleType("bioimageio.core")

    def _test_model(path):
        seen["path"] = Path(path)
        return types.SimpleNamespace(status="passed", format=lambda: "")

    core.test_model = _test_model
    monkeypatch.setitem(sys.modules, "bioimageio.core", core)

    ew._test_model_gate(pkg)
    assert seen["path"] == pkg / name, (
        f"the gate was handed {seen.get('path')!r} rather than the description "
        "the package actually contains"
    )


def test_a_package_with_no_description_is_refused_and_says_what_is_there(tmp_path):
    pkg = tmp_path / "package"
    pkg.mkdir()
    (pkg / "weights.pt").write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="export_package_has_no_description"):
        ew._rdf_path(pkg)
    try:
        ew._rdf_path(pkg)
    except FileNotFoundError as exc:
        assert "weights.pt" in str(exc), (
            "the refusal does not name what the package holds, which is the "
            "whole reason it is easier to diagnose than a bare FileNotFoundError"
        )


def test_the_resume_filename_is_read_under_either_name_and_absent_is_not_fatal(
    tmp_path,
):
    for name in NAMES:
        pkg = _package_with(tmp_path / name, name)
        assert ew._resume_checkpoint_file(pkg) == "best.pt"

    empty = tmp_path / "empty" / "package"
    empty.mkdir(parents=True)
    assert ew._resume_checkpoint_file(empty) is None
