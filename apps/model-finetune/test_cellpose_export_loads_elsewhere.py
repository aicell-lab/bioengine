"""An exported Cellpose package must load where this app is not.

For a month every export said READY and loaded nowhere else: the packaged model code
imported ``pool``, a module of this app, and the export tested the package inside the
app, where that module exists. It also declared a fixed output size, so that every
image above 256 px failed in the consumer.
"""

from __future__ import annotations

import ast
import json
import os
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

import export_worker_cellpose as worker

HERE = Path(__file__).parent


def _imports(path: Path) -> set:
    """Top-level names of every import in the file, inside functions too."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            found.add("." if node.level else node.module.split(".")[0])
    return found


def test_the_packaged_model_code_imports_NOTHING_of_this_app():
    own = {p.stem for p in HERE.glob("*.py")}
    imported = _imports(HERE / "cellpose_model.py")
    assert {"torch", "cellpose"} <= imported, "the scan sees the imports"
    assert not imported & (own | {"."})


def _rdf(monkeypatch) -> dict:
    """The description the exporter writes. It asks torch for nothing but its version."""
    fake = type(sys)("torch")
    fake.__version__ = "2.7.1"
    monkeypatch.setitem(sys.modules, "torch", fake)
    return worker._build_rdf("n", "d", None, "BSD-3-Clause", 30.0, None)


def _sizes(tensor) -> dict:
    return {a["id"]: a["size"] for a in tensor["axes"] if a.get("id")}


def test_the_package_takes_ANY_size_and_the_output_follows_the_input(monkeypatch):
    rdf = _rdf(monkeypatch)
    assert _sizes(rdf["inputs"][0]) == {
        "y": {"min": 16, "step": 1},
        "x": {"min": 16, "step": 1},
    }
    assert _sizes(rdf["outputs"][0]) == {
        "y": {"tensor_id": "input", "axis_id": "y"},
        "x": {"tensor_id": "input", "axis_id": "x"},
    }


# ── the check itself, against a stand-in for bioimageio ──────────────────────
# The CI image has no bioimageio. The stand-in does the one thing that matters
# here: it executes the package's model.py in the process that checks it.

STAND_IN = {
    "bioimageio/__init__.py": "",
    "bioimageio/core/__init__.py": """
        import importlib.util, os, types, numpy as np

        def _model(rdf):
            path = os.path.join(os.path.dirname(rdf), "model.py")
            spec = importlib.util.spec_from_file_location("packaged_model", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.run

        def test_model(rdf):
            out = _model(rdf)(np.zeros((1, 3, 256, 256)))
            status = "passed" if out is not None else "failed"
            row = types.SimpleNamespace(
                name="reproduce", status=status, errors=[types.SimpleNamespace(msg="WHY")]
            )
            return types.SimpleNamespace(
                status=status, details=[row], format=lambda: "the long report"
            )

        def load_model_description(rdf):
            return types.SimpleNamespace(rdf=rdf)

        class create_prediction_pipeline:
            def __init__(self, descr): self.run = _model(descr.rdf)
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def predict_sample_without_blocking(self, x):
                out = types.SimpleNamespace(data=self.run(x))
                return types.SimpleNamespace(members={"masks": out})
        """,
    "bioimageio/core/digest_spec.py": """
        def create_sample_for_model(descr, inputs, sample_id): return inputs
        """,
}

GOOD = "def run(x): return x[:, 0]"


@pytest.fixture()
def check(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    site = tmp_path / "site"
    for name, text in STAND_IN.items():
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_text(textwrap.dedent(text))
    # The app's folder is on the path too, as in the runtime that exports.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(HERE), str(site)]))
    package = tmp_path / "package"
    package.mkdir()

    def _run(model_code, shape=(256, 256), **declare):
        np.save(package / "input_sample.npy", np.ones((1, 3, *shape), "float32"))
        (package / "model.py").write_text(model_code)
        rdf = _rdf(monkeypatch)
        for tensor in rdf["inputs"] + rdf["outputs"]:
            for axis in tensor["axes"]:
                key = f"{tensor['id']}_{axis.get('id')}"
                axis["size"] = declare.get(key, axis.get("size"))
        (package / "rdf.yaml").write_text(yaml.safe_dump(rdf))
        return worker._check_outside_the_app(package / "rdf.yaml")

    return _run


def test_a_package_that_stands_alone_passes(check):
    assert check(GOOD).split()[:3] == ["OUTSIDE_OK", "320", "288"]


def test_a_LARGER_sample_is_tested_larger_still_and_not_square(check):
    assert check(GOOD, (512, 384)).split()[:3] == ["OUTSIDE_OK", "576", "416"]


def test_a_package_that_imports_an_APP_MODULE_is_refused(check):
    """The defect itself. The module exists beside this test and must not be found."""
    assert (HERE / "pool.py").exists()
    with pytest.raises(RuntimeError, match="No module named 'pool'"):
        check("def run(x):\n    import pool\n    return x[:, 0]")


def test_a_package_that_fails_on_a_LARGER_image_is_refused(check):
    with pytest.raises(RuntimeError, match="only 256"):
        check(
            "def run(x):\n"
            "    if x.shape[-1] != 256: raise ValueError('only 256')\n"
            "    return x[:, 0]"
        )


SAME = {"tensor_id": "input", "axis_id": "y"}


@pytest.mark.parametrize(
    "declare, named",
    [
        (
            dict.fromkeys(["input_y", "input_x", "masks_y", "masks_x"], 256),
            "y of 'input'",
        ),
        ({"input_y": 256}, "y of 'input' as 256"),
        ({"input_x": 256}, "x of 'input' as 256"),
        ({"masks_y": 256}, "y of 'masks' as 256"),
        ({"masks_x": 256}, "x of 'masks' as 256"),
        ({"input_y": {"min": 336, "step": 1}}, "y of 'input'"),
        ({"input_x": {"min": 16, "step": 32}}, "x of 'input'"),
        ({"masks_x": SAME}, "x of 'masks'"),
        ({"masks_y": {**SAME, "offset": 8}}, "y of 'masks'"),
    ],
)
def test_a_package_that_DECLARES_a_size_the_image_does_not_have_is_refused(
    check, declare, named
):
    """The second half of the defect. The network takes the image all the same, so
    only the declaration tells that a consumer will fail on it."""
    with pytest.raises(RuntimeError, match=f"the package declares {named}"):
        check(GOOD, **declare)


def test_an_output_of_ANOTHER_SIZE_is_refused(check):
    with pytest.raises(RuntimeError, match=r"320 x 288 px came back as \(1, 256, 256"):
        check("def run(x): return x[:, 0, :256, :256]")


def test_a_FAILED_test_model_is_refused_with_its_REASON(check):
    with pytest.raises(RuntimeError, match="reproduce: WHY"):
        check("def run(x): return None")


def test_a_check_that_CAN_see_the_app_refuses_to_pass(check, monkeypatch, tmp_path):
    copy = tmp_path / "copy_of_the_app"
    copy.mkdir()
    (copy / "pool.py").write_text("")
    path = os.environ["PYTHONPATH"]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(copy), path]))
    with pytest.raises(RuntimeError, match=r"can see the app's own modules \['pool'\]"):
        check(GOOD)


def test_the_check_leaves_NOTHING_in_the_package(check, tmp_path):
    check(GOOD)
    left = sorted(p.name for p in (tmp_path / "package").iterdir())
    assert left == ["input_sample.npy", "model.py", "rdf.yaml"]


def test_the_export_cannot_reach_READY_without_the_check():
    src = (HERE / "export_worker_cellpose.py").read_text()
    main = src[src.index("def main(") :]
    assert main.index("_check_outside_the_app(") < main.index("export_result.json")
    assert json.dumps("test_model_status") in main
