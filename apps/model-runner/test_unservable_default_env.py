"""A model this runner cannot serve must be refused UP FRONT, not crash in the
inference child after the queue wait.

``stupendous-sheep`` (MitoNet) is offered by ``search_models``, accepted by
``infer`` in 2.35 s, and then fails 14.4 s later with ``ModuleNotFoundError: No
module named 'empanada'`` — a package its own declared ``environment.yaml``
exists to supply, raised inside the inference child and wrapped in a
``RuntimeError`` whose stderr tail was truncated at 500 characters. The cause
is reachable only by someone who knows to go looking for it.

The reason the runner could not see it coming was a skip: the
default-environment inference check was recorded as ``{"status": "skipped"}``
for every model that declares its own conda environment, on the reasoning that
such a model "would fail on an import every time and report nothing about the
model". **Measured, that is false for 10 of the 12 such models in the
zoo** — four run in the default environment (``famous-fish``,
``happy-elephant``, ``merry-gorilla``, ``thoughtful-chipmunk``) and six more
have standard-environment reports from 2026-09-01 that passed. Only
``stupendous-sheep`` (empanada) and ``naked-rabbit`` (sam3) actually fail. So
the declaration predicts nothing about the default environment, and the one
check that would have told them apart was the one being skipped.

Three changes, and this module is one file because the refusal is only correct
if all three hold together:

* **D3** — the check runs in the DEFAULT environment for every model, a
  custom-environment one included, and is never recorded as skipped. It answers
  "can model-runner serve this model", which is a different question from "is
  this model sound" (a check in the model's declared environment) and stays a
  different field.
* **D1** — for published reports that predate D3 and still read ``skipped``,
  the first ``infer`` that dies on a missing dependency is recorded against the
  model AND its package version, and later calls are refused up front with that
  recorded reason. Keyed on the version so a re-upload clears it with nothing
  having to delete anything.
* **the claim** — "the model declares its own environment" is decided from the
  RDF's ``dependencies``, never from the caller's ``custom_environment`` flag.
  The refusal message says this to the user, so two implementations of the
  predicate is two chances to tell them something false.

The fail-open controls are not optional here. A refusal that fires on a guess
withholds work the runner would have completed, which is worse than the slow
failure it replaces — so an unreadable RDF, an unreachable report, a corrupt
record file, an uncached package and a failure that is not a dependency error
each have an arm proving the job is queued exactly as before.

Plain pytest: no Ray, no network, no GPU, no conda, no subprocess.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
import yaml

import entry
import runtime

_ENTRY_CLS = entry.EntryDeployment.func_or_class
_RUNTIME_CLS = runtime.RuntimeDeployment.func_or_class


def _method_of(cls, name: str, instance):
    return getattr(cls, name).__get__(instance)


# The two failures this work exists for, verbatim from the live runs.
_EMPANADA_TAIL = (
    "Inference child failed to load model (stderr tail: Traceback (most recent "
    'call last):\n  File "/tmp/infer_2d_ab12.py", line 602, in '
    "_build_mitonet_v1\n    import empanada.models.quantization as "
    "empanada_quant\nModuleNotFoundError: No module named 'empanada')"
)
_SAM3_TAIL = "ModuleNotFoundError: No module named 'sam3'"
# The SAME failure as above, as it actually reaches ``_execute_infer``: the
# inference child's wrapper folds its whole stderr tail into one
# ``RuntimeError`` message, so the marker is mid-string and ``startswith`` on
# the lines finds nothing. This is the shape the live run produced; the two
# above read more cleanly than the thing being classified, which is why both
# are here.
_FOLDED_TAIL = (
    "RuntimeError: Inference child failed to load model (stderr tail: "
    "...  import empanada.models.quantization as empanada_quant "
    "ModuleNotFoundError: No module named 'empanada')"
)


# --- RDFs -------------------------------------------------------------------


def _write_rdf(
    tmp_path: Path, *, declares_env: bool, dialect: str = "v0_5", name: str = "rdf.yaml"
) -> Path:
    """A minimal RDF, enough for the declaration predicate.

    Both spec dialects, because 9 of the zoo's models — ``stupendous-sheep``
    among them — write the declaration as a v0.4 ``"<manager>:<path>"`` string
    rather than as a v0.5 mapping.
    """
    rdf: Dict[str, Any] = {
        "type": "model",
        "name": "harness-model",
        "weights": {"pytorch_state_dict": {"source": "weights.pt"}},
    }
    if declares_env:
        if dialect == "v0_5":
            rdf["weights"]["pytorch_state_dict"]["dependencies"] = {
                "source": "environment.yaml"
            }
        else:
            rdf["weights"]["pytorch_state_dict"][
                "dependencies"
            ] = "conda:environment.yaml"
    path = tmp_path / name
    path.write_text(yaml.safe_dump(rdf))
    return path


def _rdf_dict(*, declares_env: bool, dialect: str = "v0_5") -> dict:
    rdf: Dict[str, Any] = {
        "type": "model",
        "weights": {"pytorch_state_dict": {"source": "weights.pt"}},
    }
    if declares_env:
        rdf["weights"]["pytorch_state_dict"]["dependencies"] = (
            {"source": "environment.yaml"}
            if dialect == "v0_5"
            else "conda:environment.yaml"
        )
    return rdf


# ============================================================================
# The predicate: whether the model declares its own environment
# ============================================================================


# (label, rdf, expected)
_DECLARATION_TABLE = [
    ("v0.5 mapping", _rdf_dict(declares_env=True), True),
    ("v0.4 string", _rdf_dict(declares_env=True, dialect="v0_4"), True),
    ("no dependencies", _rdf_dict(declares_env=False), False),
    (
        "bare 'conda:'",
        {"weights": {"pytorch_state_dict": {"dependencies": "conda:"}}},
        False,
    ),
    (
        "mapping with no source",
        {"weights": {"p": {"dependencies": {"sha256": "x"}}}},
        False,
    ),
    ("weights is a list", {"weights": [{"dependencies": {"source": "e.yaml"}}]}, False),
    ("no weights at all", {"type": "model"}, False),
    ("empty rdf", {}, False),
]


@pytest.mark.parametrize(
    "label,rdf,expected", _DECLARATION_TABLE, ids=[r[0] for r in _DECLARATION_TABLE]
)
def test_the_declaration_is_read_off_the_rdf(label, rdf, expected):
    assert runtime.rdf_declares_own_environment(rdf) is expected


def test_an_unreadable_rdf_is_not_accused_of_declaring_anything(tmp_path):
    """Fails open in the direction that does not generate a false claim: a
    model whose RDF cannot be read is not told it declares an environment."""
    assert (
        runtime.model_declares_own_environment(str(tmp_path / "absent.yaml")) is False
    )
    broken = tmp_path / "broken.yaml"
    broken.write_text("{[not: yaml")
    assert runtime.model_declares_own_environment(str(broken)) is False


def test_whether_a_model_declares_its_own_environment_has_one_definition(tmp_path):
    """The conda pre-build, the report field and the refusal must answer this
    identically, because the refusal TELLS the user the answer.

    Two implementations is how the report came to assert "model declares its
    own environment" for whatever the caller happened to pass a flag for. So
    the entry-side accessor is checked to BE the runtime definition, not merely
    to agree with it on the cases someone thought of.
    """
    for i, (label, rdf, expected) in enumerate(_DECLARATION_TABLE):
        path = tmp_path / f"rdf-{i}.yaml"
        path.write_text(yaml.safe_dump(rdf))
        entry_answer = _ENTRY_CLS._model_declares_custom_env(str(path))
        runtime_answer = runtime.model_declares_own_environment(str(path))
        assert entry_answer is runtime_answer is expected, label

    # ... and it is the SAME code, not a second copy that happens to agree.
    seen: List[dict] = []

    def _spy(rdf):
        seen.append(rdf)
        return True

    original = runtime.rdf_declares_own_environment
    runtime.rdf_declares_own_environment = _spy
    try:
        path = tmp_path / "spy.yaml"
        path.write_text(yaml.safe_dump(_rdf_dict(declares_env=False)))
        assert _ENTRY_CLS._model_declares_custom_env(str(path)) is True
    finally:
        runtime.rdf_declares_own_environment = original
    assert len(seen) == 1, "the entry-side accessor does not route to runtime's"


# ============================================================================
# D3 — the default-environment check runs for a custom-environment model too
# ============================================================================


class _RuntimeHarness:
    """A stand-in RuntimeDeployment carrying only what ``test`` reads.

    ``test`` itself is the real method; only the two child runs are stubbed, so
    which of them is called, with what, and what lands in the report is the
    thing under test.
    """

    def __init__(self, *, smoke: Optional[dict] = None) -> None:
        self._gpu_lock = runtime.Turns()
        self._warm = None
        self.smoke_calls: List[str] = []
        self.test_calls: List[tuple] = []
        self.smoke_envs: List[Optional[str]] = []
        self.venv_builds: List[tuple] = []
        self._smoke_result = smoke or {"status": "passed", "error": None}
        self.test = _method_of(_RUNTIME_CLS, "test", self)
        # No GPU here, so the real GPU checks have nothing to report.
        self._gpu_unusable = None
        self._part = None
        for name in (
            "_raise_if_condemned",
            "_raise_if_gpu_unusable",
            "_write_board",
        ):
            setattr(self, name, _method_of(_RUNTIME_CLS, name, self))

    def _get_memory_usage(self):
        return 0, 0

    def _evict_warm(self):
        return None

    def _get_accelerator_name(self):
        return None

    def _test(self, rdf_path: str, custom_environment: bool = False) -> dict:
        self.test_calls.append((rdf_path, custom_environment))
        return {"name": "bioimageio validation", "status": "passed"}

    def _run_inference_smoke_test(
        self, rdf_path: str, python_env: Optional[str] = None
    ) -> dict:
        self.smoke_calls.append(rdf_path)
        self.smoke_envs.append(python_env)
        return dict(self._smoke_result)

    def _ensure_alt_venv(self, name: str) -> str:
        # Records whether the GPU lock was held while the venv was built: a
        # multi-gigabyte build must not hold the card, exactly as in infer.
        self.venv_builds.append((name, self._gpu_lock.locked()))
        return f"/venvs/{name}/bin/python"


def _run_runtime_test(
    harness, rdf_path: Path, *, custom_environment: bool, python_env=None
) -> dict:
    kwargs = {"rdf_path": str(rdf_path), "custom_environment": custom_environment}
    if python_env is not None:
        kwargs["python_env"] = python_env
    return asyncio.run(harness.test(**kwargs))


def test_the_smoke_test_runs_in_the_venv_infer_serves_the_model_in(tmp_path):
    """Live D3 run on #1102: famous-fish (a Cellpose-3 model infer serves in
    the cellpose3 venv) failed the smoke test under the runtime's own venv with
    "ImportError: Failed to import model.py". The check has to measure the
    interpreter infer uses, or it records a failure infer never has."""
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _RuntimeHarness()
    _run_runtime_test(harness, rdf, custom_environment=True, python_env="cellpose3")

    assert harness.smoke_envs == ["cellpose3"]
    # Built once, before the GPU lock was taken.
    assert harness.venv_builds == [("cellpose3", False)]


def test_a_model_infer_serves_in_the_runtime_venv_builds_nothing(tmp_path):
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _RuntimeHarness()
    _run_runtime_test(harness, rdf, custom_environment=True)

    assert harness.smoke_envs == [None]
    assert harness.venv_builds == []


# A pip failure whose stderr carries a dependency marker, as a failed sdist
# build does. Review round 3 on #1102 used exactly this text.
_BUILD_FAILURE = (
    "building the cellpose3 inference venv failed: "
    "ModuleNotFoundError: No module named 'setuptools'"
)


def test_a_failed_venv_build_skips_the_smoke_test_and_records_it_as_not_run(
    tmp_path,
):
    """Review round 3 on #1102: a failed pre-lock build used to be retried by
    the smoke test, under the GPU lock. Now the smoke test is not run at all,
    and the build is attempted exactly once, outside the lock."""
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _RuntimeHarness()
    builds = []

    def _boom(name):
        builds.append((name, harness._gpu_lock.locked()))
        raise RuntimeError(_BUILD_FAILURE)

    harness._ensure_alt_venv = _boom
    report = _run_runtime_test(
        harness, rdf, custom_environment=True, python_env="cellpose3"
    )

    assert harness.smoke_envs == []
    assert builds == [("cellpose3", False)]
    check = report["inference_check"]
    assert check["status"] == "failed"
    assert "not run" in check["error"]


class _RealSmokeRuntimeHarness(_RuntimeHarness):
    """``test``, ``_run_inference_smoke_test`` and ``_interpreter`` are all the
    real methods; only the venv build is stubbed. This is the reviewer's round-3
    probe: the plain harness stubs the smoke test, which is why it could not see
    the retry under the lock."""

    def __init__(self) -> None:
        super().__init__()
        self.builds: List[tuple] = []
        self._run_inference_smoke_test = _method_of(
            _RUNTIME_CLS, "_run_inference_smoke_test", self
        )
        self._interpreter = _method_of(_RUNTIME_CLS, "_interpreter", self)
        self._inference_child_env = _method_of(
            _RUNTIME_CLS, "_inference_child_env", self
        )

    def _ensure_nodeps_overlay(self):
        return None

    def _ensure_alt_venv(self, name: str) -> str:
        self.builds.append((name, self._gpu_lock.locked()))
        raise RuntimeError(_BUILD_FAILURE)

    def _safe_subprocess_env(self) -> dict:
        return {}


def test_a_failed_venv_build_is_never_retried_under_the_gpu_lock(tmp_path):
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _RealSmokeRuntimeHarness()
    _run_runtime_test(harness, rdf, custom_environment=True, python_env="cellpose3")

    assert [locked for _, locked in harness.builds] == [False]


def test_a_venv_build_failure_is_not_published_as_a_dependency_error(tmp_path):
    """The build error's text can contain a dependency marker. If it reached
    ``inference_check``, the report path would refuse ``infer`` for the model
    for everyone, naming a missing module the runtime does not lack."""
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _RealSmokeRuntimeHarness()
    report = _run_runtime_test(
        harness, rdf, custom_environment=True, python_env="cellpose3"
    )

    error = report["inference_check"]["error"]
    assert _entry_fn("_dependency_error_in")(_BUILD_FAILURE) is not None  # control
    assert _entry_fn("_dependency_error_in")(error) is None


class _SmokeHarness:
    """The real ``_run_inference_smoke_test`` and ``_interpreter``; only the
    venv build and the child process are stubbed."""

    def __init__(self) -> None:
        self._gpu_look = lambda: None
        self.built: List[str] = []
        self._run_inference_smoke_test = _method_of(
            _RUNTIME_CLS, "_run_inference_smoke_test", self
        )
        self._interpreter = _method_of(_RUNTIME_CLS, "_interpreter", self)
        self._inference_child_env = _method_of(
            _RUNTIME_CLS, "_inference_child_env", self
        )

    def _ensure_nodeps_overlay(self):
        return None

    def _ensure_alt_venv(self, name: str) -> str:
        self.built.append(name)
        return f"/venvs/{name}/bin/python"

    def _safe_subprocess_env(self) -> dict:
        return {}


@pytest.mark.parametrize("python_env", [None, "cellpose3"])
def test_the_smoke_child_is_launched_under_that_interpreter(
    tmp_path, monkeypatch, python_env
):
    import subprocess
    import sys

    launched: List[list] = []

    def _fake_run(program, cmd, env, read=(), timeout=None):
        launched.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="SMOKE_OK\n", stderr="")

    monkeypatch.setattr(runtime._ModelProgram, "run", _fake_run)
    monkeypatch.setattr(runtime, "may_run", lambda model: True)
    harness = _SmokeHarness()
    result = harness._run_inference_smoke_test(str(tmp_path / "rdf.yaml"), python_env)

    assert result == {"status": "passed", "error": None}
    assert len(launched) == 1
    expected = sys.executable if python_env is None else "/venvs/cellpose3/bin/python"
    assert launched[0][0] == expected
    assert harness.built == ([] if python_env is None else ["cellpose3"])


def test_a_custom_environment_test_still_checks_the_default_environment(tmp_path):
    """The D3 arm. This is what was skipped, and the skip is why the runner
    could offer a model it cannot serve."""
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _RuntimeHarness()
    report = _run_runtime_test(harness, rdf, custom_environment=True)

    assert harness.smoke_calls == [str(rdf)]
    assert report["inference_check"] == {"status": "passed", "error": None}


def test_the_default_environment_check_is_never_recorded_as_skipped(tmp_path):
    """Both modes, both RDF shapes: nothing writes ``skipped`` any more.

    Kept separate from the arm above because "it ran" and "it is not reported
    as skipped" came apart once already — the skip wrote its reason into
    ``error``, which the website renders, so a report could carry a plausible
    message about a measurement that never happened.
    """
    for declares_env in (True, False):
        for custom_environment in (True, False):
            rdf = _write_rdf(
                tmp_path,
                declares_env=declares_env,
                name=f"rdf-{declares_env}-{custom_environment}.yaml",
            )
            harness = _RuntimeHarness()
            report = _run_runtime_test(
                harness, rdf, custom_environment=custom_environment
            )
            check = report["inference_check"]
            assert check["status"] != "skipped", (declares_env, custom_environment)
            assert harness.smoke_calls == [str(rdf)]


def test_a_failing_default_environment_check_is_recorded_as_failed(tmp_path):
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _RuntimeHarness(smoke={"status": "failed", "error": _SAM3_TAIL})
    report = _run_runtime_test(harness, rdf, custom_environment=True)
    assert report["inference_check"]["status"] == "failed"
    assert "sam3" in report["inference_check"]["error"]


def test_the_report_claims_the_declaration_from_the_rdf_not_from_the_flag(tmp_path):
    """The flag-vs-model arm.

    A model declaring NO dependency file, tested with ``custom_environment=True``,
    must not have a report asserting that it declares its own environment — and
    one that DOES declare must say so even when tested with the flag off. The
    two coincided across all 12 live models, so the defect was latent; it
    becomes a false public claim the first time they diverge.
    """
    plain = _write_rdf(tmp_path, declares_env=False, name="plain.yaml")
    report = _run_runtime_test(_RuntimeHarness(), plain, custom_environment=True)
    assert report["declares_own_environment"] is False

    declaring = _write_rdf(tmp_path, declares_env=True, name="declaring.yaml")
    report = _run_runtime_test(_RuntimeHarness(), declaring, custom_environment=False)
    assert report["declares_own_environment"] is True


# ============================================================================
# The dependency-error classifier
# ============================================================================


def test_the_dependency_error_is_found_in_both_shapes():
    """A real traceback puts it on its own last line; the inference child's
    wrapper folds its stderr tail onto one. Both occur live."""
    assert (
        _entry_fn("_dependency_error_in")(_SAM3_TAIL)
        == "ModuleNotFoundError: No module named 'sam3'"
    )
    found = _entry_fn("_dependency_error_in")(_EMPANADA_TAIL)
    assert found is not None and "empanada" in found
    # The FOLDED shape, which is the one that actually arrives: no newline, so
    # the per-line branch above finds nothing and the scan has to. Without this
    # case the live error is the one the classifier misses.
    assert "\n" not in _FOLDED_TAIL, "the folded sample must have no newline"
    folded = _entry_fn("_dependency_error_in")(_FOLDED_TAIL)
    assert folded is not None, "the folded shape was not classified at all"
    assert folded.startswith("ModuleNotFoundError: No module named 'empanada'")
    # It stops at the error, not at the end of the wrapper's parenthesis.
    assert "stderr tail" not in folded


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB",
        "ValueError: Input shape (1, 1, 1000, 1000) does not fit the model",
        "TimeoutError: inference smoke test timed out",
        "RuntimeError: Inference child exited with signal 9",
    ],
)
def test_a_failure_that_is_not_a_dependency_error_is_not_classified_as_one(text):
    """The classifier must be narrow. A false positive refuses a working model
    until it is re-uploaded; a miss costs one slow failure."""
    assert _entry_fn("_dependency_error_in")(text) is None


def test_the_quoted_error_is_bounded():
    """It quotes the error, not 800 characters of folded traceback."""
    long_tail = "ImportError: " + ("x" * 5000)
    found = _entry_fn("_dependency_error_in")(long_tail)
    assert found is not None
    assert len(found) <= entry._DEPENDENCY_ERROR_MAX_CHARS


def _entry_fn(name: str):
    return getattr(entry, name)


# ============================================================================
# The refusal message
# ============================================================================


def test_the_refusal_names_all_four_things_a_user_needs():
    """An opaque crash 14-38 s in is what this replaces, so a refusal missing
    any of the four puts the user back where they started with a faster error:
    the model declares its own environment, infer serves in the default one,
    the error actually observed, and the supported way to exercise it anyway.
    """
    message = entry._unservable_environment_refusal(
        "stupendous-sheep", "ModuleNotFoundError: No module named 'empanada'"
    )
    assert "declares its own" in message
    assert "DEFAULT environment" in message
    assert "No module named 'empanada'" in message
    assert "custom_environment=True" in message
    assert "stupendous-sheep" in message


# ============================================================================
# D1 — learn from the first failure, refuse the next call
# ============================================================================


class _Package:
    def __init__(self, source: Path, remote_modified: float) -> None:
        self.source = str(source)
        self.package_path = source.parent
        self.latest_remote_modified = remote_modified

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _ModelCache:
    """The slice of the model cache these paths touch.

    It keeps the two versions a real cache has APART, because finding 1 of
    review round 1 lived in the gap between them: ``remote_modified`` is what
    the server publishes now (moved by a re-upload), ``local_modified`` is the
    ``.file_metadata.json`` on disk (moved ONLY by a download). A stub that
    answered both from one dict could not tell a check of the published
    version from a check of a stale cached one.
    """

    def __init__(self, cache_dir: Path, package: Optional[_Package]) -> None:
        self.cache_dir = cache_dir
        self._package = package
        self.remote_modified: Dict[str, float] = {}
        self.local_modified: Dict[str, float] = {}
        self.remote_reads: List[str] = []
        self.remote_error: Optional[Exception] = None

    async def get_model_package(self, **kwargs):
        if self._package is None:
            raise RuntimeError("no package")
        return self._package

    async def _get_latest_remote_modified_time(self, package_path: Path) -> float:
        return self.local_modified.get(package_path.name, 0.0)

    async def remote_package_version(self, model_id: str) -> float:
        self.remote_reads.append(model_id)
        if self.remote_error is not None:
            raise self.remote_error
        return self.remote_modified.get(model_id, 0.0)


class _EntryHarness:
    """A stand-in EntryDeployment carrying only what the refusal and the record
    touch. Every decision runs as the real bound method."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        package: Optional[_Package] = None,
        published_report: Optional[dict] = None,
    ) -> None:
        home = tmp_path / "home"
        home.mkdir(exist_ok=True)
        self._unservable_path = home / _ENTRY_CLS._UNSERVABLE_FILE_NAME
        self._inference_check_memo: Dict[str, tuple] = {}
        self.model_cache = _ModelCache(tmp_path / "models", package)
        self.published_report = published_report
        self.report_reads: List[str] = []

        for const in (
            "_UNSERVABLE_FILE_NAME",
            "_UNSERVABLE_RECORD_LIMIT",
            "_INFERENCE_CHECK_MEMO_TTL_S",
            "_MODELS_WORKSPACE",
        ):
            setattr(self, const, getattr(_ENTRY_CLS, const))

        for name in (
            "_load_unservable_records",
            "_write_unservable_record",
            "_published_remote_modified",
            "_published_inference_check",
            "_unservable_environment_error",
            "_note_unservable_environment",
            "_normalize_model_id",
        ):
            setattr(self, name, _method_of(_ENTRY_CLS, name, self))

    async def _read_published_report(self, model_alias: str, stage: bool):
        self.report_reads.append(model_alias)
        return self.published_report


def test_a_dependency_failure_on_a_custom_environment_model_is_recorded(tmp_path):
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _EntryHarness(tmp_path)
    asyncio.run(
        harness._note_unservable_environment(
            "stupendous-sheep", str(rdf), 1_700_000_000.0, _EMPANADA_TAIL
        )
    )
    records = json.loads(harness._unservable_path.read_text())
    assert "stupendous-sheep" in records
    assert records["stupendous-sheep"]["latest_remote_modified"] == 1_700_000_000.0
    assert "empanada" in records["stupendous-sheep"]["error"]


def test_a_recorded_failure_refuses_the_next_call_up_front(tmp_path):
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _EntryHarness(tmp_path)
    harness.model_cache.remote_modified["stupendous-sheep"] = 1_700_000_000.0
    asyncio.run(
        harness._note_unservable_environment(
            "stupendous-sheep", str(rdf), 1_700_000_000.0, _EMPANADA_TAIL
        )
    )
    error = asyncio.run(
        harness._unservable_environment_error(
            "stupendous-sheep", _rdf_dict(declares_env=True)
        )
    )
    assert error is not None
    assert "empanada" in error
    assert "custom_environment=True" in error


def test_a_re_upload_clears_the_record(tmp_path):
    """Keyed on the model AND its version, so a new upload gets a fresh chance
    without anything having to delete the record."""
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _EntryHarness(tmp_path)
    asyncio.run(
        harness._note_unservable_environment(
            "stupendous-sheep", str(rdf), 1_700_000_000.0, _EMPANADA_TAIL
        )
    )
    # The package on disk is now a NEWER upload.
    harness.model_cache.remote_modified["stupendous-sheep"] = 1_800_000_000.0
    assert (
        asyncio.run(
            harness._unservable_environment_error(
                "stupendous-sheep", _rdf_dict(declares_env=True)
            )
        )
        is None
    )
    # Control: the same harness DOES refuse the version it recorded, so the
    # None above is the version check and not a broken lookup.
    harness.model_cache.remote_modified["stupendous-sheep"] = 1_700_000_000.0
    assert (
        asyncio.run(
            harness._unservable_environment_error(
                "stupendous-sheep", _rdf_dict(declares_env=True)
            )
        )
        is not None
    )


def test_a_record_from_another_runner_version_does_not_refuse(tmp_path, monkeypatch):
    """Row 1651: HOME outlives a redeploy, so a record learned before a fix
    that supplies the missing module refused the model for ever on the fixed
    runner. The record is keyed on the runner version that learned it."""
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _EntryHarness(tmp_path)
    harness.model_cache.remote_modified["stupendous-sheep"] = 1_700_000_000.0
    monkeypatch.setenv("HYPHA_ARTIFACT_VERSION", "2.11.29")
    asyncio.run(
        harness._note_unservable_environment(
            "stupendous-sheep", str(rdf), 1_700_000_000.0, _EMPANADA_TAIL
        )
    )
    records = json.loads(harness._unservable_path.read_text())
    assert records["stupendous-sheep"]["runner_version"] == "2.11.29"

    def refusal():
        return asyncio.run(
            harness._unservable_environment_error(
                "stupendous-sheep", _rdf_dict(declares_env=True)
            )
        )

    # Control: the version that learned it still refuses.
    assert refusal() is not None
    monkeypatch.setenv("HYPHA_ARTIFACT_VERSION", "2.11.30")
    assert refusal() is None


def test_a_record_written_before_the_version_field_does_not_refuse(
    tmp_path, monkeypatch
):
    """Production HOMEs hold records with no ``runner_version``. They were
    learned by an older runner, so on a runner that knows its version they
    are not acted on."""
    harness = _EntryHarness(tmp_path)
    harness.model_cache.remote_modified["stupendous-sheep"] = 1_700_000_000.0
    harness._unservable_path.write_text(
        json.dumps(
            {
                "stupendous-sheep": {
                    "latest_remote_modified": 1_700_000_000.0,
                    "error": "ModuleNotFoundError: No module named 'empanada'",
                    "recorded_at": 1.0,
                }
            }
        )
    )
    monkeypatch.setenv("HYPHA_ARTIFACT_VERSION", "2.11.30")
    assert (
        asyncio.run(
            harness._unservable_environment_error(
                "stupendous-sheep", _rdf_dict(declares_env=True)
            )
        )
        is None
    )


def test_a_failure_that_is_not_a_dependency_error_is_not_recorded(tmp_path):
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _EntryHarness(tmp_path)
    asyncio.run(
        harness._note_unservable_environment(
            "famous-fish",
            str(rdf),
            1_700_000_000.0,
            "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB",
        )
    )
    assert not harness._unservable_path.exists()


def test_a_model_that_declares_no_environment_is_never_recorded(tmp_path):
    """Bounds the blast radius AND keeps the message honest: the refusal tells
    the user their model declares an environment this runner does not serve in,
    so a model that declares nothing must never acquire that record — however
    its run failed."""
    rdf = _write_rdf(tmp_path, declares_env=False)
    harness = _EntryHarness(tmp_path)
    asyncio.run(
        harness._note_unservable_environment(
            "affable-shark", str(rdf), 1_700_000_000.0, _SAM3_TAIL
        )
    )
    assert not harness._unservable_path.exists()


def test_a_model_that_declares_no_environment_is_never_refused(tmp_path):
    """The same gate on the read side. A record cannot be acted on for a model
    whose RDF says it declares nothing — even if one somehow exists."""
    harness = _EntryHarness(tmp_path)
    harness._unservable_path.write_text(
        json.dumps(
            {
                "affable-shark": {
                    "latest_remote_modified": 1_700_000_000.0,
                    "error": _SAM3_TAIL,
                    "recorded_at": 1_700_000_000.0,
                }
            }
        )
    )
    harness.model_cache.remote_modified["affable-shark"] = 1_700_000_000.0
    assert (
        asyncio.run(
            harness._unservable_environment_error(
                "affable-shark", _rdf_dict(declares_env=False)
            )
        )
        is None
    )


def test_an_unknown_published_version_is_not_refused_from_a_record(tmp_path):
    """``0.0`` means "no version known", not a version. Acting on a record
    whose key cannot be compared would refuse a model on the strength of a
    failure that may have been about a different upload."""
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _EntryHarness(tmp_path)
    asyncio.run(
        harness._note_unservable_environment(
            "stupendous-sheep", str(rdf), 1_700_000_000.0, _EMPANADA_TAIL
        )
    )
    # No entry in ``remote_modified`` -> the server's version is unknown.
    assert (
        asyncio.run(
            harness._unservable_environment_error(
                "stupendous-sheep", _rdf_dict(declares_env=True)
            )
        )
        is None
    )


def test_a_record_keyed_to_an_unknown_version_cannot_match(tmp_path):
    """The guard above has to be its own check, not a consequence of the
    version comparison.

    ``0.0 != 0.0`` is False, so a record whose key is "unknown" would MATCH
    every model whose package the cache cannot version — the broadest possible
    refusal from the least possible evidence. The write side refuses to create
    such a record, so this one is written by hand: defence in depth is only
    defence if something exercises it.
    """
    harness = _EntryHarness(tmp_path)
    harness._unservable_path.write_text(
        json.dumps(
            {
                "stupendous-sheep": {
                    "latest_remote_modified": 0.0,
                    "error": _SAM3_TAIL,
                    "recorded_at": 1.0,
                }
            }
        )
    )
    harness.model_cache.remote_modified["stupendous-sheep"] = 0.0
    assert (
        asyncio.run(
            harness._unservable_environment_error(
                "stupendous-sheep", _rdf_dict(declares_env=True)
            )
        )
        is None
    )


def test_a_version_of_zero_is_never_recorded(tmp_path):
    """The write side of the same rule: a record keyed to "unknown" would match
    every package the cache cannot version."""
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _EntryHarness(tmp_path)
    asyncio.run(
        harness._note_unservable_environment(
            "stupendous-sheep", str(rdf), 0.0, _EMPANADA_TAIL
        )
    )
    assert not harness._unservable_path.exists()


def test_a_corrupt_record_file_queues_the_job_exactly_as_before(tmp_path):
    """Fail open. Refusing to serve anything over a corrupt cache OF a refusal
    would turn a bookkeeping fault into an outage."""
    harness = _EntryHarness(tmp_path)
    harness._unservable_path.write_text("{not json at all")
    assert harness._load_unservable_records() == {}
    assert (
        asyncio.run(
            harness._unservable_environment_error(
                "stupendous-sheep", _rdf_dict(declares_env=True)
            )
        )
        is None
    )


def test_an_unreadable_rdf_queues_the_job_exactly_as_before(tmp_path):
    """``_read_rdf_for_preflight`` hands ``None`` when both attempts failed.
    The other two pre-checks already skip themselves on that; so does this
    one."""
    harness = _EntryHarness(tmp_path)
    harness._unservable_path.write_text(
        json.dumps(
            {
                "stupendous-sheep": {
                    "latest_remote_modified": 1_700_000_000.0,
                    "error": _EMPANADA_TAIL,
                    "recorded_at": 1.0,
                }
            }
        )
    )
    harness.model_cache.remote_modified["stupendous-sheep"] = 1_700_000_000.0
    assert (
        asyncio.run(harness._unservable_environment_error("stupendous-sheep", None))
        is None
    )
    # Control: the identical state WITH a readable RDF does refuse, so the
    # None above is the RDF guard and not an empty store.
    assert (
        asyncio.run(
            harness._unservable_environment_error(
                "stupendous-sheep", _rdf_dict(declares_env=True)
            )
        )
        is not None
    )


def test_a_record_write_does_not_leave_a_temp_file_behind(tmp_path):
    """Written to a sibling temp file and renamed, so a reader never sees a
    half-written file."""
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _EntryHarness(tmp_path)
    asyncio.run(
        harness._note_unservable_environment(
            "stupendous-sheep", str(rdf), 1_700_000_000.0, _EMPANADA_TAIL
        )
    )
    home = harness._unservable_path.parent
    assert not [p for p in home.iterdir() if p.name.endswith(".tmp")]


def test_the_record_store_is_bounded(tmp_path):
    """A cap, with the OLDEST records dropped — so the models that are actually
    being called keep their refusals."""
    harness = _EntryHarness(tmp_path)
    limit = harness._UNSERVABLE_RECORD_LIMIT
    for i in range(limit + 10):
        harness._write_unservable_record(
            f"model-{i:04d}", float(i + 1), "ImportError: x"
        )
    records = json.loads(harness._unservable_path.read_text())
    assert len(records) == limit
    assert "model-0000" not in records
    assert f"model-{limit + 9:04d}" in records


# ============================================================================
# D3 on the read side — the published report drives the refusal
# ============================================================================


def _report(status: str, error: Optional[str]) -> dict:
    return {"status": "passed", "inference_check": {"status": status, "error": error}}


def test_a_report_measuring_the_default_environment_failing_refuses_up_front(tmp_path):
    """The D3 predicate: ``inference_check(default).status == "failed"``. No
    learned record needed — the report IS the measurement."""
    harness = _EntryHarness(tmp_path, published_report=_report("failed", _SAM3_TAIL))
    error = asyncio.run(
        harness._unservable_environment_error(
            "naked-rabbit", _rdf_dict(declares_env=True)
        )
    )
    assert error is not None
    assert "sam3" in error
    assert not harness._unservable_path.exists(), "no record was needed"


def test_a_report_measuring_it_passing_overrides_a_learned_record(tmp_path):
    """A measurement of the model running here beats a remembered failure of
    it. Without this, one bad run would outlive the evidence that refutes it."""
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _EntryHarness(tmp_path, published_report=_report("passed", None))
    harness.model_cache.remote_modified["famous-fish"] = 1_700_000_000.0
    asyncio.run(
        harness._note_unservable_environment(
            "famous-fish", str(rdf), 1_700_000_000.0, _SAM3_TAIL
        )
    )
    assert json.loads(harness._unservable_path.read_text())  # the record exists
    assert (
        asyncio.run(
            harness._unservable_environment_error(
                "famous-fish", _rdf_dict(declares_env=True)
            )
        )
        is None
    )


def test_a_skipped_report_falls_through_to_the_learned_record(tmp_path):
    """The 12 published reports that predate D3 all read ``skipped``. That is
    "nothing measured", so it must neither refuse by itself nor suppress D1."""
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _EntryHarness(
        tmp_path,
        published_report=_report(
            "skipped", "the default-environment check does not apply"
        ),
    )
    harness.model_cache.remote_modified["stupendous-sheep"] = 1_700_000_000.0
    # Nothing learned yet: skipped alone refuses nothing.
    assert (
        asyncio.run(
            harness._unservable_environment_error(
                "stupendous-sheep", _rdf_dict(declares_env=True)
            )
        )
        is None
    )
    asyncio.run(
        harness._note_unservable_environment(
            "stupendous-sheep", str(rdf), 1_700_000_000.0, _EMPANADA_TAIL
        )
    )
    assert (
        asyncio.run(
            harness._unservable_environment_error(
                "stupendous-sheep", _rdf_dict(declares_env=True)
            )
        )
        is not None
    )


def test_an_unreachable_report_queues_the_job_exactly_as_before(tmp_path):
    class _Raising(_EntryHarness):
        async def _read_published_report(self, model_alias, stage):
            raise RuntimeError("report artifact unreachable")

    harness = _Raising(tmp_path)
    assert (
        asyncio.run(
            harness._unservable_environment_error(
                "stupendous-sheep", _rdf_dict(declares_env=True)
            )
        )
        is None
    )


def test_the_report_check_is_memoised_so_it_is_not_refetched_per_call(tmp_path):
    """It runs on the ``infer`` hot path and the report body is ~50 KB."""
    harness = _EntryHarness(tmp_path, published_report=_report("failed", _SAM3_TAIL))
    for _ in range(4):
        asyncio.run(
            harness._unservable_environment_error(
                "naked-rabbit", _rdf_dict(declares_env=True)
            )
        )
    assert harness.report_reads == ["naked-rabbit"]


# ============================================================================
# The gate is wired into infer(), not merely implemented beside it
# ============================================================================


class _InferHarness:
    """Enough EntryDeployment for the real ``infer`` to reach the pre-checks.

    The point of this class is the WIRING: a correct refusal that ``infer``
    never calls is no refusal at all, and every arm above would still pass.
    """

    def __init__(self, tmp_path: Path, *, refusal: Optional[str], rdf: Optional[dict]):
        self._inference_dir = tmp_path / "requests"
        self._inference_dir.mkdir(exist_ok=True)
        self._infer_jobs: Dict[str, dict] = {}
        self._infer_jobs_ttl_sec = 3600
        self._refusal = refusal
        self._rdf = rdf
        self.executed: List[str] = []
        self._MODELS_WORKSPACE = _ENTRY_CLS._MODELS_WORKSPACE
        for name in (
            "infer",
            "_new_infer_job",
            "_normalize_model_id",
            "_update_infer_job",
            "_sweep_expired_infer_jobs",
            "_blank_infer_job",
        ):
            setattr(self, name, _method_of(_ENTRY_CLS, name, self))

    async def _read_rdf_for_preflight(self, model_id: str):
        return self._rdf, None

    async def _unservable_environment_error(self, model_id, model_rdf):
        return self._refusal

    async def _persist_infer_job(self, job) -> None:
        return None

    async def _execute_infer(self, **kwargs) -> None:
        self.executed.append(kwargs["model_id"])
        self.in_its_own_environment = kwargs["custom_environment"]


def _call_infer(harness, **more) -> str:
    return asyncio.run(
        harness.infer(
            **more,
            model_id="stupendous-sheep",
            inputs=np.zeros((1, 1, 256, 256), dtype=np.float32),
            weights_format=None,
            default_blocksize_parameter=None,
            sample_id="sample",
            cache="check",
            preprocessing=None,
            postprocessing=None,
            return_download_url=False,
        )
    )


def test_infer_refuses_before_queueing_anything(tmp_path):
    harness = _InferHarness(
        tmp_path,
        refusal="Cannot run inference on 'stupendous-sheep' here: ...",
        rdf=_rdf_dict(declares_env=True),
    )
    with pytest.raises(ValueError, match="Cannot run inference"):
        _call_infer(harness)
    # Nothing queued, nothing staged, nothing dispatched: the refusal's point
    # is that none of the 14.4 s is spent.
    assert harness.executed == []
    assert harness._infer_jobs == {}
    assert not any(harness._inference_dir.iterdir())


def test_infer_queues_the_job_when_nothing_refuses_it(tmp_path):
    """The control. Without it, "no request id came back" is a pass condition
    that a change refusing EVERY model would also satisfy."""
    harness = _InferHarness(tmp_path, refusal=None, rdf=_rdf_dict(declares_env=True))
    request_id = _call_infer(harness)
    assert request_id.startswith("ij-")
    assert harness.executed == ["stupendous-sheep"]
    assert harness.in_its_own_environment is False


def test_infer_runs_a_refused_model_in_its_own_environment(tmp_path):
    harness = _InferHarness(tmp_path, refusal="no", rdf=_rdf_dict(declares_env=True))
    asked = []
    harness._own_environment_possible = asked.append
    _call_infer(harness, custom_environment=True)
    assert asked == ["stupendous-sheep"]
    assert harness.executed == ["stupendous-sheep"]
    assert harness.in_its_own_environment is True
    with pytest.raises(ValueError, match="no"):
        _call_infer(harness, custom_environment=False)


def test_infer_says_at_once_that_it_cannot_build_an_environment(tmp_path):
    harness = _InferHarness(tmp_path, refusal=None, rdf=_rdf_dict(declares_env=True))

    def cannot(model_id):
        raise RuntimeError("no conda here")

    harness._own_environment_possible = cannot
    with pytest.raises(RuntimeError, match="no conda here"):
        _call_infer(harness, custom_environment=True)
    assert harness.executed == [] and harness._infer_jobs == {}


# ============================================================================
# Review round 1 on #1102 — the two refusal findings
# ============================================================================


class _EndToEndHarness(_EntryHarness):
    """The real ``infer`` wired to the REAL refusal, record and version read.

    ``_InferHarness`` stubs the refusal out, and ``_EntryHarness`` never calls
    ``infer``; finding 1 sits in the join, so neither could see it.
    """

    def __init__(self, tmp_path: Path, **kwargs) -> None:
        super().__init__(tmp_path, **kwargs)
        self._inference_dir = tmp_path / "requests"
        self._inference_dir.mkdir(exist_ok=True)
        self._infer_jobs: Dict[str, dict] = {}
        self._infer_jobs_ttl_sec = 3600
        self.executed: List[str] = []
        for name in (
            "infer",
            "_new_infer_job",
            "_update_infer_job",
            "_sweep_expired_infer_jobs",
            "_blank_infer_job",
        ):
            setattr(self, name, _method_of(_ENTRY_CLS, name, self))

    async def _read_rdf_for_preflight(self, model_id: str):
        return _rdf_dict(declares_env=True), None

    async def _persist_infer_job(self, job) -> None:
        return None

    async def _execute_infer(self, **kwargs) -> None:
        self.executed.append(kwargs["model_id"])


def test_a_re_upload_clears_the_record_while_the_old_version_is_still_cached(
    tmp_path,
):
    """Finding 1. A refused ``infer`` raises before anything downloads, so the
    cached ``.file_metadata.json`` keeps naming the FAILED version for as long
    as the package stays cached. Checking the record against that copy refused
    the author's fixed upload indefinitely. RED at ac96c0dc: the second call
    was still refused."""
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _EndToEndHarness(
        tmp_path, published_report=_report("skipped", "predates D3")
    )
    v1, v2 = 1_700_000_000.0, 1_800_000_000.0
    harness.model_cache.remote_modified["stupendous-sheep"] = v1
    harness.model_cache.local_modified["stupendous-sheep"] = v1
    asyncio.run(
        harness._note_unservable_environment(
            "stupendous-sheep", str(rdf), v1, _EMPANADA_TAIL
        )
    )
    # Control: the version that failed IS refused, through the real infer().
    with pytest.raises(ValueError, match="empanada"):
        _call_infer(harness)
    assert harness.executed == []

    # The author re-uploads. Nothing on this replica downloads it.
    harness.model_cache.remote_modified["stupendous-sheep"] = v2
    assert harness.model_cache.local_modified["stupendous-sheep"] == v1

    request_id = _call_infer(harness)
    assert request_id.startswith("ij-")
    assert harness.executed == ["stupendous-sheep"]


@pytest.mark.parametrize(
    "error",
    [
        "inference smoke test timed out",
        "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB",
        "Inference child exited with signal 9",
    ],
)
def test_a_failed_check_that_is_not_a_dependency_error_does_not_refuse(tmp_path, error):
    """Finding 2. The refusal tells the user this runner's environment lacks
    something the model needs. A check that timed out, ran out of memory or was
    killed measured nothing of the kind, so it must not refuse -- naked-rabbit
    timed out at 600 s on this row's own reproduction. RED at ac96c0dc, which
    refused on ANY failed status and quoted the timeout as an environment
    limitation."""
    harness = _EntryHarness(tmp_path, published_report=_report("failed", error))
    assert (
        asyncio.run(
            harness._unservable_environment_error(
                "naked-rabbit", _rdf_dict(declares_env=True)
            )
        )
        is None
    )


def test_a_non_dependency_failure_in_the_report_still_lets_a_record_refuse(
    tmp_path,
):
    """A timed-out report is a NON-measurement, like ``skipped``: it must
    neither refuse by itself nor shadow a dependency failure learned by D1."""
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _EntryHarness(
        tmp_path,
        published_report=_report("failed", "inference smoke test timed out"),
    )
    harness.model_cache.remote_modified["stupendous-sheep"] = 1_700_000_000.0
    asyncio.run(
        harness._note_unservable_environment(
            "stupendous-sheep", str(rdf), 1_700_000_000.0, _EMPANADA_TAIL
        )
    )
    error = asyncio.run(
        harness._unservable_environment_error(
            "stupendous-sheep", _rdf_dict(declares_env=True)
        )
    )
    assert error is not None and "empanada" in error
    assert "timed out" not in error


def test_no_record_means_no_version_request(tmp_path):
    """The version read is a network call on the ``infer`` path. It is made
    only for a model this runner has already recorded as failing."""
    harness = _EntryHarness(
        tmp_path, published_report=_report("skipped", "predates D3")
    )
    harness.model_cache.remote_modified["affable-shark"] = 1_700_000_000.0
    assert (
        asyncio.run(
            harness._unservable_environment_error(
                "affable-shark", _rdf_dict(declares_env=True)
            )
        )
        is None
    )
    assert harness.model_cache.remote_reads == []


def test_an_unreachable_version_queues_the_job_exactly_as_before(tmp_path):
    """Fail open: a record whose version cannot be compared refuses nothing."""
    rdf = _write_rdf(tmp_path, declares_env=True)
    harness = _EntryHarness(tmp_path)
    asyncio.run(
        harness._note_unservable_environment(
            "stupendous-sheep", str(rdf), 1_700_000_000.0, _EMPANADA_TAIL
        )
    )
    harness.model_cache.remote_error = RuntimeError("artifact server unreachable")
    assert (
        asyncio.run(
            harness._unservable_environment_error(
                "stupendous-sheep", _rdf_dict(declares_env=True)
            )
        )
        is None
    )
    assert harness.model_cache.remote_reads == ["stupendous-sheep"]


def test_the_published_version_is_computed_like_the_cached_one(tmp_path):
    """The record is WRITTEN with the cached package's version and READ
    against the server's. Those are two code paths describing one number; if
    they disagree the record never matches and D1 silently stops refusing.
    Drives the real cache on both sides with a file list whose NEWEST entry is
    ``test_report.json``, which the cached version excludes."""
    from model_cache.cache import ModelCache

    file_list = [
        {"name": "rdf.yaml", "type": "file", "last_modified": 1_700_000_000.5},
        {"name": "weights.pt", "type": "file", "last_modified": 1_700_000_100.25},
        {"name": "test_report.json", "type": "file", "last_modified": 1_900_000_000.0},
        {"name": "sub", "type": "directory", "last_modified": 1_950_000_000.0},
    ]
    cache = ModelCache.__new__(ModelCache)

    async def fetch(model_id, stage=False):
        return file_list

    async def download(model_id, model_dir, file_meta, stage=False):
        return file_meta["name"], file_meta["last_modified"]

    cache._fetch_file_list = fetch
    cache._download_file = download
    model_dir = tmp_path / "stupendous-sheep"

    asyncio.run(
        cache._download_model_files(
            "stupendous-sheep", model_dir, check_newer_files=False, file_list=file_list
        )
    )
    cached = asyncio.run(cache._get_latest_remote_modified_time(model_dir))
    published = asyncio.run(cache.remote_package_version("stupendous-sheep"))

    assert cached == published == 1_700_000_100.25
