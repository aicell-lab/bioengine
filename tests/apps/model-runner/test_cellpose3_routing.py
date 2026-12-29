"""Cellpose-3 models are served by the one GPU deployment, in their own venv.

Cellpose 3 and 4 are one distribution name at two versions and cannot share a
site-packages. The runner resolves that with a second *interpreter*, not a
second Ray deployment — see ``_python_env_for`` and ``RuntimeImpl._interpreter``.
A second GPU deployment would be scheduled independently by Ray Serve, which
defaults to SPREAD, so "both halves share one card" would be unenforced.
"""

import ast
import pathlib
import typing

import pytest

APP = pathlib.Path(__file__).resolve().parents[3] / "apps" / "model-runner"
ENTRY = APP / "entry.py"
RUNTIME = APP / "runtime.py"


def entry_module_docstring_of(method):
    """The docstring of a method on ``entry.py``'s deployment class, via ``ast``.

    Parsed rather than imported, for the same reason as ``_load`` below: this
    file must not pull in bioengine, ray or bioimageio.
    """
    tree = ast.parse(ENTRY.read_text())
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == method
        ):
            return ast.get_docstring(node) or ""
    return ""


def _load(path, *names):
    """Exec just the named top-level defs/assignments out of ``path``.

    Importing the module would pull in bioengine, ray and bioimageio; these
    tests want the real function bodies without any of that.
    """
    tree = ast.parse(path.read_text())
    wanted = []
    for node in tree.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in names
        ):
            wanted.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names for t in node.targets
        ):
            wanted.append(node)
    if len(wanted) != len(names):
        found = sorted(
            n.name if hasattr(n, "name") else n.targets[0].id for n in wanted
        )
        pytest.fail(f"missing {sorted(set(names) - set(found))} in {path.name}")
    ns = {"Optional": typing.Optional}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(path), "exec"), ns)
    return ns


@pytest.fixture(scope="module")
def entry_ns():
    return _load(ENTRY, "CELLPOSE3_MODELS", "_python_env_for")


def test_cellpose3_model_selects_the_cellpose3_venv(entry_ns):
    assert entry_ns["_python_env_for"]("bioimage-io/famous-fish") == "cellpose3"


def test_other_models_use_the_runtime_venv(entry_ns):
    """The negative control: without it, ``return "cellpose3"`` would pass."""
    assert entry_ns["_python_env_for"]("bioimage-io/affable-shark") is None


def test_every_listed_cellpose3_model_routes(entry_ns):
    for alias in entry_ns["CELLPOSE3_MODELS"]:
        assert entry_ns["_python_env_for"](f"bioimage-io/{alias}") == "cellpose3"


def test_infer_passes_the_env_to_the_runtime():
    """The chosen venv must reach ``predict_from_disk``, through any indirection.

    Asserted as a CHAIN over the AST, not by slicing the source from the first
    occurrence of ``predict_from_disk(``. That slicing broke the moment the
    dispatch moved behind a wrapper: the first occurrence became a mention in
    the wrapper's own docstring, so the slice contained no ``python_env=`` and
    the guard failed while the behaviour was intact. A guard keyed on one
    textual call site cannot survive the call site moving, and its failure then
    says nothing about the env.

    The two links checked here are what the env actually travels along:
      1. the infer driver passes ``python_env=_python_env_for(model_id)`` to
         whatever performs the dispatch;
      2. that dispatcher forwards its kwargs to ``predict_from_disk``.
    """
    tree = ast.parse(ENTRY.read_text())

    def fn(name):
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == name
            ):
                return node
        return None

    driver = fn("_execute_infer")
    assert driver is not None, "_execute_infer not found in entry.py"

    # link 1: the driver passes the chosen env to its dispatch call
    dispatch_name, passed_env = None, False
    for node in ast.walk(driver):
        if not isinstance(node, ast.Call):
            continue
        callee = getattr(node.func, "attr", None)
        if callee not in ("predict_from_disk", "_dispatch_predict"):
            continue
        for kw in node.keywords:
            if kw.arg == "python_env":
                seg = ast.get_source_segment(ENTRY.read_text(), kw.value) or ""
                if "_python_env_for(model_id)" in seg:
                    dispatch_name, passed_env = callee, True
    assert passed_env, (
        "_execute_infer does not pass python_env=_python_env_for(model_id) to its "
        "dispatch call, so a Cellpose-3 model would run in the wrong venv"
    )

    # link 2: if the dispatch is a wrapper, it must forward to the runtime
    if dispatch_name == "_dispatch_predict":
        wrapper = fn("_dispatch_predict")
        assert wrapper is not None, "_dispatch_predict is called but not defined"
        forwards = any(
            getattr(node.func, "attr", None) == "predict_from_disk"
            and (
                any(k.arg is None for k in node.keywords)  # **call_kwargs
                or any(k.arg == "python_env" for k in node.keywords)
            )
            for node in ast.walk(wrapper)
            if isinstance(node, ast.Call)
        )
        assert forwards, (
            "_dispatch_predict does not forward its kwargs to predict_from_disk, "
            "so the env stops at the wrapper"
        )


def test_infer_no_longer_refuses_cellpose3():
    """The whole point of the change: these models are served, not rejected.

    This asserted the literal substring ``cellpose3-runner' app instead``, which
    never appeared in the source: the docstring wrapped the name in double
    backticks and broke the line before "instead". Measured against the commit
    where the bad referral was still live — 0 occurrences, so the assertion
    passed throughout. A guard keyed on one exact spelling of prose cannot
    survive the prose being rewrapped, and its passing says nothing.

    What replaces it: ``apps/model-runner/test_cellpose3_route_in_served_docs.py``
    scans every served docstring, every ``Field`` description (by ``ast``, so
    quoting style cannot hide one) and the file ``manifest.yaml`` declares as the
    app's documentation, for the app NAME rather than for a phrase. Keep this arm
    pointed at the positive invariant instead, which cannot pass vacuously: the
    docstring has to say where the models actually run.
    """
    doc = entry_module_docstring_of("infer")
    assert doc, "infer has no docstring to check"
    assert "cellpose3" in doc.lower(), (
        "infer's docstring does not name the cellpose3 environment, so a caller "
        "cannot tell where Cellpose-3 models run"
    )
    assert "cellpose3-runner" not in doc, (
        "infer's docstring still routes callers to the unreachable "
        "cellpose3-runner app"
    )


def _gpu_deployments(text):
    """Classes decorated with ``@bioengine.app(..., gpu_memory_mb=...)``."""
    out = []
    for node in ast.walk(ast.parse(text)):
        if not isinstance(node, ast.ClassDef):
            continue
        for dec in node.decorator_list:
            if not isinstance(dec, ast.Call):
                continue
            name = getattr(dec.func, "attr", getattr(dec.func, "id", ""))
            if name == "app" and any(k.arg == "gpu_memory_mb" for k in dec.keywords):
                out.append(node.name)
    return out


def test_the_app_declares_exactly_one_gpu_deployment():
    """Two GPU deployments would be placed independently.

    Ray Serve leaves ``RAY_SERVE_USE_PACK_SCHEDULING_STRATEGY`` off, so
    replicas launch with SPREAD and prefer *different* nodes; nothing in
    bioengine builds a placement group. A second GPU deployment would also
    get its own ``_gpu_lock``, letting two models touch one card at once.
    """
    found = [d for p in APP.glob("*.py") for d in _gpu_deployments(p.read_text())]
    assert found == ["RuntimeDeployment"], found


def test_gpu_deployment_count_check_would_catch_a_second_one():
    """Positive control for the check above — it must not be vacuous."""
    second = (
        "import bioengine\n"
        "@bioengine.app(num_cpus=1, gpu_memory_mb=3072)\n"
        "class Cellpose3Deployment:\n"
        "    pass\n"
    )
    assert _gpu_deployments(second) == ["Cellpose3Deployment"]


def test_runtime_threads_the_env_through_to_the_child():
    """The interpreter swap must reach the actual spawn, not stop at the API."""
    src = RUNTIME.read_text()
    assert "python_env: Optional[str] = None," in src
    spawn = src[src.index("    def _spawn_warm(") :]
    spawn = spawn[: spawn.index("os.close(w_fd)")]
    assert "interpreter = self._interpreter(python_env)" in spawn, spawn
    command = "".join(spawn[spawn.index("command = [") :].split())
    assert command.startswith('command=[interpreter,"-c",'), command
    assert "sys.executable" not in spawn, spawn


def test_venv_is_built_before_the_gpu_lock_is_taken():
    """A multi-gigabyte pip install under ``_gpu_lock`` stalls the replica.

    Measured on a dev instance: the first Cellpose-3 request held the lock
    for the whole install and never completed.
    """
    src = RUNTIME.read_text()
    body = src[src.index("    async def predict_from_disk(") :]
    body = body[: body.index("async with self._gpu_lock.turn(")]
    assert "_ensure_alt_venv" in body, body[-600:]


def test_venv_build_subprocesses_have_timeouts():
    """Without these a hung pip wedges every later request on the lock."""
    src = RUNTIME.read_text()
    build = src[src.index("def _ensure_alt_venv") :]
    build = build[: build.index('(target / ".ready").write_text')]
    assert build.count("timeout=") >= 2, build
    assert "TimeoutExpired" in build


def test_warm_child_key_includes_the_env():
    """Otherwise a model switch could reuse a child on the wrong interpreter."""
    src = RUNTIME.read_text()
    key = src[src.index("key = (") :]
    assert "python_env," in key[: key.index(")\n")]
