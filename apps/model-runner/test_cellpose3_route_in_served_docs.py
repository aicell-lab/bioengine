"""No served docstring may route a caller to a service that does not answer.

MEASURED anonymously on the public instance, 30 Nov 2026 — the server's own
words, through `get_service("bioimage-io/cellpose3-runner")`:

    KeyError: 'Service not found: bioimage-io/*:cellpose3-runner@*'

while `get_service("bioimage-io/model-runner")` resolved in the same script,
in the same second, with no credential. So the referral had no destination.

Four served statements used to send Cellpose-3 callers to that app — `infer`'s
docstring, `search_models`' docstring, and the `cache` parameter description on
both `infer` and `test`. The code never agreed with them: `_python_env_for`
returns `"cellpose3"` for every alias in `CELLPOSE3_MODELS`, and `infer` runs
those models in a second venv built from `requirements-cellpose3.txt`. The
docstrings described a design the code had already replaced.

WHY A TEST AND NOT JUST A FIX: these docstrings ARE the served schema. They
come back over `get_service` and are what an agent reads before choosing a
route, so an agent that believes them abandons a working call and queries a
service that answers `Service not found`. A wrong contract here is a defect in
the thing being offered, not a cosmetic one — and two accounts of the same
behaviour drifted apart once already with nothing to catch it.

SCOPE, stated so a reader knows what is deliberate: this guards SERVED text —
docstrings and Field descriptions. The module-level comment beside
`CELLPOSE3_MODELS` still names cellpose3-runner, because that records where the
list was copied FROM. Provenance is not a referral, it is not served to
callers, and the comment says so itself.
"""

from __future__ import annotations

import ast
import inspect
import pathlib

import pytest

import entry

# The app whose name must not appear as a destination in anything served.
UNREACHABLE = "cellpose3-runner"


def _impl(deployment):
    """The class behind a ``@bioengine.app``.

    The decorator leaves a Ray Serve ``Deployment`` object in the module, so
    ``EntryDeployment.infer`` is an AttributeError rather than the method.
    """
    return getattr(deployment, "func_or_class", deployment)


def _served_methods():
    """Every public method whose docstring reaches a caller over ``get_service``."""
    impl = _impl(entry.EntryDeployment)
    out = {}
    for name, obj in vars(impl).items():
        if name.startswith("_"):
            continue
        fn = getattr(obj, "__func__", obj)
        if callable(fn) and getattr(fn, "__doc__", None):
            out[name] = fn.__doc__
    return out


def _field_descriptions():
    """Every ``Field(description=...)`` string in the module.

    Walked with ``ast``, not matched with a regex. A regex for
    ``description="..."`` reads only DOUBLE-quoted strings: measured at this
    file's first version, it found 24 of the 26 descriptions in ``entry.py`` and
    was blind to the two written with single quotes. A description is served to
    callers exactly like a docstring, so a scan that cannot see one of them
    cannot speak for it.

    A description built by concatenation or an f-string is not literal-evaluable;
    its SOURCE SEGMENT is returned instead, so the text still gets scanned.
    """
    src = inspect.getsource(entry)
    out = []
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        if name != "Field":
            continue
        for kw in node.keywords:
            if kw.arg != "description":
                continue
            try:
                out.append(ast.literal_eval(kw.value))
            except Exception:
                out.append(ast.get_source_segment(src, kw.value) or "")
    return out


def _declared_documentation():
    """The file ``manifest.yaml`` declares as the app's ``documentation``.

    This is PUBLISHED with the bundle, so it is served text in the sense that
    matters: it is what a caller reads before choosing a route. The first
    version of this guard scanned only ``entry.py`` and therefore passed while
    ``README.md`` still sent Cellpose-3 callers to the unreachable app.

    Returns ``(path, text)``, or ``(None, "")`` when the manifest names nothing —
    the caller asserts on that rather than skipping silently.
    """
    here = pathlib.Path(entry.__file__).parent
    manifest = here / "manifest.yaml"
    if not manifest.is_file():
        return None, ""
    name = None
    for line in manifest.read_text().splitlines():
        if line.startswith("documentation:"):
            name = line.split(":", 1)[1].strip().strip("\"'")
            break
    if not name:
        return None, ""
    doc = here / name
    return (doc, doc.read_text()) if doc.is_file() else (doc, "")


def test_the_guard_can_see_the_served_docstrings_at_all():
    """Anti-vacuity. Without this, an empty scan passes as a clean one."""
    served = _served_methods()
    assert (
        len(served) >= 5
    ), f"only found {len(served)} served methods: {sorted(served)}"
    assert "infer" in served, f"infer is not among the served methods: {sorted(served)}"
    assert "search_models" in served, f"search_models is missing: {sorted(served)}"
    joined = " ".join(served.values())
    assert (
        "Cellpose" in joined
    ), "no served docstring mentions Cellpose — scan is not reading them"


def test_the_guard_can_see_the_field_descriptions_at_all():
    """Anti-vacuity for the other half of the served text."""
    descs = _field_descriptions()
    assert (
        len(descs) >= 20
    ), f"only {len(descs)} Field descriptions found; scan is not reading them"
    assert any(
        "Model-cache policy" in d for d in descs
    ), "the cache policy description was not found, so this scan cannot speak for it"


def test_no_served_docstring_routes_a_caller_to_cellpose3_runner():
    offenders = {n: d for n, d in _served_methods().items() if UNREACHABLE in d}
    assert not offenders, (
        f"these served docstrings name {UNREACHABLE}, which answers "
        f"'Service not found' on the public instance: {sorted(offenders)}. "
        "Cellpose-3 aliases are served by THIS runner in the cellpose3 venv "
        "(see CELLPOSE3_MODELS and _python_env_for); a caller sent elsewhere "
        "abandons a working call for a service that does not exist."
    )


def test_no_field_description_routes_a_caller_to_cellpose3_runner():
    offenders = [d[:120] for d in _field_descriptions() if UNREACHABLE in d]
    assert not offenders, (
        f"these Field descriptions name {UNREACHABLE}: {offenders}. A parameter "
        "description is served to callers exactly like a docstring."
    )


def test_the_cellpose3_aliases_are_routed_to_the_second_venv_here():
    """The positive half: the code must actually serve what the docs now claim.

    Without this, deleting the venv routing would leave the docstrings telling
    callers to come here while nothing here could run the models — the same
    class of divergence, pointing the other way.
    """
    aliases = entry.CELLPOSE3_MODELS
    assert aliases, "CELLPOSE3_MODELS is empty"
    for alias in aliases:
        assert entry._python_env_for(alias) == "cellpose3", (
            f"{alias} is advertised as served here but _python_env_for routes it to "
            f"{entry._python_env_for(alias)!r}"
        )
    # And a model that is NOT one of them must not be dragged into that venv.
    assert (
        entry._python_env_for("affable-shark") is None
    ), "an ordinary zoo model was routed to the cellpose3 venv"


def test_a_fully_qualified_alias_is_routed_too():
    """`infer` accepts `workspace/alias`, so the routing must survive the prefix."""
    alias = entry.CELLPOSE3_MODELS[0]
    assert entry._python_env_for(f"bioimage-io/{alias}") == "cellpose3"


@pytest.mark.parametrize("method", ["infer", "search_models"])
def test_the_docstring_says_where_cellpose3_models_run(method):
    """A docstring that merely drops the bad referral is not yet correct.

    It has to say the models run HERE, or a caller is left with no route at all
    — which is the same failure in a quieter form.
    """
    doc = _served_methods()[method]
    # The marker is the REQUIREMENTS FILE, not the substring "cellpose3".
    # Measured: the old text said "use the bioimage-io/cellpose3-runner app",
    # whose lowercase contains "cellpose3" — so a substring check passed on the
    # unfixed tree for the wrong reason, which is the same vacuity this file
    # exists to prevent. The requirements file appears only in text that
    # describes the real route.
    assert "requirements-cellpose3.txt" in doc, (
        f"{method}'s docstring does not name requirements-cellpose3.txt, so it "
        "does not tell a caller where those models actually run"
    )


def test_the_guard_can_see_the_declared_documentation_at_all():
    """Anti-vacuity for the published docs, which the first version never read."""
    path, text = _declared_documentation()
    assert path is not None, "manifest.yaml declares no documentation file to scan"
    assert text, f"the declared documentation {path} is missing or empty"
    assert (
        "Cellpose" in text
    ), f"{path} does not mention Cellpose, so this scan cannot speak for it"


def test_the_published_documentation_does_not_route_to_cellpose3_runner():
    """The app's OWN README is shipped as its documentation, so it is served text.

    manifest.yaml names it in `documentation:`, which means it is uploaded with
    the bundle and read by callers deciding how to reach these models. A fix
    that corrects the docstrings and leaves this contradicting them is the
    two-accounts drift this file exists to prevent, pointing the other way.
    """
    path, text = _declared_documentation()
    assert UNREACHABLE not in text, (
        f"{path} names {UNREACHABLE}, which answers 'Service not found' on the "
        "public instance. It is the app's declared documentation and ships with "
        "the bundle, so it misdirects callers exactly as the docstrings did."
    )


def test_the_published_documentation_says_where_cellpose3_models_run():
    """Removing the bad referral is not enough; it must name the real route."""
    _, text = _declared_documentation()
    # Same reason as the docstring arm: "cellpose3" alone is satisfied by the
    # old bad referral's own app name.
    assert "requirements-cellpose3.txt" in text, (
        "the declared documentation does not name requirements-cellpose3.txt, "
        "so a reader cannot tell where those models actually run"
    )


def test_the_field_scan_sees_single_quoted_descriptions():
    """The gap that let the regex version pass: 24 of 26 descriptions.

    Asserts the scan's own reach rather than its verdict, because a verdict over
    an incomplete set is what went wrong. The two single-quoted descriptions in
    entry.py must be inside what the scan returns.
    """
    descs = _field_descriptions()
    joined = "\n".join(descs)
    assert "Supported types:" in joined, (
        "the upload file-type description is single-quoted in the source and is "
        "missing from the scan, so the scan cannot speak for it"
    )
    assert "Preferred model weights format" in joined, (
        "the weights-format description is single-quoted in the source and is "
        "missing from the scan"
    )
