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

import inspect
import re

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
    """Every ``Field(description=...)`` string in the module source.

    Read from the source rather than from signature defaults: the Field objects
    are consumed by the schema decorator, and the source is what a reviewer
    diffs. A description is served exactly like a docstring.
    """
    src = inspect.getsource(entry)
    return re.findall(r'description=\s*((?:"(?:[^"\\]|\\.)*"\s*)+)', src)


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
    assert "cellpose3" in doc.lower(), (
        f"{method}'s docstring no longer names the cellpose3 environment, so a "
        "caller cannot tell where those models run"
    )
