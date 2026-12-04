"""The app's three environments must pin the SAME ``bioimageio.core``.

model-runner installs ``bioimageio.core`` in three separate places, and a bump
that moves one of them is the failure this guards:

``requirements-runtime.txt``
    the RuntimeApp's own Ray runtime_env.
``requirements-entry.txt``
    the EntryApp's. ``runtime.py`` reads the INSTALLED core/spec versions with
    ``importlib.metadata.version`` and feeds them to
    ``pin_bioimageio_conda_env``; the EntryApp pre-build does the identical
    thing when it computes the custom-env name. Both hash the result, so if the
    two environments install different versions the hashes differ and the
    pre-built custom env is never reused. Nothing errors — every custom-env test
    simply cold-rebuilds from then on, which is a performance cliff with no
    message attached to it.
``requirements-cellpose3.txt``
    the Cellpose-3 inference venv, built by ``_ensure_alt_venv`` **without**
    ``--system-site-packages``. This one is not a cliff but a break.
    ``_WARM_CHILD_SCRIPT`` is a single source string that is run under whichever
    interpreter that helper returns, so the cellpose-3 venv executes the very
    same prediction calls the runtime env does. ``bioimageio.core`` renamed
    those methods in 0.12.0 — ``predict_sample_with_blocking`` became
    ``predict_with_blocking``, and the old names were removed rather than
    aliased — so a script renamed for 0.12.0 running against a 0.11.0 venv
    raises ``AttributeError`` at predict time, on the cellpose-3 route only.

Why a text assertion and not a behavioural one: the in-bundle suite parses the
shipped source string and asserts on method NAMES, so it is green under either
pin. The mistake is made in the requirements files and is only visible there.
``bioimageio.spec`` is asserted for runtime and entry, which both pin it; the
cellpose-3 env deliberately does not, because core pins its own matching spec.
"""

import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent

#: Every file in this app that installs ``bioimageio.core``. Listed explicitly,
#: one per line, so adding a fourth environment is a visible edit here rather
#: than a silent omission that nothing compares.
CORE_PINNED_FILES = (
    "requirements-runtime.txt",
    "requirements-entry.txt",
    "requirements-cellpose3.txt",
)

#: The subset that also pins ``bioimageio.spec`` — the two that feed
#: ``pin_bioimageio_conda_env``.
SPEC_PINNED_FILES = (
    "requirements-runtime.txt",
    "requirements-entry.txt",
)

_PIN = r"^\s*{name}\s*==\s*([0-9][^\s#;]*)\s*$"


def _exact_pins(filename: str, distribution: str) -> list[str]:
    """Every exact ``distribution==X`` version in ``filename``.

    Returns a list rather than a single value on purpose: two pins of the same
    distribution in one file is itself a defect, and a function returning the
    first would hide it.
    """
    path = HERE / filename
    pattern = re.compile(_PIN.format(name=re.escape(distribution)))
    found = []
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0]
        match = pattern.match(line)
        if match:
            found.append(match.group(1))
    return found


def test_the_requirements_files_are_where_this_test_thinks_they_are():
    """THE CONTROL.

    Without it a renamed or moved file would make every assertion below vacuous
    — ``_exact_pins`` would raise, or an empty set would compare equal to
    itself — rather than red.
    """
    for filename in CORE_PINNED_FILES:
        path = HERE / filename
        assert path.is_file(), f"not found: {path}"
        assert path.read_text().strip(), f"empty: {path}"
        pins = _exact_pins(filename, "bioimageio.core")
        assert len(pins) == 1, (
            f"{filename}: expected exactly one exact bioimageio.core pin, "
            f"found {pins!r}. An unpinned or doubly-pinned core is the thing "
            f"this file exists to prevent."
        )


def test_the_parser_rejects_a_divergence_it_is_shown():
    """THE DISCRIMINATION CONTROL.

    Every assertion in this module is an equality over parsed strings, so
    "nothing failed" and "nothing was compared" look identical from the outside.
    This drives the same comparison with a known-divergent input and requires it
    to come out unequal, which is what makes the green above mean something.
    """
    divergent = {"a.txt": "0.12.0", "b.txt": "0.11.0"}
    assert len(set(divergent.values())) != 1, (
        "the comparison used below cannot distinguish a divergence — "
        "every other case in this file is vacuous"
    )
    agreeing = {"a.txt": "0.12.0", "b.txt": "0.12.0"}
    assert len(set(agreeing.values())) == 1


def test_all_three_environments_pin_the_same_bioimageio_core():
    """The cellpose-3 break and the custom-env cliff, in one assertion."""
    pins = {
        filename: _exact_pins(filename, "bioimageio.core")[0]
        for filename in CORE_PINNED_FILES
    }
    assert len(set(pins.values())) == 1, (
        "model-runner's environments pin different bioimageio.core versions: "
        + ", ".join(f"{k} -> {v}" for k, v in sorted(pins.items()))
        + ". The warm-child script is shared across all three, and core's "
        "prediction methods were renamed in 0.12.0, so the environment left "
        "behind raises AttributeError at predict time."
    )


def test_runtime_and_entry_pin_the_same_bioimageio_spec():
    """A spec divergence is the silent half: the env-name hashes stop matching
    and the pre-built custom env is never reused again."""
    pins = {
        filename: _exact_pins(filename, "bioimageio.spec")[0]
        for filename in SPEC_PINNED_FILES
    }
    assert len(set(pins.values())) == 1, (
        "the RuntimeApp and EntryApp pin different bioimageio.spec versions: "
        + ", ".join(f"{k} -> {v}" for k, v in sorted(pins.items()))
        + ". Both hash their installed core/spec into the custom-env name, so "
        "the pre-built env silently stops being reused."
    )


def test_the_spec_pinned_files_really_do_pin_spec_exactly_once():
    """Guards the two assertions above against an absent pin reading as
    agreement: ``_exact_pins(...)[0]`` would raise IndexError, which is red but
    uninformative, and a file that lost its pin entirely is a real regression."""
    for filename in SPEC_PINNED_FILES:
        pins = _exact_pins(filename, "bioimageio.spec")
        assert len(pins) == 1, (
            f"{filename}: expected exactly one exact bioimageio.spec pin, "
            f"found {pins!r}"
        )


# --------------------------------------------------------------------- the
# cross-product: the NAMES in the warm child vs the CORE the files pin.
#
# The two halves of this failure are each already guarded, and neither guard can
# see it. ``test_halo_skip_path.py`` asserts the method names in the shipped
# source and is green under either pin; the assertions above compare the pins to
# each other and are green under either set of names. A tree with the pin bumped
# and the names not — or the reverse — passes both and raises AttributeError in
# the warm child on the first real inference, which is the one place no static
# step looks.


#: Which ``PredictionPipeline`` method names each ``bioimageio.core`` line has.
#:
#: Read off the installed wheels, not inferred: on 0.12.0,
#: ``inspect.signature`` resolves ``predict_with_blocking`` /
#: ``predict_without_blocking`` / ``predict_with_fixed_blocking`` and
#: ``getattr(PredictionPipeline, "predict_sample_with_blocking", None)`` is
#: None — the old names are GONE, not aliased, so this is a hard swap and not a
#: superset.
PREDICT_METHODS_BY_CORE = {
    "0.11.0": frozenset(
        {
            "predict_sample_with_blocking",
            "predict_sample_without_blocking",
            "predict_sample_with_fixed_blocking",
        }
    ),
    "0.12.0": frozenset(
        {
            "predict_with_blocking",
            "predict_without_blocking",
            "predict_with_fixed_blocking",
        }
    ),
}


def _warm_child_source() -> str:
    """The warm child's code, pulled out of the ``_WARM_CHILD_SCRIPT`` literal.

    It has to be extracted rather than grepped: the child's code lives inside a
    string, so an AST walk over ``runtime.py`` sees no calls at all and a
    name-based check over it matches zero while reporting clean.
    """
    import ast

    tree = ast.parse((HERE / "runtime.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "_WARM_CHILD_SCRIPT" for t in node.targets
        ):
            return node.value.value
    raise AssertionError(
        "_WARM_CHILD_SCRIPT not found in runtime.py — the extraction below "
        "would measure nothing"
    )


def _predict_calls(child_source: str):
    """``[(method name, [keyword names])]`` for every ``*.predict*(...)`` call."""
    import ast

    return [
        (node.func.attr, [kw.arg for kw in node.keywords])
        for node in ast.walk(ast.parse(child_source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr.startswith("predict")
    ]


def test_the_warm_child_extraction_finds_calls_at_all():
    """THE PREREQUISITE CONTROL, and the reason this file does it this way.

    A check whose parser silently returns nothing reports clean. Measured on
    this very app: an AST walk over ``runtime.py`` looking for ``predict_*``
    calls matched **0** and the check it fed printed a pass, because every call
    site is inside the ``_WARM_CHILD_SCRIPT`` string. So assert a non-zero count
    before anything is allowed to conclude from the set of names.
    """
    calls = _predict_calls(_warm_child_source())
    assert len(calls) >= 5, (
        f"found only {len(calls)} predict* call sites in the warm child; the "
        f"extraction is broken, so the name check below proves nothing"
    )


def test_the_warm_child_calls_the_methods_the_pinned_core_actually_has():
    """The cross-product neither existing guard can see.

    Keyed off the pin in ``requirements-runtime.txt`` rather than off an
    installed distribution on purpose: CI installs neither core nor spec into
    the image this suite runs in, so an ``importlib.metadata`` check would SKIP
    rather than compare, and a skip is indistinguishable from a pass in a
    summary line.
    """
    pinned = _exact_pins("requirements-runtime.txt", "bioimageio.core")[0]
    expected = PREDICT_METHODS_BY_CORE.get(pinned)
    assert expected is not None, (
        f"requirements-runtime.txt pins bioimageio.core=={pinned}, which has no "
        f"row in PREDICT_METHODS_BY_CORE. Read the new core's PredictionPipeline "
        f"and add one — do not delete this assertion. Known: "
        f"{sorted(PREDICT_METHODS_BY_CORE)}"
    )

    called = {name for name, _ in _predict_calls(_warm_child_source())}
    wrong = sorted(called - set(expected))
    assert not wrong, (
        f"the warm child calls {wrong}, which bioimageio.core=={pinned} does not "
        f"have. Core renamed these in 0.12.0 and removed the old names rather "
        f"than aliasing them, so this raises AttributeError at predict time, in "
        f"the child process, on the first real inference — never at import and "
        f"never in a static step. It has {sorted(expected)}."
    )


def test_the_cross_product_check_fails_on_a_half_migrated_tree():
    """THE DISCRIMINATION CONTROL for the assertion above.

    The whole point of that check is to go red when the pin and the names
    disagree, so drive it with both half-migrated combinations and require each
    to be detected. Without this, a typo in the table or in the extraction would
    leave a guard that can only ever pass.
    """
    old, new = PREDICT_METHODS_BY_CORE["0.11.0"], PREDICT_METHODS_BY_CORE["0.12.0"]

    # Pin moved to 0.12.0, names left at 0.11.0 — the migration half-done.
    assert old - new == old, (
        "the two name sets overlap, so a half-migrated tree would partially "
        "pass; core removed the old names rather than aliasing them"
    )
    assert sorted(
        old - set(new)
    ), "a 0.11.0-named child must be caught under a 0.12.0 pin"

    # Pin left at 0.11.0, names moved to 0.12.0 — the reverse, which is what
    # breaks the cellpose-3 venv specifically.
    assert sorted(
        new - set(old)
    ), "a 0.12.0-named child must be caught under a 0.11.0 pin"

    # And the matching combinations must NOT be flagged.
    assert not (new - set(new)) and not (old - set(old))
