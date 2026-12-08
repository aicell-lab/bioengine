"""The report score's tiers are NESTED: reproducibility counts only on top of inference.

``_compute_report_score`` ranks published test reports, and the same number
decides which models ``search_models`` offers as runnable: a stored score at or
above ``_INFERENCE_PASS_SCORE`` (3.0) means "model-runner can serve this model".

The tiers used to be additive. +4 for a passed reproducibility test was granted
whatever the default-environment inference check said, so a report with
``status: passed`` and ``inference_check: skipped`` (or ``failed``) scored
1 + 4 + bonus = 5.x and cleared the runnable mark on a check that did not pass.
Measured on the published collection: 12 models sat in exactly that band, all
``skipped``, while the scorer's docstring already claimed "each tier presupposes
the one below it".

WHAT MAKES EACH CASE RED (against the additive scorer)
  1. skipped/failed + reproducibility passed -> must stay BELOW the runnable mark
     for EVERY metadata bonus in [0, 1]. Additive: 5.x, so red.
  2. skipped vs failed -> must score the SAME. A change that credits every
     inference_check with +2 regardless of its status makes ``skipped`` and
     ``failed`` both 7.x, which is equal, so case 2 alone would pass. That is
     why case 1 and case 3 are kept next to it: they rule that change out.
  3. passed inference + reproducibility passed -> must be at or above the mark,
     and must outrank every non-passed report whatever the two bonuses are.
  4. the docstring states the nesting and what a skip is worth. If the code or
     the docstring changes without the other, the behaviour cases or this case
     go red.

No case asserts a score literal that encodes one particular bonus value. Every
assertion is checked across a sweep of bonuses, including the extremes.
"""

from __future__ import annotations

import inspect

import pytest

import entry


def _entry_class():
    obj = entry.EntryDeployment
    return getattr(obj, "func_or_class", obj)


_CLS = _entry_class()
_PASS = _CLS._INFERENCE_PASS_SCORE

# The completeness bonus lives in [0, 1]. Sweep the edges and the middle; 1.0
# itself is reachable (a fully complete RDF) and is the case most likely to
# push a non-runnable report over a threshold.
_BONUSES = (0.0, 0.0001, 0.41237113402061853, 0.6293103448275862, 0.9999, 1.0)


def _score(report: dict) -> float:
    return _CLS._compute_report_score(None, report)


def _report(status: str, inference: object, bonus: float) -> dict:
    r = {"status": status, "metadata_completeness": bonus}
    if inference is not _ABSENT:
        r["inference_check"] = None if inference is None else {"status": inference}
    return r


_ABSENT = object()

# Every inference_check that did NOT pass: a deliberate skip, a run that
# failed, the newer "could not start" value, and a report without the field.
_NOT_PASSED = ("skipped", "failed", "unavailable", None, _ABSENT)
_NOT_PASSED_IDS = ("skipped", "failed", "unavailable", "null", "absent")


@pytest.mark.parametrize("bonus", _BONUSES)
@pytest.mark.parametrize("inference", _NOT_PASSED, ids=_NOT_PASSED_IDS)
def test_reproducibility_alone_never_makes_a_report_runnable(inference, bonus):
    score = _score(_report("passed", inference, bonus))
    assert score < _PASS, (
        f"a report whose inference_check is {inference!r} scored {score} "
        f">= {_PASS} on the strength of its reproducibility tier alone"
    )


@pytest.mark.parametrize("bonus", _BONUSES)
def test_a_skipped_check_is_worth_exactly_what_a_failed_one_is(bonus):
    for status in ("passed", "valid-format"):
        skipped = _score(_report(status, "skipped", bonus))
        failed = _score(_report(status, "failed", bonus))
        assert (
            skipped == failed
        ), f"status={status}: skipped scored {skipped}, failed scored {failed}"


@pytest.mark.parametrize("bonus", _BONUSES)
def test_a_passed_check_with_reproducibility_is_runnable(bonus):
    assert _score(_report("passed", "passed", bonus)) >= _PASS


def test_every_passed_report_outranks_every_not_passed_one():
    """The tier gap must survive the worst pairing of bonuses."""
    lowest_passed = min(_score(_report("passed", "passed", b)) for b in _BONUSES)
    for inference in _NOT_PASSED:
        for status in ("passed", "valid-format"):
            highest = max(_score(_report(status, inference, b)) for b in _BONUSES)
            assert highest < lowest_passed, (status, inference, highest)


@pytest.mark.parametrize("bonus", _BONUSES)
def test_the_valid_format_tiers_are_unchanged(bonus):
    """Control: nesting must not move a report that never passed reproducibility."""
    assert _score(_report("valid-format", "passed", bonus)) == 3.0 + bonus
    assert _score(_report("valid-format", "skipped", bonus)) == 1.0 + bonus
    assert _score(_report("failed", "passed", bonus)) == 0.0


# The two rule sentences, as the docstring must state them. Compared after
# whitespace and backtick normalisation, so reflowing the docstring is free but
# changing what it SAYS is not. Review round 1 showed that checking loose tokens
# ('+4', 'only', '+2', 'skipped') let a docstring stating the OPPOSITE rule pass.
_NESTING_RULE = "+4 is granted only together with +2."
_ENFORCED_CLAUSE = "Each tier presupposes the one below it, and the code enforces that:"
_SKIPPED_RULE = "skipped is worth exactly what failed is:"
# Words that would turn either sentence into its negation if added nearby.
_NEGATIONS = ("independently", "regardless", "does not enforce", "not enforced")


def _normalised_doc() -> str:
    doc = inspect.getdoc(_CLS._compute_report_score) or ""
    return " ".join(doc.replace("``", "").split())


def test_the_docstring_states_the_rule_the_code_enforces():
    flat = _normalised_doc()
    for sentence in (_ENFORCED_CLAUSE + " " + _NESTING_RULE, _SKIPPED_RULE):
        assert sentence in flat, f"the docstring no longer states: {sentence!r}"
    for word in _NEGATIONS:
        assert word not in flat, f"the docstring now says {word!r} about the rule"
    # The behaviour the sentences describe, checked here too, so changing the
    # code without the docstring (or the reverse) reddens THIS test as well.
    assert _score(_report("passed", "skipped", 0.5)) == 1.5
    assert _score(_report("passed", "failed", 0.5)) == 1.5
    assert _score(_report("passed", "passed", 0.5)) == 7.5
