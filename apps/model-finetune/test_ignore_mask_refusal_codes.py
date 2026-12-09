"""An ignore-mask refusal must be readable by the app's own published refusal
parser, not only by whoever wrote it.

The README declares that every refusal carries a stable machine-readable code
and tells a caller to find it with `[refusal:<code>]` /
``trainers.refusal_code_of``. That function resolves a code only if it is listed
in ``trainers.RefusalCode``, and ``trainers.refusal_feature_of`` resolves a
feature name only if it is in ``trainers.FEATURES``. The ignore-mask codes
started life as plain strings local to ``training.py``, before the app had a
shared enumeration — so the four of them parsed as NO CODE AT ALL, and the
`feature_unsupported` refusal a backend without the capability gives parsed with
NO FEATURE. A page reading either one got "cannot say" out of a message that
plainly carried the answer, which is worse than a refusal with no code: it looks
like a working parse.

These cases are the contract. They go red if a code is added to
``training.IGNORE_MASK_REFUSAL_CODES`` without being listed in
``trainers.RefusalCode``, if ``ignore_mask`` leaves ``trainers.FEATURES``, or if
the README table stops naming one of them — the three ways this regresses
silently.

The refusals are also checked AS A STRING, because that is what a caller
actually receives: an exception does not survive Hypha RPC, so the class, its
``code`` attribute and its ``feature`` attribute are all gone by the time
anything downstream reads it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import trainers
import training

_README = Path(__file__).parent / "README.md"


def test_every_ignore_mask_code_is_in_the_published_enumeration():
    missing = sorted(
        c for c in training.IGNORE_MASK_REFUSAL_CODES if c not in trainers.REFUSAL_CODES
    )
    assert not missing, (
        f"{missing} are raised by training.py but are not listed in "
        "trainers.RefusalCode, so trainers.refusal_code_of answers None for them"
    )


def test_the_feature_name_is_in_the_published_feature_list():
    assert training.FEATURE_IGNORE_MASK in trainers.FEATURES


def test_the_two_modules_share_ONE_definition_of_each_code():
    """Not merely equal strings: the same object. Two modules agreeing today is
    how they drift tomorrow, and a drifted code parses as None rather than as
    something visibly wrong."""
    assert training.FEATURE_IGNORE_MASK is trainers.FEATURE_IGNORE_MASK
    for name, code in (
        ("REFUSAL_FEATURE_UNSUPPORTED", trainers.RefusalCode.FEATURE_UNSUPPORTED),
        ("REFUSAL_IGNORE_MASK_MISSING", trainers.RefusalCode.IGNORE_MASK_MISSING),
        ("REFUSAL_IGNORE_MASK_SHAPE", trainers.RefusalCode.IGNORE_MASK_SHAPE_MISMATCH),
        ("REFUSAL_IGNORE_MASK_DTYPE", trainers.RefusalCode.IGNORE_MASK_DTYPE_INVALID),
        (
            "REFUSAL_IGNORE_MASK_NOT_APPLIED",
            trainers.RefusalCode.IGNORE_MASK_NOT_APPLIED,
        ),
    ):
        assert getattr(training, name) is code, name


@pytest.mark.parametrize("code", sorted(training.IGNORE_MASK_REFUSAL_CODES))
def test_a_refusal_ROUND_TRIPS_through_the_published_parser(code):
    """What a caller gets back when it asks the published parser, which is the
    only question that matters: the refusal's own attributes are not what any
    consumer downstream of an RPC hop has."""
    exc = training.IgnoreMaskRefused(code, "a detail a human reads")
    assert trainers.refusal_code_of(exc) == code
    assert trainers.refusal_feature_of(exc) == training.FEATURE_IGNORE_MASK


@pytest.mark.parametrize("code", sorted(training.IGNORE_MASK_REFUSAL_CODES))
def test_it_round_trips_AS_A_STRING_too(code):
    """What survives Hypha RPC. `str()` of the exception is all a caller has:
    the class, `.code` and `.feature` are gone, so a parse that only works on
    the live object works nowhere a refusal is actually read."""
    as_a_caller_sees_it = str(training.IgnoreMaskRefused(code, "a detail"))
    assert trainers.refusal_code_of(as_a_caller_sees_it) == code
    assert (
        trainers.refusal_feature_of(as_a_caller_sees_it) == training.FEATURE_IGNORE_MASK
    )
    # The code is FIRST in the message, which is the form the README documents.
    assert as_a_caller_sees_it.startswith(f"[refusal:{code}] ")


def test_the_code_is_not_merely_FOUND_but_found_as_the_documented_pattern():
    """`refusal_code_of` could pass on a message that happens to contain the
    code anywhere; the contract is the bracketed form, matched by the pattern
    the README gives a caller."""
    exc = training.IgnoreMaskRefused(
        training.REFUSAL_IGNORE_MASK_SHAPE, "shapes (4, 4) and (5, 5)"
    )
    m = re.search(r"\[refusal:([a-z_]+)\]", str(exc))
    assert m and m.group(1) == training.REFUSAL_IGNORE_MASK_SHAPE


def test_the_README_table_names_every_ignore_mask_code():
    """The README is the contract's published half. A code in the enumeration
    that the table does not mention is a code no consumer knows to handle."""
    text = _README.read_text()
    missing = sorted(
        c for c in training.IGNORE_MASK_REFUSAL_CODES if f"`{c}`" not in text
    )
    assert not missing, f"{missing} are not documented in {_README.name}"


def test_the_README_names_the_feature_beside_feature_unsupported():
    """`feature_unsupported` is shared with five other features, so the table's
    list of what `[feature:<name>]` can hold is what tells a page that an
    ignore-mask refusal is one of them."""
    text = _README.read_text()
    rows = [
        line for line in text.splitlines() if line.startswith("| `feature_unsupported`")
    ]
    assert len(rows) == 1, f"expected one feature_unsupported row, got {len(rows)}"
    assert f"`{training.FEATURE_IGNORE_MASK}`" in rows[0], rows[0]
