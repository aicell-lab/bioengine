"""``get_app_status`` must say on its PUBLIC surface what ``running_version: None`` means.

``running_version`` is published: it is in ``PUBLIC_APP_STATUS_FIELDS``, so an unauthenticated
caller receives it. It is ``None`` on four separate paths, which the ``get_app_status`` docstring
enumerates and which that docstring is the authority on -- do not re-state them here, because a
second copy is a second thing to go stale. Only one of the four is routine: no replica of the
ENTRY deployment is in state RUNNING, the normal condition for an app whose entry has scaled to
zero while idle. A caller reading ``None`` without that explanation concludes "nothing is
running", which in the routine case is wrong twice over -- the app is healthy, and ``version``
holds the deployed version.

The worker's internals already explain this, in a comment at the site that builds the status
dict. That comment is not reachable by anyone calling the service, which is the gap these arms
close: they assert on the DOCSTRING, because that is what the RPC schema publishes.

They are deliberately about the published text and not about behaviour. Nothing in this change
alters a value, so an arm asserting behaviour would pass identically before and after and prove
nothing.
"""

import inspect
import re

from bioengine.apps.manager import PUBLIC_APP_STATUS_FIELDS, AppsManager


def _doc() -> str:
    """The docstring with ALL whitespace collapsed -- for PHRASE assertions.

    Collapsing is what makes a phrase assertion robust: the sentences wrap, so "NOT the same
    as ``False``" is split across two lines in the source and would never match the raw text.
    """
    doc = inspect.getdoc(AppsManager.get_app_status)
    assert doc, "get_app_status has no docstring at all"
    return re.sub(r"\s+", " ", doc)


def _doc_raw() -> str:
    """The docstring with its LINE STRUCTURE intact -- for STRUCTURAL assertions.

    ``_doc()`` cannot be used for anything about paragraphs: collapsing every run of
    whitespace to one space destroys the blank lines that separate them, so a check for "this
    field opens its own paragraph" matches nothing at all against it. Measured -- the
    paragraph arm below failed on all five fields when it read ``_doc()``, which is the arm
    failing honestly rather than passing vacuously, but the two helpers are not
    interchangeable and the next reader should not have to find that out the same way.
    """
    doc = inspect.getdoc(AppsManager.get_app_status)
    assert doc, "get_app_status has no docstring at all"
    return doc


def test_running_version_is_actually_published():
    """The premise. If it were not public, documenting it for callers would be moot."""
    assert "running_version" in PUBLIC_APP_STATUS_FIELDS


def test_the_docstring_NAMES_running_version():
    """RED on main, where the public docstring mentions it zero times."""
    assert "running_version" in _doc(), (
        "get_app_status publishes running_version but its docstring never mentions it, so a "
        "caller has no way to learn what the field means"
    )


def test_the_docstring_says_None_means_NO_ENTRY_REPLICA_RUNNING():
    """The specific condition, not just the field name.

    Naming the field while leaving ``None`` unexplained would satisfy the arm above and still
    leave the caller with the wrong reading, so this pins the cause: an entry deployment with no
    RUNNING replica.
    """
    doc = _doc()
    assert re.search(r"None", doc), "the docstring says nothing about None"
    # Case-insensitive on purpose: the prose emphasises ENTRY in capitals, and an arm that
    # pinned the capitalisation would fail on a correct rewording. The words are the claim.
    assert re.search(
        r"entry deployment is in state ``RUNNING``", doc, re.I
    ), "the docstring does not say that None means no ENTRY-deployment replica is RUNNING"


def test_the_docstring_says_this_is_NORMAL_for_a_scaled_to_zero_app():
    """Without this, None reads as a defect rather than an idle app."""
    doc = _doc()
    assert (
        "scaled to zero" in doc
    ), "the docstring does not mention the scale-to-zero case"
    assert re.search(
        r"NORMAL state", doc
    ), "the docstring does not say the scaled-to-zero case is normal"


def test_the_docstring_points_the_caller_at_version_and_status_instead():
    """A warning with no remedy leaves the caller stuck.

    ``version`` answers "which version is deployed" and ``status`` answers liveness; the whole
    reason None misleads is that readers want one of those two.
    """
    doc = _doc()
    assert re.search(
        r'answer to "which version is deployed"', doc
    ), "the docstring does not say which field DOES answer the deployed-version question"
    assert re.search(
        r"``status``\s*for liveness", doc
    ), "the docstring does not redirect liveness questions to status"


def test_the_docstring_warns_that_version_verified_can_be_TRUE_beside_a_None():
    """The asymmetry that makes the pair look contradictory.

    ``version_verified`` accumulates over every deployment's replicas while
    ``running_version`` comes only from the entry deployment's, so the two disagree on a
    perfectly healthy app. A caller who treats the pair as inconsistent will chase a
    non-problem.
    """
    doc = _doc()
    assert re.search(r"``True`` while ``running_version`` is ``None``", doc), (
        "the docstring does not warn that version_verified can be True while "
        "running_version is None"
    )


def test_the_docstring_names_ALL_FOUR_paths_that_yield_a_null_running_version():
    """Scale-to-zero is the routine one, not the only one.

    Naming only scale-to-zero would leave a caller who hits one of the other three — status not
    RUNNING, the identity read failing, or a RUNNING entry replica with no identity entry —
    believing their app is merely idle. The first round of this change made exactly that
    omission.
    """
    doc = _doc()
    for claim in (
        "scaled to zero",  # the routine path
        "``status`` is not ``RUNNING``",
        "reading the replica identities failed",
        "no identity entry",
    ):
        assert claim in doc, f"the docstring does not name the None path: {claim!r}"


def test_the_docstring_does_not_overclaim_version_verifieds_SCOPE():
    """``version_verified`` covers replicas that reported an identity, not every live one.

    ``_verify_running_identities`` skips a RUNNING replica whose identity is absent --
    ``continue`` fires BEFORE ``checked += 1`` -- so the replica is neither verified nor held
    against the verdict, and ``True`` can sit beside it. An earlier revision of this docstring
    said "whether EVERY live replica", which promises a guarantee the loop does not give; it is
    the same path the fourth ``running_version`` null cause names.

    Pinned by phrase, in both directions, because the unqualified wording is what a later
    editor would naturally write back.
    """
    # Case-INSENSITIVE on purpose: the docstring shouts some phrases for emphasis
    # ("EVERY", "BAKED INTO"), so a case-sensitive pin tests the capitalisation rather than
    # the claim. Measured -- the first revision of this arm searched for lowercase
    # "reported an identity" against a docstring that writes it in caps, and failed on
    # correct text.
    doc = _doc()
    assert re.search(r"reported an identity", doc, re.I), (
        "the docstring no longer qualifies version_verified's scope, so it claims a guarantee "
        "over replicas the verification loop skips"
    )
    assert not re.search(r"whether every live replica,", doc, re.I), (
        "the docstring is back to the unqualified 'whether EVERY live replica' claim, which a "
        "replica with no identity entry falsifies"
    )


def test_the_docstring_separates_None_from_False_on_the_verified_fields():
    """``None`` is "could not check", ``False`` is "checked and wrong".

    Collapsing them is the mistake that makes a caller treat an unverifiable app as a
    mismatched one, and it is the same confusion as reading a null running_version as "down".
    """
    doc = _doc()
    assert (
        "NOT the same as ``False``" in doc
    ), "the docstring does not distinguish version_verified None from False"
    assert (
        "not the same as ``False``" in doc
    ), "the docstring does not distinguish code_verified None from False"


def test_every_version_field_in_the_public_allowlist_is_described():
    """A version field published later without a description must fail HERE.

    Selected by NAME PATTERN over the allowlist, deliberately, not by an allowlist membership
    test against a hand-written tuple. A tuple would have to be edited to notice a new field,
    which is the one thing this arm is for: it would pass by omission on exactly the change it
    exists to catch, while its own docstring promised otherwise. That is the defect this PR
    fixes, so it must not live in the test that fixes it.

    WHAT "DESCRIBED" MEANS HERE, EXACTLY -- because an earlier revision of this arm claimed
    more than it enforced, which is the same defect twice over. The field must OPEN ITS OWN
    PARAGRAPH, as ``field`` followed by "is" or "means". A passing mention elsewhere does not
    satisfy it: deleting a field's paragraph and leaving "See also ``field``" in another one
    used to pass, and now fails.

    WHAT IT DOES NOT ENFORCE, stated so the name cannot be read as promising it: whether the
    paragraph's prose is any good, or long enough, or true. A dedicated paragraph is a
    structural claim and that is all this can check. Truth is what the other arms pin, each
    against the source.
    """
    # The RAW docstring: this arm is about paragraph structure, which _doc() flattens away.
    doc = _doc_raw()
    version_fields = [
        f for f in PUBLIC_APP_STATUS_FIELDS if "version" in f or "verified" in f
    ]
    # A premise check, not a count of what must be documented: it asserts the allowlist still
    # publishes the surface this arm is about. It names no number, because the previous
    # revision's "the four version fields" went stale the moment a fifth was documented.
    assert len(version_fields) >= 4, (
        "the allowlist no longer publishes the version/verified fields this arm selects, so "
        f"there is nothing left for it to check: {version_fields}"
    )
    # A DEDICATED PARAGRAPH, not a mention. Paragraph = start of docstring, or a blank line.
    missing = [
        f
        for f in version_fields
        if not re.search(
            r"(?:\A|\n[ \t]*\n)[ \t]*``" + re.escape(f) + r"``\s+(?:is|means)\b", doc
        )
    ]
    assert not missing, (
        "these version fields are PUBLISHED through PUBLIC_APP_STATUS_FIELDS but do not open "
        f"a paragraph of their own in get_app_status's docstring: {missing}"
    )


def test_the_docstrings_own_field_count_matches_the_fields_it_describes():
    """The prose says how many version fields there are, so the number must be true.

    This exists because it was NOT true: the docstring opened "Four top-level fields carry
    versions" while describing five. A stale numeral is the cheapest kind of wrong prose and
    the hardest to notice, since nothing reads it. Now something does.

    Policing the sentence rather than deleting it is deliberate. Dropping the count would also
    remove the failure mode, but the count is useful to a reader, and a number a test keeps
    honest is better than no number at all.
    """
    doc = _doc()
    words = {"three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
    m = re.search(
        r"\b(" + "|".join(words) + r") top-level fields describe versions", doc, re.I
    )
    assert m, (
        "get_app_status's docstring no longer opens with a '<N> top-level fields describe "
        "versions' sentence, so this arm cannot check the count it states"
    )
    claimed = words[m.group(1).lower()]
    # Named `published`, not `documented`: this IS the allowlist selection, and calling it
    # "documented" would say the count came from reading the docstring when it did not. The
    # coverage arm above is what ties the two together. A variable name that overstates what
    # it holds is the same defect this file exists to fix, one layer down.
    published = [
        f for f in PUBLIC_APP_STATUS_FIELDS if "version" in f or "verified" in f
    ]
    assert claimed == len(published), (
        f"the docstring claims {claimed} version fields but PUBLIC_APP_STATUS_FIELDS "
        f"publishes {len(published)}: {published}"
    )


def test_the_docstrings_SPLIT_of_those_fields_is_true():
    """The prose also splits them 3-and-2 and NAMES both groups, so the split must be true.

    The count arm above polices the total. It does not police the sentence right after it,
    which asserts that three fields carry a version string and two report whether what is
    running matches what was expected, and names all five. Changing "Three" to "Four" there
    passed every arm -- so the sentence was prose nothing checked, which is this file's
    whole subject.

    The split is derivable: a field whose name contains "verified" reports a comparison, the
    rest carry a version string. So the prose can be checked against the allowlist rather than
    against a hand-written expectation.
    """
    doc = _doc()
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    m = re.search(
        r"\b(" + "|".join(words) + r") carry a version string \(([^)]*)\)"
        r"\s+and\s+("
        + "|".join(words)
        + r") report whether what is running matches what was expected \(([^)]*)\)",
        doc,
        re.I,
    )
    assert m, (
        "the docstring no longer carries the '<N> carry a version string (...) and <M> report "
        "whether one matched (...)' sentence in a form this arm can read, so the split it "
        "states is unchecked"
    )
    named = lambda s: set(re.findall(r"``([a-z_]+)``", s))  # noqa: E731
    published = [
        f for f in PUBLIC_APP_STATUS_FIELDS if "version" in f or "verified" in f
    ]
    want_strings = {f for f in published if "verified" not in f}
    want_checks = {f for f in published if "verified" in f}

    assert words[m.group(1).lower()] == len(want_strings), (
        f"the docstring says {m.group(1)} fields carry a version string, but "
        f"{len(want_strings)} do: {sorted(want_strings)}"
    )
    assert named(m.group(2)) == want_strings, (
        f"the docstring names {sorted(named(m.group(2)))} as the version-string fields; the "
        f"published set is {sorted(want_strings)}"
    )
    assert words[m.group(3).lower()] == len(want_checks), (
        f"the docstring says {m.group(3)} fields report whether a version matched, but "
        f"{len(want_checks)} do: {sorted(want_checks)}"
    )
    assert named(m.group(4)) == want_checks, (
        f"the docstring names {sorted(named(m.group(4)))} as the comparison fields; the "
        f"published set is {sorted(want_checks)}"
    )
