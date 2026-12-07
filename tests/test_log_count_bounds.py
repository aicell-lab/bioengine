"""The lower bound on ``logs_tail`` and ``n_previous_replica``, and the two CLI
help strings that promise what those values mean.

Two carried nits on the same surface, fixed together because they are the same
mistake seen from the two ends: the worker accepted a value it could not
honour, and the CLI described values whose meaning depends on which worker
version you are talking to.

## Why the bound is at -1 and not at 0

``-1`` is a documented feature on both keys -- "the entire log" for the tail,
"all dead replicas" for the previous-replica count -- so a ``>= 0`` check would
refuse real functionality, and the validator next door deliberately does not
have one.

Everything BELOW -1 is a different matter, and it was MEASURED rather than
reasoned about. Against ray 2.55.1 (worker image 0.16.163), on a real local Ray
cluster with an actor printing 200 lines to each stream, calling
``ray.util.state.get_log`` exactly as ``proxy_actor._read_log_stream`` does:

    tail   chunks  bytes  lines  result
     -10        0      0      0  RayStateApiException: 500 Internal Server Error
      -5        0      0      0  RayStateApiException: 500 Internal Server Error
      -2        0      0      0  RayStateApiException: 500 Internal Server Error
      -1        1   3125    202  the whole file            <- CONTROL
       1        1     16      1  the last line             <- CONTROL
      30        1    480     30  the last 30 lines         <- CONTROL
    1000        1   3125    202  the whole file            <- CONTROL

Identical on stdout and stderr. The four controls are what make the three
failures readable: an earlier run of the same probe had the Ray dashboard
switched off and EVERY value failed with a ConnectionError, which would have
read as "negative is broken" from a probe that measured nothing at all.

The chain, each link read in the shipped source rather than guessed:
``log_agent.StreamLog`` keeps a truthy ``lines``, so -5 survives where 0 is
replaced by 1000; ``-5 != -1`` sends it to
``find_start_offset_last_n_lines_from_offset``, whose ``while lines_more >= 0``
loop never runs, so the start offset equals the end offset and no chunk is ever
yielded; ``state_head.get_logs`` only starts its aiohttp response when a first
chunk arrives, so its ``write_eof()`` raises ``AssertionError: Response has not
been started`` -- read verbatim out of ``dashboard_StateHead.log`` -- which
aiohttp serves as a 500.

What a caller got for ``--tail -5``, then, was one
``Error retrieving stdout logs: 500 Internal Server Error`` line in each
stream, and nothing in the reply, the worker log or the CLI saying their own
argument was the problem.

## Why these tests assert on OUR message and not on Ray's

The 500 is an assertion firing inside Ray's dashboard. It is not an interface
Ray offers, so it is not a thing this repo can promise, and it can change in a
patch release. A test that pinned the Ray error string would start failing for
a reason that has nothing to do with this boundary. So the behaviour is decided
here -- refuse, and name the allowed values -- and the tests assert on the
refusal this repo controls.
"""

import re

import pytest

from bioengine.apps.manager import (
    _validate_deployment_logs_map,
    _validate_log_count,
    _validate_log_counts,
)
from bioengine.cli.apps import logs as logs_command
from bioengine.cli.apps import status as status_command

DEP = "RuntimeApp"
KEYS = ["logs_tail", "n_previous_replica"]

# Below the bound. -2 is the boundary case and the one a bug would reach first;
# the rest are there so a fix that special-cases a single number cannot pass.
BELOW = [-2, -3, -5, -10, -1000]

# At or above it. Every one of these has a meaning the worker honours.
ALLOWED = [-1, 0, 1, 2, 30, 100, 1000]


# --------------------------------------------------------------------------
# The refusal, on all three surfaces that take these numbers
# --------------------------------------------------------------------------


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("bad", BELOW)
def test_the_top_level_argument_refuses_a_count_below_minus_one(key, bad):
    kwargs = {"logs_tail": 30, "n_previous_replica": 0}
    kwargs[key] = bad

    with pytest.raises(ValueError) as excinfo:
        _validate_log_counts(**kwargs)

    message = str(excinfo.value)
    # The parameter, the value, and where it came from -- the three things the
    # 500 did not tell anybody.
    assert f"{key}={bad}" in message, message
    assert "get_app_status" in message, message


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("bad", BELOW)
def test_a_per_deployment_override_refuses_it_too(key, bad):
    """The override map is a second door to the same proxy-actor argument.

    Gating only the top-level argument would leave
    ``deployment_logs={'RuntimeApp': {'logs_tail': -5}}`` reaching Ray exactly
    as before, and that form is the one the dashboard sends.
    """
    with pytest.raises(ValueError) as excinfo:
        _validate_deployment_logs_map({DEP: {key: bad}})

    message = str(excinfo.value)
    assert f"{key}={bad}" in message, message
    assert DEP in message, message


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("bad", BELOW)
def test_the_message_names_the_values_that_are_allowed(key, bad):
    """A refusal that does not say what to pass instead just moves the guessing.

    ``-1`` means different things on the two keys, so the message is checked to
    say which one it is talking about rather than to carry a shared sentence.
    """
    with pytest.raises(ValueError) as excinfo:
        _validate_log_count(key, bad, "get_app_status")

    message = str(excinfo.value)
    assert "Use -1" in message, message
    assert "0 for none" in message, message
    assert "positive count" in message, message
    expected_meaning = (
        "for the whole stream" if key == "logs_tail" else "for every dead replica"
    )
    assert expected_meaning in message, message


# --------------------------------------------------------------------------
# Controls. Without these every case above also passes against a validator
# that refuses everything -- including -1, which is a shipped feature.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("good", ALLOWED)
def test_every_honoured_value_is_still_accepted_at_the_top_level(key, good):
    kwargs = {"logs_tail": 30, "n_previous_replica": 0}
    kwargs[key] = good
    _validate_log_counts(**kwargs)


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("good", ALLOWED)
def test_every_honoured_value_is_still_accepted_in_an_override(key, good):
    _validate_deployment_logs_map({DEP: {key: good}})


@pytest.mark.parametrize("key", KEYS)
def test_the_boundary_is_exactly_between_minus_one_and_minus_two(key):
    """The one assertion that fails if the bound is moved in either direction.

    Off by one toward 0 and ``-1`` -- the whole-stream read, and the whole
    reason this is not a ``>= 0`` check -- stops working. Off by one the other
    way and ``-2`` is back to returning a 500.
    """
    _validate_log_count(key, -1, "get_app_status")

    with pytest.raises(ValueError):
        _validate_log_count(key, -2, "get_app_status")


def test_the_two_surfaces_cannot_disagree_about_a_single_value():
    """Both doors are checked by one function, so they cannot drift apart.

    Asserted by exercising them against the same values rather than by reading
    the source: a later edit could reintroduce a second, slightly different
    copy of the rule in either place and every test above would still pass.
    """
    for key in KEYS:
        for value in BELOW:
            kwargs = {"logs_tail": 30, "n_previous_replica": 0, key: value}
            with pytest.raises(ValueError):
                _validate_log_counts(**kwargs)
            with pytest.raises(ValueError):
                _validate_deployment_logs_map({DEP: {key: value}})
        for value in ALLOWED:
            kwargs = {"logs_tail": 30, "n_previous_replica": 0, key: value}
            _validate_log_counts(**kwargs)
            _validate_deployment_logs_map({DEP: {key: value}})


# --------------------------------------------------------------------------
# The other half of the nit: the CLI's help text
# --------------------------------------------------------------------------
#
# ``bioengine apps status --logs`` and ``bioengine apps logs --tail`` both
# promise that 0 means "no lines" and -1 means "the whole stream". Neither
# meaning is the CLI's: both are implemented in the WORKER, which is a separate
# release the user may be several versions behind on. Measured from this repo's
# own history, with the version read out of ``bioengine/_version.py`` at each
# commit and confirmed published to the registry:
#
#   0.16.164  "Make logs_tail=0 mean no log lines, instead of a thousand of
#              them" -- before it, 0 is falsy in Ray's log agent and becomes
#              its 1000-line default.
#   0.16.166  "Make logs_tail=-1 return the whole log, ..." -- before it, -1
#              read from offset 0 and stopped after one 64 KiB chunk, so it
#              returned the OLDEST 64 KiB, not a bigger tail.
#
# So the help text was true of the worker in this repo and false of any worker
# older than those two releases, while saying nothing about which. The fix
# names the versions. Deleting the sentence was the cheap alternative and is
# worse: it is the only place a user learns the special values exist at all.


def _option_help(command, option_name):
    for param in command.params:
        if param.name == option_name:
            return param.help
    raise AssertionError(
        f"{command.name} has no --{option_name}; this test is pinning a flag "
        f"that no longer exists, which is not the same as the flag being fine."
    )


HELP_SURFACES = [
    ("apps status --logs", status_command, "logs_tail"),
    ("apps logs --tail", logs_command, "tail"),
]


@pytest.mark.parametrize("label, command, option", HELP_SURFACES)
def test_the_help_text_still_tells_the_user_the_special_values_exist(
    label, command, option
):
    """The control for the test below. Satisfying the version rule by DELETING
    the promise would be a regression, not a fix, so the promise is pinned
    first."""
    help_text = _option_help(command, option)
    assert "0 for none" in help_text, label
    assert "-1" in help_text, label


@pytest.mark.parametrize("label, command, option", HELP_SURFACES)
def test_a_help_text_that_promises_a_special_value_names_the_version(
    label, command, option
):
    """Asserted as "a worker version appears", not as a fixed string.

    The versions themselves are facts about history and will not change, but
    the surrounding sentence is prose somebody will reasonably rewrite. What
    must survive a rewrite is that the reader is told the meaning belongs to a
    worker release.
    """
    help_text = _option_help(command, option)
    versions = re.findall(r"\b0\.\d+\.\d+\b", help_text)
    assert versions, f"{label}: promises 0/-1 but names no worker version"
    assert "worker" in help_text.lower(), label


@pytest.mark.parametrize("label, command, option", HELP_SURFACES)
def test_the_help_text_says_a_value_below_minus_one_is_refused(label, command, option):
    """The user-facing half of the bound above. A refusal the help text does
    not mention is discovered by hitting it."""
    help_text = _option_help(command, option)
    assert "below -1" in help_text, label
    assert "refused" in help_text, label
