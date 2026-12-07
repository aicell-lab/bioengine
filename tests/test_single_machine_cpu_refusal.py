"""The single-machine CPU refusal has to name the flag, not the attribute.

The value is REQUIRED in ``--mode single-machine``: the default is 0 and 0 is
refused, so the only way to start is to pass it. That is a defensible design --
see the row this file came from -- but it makes the refusal the entire user
interface for the requirement, and the refusal named ``head_num_cpus``, a
constructor attribute that appears nowhere on the command line.

WHY A TEST AND NOT JUST THE MESSAGE. The message is the fix, so a refactor that
reworded it back to naming the attribute would restore the whole defect while
every other test stayed green: nothing else in the suite reads this string. The
cases below are deliberately about CONTENT, not the exact sentence -- the flag
spelling, the mode, and the fact that a value is required -- so rewording is
free and dropping the actionable part is not.

The RED these kill: replacing the new message with the old one-liner
("When running on a single machine, 'head_num_cpus' must be greater than 0")
turns the flag-spelling and required-ness cases red and leaves the rest of the
suite untouched.
"""

import pytest

from bioengine.cluster.ray_cluster import RayCluster


def _refusal(**overrides):
    """The ValueError text from a single-machine construction with 0 CPUs.

    Constructed with ``object.__new__`` would skip the check entirely, so this
    goes through the real ``__init__`` and relies on the check being reached
    before anything that needs a cluster. If a future change moves the check
    after some I/O, this raises something else and the cases below fail loudly
    rather than passing on a message nobody sees.
    """
    kwargs = dict(mode="single-machine", head_num_cpus=0)
    kwargs.update(overrides)
    with pytest.raises(ValueError) as excinfo:
        RayCluster(**kwargs)
    return str(excinfo.value)


def test_the_refusal_names_the_command_line_flag():
    msg = _refusal()
    assert "--head-num-cpus" in msg, (
        "the refusal does not name the flag the user has to set, so a reader on "
        f"the command line has to go to the source to find it: {msg!r}"
    )


def test_the_refusal_says_a_value_is_required_in_this_mode():
    msg = _refusal()
    low = msg.lower()
    assert "single-machine" in low, f"the refusal does not say which mode: {msg!r}"
    assert "needs" in low or "required" in low or "no usable default" in low, (
        "the refusal states a constraint without saying the value is required "
        f"in this mode, which is what makes the default unusable: {msg!r}"
    )


def test_the_refusal_suggests_a_value():
    msg = _refusal()
    assert any(
        tok in msg for tok in ("--head-num-cpus 2", "above 0")
    ), f"the refusal does not suggest what to pass: {msg!r}"


def test_the_refusal_still_addresses_the_constructor_caller():
    """Both callers reach this line, so the wording has to serve both."""
    msg = _refusal()
    assert "head_num_cpus" in msg, (
        "the refusal names only the CLI flag, but RayCluster is also constructed "
        f"directly (bioengine/worker/worker.py), and that caller is left out: {msg!r}"
    )


@pytest.mark.parametrize("mode", ["slurm", "external-cluster"])
def test_the_other_modes_are_not_refused_for_this(mode):
    """The control. Without it, a check that refused every mode would pass above.

    These modes get their workers elsewhere, so 0 head CPUs is correct for them
    and must not raise THIS error. They may raise something else -- they need
    cluster coordinates this call does not give them -- so the assertion is on
    the message, not on the absence of an exception.
    """
    try:
        RayCluster(mode=mode, head_num_cpus=0)
    except Exception as e:  # noqa: BLE001 - any other failure is fine here
        assert "--head-num-cpus" not in str(e), (
            f"mode {mode!r} was refused for lacking head CPUs, which it does not "
            f"need: {e}"
        )
