"""``--debug`` means the same thing wherever it appears on the command line.

The launcher reads ``--debug`` to decide whether to bind the host checkout over
the image's own code, and the worker ALSO declares ``--debug`` as a
``store_true``. Two readers, one token, and the launcher used to read it with
``get_arg_value``, which returns the NEXT token and does not strip the flag. So
its meaning depended on its position, and it failed in opposite directions on
either side:

* ``--debug true`` enabled the bind here and then handed argparse a value it
  does not take, killing the worker with ``unrecognized arguments: true``.
* ``--debug`` as the FINAL argument fell through ``get_arg_value``'s
  ``i+1 < len`` bounds test to the ``"false"`` default: the bind did not happen,
  nothing said so, and the worker started normally. Measured on a real site --
  no bind line, no argparse complaint, worker up, and the file the checkout's
  worker writes absent, because the container was running the published image.
  That is the shape of defect worth a test: a validation run that reports
  success for code it never loaded.
* ``--debug --some-other-flag`` worked, by the accident that the following
  token was truthy.

These tests run the launcher's OWN code rather than a reimplementation of it:
the shell function definitions and the ``--debug`` decision are sliced out of
the script by anchors and executed in bash. A reimplementation would keep
passing after the script stopped agreeing with it.

The decision's predicate is sliced out too, so "is the bind enabled" is decided
by the script's own ``if``, not by this file's idea of what truthy means.
"""

import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = REPO_ROOT / "scripts" / "start_hpc_worker.sh"

BASH = shutil.which("bash")

pytestmark = pytest.mark.skipif(BASH is None, reason="bash is required")


def _slice_launcher():
    """The function definitions, the --debug decision, and its predicate.

    Anchored on comments and code that exist independently of how ``--debug``
    is read, so this keeps working across a change to that reading -- which is
    the point, since the failing case has to be expressible against both.
    """
    source = LAUNCHER.read_text(encoding="utf-8")

    fn_start = source.index("get_arg_value() {")
    fn_end = source.index("# Function to define bind mounts")
    functions = source[fn_start:fn_end]

    dec_start = source.index("# Check if the flag `--debug` is set")
    # Everything from the anchor up to the decision's own `if`. Whatever sets
    # DEBUG_MODE lives in here, in either version.
    if_at = source.index("\nif [[", dec_start)
    decision = source[dec_start:if_at]

    # The predicate, without the `if `/`; then` scaffolding, so the test can
    # ask the script's own question in a shape it can wrap.
    if_line_end = source.index("\n", if_at + 1)
    if_line = source[if_at + 1 : if_line_end].strip()
    assert if_line.startswith("if ") and if_line.endswith("; then"), if_line
    predicate = if_line[len("if ") : -len("; then")]

    assert "DEBUG_MODE" in decision, decision
    return functions, decision, predicate


def _run(args):
    """Return (enabled, forwarded_args) for this argument list.

    ``enabled`` is the verdict of the launcher's own predicate; ``forwarded``
    is what python would be handed.
    """
    functions, decision, predicate = _slice_launcher()
    arg_literal = " ".join(f'"{a}"' for a in args)
    script = textwrap.dedent(
        """\
        set -e
        BIOENGINE_WORKER_ARGS=({args})
        WORKING_DIR=/does/not/matter
        {functions}
        {decision}
        if {predicate}; then echo "ENABLED=yes"; else echo "ENABLED=no"; fi
        echo "FORWARDED_BEGIN"
        for a in "${{BIOENGINE_WORKER_ARGS[@]}}"; do echo "$a"; done
        echo "FORWARDED_END"
        """
    ).format(
        args=arg_literal,
        functions=functions,
        decision=decision,
        predicate=predicate,
    )
    proc = subprocess.run(
        [BASH, "-c", script], capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, f"bash failed: {proc.stderr}\n{proc.stdout}"
    out = proc.stdout.splitlines()
    enabled = "ENABLED=yes" in out
    begin, end = out.index("FORWARDED_BEGIN"), out.index("FORWARDED_END")
    return enabled, out[begin + 1 : end]


# Every spelling an operator might reasonably use, and where it sits.
TRAILING = ["--mode", "slurm", "--debug"]
LEADING = ["--debug", "--mode", "slurm"]
EQUALS_TRUE = ["--mode", "slurm", "--debug=true"]
EQUALS_ONE = ["--mode", "slurm", "--debug=1"]
SPACE_TRUE = ["--mode", "slurm", "--debug", "true"]
MIDDLE = ["--debug", "--mode", "slurm", "--server-url", "https://example"]


@pytest.mark.parametrize(
    "args, label",
    [
        (TRAILING, "trailing bare flag"),
        (LEADING, "leading bare flag"),
        (EQUALS_TRUE, "--debug=true"),
        (EQUALS_ONE, "--debug=1"),
        (SPACE_TRUE, "--debug true"),
        (MIDDLE, "bare flag in the middle"),
    ],
)
def test_every_spelling_enables_the_bind(args, label):
    """Position must not decide whether the checkout is bound over the image.

    The trailing case is the one that used to fail, and it failed SILENTLY: it
    ran the published image while reporting nothing, so a branch validation
    came back green for code that was never loaded.
    """
    enabled, _ = _run(args)
    assert enabled, f"{label}: the bind was not enabled by {args}"


@pytest.mark.parametrize(
    "args, label",
    [
        (TRAILING, "trailing bare flag"),
        (LEADING, "leading bare flag"),
        (EQUALS_TRUE, "--debug=true"),
        (EQUALS_ONE, "--debug=1"),
        (SPACE_TRUE, "--debug true"),
        (MIDDLE, "bare flag in the middle"),
    ],
)
def test_no_spelling_hands_argparse_something_it_rejects(args, label):
    """The worker's ``--debug`` is ``store_true``, so a value kills it.

    ``--debug true`` used to forward the literal ``true``, and the worker died
    with ``unrecognized arguments: true`` before it constructed anything -- a
    launcher-accepted spelling that the worker refuses.
    """
    _, forwarded = _run(args)
    assert "--debug" in forwarded, f"{label}: the worker lost its own --debug"
    idx = forwarded.index("--debug")
    after = forwarded[idx + 1 :]
    assert not after or after[0].startswith("-"), (
        f"{label}: a bare value {after[0]!r} follows --debug in the forwarded "
        f"arguments; the worker's store_true will reject it. forwarded={forwarded}"
    )
    for token in ("true", "True", "1", "false", "0"):
        assert (
            token not in forwarded
        ), f"{label}: {token!r} is still in the forwarded arguments: {forwarded}"


def test_an_explicit_false_is_off_rather_than_present():
    """``--debug false`` asks for it OFF, and presence-detection would say ON.

    Both the space and equals forms, since the two are parsed by different
    branches and only one of them used to exist.
    """
    for args in (
        ["--mode", "slurm", "--debug", "false"],
        ["--mode", "slurm", "--debug=false"],
        ["--mode", "slurm", "--debug=0"],
    ):
        enabled, forwarded = _run(args)
        assert not enabled, f"{args} enabled the bind"
        assert "--debug" not in forwarded, (
            f"{args} still forwarded --debug, so the worker would turn debug "
            f"logging on after being told not to: {forwarded}"
        )
        for token in ("false", "0"):
            assert token not in forwarded, forwarded


def test_absent_means_off_and_forwards_nothing():
    """The default case, so a change that enables it for everyone is caught."""
    enabled, forwarded = _run(["--mode", "slurm", "--server-url", "https://example"])
    assert not enabled
    assert "--debug" not in forwarded


def test_the_other_arguments_survive_unchanged():
    """Normalising the flag must not drop or reorder anybody else's arguments.

    The rewrite walks the whole array, so an off-by-one in the value-consuming
    branch would eat the NEXT argument -- which would be invisible to every
    assertion above.
    """
    args = [
        "--mode",
        "slurm",
        "--debug",
        "--worker-workspace-dir",
        "/tmp/wws",
        "--head-num-gpus",
        "0",
    ]
    _, forwarded = _run(args)
    for pair in (
        ("--mode", "slurm"),
        ("--worker-workspace-dir", "/tmp/wws"),
        ("--head-num-gpus", "0"),
    ):
        assert pair[0] in forwarded, f"{pair[0]} was dropped: {forwarded}"
        assert (
            forwarded[forwarded.index(pair[0]) + 1] == pair[1]
        ), f"{pair[0]}'s value changed: {forwarded}"
