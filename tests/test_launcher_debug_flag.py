"""``--debug`` means the same thing wherever it appears, or the launcher refuses.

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
  That is the shape of defect worth a test: a run that reports success for code
  it never loaded.

THE ASSERTION THAT MATTERS IS A REAL PARSE. An earlier version of this file
checked whether the token after ``--debug`` looked like a flag. That assertion
was VACUOUS: the launcher always re-appends ``--debug`` LAST, so there is never
a token after it, and the check passed for argument lists the worker rejects --
including ``['yes', '--mode', 'slurm', '--debug']``. Every case below feeds the
forwarded list to the worker's own ``create_parser()``, so "the worker accepts
this" is answered by the worker.

The launcher's own code is executed rather than reimplemented: the shell
function definitions and the ``--debug`` decision are sliced out of the script
by anchors that do not depend on how the flag is read, and the decision's ``if``
predicate is sliced too, so "is the bind enabled" is decided by the script. A
reimplementation would keep passing after the script stopped agreeing with it.
"""

import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

from bioengine.worker.__main__ import create_parser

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


class Result:
    """What the launcher did with one argument list."""

    def __init__(self, rc, enabled, forwarded, stderr):
        self.rc = rc
        self.enabled = enabled
        self.forwarded = forwarded
        self.stderr = stderr

    @property
    def refused(self):
        return self.rc != 0

    def __repr__(self):
        return (
            f"Result(rc={self.rc}, enabled={self.enabled}, "
            f"forwarded={self.forwarded!r})"
        )


def _run(args, strict=False):
    """Run the launcher's own --debug handling over ``args``.

    A non-zero exit is a legitimate outcome, not a harness failure: refusing a
    spelling it cannot forward safely is half of what this function is for. So
    the return code is reported rather than asserted away.

    ``strict`` prepends ``set -e``. It is a parameter rather than the default
    because the launcher does not set ``-e`` today, so the lax run is the one
    that reflects production; the strict run exists to keep an answer carried in
    an exit status from becoming an abort if it ever does. See
    ``test_every_accepted_spelling_behaves_the_same_under_set_e``.
    """
    functions, decision, predicate = _slice_launcher()
    arg_literal = " ".join(f'"{a}"' for a in args)
    script = (
        ("set -e\n" if strict else "")
        + textwrap.dedent(
            """\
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
    )
    proc = subprocess.run(
        [BASH, "-c", script], capture_output=True, text=True, timeout=60
    )
    out = proc.stdout.splitlines()
    enabled = "ENABLED=yes" in out
    forwarded = []
    if "FORWARDED_BEGIN" in out and "FORWARDED_END" in out:
        begin, end = out.index("FORWARDED_BEGIN"), out.index("FORWARDED_END")
        forwarded = out[begin + 1 : end]
    return Result(proc.returncode, enabled, forwarded, proc.stderr)


def _worker_accepts(forwarded):
    """Does the WORKER's own parser accept this argument list?

    ``create_parser`` is imported from the worker rather than modelled, because
    the claim under test is about what the worker does. ``--mode`` is required,
    so it is supplied when the case has not already.

    Returns (ok, message).
    """
    argv = list(forwarded)
    if "--mode" not in argv:
        argv = ["--mode", "slurm"] + argv
    parser = create_parser()
    try:
        parser.parse_args(argv)
    except SystemExit as exc:
        return False, f"the worker's parser rejected {argv!r} (SystemExit {exc.code})"
    return True, ""


# ── spellings the launcher must ACCEPT, with the bind ON ─────────────────────
ON_SPELLINGS = [
    (["--mode", "slurm", "--debug"], "trailing bare flag"),
    (["--debug", "--mode", "slurm"], "leading bare flag"),
    (["--mode", "slurm", "--debug=true"], "--debug=true"),
    (["--mode", "slurm", "--debug=1"], "--debug=1"),
    (["--mode", "slurm", "--debug=True"], "--debug=True (case)"),
    (["--mode", "slurm", "--debug=YES"], "--debug=YES (case + word)"),
    (["--mode", "slurm", "--debug", "true"], "--debug true"),
    (["--mode", "slurm", "--debug", "True"], "--debug True (case)"),
    (["--mode", "slurm", "--debug", "yes"], "--debug yes"),
    (["--mode", "slurm", "--debug", "on"], "--debug on"),
    (["--debug", "--mode", "slurm", "--server-url", "https://e"], "bare, middle"),
]

# ── spellings the launcher must ACCEPT, with the bind OFF ────────────────────
OFF_SPELLINGS = [
    (["--mode", "slurm", "--debug", "false"], "--debug false"),
    (["--mode", "slurm", "--debug", "False"], "--debug False (case)"),
    (["--mode", "slurm", "--debug", "no"], "--debug no"),
    (["--mode", "slurm", "--debug", "off"], "--debug off"),
    (["--mode", "slurm", "--debug=false"], "--debug=false"),
    (["--mode", "slurm", "--debug=False"], "--debug=False (case)"),
    (["--mode", "slurm", "--debug=0"], "--debug=0"),
]


@pytest.mark.parametrize("args, label", ON_SPELLINGS)
def test_an_accepted_on_spelling_enables_the_bind(args, label):
    """Position and punctuation must not decide whether the checkout is bound.

    The trailing case is the one that used to fail, and it failed SILENTLY: it
    ran the published image while reporting nothing, so a branch validation
    came back green for code that was never loaded.
    """
    r = _run(args)
    assert not r.refused, f"{label}: the launcher refused {args}: {r.stderr}"
    assert r.enabled, f"{label}: the bind was not enabled by {args} ({r})"


@pytest.mark.parametrize("args, label", OFF_SPELLINGS)
def test_an_accepted_off_spelling_leaves_the_bind_alone(args, label):
    """An explicit falsey value asks for it OFF, and presence-detection says ON.

    Both separators, because they are parsed by different branches and only one
    of them used to carry the full word list.
    """
    r = _run(args)
    assert not r.refused, f"{label}: the launcher refused {args}: {r.stderr}"
    assert not r.enabled, f"{label}: {args} enabled the bind"
    assert "--debug" not in r.forwarded, (
        f"{label}: --debug was still forwarded, so the worker would turn debug "
        f"logging on after being told not to: {r.forwarded}"
    )


@pytest.mark.parametrize("args, label", ON_SPELLINGS + OFF_SPELLINGS)
def test_the_worker_accepts_every_spelling_the_launcher_accepts(args, label):
    """A spelling this launcher takes must be one the WORKER can parse.

    Decided by the worker's own ``create_parser()``. The heuristic this
    replaced -- "is the token after --debug a flag?" -- could not fail, because
    ``--debug`` is always re-appended last, and it passed
    ``['yes', '--mode', 'slurm', '--debug']``, which the worker rejects with
    ``unrecognized arguments: yes``.
    """
    r = _run(args)
    assert not r.refused, f"{label}: the launcher refused {args}: {r.stderr}"
    ok, why = _worker_accepts(r.forwarded)
    assert ok, f"{label}: launcher forwarded {r.forwarded!r} -- {why}"


# ── spellings the launcher must REFUSE, loudly ───────────────────────────────
REFUSED = [
    (["--mode", "slurm", "--debug", "maybe"], "a non-boolean word"),
    (["--mode", "slurm", "--debug=maybe"], "a non-boolean word, equals form"),
    (["--mode", "slurm", "--debug", "2"], "a number that is not 0 or 1"),
    (["--mode", "slurm", "--deb"], "an abbreviation"),
    (["--mode", "slurm", "--debu"], "a longer abbreviation"),
    (["--mode", "slurm", "--deb=true"], "an abbreviation with a value"),
    (["--mode", "slurm", "--debug", ""], "an empty value"),
    (["--mode", "slurm", "--debug="], "an empty value, equals form"),
]


@pytest.mark.parametrize("args, label", REFUSED)
def test_a_spelling_that_cannot_be_forwarded_safely_is_refused_loudly(args, label):
    """Refusing beats guessing, and silence is the one unacceptable answer.

    Two reasons a spelling lands here:

    * a value that is not a boolean. The worker declares no positionals, so a
      bare word after ``--debug`` can never be valid; leaving it in place is
      what produced ``unrecognized arguments: yes`` from a spelling the
      launcher had just accepted.
    * an abbreviation. The worker's argparse has ``allow_abbrev``, so ``--deb``
      parses as ``debug=True`` there while an exact match here reads it as
      absent -- debug logging on, bind off, published image running. That is
      this row's silent substitution through a shorter spelling.
    """
    r = _run(args)
    assert r.refused, (
        f"{label}: {args} was NOT refused. enabled={r.enabled} "
        f"forwarded={r.forwarded!r}"
    )
    assert (
        "Error:" in r.stderr
    ), f"{label}: refused with no explanation on stderr: {r.stderr!r}"


@pytest.mark.parametrize("args, label", REFUSED)
def test_a_refusal_explains_itself_rather_than_just_failing(args, label):
    """The message has to name the flag, or the operator cannot act on it."""
    r = _run(args)
    assert (
        "--debug" in r.stderr
    ), f"{label}: the message never names --debug: {r.stderr!r}"


def test_absent_means_off_and_forwards_nothing():
    """The default case, so a change that enables it for everyone is caught."""
    r = _run(["--mode", "slurm", "--server-url", "https://example"])
    assert not r.refused
    assert not r.enabled
    assert "--debug" not in r.forwarded


def test_the_other_arguments_survive_unchanged():
    """Normalising the flag must not drop or reorder anybody else's arguments.

    The rewrite walks the whole array, so an off-by-one in a value-consuming
    branch would eat the NEXT argument -- invisible to every assertion above.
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
    r = _run(args)
    assert not r.refused, r.stderr
    for flag, value in (
        ("--mode", "slurm"),
        ("--worker-workspace-dir", "/tmp/wws"),
        ("--head-num-gpus", "0"),
    ):
        assert flag in r.forwarded, f"{flag} was dropped: {r.forwarded}"
        assert (
            r.forwarded[r.forwarded.index(flag) + 1] == value
        ), f"{flag}'s value changed: {r.forwarded}"


def test_a_consumed_value_does_not_eat_the_following_argument():
    """The value-consuming branch advances by two; one too many loses an argument."""
    args = ["--mode", "slurm", "--debug", "false", "--head-num-cpus", "4"]
    r = _run(args)
    assert not r.refused, r.stderr
    assert not r.enabled
    assert "--head-num-cpus" in r.forwarded, r.forwarded
    assert r.forwarded[r.forwarded.index("--head-num-cpus") + 1] == "4", r.forwarded
    ok, why = _worker_accepts(r.forwarded)
    assert ok, why


@pytest.mark.parametrize("args,label", ON_SPELLINGS + OFF_SPELLINGS)
def test_every_accepted_spelling_behaves_the_same_under_set_e(args, label):
    """An answer carried in an exit status must not become an abort under ``-e``.

    The word test inside the launcher answers with its return code -- 0 for a
    true word, 1 for a false one -- so a bare call makes "this flag is off" a
    FAILING command. The launcher sets no ``-e``, so nothing is broken today;
    but one added later would turn every off-spelling into an exit 1 with no
    message, no result and no bind, which is precisely the silent substitution
    the rest of this file exists to prevent. Measured before the fix, on
    ``--debug false``: rc=1 and empty stdout under ``set -e``, against rc=0 and
    ``RESULT=false`` without it.

    Asserted as EQUALITY between the two runs rather than against hardcoded
    expectations, so this keeps meaning the same thing if the accepted spellings
    change.
    """
    lax = _run(args)
    strict = _run(args, strict=True)
    assert strict.rc == lax.rc, (
        f"{label}: exit {lax.rc} without `set -e` and {strict.rc} with it. "
        f"An answer carried in an exit status is being propagated instead of "
        f"captured. stderr={strict.stderr!r}"
    )
    assert strict.enabled == lax.enabled, (
        f"{label}: the bind decision changed under `set -e` "
        f"({lax.enabled} -> {strict.enabled})"
    )
    assert strict.forwarded == lax.forwarded, (
        f"{label}: the forwarded arguments changed under `set -e` "
        f"({lax.forwarded!r} -> {strict.forwarded!r})"
    )
