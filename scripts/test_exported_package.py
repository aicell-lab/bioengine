#!/usr/bin/env python3
"""Does this model package pass model-runner's test, INCLUDING its inference check?

A fine-tuned model is only useful if it can leave the training app as a standard
bioimage.io package that passes model-runner's test, INCLUDING its inference
check. This answers that for one package, with an exit code a CI step or a UI
can act on.

## Why the verdict is not just `status == "passed"`

A report whose `inference_check` is `skipped` still reports top-level
`status: passed`, and still scores above model-runner's runnability floor:
`_compute_report_score` grants +4 for a passing top-level status INDEPENDENTLY
of the +2 for a passing inference check, so a skipped check clears
`_INFERENCE_PASS_SCORE = 3.0` on its own. Every micro-SAM model in
the zoo is in exactly that state -- `status: passed`, `inference_check: skipped`,
because it declares its own conda environment.

So a gate that reads `status` alone calls a package good when nothing ever ran an
inference on it. **This script requires BOTH**, and `--allow-skipped-inference`
is the only way to say otherwise, which is deliberately awkward.

## Submitting is not finishing

`test()` returns a `test_run_id` immediately; the result arrives by polling
`get_test_status(test_run_id=...)`. The kwarg is `test_run_id`, not `run_id`.
The service resolves to a plain dict of callables, so it is `svc["test"]`, not
`svc.test`.

## "The package failed" and "the run failed" are different answers

A gate that cannot tell them apart is worse than no gate, because the obvious
reading of a FAIL is "fix the model". So the exit codes separate them:

| code | meaning | a verdict on the package? |
|---|---|---|
| 0 | passed, and an inference check really ran | yes |
| 1 | top-level `status` is not `passed` | yes |
| 2 | passed but `inference_check` was SKIPPED | yes, a weaker one |
| 3 | `inference_check` is some other value | yes |
| 4 | the report says it is not trustworthy | no |
| 5 | no terminal state inside `--timeout` | no |
| 6 | terminal state carrying no report at all | no |
| 7 | the RUN failed (`state: failed`) | **no** |
| 8 | polling could not reach the run | **no** |
| 9 | could not connect, or the submit was refused | **no** |
| 10 | the run was CANCELLED | **no** |
| 11 | the HARNESS itself could not run | **no** |
| 64 | bad usage (unknown flag, missing argument) | **no** |
| 130 | interrupted (SIGINT, or cancelled from outside) | **no** |

Everything in the right-hand "no" column is in `NOT_A_PACKAGE_VERDICT`, which
this module exports so a caller can branch on "did this even run" without
re-deriving the list.

64 rather than argparse's default of 2 on purpose: 2 already means "passed but
the inference check was SKIPPED", so leaving argparse there would let a mistyped
flag be read as a verdict about a model.

11 and 130 exist for the same reason, one layer further down: **CPython exits 1
for both a string `SystemExit` and an uncaught `CancelledError`**, and 1 is this
script's code for "the package failed its test". So neither may be left to
Python's default. Measured 2026-12-07 on CPython 3.8.10 and 3.11.18 (the CI
image), out of `asyncio.run`:

| raised | exit status |
|---|---|
| `SystemExit("HARNESS-BROKEN: …")` | **1** — the defect |
| `SystemExit(11)` | 11 |
| `KeyboardInterrupt` | 130 |
| `asyncio.CancelledError` | **1** — the defect |

Hence: the harness-broken check raises `SystemExit(EXIT_HARNESS_BROKEN)` and
prints its explanation itself, `KeyboardInterrupt` is left to propagate (130 is
already what CPython produces, and it is listed above so a caller branching on
the set recognises it), and `CancelledError` is converted explicitly, because
propagating *that* one is indistinguishable from a failed package.

7 and 8 are the ones that bite. A run whose artifact does not exist comes back
`state: failed` with `result={"error": ...}` — a non-empty dict, so a "no
report" check does not catch it, and reading `status` off it yields `None`,
which looks exactly like a model that failed its test. This script prints that
error and exits 7 instead. Separately, `get_test_status` keeps run state in the
Entry replica's memory and RAISES for an id it does not know, so a poll that
lands on another replica is an exception, not a result: that is exit 8.

## There is no version parameter

`test()` takes `model_id`, `stage`, `custom_environment` and `cache` — and no
`version`. Passing one raises `TypeError: got an unexpected keyword argument
'version'`, measured against the deployed service. The only version choice the
service offers is which SLOT to test: `--stage` tests the staged version and
publishes its report to `staged/`, the default tests the committed version and
publishes to `published/`. Use `--stage` while iterating; a claim that an
exported package passes should be made against the committed version, because a
staged version is not what a deploy would serve.

## Declaring an environment does not select it

`custom_environment` defaults to `None`, which means "inherit the environment of
this model's prior report, falling back to False when there is none". So a
FRESH export that declares its own conda environment is still tested in the
default runtime on its first run, and one that needs a package the runtime does
not ship fails at load with `ModuleNotFoundError`. That is not a property of the
package; it is which environment the caller asked for. Pass
`--custom-environment` to ask for the declared one.

## cache

`test()` returns a CACHED report by default, which is global and says nothing
about this build. Pass `--cache skip` for a package whose test must prove
something about the bytes you just uploaded. Do NOT pass it casually against a
published zoo model: a skip-cache run publishes a fresh report onto that
model's report artifact, which is shared state.

## Uploading is NOT this script's job, and no existing tool does it either

An earlier version of this docstring said `scripts/upload_app.py` already
uploads a package. **It does not** — it goes through
`create_application_from_files`, which requires a manifest with
`type: ray-serve`. That is a BioEngine app, not a bioimage.io RDF package, so
pointing it at an exported model directory is not a path that works. Getting an
exported directory to a committed, testable artifact version is the exporter's
job and is not solved here; this script starts from a model id that already
exists. Said plainly because the gap is easy to miss: judging and uploading in
one step would also make the result impossible to re-run against the same bytes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from typing import Any, Dict, Optional

SERVER_URL = "https://hypha.aicell.io"
SERVICE_ID = "bioimage-io/model-runner"
# The states model-runner actually emits. "error" is NOT one of them -- an
# earlier version of this tuple invented it, which cost nothing only because
# "failed" was already listed beside it.
TERMINAL = ("completed", "failed", "cancelled")

EXIT_OK = 0
EXIT_STATUS_NOT_PASSED = 1
EXIT_INFERENCE_SKIPPED = 2
EXIT_INFERENCE_OTHER = 3
EXIT_UNTRUSTWORTHY = 4
EXIT_TIMEOUT = 5
EXIT_NO_REPORT = 6
EXIT_RUN_FAILED = 7
EXIT_POLL_UNREACHABLE = 8
# Could not reach the service, or the submit itself was refused. Separate from 8
# because nothing was ever queued: there is no run to come back to. Review found
# this path exiting 1 -- an uncaught exception from `_connect` or from `test()`
# propagated out of `main` and Python exited 1, which is this script's code for
# "the package failed its test". That is the same defect round 1 refused as F1;
# removing the one flag that triggered it left the path open.
EXIT_SUBMIT_FAILED = 9
# A cancelled run gets its own code rather than sharing 7. Both mean "no verdict
# was produced", but "someone cancelled this, retry" and "it failed, perhaps for
# good" are different things for a caller to do next, and stdout was the only
# way to tell them apart.
EXIT_CANCELLED = 10
# The harness itself could not run: the service did not resolve to the dict of
# callables this script calls. Its own code because it is not a statement about
# any package. It MUST be an int passed to SystemExit -- a string SystemExit
# makes CPython exit 1, which is "the package failed its test". That was this
# path's behaviour until round 2 found it, and it is the same defect as F1 and
# B1 reached through the one route those fixes did not cover.
EXIT_HARNESS_BROKEN = 11
# EX_USAGE from sysexits.h. NOT argparse's default of 2, because 2 is this
# script's code for "passed but the inference check was SKIPPED" -- a verdict
# about a package. Leaving argparse on 2 would let a mistyped flag be read as a
# statement about a model, which is the same confusion the 7/8 split exists to
# remove, one layer up.
EXIT_USAGE = 64
# 128 + SIGINT, which is already what CPython produces for an uncaught
# KeyboardInterrupt (measured on 3.8.10 and 3.11.18), so that one is left to
# propagate. An uncaught CancelledError exits 1 instead, so it is converted to
# this code rather than propagated -- see the table in the module docstring.
EXIT_INTERRUPTED = 130

# Exit codes that are NOT a verdict on the package. Kept as data so a caller can
# import it and branch on "did this even run" without duplicating the list.
# EXIT_USAGE belongs here: the documented table calls 64 "not a verdict on the
# package", and a caller branching on this set -- which is what exporting it
# invites -- would otherwise read a mistyped flag as a statement about a model.
NOT_A_PACKAGE_VERDICT = frozenset(
    {
        EXIT_UNTRUSTWORTHY,
        EXIT_TIMEOUT,
        EXIT_NO_REPORT,
        EXIT_RUN_FAILED,
        EXIT_POLL_UNREACHABLE,
        EXIT_SUBMIT_FAILED,
        EXIT_CANCELLED,
        EXIT_HARNESS_BROKEN,
        EXIT_USAGE,
        EXIT_INTERRUPTED,
    }
)


class _Parser(argparse.ArgumentParser):
    """An ArgumentParser whose usage errors exit EXIT_USAGE, not 2."""

    def error(self, message):  # noqa: D102 - argparse's own contract
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def _parse_args(argv=None) -> argparse.Namespace:
    p = _Parser(description=__doc__.splitlines()[0])
    p.add_argument("model_id", help="zoo alias or <workspace>/<alias>")
    # NO --version: test() has no such parameter and passing one is a TypeError.
    # --stage is the only slot selector the service offers.
    p.add_argument(
        "--stage",
        action="store_true",
        help="test the STAGED version (report goes to staged/) "
        "instead of the committed one. For iteration; a claim "
        "that a package passes belongs to the committed version",
    )
    p.add_argument(
        "--custom-environment",
        action="store_true",
        help="run the test in the conda environment the model's own "
        "weights description declares. Without this the service "
        "inherits the environment of the model's prior report "
        "and falls back to the default runtime when there is "
        "none -- so a FRESH export that needs its own "
        "environment is otherwise tested in the wrong one",
    )
    p.add_argument(
        "--cache",
        choices=("default", "skip"),
        default="default",
        help="'skip' forces a real run AND publishes a fresh report",
    )
    p.add_argument("--timeout", type=float, default=1800.0)
    p.add_argument("--poll", type=float, default=15.0)
    p.add_argument("--server-url", default=SERVER_URL)
    p.add_argument("--service-id", default=SERVICE_ID)
    p.add_argument(
        "--allow-skipped-inference",
        action="store_true",
        help="accept inference_check=skipped as a pass. Only for a "
        "package that declares its own environment, and only "
        "while the declared-environment inference check is "
        "unimplemented",
    )
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    return p.parse_args(argv)


async def _connect(server_url: str, service_id: str):
    from hypha_rpc import connect_to_server

    # Anonymous on purpose: every model-runner call is anonymous, and a stale
    # token fails with a signature error that points at the service rather than
    # at the caller's shell.
    server = await connect_to_server({"server_url": server_url})
    svc = await server.get_service(service_id)
    if not hasattr(svc, "__getitem__"):
        # The message is printed here, and the SystemExit carries an INT.
        # Passing this text to SystemExit instead -- which is what this did
        # until round 2 -- makes CPython print it and exit 1, and 1 is this
        # script's code for "the package failed its test".
        print(
            "VERDICT: UNKNOWN -- HARNESS-BROKEN: the service did not resolve "
            "to a dict of callables; svc['test'] is how this service is "
            "called and that is not available. No test was submitted, so "
            "there is no verdict on the package.",
            file=sys.stderr,
        )
        raise SystemExit(EXIT_HARNESS_BROKEN)
    return server, svc


_EXC_LINE = re.compile(r"^\s*(?:[\w.]+\.)?(\w*(?:Error|Exception))\b\s*:\s*(\S.*)$")


def _error_summary(text: Any, limit: int = 3) -> list:
    """The most specific exception lines out of a remote traceback.

    Truncating a remote error to its first N characters throws the reason away.
    The failures this script reports arrive as a nested ``RemoteError`` whose
    first ~1200 characters are stack frames from inside the server; the sentence
    that says what went wrong is below them. Measured: a run against a
    nonexistent model id put ``KeyError: "Artifact with ID ... does not exist"``
    about 1200 characters in, so a head-truncated print showed only frames.

    So pick out the lines that actually name an exception, keep their order,
    drop duplicates and bare ``Traceback`` headers.
    """
    if not text:
        return []
    out, seen = [], set()
    for line in str(text).splitlines():
        m = _EXC_LINE.match(line)
        if not m:
            continue
        message = m.group(2).strip()
        if not message or message.startswith("Traceback"):
            continue
        rendered = f"{m.group(1)}: {message}"[:500]
        if rendered in seen:
            continue
        seen.add(rendered)
        out.append(rendered)
        if len(out) >= limit:
            break
    return out


def _verdict(report: Dict[str, Any], allow_skipped: bool) -> tuple:
    """(ok, exit_code, lines). Separated from IO so it is testable."""
    status = report.get("status")
    env = report.get("test_environment")
    ic = report.get("inference_check") or {}
    ic_status = ic.get("status")
    lines = [
        f"  status           : {status}",
        f"  test_environment : {env}",
        f"  inference_check  : {ic_status}",
    ]
    if ic.get("error"):
        lines.append(f"  inference reason : {str(ic['error'])[:300]}")
    if report.get("report_is_trustworthy") is False:
        lines.append(
            "  report_is_trustworthy: FALSE -- the report disowns "
            "itself, so it is not a verdict about the package either "
            "way. Do NOT read it as 'the model is bad'; re-run it."
        )
        return False, EXIT_UNTRUSTWORTHY, lines

    if status != "passed":
        lines.append(f"VERDICT: FAIL -- top-level status is {status!r}, not 'passed'.")
        return False, EXIT_STATUS_NOT_PASSED, lines

    if ic_status == "passed":
        lines.append(
            "VERDICT: PASS -- the package passed and an inference check "
            "actually ran in the environment model-runner serves in."
        )
        return True, EXIT_OK, lines

    if ic_status == "skipped":
        if allow_skipped:
            lines.append(
                "VERDICT: PASS UNDER --allow-skipped-inference -- the package "
                "passed but NO inference was ever run on it. This is not the "
                "same claim as a package that was actually exercised."
            )
            return True, EXIT_OK, lines
        lines.append(
            "VERDICT: FAIL -- status is 'passed' but the inference check was "
            "SKIPPED, so nothing ran an inference on this package. That is the "
            "state every declared-environment model is in. "
            "Pass --allow-skipped-inference only if you mean the weaker claim."
        )
        return False, EXIT_INFERENCE_SKIPPED, lines

    lines.append(f"VERDICT: FAIL -- inference_check is {ic_status!r}.")
    return False, EXIT_INFERENCE_OTHER, lines


def _report_submit_failure(
    what: str, exc: BaseException, may_be_queued: bool = False
) -> int:
    """Print a cause and return the non-verdict code for a failed submit.

    ``may_be_queued`` exists because the two call sites can claim different
    things. If the CONNECT failed, nothing reached the server and "no test was
    ever submitted" is true. If the SUBMIT failed, it may have been an RPC that
    timed out after the server already queued the run -- and with
    ``cache=skip`` a queued run goes on to publish a report. Round 2 found the
    old wording claiming the stronger thing in both cases.
    """
    causes = _error_summary(exc) or [f"{type(exc).__name__}: {str(exc)[:400]}"]
    if may_be_queued:
        print(
            f"VERDICT: UNKNOWN -- {what} failed, so there is no run id to "
            f"poll and no verdict on the package. A run may nevertheless "
            f"have been queued on the server."
        )
    else:
        print(
            f"VERDICT: UNKNOWN -- {what} failed, so no test was ever "
            f"submitted and there is no verdict on the package."
        )
    for line in causes:
        print(f"  cause: {line}")
    return EXIT_SUBMIT_FAILED


async def main(argv=None) -> int:
    args = _parse_args(argv)

    # WRAPPED, because an uncaught exception here exits 1 -- which this script
    # uses to mean "the package failed its test". An unreachable server, a
    # service id that does not resolve, or a synchronous refusal from test()
    # would all have been reported as a verdict about the model.
    try:
        server, svc = await _connect(args.server_url, args.service_id)
    except SystemExit:
        # Already carries a non-verdict int code (EXIT_HARNESS_BROKEN) and has
        # printed its own reason.
        raise
    except KeyboardInterrupt:
        raise  # CPython exits 130 for this
    except asyncio.CancelledError:
        print(
            "VERDICT: UNKNOWN -- cancelled while connecting; no test was "
            "submitted and there is no verdict on the package."
        )
        return EXIT_INTERRUPTED  # propagating it would exit 1
    except BaseException as e:  # noqa: BLE001 - any failure here means the same
        return _report_submit_failure(
            f"connecting to {args.server_url} for service {args.service_id}", e
        )

    kwargs: Dict[str, Any] = {"model_id": args.model_id}
    if args.stage:
        kwargs["stage"] = True
    if args.custom_environment:
        kwargs["custom_environment"] = True
    if args.cache == "skip":
        kwargs["cache"] = "skip"

    print(
        f"testing {args.model_id} "
        f"(slot={'staged' if args.stage else 'committed'}, "
        f"env={'declared' if args.custom_environment else 'service default'}, "
        f"cache={args.cache}) on {args.service_id}"
    )
    t0 = time.time()
    try:
        run_id = await svc["test"](**kwargs)
    except KeyboardInterrupt:
        raise  # CPython exits 130 for this
    except asyncio.CancelledError:
        print(
            "VERDICT: UNKNOWN -- cancelled while submitting; there is no run "
            "id to poll and no verdict on the package. A run may "
            "nevertheless have been queued on the server."
        )
        return EXIT_INTERRUPTED  # propagating it would exit 1
    except BaseException as e:  # noqa: BLE001 - see above
        return _report_submit_failure("submitting the test", e, may_be_queued=True)
    print(f"  test_run_id: {run_id}", flush=True)

    last: Optional[Dict[str, Any]] = None
    while time.time() - t0 < args.timeout:
        try:
            last = await svc["get_test_status"](test_run_id=run_id)
        except Exception as e:
            # Run state lives in the Entry replica's memory and an unknown id
            # RAISES. With more than one replica a poll can land on one that
            # never saw this run, so this is reachable in normal operation and
            # must not read as a verdict on the package.
            causes = _error_summary(e) or [f"{type(e).__name__}: {str(e)[:300]}"]
            print(
                f"VERDICT: UNKNOWN -- polling {run_id} failed: "
                f"{'; '.join(causes)}\n"
                "The run may still be going. This is NOT a verdict on the "
                "package: run state is held per Entry replica and an id the "
                "replica does not know raises."
            )
            return EXIT_POLL_UNREACHABLE
        state = (last or {}).get("state")
        if state in TERMINAL:
            print(f"  -> {state} after {time.time() - t0:.0f}s")
            break
        await asyncio.sleep(args.poll)
    else:
        print(
            f"VERDICT: UNKNOWN -- no terminal state within {args.timeout:.0f}s. "
            "A timeout is NOT a pass and NOT a failure of the package; rerun "
            "or raise --timeout."
        )
        return EXIT_TIMEOUT

    state = (last or {}).get("state")
    report = (last or {}).get("result") or {}

    # A FAILED RUN IS NOT A FAILED PACKAGE. On state=failed the result is
    # {"error": ...} -- a non-empty dict, so the no-report branch below does not
    # catch it, and reading `status` off it gives None, which prints exactly like
    # a model that failed its own test. Measured against a nonexistent model id:
    # the error says the artifact does not exist, and the old code exited 1 and
    # printed none of it.
    if state == "failed":
        err = report.get("error") if isinstance(report, dict) else None
        print(
            "VERDICT: UNKNOWN -- the test RUN failed; no verdict on the "
            "package was produced."
        )
        causes = _error_summary(err)
        for line in causes:
            print(f"  cause: {line}")
        if not causes:
            # Nothing matched the exception shape, so show the raw text rather
            # than reporting a failure with no reason at all.
            print(f"  error (unparsed): {str(err)[:800]}")
        return EXIT_RUN_FAILED

    if state == "cancelled":
        # The real payload is {"error": "cancelled"} -- NON-EMPTY, so without
        # this branch it would fall through to the no-report check, miss it, and
        # land in the verdict function printing "status is None". Verified
        # against `cancel_request` in the app's entry.py, which does
        # `update(job, state="cancelled", result={"error": "cancelled"})`.
        print(
            "VERDICT: UNKNOWN -- the test run was cancelled, so it produced "
            "no verdict on the package."
        )
        for line in _error_summary(
            report.get("error") if isinstance(report, dict) else None
        ):
            print(f"  cause: {line}")
        return EXIT_CANCELLED

    if not isinstance(report, dict) or not report:
        print(
            f"VERDICT: UNKNOWN -- state {state!r} carried no report. error: "
            f"{str((last or {}).get('error'))[:300]}"
        )
        return EXIT_NO_REPORT

    if args.json:
        print(json.dumps(report, indent=2, default=str))

    ok, code, lines = _verdict(report, args.allow_skipped_inference)
    print("\n".join(lines))
    return 0 if ok else code


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
