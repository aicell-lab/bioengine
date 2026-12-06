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

## cache

`test()` returns a CACHED report by default, which is global and says nothing
about this build. Pass `--cache skip` for a package whose test must prove
something about the bytes you just uploaded. Do NOT pass it casually against a
published zoo model: a skip-cache run publishes a fresh report onto that
model's report artifact, which is shared state.

Uploading is deliberately NOT this script's job -- `scripts/upload_app.py`
already does that, and a tool that uploads and judges in one step cannot be
re-run against the same bytes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from typing import Any, Dict, Optional

SERVER_URL = "https://hypha.aicell.io"
SERVICE_ID = "bioimage-io/model-runner"
TERMINAL = ("completed", "failed", "cancelled", "error")


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model_id", help="zoo alias or <workspace>/<alias>")
    p.add_argument("--version", default=None,
                   help="committed artifact version; omit for the newest")
    p.add_argument("--cache", choices=("default", "skip"), default="default",
                   help="'skip' forces a real run AND publishes a fresh report")
    p.add_argument("--timeout", type=float, default=1800.0)
    p.add_argument("--poll", type=float, default=15.0)
    p.add_argument("--server-url", default=SERVER_URL)
    p.add_argument("--service-id", default=SERVICE_ID)
    p.add_argument("--allow-skipped-inference", action="store_true",
                   help="accept inference_check=skipped as a pass. Only for a "
                        "package that declares its own environment, and only "
                        "and only while the declared-environment inference "
                        "check is unimplemented")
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
        raise SystemExit(
            "HARNESS-BROKEN: the service did not resolve to a dict of callables; "
            "svc['test'] is how this service is called and that is not available"
        )
    return server, svc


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
        lines.append("  report_is_trustworthy: FALSE -- the report itself is not "
                     "reliable; treat this as a failure whatever the status says")
        return False, 4, lines

    if status != "passed":
        lines.append(f"VERDICT: FAIL -- top-level status is {status!r}, not 'passed'.")
        return False, 1, lines

    if ic_status == "passed":
        lines.append("VERDICT: PASS -- the package passed and an inference check "
                     "actually ran in the environment model-runner serves in.")
        return True, 0, lines

    if ic_status == "skipped":
        if allow_skipped:
            lines.append(
                "VERDICT: PASS UNDER --allow-skipped-inference -- the package "
                "passed but NO inference was ever run on it. This is not the "
                "same claim as a package that was actually exercised.")
            return True, 0, lines
        lines.append(
            "VERDICT: FAIL -- status is 'passed' but the inference check was "
            "SKIPPED, so nothing ran an inference on this package. That is the "
            "state every declared-environment model is in. "
            "Pass --allow-skipped-inference only if you mean the weaker claim.")
        return False, 2, lines

    lines.append(f"VERDICT: FAIL -- inference_check is {ic_status!r}.")
    return False, 3, lines


async def main(argv=None) -> int:
    args = _parse_args(argv)
    server, svc = await _connect(args.server_url, args.service_id)

    kwargs: Dict[str, Any] = {"model_id": args.model_id}
    if args.version:
        kwargs["version"] = args.version
    if args.cache == "skip":
        kwargs["cache"] = "skip"

    print(f"testing {args.model_id}"
          f"{' @ ' + args.version if args.version else ''} "
          f"(cache={args.cache}) on {args.service_id}")
    t0 = time.time()
    run_id = await svc["test"](**kwargs)
    print(f"  test_run_id: {run_id}", flush=True)

    last: Optional[Dict[str, Any]] = None
    while time.time() - t0 < args.timeout:
        last = await svc["get_test_status"](test_run_id=run_id)
        state = (last or {}).get("state")
        if state in TERMINAL:
            print(f"  -> {state} after {time.time() - t0:.0f}s")
            break
        await asyncio.sleep(args.poll)
    else:
        print(f"VERDICT: FAIL -- no terminal state within {args.timeout:.0f}s. "
              "A timeout is NOT a pass and NOT a failure of the package; rerun "
              "or raise --timeout.")
        return 5

    state = (last or {}).get("state")
    report = (last or {}).get("result") or {}
    if not isinstance(report, dict) or not report:
        print(f"VERDICT: FAIL -- state {state!r} carried no report. error: "
              f"{str((last or {}).get('error'))[:300]}")
        return 6

    if args.json:
        print(json.dumps(report, indent=2, default=str))

    ok, code, lines = _verdict(report, args.allow_skipped_inference)
    print("\n".join(lines))
    return 0 if ok else code


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
