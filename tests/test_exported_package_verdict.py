"""Pins the exit codes of ``scripts/test_exported_package.py``.

The script's whole value is that a caller — a CI step, or a Test button on a
page — can branch on its exit code. Review of the first version found three ways
that contract was broken and none of them were caught, because the verdict
function was described as "separated from IO so it is testable" and then never
tested. These are the arms that would have caught them:

* ``--version`` was accepted and forwarded to ``test()``, which has no such
  parameter, so the call raised ``TypeError`` and the script exited 1 — the same
  code as a package that failed its test. ``test_the_parser_refuses_version``
  is the fence.
* A FAILED RUN exited 1 as well. ``state: failed`` carries
  ``result={"error": ...}``, which is a non-empty dict, so the "carried no
  report" branch could never fire for it; ``status`` read off that dict is
  ``None`` and printed as a verdict on the model.
  ``test_a_failed_run_is_not_a_failed_package`` is the fence.
* ``"error"`` was listed as a terminal state, which model-runner does not emit.

This file lives under ``tests/`` on purpose. ``pytest.ini`` sets
``testpaths = tests`` and the per-app suites in
``.github/app-bundle-suites.json`` cover only the three app bundles, so a test
placed next to the script in ``scripts/`` would be collected by nobody while
every CI step still reported success.

Plain pytest: no network, no Hypha, no Ray. ``_connect`` is the only thing that
imports ``hypha_rpc``, and it is imported inside that function, so importing the
module under test here is free.
"""

from __future__ import annotations

import asyncio
import importlib.util
import pathlib

import pytest

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[1] / "scripts" / "test_exported_package.py"
)


def _load():
    spec = importlib.util.spec_from_file_location("_exported_package_under_test", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MOD = _load()


# --- the verdict function ----------------------------------------------------


def test_passed_with_a_real_inference_check_is_the_only_clean_pass() -> None:
    ok, code, lines = MOD._verdict(
        {"status": "passed", "test_environment": "standard",
         "inference_check": {"status": "passed"}},
        allow_skipped=False,
    )
    assert (ok, code) == (True, MOD.EXIT_OK)
    assert any("PASS" in line for line in lines)


def test_a_skipped_inference_check_is_not_a_pass() -> None:
    """The hazard the script exists for: status alone says 'passed'."""
    report = {"status": "passed", "test_environment": "custom",
              "inference_check": {"status": "skipped"}}
    ok, code, _ = MOD._verdict(report, allow_skipped=False)
    assert (ok, code) == (False, MOD.EXIT_INFERENCE_SKIPPED)


def test_allow_skipped_inference_says_the_weaker_claim_out_loud() -> None:
    report = {"status": "passed", "test_environment": "custom",
              "inference_check": {"status": "skipped"}}
    ok, code, lines = MOD._verdict(report, allow_skipped=True)
    assert (ok, code) == (True, MOD.EXIT_OK)
    body = " ".join(lines)
    assert "NO inference" in body, (
        "passing under the flag must still state that nothing ran an inference; "
        "a bare PASS here is the misreading the flag exists to prevent"
    )


def test_a_failing_status_is_a_package_verdict() -> None:
    ok, code, _ = MOD._verdict({"status": "failed"}, allow_skipped=False)
    assert (ok, code) == (False, MOD.EXIT_STATUS_NOT_PASSED)


def test_an_untrustworthy_report_overrides_a_passing_status() -> None:
    report = {"status": "passed", "report_is_trustworthy": False,
              "inference_check": {"status": "passed"}}
    ok, code, _ = MOD._verdict(report, allow_skipped=False)
    assert (ok, code) == (False, MOD.EXIT_UNTRUSTWORTHY), (
        "a report that disowns itself must not pass on the strength of the "
        "status field it disowns"
    )


def test_an_unexpected_inference_check_value_has_its_own_code() -> None:
    report = {"status": "passed", "inference_check": {"status": "weird"}}
    ok, code, _ = MOD._verdict(report, allow_skipped=False)
    assert (ok, code) == (False, MOD.EXIT_INFERENCE_OTHER)


def test_the_exit_codes_are_all_distinct() -> None:
    codes = [
        MOD.EXIT_OK, MOD.EXIT_STATUS_NOT_PASSED, MOD.EXIT_INFERENCE_SKIPPED,
        MOD.EXIT_INFERENCE_OTHER, MOD.EXIT_UNTRUSTWORTHY, MOD.EXIT_TIMEOUT,
        MOD.EXIT_NO_REPORT, MOD.EXIT_RUN_FAILED, MOD.EXIT_POLL_UNREACHABLE,
        MOD.EXIT_SUBMIT_FAILED, MOD.EXIT_CANCELLED, MOD.EXIT_USAGE,
    ]
    assert len(set(codes)) == len(codes), codes
    assert MOD.EXIT_OK == 0, "a caller treats 0 as success; it cannot move"


def test_not_a_package_verdict_names_exactly_the_non_verdicts() -> None:
    """A caller branches on this set, so it must not drift from the codes."""
    assert MOD.NOT_A_PACKAGE_VERDICT == {
        MOD.EXIT_UNTRUSTWORTHY, MOD.EXIT_TIMEOUT, MOD.EXIT_NO_REPORT,
        MOD.EXIT_RUN_FAILED, MOD.EXIT_POLL_UNREACHABLE,
        MOD.EXIT_SUBMIT_FAILED, MOD.EXIT_CANCELLED,
        # Review found this one missing while the documented table already
        # called 64 "not a verdict on the package". A caller branching on this
        # set -- which exporting it invites -- would have read a mistyped flag
        # as a statement about a model.
        MOD.EXIT_USAGE,
    }
    for verdict_code in (MOD.EXIT_OK, MOD.EXIT_STATUS_NOT_PASSED,
                         MOD.EXIT_INFERENCE_SKIPPED, MOD.EXIT_INFERENCE_OTHER):
        assert verdict_code not in MOD.NOT_A_PACKAGE_VERDICT


# --- the argument surface ----------------------------------------------------


def test_the_parser_refuses_version() -> None:
    """``test()`` has no ``version`` parameter; accepting one exits 1 on a crash.

    Regression fence. The flag used to exist and was forwarded straight into the
    RPC call, where it raised ``TypeError: got an unexpected keyword argument
    'version'`` — measured against the deployed service.
    """
    with pytest.raises(SystemExit) as exc:
        MOD._parse_args(["some-model", "--version", "1.0"])
    assert exc.value.code == MOD.EXIT_USAGE, (
        "a usage error must not exit with a code that means something about a "
        "package; argparse's default of 2 is this script's 'inference check was "
        "SKIPPED'"
    )


def test_a_usage_error_cannot_be_mistaken_for_a_package_verdict() -> None:
    """EXIT_USAGE must not collide with any verdict code."""
    verdicts = {
        MOD.EXIT_OK, MOD.EXIT_STATUS_NOT_PASSED, MOD.EXIT_INFERENCE_SKIPPED,
        MOD.EXIT_INFERENCE_OTHER, MOD.EXIT_UNTRUSTWORTHY, MOD.EXIT_TIMEOUT,
        MOD.EXIT_NO_REPORT, MOD.EXIT_RUN_FAILED, MOD.EXIT_POLL_UNREACHABLE,
    }
    assert MOD.EXIT_USAGE not in verdicts
    with pytest.raises(SystemExit) as exc:
        MOD._parse_args(["some-model", "--no-such-flag"])
    assert exc.value.code == MOD.EXIT_USAGE


def test_stage_and_custom_environment_exist_and_default_off() -> None:
    args = MOD._parse_args(["some-model"])
    assert args.stage is False
    assert args.custom_environment is False
    on = MOD._parse_args(["some-model", "--stage", "--custom-environment"])
    assert on.stage is True
    assert on.custom_environment is True


def test_error_is_not_claimed_to_be_a_terminal_state() -> None:
    assert "error" not in MOD.TERMINAL
    assert set(MOD.TERMINAL) == {"completed", "failed", "cancelled"}


# --- the failed-run path, which is where the sign flipped --------------------


class _StubSvc(dict):
    """Minimal stand-in for the service: a dict of callables, as the real one is."""

    def __init__(self, status_payload, *, record=None):
        self.record = record if record is not None else {}

        async def _test(**kwargs):
            self.record.update(kwargs)
            return "tj-stub"

        async def _get(**kwargs):
            if isinstance(status_payload, Exception):
                raise status_payload
            return status_payload

        super().__init__(test=_test, get_test_status=_get)


def _run_main(monkeypatch, svc, argv):
    async def _fake_connect(server_url, service_id):
        return None, svc

    monkeypatch.setattr(MOD, "_connect", _fake_connect)
    return asyncio.run(MOD.main(argv))


_REAL_ERROR = (
    pathlib.Path(__file__).resolve().parent / "testdata_failed_run_error.txt"
)


def test_a_failed_run_is_not_a_failed_package(monkeypatch, capsys) -> None:
    """``state: failed`` must not land on the same code as a failed test.

    The error payload is the REAL one, captured from the live service for a
    model id that does not exist — not a short invented string. That matters:
    the real one is 2157 characters of nested remote traceback with the actual
    reason 929 characters in, and the first version of this fix truncated the
    error at 800 characters and so printed only stack frames. A hand-written
    one-line error would have passed that broken code.
    """
    svc = _StubSvc({
        "state": "failed",
        "result": {"error": _REAL_ERROR.read_text()},
    })
    code = _run_main(monkeypatch, svc, ["this-model-does-not-exist-xyz"])
    assert code == MOD.EXIT_RUN_FAILED, (
        "a run that never produced a report must not exit with a package verdict"
    )
    assert code != MOD.EXIT_STATUS_NOT_PASSED, "this is the exact sign that flipped"
    out = capsys.readouterr().out
    assert "does not exist" in out, (
        "the reason must be printed; dropping it is what made 'model broken' and "
        "'run never happened' indistinguishable"
    )


# --- the error summary, driven by the captured real traceback ----------------


def test_the_captured_error_really_is_the_shape_this_defends_against() -> None:
    """Guards the fixture: a short error would make the arms below vacuous."""
    text = _REAL_ERROR.read_text()
    assert len(text) > 1500, len(text)
    assert text.find("does not exist") > 800, (
        "the whole point is that the reason sits beyond a naive head truncation; "
        "if this fixture ever stops having that property the arm proves nothing"
    )


def test_error_summary_pulls_the_reason_out_of_a_remote_traceback() -> None:
    lines = MOD._error_summary(_REAL_ERROR.read_text())
    assert lines, "no exception line was recovered from a real remote traceback"
    joined = " ".join(lines)
    assert "does not exist" in joined
    assert lines[0].startswith("KeyError:"), lines


def test_error_summary_skips_bare_traceback_headers() -> None:
    """``RemoteError:Traceback (most recent call last):`` names no cause."""
    for line in MOD._error_summary(_REAL_ERROR.read_text()):
        assert "Traceback (most recent call last)" not in line


def test_error_summary_dedupes_a_repeated_exception() -> None:
    """The real payload carries the same KeyError twice, nested."""
    assert len(MOD._error_summary(_REAL_ERROR.read_text())) == len(
        set(MOD._error_summary(_REAL_ERROR.read_text()))
    )


def test_error_summary_is_empty_for_nothing_and_survives_junk() -> None:
    assert MOD._error_summary(None) == []
    assert MOD._error_summary("") == []
    assert MOD._error_summary("just some prose with no exception in it") == []


def test_error_summary_honours_its_limit() -> None:
    """``limit`` was unexercised: setting it to 1 left the whole suite green.

    The first version of this arm passed ``limit=`` on every call, so it tested
    the parameter and never the DEFAULT — and the mutant that matters changes
    the default. Measured: with every assertion passing ``limit`` explicitly,
    flipping the default from 3 to 1 still gave 26 passed. The default is
    asserted first now, which is the thing callers actually get.
    """
    many = "\n".join(
        f"ValueError: distinct failure number {i}" for i in range(5)
    )
    assert len(MOD._error_summary(many)) == 3, (
        "the DEFAULT limit is what every caller in this script relies on"
    )
    assert len(MOD._error_summary(many, limit=1)) == 1
    assert len(MOD._error_summary(many, limit=99)) == 5, (
        "a limit above the number of distinct causes must not pad or truncate"
    )


# --- connecting and submitting: nothing was queued, so nothing is a verdict ---


def test_a_failure_to_connect_is_not_a_package_verdict(monkeypatch, capsys) -> None:
    """An unreachable server exited 1, i.e. "the package failed its test".

    Review measured this: `--server-url https://no-such-host.invalid` produced a
    bare `socket.gaierror` traceback, exit 1, and no VERDICT line at all. Same
    class of defect as round 1's F1.
    """
    async def _boom(server_url, service_id):
        raise OSError("[Errno -2] Name or service not known")

    monkeypatch.setattr(MOD, "_connect", _boom)
    code = asyncio.run(MOD.main(["some-model"]))
    assert code == MOD.EXIT_SUBMIT_FAILED
    assert code in MOD.NOT_A_PACKAGE_VERDICT
    assert code != MOD.EXIT_STATUS_NOT_PASSED, "this is the sign that flipped"
    out = capsys.readouterr().out
    assert "no test was ever submitted" in out
    assert "Name or service not known" in out, "the cause must be printed"


def test_a_refused_submit_is_not_a_package_verdict(monkeypatch, capsys) -> None:
    """``test()`` raising synchronously must not read as a model verdict.

    This is the exact shape of round 1's F1 (`TypeError` from an unknown kwarg).
    Removing the flag that triggered it did not close the path.
    """
    class _RaisingSvc(dict):
        def __init__(self):
            async def _test(**kwargs):
                raise RuntimeError(
                    "RemoteError:Traceback (most recent call last):\n"
                    "ValueError: model_id must not be empty"
                )

            async def _get(**kwargs):
                raise AssertionError("must not be polled; nothing was submitted")

            super().__init__(test=_test, get_test_status=_get)

    code = _run_main(monkeypatch, _RaisingSvc(), ["some-model"])
    assert code == MOD.EXIT_SUBMIT_FAILED
    out = capsys.readouterr().out
    assert "ValueError: model_id must not be empty" in out


def test_a_connect_systemexit_still_propagates(monkeypatch) -> None:
    """``_connect`` raises SystemExit for a service that is not a dict.

    That is a HARNESS-BROKEN condition, not a submit failure, and must not be
    swallowed into exit 9 as though the service had merely been unreachable.
    """
    async def _sysexit(server_url, service_id):
        raise SystemExit("HARNESS-BROKEN: not a dict of callables")

    monkeypatch.setattr(MOD, "_connect", _sysexit)
    with pytest.raises(SystemExit):
        asyncio.run(MOD.main(["some-model"]))


def test_a_cancelled_run_is_not_a_package_verdict(monkeypatch) -> None:
    """The payload must be the one the service really sends.

    This arm used ``result: {}``, which is NOT what a cancel produces. The app
    does ``update(job, state="cancelled", result={"error": "cancelled"})``, a
    NON-EMPTY dict -- the same shape that made F3 a defect. With the empty stub
    the cancelled branch was unfenced: deleting it left the whole suite green,
    because an empty result fell through to the no-report branch and still
    landed in NOT_A_PACKAGE_VERDICT by accident. With the real payload, deleting
    the branch exits 1 and prints "status is None".
    """
    svc = _StubSvc({"state": "cancelled", "result": {"error": "cancelled"}})
    code = _run_main(monkeypatch, svc, ["whatever"])
    assert code == MOD.EXIT_CANCELLED, (
        "a cancelled run has its own code, and must not be reachable only by "
        "falling through to the no-report branch"
    )
    assert code in MOD.NOT_A_PACKAGE_VERDICT


def test_a_poll_that_raises_is_not_a_package_verdict(monkeypatch, capsys) -> None:
    """An unknown ``test_run_id`` RAISES; run state is per Entry replica."""
    svc = _StubSvc(RuntimeError("KeyError: tj-000000000000"))
    code = _run_main(monkeypatch, svc, ["whatever"])
    assert code == MOD.EXIT_POLL_UNREACHABLE
    assert "NOT a verdict" in capsys.readouterr().out


def test_a_completed_run_still_reaches_the_verdict_function(monkeypatch) -> None:
    """The guards above must not swallow the case the script exists for.

    Without this, returning EXIT_RUN_FAILED unconditionally would pass every
    other case in this file.
    """
    svc = _StubSvc({
        "state": "completed",
        "result": {"status": "passed", "test_environment": "standard",
                   "inference_check": {"status": "passed"}},
    })
    assert _run_main(monkeypatch, svc, ["famous-model"]) == MOD.EXIT_OK

    svc_skipped = _StubSvc({
        "state": "completed",
        "result": {"status": "passed", "test_environment": "custom",
                   "inference_check": {"status": "skipped"}},
    })
    assert _run_main(monkeypatch, svc_skipped, ["declared-env-model"]) == \
        MOD.EXIT_INFERENCE_SKIPPED


def test_the_flags_are_actually_forwarded_to_test(monkeypatch) -> None:
    """A flag that is parsed but not sent is worse than no flag at all."""
    record = {}
    svc = _StubSvc({"state": "completed",
                    "result": {"status": "passed",
                               "inference_check": {"status": "passed"}}},
                   record=record)
    _run_main(monkeypatch, svc,
              ["m", "--stage", "--custom-environment", "--cache", "skip"])
    assert record.get("stage") is True
    assert record.get("custom_environment") is True
    assert record.get("cache") == "skip"
    assert "version" not in record, "there is no version parameter to forward"

    plain = {}
    svc2 = _StubSvc({"state": "completed",
                     "result": {"status": "passed",
                                "inference_check": {"status": "passed"}}},
                    record=plain)
    _run_main(monkeypatch, svc2, ["m"])
    assert plain == {"model_id": "m"}, (
        "with no flags the call must carry model_id alone, so the service's own "
        "defaults apply rather than this script's guesses: %r" % (plain,)
    )
