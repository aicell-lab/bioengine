#!/usr/bin/env bash
# Control for the control-plane/replica registration asymmetry arms in
# tests/worker/test_worker_registration_probe.py.
#
# Those arms pass against main, which on its own says nothing: an arm that only
# questioned the test's own double would pass too, and would keep passing with
# the whole fix deleted. This deletes it, and narrower pieces of it, and
# requires each named arm to go RED.
#
# Every mutation edits the PRODUCT (bioengine/worker/worker.py). A mutation
# that edits the test's fixture proves nothing about the product and is
# deliberately absent.
#
#   bash .github/scripts/test_registration_asymmetry_arms.sh
#
# exit 0  baseline green, every mutation reddened its arm, the no-op survived
# exit 1  an arm survived a real mutation, or the no-op control reddened one
# exit 2  the harness could not run (nothing was checked)
#
# ── Four ways an earlier version of this harness passed while checking
# ── nothing. All four are now asserted against; do not remove them.
#
# 1. IT COPIED TOO LITTLE. It copied bioengine/, tests/, pytest.ini and
#    pyproject.toml. tests/conftest.py reads requirements-worker.txt, so every
#    test in every mutant tree ERRORED at setup with FileNotFoundError.
# 2. IT COUNTED AN ERROR AS RED. With (1), that turned a tree which could not
#    run into four passing controls. A no-op mutation still reported
#    "ok ... reddens" and exit 0. An <error> is now CANTRUN, never RED: only a
#    <failure> is a test deciding against the code.
# 3. IT NEVER CHECKED THE BASELINE. An `assert False` added to an arm, with no
#    mutation at all, still produced exit 0 — a test broken from the start
#    passed. The baseline now runs first and every paired arm must be GREEN.
# 4. ONE ASSERTION COVERED FOR ANOTHER. The log mutations reworded a line away
#    entirely, so the arm reddened at "is not reported at all" and the id
#    assertion on that line was never exercised — and the id assertion was
#    being satisfied by the test double's error text rather than by the
#    worker's own log format, so the line could have stopped naming the
#    service with every control still green. Each log line is now mutated
#    twice (removed, then kept-but-unnamed) and every RED must NAME the
#    assertion it was aimed at, via `wanted` below.
#
# And the harness now tests itself: a mutation that changes nothing must leave
# its arm GREEN. If that reports red, the reddening is coming from the
# machinery rather than from the mutation, which is failure (1) and (2) again.
set -uo pipefail

ARMS_FILE="tests/worker/test_worker_registration_probe.py"
WORKER="bioengine/worker/worker.py"

command -v python3 >/dev/null || { echo "CANTRUN: no python3; NOTHING was checked"; exit 2; }
command -v tar >/dev/null     || { echo "CANTRUN: no tar; NOTHING was checked"; exit 2; }
[ -r "$ARMS_FILE" ] || { echo "CANTRUN: no $ARMS_FILE"; exit 2; }
[ -r "$WORKER" ]    || { echo "CANTRUN: no $WORKER"; exit 2; }
python3 -c "import pytest" 2>/dev/null || { echo "CANTRUN: no pytest; NOTHING was checked"; exit 2; }

WORK=$(mktemp -d) || { echo "CANTRUN: mktemp"; exit 2; }
trap 'rm -rf "$WORK"' EXIT

ARM_SIBLING=test_the_worker_probe_is_not_fooled_by_a_connection_or_a_sibling
ARM_CUT=test_cutting_the_socket_leaves_only_our_service_absent_until_repaired
ARM_LOG=test_the_registration_log_names_the_service_not_the_connection

# ── mutations ────────────────────────────────────────────────────────────────

# Changes nothing. Its arm MUST survive; this is the harness's self-test.
read -r -d '' MUT_IDENTITY <<'PY' || true
import sys, pathlib
p = pathlib.Path(sys.argv[1])
s = p.read_text()
assert "_check_service_registration" in s, "not the file I think it is"
p.write_text(s)  # byte-identical
PY

# A plain `return` at the top of the check: the worker before the fix.
read -r -d '' MUT_NO_CHECK <<'PY' || true
import sys, pathlib
p = pathlib.Path(sys.argv[1])
s = p.read_text()
anchor = '        if not self.server or not self.full_service_id:\n            return\n'
assert s.count(anchor) == 1, f"anchor matched {s.count(anchor)} times"
p.write_text(s.replace(anchor, anchor + "        return\n", 1))
PY

# The probe answers about the CONNECTION instead of our registration.
read -r -d '' MUT_PROBE_CONNECTION <<'PY' || true
import sys, pathlib
p = pathlib.Path(sys.argv[1])
s = p.read_text()
old = "                self.server.get_service_info(self.full_service_id),"
assert s.count(old) == 1, f"anchor matched {s.count(old)} times"
new = ('                self.server.get_service_info(\n'
       '                    self.full_service_id.rsplit(":", 1)[0] + ":built-in"\n'
       '                ),')
p.write_text(s.replace(old, new, 1))
PY

# The probe accepts ANY listed id carrying the worker suffix, so a sibling
# worker in the same workspace satisfies it. Goes through the listing rather
# than a double-specific attribute, so it does not depend on the fixture's
# internals.
read -r -d '' MUT_PROBE_SUFFIX <<'PY' || true
import sys, pathlib
p = pathlib.Path(sys.argv[1])
s = p.read_text()
old = """        try:
            await asyncio.wait_for(
                self.server.get_service_info(self.full_service_id),
                timeout=_REGISTRATION_PROBE_TIMEOUT_S,
            )
            return None
        except Exception as exc:
            return exc
"""
assert s.count(old) == 1, f"anchor matched {s.count(old)} times"
new = """        try:
            _listing = getattr(self.server, "list_services", None)
            if _listing is not None:
                for _candidate in _listing():
                    if str(_candidate).endswith(":bioengine-worker"):
                        return None
            await asyncio.wait_for(
                self.server.get_service_info(self.full_service_id),
                timeout=_REGISTRATION_PROBE_TIMEOUT_S,
            )
            return None
        except Exception as exc:
            return exc
"""
p.write_text(s.replace(old, new, 1))
PY

# The log arm carries FOUR assertions -- each line must be present, and each
# line must name the service -- so it takes FOUR mutations. Mutating a line in
# one stroke (rewording it away entirely) reddens only the PRESENCE assertion
# and leaves the id assertion unproven: one assertion covers for the other and
# the arm looks controlled when half of it is not. So each line is mutated
# twice: once to remove the line, once to keep the line and remove only the id.
# Every RED below is additionally required to name the assertion it was aimed
# at, which is what stops these two pairs collapsing into each other again.

# 1a. The LOSS line disappears -> the presence assertion must fire.
read -r -d '' MUT_LOG_LOSS_GONE <<'PY' || true
import sys, pathlib
p = pathlib.Path(sys.argv[1])
s = p.read_text()
old = """            f"Hypha no longer serves '{self.full_service_id}' ({probe_error}). \""""
assert s.count(old) == 1, f"anchor matched {s.count(old)} times"
new = """            f"The Hypha connection is unhealthy ({probe_error}). \""""
p.write_text(s.replace(old, new, 1))
PY

# 1b. The LOSS line STAYS and loses only the id -> the id assertion must fire.
# This is the mutation the previous round had no equivalent of, and the one
# that catches the test double naming the id on the worker's behalf: if
# _Workspace's "Service not found" text ever carries the service id again, the
# worker's line can stop naming it and this mutation SURVIVES.
read -r -d '' MUT_LOG_LOSS_ID <<'PY' || true
import sys, pathlib
p = pathlib.Path(sys.argv[1])
s = p.read_text()
old = """            f"Hypha no longer serves '{self.full_service_id}' ({probe_error}). \""""
assert s.count(old) == 1, f"anchor matched {s.count(old)} times"
new = """            f"Hypha no longer serves the worker ({probe_error}). \""""
p.write_text(s.replace(old, new, 1))
PY

# 2a. The RECOVERY line disappears -> its presence assertion must fire.
read -r -d '' MUT_LOG_RECOVERY_GONE <<'PY' || true
import sys, pathlib
p = pathlib.Path(sys.argv[1])
s = p.read_text()
old = """            f"Re-registered BioEngine worker service '{self.full_service_id}'.\""""
assert s.count(old) == 1, f"anchor matched {s.count(old)} times"
new = """            f"The Hypha connection was rebuilt.\""""
p.write_text(s.replace(old, new, 1))
PY

# 2b. The RECOVERY line STAYS and loses only the id -> its id assertion must
# fire. This line interpolates no error text, so nothing can leak the id into
# it -- but it is mutated in the same pair anyway, because "this one cannot
# leak" is an argument that stops being true the moment someone adds a detail
# to the line.
read -r -d '' MUT_LOG_RECOVERY_ID <<'PY' || true
import sys, pathlib
p = pathlib.Path(sys.argv[1])
s = p.read_text()
old = """            f"Re-registered BioEngine worker service '{self.full_service_id}'.\""""
assert s.count(old) == 1, f"anchor matched {s.count(old)} times"
new = """            f"Re-registered the worker over a new connection.\""""
p.write_text(s.replace(old, new, 1))
PY

# ── machinery ────────────────────────────────────────────────────────────────

# FAILURE = a test decided against the code. ERROR = the tree could not run and
# the result says nothing. Keeping them apart is the whole point.
verdict_for() {  # $1 junit path · $2 arm name -> FAILURE|ERROR|GREEN|ABSENT|UNREADABLE
  python3 - "$1" "$2" <<'PY'
import sys, xml.etree.ElementTree as ET
try:
    cases = {c.get("name"): c for c in ET.parse(sys.argv[1]).getroot().iter("testcase")}
except Exception:
    print("UNREADABLE"); raise SystemExit
case = cases.get(sys.argv[2])
if case is None:
    print("ABSENT")
elif any(x.tag == "error" for x in case):
    print("ERROR")
elif any(x.tag == "failure" for x in case):
    print("FAILURE")
else:
    print("GREEN")
PY
}

# The assertion text pytest recorded for a failing arm. A mutation that reddens
# the WRONG assertion is not a control for the one it was aimed at, and the
# only way to tell them apart is to read what actually fired.
failure_text_for() {  # $1 junit path · $2 arm name -> the failure message, one line
  python3 - "$1" "$2" <<'PY'
import sys, xml.etree.ElementTree as ET
try:
    cases = {c.get("name"): c for c in ET.parse(sys.argv[1]).getroot().iter("testcase")}
except Exception:
    print(""); raise SystemExit
case = cases.get(sys.argv[2])
if case is None:
    print(""); raise SystemExit
parts = []
for x in case:
    if x.tag == "failure":
        parts.append(x.get("message") or "")
        parts.append(x.text or "")
print(" ".join(" ".join(parts).split()))
PY
}

build_tree() {  # $1 destination — a tree the suite can actually RUN in
  mkdir -p "$1" || return 1
  # The whole checkout, so nothing conftest.py reads can be missing. .git and
  # .dev are excluded for size, not relevance.
  tar -cf - --exclude=./.git --exclude=./.dev . 2>/dev/null | ( cd "$1" && tar -xf - ) || return 1
  # Assert the file whose absence silently broke the earlier version.
  [ -r "$1/requirements-worker.txt" ] || return 1
  [ -r "$1/$ARMS_FILE" ] || return 1
  return 0
}

run_suite() {  # $1 tree · $2 junit out
  ( cd "$1" && python3 -m pytest -p no:cacheprovider "$ARMS_FILE" -o addopts="" \
      -q --junitxml="$2" ) >"$1/pytest.out" 2>&1
}

fail=0
checks=0

# ── 0. BASELINE. Every paired arm must be GREEN before any mutation means
# ── anything. Without this an arm that was broken from the start passes.
echo "registration asymmetry arms"
echo "  -- baseline (no mutation): every paired arm must be GREEN"
BASE="$WORK/baseline"
build_tree "$BASE" || { echo "CANTRUN: could not build a runnable tree"; exit 2; }
run_suite "$BASE" "$BASE/junit.xml"
[ -r "$BASE/junit.xml" ] || { echo "CANTRUN: baseline produced no JUnit report"; exit 2; }
for arm in "$ARM_SIBLING" "$ARM_CUT" "$ARM_LOG"; do
  v=$(verdict_for "$BASE/junit.xml" "$arm")
  case "$v" in
    GREEN) echo "       ok   baseline GREEN  $arm" ;;
    ERROR) echo "       CANTRUN baseline ERRORED for $arm — the tree cannot run, so nothing below is a check"
           sed -n '1,25p' "$BASE/pytest.out" | sed 's/^/           /'; exit 2 ;;
    *)     echo "       FAIL baseline is $v for $arm — fix the arm before trusting any mutation"; fail=1 ;;
  esac
done
[ "$fail" -eq 0 ] || { echo; echo "registration-asymmetry-arms FAIL (baseline)"; exit 1; }

# ── 1. mutations.
run_mutation() {  # $1 label · $2 mutation · $3 arm · $4 EXPECT RED|SURVIVE · $5 assertion the RED must name
  local label=$1 mutation=$2 arm=$3 expect=$4 wanted=${5:-}
  local tree="$WORK/$label"
  build_tree "$tree" || { echo "CANTRUN: could not build a tree for $label"; exit 2; }

  if ! printf '%s' "$mutation" | python3 - "$tree/$WORKER" 2>"$WORK/$label.mut"; then
    echo "  FAIL [$label] the mutation did NOT apply, so nothing was tested:"
    sed 's/^/        /' "$WORK/$label.mut"
    fail=1; return
  fi
  if ! python3 -c "import ast,sys;ast.parse(open(sys.argv[1]).read())" "$tree/$WORKER" 2>/dev/null; then
    # A mutant that does not parse fails every arm, which looks like a strong
    # control and is none.
    echo "  FAIL [$label] the mutant does not parse, so its red arms mean nothing"
    fail=1; return
  fi

  run_suite "$tree" "$tree/junit.xml"
  if [ ! -r "$tree/junit.xml" ]; then
    echo "  CANTRUN [$label] no JUnit report — the control never reached a verdict"; exit 2
  fi

  local v; v=$(verdict_for "$tree/junit.xml" "$arm")
  checks=$((checks + 1))
  if [ "$expect" = "RED" ]; then
    case "$v" in
      FAILURE)
        if [ -n "$wanted" ]; then
          local msg; msg=$(failure_text_for "$tree/junit.xml" "$arm")
          case "$msg" in
            *"$wanted"*) echo "  ok   [$label] reddens $arm at: $wanted" ;;
            *) echo "  FAIL [$label] reddened $arm at the WRONG assertion — another assertion is covering for the one this mutation targets"
               echo "        wanted: $wanted"
               echo "        got   : ${msg:0:300}"
               fail=1 ;;
          esac
        else
          echo "  ok   [$label] reddens $arm"
        fi
        ;;
      ERROR)   echo "  CANTRUN [$label] $arm ERRORED rather than failed — the tree broke, so this is not a check"
               sed -n '1,25p' "$tree/pytest.out" | sed 's/^/        /'; exit 2 ;;
      GREEN)   echo "  FAIL [$label] $arm SURVIVED — that arm cannot regress"; fail=1 ;;
      *)       echo "  FAIL [$label] $arm is $v"; fail=1 ;;
    esac
  else
    case "$v" in
      GREEN)   echo "  ok   [$label] leaves $arm green, as a no-op must" ;;
      FAILURE) echo "  FAIL [$label] a mutation that changes NOTHING reddened $arm — the reddening is coming from the harness, not the mutation"; fail=1 ;;
      ERROR)   echo "  CANTRUN [$label] the no-op tree ERRORED, so every 'red' below is that error"
               sed -n '1,25p' "$tree/pytest.out" | sed 's/^/        /'; exit 2 ;;
      *)       echo "  FAIL [$label] $arm is $v"; fail=1 ;;
    esac
  fi
}

echo "  -- the harness's own self-test"
run_mutation identity "$MUT_IDENTITY" "$ARM_CUT" SURVIVE

echo "  -- product mutations"
run_mutation no-check         "$MUT_NO_CHECK"         "$ARM_CUT"     RED \
  "the control-plane service is still gone"
run_mutation probe-connection "$MUT_PROBE_CONNECTION" "$ARM_SIBLING" RED \
  "it is reading the connection or a sibling's registration"
run_mutation probe-suffix     "$MUT_PROBE_SUFFIX"     "$ARM_SIBLING" RED \
  "it is reading the connection or a sibling's registration"

# Each log line twice: once removed, once kept-but-unnamed. The paired
# `wanted` strings are what prove the two mutations hit DIFFERENT assertions.
run_mutation log-loss-gone      "$MUT_LOG_LOSS_GONE"      "$ARM_LOG" RED \
  "the loss of the registration is not reported at all"
run_mutation log-loss-id        "$MUT_LOG_LOSS_ID"        "$ARM_LOG" RED \
  "the loss line does not name the service"
run_mutation log-recovery-gone  "$MUT_LOG_RECOVERY_GONE"  "$ARM_LOG" RED \
  "the recovery is not reported at all"
run_mutation log-recovery-id    "$MUT_LOG_RECOVERY_ID"    "$ARM_LOG" RED \
  "the recovery line does not name the service"

EXPECT=8
echo
if [ "$checks" -lt "$EXPECT" ]; then
  echo "FAIL only $checks of $EXPECT mutations reached a verdict, so the arms are not proven"
  exit 1
fi
echo "mutations reaching a verdict: $checks (>=$EXPECT, one of them a no-op that must survive)"
[ "$fail" -eq 0 ] && { echo "registration-asymmetry-arms OK"; exit 0; }
echo "registration-asymmetry-arms FAIL"
exit 1
