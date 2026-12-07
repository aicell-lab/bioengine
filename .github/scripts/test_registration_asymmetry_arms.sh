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
# ── Three ways an earlier version of this harness passed while checking
# ── nothing. All three are now asserted against; do not remove them.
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

# The LOSS line stops naming the service. Separate from the recovery line on
# purpose: asserting the id over the joined log lets either line cover for the
# other, so each has to be mutated alone.
read -r -d '' MUT_LOG_LOSS <<'PY' || true
import sys, pathlib
p = pathlib.Path(sys.argv[1])
s = p.read_text()
old = """            f"Hypha no longer serves '{self.full_service_id}' ({probe_error}). \""""
assert s.count(old) == 1, f"anchor matched {s.count(old)} times"
new = """            f"The Hypha connection is unhealthy ({probe_error}). \""""
p.write_text(s.replace(old, new, 1))
PY

# ...and the RECOVERY line alone.
read -r -d '' MUT_LOG_RECOVERY <<'PY' || true
import sys, pathlib
p = pathlib.Path(sys.argv[1])
s = p.read_text()
old = """            f"Re-registered BioEngine worker service '{self.full_service_id}'.\""""
assert s.count(old) == 1, f"anchor matched {s.count(old)} times"
new = """            f"The Hypha connection was rebuilt.\""""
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
run_mutation() {  # $1 label · $2 mutation · $3 arm · $4 EXPECT RED|SURVIVE
  local label=$1 mutation=$2 arm=$3 expect=$4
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
      FAILURE) echo "  ok   [$label] reddens $arm" ;;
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
run_mutation no-check         "$MUT_NO_CHECK"         "$ARM_CUT"     RED
run_mutation probe-connection "$MUT_PROBE_CONNECTION" "$ARM_SIBLING" RED
run_mutation probe-suffix     "$MUT_PROBE_SUFFIX"     "$ARM_SIBLING" RED
run_mutation log-loss         "$MUT_LOG_LOSS"         "$ARM_LOG"     RED
run_mutation log-recovery     "$MUT_LOG_RECOVERY"     "$ARM_LOG"     RED

EXPECT=6
echo
if [ "$checks" -lt "$EXPECT" ]; then
  echo "FAIL only $checks of $EXPECT mutations reached a verdict, so the arms are not proven"
  exit 1
fi
echo "mutations reaching a verdict: $checks (>=$EXPECT, one of them a no-op that must survive)"
[ "$fail" -eq 0 ] && { echo "registration-asymmetry-arms OK"; exit 0; }
echo "registration-asymmetry-arms FAIL"
exit 1
