#!/usr/bin/env bash
# Control for the control-plane/replica registration asymmetry arms in
# tests/worker/test_worker_registration_probe.py.
#
# Those arms pass against main, which on its own says nothing: an arm that only
# questioned the test's own double would also pass, and would keep passing with
# the entire fix deleted. This deletes it, and several narrower pieces of it,
# and requires each named arm to go RED.
#
# Every mutation here edits the PRODUCT (bioengine/worker/worker.py). A mutation
# that edits the test's fixture instead proves nothing about the product and is
# deliberately absent.
#
#   bash .github/scripts/test_registration_asymmetry_arms.sh
#
# exit 0  every mutation reddened the arm it is paired with
# exit 1  an arm survived a mutation, so that arm is vacuous
# exit 2  the harness could not run (nothing was checked)
set -uo pipefail

ARMS_FILE="tests/worker/test_worker_registration_probe.py"
WORKER="bioengine/worker/worker.py"

command -v python3 >/dev/null || { echo "CANTRUN: no python3; NOTHING was checked"; exit 2; }
[ -r "$ARMS_FILE" ] || { echo "CANTRUN: no $ARMS_FILE"; exit 2; }
[ -r "$WORKER" ]    || { echo "CANTRUN: no $WORKER"; exit 2; }
python3 -c "import pytest" 2>/dev/null || { echo "CANTRUN: no pytest; NOTHING was checked"; exit 2; }

WORK=$(mktemp -d) || { echo "CANTRUN: mktemp"; exit 2; }
trap 'rm -rf "$WORK"' EXIT

# A plain `return` at the top of the check, i.e. the pre-fix worker.
read -r -d '' MUT_NO_CHECK <<'PY' || true
import sys, pathlib
p = pathlib.Path(sys.argv[1])
s = p.read_text()
anchor = '        if not self.server or not self.full_service_id:\n            return\n'
assert s.count(anchor) == 1, f"anchor matched {s.count(anchor)} times"
p.write_text(s.replace(anchor, anchor + "        return\n", 1))
PY

# The probe answers about the CONNECTION instead of our registration — the
# first read that made the outage invisible, promoted into the product.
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

# The probe accepts ANY served id ending in the worker suffix — the second read,
# promoted into the product. A sibling worker then satisfies it.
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
            for _candidate in sorted(getattr(self.server, "served", ())):
                if _candidate.endswith(":bioengine-worker"):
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

# Both log lines lose the service id and talk about the connection instead.
read -r -d '' MUT_LOG_CONNECTION <<'PY' || true
import sys, pathlib
p = pathlib.Path(sys.argv[1])
s = p.read_text()
pairs = [
    ("""            f"Hypha no longer serves '{self.full_service_id}' ({probe_error}). \"""",
     """            f"The Hypha connection is unhealthy ({probe_error}). \""""),
    ("""            f"Re-registered BioEngine worker service '{self.full_service_id}'.\"""",
     """            f"The Hypha connection was rebuilt.\""""),
]
for old, new in pairs:
    assert s.count(old) == 1, f"anchor matched {s.count(old)} times: {old[:40]}"
    s = s.replace(old, new, 1)
p.write_text(s)
PY

ARM_CONNECTION_OR_SIBLING=test_the_worker_probe_is_not_fooled_by_a_connection_or_a_sibling
ARM_CUT=test_cutting_the_socket_leaves_only_our_service_absent_until_repaired
ARM_LOG=test_the_registration_log_names_the_service_not_the_connection

fail=0
ran=0

run_mutation() {  # $1 label · $2 python mutation · $3 arm that MUST go red
  local label=$1 mutation=$2 arm=$3
  local tree="$WORK/$label"
  rm -rf "$tree"
  mkdir -p "$tree" || { echo "CANTRUN: mkdir"; exit 2; }
  # Copy only what the arms import, so a mutation cannot be diluted by staleness.
  cp -a bioengine "$tree/bioengine" 2>/dev/null || { echo "CANTRUN: cp bioengine"; exit 2; }
  cp -a tests "$tree/tests" 2>/dev/null || { echo "CANTRUN: cp tests"; exit 2; }
  [ -r pytest.ini ] && cp pytest.ini "$tree/" 2>/dev/null
  [ -r pyproject.toml ] && cp pyproject.toml "$tree/" 2>/dev/null

  if ! printf '%s' "$mutation" | python3 - "$tree/$WORKER" 2>"$WORK/$label.mut"; then
    echo "  FAIL [$label] the mutation did NOT apply, so nothing was tested:"
    sed 's/^/        /' "$WORK/$label.mut"
    fail=1
    return
  fi
  if ! python3 -c "import ast,sys;ast.parse(open(sys.argv[1]).read())" "$tree/$WORKER" 2>/dev/null; then
    # A mutant that does not parse fails every arm, which looks like a strong
    # control and is none.
    echo "  FAIL [$label] the mutant does not parse, so its red arms mean nothing"
    fail=1
    return
  fi

  ( cd "$tree" && python3 -m pytest -p no:cacheprovider "$ARMS_FILE" -o addopts="" \
      -q --junitxml=junit.xml ) >"$WORK/$label.out" 2>&1

  if [ ! -r "$tree/junit.xml" ]; then
    echo "  FAIL [$label] no JUnit report — the control never reached a verdict"
    fail=1
    return
  fi

  local red
  red=$(python3 - "$tree/junit.xml" "$arm" <<'PY'
import sys, xml.etree.ElementTree as ET
cases = {c.get("name"): c for c in ET.parse(sys.argv[1]).getroot().iter("testcase")}
arm = sys.argv[2]
if arm not in cases:
    print("ABSENT")
else:
    bad = [x.tag for x in cases[arm] if x.tag in ("failure", "error")]
    print("RED" if bad else "GREEN")
PY
)
  ran=$((ran + 1))
  case "$red" in
    RED)    echo "  ok   [$label] reddens $arm" ;;
    GREEN)  echo "  FAIL [$label] $arm SURVIVED — that arm cannot regress"; fail=1 ;;
    ABSENT) echo "  FAIL [$label] $arm was not collected"; fail=1 ;;
    *)      echo "  FAIL [$label] could not read the JUnit report"; fail=1 ;;
  esac
}

echo "registration asymmetry arms — product mutations"
run_mutation no-check          "$MUT_NO_CHECK"          "$ARM_CUT"
run_mutation probe-connection  "$MUT_PROBE_CONNECTION"  "$ARM_CONNECTION_OR_SIBLING"
run_mutation probe-suffix      "$MUT_PROBE_SUFFIX"      "$ARM_CONNECTION_OR_SIBLING"
run_mutation log-connection    "$MUT_LOG_CONNECTION"    "$ARM_LOG"

EXPECT=4
echo
if [ "$ran" -lt "$EXPECT" ]; then
  echo "FAIL only $ran of $EXPECT mutations reached a verdict, so the arms are not proven"
  exit 1
fi
echo "mutations reaching a verdict: $ran (>=$EXPECT)"
[ "$fail" -eq 0 ] && { echo "registration-asymmetry-arms OK"; exit 0; }
echo "registration-asymmetry-arms FAIL"
exit 1
