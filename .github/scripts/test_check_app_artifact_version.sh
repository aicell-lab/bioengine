#!/usr/bin/env bash
# Re-runnable demonstration of the apps/ version gate.
#
# Each case builds throwaway commits with ``git commit-tree`` — no index, no
# hooks, no branch, nothing pushed — then runs the real gate script against
# them and asserts both the exit status and the message. Cases 1-5 hit the
# live Hypha server; cases 6-9 point --server-url at a local stub to show that
# a 404, a 5xx, an unreadable body and an unreachable host all fail the gate
# instead of reading as "version absent" or "version present".
#
#   bash .github/scripts/test_check_app_artifact_version.sh

set -uo pipefail
STUB_URL=
STUB_PID=
cd "$(dirname "$0")/../.."

GATE=.github/scripts/check_app_artifact_version.py
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"; [ -n "$STUB_PID" ] && kill "$STUB_PID" 2>/dev/null' EXIT
PASSED=0
FAILED=0

# A commit identical to $1 except that apps/$2/manifest.yaml has `version: $3`
# (and, when $4 is given, that extra line appended so the file differs even
# when the version does not).
synth() {
  local base=$1 app=$2 version=$3 extra=${4:-}
  local path="apps/$app/manifest.yaml" blob tree
  {
    git show "$base:$path" | sed -E "s/^version:.*/version: $version/"
    [ -n "$extra" ] && echo "$extra"
  } > "$WORK/manifest.yaml"
  blob=$(git hash-object -w "$WORK/manifest.yaml")
  GIT_INDEX_FILE="$WORK/index" git read-tree "$base"
  GIT_INDEX_FILE="$WORK/index" git update-index --cacheinfo "100644,$blob,$path"
  tree=$(GIT_INDEX_FILE="$WORK/index" git write-tree)
  git commit-tree "$tree" -p "$base" -m "synthetic: $app $version"
}

# A commit identical to $1 except that apps/$2/$3 has a line appended — the
# app's CODE changed and its manifest did NOT. This is the shape of the PR that
# caused the omezarr-view outage: deployment.py edited, manifest untouched.
synth_code() {
  local base=$1 app=$2 file=$3 path blob tree
  path="apps/$app/$file"
  git show "$base:$path" > "$WORK/codefile"
  echo "# touched without a manifest bump" >> "$WORK/codefile"
  blob=$(git hash-object -w "$WORK/codefile")
  GIT_INDEX_FILE="$WORK/index" git read-tree "$base"
  GIT_INDEX_FILE="$WORK/index" git update-index --cacheinfo "100644,$blob,$path"
  tree=$(GIT_INDEX_FILE="$WORK/index" git write-tree)
  git commit-tree "$tree" -p "$base" -m "synthetic: $app code change, no bump"
}

# A commit identical to $1 except that apps/$2/manifest.yaml is DELETED.
synth_delete_manifest() {
  local base=$1 app=$2 tree
  GIT_INDEX_FILE="$WORK/index" git read-tree "$base"
  GIT_INDEX_FILE="$WORK/index" git update-index --force-remove "apps/$app/manifest.yaml"
  tree=$(GIT_INDEX_FILE="$WORK/index" git write-tree)
  git commit-tree "$tree" -p "$base" -m "synthetic: delete $app manifest"
}

# A commit identical to $1 except that the WHOLE apps/$2/ directory is DELETED.
synth_delete_app() {
  local base=$1 app=$2 tree
  GIT_INDEX_FILE="$WORK/index" git read-tree "$base"
  # -f: only the throwaway index is touched (--cached), and without it git refuses whenever $base
  # differs from the checkout -- leaving the app in place while the caller believes it is gone.
  GIT_INDEX_FILE="$WORK/index" git rm -r -q -f --cached "apps/$app" || return 1
  tree=$(GIT_INDEX_FILE="$WORK/index" git write-tree)
  if [ -n "$(git ls-tree "$tree" "apps/$app")" ]; then
    echo "synth_delete_app: apps/$app is still in the tree" >&2
    return 1
  fi
  git commit-tree "$tree" -p "$base" -m "synthetic: delete apps/$app"
}

# A commit identical to $1 except that CLAUDE.md differs — no apps/ change.
synth_unrelated() {
  local base=$1 blob tree
  git show "$base:CLAUDE.md" > "$WORK/CLAUDE.md"
  echo "" >> "$WORK/CLAUDE.md"
  blob=$(git hash-object -w "$WORK/CLAUDE.md")
  GIT_INDEX_FILE="$WORK/index" git read-tree "$base"
  GIT_INDEX_FILE="$WORK/index" git update-index --cacheinfo "100644,$blob,CLAUDE.md"
  tree=$(GIT_INDEX_FILE="$WORK/index" git write-tree)
  git commit-tree "$tree" -p "$base" -m "synthetic: unrelated"
}

# expect <name> <wanted-status: pass|fail> <wanted-substring> -- <gate args...>
expect() {
  local name=$1 wanted=$2 needle=$3 status out
  shift 4
  out=$(python3 "$GATE" ${STUB_URL:+--server-url "$STUB_URL"} "$@" 2>&1)
  status=$?
  local got=pass
  [ "$status" -ne 0 ] && got=fail
  if [ "$got" = "$wanted" ] && echo "$out" | grep -qF -- "$needle"; then
    echo "  ok   $name (exit $status, matched: $needle)"
    PASSED=$((PASSED + 1))
  else
    echo "  FAIL $name — wanted $wanted containing '$needle', got $got (exit $status):"
    echo "$out" | sed 's/^/       | /'
    FAILED=$((FAILED + 1))
  fi
}

# Like `expect`, but asserts the needle is NOT in the output. Written as its own
# function rather than a flag on `expect`, because a flag that is silently ignored
# by an older copy of this harness would turn an absence assertion into a
# presence one — passing for the opposite reason.
expect_absent() {
  local name=$1 wanted=$2 needle=$3 status out
  shift 4
  out=$(python3 "$GATE" ${STUB_URL:+--server-url "$STUB_URL"} "$@" 2>&1)
  status=$?
  local got=pass
  [ "$status" -ne 0 ] && got=fail
  if [ "$got" = "$wanted" ] && ! echo "$out" | grep -qF -- "$needle"; then
    echo "  ok   $name (exit $status, absent: $needle)"
    PASSED=$((PASSED + 1))
  else
    echo "  FAIL $name — wanted $wanted WITHOUT '$needle', got $got (exit $status):"
    echo "$out" | sed 's/^/       | /'
    FAILED=$((FAILED + 1))
  fi
}

stub() { # stub <404|500|garbage>
  rm -f "$WORK/port"   # a leftover port file makes the wait below return the DEAD stub
  python3 - "$1" "$WORK/port" <<'PY' &
import http.server, pathlib, sys
mode, portfile = sys.argv[1], sys.argv[2]
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if mode == "404":
            self.send_error(404, "artifact not found")
            return
        if mode == "500":
            self.send_error(500, "internal error")
            return
        body = b'{"versions": "not-a-list"}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a): pass
srv = http.server.HTTPServer(("127.0.0.1", 0), H)
pathlib.Path(portfile).write_text(str(srv.server_port))
srv.serve_forever()
PY
  STUB_PID=$!
  for _ in $(seq 50); do [ -s "$WORK/port" ] && break; sleep 0.1; done
  STUB_URL="http://127.0.0.1:$(cat "$WORK/port")"
}

stub_stop() { kill "$STUB_PID" 2>/dev/null; wait "$STUB_PID" 2>/dev/null; STUB_PID=; STUB_URL=; }

HEAD_SHA=$(git rev-parse HEAD)
echo "Repository HEAD: $HEAD_SHA"
echo "apps/model-runner:   $(git show "$HEAD_SHA:apps/model-runner/manifest.yaml" | sed -nE 's/^version: //p')"
echo "apps/model-finetune: $(git show "$HEAD_SHA:apps/model-finetune/manifest.yaml" | sed -nE 's/^version: //p')"

echo
echo "Live Hypha server:"

# Every case below synthesises BOTH sides of the comparison with pinned versions,
# so no case depends on the version main's manifest happens to carry today. An
# earlier version built cases 3 and 4 from main's real manifest; each release
# moved it, and case 3 began passing where it expected a failure. The pinned
# published versions cannot decay: a committed artifact version is immutable.
# 99.0.0 is the "never uploaded" version; if it is ever published, cases 2 and 3
# fail loudly rather than pass, which is the safe direction.
FT_OLD=$(synth "$HEAD_SHA" model-finetune 0.27.14)              # published
FT_NEW=$(synth "$HEAD_SHA" model-finetune 0.27.15)              # published
MR_OLD=$(synth "$HEAD_SHA" model-runner 2.11.5)                 # published

# 1. Unbumped: manifest edited, version left alone. Leg 1 must fail.
UNBUMPED=$(synth "$FT_NEW" model-finetune 0.27.15 "# touched without a bump")
expect "unbumped manifest is rejected" fail "version (0.27.15) is not greater than" -- \
  --base-ref "$FT_NEW" --head-ref "$UNBUMPED" --main-ref "$FT_NEW"

# 2. Bumped to a version nobody uploaded. Leg 1 passes, leg 2 must fail.
UNUPLOADED=$(synth "$FT_NEW" model-finetune 99.0.0)
expect "bumped-but-unuploaded version is rejected" fail \
  "99.0.0 is not published to bioimage-io/model-finetune" -- \
  --base-ref "$FT_NEW" --head-ref "$UNUPLOADED" --main-ref "$FT_NEW"

# 3. The same leg on the other gated app: model-runner bumped from a published
#    2.11.5 to an unpublished 99.0.0 must fail the existence leg.
MR_UNUPLOADED=$(synth "$MR_OLD" model-runner 99.0.0)
expect "model-runner bump to an unpublished version fails the existence leg" fail \
  "99.0.0 is not published to bioimage-io/model-runner" -- \
  --base-ref "$MR_OLD" --head-ref "$MR_UNUPLOADED" --main-ref "$MR_OLD"

# 4. Discriminator: a correctly prepared PR must PASS, or the failures above
#    prove nothing. 0.27.15 is bumped over 0.27.14, and both are published.
PREPARED=$FT_OLD
expect "correctly prepared PR passes both legs" pass \
  "0.27.15 is published to bioimage-io/model-finetune" -- \
  --base-ref "$PREPARED" --head-ref "$FT_NEW" --main-ref "$PREPARED"

# 5. A PR that touches no gated app is not gated at all.
UNRELATED=$(synth_unrelated "$HEAD_SHA")
expect "PR touching no app is skipped" pass "No app changed" -- \
  --base-ref "$HEAD_SHA" --head-ref "$UNRELATED" --main-ref "$HEAD_SHA"

# The arms below pin BOTH sides, per this file's own rule a few lines up: an arm built on
# whatever main carries today decays the next time that app is released, and this harness has
# already been broken that way once. OZV_BASE fixes omezarr-view at a version nothing will ever
# publish, so neither a release nor a rollback can move it.
OZV_BASE=$(synth "$HEAD_SHA" omezarr-view 90.0.0)

# 5a. THE #466 SHAPE, on an app that is NOT membership-gated: omezarr-view's
#     deployment.py edited with no manifest bump. On the gate as it stood this
#     PASSED — omezarr-view was not in the gated map at all, so the check
#     skipped it, the artifact never received the change, and the app 404'd in
#     production weeks later. Leg 1 must now reject it.
OZV_NOBUMP=$(synth_code "$OZV_BASE" omezarr-view deployment.py)
expect "ungated app: code changed with no bump is rejected" fail \
  "apps/omezarr-view/manifest.yaml version" -- \
  --base-ref "$OZV_BASE" --head-ref "$OZV_NOBUMP" --main-ref "$OZV_BASE"

# 5b. The discriminator for 5a: the same app, same code change, WITH a bump — to a version that
#     IS published (0.2.7), because omezarr-view is membership-gated under this scope. Without
#     this arm, 5a would also pass if the gate simply rejected every change to this app.
OZV_PUB_BASE=$(synth "$HEAD_SHA" omezarr-view 0.2.6)
OZV_PUB_CODE=$(synth_code "$OZV_PUB_BASE" omezarr-view deployment.py)
OZV_PUB_BUMP=$(synth "$OZV_PUB_CODE" omezarr-view 0.2.7)
expect "published app: code change with a bump to a published version passes" pass \
  "0.2.7 is published to bioimage-io/omezarr-view" -- \
  --base-ref "$OZV_PUB_BASE" --head-ref "$OZV_PUB_BUMP" --main-ref "$OZV_PUB_BASE"

# 5c. The membership leg is genuinely NOT applied to a LISTED reference app: demo-app's
#     90.0.1 is published nowhere, yet the gate must not ask for it. Asserted as an absence so
#     that dropping demo-app from the exemption list is caught here, rather than by a reference
#     app turning permanently red.

# 5d. A LISTED reference app passes WITHOUT a published version. demo-app is in
#     UNPUBLISHED_REFERENCE_APPS; its artifact 404s, and that must not fail the gate.
DEMO_BASE=$(synth "$HEAD_SHA" demo-app 90.0.0)
DEMO_BUMPED=$(synth "$DEMO_BASE" demo-app 90.0.1)
expect "listed reference app passes without a published version" pass \
  "UNPUBLISHED_REFERENCE_APPS" -- \
  --base-ref "$DEMO_BASE" --head-ref "$DEMO_BUMPED" --main-ref "$DEMO_BASE"

expect_absent "listed reference app is never asked to be published first" pass \
  "is not published to" -- \
  --base-ref "$DEMO_BASE" --head-ref "$DEMO_BUMPED" --main-ref "$DEMO_BASE"

# 5e. An UNLISTED app with no published version must go RED. trackmate-tracker is published, so
#     bumping it to a version nobody uploaded is the unlisted-unpublished case — and it is the
#     discriminator for 5d: without it, 5d would also pass if the gate exempted everything.
SN_BASE=$(synth "$HEAD_SHA" trackmate-tracker 90.0.0)
SN_BUMPED=$(synth "$SN_BASE" trackmate-tracker 90.0.1)
expect "unlisted app bumped to an unpublished version is rejected" fail \
  "is not published to bioimage-io/trackmate-tracker" -- \
  --base-ref "$SN_BASE" --head-ref "$SN_BUMPED" --main-ref "$SN_BASE"

# 5f. DELETING ONLY a manifest (code left behind) must not make the app invisible. Discovering apps from the head ref
#     alone removed the app from the list entirely, so the gate printed "No app changed" and
#     exited 0 while the diff above it removed a published app — green, for a change nobody
#     could have intended to wave through.
MR_DELETED=$(synth_delete_manifest "$HEAD_SHA" model-runner)
expect "deleting an app's manifest is refused, not skipped" fail \
  "was REMOVED" -- \
  --base-ref "$HEAD_SHA" --head-ref "$MR_DELETED" --main-ref "$HEAD_SHA"

# 5g. ...and the refusal must not be the old accidental one. On main this case also failed, but
#     with "manifest.yaml is missing at <head>" — a GateError about a file it could not read,
#     raised because the app was hardcoded. Assert the message says REMOVAL, so a later change
#     that reverts to head-only discovery cannot pass this arm by failing for the old reason.
expect_absent "the refusal names a removal, not an unreadable file" fail \
  "is missing at" -- \
  --base-ref "$HEAD_SHA" --head-ref "$MR_DELETED" --main-ref "$HEAD_SHA"

# 5h. Removing an app's WHOLE directory is skipped for that app, and the log says SKIPPED.
#     Without the skip this failed by design, so every removal PR needed an override.
MR_GONE=$(synth_delete_app "$HEAD_SHA" model-runner)
expect "removing a whole app directory is skipped, not refused" pass \
  "SKIPPED, not passed" -- \
  --base-ref "$HEAD_SHA" --head-ref "$MR_GONE" --main-ref "$HEAD_SHA"

# 5i. ...and the skip covers ONLY the removed app. Another app changed in the same PR with no
#     bump is still refused, so a removal cannot carry an ungated change through with it.
MIX=$(synth_code "$MR_GONE" omezarr-view deployment.py)
expect "a removal does not wave through another app's unbumped change" fail \
  "apps/omezarr-view/manifest.yaml version" -- \
  --base-ref "$HEAD_SHA" --head-ref "$MIX" --main-ref "$HEAD_SHA"

# 5j. REMOVE IN ONE PR, RE-ADD IN THE NEXT. The removal (5h) is skipped, so on the PR that brings
#     the app back the base has no manifest. Reading that as "new" skipped the increase check, and
#     the membership leg then passed because the old version IS published: changed code would ship
#     under a version whose published bundle does not hold it. Pinned: model-runner 2.11.5 and
#     2.11.6 are both published, and a committed artifact version cannot change.
MR_PIN=$(synth "$HEAD_SHA" model-runner 2.11.5)
MR_PIN_GONE=$(synth_delete_app "$MR_PIN" model-runner)
MR_BACK=$(git commit-tree "$MR_PIN^{tree}" -p "$MR_PIN_GONE" -m "synthetic: re-add model-runner")
MR_BACK_CHANGED=$(synth_code "$MR_BACK" model-runner entry.py)
expect "re-adding a removed app with changed code at its old version is rejected" fail \
  "version (2.11.5) is not greater than" -- \
  --base-ref "$MR_PIN_GONE" --head-ref "$MR_BACK_CHANGED" --main-ref "$MR_PIN_GONE"

# 5k. The discriminator for 5j: the same re-add, bumped to a published version, passes -- and the
#     log says which removal it compared against. Without this, 5j would also pass if the gate
#     refused every re-added app.
MR_BACK_BUMPED=$(synth "$MR_BACK_CHANGED" model-runner 2.11.6)
expect "re-adding a removed app bumped past its old version passes" pass \
  "version increased 2.11.5 -> 2.11.6" -- \
  --base-ref "$MR_PIN_GONE" --head-ref "$MR_BACK_BUMPED" --main-ref "$MR_PIN_GONE"

echo
echo "Stubbed server (the existence leg must not fail toward green):"

stub 404
expect "404 artifact fails the gate" fail "does not exist" -- \
  --base-ref "$PREPARED" --head-ref "$FT_NEW" --main-ref "$PREPARED"
stub_stop

stub 500
expect "HTTP 500 fails the gate" fail "returned HTTP 500" -- \
  --base-ref "$PREPARED" --head-ref "$FT_NEW" --main-ref "$PREPARED"
stub_stop

stub garbage
expect "unreadable 200 payload fails the gate" fail "unreadable payload" -- \
  --base-ref "$PREPARED" --head-ref "$FT_NEW" --main-ref "$PREPARED"
stub_stop

STUB_URL="http://127.0.0.1:1"
expect "unreachable server fails the gate" fail "failed:" -- \
  --base-ref "$PREPARED" --head-ref "$FT_NEW" --main-ref "$PREPARED"
STUB_URL=

echo
echo "$PASSED passed, $FAILED failed"
[ "$FAILED" -eq 0 ]
