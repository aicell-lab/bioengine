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

# A commit identical to $1 except that apps/$2/$3 has a line appended, and —
# when $4 is given — apps/$2/manifest.yaml is set to that version. With $4
# omitted this is the shape of a change that edits an app's code and forgets
# the bump.
synth_app_file() {
  local base=$1 app=$2 file=$3 version=${4:-}
  local path="apps/$app/$file" blob tree mblob
  git show "$base:$path" > "$WORK/appfile"
  echo "# synthetic change" >> "$WORK/appfile"
  blob=$(git hash-object -w "$WORK/appfile")
  GIT_INDEX_FILE="$WORK/index" git read-tree "$base"
  GIT_INDEX_FILE="$WORK/index" git update-index --cacheinfo "100644,$blob,$path"
  if [ -n "$version" ]; then
    git show "$base:apps/$app/manifest.yaml" \
      | sed -E "s/^version:.*/version: $version/" > "$WORK/manifest.yaml"
    mblob=$(git hash-object -w "$WORK/manifest.yaml")
    GIT_INDEX_FILE="$WORK/index" git update-index \
      --cacheinfo "100644,$mblob,apps/$app/manifest.yaml"
  fi
  tree=$(GIT_INDEX_FILE="$WORK/index" git write-tree)
  git commit-tree "$tree" -p "$base" -m "synthetic: $app $file ${version:-no-bump}"
}

# A commit identical to $1 with every file under apps/$2/ removed.
synth_remove_app() {
  local base=$1 app=$2 tree
  GIT_INDEX_FILE="$WORK/index" git read-tree "$base"
  git ls-tree -r --name-only "$base" "apps/$app" | while read -r p; do
    GIT_INDEX_FILE="$WORK/index" git update-index --force-remove "$p"
  done
  tree=$(GIT_INDEX_FILE="$WORK/index" git write-tree)
  git commit-tree "$tree" -p "$base" -m "synthetic: remove $app"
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

# 5. A PR that touches no app at all is not gated at all.
UNRELATED=$(synth_unrelated "$HEAD_SHA")
expect "PR touching no app is skipped" pass "No app under apps/ changed" -- \
  --base-ref "$HEAD_SHA" --head-ref "$UNRELATED" --main-ref "$HEAD_SHA"

# 5a. THE REGRESSION ARM. A PR shaped exactly like the one that caused this:
# it changes an app's code and leaves manifest.yaml alone, in an app that is
# NOT in GATED_APPS. Before leg 1 was made universal this exited 0 and said
# "No gated app changed", so the change reached main and the published,
# immutable version silently stopped matching the source.
#
# It must fail on the BUMP, and the message must be about the bump — a failure
# for any other reason (an unreadable artifact, a network error) would pass
# this assertion for the wrong cause if the needle were weaker.
# The app's CURRENT version is read from the tree, never hardcoded: these arms used to
# assert the literal 0.2.6, and that app was bumped to 0.2.7 the same day — which would have
# broken both arms on the next rebase, for a reason unrelated to the gate.
OV=$(git show "$HEAD_SHA:apps/omezarr-view/manifest.yaml" | sed -nE 's/^version: //p')
UNBUMPED_CODE=$(synth_app_file "$HEAD_SHA" omezarr-view deployment.py)
expect "ungated app's code changed without a bump is rejected" fail \
  "apps/omezarr-view/manifest.yaml version ($OV) is not greater" -- \
  --base-ref "$HEAD_SHA" --head-ref "$UNBUMPED_CODE" --main-ref "$HEAD_SHA"

# 5b. The same app, same file change, WITH a bump: passes. This is what keeps
# leg 2 from being widened by accident — 9.9.9 is not published anywhere, so if
# the membership leg were applied to an ungated app this case would fail, and
# every PR touching one of these apps would be blocked by a condition the PR
# did not create.
# 9.9.9 rather than the next patch release, deliberately: it is unambiguously greater than
# whatever the tree says AND is certainly not published, so this case also proves the
# membership leg is not being applied to an ungated app.
BUMPED_CODE=$(synth_app_file "$HEAD_SHA" omezarr-view deployment.py 9.9.9)
expect "ungated app with a bump passes, and is NOT membership-checked" pass \
  "version increased $OV -> 9.9.9" -- \
  --base-ref "$HEAD_SHA" --head-ref "$BUMPED_CODE" --main-ref "$HEAD_SHA"

# 5c. Removing an app is not a version change and must not be blocked by one.
REMOVED=$(synth_remove_app "$HEAD_SHA" slack-notify)
expect "removing an app is not blocked by the version gate" pass \
  "is removed by this change" -- \
  --base-ref "$HEAD_SHA" --head-ref "$REMOVED" --main-ref "$HEAD_SHA"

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
