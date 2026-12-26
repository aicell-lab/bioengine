# Git hooks

## `pre-push` — a local backstop, not the policy

Every change reaches `main` through a pull request. That is enforced on the server:
the repository's `Require PR` ruleset refuses a direct push to `main` for every path
(`GH013: Repository rule violations`), and its only bypass, the `admin` team, applies
to pull requests alone. Nothing in this directory is needed for that.

The hook catches two mistakes **before anything leaves the clone**, on a push whose
**remote ref is `refs/heads/main`**:

- **PR-only paths.** A push touching `bioengine/**`, `docker/**`,
  `apps/model-runner/**`, `apps/model-finetune/**`, `pyproject.toml`, `.dockerignore`
  or `requirements*.txt` is refused with
  `pre-push: REFUSED — this pushes PR-only paths straight to main`, naming the paths.
  The list is data in `pr-only-paths.txt`, read through `match-pr-only.sh`, which the
  server-side detector `push-policy.yml` uses too, so the two cannot drift.
- **Versions.** It runs `.github/scripts/check_worker_version.py` and
  `.github/scripts/check_app_artifact_version.py` — the same scripts the PR checks and
  `push-version-check.yml` call — over `<remote_sha>..<local_sha>`, and refuses with a
  `VERSION GATE` banner. The two checks are independent, so softening the path list
  does not switch the version check off. It **fails closed**: a missing script or no
  `python3` refuses and says "NO version was checked". The app leg needs network (an
  unauthenticated read of the published artifact) but no credential.

Pushes to any other branch — the pull-request workflow — are left alone.
`git push --no-verify` skips the hook, as it skips every pre-push hook. That is
deliberate: this guards against a rule being misread, not against a determined push.

A refusal prints on **stderr**. Seen from a script or a wrapped tool that only shows
the exit code, it is easy to mistake for a credential or network failure; read stderr
before looking for a problem with your token.

## Install (opt-in)

Install it as a shim in the clone's own hooks directory, which delegates to the
tracked hook:

```bash
hooks="$(git rev-parse --git-path hooks)"
printf '#!/bin/sh\nexec "$(git rev-parse --show-toplevel)/.github/hooks/pre-push" "$@"\n' \
  > "$hooks/pre-push"
chmod +x "$hooks/pre-push"
```

Do **not** use `git config core.hooksPath .github/hooks`. `core.hooksPath` holds one
value, so pointing it here disables every other hook the clone already has in its
hooks directory (for example `pre-commit` or `commit-msg` guards), which this
directory does not provide. A shim arms this hook without disarming the others.

Two things to know before installing:

- The hooks directory is shared by every worktree of a clone, so installing the shim
  arms it for every checkout of that clone at once. Do not arm it in a clone other
  people are working in without telling them.
- The hooks directory is local state and not version controlled. If it is ever
  rewritten, the shim has to be re-created.

## Is it armed?

Whether the hook runs is a fact about one clone, not about the repository. Running
`.github/hooks/pre-push` by hand, or piping a ref line into it, shows the *script*
works and says nothing about whether `git push` calls it. Check instead that
`"$(git rev-parse --git-path hooks)/pre-push"` exists and is executable, or run a
`git push --dry-run` that has something to push and confirm the hook's output
appears. A dry run against an up-to-date ref prints `Everything up-to-date` and never
reaches the hook.

## Test

```bash
bash .github/hooks/tests/control.sh
```

Eight arms: four PR-only paths refused on `main`, two allowed paths permitted on
`main`, a PR-only path permitted on a feature branch, and — the one that makes the
other seven mean anything — the same forbidden push **with the hook removed**, which
must succeed. Without that arm, a harness that refused everything for an unrelated
reason would score 7/7 and prove nothing. Each arm builds a fresh bare origin and
clone, so arms cannot contaminate each other.
