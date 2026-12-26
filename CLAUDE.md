# BioEngine — CLAUDE.md

Rules for agents working on this repo. These are hard constraints. Reference material lives in the skills and docs listed at the end, and is loaded on demand. For agents *using* BioEngine to deploy apps, the user-facing skill is `../bioimage.io/public/skills/bioengine/SKILL.md` (sibling repo) or <https://bioimage.io/skills/bioengine/SKILL.md>.

Also exposed as `.github/copilot-instructions.md` (a symlink to this file), so GitHub Copilot agents see the same rules. Edit this file; the symlink follows.

## Sync with remote before doing anything

BioEngine is developed across multiple machines, so the local clone is usually stale. Sync before editing code, bumping a version or opening a PR:

- **On `main`**: `git fetch origin && git log --oneline HEAD..origin/main`. If commits are listed, `git pull --ff-only origin main` first. If the fast-forward fails, stop and ask; never `git pull` with a merge.
- **On an existing feature branch**: `git fetch origin && git log --oneline HEAD..origin/<branch>`. If commits exist, `git pull --rebase origin <branch>` before adding your own. Never push without fetching first; force-push only with explicit user approval.
- **Before pushing**: `black --check .` with the version pinned in `requirements-test.txt` (it is a required check), and `pytest tests/` (offline tests only).
- **A worker version bump is two files**: `version` in `pyproject.toml` and `__version__` in `bioengine/_version.py`, edited together in one commit. They must match on **every** PR, including one that needs no bump; `version-check.yml` fails when they differ. (`_version.py` exists because Ray Serve replicas import `bioengine` via `runtime_env.py_modules`, which ships no `.dist-info`.)
- **Bump only when the diff needs it.** `version-check.yml` compares versions only when the PR's diff matches `^(bioengine/|docker/worker\.Dockerfile$|docker/datasets\.Dockerfile$|requirements[^/]*\.txt$|pyproject\.toml$|\.dockerignore$)` — so not the overlay recipe, the per-app Dockerfiles or `apps/<name>/requirements-*.txt`. A PR outside that filter reports `check-version` as a **success** without comparing anything, and an unnecessary bump consumes the next free version, forcing a second bump on every other PR that reserved one.
- **Bump from the higher of two baselines**, never from local files. `version-check.yml` (the PR check) compares against `origin/main`'s `pyproject.toml`; `docker-publish-worker.yml` (on push to `main`, after merge) compares against the newest published GHCR tag. A version above `origin/main` but not above GHCR passes the PR and fails the publish. Newest GHCR tag:
  ```bash
  source .env && curl -s -H "Authorization: Bearer $GITHUB_PAT" \
    "https://api.github.com/orgs/aicell-lab/packages/container/bioengine-worker/versions?per_page=100" \
    | python3 -c "import json,sys; print('\n'.join(t for v in json.load(sys.stdin) for t in v.get('metadata',{}).get('container',{}).get('tags',[]) if t and t!='latest'))" \
    | grep -E '^[0-9]+\.[0-9]+\.[0-9]+$' | sort -V | tail -1
  ```
  The API pages over digests, most of them untagged, so a short page still shows the newest tag but drops older ones. Use `per_page=100` (or more pages) whenever the question is "is version X published"; never read a page's silence as absence.
- **Before bumping `version` in `apps/<name>/manifest.yaml`**: read the currently deployed version with `get_app_status` and `origin/main`'s copy, and bump from the higher.

## Nothing about the local or agent environment goes into this public repository

- Do not bake in machine-specific paths or identifiers (`/proj/aicell/users/...`, `/home/<user>/...`, SLURM allocation ids, private cluster names). This repo ships to other clusters; those strings leak local layout and rot.
- Everything pushed here is public: files, commit messages, branch names, pull-request descriptions, issues and comments. None of them may contain anything about the environment the agent works in: agent session ids or names, workspace ids, the agent's own backlog or issue numbers (including in branch names), the names and commands of the agent tooling, machine names, or absolute paths on a developer's machine. Write for a contributor who has only this repository. Tooling that only makes sense inside the agent environment does not belong here at all.
- Before every push, read the diff and the commit messages for those identifiers and stop if one is there: a closed pull request and a deleted branch still leave their commits reachable on GitHub.
- The rule is forward-looking: history published before 2026-11-18 is accepted as it is. Do not rewrite history, force-push, or delete branches or pull requests just to comply.

## Every change reaches `main` through a pull request

The repository's `Require PR` ruleset refuses a direct push to `main` for every path (`GH013: Repository rule violations`); its only bypass, the `admin` team, applies to pull requests alone. Before starting, check whether an open pull request already covers the work, and finish that one instead of opening a second. `.github/hooks/pre-push` is an optional local backstop that refuses a bad push before it leaves the clone — see `.github/hooks/README.md` for what it checks and how to install it. A refused push can look like an authentication failure; read stderr.

The table decides which pull requests need a version bump:

| Path | Version rule |
|---|---|
| `bioengine/**`, `requirements*.txt`, `pyproject.toml`, `docker/**`, `.dockerignore` | **Worker bump if the diff matches `version-check.yml`'s filter** (see Sync). The filter is narrower than this row, so not every PR here needs a bump. |
| `apps/model-runner/**`, `apps/model-finetune/**` | **App bump, published first.** `app-version-check.yml` requires, on a non-draft PR, that the manifest `version` is greater (PEP 440) than `origin/main`'s **and** already exists in the published artifact. So: open a draft, iterate with `X.Y.Z-devN` pre-releases, upload the real `X.Y.Z`, then `gh pr ready`. |
| `apps/**` (every other app) | **App bump** in `manifest.yaml`, not CI-gated. Re-upload via the worker so the artifact tracks `main`. |
| `scripts/**` | No version bump. These are tools other agents run, so they still get a reviewer. |
| `docs/**`, `.github/**`, `.claude/skills/**`, `CLAUDE.md`, `README.md` | No version bump. |

`push-version-check.yml` re-runs both version gates on every push to `main`. It is a backstop: by then the commit has landed.

## PR workflow

**A PR stays a draft until the work is cleared to land.** Ready means "this goes to production now", not "the code is finished". A ready PR in a gated path must carry a version bump, so every ready PR reserves a rung and forces a merge order on the others. Keep the number of ready PRs at one, or near it.

1. Push the feature branch with the substantive changes only (no version edit), and open the PR **as a draft** immediately, using the GitHub PAT from `.env`.
2. While it is a draft, every required check reports `completed/skipped`, which ran nothing. The evidence is your own test run, not the PR's checks.
3. **Get the clearance the change needs.** An independent reviewer's approval is enough for a fix, a test or a doc change. A new feature, anything user-facing on the bioimage.io pages, and anything added to the BioEngine workspace or the model zoo also needs the user's go.
4. **Then bump, mark ready and merge in one sitting.** Re-check both version baselines, bump both files in one commit (`chore(release): bump version to X.Y.Z`), push, and only after that push has registered run `gh pr ready <number>` — never both at once.
5. **Never merge your own PR.** A PR is merged only after an independent reviewer has re-run the evidence, rather than reading it, and approved — never on one agent's own judgement. A review that cannot name what would have made the result RED is a refusal. If no such reviewer exists, the merge is the user's.
6. **Whoever merges** waits until each required check *by name* reports `completed/success` on the head commit (a skipped run is also `completed`), and re-reads the branch's version against both baselines, since a green `check-version` is not re-run when `main` advances. Details: maintainer skill → *Merging*.

For deployment-side PRs (`bioengine/**`, runtime_env transport, Ray client/server plumbing) the **dev image testing workflow** in the maintainer skill applies: build `<next-version>-devN`, validate in the `bioengine-devtest` workspace, then mark the PR ready.

## App versions

- Bump `version` in `apps/<name>/manifest.yaml` whenever app code changes.
- A committed artifact version is **immutable**: a version string maps to one bundle forever. Never delete-and-recreate a version, and deploy only pinned, committed versions, never a staged one. `upload_app` rejects any version not strictly greater than every existing one (PEP 440).
- To iterate, upload `X.Y.Z-devN` pre-releases, test, then publish the verified bundle once as `X.Y.Z`. **Never delete an artifact version**, pre-releases included: until Hypha is fixed (amun-ai/hypha#1072), a delete moves later versions onto other versions' files, and the next upload can overwrite an existing version's files or contain the deleted version's leftovers. Leave the `-devN` versions in the history. Publish both with this repo's `scripts/upload_app.py`, which takes the version from the manifest and deletes nothing. The user-facing skill's `scripts/upload_app.py` works too, from skill version 1.9.4 on; older copies delete the pre-releases first.
- No CI path deploys an app. Upload and deploy through the worker API before committing, so a commit records a version that is already published; merging to `main` never changes what a worker runs.

## Testing apps

**Never validate on a production `application_id`.** Validate an app change on the live worker under a separate `<app>-dev` `application_id`, or in the `bioengine-devtest` workspace; validate worker-code changes in `bioengine-devtest` only. Call the service directly rather than writing standalone test scripts for app behaviour. See the maintainer skill → *Dev app testing workflow*.

```python
deployed = await worker.deploy_app(
    artifact_id='bioimage-io/my-app',
    version='1.2.3-dev1',
    application_id='my-app-dev',   # stable, and never the production id
)
svc = await client.get_service(f"bioimage-io/{deployed['application_id']}")
```

Once verified, commit the source on a branch and open a pull request, so the deployed version is reproducible.

## `artifact_id` ≠ `application_id`

One artifact can be deployed many times under different `application_id`s. **`deploy_app(artifact_id)` without `application_id` always starts a new instance with a random id; it never updates an existing one.** To update a running app, pass its `application_id` and the new `version`, after checking `list_apps()` or `get_app_status(None)` for the right id:

```python
await worker.deploy_app(
    'bioimage-io/cellpose-finetuning',
    application_id='cellpose-finetuning',
    version='0.0.28',
)
```

`deploy_app` returns `{'application_id', 'artifact_id', 'version', 'version_source'}`. `version_source` is `requested` (you passed `version`), `latest` (no `version`, new instance) or `inherited` (no `version`, the running `application_id` kept its version). **`inherited` means nothing new shipped**: after an upload, pass the version you uploaded or treat `inherited` as a failure. A guard on `version_source != 'requested'` after an explicit `version` is unreachable, and `requested` only echoes your own argument back: it is not independent confirmation of what the artifact served.

## `hypha_token` on `deploy_app`

- **Pass `hypha_token` on every deploy and update of an app whose code reads `HYPHA_TOKEN`.** A fresh instance without it fails at startup; an update that omits it keeps what the instance stored, which is nothing for an app the worker adopted after a restart. `''` injects nothing and clears the stored token. A plain `--env HYPHA_TOKEN=…` is overwritten and does not work.
- **`hypha_token=''` is not a read-only fence on a `single-machine` worker**: replicas inherit the worker container's environment. Start that worker without `HYPHA_TOKEN`, and assert `is_anonymous` from the app's own `get_status()` before relying on it.
- **Tokens are per deployment**, independently revocable, but never narrower than their workspace scope.

Details: `docs/apps-guide.md` → *Per-deployment credentials*, and the maintainer skill → *hypha_token*.

## Cleanup after testing

```python
await worker.stop_app(application_id=app_id)      # stops the Ray Serve deployment
await worker.delete_app(artifact_id=artifact_id)  # ONLY for a throwaway test artifact
```

Stop every test deployment. Delete an artifact only if it was created for the test; for a production artifact only `stop_app`, and never delete a version. When a deploy fails, **leave it in place while diagnosing**: `get_app_status(application_ids=[...])` → `deployments.<name>.logs` is the main debug signal, and `stop_app` discards it.

## Reference material

| Topic | Where |
|---|---|
| Architecture, file map, manifest reference, dev setup | `.claude/skills/bioengine-maintainer/SKILL.md` |
| Dev image and dev app testing, merging, cleanup, Hypha invariants, issue and PR style | `.claude/skills/bioengine-maintainer/SKILL.md` |
| Cluster deploys (helm, kubectl, SLURM), blast radius | `.claude/skills/bioengine-worker-clusters/SKILL.md` |
| The local pre-push hook | `.github/hooks/README.md` |
| End-to-end `deploy_app` flow | `docs/deploy_app_flow.md` |
| App authoring (`@bioengine.app`, manifest fields, deploying apps) | `../bioimage.io/public/skills/bioengine/SKILL.md` |
| Hypha platform basics (tokens, workspaces, RPC, artifacts) | <https://hypha.aicell.io/ws/agent-skills/SKILL.md> |
