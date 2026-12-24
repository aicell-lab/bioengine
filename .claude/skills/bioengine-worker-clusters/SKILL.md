---
name: bioengine-worker-clusters
description: How to deploy and validate the BioEngine worker on the two Kubernetes sites and on the SLURM site — the exact helm surface a worker change is allowed to touch, the release and namespace names, and the measured traps that have already cost a rollback. Read BEFORE any helm upgrade, kubectl rollout, or sbatch.
---

# BioEngine worker — cluster deploy & validation

Scope: the two non-local run modes of the worker, `external-cluster` and
`slurm`. Single-machine validation is not covered here.

Site coordinates — kubeconfig paths, context names, jump hosts, which
checkout holds each chart — are deployment-environment facts, not repo
facts, so they are deliberately not in this file. Get them from the
deploy environment you are working in. Everything below is true
regardless of which machine you reach the cluster from.

| Mode | Site | Namespace | Release |
|---|---|---|---|
| `external-cluster` | Kubernetes site A | `hypha` | `bioengine-worker-kth` |
| `external-cluster` | Kubernetes site B | `bioengine` | `bioengine-worker-denbi` |
| `slurm` | HPC site | — | `scripts/start_hpc_worker.sh` |

The two Kubernetes sites use **different namespaces**. Do not carry a
`-n <namespace>` flag from one to the other.

## The blast-radius rule — read this first

**Only three Helm releases are in scope for a worker change:
`bioengine-worker*`, `turn-server`, `turn-credentials`.**

Everything else in the shared namespace (the Hypha server itself, redis,
the postgres releases, and the various sibling apps) belongs to other
owners. Do not upgrade, roll, scale, or "reconcile" them — not even when
one of them looks like the cause. Problems with the cluster itself (node
and GPU faults, wedged Ray workers, KubeRay health) are not worker
problems and route to whoever owns the cluster.

`kuberay-operator` and the `raycluster-*` releases are **out of scope**
too, despite the worker depending on them.

## Before you conclude a worker is wedged — it is usually the listing, not the worker

A worker whose management calls "stop answering" is very often a caller
stuck inside `api.list_services()`, which hangs against a busy workspace
while the worker is perfectly healthy. In one run on one RPC connection,
the RPC listing **timed out after 75 s** while `get_service` +
`get_status` by **exact id** answered in **0.7 s**, with a bogus id
correctly refused in 0.0 s. The defect is upstream in
`hypha-rpc`/`hypha-server`, and **it is intermittent** — ~24 minutes
later the same listing answered in 0.05 s, and it has been seen to clear
by itself after ~25 minutes. So an RPC listing that answers today is not
evidence the bug is gone.

So, in this order, before touching anything:

1. Call the worker by its **exact** service id, never by listing. The
   resolve-by-HTTP recipe and its three silent traps (a `307` with a
   zero-byte body that reads as "no services"; HTTP ids not being
   workspace-prefixed; the token being optional, where a *wrong* one
   gives 401 on a route that answers 200 with none) are in the
   **bioengine-maintainer** skill under *Hypha platform invariants*.
   Keep a bogus-id control beside whatever wraps it.
2. Read the pod's log with `kubectl`, which does not go through Hypha at
   all and is therefore available exactly when the RPC path is not.
3. Read Serve health from the Ray dashboard rather than from the worker.
   Check that the site *has* Ray pods first — in at least one
   `external-cluster` deployment `kubectl get pods -A | grep -i ray`
   matched nothing anywhere, so Ray ran inside the worker pod and there
   was no separate dashboard to read.

**And never conclude a service is ABSENT from a listing.** The RPC and
HTTP listings have been seen to disagree about which worker pod's
services existed (25 entries vs 28, naming different pods) — and ~24
minutes later to agree at 25. Only an exact-id lookup can answer an
absence question; asserting one from the RPC listing produced a false
"production app is unreachable" report and an unnecessary escalation, and
agreement on a single run does not retire the problem.

## Kubernetes, both sites

- **A namespace you cannot see is reported as `Forbidden`, not
  `NotFound`.** So `helm list -n <wrong-namespace>` returning Forbidden
  reads exactly like revoked RBAC, and is not. Before concluding access
  was taken away, check `kubectl get ns -o name` and `kubectl auth can-i
  list pods -n <namespace>`.
- `--workspace-dir=/home/bioengine` in the worker args is a path **inside
  the container**, not a namespace.
- Ray runs on its own pods in `external-cluster` mode, so the worker pod
  holds no raylets. Its own resource footprint is small, and Ray's
  requests and limits are not this chart's concern.
- The chart carries a `values-dev.yaml` alongside `values.yaml`. Use the
  dev values for a `-devN` image, never the prod values file.
- The two sites are kept in **lock-step on the worker image tag**. If you
  bump one, bump the other in the same piece of work, or say explicitly
  why not.
- If a cluster credential has expired, **ask for a refresh**; do not
  attempt to re-auth.

## SLURM

- Entry point is `scripts/start_hpc_worker.sh`. It derives the image tag
  from `pyproject.toml` — or from `main` on GitHub when run outside a
  clone — so **the image tag follows the checkout's version**, and a stale
  checkout silently validates a stale worker.
- Apptainer, not Docker. SIF builds break where the host sets
  `yama.ptrace_scope=2`, which blocks the proot/mksquashfs path. The
  working path is `apptainer build --sandbox` to a directory image; the
  script accepts a sandbox directory as well as a `.sif`.
- The worker is spun up **on demand**, not persistently.

## Dos

- **Diff the LIVE args against the chart before you roll.** Revisions
  have been applied out-of-band, so `values.yaml` has at times been
  *behind* the running pod — a `helm upgrade` then silently reverts things
  nobody meant to revert. Compare `kubectl get deploy -n <ns> <name> -o
  yaml` against the rendered chart first, and reconcile the file before
  using it.
- **Read the free disk of every node before a worker roll, and before an app
  version with a changed environment.** Either can make Ray build an app's
  Python environment again, up to 7.4 GB on one node, within minutes. On
  de.NBI, do not start while any node has less than 35 GB free: the kubelet
  there evicts pods below 15 % (15.4 GB), and one of them is the Ray head,
  which takes every app with it. It happened on 2026-12-24 that a roll
  brought that node to its limit in 4 minutes, too fast for an alarm. The
  KTH nodes are larger (320 GB, 175 GB or more free that day).
  ```bash
  for n in $(kubectl get nodes -o jsonpath='{.items[*].metadata.name}'); do
    kubectl get --raw "/api/v1/nodes/$n/proxy/stats/summary" |
      python3 -c 'import json,sys; f=json.load(sys.stdin)["node"]["fs"]; print(sys.argv[1], round(f["availableBytes"]/1e9,1), "GB free of", round(f["capacityBytes"]/1e9,1))' "$n"
  done
  ```
  On KTH our user may not read `nodes/proxy`, so this is `Forbidden` there.
  Read the disk inside the Ray pods instead, one on each node that Ray uses:
  ```bash
  for p in $(kubectl -n ray-cluster get pods -l ray.io/node-type -o name); do
    echo "$p $(kubectl -n ray-cluster exec "$p" -- df -h --output=avail,size /tmp 2>/dev/null | tail -1)"
  done
  ```
  A node that gives no number was not read. That is not a node with room.
- **Read the `values.yaml` comments before changing a value.** Both charts
  carry long, dated, measured rationales (liveness probe design, resource
  requests, why `--token` was removed). They encode past incidents. If you
  are about to contradict one, say so out loud.
- **Keep `image.tag` and the startup args as one change** where the
  comments say they are coupled.
- **Change the version of a pinned app in this order:**
  1. On the running worker, call `deploy_app` with the `application_id` of
     the pin, the new `version` and the app's `hypha_token`. Without the
     `application_id` you start a second instance under a random name, and
     the pinned one stays as it is. For the token, see the Don'ts.
     Then read `get_app_status` for this `application_id` until it says
     `status: RUNNING` and `version_verified: true`. The field `version`
     alone shows the new version as soon as you have asked for it.
  2. Set the pin in the chart to the same version, then roll.

  A roll that changes the pin itself interrupts the app again and again.
  The old and the new worker run side by side for a while, and each one
  deletes the version that the other has deployed. Measured with an app
  that starts in 5 s: 4 to 5 gaps and 81 to 84 s without an answer, and
  the old version came back in between. In the order above there are two
  short gaps, one for each step: 17 to 18 s in all with the same app. It is
  not zero, because a starting worker deploys every pinned app again, also
  at the version that already runs. An app that loads a model is away for
  as long as it needs to start.
  - A worker release that ends this fight helps only when both workers have
    it, so the first roll to that release still needs this order.
  - The fallback is the strategy `Recreate`, which ends the old worker
    before it starts the new one. It needs an edit of
    `templates/deployment.yaml`; the charts have no value for it. Its cost:
    no worker at all in between, and none until somebody acts if the new
    one does not start. The apps go on running on Ray, but nobody can
    deploy or read a status.
- Record which helm revision you created, so the next reader can tell
  chart state from live state.

## Don'ts

- **Never put a token on the command line.** `$(VAR)` is expanded by
  Kubernetes at render time and lands in `/proc/<pid>/cmdline`, which is
  world-readable. `HYPHA_TOKEN` is already injected as a pod env var from
  the secret, and 0.16.37+ resolves `--token-file > --token >
  HYPHA_TOKEN`. A mounted secret *file* does not work either: the pod runs
  `runAsUser: 65534` with no `fsGroup`, secret files are root-owned mode
  0400, and an unreadable `--token-file` is a hard startup error.
- **Do not assume `--startup-applications` protects an app.** It does the
  opposite of what the name suggests on restart: a worker that restarts
  re-adopts live Ray Serve apps at their *live* version, but any app
  listed in `--startup-applications` is force-**reset** to the version
  pinned there. A pinned-but-stale version has already rolled an app back
  six published releases. Before a roll, read the live versions from
  `get_app_status` and make the pins match.
- **Never roll `model-runner` back below 2.11.25**, by an app deploy or by a
  helm revision that pins it. Deleting a version of a Hypha artifact moved
  the later versions onto each other's files, so those version numbers can
  serve another version's code. Do not delete the old versions to tidy up:
  that would move the newer ones too.
  Before a `helm upgrade`, compare the version the chart pins with the
  version that runs: a chart copy that is behind can pin one of these.
- **Do not infer `disable_gpu` from `num_gpus`.** They are independent:
  `gpu_enabled` is permission, `num_gpus` is what the app's manifest
  requests. Read `gpu_enabled` from `get_app_status`.
- **Do not redeploy an app by RPC without passing `hypha_token`.** An app
  recovered from Serve state is stored with `hypha_token: None`, so an RPC
  redeploy that omits it drops a credential the running replica still
  holds. For `model-runner` this fails *silently* — it falls back to
  anonymous read-only and merely stops publishing test reports while still
  reporting RUNNING.
- **Do not `stop_app`/`delete_app` a failed deployment while diagnosing.**
  `get_app_status(application_ids=[...])` → `deployments.<name>.logs` is
  the primary signal, and `stop_app` discards it.
- **`RUNNING` is not `working`.** Check the replica logs for the thing you
  changed, not the status field.

## Reporting back

Each validation writes down, per site: the image tag that actually ran,
the helm revision or job id, the pod or replica name, and the specific log
line or RPC result that proves the behaviour. "Deployed and healthy" is
not evidence.
