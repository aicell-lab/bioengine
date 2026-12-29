# BioEngine Worker — Deployment Guide

BioEngine supports three deployment modes. The easiest way to generate deployment commands for your environment is the **[BioEngine Dashboard](https://bioimage.io/#/bioengine)**, which provides an interactive configuration wizard.

---

## Prerequisites (all modes)

- A **Hypha account** — sign in at [hypha.aicell.io](https://hypha.aicell.io) to get a token
- The worker registers itself as a Hypha service on startup; your workspace and service ID are printed in the logs

---

## Supplying the token

The worker takes its Hypha token from the first of these that is set:

1. `--token-file PATH` — the file's contents, whitespace-stripped
2. `--token VALUE`
3. the `HYPHA_TOKEN` environment variable

With none of them set the worker prompts for an interactive login, which is fine on a workstation and useless in a container.

**Prefer `--token-file` or `HYPHA_TOKEN` for anything unattended.** A token passed with `--token` lands in `/proc/<pid>/cmdline`, which is world-readable: any user who can run a process next to the worker can read it, and any routine "what is this running with?" diagnostic copies it into its own output. `/proc/<pid>/environ` is readable only by the process owner, and a mounted file is readable only by whoever the mount permits. The worker prints a warning to stderr when `--token` is used.

**The worker keeps its own token to itself.** At its start it takes its credentials out of its environment and its arguments, so nothing that it starts gets them. An app has a token only if it is deployed with one, see [Per-deployment credentials](apps-guide.md#per-deployment-credentials). What to know:

- In `single-machine` and `slurm` mode, use `HYPHA_TOKEN`. Apps can run beside the worker there, as the same user, and can open a file given with `--token-file`; the worker warns about it.
- If you start the worker from a script of your own inside the container, start it with `exec python -m bioengine.worker ...`, so that the script does not stay behind with the token.
- On a SLURM site the shell from which you call `start_hpc_worker.sh` keeps the token too. An Apptainer without setuid, the default since version 1.1, separates the container from it. With a setuid installation it does not; ask your site if you are not sure.

This protects the token of the worker. It does not make it safe to run code that you do not trust.

On Kubernetes, mount the Secret and point `--token-file` at it rather than expanding it into an argument:

```yaml
spec:
  securityContext:
    fsGroup: 65534            # must match the container's runAsGroup
  containers:
    - name: bioengine-worker
      securityContext:
        runAsNonRoot: true
        runAsUser: 65534
        runAsGroup: 65534
      args:
        - "--token-file=/var/run/secrets/hypha/token"
      volumeMounts:
        - name: hypha-token
          mountPath: /var/run/secrets/hypha
          readOnly: true
  volumes:
    - name: hypha-token
      secret:
        secretName: bioengine-worker
        defaultMode: 0440
        items:
          - key: token
            path: token
```

**Set the mode and `fsGroup` together, or the worker will not start.** A Secret volume is mounted `0644` by default — world-readable inside the container, which is the same exposure this is meant to remove. But kubelet writes those files as `root:root` unless `fsGroup` is set, so tightening the mode without it locks out the very process that needs to read the file, and the worker then exits with `Could not read --token-file`. Two working combinations:

| Container runs as | Mode | `fsGroup` | Who can read |
|---|---|---|---|
| non-root (`runAsUser: 65534`) | `0440` | `65534` | root and the worker's group |
| root | `0400` | — | root only |

The worker image sets no `USER`, so a plain `docker run` is root and `0400` works. Production Kubernetes deployments generally are not root — the KTH chart runs `runAsNonRoot: true, runAsUser: 65534` — which is why `0400` alone is the wrong default to copy.

> **Run as a uid that exists in `/etc/passwd`.** `65534` (`nobody`) does; an arbitrary
> uid injected by the platform may not. Ray hands `virtualenv` an empty environment, so
> `HOME` is unset while a `runtime_env` venv is built; with no passwd entry for the uid,
> `platformdirs` has no source left for the home directory. From 4.12.1 it raises rather
> than falling back, and **no new `runtime_env` venv can be built at all**:
> `RuntimeError: could not determine the home directory for '~/.config'`. Already-cached
> venvs keep working, so this surfaces only on a first-time deploy of an app with a new
> `pip` spec. `requirements-worker.txt` pins `platformdirs<4.12` to keep the fallback.
>
> **Setting `HOME` does NOT help**, and neither does an absolute `XDG_*`. Ray hands
> `virtualenv` an *empty* environment, so whatever you export is discarded before
> `platformdirs` ever looks — measured on an unpinned image with
> `docker run -e HOME=/tmp --user 61234:61234`, which fails with the identical
> `RuntimeError`. The error message suggests setting `HOME` too, and it is wrong for the
> same reason. If you lift the pin, the workaround that does work is to give the uid a
> **passwd entry**, for example by bind-mounting an `/etc/passwd` that contains it.

Substitute your own secret name and key. `items` maps a key in the Secret to a filename in the mount, so a Secret holding the token under `HYPHA_TOKEN` needs `- key: HYPHA_TOKEN`. Get it wrong and kubelet refuses to set the volume up at all (`FailedMount`, `references non-existent secret key`) and the container never starts; mark the volume `optional: true` and the file is simply absent, at which point the worker exits at startup with `Could not read --token-file`.

`--token=$(HYPHA_TOKEN)` is the shape to avoid: Kubernetes expands it at render time, so the Deployment spec keeps only the placeholder and looks clean under `kubectl get deploy -o yaml` while the live process carries the value.

---

## Who can control the worker

`--admin-users` takes a space-separated list of emails or user IDs and defaults to the account whose token started the worker. Admins can perform every admin operation on the worker, in every deployment mode.

**The users you name in `--admin-users` can never lose admin permissions on a running worker.** No other admin can remove them, and neither can they themselves. This closes a lockout that had no recovery: the runtime admin list is persisted to `<workspace-dir>/admin_users.json` and that file overrides the startup flag, so once a starting user had been removed, editing `--admin-users` and restarting did not bring them back. If the persisted file is missing a starting user — because an older worker allowed the removal, or because it was edited by hand — the worker restores them at startup and logs that it did.

> **Demoting a starting user takes two steps, and the first one alone looks like it worked.** Drop them from `--admin-users` and restart: that stops them being a starting user, but does **not** revoke their access, because the persisted admin list overrides the startup flag and still lists them. Then call `remove_admin_user` for them, which now succeeds. If you stop after the restart they remain a full admin.

> **`--admin-users '*'` is no longer honoured.** A `*` entry is dropped at startup with a warning, whether it came from the flag or from the persisted admin list. It used to mean remote code execution open to the internet: the worker's Hypha service is registered with public visibility, a service's authorization gates invocation rather than discovery, and almost every admin operation is gated on the admin list — so `*` made **any caller that could reach the Hypha server, including an unauthenticated anonymous one, a full admin of the worker**. They could run arbitrary Python on the deployment through `run_code`, `deploy_app` or `upload_app`, with whatever filesystem, credentials and network access its Ray cluster is given, and destroy it through `stop_worker`, `stop_all_apps` or `delete_app`.
>
> **Migrating off it:** the account whose token starts the worker is always an admin, so a worker that relied on `*` keeps working for its operator and stops working for everyone else. Name the others in `--admin-users`, add them on the running worker with `add_admin_user`, or turn on `--enable-access-requests` and let them ask.
>
> **Redeploy any app that was deployed while the wildcard was in effect.** The admin list is injected into each app's `authorized_users` once, at deploy time, so an app deployed under a wildcard admin list has `*` baked into its own rules — and a rule that already contains `*` is left alone by later injection, including the re-injection that happens when the worker recovers running apps after a restart. Those apps therefore stay callable by anyone after this upgrade, even though the worker itself no longer honours the wildcard. Upgrading the worker does not fix them; redeploying them does.

### Who can see the worker

`--service-visibility` sets the Hypha visibility of the worker service. The default, `public`, lists the worker to every client of the Hypha server, anonymous ones included, and lets anyone call its read-only methods such as `get_status` and `get_app_status`. That is what a worker offered to the community wants. An internal worker, one that should only serve its own team, starts with `--service-visibility protected`: only members of the worker's workspace can then find it or call any of its methods, and it no longer shows up when the public workers are listed.

`protected` limits **every** method, admin ones included. A user named in `--admin-users` who is not a member of the worker's workspace is refused before the admin check runs, so they lose control of the worker; make every admin a workspace member first. Likewise `--enable-access-requests` only reaches workspace members.

> **A tokenless health probe breaks under `protected`.** The Kubernetes startup probe, and the manifests the website's worker guide generates, curl `get_status` without a token. A protected worker refuses that call, so such a pod never passes its startup probe and is restarted in a loop. Before switching a Kubernetes worker to `protected`, change its probes to read the heartbeat file (`python -m bioengine.heartbeat`) or give them a token. Workers started by SLURM or by hand have no such probe and are not affected.

The option covers the worker service only. Each deployed app registers its own services, and those are always public: an app on a protected worker can still be listed by anyone, and who may call it is decided by the `authorized_users` it was deployed with.

### Letting users ask for access

`--enable-access-requests` is off by default. Turning it on adds two public methods to the worker service — `request_admin_access`, which any logged-in caller may invoke, and `get_admin_access_request`, which returns only the caller's own request — plus `list_access_requests` and `resolve_access_request` for admins. With the flag off none of the four is registered, so there is no request surface at all.

A request is keyed on the caller's email address, and each account gets exactly one. A second request is refused rather than queued or replacing the first, so a decision already taken cannot be reset by asking again. Requests are persisted next to the admin list at `<workspace-dir>/access_requests.json`, so a pod restart does not silently discard them.

Admins resolve a request with `resolve_access_request(user, decision)`:

| Decision | Effect |
|---|---|
| `grant` | Adds the requester to the admin users, immediately and across restarts. A granted admin is *not* a starting user, so they can be removed again later. |
| `deny` | Records the refusal and leaves it in place. The requester cannot re-file. |
| `clear` | Deletes the record, so the requester may ask again. This is how a denial is lifted. |

Unauthenticated callers are refused: Hypha reports no email address for them and mints a fresh random user id per anonymous connection, so an anonymous request names no account that could be granted. Note that one-request-per-account bounds requests per *account*, not per person — anyone able to register additional Hypha accounts can file additional requests. Treat the flag as a convenience for a known user community, not as a hardened public endpoint.

Editing the admin list still requires a caller *named* in it. `add_admin_user`, `remove_admin_user` and `resolve_access_request` are checked with the wildcard refused, so a `*` entry in the admin list would not authorize them even before it was dropped — they are the methods that widen or narrow the authorized set itself, and a caller who is only an admin by wildcard must not be able to make that permanent.

---

## Mode 1: Single Machine

Runs a local Ray cluster on one machine. Good for workstations, development, and small-scale analysis.

### The `bioengine` CLI (recommended)

```bash
pip install "bioengine[cli]"

bioengine worker start -- \
  --mode single-machine \
  --head-num-cpus 4 \
  --head-num-gpus 1
```

This runs the worker image in a container. It picks the first of `docker`, `podman`, `apptainer` and `singularity` on your `PATH`, mounts `~/.bioengine` as the workspace, passes `HYPHA_TOKEN` through the environment, and pins the image tag to the installed `bioengine` version. Everything after `--` is forwarded verbatim to `python -m bioengine.worker` inside the container — see `bioengine worker start -- --help` for the full list.

```bash
bioengine worker start --dry-run -- --mode single-machine  # print the command, run nothing
bioengine worker start -d -- --mode single-machine --head-num-cpus 2   # run in the background
bioengine worker logs -f
bioengine worker stop
```

| Option | Default | Description |
|---|---|---|
| `--runtime` | `auto` | `docker`, `podman`, `apptainer`, `singularity`, or `native` to run the worker in the current environment instead of a container |
| `--image` | `ghcr.io/aicell-lab/bioengine-worker:<version>` | Worker image |
| `--workspace-dir` | `~/.bioengine` | Host directory mounted at `/.bioengine` |
| `--name` | `bioengine-worker` | Container name. Starting a second worker while this name is taken is refused — give it a different `--name` |
| `--gpus` / `--no-gpus` | on when `nvidia-smi` is present | Whether to give the container GPUs |
| `--shm-size` | `8g` | Shared memory size |
| `--detach` / `-d` | off | Run in the background |
| `--dry-run` | off | Print the command instead of running it |

`--gpus` only decides whether the *container* sees GPUs; tell Ray to use them with `--head-num-gpus` after the `--`.

### Running the container directly

The CLI is a thin wrapper — the underlying commands work on their own:

```bash
docker run --rm -it \
  --user $(id -u):$(id -g) \
  --shm-size=8g \
  --gpus=all $(for d in /dev/nvidia[0-9]* /dev/nvidiactl /dev/nvidia-modeset /dev/nvidia-uvm /dev/nvidia-uvm-tools; do [ -c "$d" ] && printf -- '--device=%s ' "$d"; done) \
  -v $HOME/.bioengine:/.bioengine \
  ghcr.io/aicell-lab/bioengine-worker:latest \
  python -m bioengine.worker \
    --mode single-machine \
    --head-num-cpus 4 \
    --head-num-gpus 1
```

**GPU support:**
- Docker: `--gpus=all` (requires [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)) **plus an explicit `--device` for each NVIDIA node** — see below
- Podman: use `--device nvidia.com/gpu=all` instead; its CDI reference already names the devices in the spec
- No GPU: omit the GPU flag; CPU-only inference still works for most models

> **Why `--gpus=all` is not enough on its own.** It records only a *DeviceRequest*: the nvidia-container-runtime prestart hook injects the device nodes and patches the device cgroup afterwards, so the container's OCI spec never names them. Anything that makes runc re-apply the cgroup — classically a `systemctl daemon-reload`, including ones fired by package managers — rebuilds the allowlist **from that spec** and silently drops the hook's patch. The container keeps running, and applications already holding the GPU keep working, so nothing looks wrong until the next process that needs a fresh CUDA context fails with `CUDA_ERROR_NO_DEVICE`. Listing the nodes with `--device` puts them where the rebuild looks. Preconditions are cgroup v2 with Docker's systemd cgroup driver; check yours with `docker info --format '{{.CgroupDriver}} {{.CgroupVersion}}'`.
>
> The `--device` flags are **additional**, never a replacement. The driver libraries come from the same hook, so a container given the nodes without `--gpus` fails at `libcuda.so.1: cannot open shared object file`.
>
> The list is deliberately only what the hook injects. `/dev/nvidia-caps/*` is **not** included: `--gpus=all` never grants those, so naming them would protect nothing while handing out the MIG-configuration capability that nvidia-container-toolkit gates behind `NVIDIA_MIG_CONFIG_DEVICES`.
>
> `bioengine worker start` adds these for you on Docker; the expansion above is for hand-written commands.

**Apptainer / Singularity** (HPC login nodes without Docker):

```bash
apptainer exec \
  --nv \
  --bind $HOME/.bioengine:/.bioengine \
  docker://ghcr.io/aicell-lab/bioengine-worker:latest \
  python -m bioengine.worker \
    --mode single-machine \
    --head-num-cpus 4 \
    --head-num-gpus 1
```

### Restarting after a crash

A single-machine worker runs its own Ray cluster. If that cluster dies, the worker cannot bring it back. It logs `The Ray cluster of this worker is gone` and ends with an error, usually after 3 to 5 minutes, or after about one minute if Ray's control store died. Give the container a restart policy, so that it starts again by itself:

```bash
docker run -d --restart on-failure --name bioengine-worker -e HYPHA_TOKEN ... \
  ghcr.io/aicell-lab/bioengine-worker:latest \
  python -m bioengine.worker --mode single-machine ...
```

- `--restart` replaces `--rm`; Docker refuses the two together.
- The worker must find its token without asking, see [Supplying the token](#supplying-the-token).
- Apps from `--startup-applications` are deployed again. Apps that you deployed by hand are not.
- `bioengine worker start` sets no restart policy. After such an exit, start the worker again yourself.

### Key parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--mode` | — | Must be `single-machine` |
| `--head-num-cpus` | 2 | CPU cores for the Ray head node |
| `--head-num-gpus` | 0 | GPUs for the Ray head node |
| `--workspace` | auto | Hypha workspace name (auto-detected from token) |
| `--server-url` | `https://hypha.aicell.io` | Hypha server URL |
| `--token-file` | — | File holding the Hypha authentication token — see [Supplying the token](#supplying-the-token) |
| `--token` | prompt | Hypha authentication token, visible in the process table — see [Supplying the token](#supplying-the-token) |
| `--admin-users` | current user | Space-separated emails; `*` is not honoured — see [Who can control the worker](#who-can-control-the-worker) |
| `--service-visibility` | `public` | `public` or `protected` — see [Who can see the worker](#who-can-see-the-worker) |
| `--enable-access-requests` | off | Let non-admins ask to become admins — see [Letting users ask for access](#letting-users-ask-for-access) |
| `--client-id` | auto | Unique service identifier |
| `--runtime-env-setup-timeout-seconds` | 3600 | How long the packages of one application may take to install, in every mode |

The packages of an application are installed at its first start on a computer. If that takes longer
than the limit, Ray removes what is there and starts from nothing, three times in all; with the
default that is three hours. `get_app_status` says from the first limit on that the parts wait for
longer than that, and names the cause after the third. Raise the limit where the connection is slow.

The workspace directory defaults to `~/.bioengine` and is mounted into the container at `/.bioengine`.

---

## Mode 2: External Cluster (Kubernetes / KubeRay)

Connects to a pre-existing Ray cluster instead of creating one. Suited for Kubernetes environments managed with [KubeRay](https://ray-project.github.io/kuberay/).

### 1. Deploy a Ray cluster with KubeRay

```bash
helm install kuberay-operator kuberay/kuberay-operator
kubectl apply -f raycluster.yaml
```

### 2. Run the BioEngine worker

```bash
python -m bioengine.worker \
  --mode external-cluster \
  --connection-address ray://raycluster-head-svc:10001
```

Or as a Kubernetes Deployment (example):

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: bioengine-worker
spec:
  replicas: 1
  template:
    spec:
      securityContext:
        fsGroup: 65534           # lets runAsGroup read the mounted Secret
      containers:
        - name: bioengine-worker
          image: ghcr.io/aicell-lab/bioengine-worker:latest
          securityContext:
            runAsNonRoot: true
            runAsUser: 65534
            runAsGroup: 65534
          args:
            - python
            - -m
            - bioengine.worker
            - --mode=external-cluster
            - --connection-address=ray://raycluster-head-svc:10001
            - --token-file=/var/run/secrets/hypha/token
          resources:
            requests: { memory: "2Gi", cpu: "1" }
            limits:   { memory: "4Gi", cpu: "2" }
          volumeMounts:
            - name: bioengine-storage
              mountPath: /.bioengine
            - name: hypha-token
              mountPath: /var/run/secrets/hypha
              readOnly: true
      volumes:
        - name: bioengine-storage
          persistentVolumeClaim:
            claimName: bioengine-pvc  # 10Gi PVC
        - name: hypha-token
          secret:
            secretName: bioengine-worker
            defaultMode: 0440
            items:
              - key: token
                path: token
```

See [Supplying the token](#supplying-the-token) for why the token is mounted rather than passed as `--token=$(HYPHA_TOKEN)`.

### Replacing a worker

During a rolling update the old and the new worker run side by side on the same Ray cluster. The worker that deploys an application last looks after it. The other one neither repairs nor replaces it, and its `get_app_status` names that worker in `handed_over_to`.

- An app whose pinned version changes is interrupted once.
- A pinned app that already runs as it is pinned is not interrupted, and jobs on it go on. That needs the same version of the worker, the same settings and source, a healthy app, and a Hypha token with more than a third of its life left. In every other case the app is deployed again, which is one interruption. The log of the worker names the reason.
- A secret of an app is compared too: a variable with a name like `HF_TOKEN` or `api_key`, with an underscore in front, or with a value that looks like a token, and the `hypha_token` of its pin. The worker asks the running replicas, also while they work, and stores nothing for this comparison. If one of the deployments of the app has scaled to zero, it cannot answer, and the whole app is deployed again.
- Put an underscore in front of every secret variable. The value of any other variable is stored in clear text with the running app, also if its name is `HF_TOKEN`.
- An app with a secret in its `application_kwargs` is deployed again at every restart. Use a variable with an underscore in front for the secret.
- An app that is left alone keeps the `BIOENGINE_WORKER_SERVICE_ID` of the worker that deployed it, also when the new worker has another one.
- The Hypha token that the worker makes for a pinned app ends 30 days after its deployment. From day 20 on, `get_app_status` and the log say so. Restart the worker, or deploy the app again.
- The worker makes two more tokens for every app, one for its connection to Hypha and one for its source. They last 12 hours, and the worker renews them after 8. An app stays connected if the worker is down for longer; only a new replica then needs the worker back.
- After a rollback to a version before 0.16.206, deploy the apps of the newer version again within 4 hours. The older worker does not renew these two tokens.
- Once the worker that looks after an app has ended, the other one takes over and restores the version that it deployed itself. So the app ends at the version of the worker that is left, also after a rollback.
- If a worker ends without a goodbye, the other one notices it after about two minutes and repairs the app from then on. A running app keeps its version until ten minutes have passed, because a crashed worker is usually started again. The message of `get_app_status` says so.
- `deploy_app` and `stop_app` work on either worker. A new version that you deploy on the worker that is about to end lasts until it ends. An app that only that worker has deployed stays, and the other worker looks after it. An app that was stopped stays stopped.
- Both workers need a version that knows this. In a roll from an older version, the old worker can still replace the app.

### Key parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--mode` | — | Must be `external-cluster` |
| `--connection-address` | — | Ray cluster address, e.g. `ray://host:10001` |
| `--client-server-port` | 10001 | Ray client connection port |
| `--serve-port` | 8000 | Ray Serve HTTP endpoint port |
| `--workspace` | auto | Hypha workspace name |
| `--server-url` | `https://hypha.aicell.io` | Hypha server URL |
| `--token-file` | — | File holding the Hypha authentication token — see [Supplying the token](#supplying-the-token) |
| `--token` | prompt | Hypha authentication token, visible in the process table — see [Supplying the token](#supplying-the-token) |

---

## Mode 3: SLURM / HPC

> **Note:** SLURM support is under active development. The information below reflects the current state; details may change.

Runs BioEngine on an HPC cluster managed by SLURM. The worker submits Ray worker jobs via `sbatch` and auto-scales based on demand.

### Quick start (from a login node)

```bash
bash <(curl -s https://raw.githubusercontent.com/aicell-lab/bioengine/refs/heads/main/scripts/start_hpc_worker.sh)
```

The script handles container image download (via Singularity/Apptainer), Ray cluster setup, and SLURM job management automatically.

### Prerequisites

- SLURM commands (`sbatch`, `squeue`, `scancel`) available in `$PATH`
- Singularity or Apptainer installed on compute nodes
- A shared filesystem accessible from all nodes
- Network access from compute nodes (to pull the container image on first run)

### Key SLURM parameters

| Parameter | Description |
|-----------|-------------|
| `--workspace-dir PATH` | Shared filesystem path used by all nodes |
| `--image IMAGE` | Container image for worker jobs |
| `--default-num-gpus N` | GPUs requested per SLURM job, as a minimum (default 1) |
| `--default-num-cpus N` | CPUs requested per SLURM job |
| `--default-mem-in-gb-per-cpu GB` | Memory per CPU for SLURM jobs |
| `--default-time-limit HH:MM:SS` | Time limit per worker job, see [below](#what-the-time-limit-of-a-job-means) |
| `--min-workers N` | Minimum number of worker nodes |
| `--max-workers N` | Maximum number of worker nodes |
| `--further-slurm-args ...` | Extra arguments passed to `sbatch` |

Monitor submitted jobs with `squeue -u $USER`.

> **One head per workspace folder.** The jobs of a worker carry a name that comes from
> `--worker-workspace-dir`, and a worker cancels every job of that name when it stops. Two heads
> that run at the same time need two folders, or the first to stop cancels the jobs of the other.

A job that runs for 15 minutes without joining the cluster is cancelled, and a new one is
submitted if the work is still waiting.

An application that needs no GPU gets a job with one all the same, if it fits on no running node: `--default-num-gpus` applies to every job. Only replicas that ask for at most 1 CPU [try the head first](#when-an-idle-worker-job-is-released).

#### When no job comes

The message of a deploying application, and `ray_cluster.slurm_jobs` in the worker's `get_status`, say what the worker waits for:

- `queued`: jobs that wait, with SLURM's reason, such as `(Priority)`.
- `other`: jobs in a rare state, such as `SUSPENDED`.
- `last_refusal`: SLURM did not accept a job. The worker tries the same resources again after 1, 2, 4 and 8 minutes, then every 10 minutes; requests for other resources do not wait. With `--slurm-accounts` it tries the next account within seconds.
- `error`: the queue could not be read. The lists are empty then, although jobs may exist.

Reasons are given in SLURM's own words. A text that is not SLURM's own, such as one from a site plugin, can name accounts or paths, so it is only in the worker's log.

#### What the time limit of a job means

SLURM ends a worker job at `--default-time-limit`, also while an application is working in it. The worker does not move the work and cannot save it. A long run, such as a training, has to fit into the time that is left in its job, or has to save checkpoints that it can continue from. The application itself starts again in a new job.

If the worker itself runs in a SLURM job, that job has a time limit too; the [next section](#keeping-the-worker-running-beyond-its-own-time-limit) shows how the worker continues in a new job. At its end the launcher script cancels the worker jobs, and by default SLURM allows only 30 seconds for that. Ask for the end signal earlier, here 3 minutes before the limit, and pass it on to the launcher:

```bash
#SBATCH --signal=B:TERM@180

bash start_hpc_worker.sh --mode slurm ... &
launcher=$!
trap 'kill -TERM $launcher; wait $launcher' TERM
wait $launcher
```

#### Keeping the worker running beyond its own time limit

A worker that runs in a SLURM job ends with that job. To keep it running, let each job queue its successor. Save this as `bioengine-head.sh` beside `start_hpc_worker.sh` and add your own SLURM and worker options:

```bash
#!/bin/bash
#SBATCH --job-name=bioengine-head
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --signal=B:TERM@180

bash start_hpc_worker.sh --mode slurm ... &
launcher=$!
trap 'kill -TERM $launcher; wait $launcher' TERM

# After ten minutes, queue the next job. It starts when this one has ended.
(
  sleep 600
  if [ ! -e bioengine-head.stop ]; then
    sbatch --dependency=afterany:$SLURM_JOB_ID bioengine-head.sh
  fi
) &

wait $launcher
```

Start it once from that folder with `sbatch bioengine-head.sh`.

- A worker that fails in its first ten minutes gets no successor, so a wrong option does not start jobs without end.
- SLURM copies the script when it is submitted. A change to the file, such as a new image version, takes effect with the next job that is queued after it.
- Set `--image` to stay on one version. Without it, each new job may take a newer one.
- **At the change, all apps stop and their GPU jobs end.** The worker is away until SLURM starts the next job. Apps from `--startup-applications` are deployed again. Deploy the others yourself, and let long runs save checkpoints.
- The worker must find its token without asking, see [Supplying the token](#supplying-the-token). The token must stay valid for all the jobs that follow.

**To stop the worker for good,** look up the two jobs, the running one and its successor, and end them in this order:

```bash
touch bioengine-head.stop
squeue -u $USER -n bioengine-head
scancel SUCCESSOR
scancel --batch --signal=TERM RUNNING
```

The last line sends the end signal to the script, so the worker has time to cancel its GPU jobs; the job then ends by itself. A plain `scancel` leaves it only as long as the site allows, often 30 seconds. Cancel the successor first, or it starts as soon as the running job ends. Remove `bioengine-head.stop` before you start the worker again.

**To replace a running worker early,** for example with a new version, change `bioengine-head.sh` first. The successor that waits already holds the old script, so it has to be replaced too:

```bash
sbatch --test-only bioengine-head.sh
squeue -u $USER -n bioengine-head
scancel SUCCESSOR
sbatch --dependency=afterany:RUNNING bioengine-head.sh
scancel --batch --signal=TERM RUNNING
```

The first line submits nothing. It tells when SLURM expects to start such a job. This is an estimate and can be much too late, but if it is hours away, better wait with the other lines: the worker is gone until the new job starts.

#### When an idle worker job is released

The worker gives a job back after `--scale-down-threshold-seconds` (default 300) without
use. A job whose node holds no application is simply idle. For a GPU job that hosts a
deployed application, "without use" depends on whether the site has a power limit.

**Without a power limit (the default).** The node is kept while one of these holds, and
released once none of them has held for the whole threshold:

- one of its replicas is still starting: its environment is being built, or its `__init__` runs;
- a request is running on one of its replicas, for however long, even while the GPU is idle;
- a request finished on one of its replicas since the last check;
- a GPU of the job is working.

If one of these cannot be read, the node is kept. A replica whose `__init__` never finishes
therefore keeps its node until you stop the application or the job reaches its time limit.
When the node of a deployed application is released, its replica stops, and the application
asks for a new GPU job at once.

**Replicas without a GPU.** A GPU job counts as unused when its GPU is, whatever else runs
there. So a replica without a GPU that asks for at most 1 CPU goes to the head node first, and
so does the application's proxy, which holds its Hypha service. If the head has no room, they
take a worker job, and stop with it when it is given back. The log then names them, and Ray
Serve starts them again elsewhere. A replica that asks for more than 1 CPU, or sets its own
`label_selector`, is placed as Ray decides. This needs Ray 2.54 or newer, which the worker image
has.

Give the head room for them with `--head-num-cpus`: the CPUs of all such replicas, plus those of
the application you redeploy, because the old and the new replica run side by side for a moment.
On a head that is exactly full, the new replica goes to a worker job. With the default of 0, only
the proxy and replicas that ask for no CPU fit on the head.

**Memory on the head.** Ray books at most 70 % of what the head's job may use for replicas, and
uses 10 % as shared memory for the objects it passes between processes. Objects beyond that go to
disk, into Ray's temporary directory, which must not be a memory file system. The rest is for Ray's
own processes. `--head-memory-in-gb` and `--head-object-store-memory-in-gb` change the two values.

**Memory in GPU jobs.** The same shares apply to `--default-num-cpus` times
`--default-mem-in-gb-per-cpu`, so two replicas that together ask for more than 70 % of a job get
two jobs. A job that is started for a larger replica offers what that one needs, up to the whole
job. Once `--max-workers` jobs exist, no such job can be started: an application with more than
70 % is then refused, even if a job is empty. More jobs, or larger ones, make room for it. A `--mem` or `--mem-per-cpu` in
`--further-slurm-args` is not seen here.

`--min-workers` keeps that many jobs, whichever rule finds the others unused. Only a job that
the site's power policy is about to cancel is released regardless, also when that leaves fewer.
The worker submits a new job only when work is waiting, such as the replica that ran there. It
does not fill up to the minimum by itself.

> **Work the worker cannot see.** If a method starts work in the background and returns
> before that work is done, no request is running any more. While such work does not use the
> GPU, the node can be released under it. Keep the call open until the work is finished.

**With a power limit (`--gpu-min-power-watts`).** Set this at a site that cancels GPU jobs
whose average power is too low. A node that hosts a replica is then released only for low
power, and only shortly before the site would cancel the job itself
(`--gpu-power-grace-seconds`, default one hour after the job started). A running request does
not keep it: the site does not look at requests and would end the job anyway.

#### When the worker loses its own Ray

The worker runs the Ray head node in its own process tree. If that Ray dies, its apps cannot be reached any more and the worker cannot bring it back. It logs `The Ray cluster of this worker is gone` and exits with code 1 after 3 to 5 minutes. The last log line then names the SLURM jobs it leaves. If Ray's control store died, Ray itself ends the worker after about one minute, without that line.

`start_hpc_worker.sh` then cancels those jobs and ends with the same code. Work that still runs in them is lost, except for what it has saved. If the worker itself runs in a SLURM job, that job ends, and a successor that you queued with `--dependency=afterany` can start.

A Ray that only answers slowly does not end the worker.

#### Surviving site policies that kill idle GPU jobs

Some sites cancel jobs that hold a GPU without drawing power — a worker waiting for
its first deployment looks exactly like a stalled job — and exempt jobs that run inside
a reservation. Request one through `--further-slurm-args`, which takes one value and
splits it shell-style into a separate `#SBATCH` directive per argument, so no separate
flag is needed:

```bash
--further-slurm-args="--reservation=NAME --account=my-project"
--further-slurm-args=--reservation=NAME
```

Replace `NAME` with the reservation your site gave you; there is no conventional name
for it, and one site's name is not valid at another.

Join the value with `=`. The flag takes one value, so a space-separated
`--further-slurm-args --reservation=NAME` is read as two flags and argparse exits with
`expected one argument` — and quoting alone does not save it, because the shell removes
the quotes and argparse still sees a lone flag-shaped token. A quoted string survives
only when it contains a space, which makes the two-directive form work by accident and
the single-directive form fail. `=` accepts both. Same for `--further-apptainer-args`.

Leave it unset and no directive is emitted, which is the right default for sites that
have no such policy. Confirm the reservation admits you before relying on it —
`sbatch --test-only --reservation=NAME ...` reports access without creating a job, and
an account you are not a member of fails the same way an inaccessible reservation does,
so vary one at a time.

---

## What Model Runner needs from the server

Model Runner runs programs that other people have written: the code of a model, and the packages it asks for. From version 2.11.36 on, these programs get only the rights they need.

- **Running or testing a model:** it reads the model and its software, and writes only into a folder of its own. It has no network connection.
- **Installing a model's packages:** it writes only into the new environment and a temporary folder. It may use https.
- **Limits:** one hour for a test, an inference or a step of an installation, three quarters of the container's memory, and 8 GB of results for one inference. A model is also stopped when the whole container is almost full.

**The server needs:**

1. Linux 5.13 or newer. For models with their own software: Linux 6.7 or newer.
2. A 64-bit x86 processor.
3. A container that allows Landlock, a security function of Linux. Docker 29 does. An older Docker or host system may refuse it: update it, or start the container with `--security-opt seccomp=unconfined`. That option removes Docker's own filter from the whole worker, so prefer the update.

Ask the running app whether the limits hold:

```python
runner = await server.get_service("<workspace>/model-runner")
print((await runner.get_status())["limits"])
# {'run': 'in force', 'environment build': 'in force'}
```

Where something is missing, the value is the reason, and Model Runner refuses the models it cannot limit. If you trust some models, name them when you deploy the app:

```python
application_env_vars={"*": {"MODELS_WITHOUT_LIMITS": "affable-shark,powerful-chipmunk"}}
```

These models then run with all rights of the server. `*` stands for all models: use it only where every model comes from you.

**One thing remains possible:** a package that is being installed could take away the right to run the server's own conda or Python, where these belong to the same user. It cannot change what is in them. Installing conda again repairs it.

**A model cannot download files while it runs.** Name each file in the model's description (`rdf.yaml`) with its https address, and its `sha256` so that a wrong file is noticed. Model Runner then fetches it before the model starts.

## What a worker asks and tells others

- **Location.** At the start the worker asks a public web service (ipwho.is, then others) for the region
  of its computer, and shows it in its status. `--no-location-lookup` leaves that out.
- **Reports of Ray.** Ray would send reports about its use to its makers. A worker that starts Ray itself
  switches that off, also the one empty report that Ray sends to say so. Set
  `RAY_USAGE_STATS_ENABLED=1` to allow them: `bioengine worker start` and the SLURM script hand it on,
  with a container of your own it belongs inside. On an external cluster set
  `RAY_USAGE_STATS_ENABLED=0` and `RAY_USAGE_STATS_REPORT_URL=http://127.0.0.1:9/` on the head node of Ray.

## After deployment

Once the worker is running, it prints its **service ID** (e.g. `ws-user-abc123/bioengine-worker`). Use this to connect from Python:

```python
from hypha_rpc import connect_to_server, login

token = await login({"server_url": "https://hypha.aicell.io"})
server = await connect_to_server({"server_url": "https://hypha.aicell.io", "token": token})
worker = await server.get_service("your-workspace/bioengine-worker")

status = await worker.get_status()
print(status)
```

You can also manage your worker from the **[BioEngine Dashboard](https://bioimage.io/#/bioengine)**.
