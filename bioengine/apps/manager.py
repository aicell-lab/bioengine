import asyncio
import contextlib
import hashlib
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple, Union

from haikunator import Haikunator
from hypha_rpc import connect_to_server
from hypha_rpc.rpc import RemoteService
from hypha_rpc.utils.schema import schema_method
from pydantic import Field
import ray
from ray import serve
from ray.exceptions import ActorDiedError

# Imported rather than hardcoded so a Ray upgrade that moves these fails loudly
# here instead of silently never detecting a lost controller again.
from ray.serve._private.constants import SERVE_CONTROLLER_NAME, SERVE_NAMESPACE
from ray.serve.config import AutoscalingConfig

from bioengine import __version__
from bioengine.apps.app_claims import (
    KEEP_VERSION_FOR_S,
    WORKER_SILENT_AFTER_S,
    AppClaims,
)
from bioengine._app.replica_init import FILES_ARE_OTHERS
from bioengine._app.mixin import (
    OF_THE_FRAMEWORK,
    PROXY_ACTOR_NAME_PREFIX,
    PROXY_TOKEN_KEY,
)
from bioengine.apps.builder import AppBuilder, _ARTIFACT_DOWNLOAD_TOKEN_KEY
from bioengine.apps.placement import describe_placement
from bioengine.apps.timeouts import APP_TEARDOWN_BUDGET_SECONDS
from bioengine.apps.unchanged import (
    TOKEN_RENEW_AFTER_FRACTION,
    secrets_of,
    token_renewal_is_due,
    what_changed,
    what_differs_in_the_secrets,
)
from bioengine.cluster.job_memory import ray_memory_of_job
from bioengine.cluster.ray_cluster import RayCluster
from bioengine.utils.registration_verdict import (
    RegistrationVerdict,
    verify_registration,
)
from bioengine.utils import (
    CLUSTER_STATE_TIMEOUT_S,
    check_permissions,
    create_application_from_files,
    create_context,
    create_logger,
    describe_deploy_arguments,
    ensure_applications_collection,
    get_static_site_url,
    is_secret_env_var,
    latest_committed_version,
    looks_like_secret,
    SECRET_MASK,
    stale_service_kind,
)


# Reads are safe to repeat even when the first attempt may already have run, so
# they are retried on either failure kind. This matters because the call that
# hung in the observed outage was a read — the write before it had already
# succeeded — so without this a stale handle still costs one failed deploy.
# Everything not listed (create, commit, edit, delete, publish, discard,
# put_file, vector and PR operations) re-raises instead.
_RETRY_SAFE_READS = frozenset(
    {"read", "list", "search", "get_file", "read_file", "list_files"}
)
# ...but reads are not side-effect-free: ``silent`` defaults to False and
# ``read`` increments a view count. Only these three accept the parameter, so
# only these three can be silenced, and only on the retry — the first attempt
# should still count as a real view.
_SILENCEABLE_READS = frozenset({"read", "list", "get_file"})


class _ReconnectingArtifactManager:
    """The artifact-manager proxy, re-resolved when its client id goes stale.

    Wrapping at the point of resolution rather than at each call site is
    deliberate: this object is handed to ``AppBuilder`` and to every
    ``artifact_utils`` helper, so none of them has to remember the retry rule.
    The one artifact-manager proxy this does not cover is the user-mode
    ``upload_app`` handle, which is resolved per call on a connection closed in
    the same ``finally`` and so cannot outlive the client it is pinned to.

    Two axes decide whether the call is repeated against the fresh proxy:

    * a call that provably never left the process is always safe to repeat;
    * a call that may already have executed is repeated only if it is a read,
      because replaying a ``create`` or ``commit`` would double-execute it.

    Anything else re-raises, so the caller sees one failure rather than an
    indefinite outage and the next call uses the refreshed handle.
    """

    def __init__(self, server: RemoteService, proxy: Any, logger: logging.Logger):
        self._server = server
        self._proxy = proxy
        self._logger = logger
        self._generation = 0
        self._lock = asyncio.Lock()
        self._resolved = asyncio.Event()
        self._resolved.set()

    async def _re_resolve(self, seen_generation: int) -> None:
        async with self._lock:
            # Concurrent callers all fail against the same dead proxy; only the
            # first needs to replace it.
            if self._generation != seen_generation:
                return
            self._resolved.clear()
            try:
                self._proxy = await self._server.get_service("public/artifact-manager")
                self._generation += 1
            finally:
                self._resolved.set()
            self._logger.info("Re-resolved the artifact manager service proxy.")

    def __getattr__(self, name: str):
        attribute = getattr(self._proxy, name)
        if not callable(attribute):
            return attribute

        async def call(*args, **kwargs):
            # Dispatching while a replacement is being fetched would spend a
            # full method timeout on the handle already known to be dead.
            await self._resolved.wait()
            seen_generation = self._generation
            try:
                return await getattr(self._proxy, name)(*args, **kwargs)
            except Exception as exc:
                kind = stale_service_kind(exc)
                if kind is None:
                    raise
                self._logger.warning(
                    f"Artifact manager call '{name}' failed against a stale "
                    f"service proxy: {exc}"
                )
                await self._re_resolve(seen_generation)
                if kind != "never_sent" and name not in _RETRY_SAFE_READS:
                    raise
                if (
                    kind == "maybe_sent"
                    and name in _SILENCEABLE_READS
                    and len(args) <= 1
                ):
                    # Beyond the artifact id, a positional may already be
                    # ``silent`` itself, and an explicit keyword wins over the
                    # view-count suppression.
                    kwargs.setdefault("silent", True)
                return await getattr(self._proxy, name)(*args, **kwargs)

        return call


def _is_serve_controller_gone(exc: BaseException) -> bool:
    """Whether a ``serve.*`` call failed because the Serve controller is gone.

    A Ray head restart wipes the Serve controller actor: ``serve.status``
    then reports "There is no Serve instance running on this Ray cluster",
    or — when a cached client handle outlives the controller — "doesn't have
    a handle for <actor>". Both mean the controller must be re-bootstrapped
    by a fresh ``serve.run`` rather than merely reconnected.

    A cached client whose controller is destroyed outright raises
    ``ActorDiedError`` instead, carrying none of those strings. It is matched
    on the actor it names rather than on the death text, and only for an
    actual death: ``ActorUnavailableError`` means a live controller that is
    briefly unreachable, which must not trigger a re-bootstrap.

    A worker that outlives a genuine head restart gets a bare ``Exception``
    naming only an actor id, which nothing here can identify. That one is
    decided by ``_serve_controller_is_missing`` at the call site.
    """
    msg = str(exc).lower()
    if isinstance(exc, ActorDiedError) and SERVE_CONTROLLER_NAME.lower() in msg:
        return True
    return (
        "no serve instance running" in msg
        or "there is no serve instance" in msg
        or "doesn't have a handle for" in msg
    )


def _serve_controller_is_missing() -> bool:
    """Whether the Serve controller actor is absent from the Ray cluster.

    ``serve.status`` is the only Serve API that passes
    ``raise_if_no_controller_running=False`` (``ray/serve/api.py``), so a lost
    controller makes it *return* an empty status rather than raise — and an
    empty status is also exactly what a healthy cluster with no applications
    returns. Asking Ray for the actor is what separates the two.

    It is also the only reliable answer for the raising case: a worker that
    survives a head restart gets a bare ``Exception`` reading "Failed to submit
    task to actor … Can't find actor …", which names no controller and belongs
    to no Serve-specific type, so nothing about the exception identifies it.

    Anything other than a clean "not found" reports the controller present, so
    an unrelated Ray failure can never trigger a recovery sweep.
    """
    if not ray.is_initialized():
        # ray.get_actor would auto-start a local Ray instance here. A
        # disconnected worker is check_connection's problem, not a lost
        # controller, and a monitoring probe must not bring a cluster up.
        return False
    try:
        ray.get_actor(SERVE_CONTROLLER_NAME, namespace=SERVE_NAMESPACE)
        return False
    except ValueError:
        return True
    except Exception:
        return False


def slurm_wait_note(jobs: Optional[Dict[str, Any]]) -> str:
    """What a deploying application may be waiting for on SLURM, in one or two sentences.

    About the worker and not about the application: SLURM does not know which application
    a job is for.

    Args:
        jobs: The last reading of ``SlurmWorkers.get_job_status``, None without SLURM.
    """
    if not jobs:
        return ""
    notes = []
    if jobs.get("error"):
        notes.append(f"The SLURM queue cannot be read: {jobs['error']}.")
    elif jobs["queued"]:
        waiting = ", ".join(
            f"{job['job_id']} {job['reason'] or job['state']}" for job in jobs["queued"]
        )
        notes.append(f"SLURM jobs of this worker that wait to start: {waiting}.")
    refusal = jobs.get("last_refusal")
    if refusal:
        at, again = (
            time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(refusal[key]))
            for key in ("time", "next_attempt")
        )
        due = refusal["next_attempt"] <= time.time()
        notes.append(
            f"SLURM did not accept a job with {refusal['num_gpus']} GPU(s) and "
            f"{refusal['num_cpus']} CPU(s) at {at}: {refusal['reason']}. "
            f"The next attempt is {'due now' if due else f'at {again} or later'}."
        )
    return " ".join(notes)


def _token_note(application_info: Dict[str, Any]) -> str:
    """What to say of an application whose tokens end before long, else nothing."""
    if application_info.get("proxy_actor_is_gone"):
        return (
            f"The Ray actor '{application_info['proxy_actor_name']}', which holds the "
            "tokens for its replicas, is gone. The application works on, but a new "
            "replica cannot start, and once its token has ended the application cannot "
            "connect to Hypha again. Deploy it again."
        )
    dates = application_info.get("token_dates")
    if not dates or not token_renewal_is_due(dates):
        return ""
    ends = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(dates[1]))
    return (
        f"The Hypha token that the application was deployed with ends at {ends}. Deploy it "
        "again before that. For an application that is pinned at the worker's start, "
        "a restart of the worker is enough."
    )


# Set while a worker deploys a pin of its start, which nobody has asked for just now: to
# "caller" if the pin has a Hypha token of its own, to "worker" if the worker has made one.
# Another call has a context of its own.
_PIN_OF_THE_START: ContextVar[Optional[str]] = ContextVar("pin", default=None)


async def _read_proxy_actor(ray_cluster, reference):
    """Await an answer of the proxy actor, with a limit if this worker started the Ray.

    An external cluster has none on purpose, see ``LOCAL_RAY_CALL_TIMEOUT_S``.
    """
    if getattr(ray_cluster, "mode", None) not in ("single-machine", "slurm"):
        return await reference
    try:
        # Not ``wait_for``: on Python 3.11 it can drop a cancel, see the monitoring loop.
        async with asyncio.timeout(CLUSTER_STATE_TIMEOUT_S):
            return await reference
    except TimeoutError as exc:
        raise RuntimeError(
            f"The Ray proxy actor did not answer within {CLUSTER_STATE_TIMEOUT_S:.0f}s."
        ) from exc


async def _controller_is_missing_off_loop() -> bool:
    """``_serve_controller_is_missing`` without blocking the event loop.

    The predicate is a blocking Ray RPC. Called inline from the async monitor it
    froze the whole worker process for the ~27 s a ``ray://`` actor lookup takes
    against an unreachable head, which stops the heartbeat as well as the
    monitoring.

    The timeout bounds the tick, not the lookup: abandoning the await leaves the
    thread running until Ray returns. Timing out therefore has to answer, and it
    answers "present" — the same answer the predicate gives for anything that is
    not a clean not-found. A head too unreachable to look up is also too
    unreachable for the ``serve.run`` a recovery sweep would need.
    """
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(_serve_controller_is_missing),
            timeout=_CONTROLLER_LOOKUP_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return False


def _belongs_to_worker_workspace(
    application_id: str,
    app_data: Dict[str, Any],
    current_workspace: str,
    logger: logging.Logger,
) -> bool:
    """Whether a Ray Serve app belongs to this worker's Hypha workspace.

    Called during ``AppsManager.recover_deployed_applications`` to filter
    cluster-wide ``serve.status()`` results down to apps the current worker
    is allowed to manage. Multiple bioengine workers from different Hypha
    workspaces can share a Ray cluster; each one should only adopt apps it
    deployed itself.

    Logs (and returns False) for two skip cases:

    * The ``app_data`` blob has no ``worker_workspace`` marker — the app
      was deployed by a worker predating this filter. Logged as a warning
      because the user almost certainly wants to redeploy it.
    * The marker is present and points at a different workspace — the app
      belongs to a sibling worker. Logged at DEBUG since this is the
      expected steady-state when multiple workers share a Ray cluster.
    """
    recovered_workspace = app_data.get("worker_workspace")
    if recovered_workspace is None:
        logger.warning(
            f"Refusing to recover application '{application_id}': app_data "
            "has no worker_workspace marker. Either the app was deployed by "
            "a worker predating the cross-workspace filter, or it belongs to "
            "a sibling worker. Redeploy it explicitly to stamp it with the "
            "current worker's workspace."
        )
        return False
    if recovered_workspace != current_workspace:
        logger.debug(
            f"Skipping application '{application_id}' during recovery: "
            f"belongs to workspace {recovered_workspace!r}, this worker "
            f"serves {current_workspace!r}."
        )
        return False
    return True


def _token_expires_in_seconds(
    issued_at: Optional[float], ttl_seconds: Optional[float]
) -> Optional[float]:
    """Seconds until the proxy token lapses; negative once it has.

    None when either input is missing — an app deployed before these were
    recorded has no issue time, and guessing one would turn "unknown" into a
    confident wrong answer about whether it is about to 401.
    """
    if issued_at is None or ttl_seconds is None:
        return None
    try:
        return float(ttl_seconds) - (time.time() - float(issued_at))
    except (TypeError, ValueError):
        return None


def _entry_deployment_name(entry_id: Optional[str]) -> Optional[str]:
    """Ray Serve deployment name of an app's entry class.

    Serve names the deployment after the entry class, so ``deployment:NucleiSeg``
    runs as deployment ``NucleiSeg``. Derived from the id rather than the built
    app's spec because a recovered app has no spec — it only carries the entry
    id in its ``app_data``.
    """
    if not entry_id or ":" not in entry_id:
        return None
    return entry_id.split(":", 1)[1].split(".")[-1] or None


# Ray-task helpers for the app cache API live in a stdlib-only sibling
# module: the Ray Client server unpickles ``ray.remote(fn)`` references by
# re-importing the function's module, and the manager namespace pulls in
# haikunator / hypha_rpc / ray.serve which the Ray Client server's base
# venv doesn't have. Keeping the helpers in their own module sidesteps that.
from bioengine.apps._cache_fs_tasks import (
    clear_dir_on_node as _clear_dir_on_node,
    fs_probe_delete as _fs_probe_delete,
    fs_probe_read as _fs_probe_read,
    fs_probe_write as _fs_probe_write,
    list_dirs_on_node as _list_dirs_on_node,
)

# Per-app exponential backoff schedule for auto-redeploy. Initial=10 s matches
# one default monitor tick (so a single transient unhealthy observation still
# fires immediately); cap=600 s (10 min) bounds the storm if the app is
# persistently broken (bad artifact, missing GPU, downstream Hypha outage).
# Schedule: 10, 20, 40, 80, 160, 320, 600, 600 … s.
_REDEPLOY_BACKOFF_INITIAL_SECONDS = 10.0
_REDEPLOY_BACKOFF_MAX_SECONDS = 600.0

# How many consecutive failed redeploys an app gets before the worker stops
# trying. The backoff above caps the RATE; it never capped the COUNT, so an app
# that can never come back — a deleted artifact, a GPU that is gone, a manifest
# the current worker refuses — was redeployed at the 10-minute floor for as long
# as the worker lived. Each attempt is a real ``serve.run``: it builds a
# runtime_env, schedules replicas, and on a GPU app holds the reservation while
# it fails, so "bounded rate, unbounded count" still burns the cluster
# indefinitely and buries every other line in the log an operator reads.
#
# 10 attempts with the schedule above is 2430 s — 40 minutes — of trying before
# the monitor gives up: the 9 waits between the 10 fires are
# 10+20+40+80+160+320+600+600+600. ``_retry_startup_applications`` sleeps BEFORE
# each attempt rather than between them, so its 10 attempts span 3030 s, 50
# minutes. Both comfortably outlast a Hypha restart, a node drain or an image
# pull, and are past the point where the difference between "recovering" and
# "never coming back" has stopped being interesting.
#
# Those two figures are computed by ``test_the_cap_is_finite_...`` rather than
# trusted: an earlier version of this comment said "~85 minutes", which is about
# double the real number and was arrived at by not adding the terms up.
#
# Giving up is NOT silent: it logs once at error level and is
# reported as ``auto_redeploy_exhausted_at`` on the app's status, because an app
# that quietly stops being retried is the same invisible failure as an app that
# was never retried at all.
_REDEPLOY_MAX_ATTEMPTS = 10

# How long Ray Serve is left to repair an UNHEALTHY application by itself before
# the monitor redeploys it. Serve reports the whole application as UNHEALTHY while
# it replaces a single replica, and it goes on replacing without a limit. A
# redeploy replaces EVERY replica, healthy ones and the entry included, and ends
# the work running on them. Measured with three replicas and one failing its
# health check: Serve alone replaced that one, and the application was RUNNING
# after 49 s with the other jobs intact; with a redeploy on top it took 69 s and
# every job was lost.
#
# So the monitor steps in only for an application that is really down, i.e. one
# with a deployment that has no running replica, and only once Serve has tried to
# start each of its replicas this many times, or has not brought one up in this
# time. The time is generous because a replacement may load a model for minutes,
# and a redeploy would begin that again.
_SERVE_REPAIR_MAX_FAILED_STARTS = 3
_SERVE_REPAIR_MAX_SECONDS = 600.0
# How long ONE replica has to serve before its deployment counts as repaired. Serve
# stops a replica after three failed health checks, by default about 30 s after it
# broke, so a replacement with the same fault is gone well within this time. It has
# to be the same replica: the monitor looks only every few seconds, and a row of
# replicas that each break after 30 s can be running at every look.
_SERVE_REPAIR_LASTING_SECONDS = 120.0

# Whether an app's proxy is registered is asked of HYPHA, from the worker's own
# connection, not taken from the proxy's self-report. The self-report is what the
# proxy last WROTE, and it stays True through exactly the failures that matter: a
# registration Hypha dropped while the proxy's socket stayed open, or a proxy whose
# own reachability probe keeps timing out (its do-nothing branch). An app then read
# RUNNING with service_registered True while every call to it failed with "Service
# not found".
#
# The bound on one check. A healthy server answers get_service_info in ~0.0 s, so
# this is a ceiling for a slow server, never a latency allowance.
_REGISTRATION_CHECK_TIMEOUT_S = 5.0
# How old a check a status read may reuse. A dashboard polls get_app_status every
# few seconds for every app; without this each poll is one Hypha round trip per
# app. 30 s is half the proxy's own probe interval, so the worker's view is never
# staler than the proxy's.
_REGISTRATION_CHECK_MAX_AGE_S = 30.0
# How often the monitor re-checks every running app, whether or not anybody is
# reading its status. Detection must not depend on a dashboard being open.
_REGISTRATION_CHECK_INTERVAL_S = 60.0
# When the worker asks the proxy to rebuild its Hypha client. The proxy repairs a
# lost registration itself as soon as ITS probe sees it (every 60 s, then in-place
# re-asserts 30 s apart), so the worker steps in only once Hypha has answered
# "not found" this many times in a row AND for at least this long -- past the
# point where the proxy's own repair should have landed. Only a definitive ABSENT
# counts: a check that timed out says nothing about the registration.
_REGISTRATION_NUDGE_AFTER_ABSENT = 3
_REGISTRATION_NUDGE_MIN_ABSENT_S = 150.0
# At most one rebuild request per app per this long, so an app whose proxy cannot
# re-register (Hypha refusing it, a dead replica) is not asked every tick.
_REGISTRATION_NUDGE_COOLDOWN_S = 600.0

# What Ray Serve says when the proxy's code predates request_reregistration.
_PROXY_LACKS_REREGISTRATION = (
    "Tried to call a method 'request_reregistration' that does not exist"
)


def _last_line(text: str, limit: int = 300) -> str:
    """The last non-empty line of an error's text, cut to ``limit`` chars."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    line = lines[-1] if lines else ""
    return line if len(line) <= limit else line[: limit - 3] + "..."


# Grace and backoff for the artifact-manager resolution done at BOOT, which is
# the only caller that opts into this wait. Every *later* call on a resolved
# proxy is covered by _ReconnectingArtifactManager, which re-resolves on demand;
# the boot one had nothing, so a worker starting while Hypha was not serving
# ``public:artifact-manager`` raised out of startup and died, and the container
# then crash-looped. A worker already running rode the same outage out untouched.
#
# ⚠ This is NOT a property of ``complete_initialization``, which resolves the
# proxy: that method runs on EVERY reconnect, including the running worker's
# registration repair in ``_check_service_registration``, whose whole monitoring
# pass is budgeted at RECONNECT_BUDGET_S. Waiting this long there stalls every
# later step of the tick, lets the heartbeat go stale so the host census ages the
# worker out, and pushes ``unreachable_for`` past the condemn threshold on the
# first repair attempt — making the absorb-silently branch unreachable. Hence the
# grace is a per-call argument defaulting to 0, and only the boot call site
# passes it. Measured before that split: a repair whose resolution never
# succeeded took 304 s inside a 15 s budget.
#
# Measured 2026-11-19 on a production Kubernetes deployment, both halves inside
# one hour: the pod that was already up re-registered unaided once the service
# returned, while
# a pod started during the window reached CrashLoopBackOff with restartCount 5
# on ``KeyError: 'Service not found: public/*:artifact-manager@*'``. So a routine
# rollout landing in a platform blip was terminal while doing nothing survived it.
#
# The grace deliberately equals the worker's registration grace, so "how long a
# Hypha gap may last before we stop waiting" is one number in this codebase
# rather than two that can drift apart.
#
# This bounds the wait; it does not remove the failure. Past the grace the last
# error is re-raised, because a worker that waits forever for a service that is
# never coming back is a worse outcome than one that exits and says why.
_ARTIFACT_MANAGER_RESOLVE_GRACE_S = 300.0
_ARTIFACT_MANAGER_RESOLVE_BACKOFF_INITIAL_S = 2.0
_ARTIFACT_MANAGER_RESOLVE_BACKOFF_MAX_S = 30.0

# Consecutive monitor ticks an app may be missing from the Serve status report
# before absence is acted on as a failure. Absence is not a verdict — the report
# can be momentarily incomplete — but it must still converge: never redeploying
# a genuinely dead app is its own outage. Three ticks ≈ 30 s at the default
# monitor interval.
_MISSING_FROM_STATUS_TOLERANCE = 3

# Minimum gap between in-place Serve-controller-loss recovery sweeps: long
# enough for a redeploy's serve.run to bootstrap the controller before we'd
# consider re-firing.
_CONTROLLER_RECOVERY_COOLDOWN_SECONDS = 25.0

# An orphan does not clear itself, so the monitor would report the same one on every tick.
# At the default 10s interval that is six identical error lines a minute, which is how a real
# signal becomes noise an operator filters. Long enough to stay visible, rare enough to read.
_ORPHAN_REPORT_COOLDOWN_SECONDS = 300.0

# How often to look for applications in Ray that nobody looks after.
_LATE_ADOPTION_INTERVAL_SECONDS = 60.0

# Whether ``delete_app_version`` may delete anything. Off, because deleting any version
# of a Hypha artifact, even the newest, can damage a released one: the deleted version's
# files stay behind, the next upload finds and removes them, and Hypha then also removes
# files of the same name from the version before it (amun-ai/hypha#1072).
# Switch it on only when the Hypha server runs the fix for that issue AND a delete
# followed by an upload was checked there on a throwaway artifact: every other version
# keeps its files, and the new version holds exactly what was uploaded.
_VERSION_DELETES_ARE_SAFE = False

# How long absence must HOLD after a delete before the application counts as gone. ray.cancel
# requests cancellation and does not prove the task is dead, and the measured re-creation landed
# 4s after the delete reported success, so one sample straight afterwards answers for a build
# that has not reached serve.run yet. 5 polls x 3s spans 12s of continuous absence, comfortably
# past that, and only an undeploy pays it.
_POST_DELETE_CONFIRM_POLLS = 5
_POST_DELETE_CONFIRM_INTERVAL_SECONDS = 3.0

# How long one monitor tick waits for the controller actor lookup. Measured
# 0.10-0.12 s against a live head and 27.4 s against an unreachable one, so
# this is ~100x the healthy case and still far inside the worker's 120 s
# heartbeat budget.
_CONTROLLER_LOOKUP_TIMEOUT_SECONDS = 10.0

# How long ONE application's status gather may take before ``get_app_status``
# gives up on it and reports the other applications anyway.
#
# WHY 30 AND NOT A TIGHTER NUMBER. Measured PER APPLICATION rather than per
# call -- the reads run concurrently, so a whole-call figure divided by the
# application count is not a per-application latency. 57 samples across 19
# applications on two live sites, each application timed individually three
# times: min 0.40 s, median 0.65 s, p95 1.06 s, max 1.19 s. So 30 s is about
# twenty-five times the slowest healthy observation, fires on nothing that was
# measured, and leaves a 16-application call answering in the ~2 s it already
# does.
#
# NOT MEASURED, and the reason the margin is this wide rather than the ~12 s
# that 10x would give: every one of those 57 applications was already warm, at
# the default log tail, and both sites were quiet. A cold application, one whose
# replicas are still being created, a site under load, and a large
# `logs_tail=-1` read are all absent from the sample. The figures above are
# therefore a FLOOR on healthy latency and not a ceiling on legitimate latency,
# so this bound is set from what has NOT been measured as much as from what has.
# A bound chosen near the p95 would fire on healthy applications and turn a
# working call into a degraded one -- a worse failure than the one this fixes,
# because it would look as though the applications were broken.
#
# The cost is that one wedged application delays the reply by up to this long.
# That is the right way round: without it, that application hangs the call for
# ever AND takes every other application's status with it.
#
_PER_APP_STATUS_TIMEOUT_SECONDS = 30.0

# The bound on the two CLUSTER-WIDE reads `get_app_status` makes BEFORE it fans
# out per application: `get_serve_instance_details` and `get_all_death_causes`.
#
# These sit outside the per-application bound above by construction -- they are
# one call for the whole reply, not one per application -- so until this existed
# they were unbounded, and a single slow one hung the whole status read with no
# deadline at all.
#
# Deliberately the SAME value as the per-application bound. They are reads of
# the same actor over the same transport, so there is no basis for a different
# number, and a second distinct timeout would be one more thing to keep in step
# for no gain. The worst case for a whole `get_app_status` is therefore this
# bound plus the per-application bound, not a multiple of either.
_PRE_FAN_OUT_STATUS_TIMEOUT_SECONDS = 30.0

# The status value a per-application read reports when it could not be read.
#
# ⚠ THIS STRING IS PART OF AN AGREED CONTRACT WITH THE WEB DASHBOARD AND MUST
# NOT BE RENAMED. The dashboard renders an unrecognised status verbatim in the
# deployment chip, so until it ships a label for this value a reader sees this
# token on screen. It was chosen over reusing ``NOT_RUNNING`` plus a flag
# because every dashboard consumer reads the status and not the flag, so the
# flag variant would render a healthy application as stopped.
#
# It is safe to add because nothing validates the value against a known set and
# every switch on it has a neutral default arm; and because everything that
# gates on health gates on the POSITIVE value (``status == "RUNNING"``), an
# unreadable status closes doors rather than opening them.
APP_STATUS_UNAVAILABLE = "STATUS_UNAVAILABLE"

# Mint a proxy's replacement Hypha token once this much of its life has passed.
# A deploy is the only thing that used to mint one, so an app the worker
# *adopted* rather than deployed kept the original and died at its end with
# HTTP 401 — reported as UNHEALTHY, which points at the app rather than at the
# credential. For the life of these tokens see ``RENEWED_TOKEN_LIFE_S``.
_TOKEN_RENEW_AFTER_FRACTION = TOKEN_RENEW_AFTER_FRACTION


# What ``get_app_status`` tells a caller who is neither a worker admin nor named
# on the application's own roster.
#
# The worker service is registered public, and status is the only way an app
# author watches a deployment come up or a user checks whether an app is
# answering, so the health half stays anonymous. Held back is everything that
# says *who* may use the application, *what the deployer configured it with*,
# and *what its replicas printed* — the first names third parties who never
# interacted with this worker, the second is free-form text somebody typed at
# deploy time, and the third is unfiltered process output.
#
# An allowlist rather than a denylist, for the same reason the dataset catalog
# uses one: a field added to the status payload later must not become public by
# nobody having thought about it. Adding a name here is the decision to publish
# it.
PUBLIC_APP_STATUS_FIELDS = (
    "display_name",
    "description",
    "artifact_id",
    "version",
    "running_version",
    "version_verified",
    "code_verified",
    "published_files_changed",
    "pinned_version",
    "recovered_app",
    "status",
    "message",
    "deployments",
    "gpu_enabled",
    "application_resources",
    "resource_shortfall",
    "available_methods",
    "max_ongoing_requests",
    "scaling",
    "static_site_url",
    "service_ids",
    "service_registered",
    # Generated by the worker from Hypha's answer: a verdict word, a timestamp and
    # a count. The server's error text is deliberately NOT in it (it goes to the
    # worker log), so publishing it discloses nothing a caller cannot already
    # learn by calling the service id above.
    "service_registration_check",
    # `self_registration` is deliberately NOT here. This tuple is what an
    # ANONYMOUS caller receives, and its own rule is that adding a name is the
    # decision to publish it. The record carries a `note` built from a server
    # error string, which is the "what its replicas printed" category this list
    # holds back — unfiltered text from elsewhere, not a field somebody vetted.
    # Authorized callers get it in the full status; nobody needs it anonymously.
    "start_time",
    "last_updated_at",
    "auto_redeploy",
    "deployed_by_worker_client_id",
    "handed_over_to",
    "proxy_service_token_issued_at",
    "proxy_service_token_ttl_seconds",
    # Published deliberately, and it discloses nothing the two fields above it
    # do not: it is their difference. Named here so a watcher can read "about
    # to fail registration" instead of recomputing it from a timestamp.
    "proxy_service_token_expires_in_seconds",
)

# Same, one level down. ``logs`` is verbatim replica stdout/stderr: its content
# is whatever the application decided to print, so it cannot be projected, only
# withheld. Everything else here is generated by the worker from the Serve
# controller's own report.
PUBLIC_DEPLOYMENT_FIELDS = (
    "status",
    "message",
    "replica_states",
    "replicas",
    # The per-replica cap the app's own source declares, and the top-level
    # ``max_ongoing_requests`` it is so easily confused with is already public.
    "max_ongoing_requests",
)


def _status_unavailable(application_id: str, reason: str) -> Dict[str, Any]:
    """The entry ``get_app_status`` returns for an application it could not read.

    Deliberately the SAME two-key shape two existing paths already return --
    ``{"status": ..., "message": ...}`` for DEPLOYING and NOT_RUNNING -- rather
    than a new structure, so every consumer already copes with an entry that
    carries no ``deployments`` key. Both keys are in
    ``PUBLIC_APP_STATUS_FIELDS``, so the entry survives ``public_app_status``
    intact for a caller outside the application's roster; an entry whose fields
    were filtered away would be worse than useless.

    The three alternatives, and why not:

    * a PARTIAL ``deployments`` map with some entries missing -- a consumer
      iterating it cannot tell "this deployment has no replicas" from "we never
      found out", which is the same ambiguity one level down;
    * OMITTING the application -- indistinguishable from it not being tracked,
      so a caller concludes it was stopped;
    * RAISING -- that is today's behaviour and the defect: one unresponsive
      application loses every other application's status too.

    ``message`` carries the reason because the two-key shape has nowhere else to
    say why, and a card that can only say "unavailable" is the same dead end the
    bound was meant to fix. It carries the BOUND only when the bound is what
    fired: a read that timed out names the per-application limit, while a read
    that raised names the exception type and its message and no limit at all,
    because no limit was reached. Do not promise callers a bound in every
    message -- an earlier revision of this docstring and of
    ``get_app_status``'s own did, and it was wrong for the raising path.

    ⚠ TWO SENTENCES THIS MESSAGE USED TO CARRY WERE REMOVED BECAUSE THEY WERE
    NOT TRUE, both found in review.

    * "The other applications in this reply are unaffected" was false exactly
      when it mattered most: a stall inside the shared proxy actor serialised
      every application's read behind it, so the realistic stall made EVERY
      entry unavailable -- and each one would then have printed that the others
      were fine. The actor now widens its reads (see ``bounded_status``), so
      that particular cause is gone; the sentence stays out regardless, because
      it is still false whenever the worker or the cluster is the problem, and
      vacuous in a single-application reply where there are no others. A
      per-entry message is the wrong place to make a claim about other
      entries.
    * "Re-read this application on its own to see the error directly" is false
      because a single-application call goes through this same bounded path and
      returns this same entry again. The underlying exception reaches the
      WORKER LOG, with a traceback, which is where the message now points.
    """
    return {
        "status": APP_STATUS_UNAVAILABLE,
        "message": (
            f"Status for '{application_id}' could not be read: {reason}. This "
            f"says nothing about whether the application is healthy -- only "
            f"that this worker could not determine it. The worker log carries "
            f"the underlying cause, with a traceback where there was one."
        ),
    }


def public_app_status(status: Dict[str, Any]) -> Dict[str, Any]:
    """An application's status as a caller outside its roster may see it."""
    public = {
        field: status[field] for field in PUBLIC_APP_STATUS_FIELDS if field in status
    }
    if "deployments" in public:
        public["deployments"] = {
            name: {
                field: deployment[field]
                for field in PUBLIC_DEPLOYMENT_FIELDS
                if field in deployment
            }
            for name, deployment in public["deployments"].items()
        }
    return public


def _require_deployment_map(value: Any, parameter: str) -> Dict[str, Any]:
    """Return a public deployment-keyed map, refusing anything that is not one.

    Replaces the ``value or {}`` idiom these parameters used to normalise with.
    ``or {}`` only rescues the FALSY wrong types: a truthy non-dict passes
    straight through and dies on the next ``.get()``/``.items()`` with an
    AttributeError naming neither the parameter nor the value (#0406). The
    ``@schema_method`` annotations document the shape but do not enforce it, so
    this is the only check between an RPC caller and that crash.
    """
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(
            f"{parameter} must be a dict keyed by deployment name, or None; "
            f"got {type(value).__name__}."
        )
    return value


def _validate_scaling_map(
    scaling: Optional[Dict[str, Any]],
    user_deployment_names: Tuple[str, ...],
    application_id: str,
) -> None:
    """Reject a ``scaling`` map before it reaches Ray Serve.

    A pure helper so the boundary is testable without a cluster: once a bad value
    is inside ``serve.run`` the caller gets Ray's own error from a replica build
    rather than one naming the ``scaling`` entry they got wrong, which is the
    whole reason this validation exists.
    """
    for dep_name, dep_scaling in _require_deployment_map(scaling, "scaling").items():
        if dep_name not in user_deployment_names:
            raise ValueError(
                f"scaling key '{dep_name}' is not a user deployment in "
                f"app '{application_id}'. Valid deployments: "
                f"{user_deployment_names}."
            )
        if not isinstance(dep_scaling, dict):
            raise ValueError(
                f"scaling entry for '{dep_name}' must be a dict; got "
                f"{type(dep_scaling).__name__}."
            )
        nr = dep_scaling.get("num_replicas")
        asc = dep_scaling.get("autoscaling_config")
        if nr is None and not asc:
            raise ValueError(
                f"scaling entry for '{dep_name}' must set exactly one "
                f"of num_replicas or autoscaling_config; got neither."
            )
        if nr is not None and asc:
            raise ValueError(
                f"scaling entry for '{dep_name}' must set exactly one "
                f"of num_replicas or autoscaling_config; got both."
            )
        # Ray's bound is >= 1, not >= 0: serve.deployment raises
        # "num_replicas is expected to larger than 0" (measured on ray 2.55.1).
        # 0 used to clear this check and fail inside the deploy instead.
        if nr is not None and nr < 1:
            raise ValueError(
                f"scaling entry for '{dep_name}' has num_replicas="
                f"{nr}; must be >= 1."
            )
        if isinstance(asc, dict):
            # AutoscalingConfig drops unknown keys instead of raising, so a
            # renamed field reaches Serve and is lost with no warning, and the
            # deployment silently runs on Serve's defaults. Non-dicts are left
            # to Serve, as before: set() on one either raises TypeError or
            # yields characters as key names.
            valid_keys = set(AutoscalingConfig.model_fields)
            unknown_keys = sorted(set(asc) - valid_keys)
            if unknown_keys:
                raise ValueError(
                    f"scaling entry for '{dep_name}' has unknown "
                    f"autoscaling_config key(s) {unknown_keys}; Ray "
                    f"Serve would drop them silently. Valid keys: "
                    f"{sorted(valid_keys)}."
                )


_DEPLOYMENT_LOG_KEYS = ("logs_tail", "n_previous_replica")


def _validate_log_count(key: str, value: object, where: str) -> None:
    """Refuse a log line / replica count that no code path can honour.

    ``-1``, ``0`` and any positive integer all mean something. Everything
    below ``-1`` means nothing, and this is where it stops.

    ⚠ A VALUE BELOW -1 IS NOT A BIGGER TAIL -- IT IS AN HTTP 500.

    Measured against ray 2.55.1 (worker image 0.16.163), on a real local
    cluster, an actor printing 200 lines to each stream, calling
    ``ray.util.state.get_log`` exactly as ``proxy_actor._read_log_stream``
    does. ``tail=-2``, ``-5`` and ``-10`` each returned zero chunks and
    raised ``RayStateApiException: 500 Internal Server Error / Server got
    itself in trouble``, on stdout AND stderr, while the controls in the
    same run were all correct: ``1`` -> 1 line, ``30`` -> 30 lines,
    ``-1`` and ``1000`` -> the whole 202-line file.

    The chain, each link read in the shipped source:

    1. ``log_agent.StreamLog`` opens with
       ``lines = request.lines if request.lines else 1000``, so -5 is
       TRUTHY and survives; only 0 is replaced.
    2. ``-5 != -1``, so it reaches
       ``find_start_offset_last_n_lines_from_offset(n=-5)``, whose
       ``while lines_more >= 0`` loop never runs. Called directly, that
       helper returns ``start_offset == end_offset`` -- 0 bytes -- for
       every ``n <= 0``, on a newline-terminated file and on one without.
    3. ``_stream_log_in_chunk`` then reads ``b""`` first time and yields
       no reply at all.
    4. ``state_head.get_logs`` only starts the aiohttp response when a
       first chunk arrives, so its ``await response.write_eof()`` raises
       ``AssertionError: Response has not been started`` -- read verbatim
       out of ``dashboard_StateHead.log`` -- which aiohttp serves as 500.

    So the old "no lower bound" comment here was half right and half
    wrong. It was right that ``-1`` is a real feature a ``>= 0`` check
    would have broken. It was wrong to conclude from that that anything
    below -1 is also somebody's feature: what a caller got for ``-5`` was
    one ``Error retrieving stdout logs: 500 Internal Server Error`` line
    in each stream, with nothing in the reply, the worker log or the CLI
    saying their own argument was the problem.

    Documenting it instead of refusing it was the alternative, and it is
    worse: the behaviour is an assertion firing inside Ray's dashboard,
    not an interface Ray offers, so it is not a thing to promise and it
    can change in a patch release. Refusing is also what lets a test
    assert on a message this repo controls rather than on a 500 string
    that belongs to someone else.

    ``where`` names the surface for the message -- the top-level argument
    or a particular ``deployment_logs`` entry -- so one validator serves
    both and they cannot drift apart.
    """
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{where} has {key}={value!r}; must be an int.")
    if value < -1:
        raise ValueError(
            f"{where} has {key}={value}, which is not a value the worker can "
            f"honour: it reaches Ray's log agent as a line count below -1, "
            f"which returns no bytes and then fails the HTTP response with a "
            f"500. Use -1 "
            + (
                "for the whole stream"
                if key == "logs_tail"
                else "for every dead replica"
            )
            + f", 0 for none, or a positive count."
        )


def _validate_log_counts(logs_tail: object, n_previous_replica: object) -> None:
    """Reject the TOP-LEVEL log counts of ``get_app_status``.

    Separate from ``_validate_deployment_logs_map`` because the two arrive
    separately: a caller can pass a bad ``logs_tail`` and no
    ``deployment_logs`` at all. Both funnel into ``_validate_log_count``,
    so the rule is stated once.

    This is the only gate. ``bioengine apps status`` and ``bioengine apps
    logs`` both reach the worker through ``get_app_status``, so neither CLI
    command re-checks the bound locally -- a second copy of the rule in the
    CLI would be a second thing to keep in step, and it would still not
    cover an RPC caller. The cost is that the refusal arrives as a remote
    error rather than a local one; the CLI already prints it, prefixed with
    the command that failed.
    """
    _validate_log_count("logs_tail", logs_tail, "get_app_status")
    _validate_log_count("n_previous_replica", n_previous_replica, "get_app_status")


def _validate_deployment_logs_map(
    deployment_logs: Optional[Dict[str, Dict[str, int]]],
) -> None:
    """Reject a ``deployment_logs`` map before it reaches the proxy actor.

    A pure helper so the boundary is testable without a cluster, like
    ``_validate_scaling_map``. Unknown keys are refused rather than ignored for
    the same reason unknown ``autoscaling_config`` keys are: ``override.get()``
    drops them in silence, so ``{"logs_tails": 200}`` returns the default 30
    lines and reads as the override having been applied.
    """
    for dep_name, override in _require_deployment_map(
        deployment_logs, "deployment_logs"
    ).items():
        if not isinstance(override, dict):
            raise ValueError(
                f"deployment_logs entry for '{dep_name}' must be a dict; got "
                f"{type(override).__name__}."
            )
        unknown_keys = sorted(set(override) - set(_DEPLOYMENT_LOG_KEYS))
        if unknown_keys:
            raise ValueError(
                f"deployment_logs entry for '{dep_name}' has unknown key(s) "
                f"{unknown_keys}; they would be ignored in silence. Valid "
                f"keys: {list(_DEPLOYMENT_LOG_KEYS)}."
            )
        for key, value in override.items():
            # -1 is a real feature on both keys -- "the entire log" for tail,
            # "all dead replicas" for n_previous_replica -- so the bound is
            # >= -1 and not >= 0. Why it is a bound at all rather than no
            # bound: see _validate_log_count.
            _validate_log_count(key, value, f"deployment_logs entry for '{dep_name}'")


class AppsManager:
    """
    Manages Ray Serve deployments using Hypha artifact manager integration.

    This class provides comprehensive management of application deployments by integrating
    with the Hypha artifact manager to deploy containerized applications as Ray Serve
    deployments. It handles the complete lifecycle from artifact creation through
    deployment management to cleanup, with robust error handling and permission control.

    The AppsManager orchestrates:
    - Artifact creation and management through Hypha
    - Ray Serve deployment lifecycle management with proper task tracking
    - Dynamic service registration and exposure
    - Resource allocation and monitoring
    - Permission-based access control
    - Graceful deployment and undeployment operations with automatic cleanup

    Key Features:
    - Artifact-based deployment system with versioning support
    - Dynamic Hypha service registration for deployed applications
    - Multi-mode deployment configurations
    - Resource-aware deployment with CPU/GPU allocation
    - Permission-based access control for deployments
    - Comprehensive error handling and logging with proper state management
    - Startup deployment automation
    - Real-time deployment status monitoring
    - Robust deployment task tracking and cleanup

    Deployment State Management:
    The class maintains deployment state in `_deployed_applications` dictionary where each
    entry contains deployment metadata, resource allocation, and an active asyncio task
    reference. Proper cleanup ensures no resource leaks or orphaned deployments.

    Attributes:
        ray_cluster (RayCluster): Ray cluster manager instance
        admin_users (List[str]): List of user emails with admin permissions
        apps_workdir (Path): Working directory for deployment artifacts
        server: Hypha server connection
        artifact_manager: Hypha artifact manager service proxy
        app_builder (AppBuilder): Application builder instance
        startup_applications (List[dict]): Deployments to start automatically
        logger: Logger instance for deployment operations
        _deployed_applications (Dict): Internal tracking of active deployments with task references
        _deployment_lock (asyncio.Lock): Ensures single deployment operation at a time

    Parameter Conventions (API):
        - application_kwargs: Dictionary of keyword arguments for each deployment class
        - application_env_vars: Dictionary of environment variables for each deployment class
        - hypha_token: Hypha authentication token for application deployments (set as env var 'HYPHA_TOKEN')
            Used for authenticating to BioEngine datasets and Hypha APIs as the logged-in user.
    """

    # None where no other worker can meet this one.
    app_claims: Optional[AppClaims] = None

    # Applications in Ray that belong to another workspace, or that this version cannot adopt.
    _not_adoptable: FrozenSet[str] = frozenset()
    # Applications stopped through this worker, and not deployed through it since.
    _stopped_here: FrozenSet[str] = frozenset()
    _next_late_adoption: float = 0.0

    def __init__(
        self,
        ray_cluster: RayCluster,
        server_url: str,
        apps_workdir: Union[str, Path] = f"{os.environ['HOME']}/.bioengine/apps",
        startup_applications: Optional[List[dict]] = None,
        # Logger
        log_file: Optional[Union[str, Path]] = None,
        debug: bool = False,
    ):
        """
        Initialize the AppsManager with configuration for managing BioEngine application deployments.

        Sets up the deployment manager to handle BioEngine applications using Ray Serve and
        Hypha artifact manager integration. Configures directory paths based on the Ray
        cluster mode and initializes all necessary components.

        Directory Configuration by Mode:
        - SLURM mode: Uses fixed paths (/home/<user>/.bioengine/apps) for container compatibility
        - Single-machine mode: Uses provided paths, converted to absolute paths
        - External-cluster mode: Uses provided paths directly

        Args:
            ray_cluster: Ray cluster manager instance for compute resource management
            apps_workdir: Working directory for application artifacts and build files
            startup_applications: List of application configurations to deploy automatically
                                 when the manager initializes
            log_file: Optional path to log file for deployment operations
            debug: Enable detailed debug logging for troubleshooting

        Raises:
            ValueError: If the Ray cluster mode is not supported
            Exception: If component initialization fails

        Note:
            Admin users are set later during the initialize() call, not during construction.
        """
        # Set up logging
        self.logger = create_logger(
            name="AppsManager",
            level=logging.DEBUG if debug else logging.INFO,
            log_file=log_file,
        )

        # Initialize components
        self.ray_cluster = ray_cluster

        self.app_builder = AppBuilder(
            apps_workdir=apps_workdir,
            server_url=server_url,
            log_file=log_file,
            proxy_actor_name=self.ray_cluster.proxy_actor_name,
            elastic_gpu_cluster=self.ray_cluster.mode == "slurm",
            setup_timeout_seconds=self.ray_cluster.runtime_env_setup_timeout_seconds,
            debug=debug,
        )

        self.haikunator = Haikunator()

        # Store startup applications to deploy on initialization
        if startup_applications is None:
            startup_applications = []
        if not isinstance(startup_applications, list):
            raise ValueError(
                f"startup_applications must be a list, got {type(startup_applications)}"
            )
        self.startup_applications = startup_applications

        # Initialize state variables
        self.server = None
        self.artifact_manager = None
        self.admin_users = None
        self.worker_service_id = None
        self._deployment_lock = asyncio.Lock()
        self._deployed_applications = {}
        # Application ids whose deploy_app call is still inside app_builder.build().
        #
        # This exists because `_deployed_applications` is registered only AFTER the build
        # finishes, so during the build -- which is the whole window in which a caller's
        # deploy_app RPC can time out -- the application is tracked nowhere and
        # get_app_status could only say NOT_RUNNING, "call deploy_app", inviting a retry
        # that would start a second build.
        #
        # It is deliberately NOT part of `_deployed_applications`: that dict is what the
        # orphan sweep compares against Ray Serve's application list, so an entry there for
        # an application Serve has never heard of would read as a ghost on every deploy.
        #
        # WRITES happen under `_deployment_lock`, which deploy_app already holds for its
        # whole body. READS do not take that lock and must not: the lock is held across the
        # build, so acquiring it in get_app_status would block every status call for the
        # length of a deploy. A set membership test runs to completion without awaiting, so
        # an unlocked read cannot observe a half-applied change.
        self._deploying_application_ids = {}

        # Only on a cluster of its own can Ray outlive a worker, so that two meet there.
        if ray_cluster.mode == "external-cluster":
            self.app_claims = AppClaims(self.logger)

        # Per-app auto-redeploy backoff state. Keyed by application_id; each
        # entry holds {consecutive_failures, next_attempt_at}. Cleared the
        # moment an app is observed healthy again. See monitor_applications.
        self._redeploy_backoff: Dict[str, Dict[str, Any]] = {}

        # Per-app record of the last time Hypha was asked whether the app's proxy
        # service is registered. See _check_service_registration.
        self._registration_checks: Dict[str, Dict[str, Any]] = {}

        # Application ids already warned about an identity mismatch the monitor
        # cannot self-heal. Both such conditions persist until a human
        # redeploys, and the monitor ticks every ~10s — without this the log
        # fills with the same line for as long as the worker lives.
        self._identity_warned: set = set()

        # Consecutive monitor ticks each app has been missing from the Serve
        # status report. Cleared the moment the app reappears, in any state.
        self._missing_from_status: Dict[str, int] = {}

        # Apps the monitor itself deleted to force fresh replicas. Their next
        # absence is expected, not an untrustworthy report, so it skips the
        # tolerance above. See monitor_applications.
        self._deleted_pending_redeploy: set = set()

        # Background retry of startup applications that never reached
        # _deployed_applications. See _retry_startup_applications.
        self._startup_retry_task: Optional[asyncio.Task] = None

        # Timestamp of the last in-place Serve-controller-loss recovery sweep,
        # used to rate-limit re-firing while a redeploy's serve.run is still
        # bootstrapping the controller. See _recover_from_controller_loss.
        self._last_controller_recovery = 0.0
        self._last_orphan_report = 0.0

        # Cache the result of the one-time FS-topology probe across Ray
        # nodes. None until the first list/clear-cache call from the
        # dashboard triggers the probe; never re-runs automatically.
        self._fs_topology_mode: Optional[str] = None  # "shared" | "per_node"
        self._fs_topology_lock = asyncio.Lock()
        self.debug = debug

    def _check_initialized(self) -> None:
        """
        Verify that the manager has been properly initialized with server connections.

        Ensures both the Hypha server connection and artifact manager service are available
        before attempting any operations that require them.

        Raises:
            RuntimeError: If server connection or artifact manager is not initialized
        """
        if not self.server:
            raise RuntimeError(
                "Hypha server connection not available. Call initialize() first."
            )
        if not self.artifact_manager:
            raise RuntimeError(
                "Artifact manager not initialized. Call initialize() first."
            )

    def _get_full_artifact_id(self, artifact_id: str) -> str:
        """
        Convert a potentially short artifact ID to its full workspace-qualified form.

        Hypha artifacts can be referenced either by their full ID (workspace/artifact-name)
        or by just the artifact name if it belongs to the current workspace. This method
        ensures we always have the full form for consistent handling.

        Args:
            artifact_id: The artifact identifier to convert

        Returns:
            Full artifact ID in the format 'workspace/artifact-name'

        Raises:
            TypeError: If artifact_id is not a string

        Examples:
            - "my-app" → "workspace123/my-app"
            - "workspace123/my-app" → "workspace123/my-app" (unchanged)
        """
        if not isinstance(artifact_id, str):
            raise TypeError("Artifact ID must be a string.")

        if "/" in artifact_id:
            return artifact_id
        else:
            # If artifact_id does not contain a slash, prepend the workspace
            return f"{self.server.config.workspace}/{artifact_id}"

    def _get_startup_version_pin(
        self, application_id: str, artifact_id: str
    ) -> Optional[str]:
        """Return the version the startup config will restore on the next restart.

        None when the app is not a startup application, or is pinned without a
        version — in that case a restart redeploys whatever is already running.
        """
        for app_config in self.startup_applications:
            if not isinstance(app_config, dict):
                continue
            if app_config.get("application_id") != application_id:
                continue
            config_artifact_id = app_config.get("artifact_id")
            if not config_artifact_id:
                continue
            if self._get_full_artifact_id(config_artifact_id) == artifact_id:
                return app_config.get("version")
        return None

    async def _is_left_running(
        self, application_id: str, app: Any, hypha_token: Optional[str], runs_as: str
    ) -> bool:
        """Leave an adopted application alone if it is what this worker has just built.

        Its replicas, and the jobs on them, then live through a restart of the worker.
        The new build is kept, so that the monitor can repair the application.
        """
        running = self._deployed_applications[application_id]
        if not running["recovered_app"]:
            return False
        try:
            # Again, since the other worker may have deployed it after the adoption.
            handle = await self.ray_cluster.call_with_reconnect(
                serve.get_app_handle, application_id
            )
            async with asyncio.timeout(10):
                app_data = await handle.get_app_data.remote()
            reason = what_changed(app_data, app.metadata)
        except Exception as e:
            reason = f"what it was made of cannot be read ({e!r})"
        if reason is None:
            reason = await self._what_is_not_healthy(
                application_id, app_data, secrets_of(app, runs_as)
            )
        if reason is None:
            # The actor that holds them forgets them if Ray restarts it. An application
            # that has scaled to zero could then not start a replica again.
            try:
                await self.app_builder._store_replica_secrets(
                    application_id, app.replica_secret_env_vars
                )
            except Exception as e:
                reason = f"its secrets cannot be stored for new replicas ({e!r})"
        if reason:
            self.logger.info(
                f"Application '{application_id}' runs already, but is deployed again: "
                f"{reason}."
            )
            return False
        running.update(
            {
                key: value
                for key, value in app_data.items()
                if key in running and key != "authorized_users"
            }
        )
        running.update(
            built_app=app,
            hypha_token=hypha_token,
            runs_as=runs_as,
            application_env_vars=app.metadata["application_env_vars"],
            redacted_env_var_keys={},
            recovered_app=False,
        )
        self.logger.info(
            f"Application '{application_id}' runs already with version "
            f"'{running['version']}' and the same settings. It is left alone."
        )
        return True

    async def _what_is_not_healthy(
        self, application_id: str, running: Dict[str, Any], secrets: Dict[str, str]
    ) -> Optional[str]:
        try:
            status = await self.ray_cluster.call_with_reconnect(serve.status)
            application = status.applications[application_id]
            deployments = application.deployments.values()
            if application.status.value != "RUNNING" or any(
                deployment.status.value not in ("HEALTHY", "UPSCALING", "DOWNSCALING")
                for deployment in deployments
            ):
                return "Ray Serve does not report it as healthy"
            details = await _read_proxy_actor(
                self.ray_cluster,
                self.ray_cluster.proxy_actor_handle.get_serve_instance_details.remote(),
            )
            identities = await _read_proxy_actor(
                self.ray_cluster,
                self.ray_cluster.proxy_actor_handle.get_replica_identities.remote(
                    application_id
                ),
            )
            replicas = {
                (name, replica["replica_id"]): replica.get("actor_name")
                for name, info in details["applications"][application_id][
                    "deployments"
                ].items()
                for replica in info["replicas"]
                if name != "ProxyDeployment" and replica["state"] == "RUNNING"
            }
        except Exception as e:
            return f"its state cannot be read ({e!r})"
        # None of them runs if all have scaled to zero.
        for name, replica_id in replicas:
            identity = identities.get(name, {}).get(replica_id) or {}
            if (identity.get("version"), identity.get("code_hash")) != (
                running["version"],
                running["source_signature"],
            ):
                return "a replica runs something else, or does not say what"
        if not secrets:
            return None
        if {name for name, _ in replicas} != set(application.deployments) - {
            "ProxyDeployment"
        }:
            return "no replica runs that could compare its secrets"
        try:
            return await self.ray_cluster.call_with_reconnect(
                what_differs_in_the_secrets, list(replicas.values()), secrets
            )
        except Exception as e:
            return f"its secrets cannot be compared ({type(e).__name__})"

    def _warn_on_startup_pin_divergence(self, app_config: Dict[str, Any]) -> None:
        """Report a startup pin that is about to move a running app to another version.

        ``recover_deployed_applications()`` runs first, so both numbers are in
        hand here. Without this the revert is indistinguishable from a clean
        start — same RUNNING status, same healthy probes, just older code.
        """
        pinned_version = app_config.get("version")
        application_id = app_config.get("application_id")
        if not pinned_version or not application_id:
            return

        running = self._deployed_applications.get(application_id)
        if not running or running["version"] == pinned_version:
            return
        if running["artifact_id"] != self._get_full_artifact_id(
            app_config["artifact_id"]
        ):
            return

        self.logger.warning(
            f"Startup application '{application_id}' (artifact "
            f"'{running['artifact_id']}') was found running version "
            f"{running['version'] or 'latest'!r} but is pinned to "
            f"{pinned_version!r} — deploying the pinned version. If "
            f"{running['version'] or 'latest'!r} was rolled out over the API, "
            f"that change is being reverted; update the worker's "
            f"startup_applications config to keep it."
        )

    async def _generate_application_id(self) -> str:
        """
        Generate a unique identifier for a new application deployment.

        Creates a human-readable, unique application ID using the Haikunator library
        which generates names like "delighted-mouse-a4f2". Ensures the generated ID
        is not already in use by checking both internal tracking and Ray Serve status.

        ID Format:
        - Two descriptive words separated by hyphens
        - 4-character hexadecimal suffix for uniqueness
        - Example: "ambitious-whale-f3c1"

        Returns:
            Unique application ID that can be used for deployment

        Note:
            This method will retry generation until a unique ID is found.
        """
        while True:
            application_id = self.haikunator.haikunate(
                delimiter="-",  # Use hyphen as delimiter
                token_length=4,  # 4-character random suffix
                token_hex=True,  # Use hexadecimal characters for the suffix
            )
            if application_id in self._deployed_applications:
                # Application ID already exists, generate a new one
                continue

            serve_status = await self.ray_cluster.call_with_reconnect(serve.status)
            if application_id not in serve_status.applications:
                # Application ID is unique and not already deployed
                break

        return application_id

    @staticmethod
    def _format_resource_refusal(
        application_id: str,
        required_resources: Dict[str, int],
        free_per_node: Dict[str, Dict[str, float]],
        proxy_memory_in_gb: Optional[float] = None,
    ) -> str:
        """Explain a resource refusal in terms the caller can act on.

        Two things were missing and both were already in hand at the point of refusal.

        **The number printed was not the number asked for.** ``memory`` is the SUM of every
        deployment's reservation plus the app's own ProxyDeployment, which is a fixed
        ``proxy_memory_in_gb`` (default 0.5 GiB = 512 MiB) rather than a percentage. A user who
        wrote ``memory_mb=4096`` was shown ``4831838208`` -- 4608 MiB -- and had no way to get
        from one to the other. Two independent reporters read that as a ~12.5% padding, which is
        only true at 4096 MiB: the proxy adds a constant, so the ratio changes with every size.
        The breakdown is spelled out instead of leaving it to be inferred.

        **It said what was wanted and never what was free.** ``free_per_node`` is computed a few
        lines above the refusal and then discarded, so the one fact that tells a caller whether to
        shrink the request or add a node was thrown away. Both reporters asked for it by name.
        """
        lines = [f"Insufficient resources for application '{application_id}'."]

        mem = required_resources.get("memory")
        if mem is not None and proxy_memory_in_gb is not None:
            proxy_b = int(proxy_memory_in_gb * (1024**3))
            own_b = mem - proxy_b
            lines.append(
                f"  memory: your deployments requested {own_b / 1024**2:.0f} MiB and the app's "
                f"ProxyDeployment reserves {proxy_b / 1024**2:.0f} MiB "
                f"(proxy_memory_in_gb={proxy_memory_in_gb}), totalling "
                f"{mem / 1024**2:.0f} MiB ({mem} bytes). The proxy reservation is a fixed "
                "amount, not a percentage."
            )
        lines.append(f"  requested: {required_resources}")

        if free_per_node:
            lines.append("  free per node:")
            for node_id, free in free_per_node.items():
                lines.append(
                    f"    {node_id}: num_cpus={free.get('num_cpus')} "
                    f"num_gpus={free.get('num_gpus')} "
                    f"memory={(free.get('memory') or 0) / 1024**2:.0f} MiB"
                )
        else:
            # Never silently omit it: "no nodes" and "nodes with nothing free" are different
            # problems and the empty section would read as the second.
            lines.append("  free per node: NO NODES REPORTED resources at all")
        return "\n".join(lines)

    async def _check_resources(
        self,
        application_id: str,
        required_resources: Dict[str, int],
        proxy_memory_in_gb: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Verify that sufficient resources are available for deploying an application.

        Checks current Ray cluster resource availability against the application's
        requirements for CPU, GPU, and memory. For SLURM clusters, also considers
        the ability to scale up by adding additional worker nodes.

        When updating an existing application, the resources currently used by that
        application are accounted for (as they will be freed during the update), so
        only the net change in resources is validated.

        Resource Validation Process:
        1. Waits for Ray cluster to be ready and connected
        2. Checks each node for sufficient free resources
        3. For updates: Subtracts current app resources from node used resources
        4. For SLURM mode: Evaluates if new workers can be spawned if needed
        5. For external clusters: Issues warning but allows deployment

        Args:
            application_id: ID of the application being deployed (for logging)
            required_resources: Dictionary containing 'num_cpus', 'num_gpus', and 'memory' requirements

        Returns:
            None when a node has room. On an external cluster with no such node,
            a report of the shortfall the deployment is proceeding in spite of,
            for the caller to store and expose through ``get_app_status``.

        Raises:
            ValueError: If insufficient resources are available and cluster cannot scale

        Note:
            External clusters are assumed to have autoscaling capabilities, so only
            warnings are issued rather than blocking deployment. That assumption is
            unverified at deploy time and false on a KubeRay cluster with in-tree
            autoscaling disabled, where the deployment then waits for a node that
            will never arrive — hence the returned report.
        """
        self.logger.debug(
            f"Checking resources for application '{application_id}': {required_resources}"
        )

        # Check if this is an update - if so, account for resources that will be freed
        current_resources = {"num_cpus": 0, "num_gpus": 0, "memory": 0}
        if application_id in self._deployed_applications:
            current_resources = self._deployed_applications[application_id][
                "application_resources"
            ]
            self.logger.debug(
                f"Application '{application_id}' is being updated. "
                f"Current resources: {current_resources}, New resources: {required_resources}"
            )

        # Check if the required resources are available
        insufficient_resources = True

        # Wait for Ray cluster to be ready
        await self.ray_cluster.is_ready.wait()

        free_per_node = {}
        for node_id, node_resource in self.ray_cluster.status["nodes"].items():
            # Per-node is deliberate, not an unfinished aggregate check: an
            # aggregate would loosen SLURM admission, trading a clean rejection
            # for a deployment that hangs with no failure state. SLURM is where
            # that matters most, because it is the mode that can still clear
            # this verdict by scaling up — but it is NOT the only mode that
            # raises: the refusal below is guarded by
            # `mode != "external-cluster"`, so single-machine raises too. (An
            # earlier version of this comment said SLURM was the only one,
            # which is exactly the sentence that hid a single-machine defect.)
            # Single-machine has one node, so per-node and aggregate coincide
            # there; external-cluster is not gated at all.
            # For updates, add back the resources that will be freed
            used_cpu = max(0, node_resource["used_cpu"] - current_resources["num_cpus"])
            used_gpu = max(0, node_resource["used_gpu"] - current_resources["num_gpus"])
            used_memory = max(
                0, node_resource["used_memory"] - current_resources["memory"]
            )

            free_cpu = max(0, node_resource["total_cpu"] - used_cpu)
            free_gpu = max(0, node_resource["total_gpu"] - used_gpu)
            free_memory = max(0, node_resource["total_memory"] - used_memory)

            free_per_node[node_id] = {
                "num_cpus": free_cpu,
                "num_gpus": free_gpu,
                "memory": free_memory,
            }

            if (
                free_cpu >= required_resources["num_cpus"]
                and free_gpu >= required_resources["num_gpus"]
                and free_memory >= required_resources["memory"]
            ):
                insufficient_resources = False

        slurm_note = ""
        if self.ray_cluster.mode == "slurm" and insufficient_resources:
            # Check if additional SLURM workers can be created that meet the resource requirements
            # TODO: Remove resource check when SLURM workers can adjust resources dynamically
            num_worker_jobs = await self.ray_cluster.slurm_workers.get_num_worker_jobs()
            default_num_cpus = self.ray_cluster.slurm_workers.default_num_cpus
            default_num_gpus = self.ray_cluster.slurm_workers.default_num_gpus
            default_memory_bytes = (
                self.ray_cluster.slurm_workers.default_mem_in_gb_per_cpu
                * default_num_cpus
                * 1024
                * 1024
                * 1024
            )
            # A submitted job that has not registered as a Ray node yet is
            # capacity on the way, not consumed headroom. Deploying on a cluster
            # scaled to zero triggers that scale-up itself, so counting those
            # jobs against max_workers rejects the very deployment they serve.
            registered_jobs = {
                node["slurm_job_id"]
                for node in self.ray_cluster.status["nodes"].values()
                if node.get("slurm_job_id")
            }
            pending_worker_jobs = max(0, num_worker_jobs - len(registered_jobs))
            # A new job offers what its replica needs, up to all of it. One that is
            # on the way was made for another request and may offer the usual share.
            can_add_job = num_worker_jobs < self.ray_cluster.slurm_workers.max_workers
            if not can_add_job:
                default_memory_bytes, _ = ray_memory_of_job(default_memory_bytes)
                slurm_note = (
                    "\n  SLURM: this worker already has all of the "
                    f"{self.ray_cluster.slurm_workers.max_workers} worker jobs it may "
                    "have, so none can be started for this application. A job that was "
                    "started for something else offers replicas up to "
                    f"{default_memory_bytes / 1024**2:.0f} MiB. To make room, stop another "
                    "application, or start the worker with more jobs (--max-workers) or "
                    "larger ones (--default-mem-in-gb-per-cpu)."
                )
            if (
                (can_add_job or pending_worker_jobs > 0)
                and default_num_cpus >= required_resources["num_cpus"]
                and default_num_gpus >= required_resources["num_gpus"]
                and default_memory_bytes >= required_resources["memory"]
            ):
                insufficient_resources = False

        if insufficient_resources:
            if self.ray_cluster.mode != "external-cluster":
                detail = AppsManager._format_resource_refusal(
                    application_id,
                    required_resources,
                    free_per_node,
                    proxy_memory_in_gb,
                )
                detail += slurm_note
                self.logger.error(detail)
                raise ValueError(detail)
            else:
                self.logger.warning(
                    AppsManager._format_resource_refusal(
                        application_id,
                        required_resources,
                        free_per_node,
                        proxy_memory_in_gb,
                    )
                    + "\n  Assuming Ray autoscaling is available."
                )
                return {
                    "requested": dict(required_resources),
                    "free_per_node": free_per_node,
                    "cluster_free": {
                        key: sum(node[key] for node in free_per_node.values())
                        for key in ("num_cpus", "num_gpus", "memory")
                    },
                    "detected_at": time.time(),
                }

    async def _deploy_application(
        self,
        application_id: str,
        repair: bool = False,
    ) -> None:
        """
        Execute the deployment of a BioEngine application and manage its lifecycle.

        This is the core deployment method that runs as a long-lived asyncio task to
        manage an application's entire lifecycle from startup to cleanup. It handles
        the actual deployment process, monitors health, and ensures proper resource
        cleanup when the deployment ends.

        Deployment Lifecycle:
        1. Reset deployment status and prepare for deployment
        2. Use the pre-built application from _deployed_applications or build if not available
        3. Deploy to Ray Serve with unique routing
        4. Keep the deployment active until cancelled
        5. Perform cleanup when task is cancelled or fails

        The method runs indefinitely to maintain the deployment until explicitly
        cancelled. All cleanup is handled in the finally block to ensure proper
        resource management regardless of how the deployment ends.

        Note:
            Application building and resource validation are now done in deploy_app()
            before this task is created, providing immediate user feedback for errors.
            The built app is stored in _deployed_applications["built_app"] to avoid duplicate builds.

        Args:
            application_id: Unique identifier for the application deployment
            repair: Nobody asked for this deployment. It is dropped if another worker
                has claimed the application since the monitor found it broken.

        Raises:
            RuntimeError: If deployment validation fails
            Exception: If deployment startup or initialization fails

        Note:
            This method is designed to run as a managed asyncio task and should
            only exit when cancelled or on unrecoverable error.
        """
        try:
            # Reset deployment status (if already deployed)
            self._deployed_applications[application_id]["is_deployed"].clear()

            artifact_id = self._deployed_applications[application_id]["artifact_id"]
            version = self._deployed_applications[application_id]["version"]

            # In v0.11, ``AppBuilder.build`` introspects + assembles
            # metadata only; the actual ``serve.run`` is deferred to
            # ``AppBuilder.submit``, run as a Ray task in the app's
            # runtime_env. The split exists so ``_check_resources`` runs
            # *before* the cluster resources are claimed.
            built_app = self._deployed_applications[application_id]["built_app"]
            if repair and await self._is_left_to_another_worker(application_id):
                return
            if self.app_claims:
                await self.app_claims.claim(
                    application_id, "deploy", version, artifact_id
                )
            # Not last_updated_at: that is the last deploy_app, also after a repair.
            self._deployed_applications[application_id]["submitted_at"] = time.time()
            await self.app_builder.submit(built_app, application_id)
            if repair:
                # An application that was left alone runs with the tokens of this build now.
                self._deployed_applications[application_id].update(
                    token_dates=built_app.metadata.get("token_dates"),
                    token_note_logged=False,
                )

            # ``submit`` ends in serve.run(blocking=False), so the replicas are
            # only starting here and the Hypha service does not exist until the
            # proxy registers it. Saying "completed" sent callers to the service
            # address tens of seconds before anything answered it.
            self.logger.info(
                f"Submitted application '{application_id}' from artifact "
                f"'{artifact_id}', version '{version}' to Ray Serve; replicas are "
                f"starting and the Hypha service is registered once they run."
            )

            # Mark the application as deployed
            self._deployed_applications[application_id]["is_deployed"].set()
            self._deployed_applications[application_id]["files_refused"] = None

            # Keep the deployment task running until cancelled
            event = asyncio.Event()
            await event.wait()

        except asyncio.CancelledError:
            self.logger.info(
                f"Deployment task for application '{application_id}' was cancelled."
            )
        except Exception as e:
            self.logger.error(
                f"Failed to deploy application '{application_id}' with error: {e}"
            )
            info = self._deployed_applications.get(application_id) or {}
            info["files_refused"] = next(
                (line for line in str(e).splitlines() if FILES_ARE_OTHERS in line), None
            )
            try:
                serve_status = await self.ray_cluster.call_with_reconnect(serve.status)
                application = serve_status.applications.get(application_id)
                if application:
                    for deployment_name, deployment in application.deployments.items():
                        if deployment.status.value == "UNHEALTHY":
                            self.logger.error(
                                f"Ray Serve application '{application_id}' deployment "
                                f"'{deployment_name}' reported error:\n{deployment.message}",
                            )
            except Exception as status_error:
                self.logger.error(
                    f"Failed to get Ray Serve status for application '{application_id}': {status_error}"
                )
        finally:
            # Signal other processes to stop waiting for this deployment to be ready
            # Check if application still exists (might have been removed during undeployment)
            if application_id in self._deployed_applications:
                self._deployed_applications[application_id]["is_deployed"].set()
                # Signal that the deployment task is no longer active
                self._deployed_applications[application_id]["deployment_task"] = None

    async def _cancel_deployment_process(
        self,
        application_id: str,
    ) -> None:
        """
        Cancel an ongoing deployment task for an application.

        Cancels the deployment task and waits for it to finish (with timeout).
        This is used when updating an existing deployment or during undeployment.

        Args:
            application_id: The application whose deployment task should be cancelled

        Note:
            If no deployment task is active, this method does nothing.
            Uses a 60-second timeout for cancellation to complete.
        """
        deployment_task = self._deployed_applications[application_id]["deployment_task"]
        if not deployment_task:
            # No active deployment task to cancel
            return

        self.logger.info(
            f"Cancelling deployment task of application '{application_id}'..."
        )
        deployment_task.cancel()
        timeout = 60
        try:
            # Wait for the task itself to complete (handles CancelledError internally)
            await asyncio.wait_for(deployment_task, timeout=timeout)
        except asyncio.CancelledError:
            # Expected - task was cancelled successfully
            pass
        except asyncio.TimeoutError:
            self.logger.warning(
                f"Cancellation of existing deployment task for application '{application_id}' "
                f"did not finish in time ({timeout} seconds). Proceeding anyway."
            )
        except Exception as e:
            # Unexpected error during cancellation
            self.logger.warning(
                f"Error while cancelling deployment task for '{application_id}': {e}. "
                "Proceeding anyway."
            )

    async def _serve_application_names(self) -> Optional[Set[str]]:
        """Every application name Ray Serve currently holds.

        ``None`` means the question could not be answered — Serve was
        unreachable — which is deliberately NOT the same value as "Serve holds
        nothing". Returning an empty set on failure would let a caller conclude
        that an application is gone because the status call broke.
        """
        try:
            serve_status = await self.ray_cluster.call_with_reconnect(serve.status)
            return set(serve_status.applications or {})
        except Exception as status_error:
            # DEBUG, not WARNING: an unreadable Serve list here is not an operator-actionable
            # event. The controller-loss path below reports a genuinely missing controller with
            # its own verdict; this sweep going quiet for one cooldown is diagnostic only, and
            # at WARNING it would fire on every tick of an unhealthy cluster.
            self.logger.debug(
                f"Could not read Ray Serve's application list: {status_error}"
            )
            return None

    async def _serve_application_exists(self, application_id: str) -> bool:
        """Whether Ray Serve still holds ``application_id``.

        Unreadable Serve status answers ``False``: this guards a delete that
        already reported success, and treating "cannot tell" as "still there"
        would make every undeploy during a Serve hiccup keep a tracking entry
        for an application that is actually gone.
        """
        names = await self._serve_application_names()
        return bool(names and application_id in names)

    async def get_orphaned_applications(
        self, serve_application_names: Optional[Set[str]] = None
    ) -> List[str]:
        """Applications Ray Serve holds that this worker does not list.

        An orphan is invisible to ``get_app_status`` and cannot be reached by
        ``stop_app``, so it holds its CPUs and GPUs with no API route to free
        them, and no watcher can attribute them. Surfacing the comparison is
        what stops that state being silent — it was found by hand, on a site
        where an orphan had pinned 2 of 3 GPUs.

        An unreadable Serve status yields an empty list rather than claiming
        every tracked application is orphaned.

        **Only this worker's own applications count.** Several workers from different Hypha
        workspaces can share one Ray cluster, and ``serve.status()`` returns every workspace's
        apps — the same reason ``recover_deployed_applications`` filters before adopting. Without
        the filter, "names minus the ones I track" reports a SIBLING's healthy application as an
        orphan, at ERROR, every cooldown, for ever. A candidate whose ``app_data`` cannot be read
        is NOT reported: on a shared cluster "I could not tell whose it is" must not become "it is
        unmanaged", which is the direction that produces the permanent false alarm.
        """
        names = (
            serve_application_names
            if serve_application_names is not None
            else await self._serve_application_names()
        )
        if names is None:
            return []

        candidates = sorted(names - set(self._deployed_applications))
        # All at the same time: one that does not answer takes the whole timeout.
        ours = await asyncio.gather(*map(self._is_this_workers_app, candidates))
        orphans = [c for c, is_ours in zip(candidates, ours) if is_ours]
        if orphans:
            self.logger.error(
                "Ray Serve is holding application(s) this worker does not track: "
                f"{orphans}. They cannot be seen by get_app_status or stopped by "
                "stop_app, and they still hold their resources."
            )
        return orphans

    async def _read_app_data(self, application_id: str) -> Optional[Dict[str, Any]]:
        """What an application says about itself. None if it does not answer."""
        try:
            handle = await self.ray_cluster.call_with_reconnect(
                serve.get_app_handle, application_id
            )
            app_data = await asyncio.wait_for(
                handle.get_app_data.remote(), timeout=10.0
            )
        except Exception as exc:
            self.logger.debug(
                f"The app_data of '{application_id}' could not be read "
                f"({type(exc).__name__}), so whose it is cannot be established."
            )
            return None
        return app_data if isinstance(app_data, dict) else None

    async def _is_this_workers_app(self, application_id: str) -> bool:
        """Whether an untracked Serve application was deployed by THIS worker's workspace.

        Reads the app's own ``app_data`` the same way the adoption path does. Anything that
        cannot be established — no handle, no data, a timeout, a sibling's marker — answers
        False, because the caller turns True into an ERROR naming the app as unmanaged.
        """
        app_data = await self._read_app_data(application_id)
        if app_data is None:
            return False
        return _belongs_to_worker_workspace(
            application_id=application_id,
            app_data=app_data,
            current_workspace=self.server.config.workspace,
            logger=self.logger,
        )

    async def _report_orphans_if_due(
        self, serve_application_names: Optional[Set[str]] = None
    ) -> bool:
        """Run the orphan sweep, at most once per cooldown. Returns whether it ran.

        Separated from ``monitor_applications`` so it can be called BEFORE that method's
        ``if not apps_to_redeploy: ... return``. It used to sit after it, which meant the sweep
        never ran in precisely the state this row is about: after a stop, the worker can be
        tracking nothing at all, or only apps with ``auto_redeploy`` off, and on both paths the
        tick returned before reaching it. A watcher that is skipped exactly when an orphan is
        most likely is not a watcher.
        """
        if (
            time.time() - getattr(self, "_last_orphan_report", 0.0)
            < _ORPHAN_REPORT_COOLDOWN_SECONDS
        ):
            return False
        # Stamp whenever the sweep RAN, not only when it found something.
        #
        # Stamping on the found path alone makes the cooldown a no-op in the normal case: a
        # healthy cluster finds nothing, never stamps, and so re-runs the whole sweep on EVERY
        # monitor tick. That is not free. The sweep costs one `serve.status`, plus — for every
        # application Ray Serve holds that this worker does not track, which on a shared
        # cluster is every OTHER tenant's app — a `get_app_handle` and a `get_app_data`, each
        # with a 10s timeout.
        #
        # Stamped BEFORE the call, so a sweep that raises also waits out the cooldown instead
        # of retrying at tick frequency.
        self._last_orphan_report = time.time()
        await self.get_orphaned_applications(
            serve_application_names=serve_application_names
        )
        return True

    async def _reconcile_stops_left_behind(self) -> List[str]:
        """Drop an entry a failed stop kept, once Ray Serve reports the application absent.

        A stop that cannot confirm the application gone keeps its entry on purpose: that is what
        makes the application visible to ``get_app_status`` and reachable by ``stop_app`` instead
        of an orphan holding resources with no API route to release it. What was missing is the
        EXIT. Ray Serve does eventually drop such an application, nothing re-checked, and the
        entry then described a state that had stopped being true — measured on a live cluster as
        an ``UNHEALTHY`` entry with zero deployments 65 minutes after the delete, behind a
        "marked as deployed but not found in Ray Serve status" warning every ~4 s.

        Four conditions, every one required, because each rules out a way of untracking something
        that is still real:

        * the entry carries ``stop_left_behind`` — set ONLY where the Ray Serve delete itself
          failed, so only that case is ever a candidate. A stop kept for an unconfirmed build
          cancellation deliberately does NOT carry it: there the delete succeeded and Serve
          already reports the application absent, and the entry is kept for a build task none
          of the conditions below can see, so reconciling it would turn a late re-creation into
          an orphan. That branch's remedy is the orphan sweep, not this;
        * Ray Serve does not list the application;
        * no deploy is mid-build for that id (``_in_flight_deploys``) — absence from Serve during
          a build is the normal deploy window, not a ghost, and this is the condition that keeps
          those two apart rather than treating every absence alike;
        * no deployment task is still running for it.

        Absence must hold on ``_MISSING_FROM_STATUS_TOLERANCE`` consecutive passes, reusing the
        counter the monitor already keeps. That is Ray Serve's own answer, repeated — NOT an
        elapsed-time bound. A time bound would also untrack a slow-but-recovering deploy, which
        is why the adjacent missing-from-status path counts consecutive sweeps rather than
        seconds, and this reuses that counter instead of introducing a second rule.

        An unreadable Serve list answers nothing: ``_serve_application_names`` returns ``None``
        there, deliberately distinct from "Serve holds nothing", and this returns early rather
        than reading a broken status call as every application being gone.

        Costs nothing on a healthy worker: with no candidate it returns before asking Serve.

        Returns:
            The application ids reconciled, so a caller — and a test — can assert on the
            worker's own tracking rather than on a log line.
        """
        candidates = [
            application_id
            for application_id, application_info in self._deployed_applications.items()
            if application_info.get("stop_left_behind")
        ]
        if not candidates:
            return []

        serve_names = await self._serve_application_names()
        if serve_names is None:
            # Cannot tell. Not "absent".
            return []

        # THIS reconcile's own counter, deliberately NOT the monitor's `_missing_from_status`.
        # See `_stop_left_behind_absences` for why sharing it was a measured defect.
        absences = self._stop_left_behind_absences()

        reconciled: List[str] = []
        for application_id in candidates:
            application_info = self._deployed_applications.get(application_id)
            if application_info is None:
                continue
            if application_id in serve_names:
                # Still there: this is the case the retention exists for. Keep it, and reset the
                # absence count so a reappearance cannot be averaged away with earlier absences.
                absences.pop(application_id, None)
                continue
            if application_id in self._in_flight_deploys():
                # A build interrupts "consecutive absence of THIS ghost".
                absences.pop(application_id, None)
                continue
            task = application_info.get("deployment_task")
            if task is not None and not task.done():
                # So does a live task.
                absences.pop(application_id, None)
                continue

            missing_ticks = absences.get(application_id, 0) + 1
            absences[application_id] = missing_ticks
            if missing_ticks < _MISSING_FROM_STATUS_TOLERANCE:
                continue

            self._deployed_applications.pop(application_id, None)
            self._stopped_here |= {application_id}
            absences.pop(application_id, None)
            reconciled.append(application_id)
            self.logger.info(
                f"Application '{application_id}' was kept tracked by a failed stop; Ray Serve "
                f"has now reported it absent on {missing_ticks} consecutive sweeps with no "
                f"build in flight, so the entry has been dropped. It is no longer listed by "
                f"get_app_status. A late re-creation would be reported by the orphan sweep."
            )
        return reconciled

    async def _delete_and_confirm_absent(
        self,
        application_id: str,
        polls: Optional[int] = None,
        interval: Optional[float] = None,
    ) -> bool:
        """Watch Ray Serve until the application has stayed absent, deleting any reappearance.

        ``ray.cancel`` REQUESTS cancellation; it does not prove the task is dead. A task already
        inside ``serve.run`` can run to the end of it, so a single check straight after the delete
        can read "absent" for a build that re-creates the application a moment later. In the
        incident the re-creation landed four seconds after the delete reported success.

        So absence has to hold across consecutive polls spanning that window rather than be
        sampled once. Any reappearance is reported LOUDLY and deleted again, and the clock
        restarts — a build that re-creates the app twice must not pass because the second
        creation happened to fall between two polls.

        Returns True when the application is confirmed gone, False when it survived the window,
        in which case the caller keeps it tracked so it stays stoppable.
        """
        # Read from the module in the BODY, not as default arguments. A default is evaluated
        # once at def time, so a test that monkeypatches the module constant would change
        # nothing and quietly pay the real sleep — which is exactly what happened: the arms
        # took 79s with the patch supposedly applied.
        polls = _POST_DELETE_CONFIRM_POLLS if polls is None else polls
        interval = (
            _POST_DELETE_CONFIRM_INTERVAL_SECONDS if interval is None else interval
        )

        # BOUNDED. Without a cap this loop never ends for an application that is present on
        # every look: `consecutive_absent` only advances on an absence, so a build that keeps
        # re-creating the app would spin here forever - inside an undeploy, on the worker's
        # own event loop. Giving up and returning False is the safe answer: the caller then
        # keeps the app TRACKED, which leaves it visible and stoppable.
        max_rounds = polls * 4
        consecutive_absent = 0
        rounds = 0
        while consecutive_absent < polls:
            # A NEW deploy may legitimately reuse this id while the window is open. It
            # re-tracks the id and puts the app back in Ray Serve — which from inside this loop
            # is indistinguishable from the re-creation it is hunting. Without this check the
            # loop deletes the user's brand-new application up to max_rounds times and then the
            # caller's delete_failed path OVERWRITES its tracking entry with the stopped one,
            # auto_redeploy off. Tracking is the signal: the id being back in
            # _deployed_applications means somebody deployed it on purpose, and this undeploy
            # is done.
            # The entry this undeploy is tearing down is ALSO tracked - it is now kept,
            # marked `stopping`, for the whole teardown so callers can still see it. So
            # "tracked" alone no longer means "somebody redeployed it": the marker is what
            # separates my own stop from a fresh deploy, which arrives without it.
            tracked = self._deployed_applications.get(application_id)
            if tracked is not None and not tracked.get("stopping"):
                self.logger.info(
                    f"Application '{application_id}' is tracked again, so it was redeployed "
                    "while this undeploy was confirming its removal. Leaving the new "
                    "deployment alone."
                )
                return True
            rounds += 1
            if rounds > max_rounds:
                self.logger.error(
                    f"Application '{application_id}' is still in Ray Serve after "
                    f"{max_rounds} delete/confirm rounds. Giving up on confirming its "
                    "removal and keeping it tracked so it stays visible and stoppable."
                )
                return False
            if await self._serve_application_exists(application_id):
                consecutive_absent = 0
                self.logger.error(
                    f"Application '{application_id}' is present in Ray Serve again after a "
                    "successful delete: an in-flight build re-created it. Deleting it again."
                )
                try:
                    await self.ray_cluster.call_with_reconnect(
                        serve.delete, application_id
                    )
                except Exception as delete_err:
                    self.logger.error(
                        f"Re-delete of '{application_id}' failed: {delete_err}"
                    )
                    return False
            else:
                consecutive_absent += 1
            if consecutive_absent < polls:
                await asyncio.sleep(interval)
        return True

    async def _undeploy_application(
        self,
        application_id: str,
        user_id: str,
    ) -> None:
        """
        Execute the complete undeployment process for an application.

        Performs the actual undeployment by:
        1. Cancelling the deployment task if active
        2. Deleting the application from Ray Serve
        3. Clearing replica history from the proxy actor
        4. Removing the application from internal tracking

        Args:
            application_id: The application to undeploy
            user_id: ID of the user initiating the undeployment (for logging)

        Note:
            This method handles errors gracefully and logs failures. The
            application is removed from _deployed_applications only if
            ``serve.delete`` succeeded — a failed delete leaves the app
            running in Ray Serve, so its tracking entry is restored to keep
            it visible to ``get_app_status`` and stoppable via ``stop_app``.
        """
        start_time = time.time()
        self.logger.info(
            f"User '{user_id}' is starting undeployment of application '{application_id}'..."
        )

        # ONE teardown per application at a time. A second undeploy that arrives while this
        # one is in flight is a NO-OP, not a second teardown.
        #
        # This became reachable through an earlier fix on this branch: keeping the entry listed
        # for the whole teardown means `stop_app` on a stopping id passes its guard, where
        # before it raised "not currently deployed" because the entry had been popped. Two
        # concurrent undeploys then did real damage to each other — not merely duplicated work:
        #
        #   * undeploy #2's leading drain below CONSUMED undeploy #1's live record of an
        #     unconfirmed build cancellation, and threw the value away. Both then read an empty
        #     record, both concluded the cancel was confirmed, and the application was
        #     untracked with its build task still able to re-create it. Measured by review,
        #     task by task, and it is this row's own orphan once more.
        #   * #2 also calls `deployment_task.cancel()` again, delivering a second
        #     CancelledError into the builder while it waits, and issues a second
        #     `serve.delete` for an application already being deleted.
        #
        # The marker is set BEFORE the cancellation, not after. The cancel awaits the
        # deployment task — measured at up to 60s — and a marker set afterwards leaves exactly
        # that window unguarded, which is the window the race lives in.
        application_info = self._deployed_applications.get(application_id)
        if application_info is not None and application_info.get("stopping"):
            self.logger.info(
                f"Application '{application_id}' is already being undeployed, so this request "
                "is a no-op. The teardown already in flight owns it."
            )
            return
        if application_info is not None:
            application_info["auto_redeploy"] = False
            application_info["stopping"] = True

        # Clear any record left behind by an EARLIER cancellation of this id before asking
        # about this one. ``_cancel_deployment_process`` is also called on the update path,
        # which has no reason to act on the answer — an update re-creates the application in
        # the open, so a task that outlived its cancellation cannot orphan anything there. But
        # the record would outlive its cause, and this stop would then read somebody else's
        # hazard and refuse to drop a tracking entry it should drop. Draining first makes what
        # is read below describe THIS teardown and nothing else.
        #
        # Safe to drain here ONLY because of the guard above: the record this consumes can no
        # longer belong to a concurrent teardown of the same id, since there cannot be one.
        self.app_builder.take_unconfirmed_build_cancellation(application_id)
        await self._cancel_deployment_process(application_id=application_id)
        # Did that cancellation actually finish the build task? ``ray.cancel`` is a request,
        # and the builder waits a bounded time for the task to end. If it did not end, the task
        # can still reach ``serve.run`` and re-create this application AFTER the delete below —
        # and after a window of any fixed length, because a task wedged in a runtime_env
        # install outlasts it. The builder used to only LOG that, which this method cannot
        # read; now it records it and this is where it is collected.
        build_cancel_unconfirmed = self.app_builder.take_unconfirmed_build_cancellation(
            application_id
        )

        # The tracking entry is KEPT for the duration of the teardown, marked `stopping` —
        # done above, before the cancellation, so the guard covers the cancel window too.
        #
        # It used to be POPPED here, to stop a monitor tick re-adopting the app mid-stop and
        # redeploying it. That hazard is real, but popping is a heavier instrument than it
        # needs: the monitor's redeploy list is filtered on `auto_redeploy`, so clearing that
        # flag already makes the app invisible to the only loop that could redeploy it — which
        # is exactly how the delete-failed path below has always kept a surviving app tracked
        # without it being redeployed.
        #
        # What popping first ALSO did was make the app invisible to `get_app_status` and
        # unreachable by `stop_app` for the whole window — and `serve.delete` can block for a
        # long time. MEASURED on a Kubernetes site: 60.09 seconds, with the confirm window
        # after it. For that whole period an application that is still running answered
        # "not here" to every API a caller has, which is this row's complaint in miniature,
        # produced by the stop itself.
        self._redeploy_backoff.pop(application_id, None)
        self._missing_from_status.pop(application_id, None)
        self._deleted_pending_redeploy.discard(application_id)

        if self.app_claims:
            await self.app_claims.claim(application_id, "stop")

        delete_failed = False
        try:
            await self.ray_cluster.call_with_reconnect(
                serve.delete, application_id
            )  # Note: Doesn't throw an error if app doesn't exist
            self.logger.info(
                f"Deleted Ray Serve application '{application_id}' in {time.time() - start_time:.2f} seconds."
            )
        except Exception as delete_err:
            delete_failed = True
            self.logger.error(
                f"Error deleting Ray Serve application '{application_id}' "
                f"after {time.time() - start_time:.2f} seconds: {delete_err}"
            )

        try:
            await _read_proxy_actor(
                self.ray_cluster,
                self.ray_cluster.proxy_actor_handle.clear_application_replicas.remote(
                    application_id
                ),
            )
            # The versions that have deployed it before have actors of their own.
            await self._clear_tokens(
                application_id,
                except_in=getattr(self.ray_cluster, "proxy_actor_name", None),
            )
            self.logger.info(
                f"Cleared application replica history for '{application_id}'."
            )
        except Exception as e:
            self.logger.error(
                f"Error clearing application replica history for '{application_id}': {e}"
            )

        if not delete_failed:
            # A SUCCESSFUL delete is not proof the application is gone. The build
            # runs as a Ray task, and cancelling the deployment coroutine races
            # it: if the task gets to ``serve.run`` after this delete, Ray Serve
            # ends up holding an application that was just dropped from tracking
            # above. Measured on a Kubernetes site — deleted in 0.03s, re-created
            # by the surviving build task four seconds later, then invisible to
            # every API that works from this list while holding 2 GPUs.
            #
            # So the delete is VERIFIED rather than assumed, and a reappearance
            # is deleted again.
            #
            # WATCHED OVER A WINDOW, not polled once. ``ray.cancel`` returning does
            # not mean the task is dead: it requests cancellation, and a task inside
            # ``serve.run`` can still reach the end of it. A single poll straight
            # after the delete therefore answers "absent" for a task that re-creates
            # the application a second later — which is the exact timing measured in
            # the incident, where the re-creation landed four seconds after the
            # delete reported success. The window has to outlast that.
            if not await self._delete_and_confirm_absent(application_id):
                delete_failed = True

        # Two different ways a stop can end without the application being safely gone, and
        # both are answered the same way: KEEP IT TRACKED.
        #
        # Leaving it untracked makes it invisible to get_app_status and unreachable by
        # stop_app, so it holds its GPU with no API route to release it. auto_redeploy stays
        # off so monitor_applications still ignores it. The entry was never removed above, so
        # this only has to make sure it is still there and no longer advertises itself as
        # mid-stop: the stop is over, and it did not succeed.
        if delete_failed:
            not_safely_gone = (
                "it is still running in Ray Serve. Keeping it tracked so it stays visible "
                "and can be stopped again"
            )
        elif build_cancel_unconfirmed:
            # The delete itself worked and the confirm window stayed clear — but the build
            # task behind this application was never confirmed finished, and the window cannot
            # outlast a wedged runtime_env install. If that task does reach ``serve.run``, the
            # application comes back; dropping the entry now is precisely what turns that
            # return into an orphan nothing lists. So the entry stays.
            #
            # WHAT THIS MESSAGE MUST NOT SAY is "stoppable". Keeping the entry makes a
            # re-creation VISIBLE, and that is all. It does not survive another stop: on a
            # second undeploy there is no deployment task left to cancel, so nothing can
            # re-wait the build task — the ObjectRef died with the submit frame that held it —
            # and the entry is dropped. An earlier version of this line promised
            # stoppability, which actively invited the one action that discards the very
            # tracking it was keeping. The remedy for a re-creation after that point is the
            # orphan sweep (`get_orphaned_applications`), which exists for exactly this: a
            # Serve application this worker does not list. So the message names it.
            not_safely_gone = (
                "the build task cancelled for it was never confirmed finished, so it may yet "
                "re-create the application after this delete. Keeping it tracked so such a "
                "re-creation is VISIBLE here rather than an orphan nobody can attribute. "
                "Stopping it again drops this entry, after which the orphan sweep is what "
                "reports a late re-creation"
            )
        else:
            not_safely_gone = None

        if not_safely_gone is not None and application_info is not None:
            application_info["auto_redeploy"] = False
            application_info.pop("stopping", None)
            # Keeping the entry is right, and `auto_redeploy` staying off is right. Together
            # they were also why nothing ever re-checked it: Ray Serve does eventually drop
            # such an application, and the entry then described a state that had stopped being
            # true. Measured on a live cluster: an UNHEALTHY entry with zero deployments 65
            # minutes after the delete, and a "marked as deployed but not found" warning every
            # ~4 s behind it.
            #
            # So mark it as awaiting Serve's confirmation. The marker is what SCOPES
            # reconciliation to stops that left something behind: an application that is merely
            # absent mid-build is never a candidate, which is how the exit below can exist
            # without untracking a deploy that is still coming up.
            #
            # ONLY for the failed-delete reason, and that restriction is load-bearing. The two
            # reasons keep the entry for DIFFERENT facts, and only one of them is a fact Ray
            # Serve can later settle:
            #
            # * `delete_failed` — the application is (or may still be) IN Ray Serve. Serve
            #   dropping it is therefore a real answer, and reconciling on that answer is the
            #   whole point of this change.
            # * `build_cancel_unconfirmed` — the delete SUCCEEDED and the confirm window stayed
            #   clear, so Serve already reports it absent. The entry is kept for something
            #   Serve cannot speak to at all: a build task that was never confirmed finished
            #   and may yet reach `serve.run`. None of the reconcile's guards can see that task
            #   — `_in_flight_deploys` covers only `deploy_app`'s own call, and
            #   `deployment_task` is set to None by its own `finally`. Marking this entry would
            #   therefore drop it after the tolerance and turn a late re-creation into an
            #   orphan nothing lists and `stop_app` refuses: strictly worse than the defect
            #   this change fixes. Its remedy stays the orphan sweep, as its branch says.
            #
            # AND THE TWO ARE NOT MUTUALLY EXCLUSIVE, which is why this needs both halves rather
            # than mirroring the if/elif above. `delete_failed` and `build_cancel_unconfirmed`
            # are computed independently, and the if/elif only decides which MESSAGE is reported
            # — `delete_failed` wins it. So a stop where the delete raised AND the build cancel
            # was never confirmed reports the delete reason while carrying BOTH risks. Keying the
            # marker on `delete_failed` alone marks exactly that case, and once Serve finishes
            # the slow delete the reconcile drops the entry while the wedged build task can
            # still re-create the application: the precise hazard the bullet above says the
            # marker must exclude, reached through the other door.
            #
            # It is not a corner either. The measured incident's delete failed on a 60 s timeout
            # for an application that could not be placed, and a build wedged in a runtime_env
            # install is likeliest in exactly those conditions.
            #
            # So the marker requires the delete to have failed AND the build cancel to have been
            # confirmed: Serve settling the application has to be the WHOLE of what is unknown.
            # IDENTITY-GUARDED, for exactly the reason the success path's pop is (below). A
            # deploy of this id can land WHILE this stop is still blocked in `serve.delete` —
            # measured at up to 60 s — because `deploy_app` takes `_deployment_lock` and this
            # path does not, and `deploy_app` does not consult `stopping`. Re-inserting this
            # stop's own dict then overwrites the NEW deployment's entry, and since this PR it
            # also marks it: the reconcile would read the OLD dict's `deployment_task` (None),
            # the new deploy has already left `_in_flight_deploys`, and a LIVE deployment whose
            # build is still coming up gets dropped after the tolerance. When it lands in Serve
            # nothing lists it.
            #
            # The overwrite predates this change; what this change would add is turning a
            # stale-but-visible entry into an invisible live application, which is the one
            # direction this whole row exists to prevent.
            #
            # IDENTITY, not presence, for the same reason as below: the replacement is a
            # different dict object, so `is` distinguishes "my entry is still here" from
            # "somebody else's entry is here now", and a bare `in` cannot.
            current_info = self._deployed_applications.get(application_id)
            if current_info is not None and current_info is not application_info:
                self.logger.info(
                    f"Application '{application_id}' was deployed again while this "
                    "undeployment was running, so its new tracking entry is left untouched "
                    "and this stop's own entry is discarded rather than reinstated."
                )
            else:
                if delete_failed and not build_cancel_unconfirmed:
                    application_info["stop_left_behind"] = True
                    # A marked entry starts its tolerance from ZERO.
                    #
                    # The absence count is keyed by application id, and the entry it was
                    # counting for is gone by the time a later stop marks a NEW dict under
                    # that id. The reconcile cannot clear it in between: a replacement dict
                    # carries no marker, so it is never a candidate there, and none of that
                    # loop's four clearing exits runs for the id however long the
                    # replacement lives healthily. So a leftover count survives any number
                    # of healthy sweeps and is inherited by the next failed stop of the same
                    # id — whose first absent report then reaches the tolerance at once.
                    #
                    # That is the dangerous direction: the delete has just FAILED, so the
                    # application may well still be in Serve, and one incomplete status
                    # report would drop a LIVE application's entry on the strength of
                    # absences counted for a different, already-dead entry.
                    #
                    # Here is the one place a marked entry is born, so here is where the
                    # count belongs to nobody yet.
                    self._stop_left_behind_absences().pop(application_id, None)
                self._deployed_applications[application_id] = application_info
            # "FAILED" is kept as the one greppable token for "this stop left something
            # behind", whichever of the two reasons it was: an operator and a log watcher
            # should not need to know the difference to find it.
            self.logger.error(
                f"Undeployment of application '{application_id}' FAILED: {not_safely_gone}."
            )
            return

        # Remove from internal tracking after all cleanup operations complete — but ONLY the
        # entry THIS undeploy was tearing down.
        #
        # A new deploy may legitimately reuse the id while the teardown is open, and because
        # the entry is now kept for the whole teardown (above), that deploy takes the update
        # path and REPLACES this dict with a fresh one carrying no `stopping` marker.
        # `_delete_and_confirm_absent` recognises exactly that and returns early, "leaving the
        # new deployment alone" — and then an unconditional pop here removed the NEW
        # deployment's entry, leaving its build task running behind an application the worker
        # no longer lists. That is this row's own defect, re-created by the teardown meant to
        # prevent it, and it is why the check is IDENTITY rather than presence: the
        # replacement is a different dict object, so `is` distinguishes "my entry is still
        # here" from "somebody else's entry is here now". A bare `in` cannot.
        current_info = self._deployed_applications.get(application_id)
        if current_info is not application_info:
            self.logger.info(
                f"Application '{application_id}' was deployed again while this undeployment "
                "was running, so its new tracking entry and state are left untouched."
            )
            return

        self._deployed_applications.pop(application_id, None)
        self._stopped_here |= {application_id}
        self._redeploy_backoff.pop(application_id, None)
        self._identity_warned.discard(application_id)
        self._missing_from_status.pop(application_id, None)
        self._deleted_pending_redeploy.discard(application_id)
        self.logger.info(f"Undeployment of application '{application_id}' completed.")

    def _project_replicas(self, replicas: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Pick the fields the dashboard needs from each ReplicaDetails entry.

        Keeps the payload small — `actor_id`, `worker_id`, `log_file_path`
        are intentionally dropped since the dashboard does not need them.
        """
        out = []
        for r in replicas or []:
            out.append(
                {
                    "replica_id": r.get("replica_id"),
                    "node_id": r.get("node_id"),
                    "node_ip": r.get("node_ip"),
                    "node_instance_id": r.get("node_instance_id"),
                    "state": r.get("state"),
                    "pid": r.get("pid"),
                    "start_time_s": r.get("start_time_s"),
                }
            )
        return out

    @staticmethod
    def _per_replica_ongoing_limit(
        deployment_name: str, deployment_info: Dict[str, Any]
    ) -> Optional[int]:
        """One replica's concurrent-request cap, as Ray Serve holds it.

        This is the ``@bioengine.app(max_ongoing_requests=...)`` the app author
        declared. The application's top-level ``max_ongoing_requests`` is a
        different limit under the same name — how many callers the proxy admits
        for the whole instance — so without this field a reader had no way to
        tell which of the two a number referred to, and the decorator's value
        was reported nowhere at all.

        None for the ProxyDeployment: the author writes no decorator on it (it
        is absent from the app spec and from the scaling map for the same
        reason), and its Serve-level cap is not the bound that governs client
        calls — the top-level field is.

        None, too, for anything non-integral. An unset field in a dumped
        ``DeploymentSchema`` is the ``DEFAULT.VALUE`` enum member, which is not
        JSON-serializable and would break the whole status payload over RPC.
        """
        if deployment_name == "ProxyDeployment":
            return None
        limit = (deployment_info.get("deployment_config") or {}).get(
            "max_ongoing_requests"
        )
        return limit if isinstance(limit, int) and not isinstance(limit, bool) else None

    async def _get_deployment_status(
        self,
        application_id: str,
        application_details: Dict[str, Any],
        n_previous_replica: int,
        logs_tail: int,
        deployment_logs_overrides: Optional[Dict[str, Dict[str, int]]] = None,
        death_causes: Optional[Dict[str, Any]] = None,
        death_cause_query_failed: bool = False,
    ) -> Dict[str, Dict[str, Any]]:
        overrides = deployment_logs_overrides or {}
        # Read once for the whole application. Never raises: a status this cannot
        # read leaves the capacities empty, and an empty capacity map reports no
        # shortfall rather than an invented one.
        try:
            node_capacities = self.ray_cluster.status["nodes"]
        except Exception:
            node_capacities = None
        if not isinstance(node_capacities, dict):
            node_capacities = None
        deployments_info = {}
        for deployment_name, deployment_info in (
            application_details.get("deployments") or {}
        ).items():
            replicas = self._project_replicas(deployment_info.get("replicas") or [])
            replica_states: Dict[str, int] = {}
            for r in replicas:
                state = r.get("state")
                if state:
                    replica_states[state] = replica_states.get(state, 0) + 1

            message = deployment_info.get("message", "")
            deployments_info[deployment_name] = {
                "status": deployment_info.get("status"),
                "message": message,
                # A deployment stuck on a placement and one mid-wake-up are both
                # UPSCALING at zero RUNNING replicas, and nothing a caller can read
                # tells them apart. Serve states the requirement in the message; the
                # cluster status states what a node could ever hold. Comparing those
                # two here means a caller does not have to.
                **describe_placement(message, node_capacities),
                "replica_states": replica_states,
                "replicas": replicas,
                "max_ongoing_requests": self._per_replica_ongoing_limit(
                    deployment_name, deployment_info
                ),
                "logs": None,
            }

            override = overrides.get(deployment_name) or {}
            this_tail = override.get("logs_tail", logs_tail)
            this_prev = override.get("n_previous_replica", n_previous_replica)
            try:
                deployment_logs = await self.ray_cluster.proxy_actor_handle.get_deployment_logs.remote(
                    application_id=application_id,
                    deployment_name=deployment_name,
                    n_previous_replica=this_prev,
                    tail=this_tail,
                    death_causes=death_causes,
                    death_cause_query_failed=death_cause_query_failed,
                )
                # The proxy returns the deliberate-stop COUNT alongside the replica entries.
                # Lift it OUT of that map before any consumer sees it: `logs` is contracted as
                # replica-id -> stream-dict and every consumer iterates it that way, so an int
                # sitting in there is not a cosmetic wart -- it crashed `bioengine apps status`
                # with `AttributeError: 'int' object has no attribute 'get'` for any deployment
                # that had ever been scaled down, which is most long-lived ones.
                #
                # Rebuilt rather than popped: `pop` mutates the dict the CALLER handed us.
                # Over RPC that dict is fresh each call so it never showed, but it made two
                # tests sharing one module-level fixture order-dependent -- the first to run
                # removed the key and the rest saw a map that had never had it. An input is
                # not ours to edit.
                if isinstance(deployment_logs, dict) and (
                    "_deliberately_stopped_replicas" in deployment_logs
                ):
                    deployments_info[deployment_name][
                        "deliberately_stopped_replicas"
                    ] = deployment_logs["_deliberately_stopped_replicas"]
                    deployment_logs = {
                        k: v
                        for k, v in deployment_logs.items()
                        if k != "_deliberately_stopped_replicas"
                    }
                if death_cause_query_failed:
                    # So "no deaths shown" cannot be read as "nothing died". The reader has
                    # to be able to tell an empty answer from an unanswered question.
                    deployments_info[deployment_name]["death_causes_unavailable"] = True
                deployments_info[deployment_name]["logs"] = deployment_logs
            except Exception as e:
                self.logger.error(
                    f"Error retrieving logs for application '{application_id}', deployment '{deployment_name}': {e}"
                )
                deployments_info[deployment_name]["logs"] = {
                    "error": f"Error retrieving logs: {str(e)}"
                }

        return deployments_info

    def _inject_admin_users(
        self, authorized_users: Dict[str, List[str]]
    ) -> Dict[str, List[str]]:
        """Inject admin users into non-public authorized_users rules and deduplicate.

        Mirrors the logic in AppBuilder.build(). Public rules ("*" in list) are
        left unchanged. Called during recovery to update live deployments.
        """
        result = {}
        for key, rule in authorized_users.items():
            rule = list(rule)
            if "*" not in rule and self.admin_users:
                for user in self.admin_users:
                    if user not in rule:
                        rule.append(user)
            seen: set = set()
            result[key] = [u for u in rule if not (u in seen or seen.add(u))]
        if "*" not in result and self.admin_users:
            seen = set()
            result["*"] = [
                u for u in self.admin_users if not (u in seen or seen.add(u))
            ]
        return result

    def _may_read_app_identity(
        self, context: Optional[Dict[str, Any]], application_id: str
    ) -> bool:
        """Whether this caller may see an application's roster, its deploy-time
        configuration and its replica logs.

        A worker admin may, and so may anyone named on the application's own
        ``authorized_users``. A "*" entry does not earn it: the wildcard
        authorizes *calling* the application, not reading who else may call it,
        and an app listing both "*" and named addresses would otherwise hand
        those addresses to every anonymous caller.

        Fails closed — a caller this cannot authorize, including one whose
        context is missing or malformed, gets the public projection.
        """
        info = self._deployed_applications.get(application_id) or {}
        rules = (info.get("authorized_users") or {}).values()
        for authorized_users in (self.admin_users, *rules):
            try:
                check_permissions(
                    context,
                    authorized_users,
                    resource_name=f"the access list of application '{application_id}'",
                    allow_wildcard=False,
                )
                return True
            except PermissionError:
                continue
        return False

    def _filter_secret_env_vars(
        self, application_env_vars: Dict[str, Dict[str, str]]
    ) -> Dict[str, Dict[str, str]]:
        """
        Filter out secret environment variables from application_env_vars.

        Secret environment variables are those that start with an underscore (_).
        They are replaced with "*****" to hide their values in status responses.
        The underscore prefix is removed from the key names, and all environment
        variables are sorted alphabetically.

        Args:
            application_env_vars: Dictionary of environment variables for each deployment class

        Returns:
            Filtered dictionary with secret values replaced with "*****", secret keys
            without underscore prefix, and all keys sorted alphabetically
        """
        filtered_env_vars = {}
        for deployment_class, env_vars in application_env_vars.items():
            # Process environment variables: remove _ prefix from secret vars and mask values
            processed_vars = {}
            for key, value in env_vars.items():
                if key.startswith("_"):
                    # Remove the underscore prefix and mask the value
                    new_key = key[1:]  # Remove first character (_)
                    processed_vars[new_key] = SECRET_MASK
                elif looks_like_secret(value):
                    # Credential-shaped value under an ordinary name. Mask it,
                    # but do NOT touch the key: there is no prefix to strip, and
                    # renaming it would make the status report disagree with
                    # what the caller actually passed.
                    processed_vars[key] = SECRET_MASK
                else:
                    processed_vars[key] = value

            # Sort alphabetically by key
            filtered_env_vars[deployment_class] = dict(sorted(processed_vars.items()))
        return filtered_env_vars

    async def _get_application_service_ids(
        self,
        application_id: str,
        check_max_age: float = _REGISTRATION_CHECK_MAX_AGE_S,
    ) -> Tuple[Dict[str, Optional[str]], Optional[bool]]:
        """Service ids to advertise for an app, and whether its proxy has
        registered them.

        Returns ``({websocket_service_id, webrtc_service_id}, registered)``.
        Both ids are ``None`` unless a proxy replica is alive and has not
        reported itself unregistered; ``registered`` is ``None`` when the proxy
        has never reported — see ``BioEngineProxyActor.get_service_registration``.
        """
        no_ids = {"websocket_service_id": None, "webrtc_service_id": None}
        # The proxy's Hypha client_id is derived deterministically from the
        # worker's client_id and a hash of application_id (see
        # bioengine.apps.proxy_deployment.ProxyDeployment.__init__). The URL
        # is therefore stable across ProxyDeployment restarts and doesn't
        # need the live replica_tag; we still gate on "is a replica alive"
        # so the dashboard doesn't advertise a URL that would 404 right now.
        replica_ids = await _read_proxy_actor(
            self.ray_cluster,
            self.ray_cluster.proxy_actor_handle.get_deployment_replicas.remote(
                application_id=application_id,
                deployment_name="ProxyDeployment",
            ),
        )
        if not replica_ids:
            self._forget_registration_check(application_id)
            return no_ids, None

        # A live proxy replica is a precondition for registration, not proof of
        # it: the replica reports healthy to Ray while it waits for its siblings
        # to come up, and only registers with Hypha afterwards. Advertising the
        # id in between hands out an address that does not resolve yet.
        registered = None
        try:
            registered = await _read_proxy_actor(
                self.ray_cluster,
                self.ray_cluster.proxy_actor_handle.get_service_registration.remote(
                    application_id
                ),
            )
        except Exception as exc:
            self.logger.debug(
                f"Could not read service registration for '{application_id}': {exc}"
            )
        if registered is False:
            # Deregistered on purpose (the sibling gate) or not registered yet:
            # nothing to check, and an older check no longer describes it.
            self._forget_registration_check(application_id)
            return no_ids, False

        ids = self._derive_service_ids(application_id)

        # The self-report is what the proxy last wrote, not what Hypha holds. Ask
        # Hypha. Only an ANSWER overrides the self-report: PRESENT makes it True,
        # ABSENT makes it False and withholds the ids exactly as a False
        # self-report does. A check that was not answered leaves the self-report
        # standing, and says so in service_registration_check rather than
        # guessing.
        check = await self._check_service_registration(
            application_id,
            ids["websocket_service_id"],
            max_age=check_max_age,
        )
        if check["verdict"] == RegistrationVerdict.ABSENT.value:
            return no_ids, False
        if check["verdict"] == RegistrationVerdict.PRESENT.value:
            registered = True
        return ids, registered

    async def _check_service_registration(
        self, application_id: str, service_id: str, *, max_age: float
    ) -> Dict[str, Any]:
        """Ask Hypha, over the WORKER's connection, whether ``service_id`` exists.

        Returns this app's check record: ``verdict`` (a ``RegistrationVerdict``
        value), ``checked_at``, ``consecutive_absent``, ``first_absent_at`` and
        ``nudged_at``. A record younger than ``max_age`` for the same service id
        is returned without asking again.

        The worker's connection is deliberately not the proxy's: a proxy whose
        own client is wedged or evicted is the case being caught, and asking
        through that client would report its view back to itself.
        """
        checks = self.__dict__.setdefault("_registration_checks", {})
        previous = checks.get(application_id)
        if previous is not None and previous.get("service_id") != service_id:
            # A different address (an app re-deployed under another worker client
            # id) starts a fresh history; an old absence is not this one's.
            previous = None
        now = time.time()
        if previous is not None and now - previous["checked_at"] < max_age:
            return previous

        verdict, error, _ = await verify_registration(
            lambda: self.server.get_service_info(service_id),
            timeout=_REGISTRATION_CHECK_TIMEOUT_S,
        )
        previous = previous or {}
        absent = verdict is RegistrationVerdict.ABSENT
        record = {
            "service_id": service_id,
            "verdict": verdict.value,
            "checked_at": now,
            "consecutive_absent": (
                previous.get("consecutive_absent", 0) + 1 if absent else 0
            ),
            "first_absent_at": (
                (previous.get("first_absent_at") or now) if absent else None
            ),
            "nudged_at": previous.get("nudged_at") if absent else None,
        }
        checks[application_id] = record

        if absent and record["consecutive_absent"] == 1:
            self.logger.warning(
                f"Hypha reports the service of application '{application_id}' is "
                f"NOT registered ('{service_id}'), although its proxy replica is "
                f"alive. Reporting service_registered False until Hypha says "
                f"otherwise: {error}"
            )
        elif not absent and previous.get("consecutive_absent"):
            self.logger.info(
                f"Hypha reports the service of application '{application_id}' as "
                f"{verdict.value} again, after {previous['consecutive_absent']} "
                f"consecutive 'not registered' answers."
            )
        if not verdict.is_answer:
            self.logger.debug(
                f"Registration check for '{application_id}' got no answer "
                f"({verdict.value}): {type(error).__name__}: {error}"
            )
        return record

    def _registration_check_summary(
        self, application_id: str
    ) -> Optional[Dict[str, Any]]:
        """The public part of the last registration check, or None if none ran."""
        record = self.__dict__.get("_registration_checks", {}).get(application_id)
        if record is None:
            return None
        return {
            "verdict": record["verdict"],
            "checked_at": record["checked_at"],
            "consecutive_absent": record["consecutive_absent"],
        }

    async def _check_proxy_registrations(self) -> None:
        """Re-check every running app against Hypha; ask a proxy to re-register
        once Hypha has said "not found" for long enough.

        Runs on every monitor tick but asks Hypha at most once per
        ``_REGISTRATION_CHECK_INTERVAL_S`` per app. Never raises: a failure here
        must not stop the monitor's redeploy sweep.
        """
        app_ids = []
        for app_id, info in list(self._deployed_applications.items()):
            deployed = info.get("is_deployed") if isinstance(info, dict) else None
            if deployed is not None and deployed.is_set():
                app_ids.append(app_id)
        # Forget apps that are no longer tracked.
        checks = self.__dict__.setdefault("_registration_checks", {})
        for stale in set(checks) - set(app_ids):
            checks.pop(stale, None)
        if not app_ids:
            return

        async def one(app_id: str) -> None:
            try:
                await self._resolve_registration_for_monitor(app_id)
            except Exception as exc:
                self.logger.debug(
                    f"Registration check for '{app_id}' failed: "
                    f"{type(exc).__name__}: {exc}"
                )

        await asyncio.gather(*(one(app_id) for app_id in app_ids))

    async def _resolve_registration_for_monitor(self, application_id: str) -> None:
        # The same path a status read takes, with the monitor's interval as the
        # reuse bound, so the two can never disagree on what was asked.
        await self._get_application_service_ids(
            application_id, check_max_age=_REGISTRATION_CHECK_INTERVAL_S
        )
        record = self.__dict__.get("_registration_checks", {}).get(application_id)
        if record is None:
            return
        now = time.time()
        if (
            record["verdict"] == RegistrationVerdict.ABSENT.value
            and record["consecutive_absent"] >= _REGISTRATION_NUDGE_AFTER_ABSENT
            and now - record["first_absent_at"] >= _REGISTRATION_NUDGE_MIN_ABSENT_S
            and (
                record["nudged_at"] is None
                or now - record["nudged_at"] >= _REGISTRATION_NUDGE_COOLDOWN_S
            )
        ):
            record["nudged_at"] = now
            await self._nudge_proxy_reregistration(application_id, record)

    def _forget_registration_check(self, application_id: str) -> None:
        self.__dict__.get("_registration_checks", {}).pop(application_id, None)

    def _derive_service_ids(self, application_id: str) -> Dict[str, str]:
        """The proxy's service ids. Derived, never looked up.

        For a recovered app, the ProxyDeployment is still registered under the
        previous worker's client_id — advertise the URL that is actually serving
        right now (not the URL that a fresh deploy under THIS worker would
        produce). The client_id mismatch is surfaced separately via
        deployed_by_worker_client_id.
        """
        workspace = self.server.config.workspace
        info = self._deployed_applications.get(application_id, {})
        base_worker_client_id = (
            info.get("deployed_by_worker_client_id") or self.server.config.client_id
        )
        app_hash = hashlib.sha1(application_id.encode("utf-8")).hexdigest()[:8]
        proxy_client_id = f"{base_worker_client_id}-{app_hash}"
        return {
            "websocket_service_id": f"{workspace}/{proxy_client_id}:{application_id}",
            "webrtc_service_id": f"{workspace}/{proxy_client_id}:{application_id}-rtc",
        }

    async def _nudge_proxy_reregistration(
        self, application_id: str, record: Dict[str, Any]
    ) -> None:
        """Ask the app's proxy to rebuild its Hypha client and register again."""
        absent_for = time.time() - record["first_absent_at"]
        self.logger.warning(
            f"Hypha has reported the service of application '{application_id}' as "
            f"NOT registered {record['consecutive_absent']} times over "
            f"{absent_for:.0f}s while its proxy replica is alive; asking the proxy "
            f"to rebuild its Hypha connection and register again."
        )
        try:
            handle = await self.ray_cluster.call_with_reconnect(
                serve.get_app_handle, application_id
            )
            await asyncio.wait_for(
                handle.request_reregistration.remote(
                    f"the worker's check found '{record['service_id']}' absent "
                    f"{record['consecutive_absent']} times over {absent_for:.0f}s"
                ),
                timeout=10.0,
            )
        except Exception as exc:
            # A RayTaskError's text carries the replica's whole traceback, so
            # only its last line is logged, once per cooldown.
            text = str(exc)
            if _PROXY_LACKS_REREGISTRATION in text:
                self.logger.warning(
                    f"The proxy of '{application_id}' cannot re-register: it was "
                    f"deployed by a worker that predates the re-registration request. "
                    f"Its service "
                    f"stays unreachable until the app is redeployed."
                )
                return
            self.logger.error(
                f"Could not ask the proxy of '{application_id}' to re-register "
                f"({type(exc).__name__}: {_last_line(text)}). Its service stays "
                f"unreachable; the next request is in {_REGISTRATION_NUDGE_COOLDOWN_S:.0f}s."
            )

    async def _verify_running_identities(
        self,
        application_id: str,
        application_details: Dict[str, Any],
        expected_version: str,
    ) -> Tuple[Optional[str], Optional[bool], Optional[bool]]:
        """Cross-reference each live replica's baked identity against the
        deployed version, entirely off the data plane.

        Each replica pushes its baked identity to the ``BioEngineProxyActor`` at
        init; this reads that cache (one out-of-band call) and matches it to the
        RUNNING replicas the Serve controller reports in ``application_details``.
        Ray Serve can keep an old replica serving after a version bump (an
        in-place update with no surge headroom) — a reused replica of ANY user
        deployment reports its *baked* stale version here, so the worker can
        detect and force a real restart without ever issuing an in-band request.

        Returns ``(running_version, version_verified, code_verified)``: the entry
        deployment's running replica version, whether every live replica booted
        the expected version, and whether every live replica booted the expected
        source content. Notes in ``published_files_changed`` of the application whether
        a part runs from its copy, see ``bioengine._app.replica_init``. Each is ``None`` when it can't be determined, so the
        caller never acts on partial data.

        ``code_verified`` catches the case a version string cannot: the same
        version re-staged with different files. It is reported only — a false
        value never triggers a delete, because a systematic hash disagreement
        would turn the monitor's self-heal into a redeploy loop on a healthy app.

        A recovered app carries no ``built_app``, but the entry deployment is
        named from ``entry_deployment_name``, which the deploy and the adoption
        paths both store — so an app that survived a worker restart is verified
        and reports its running version like any other.
        """
        info = self._deployed_applications.get(application_id) or {}
        expected_signature = info.get("source_signature")
        entry_name = info.get("entry_deployment_name")
        info["published_files_changed"] = None
        try:
            identities = await _read_proxy_actor(
                self.ray_cluster,
                self.ray_cluster.proxy_actor_handle.get_replica_identities.remote(
                    application_id
                ),
            )
        except Exception as exc:
            self.logger.debug(
                f"Could not read replica identities for '{application_id}': {exc}"
            )
            return None, None, None

        running_version = None
        verified = True
        code_verified = None
        checked = 0
        for deployment_name, deployment_info in (
            application_details.get("deployments") or {}
        ).items():
            dep_identities = identities.get(deployment_name, {})
            for replica in deployment_info.get("replicas") or []:
                if replica.get("state") != "RUNNING":
                    continue
                ident = dep_identities.get(replica.get("replica_id"))
                if ident is None:
                    continue
                checked += 1
                if ident.get("version") != expected_version:
                    verified = False
                changed = ident.get("published_files_changed")
                if changed is not None:  # A part of an older worker does not say.
                    info["published_files_changed"] = (
                        changed or info["published_files_changed"] or False
                    )
                running_hash = ident.get("code_hash")
                if expected_signature is not None and running_hash is not None:
                    code_verified = (running_hash == expected_signature) and (
                        code_verified is not False
                    )
                if deployment_name == entry_name and running_version is None:
                    running_version = ident.get("version")
        if not checked:
            return running_version, None, None
        return running_version, verified, code_verified

    _ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
    _EXCEPTION_LINE = re.compile(r"^[\w.]*(?:Error|Exception)(?::|$)")
    _INSTALL_LIMIT = re.compile(r"within the timeout of (\d+) seconds")

    @classmethod
    def _failed_deployment_cause(
        cls, message: str, max_chars: int = 300, install_limit: Any = None
    ) -> str:
        """The one line of a failing deployment's message that names the cause.

        Serve's message for a deployment that failed to start is a summary line
        followed by a traceback, and the cause is the exception it ends with --
        thousands of characters in. The last exception line is taken; failing
        that, the last non-empty line. An installation that Ray has ended at its limit
        ends with a bare "TimeoutError", so that one is said in words.
        """
        if limit := cls._INSTALL_LIMIT.search(message or ""):
            more_time = (
                "The worker's option --runtime-env-setup-timeout-seconds allows more time"
                if int(limit[1]) == install_limit
                else "The application itself sets this limit, in its ray_actor_options"
            )
            return (
                f"its packages were not installed within {limit[1]} s. Ray then removes "
                f"them and starts from nothing. {more_time}"
            )
        lines = [
            line.strip()
            for line in cls._ANSI_ESCAPE.sub("", message or "").splitlines()
            if line.strip()
        ]
        if not lines:
            return ""
        cause = next(
            (line for line in reversed(lines) if cls._EXCEPTION_LINE.match(line)),
            lines[-1],
        )
        if len(cause) > max_chars:
            cause = cause[: max_chars - 1] + "…"
        return cause

    @classmethod
    def _with_failed_deployment_causes(
        cls,
        message: str,
        deployments: Dict[str, Any],
        again: bool = False,
        install_limit: Any = None,
    ) -> str:
        """Append each failing deployment's cause to a DEPLOY_FAILED message.

        Ray Serve's application-level message for DEPLOY_FAILED only names the
        deployments ("Failed to update the deployments ['EntryApp']."); the cause,
        such as a token that cannot open a Hypha connection, sits one level down in
        ``deployments.<name>.message``, at the end of a traceback. A caller or
        dashboard that reads the top-level message alone sees no cause and guesses
        one. The full message stays where it was.

        An application that is deployed again after its packages were not installed in
        time shows that cause too: until the next try has ended, nothing else says it.
        """
        causes = []
        for name, info in (deployments or {}).items():
            if not isinstance(info, dict):
                continue
            if info.get("status") not in ("DEPLOY_FAILED", "UNHEALTHY"):
                continue
            if again and not cls._INSTALL_LIMIT.search(info.get("message") or ""):
                continue
            cause = cls._failed_deployment_cause(
                info.get("message") or "", install_limit=install_limit
            )
            if not cause or cause in (message or ""):
                continue
            causes.append(f"{name}: {cause}")
        if not causes:
            return message
        return (f"{message} " if message else "") + "Cause: " + " | ".join(causes)

    @staticmethod
    def _with_slow_installations(
        message: str, deployments: Dict[str, Any], waited: float, limit: int
    ) -> str:
        """Say that parts wait for longer than their packages may take to install.

        Ray tries an installation three times, each until the limit, before it tells Serve
        that it failed. With a limit of an hour the status would be silent for three.
        """
        if waited <= limit:
            return message
        slow = [
            name
            for name, info in (deployments or {}).items()
            if isinstance(info, dict)
            and "runtime environment to be installed" in (info.get("message") or "")
        ]
        if not slow:
            return message
        return (f"{message} " if message else "") + (
            f"{', '.join(slow)}: not started after {round(waited / 60)} min. If the packages "
            f"are still being installed, the limit of {limit} s was reached, unless the "
            "application sets one of its own: Ray removes them and starts from nothing, "
            "three times in all. The worker's option --runtime-env-setup-timeout-seconds "
            "allows more time."
        )

    async def _get_app_status(
        self,
        application_id: str,
        instance_details: Dict[str, Any],
        n_previous_replica: int,
        logs_tail: int,
        deployment_logs_overrides: Optional[Dict[str, Dict[str, int]]] = None,
        death_causes: Optional[Dict[str, Any]] = None,
        death_cause_query_failed: bool = False,
    ) -> Dict[str, Any]:
        """
        Application States: [NOT_STARTED, DEPLOYING, DEPLOY_FAILED, RUNNING, UNHEALTHY, DELETING]
        Deployment States: [UPDATING, HEALTHY, UNHEALTHY, UPSCALING, DOWNSCALING]
        Replica States: [STARTING, UPDATING, RECOVERING, RUNNING, STOPPING, PENDING_MIGRATION]
        """
        # Check if application is in tracked applications
        if application_id not in self._deployed_applications:
            # A deploy that is still inside app_builder.build() is tracked nowhere else, and
            # that build window is the ONLY one in which a caller's deploy_app RPC can time
            # out -- registration happens after the build returns. Saying NOT_RUNNING here,
            # with an invitation to call deploy_app, is what sends a timed-out caller into a
            # second build racing the first.
            #
            # Read without taking _deployment_lock: deploy_app holds that lock across the
            # whole build, so acquiring it here would block every status call for as long as
            # a deploy takes. A set membership test does not await, so it cannot observe a
            # half-applied change.
            if application_id in self._in_flight_deploys():
                return {
                    "status": "DEPLOYING",
                    "message": (
                        f"Application '{application_id}' is still being built. It is not "
                        "registered yet, which is why it does not appear in the application "
                        "list. Do NOT call deploy_app again for this application_id: a "
                        "second call would start a second build of the same application. A "
                        "timeout from deploy_app does not mean the deploy failed. Re-read "
                        "this status instead."
                    ),
                }
            # Application is not running, return simplified status
            return {
                "status": "NOT_RUNNING",
                "message": f"Application '{application_id}' is not currently deployed. "
                f"To deploy this application, call deploy_app(application_id='{application_id}', ...) "
                f"with the appropriate artifact_id and parameters.",
            }

        # Get application info from tracked applications
        application_info = self._deployed_applications[application_id]
        application_details = (instance_details.get("applications") or {}).get(
            application_id
        )

        # A living worker that has deployed this application after this one. Of the version
        # here, nothing runs any more.
        handed_over_to = application_info.get("handed_over_to")
        version = application_info["version"]
        version_kept = application_info.get("version_kept")
        # A claim for a stop names no version.
        version = (handed_over_to or version_kept or {}).get("version") or version
        if handed_over_to and handed_over_to.get("former"):
            handed_over_to = None  # An earlier process of this worker, not another one.

        if application_details:
            status = application_details.get("status")
            message = application_details.get("message", "")

            # An UPDATE is building while the old version still serves. Serve's status is
            # TRUE here -- the application really is RUNNING at the old version -- so it is
            # left alone: reporting DEPLOYING over a serving application would read as "not
            # serving" and would replace a fact the caller needs with a different one. What
            # was missing is that an update is in flight at all, so that is added to the
            # message, naming both versions. Without it a caller whose update RPC timed out
            # cannot tell a running update from one that never started.
            if application_id in self._in_flight_deploys():
                updating_to = self._in_flight_deploys().get(application_id) or "latest"
                running_now = application_info.get("version") or "unknown"
                message = (f"{message} " if message else "") + (
                    f"An update to version {updating_to} is in progress; the running "
                    f"version is {running_now}. A timeout from deploy_app does not mean "
                    f"the update failed -- re-read this status rather than calling "
                    f"deploy_app again."
                )

            deployments = await self._get_deployment_status(
                application_id=application_id,
                application_details=application_details,
                n_previous_replica=n_previous_replica,
                logs_tail=logs_tail,
                deployment_logs_overrides=deployment_logs_overrides,
                death_causes=death_causes,
                death_cause_query_failed=death_cause_query_failed,
            )
            if status in ("DEPLOY_FAILED", "DEPLOYING"):
                limit = self.ray_cluster.runtime_env_setup_timeout_seconds
                message = self._with_failed_deployment_causes(
                    message,
                    deployments,
                    again=status == "DEPLOYING",
                    install_limit=limit,
                )
                if status == "DEPLOYING":
                    now = time.time()
                    waited = now - (application_info.get("submitted_at") or now)
                    message = self._with_slow_installations(
                        message, deployments, waited, limit
                    )
        else:
            if application_info["is_deployed"].is_set() and handed_over_to:
                status = "DEPLOYING"
                message = f"Application '{application_id}' is not in Ray Serve."
            elif application_info["is_deployed"].is_set():
                status = "UNHEALTHY"
                message = f"Application '{application_id}' is marked as deployed but not found in Ray Serve status."
                if application_id in self._in_flight_deploys():
                    # An update is building and Ray Serve has gone quiet about the old
                    # application. UNHEALTHY is still the honest status -- the worker does
                    # believe it is deployed and Serve cannot see it -- but without naming
                    # the update a caller reads a fault where there is a deployment in
                    # progress, and this is the one window where the field alone was the
                    # only hint.
                    message = (
                        f"{message} An update to version "
                        f"{self._in_flight_deploys()[application_id]} is in progress, so "
                        "this may be the deployment replacing it rather than a fault. A "
                        "timeout from deploy_app does not mean the update failed."
                    )
                self.logger.warning(
                    f"Application '{application_id}' for artifact '{application_info['artifact_id']}' "
                    "is marked as deployed but not found in Ray Serve status."
                )
            elif (
                application_info.get("deployment_task") is not None
                and not application_info["deployment_task"].done()
            ):
                # A build task is RUNNING and Ray Serve has no details for the application
                # yet. Reporting NOT_STARTED here is a falsehood a caller acts on: deploy_app
                # can hand back an RPC timeout while the deployment goes on to SUCCEED, and
                # this call is the caller's only way to find out which happened. Worse, the
                # NOT_STARTED message says the application "has not been deployed yet", which
                # invites a retry -- and a second deploy racing the first is what leaves an
                # application running in Serve that the worker no longer tracks.
                # DEPLOYING is Ray Serve's own ApplicationStatus value, and this method
                # already passes it straight through whenever Serve reports it (see the
                # `if application_details:` branch above). It is reused here for the window
                # where Serve has no details yet but this worker knows a deployment task is
                # running, so no value new to callers appears on this field.
                status = "DEPLOYING"
                shortfall = application_info.get("resource_shortfall")
                if shortfall:
                    # Do NOT tell the caller to wait for this to finish. An application whose
                    # replicas no single node can hold is not rejected -- the worker proceeds
                    # on the assumption that autoscaling will add a bigger node, and if none
                    # arrives the application stays here. Naming the shortfall is the only way
                    # the caller can tell "still working" from "waiting for a node that may
                    # never come".
                    message = (
                        f"Application '{application_id}' is being deployed, but the cluster "
                        f"could not satisfy its request: {shortfall}. This may never resolve "
                        "on its own -- it needs a node that fits or a smaller request. Do not "
                        "call deploy_app again; that would start a second deployment of the "
                        "same application."
                    )
                else:
                    message = (
                        f"Application '{application_id}' is being deployed and Ray Serve has "
                        "no status for it yet. A timeout from deploy_app does not mean the "
                        "deploy failed. Re-read this status rather than calling deploy_app "
                        "again, which would start a second deployment of the same "
                        "application."
                    )
            elif application_id in self._in_flight_deploys():
                # The delete-to-redeploy window of an UPDATE: the old deployment task has
                # been cancelled and nulled, is_deployed has been cleared, and Ray Serve has
                # no details yet -- so without this the status would read NOT_STARTED, "has
                # not been deployed yet", for an application that IS deployed and is being
                # updated. Never say that about an id this worker is actively building.
                status = "DEPLOYING"
                updating_to = self._in_flight_deploys().get(application_id) or "latest"
                message = (
                    f"Application '{application_id}' is mid-deployment: an update to "
                    f"version {updating_to} is being applied and Ray Serve has no status "
                    f"for it yet. A timeout from deploy_app does not mean the update "
                    f"failed. Re-read this status rather than calling deploy_app again, "
                    f"which would start a second deployment of the same application."
                )
            else:
                status = "NOT_STARTED"
                message = f"Application '{application_id}' has not been deployed yet."
            deployments = {}

        service_ids, service_registered = await self._get_application_service_ids(
            application_id
        )
        self_registration = await self._reported_self_registration(application_id)

        app_actor = None
        with contextlib.suppress(Exception):
            app_actor = await self._proxy_actor_for(application_info)
        token_issued_at = await self._reported_token_issued_at(
            application_id,
            application_info.get("proxy_service_token_issued_at"),
            app_actor,
        )

        # Report what the replicas actually loaded, not just the requested
        # version — a stale reused replica reads as "healthy" otherwise.
        # ``running_version`` shows the entry replica's baked version;
        # ``version_verified`` reflects every live replica that reported an
        # identity (a reused replica of any deployment, not just the entry,
        # counts as unverified; a RUNNING replica whose identity could not be
        # read is skipped rather than held against it), and
        # ``code_verified`` does the same for the source content, catching a
        # re-staged version the version string alone cannot. All are None when
        # they can't be determined.
        running_version = None
        version_verified = None
        code_verified = None
        if status == "RUNNING":
            (
                running_version,
                version_verified,
                code_verified,
            ) = await self._verify_running_identities(
                application_id, application_details, version
            )
        files_changed = None
        refused = application_info.get("files_refused")
        if status == "RUNNING":
            files_changed = application_info.get("published_files_changed")
        elif not application_details and refused:
            files_changed = True
            message = (f"{message} " if message else "") + (
                f"The last try to deploy it failed: {refused}"
            )
        elif any(
            FILES_ARE_OTHERS in str(info.get("message"))
            for info in deployments.values()
            if isinstance(info, dict)
        ):
            files_changed = True
        if files_changed and status == "RUNNING":
            message = (f"{message} " if message else "") + (
                "The published files of this version have changed since the deployment; "
                "the application runs from its own copy. If the change is wanted, deploy "
                "it again."
            )
        if version_kept:
            code_verified = None
            message = (f"{message} " if message else "") + (
                f"Version '{version}' was deployed by the worker "
                f"'{version_kept['client_id']}', which gives no sign of life. If that "
                f"stays so, this worker puts its own version "
                f"'{application_info['version']}' back."
            )
        if handed_over_to:
            code_verified = None  # Only that worker knows the source it deployed.
            message = (f"{message} " if message else "") + (
                f"The worker '{handed_over_to['client_id']}' is stopping the application."
                if handed_over_to["action"] == "stop"
                else f"The worker '{handed_over_to['client_id']}' has deployed version "
                f"'{version}' since, and looks after the application now."
            )
        token_note = _token_note(application_info)
        if token_note:
            message = (f"{message} " if message else "") + token_note

        # The version a worker restart would restore. Differs from ``version``
        # only when the app was rolled out over the API without updating the
        # worker's startup_applications config; None when it isn't pinned.
        pinned_version = self._get_startup_version_pin(
            application_id, application_info["artifact_id"]
        )

        # Build static site URL with runtime config params so the frontend
        # knows which Hypha server and service to connect to.
        base_static_url = application_info.get("static_site_url")
        static_site_url = None
        if base_static_url and service_ids["websocket_service_id"]:
            server_url = self.server.config.public_base_url
            params = (
                f"server={server_url}"
                f"&ws_service_id={service_ids['websocket_service_id']}"
                f"&webrtc_service_id={service_ids['webrtc_service_id']}"
            )
            static_site_url = f"{base_static_url}?{params}"

        if status == "DEPLOYING":
            note = slurm_wait_note(getattr(self.ray_cluster, "_last_slurm_jobs", None))
            message = " ".join(text for text in (message, note) if text)

        return {
            "display_name": application_info["display_name"],
            "description": application_info["description"],
            "artifact_id": application_info["artifact_id"],
            "version": version or "latest",
            "running_version": running_version,
            "version_verified": version_verified,
            "code_verified": code_verified,
            # True: the published files of this version are not those of the deployment any
            # more, seen by a part that has started since. None if no part can say it.
            "published_files_changed": files_changed,
            "pinned_version": pinned_version,
            "recovered_app": application_info["recovered_app"],
            # The version an in-flight deploy is heading for, or None when no deploy for
            # this application is mid-build. Never None while one IS in flight: a caller
            # that named no version reads "latest", so this field alone answers "is a
            # deploy in flight, and what is it heading for". The caller cannot derive it --
            # `version` above is what is RUNNING, still the old one during an update.
            "updating_to_version": self._in_flight_deploys().get(application_id),
            # The worker that has deployed this application since, None if this one did.
            # `version` is then the one that worker has deployed.
            "handed_over_to": handed_over_to and handed_over_to["client_id"],
            "status": status,
            "message": message,
            "deployments": deployments,
            "application_kwargs": application_info["application_kwargs"],
            "application_env_vars": self._filter_secret_env_vars(
                application_info["application_env_vars"]
            ),
            "gpu_enabled": not application_info["disable_gpu"],
            "application_resources": application_info["application_resources"],
            # Non-None only when no node had room at deploy time and the worker
            # proceeded anyway on the autoscaling assumption. That state has no
            # failure status and the app's own service never registers, so this
            # is the only surface a caller has for it. ``.get`` because a
            # recovered app's state dict predates the field.
            "resource_shortfall": application_info.get("resource_shortfall"),
            "authorized_users": application_info["authorized_users"],
            "available_methods": application_info["available_methods"],
            "max_ongoing_requests": application_info["max_ongoing_requests"],
            "scaling": dict(application_info.get("scaling") or {}),
            "static_site_url": static_site_url,
            "service_ids": service_ids,
            # None while the proxy has never reported, so a client can tell
            # "not registered yet" from "this worker cannot tell".
            "service_registered": service_registered,
            # How the value above was established. None when no check ran (no live
            # proxy replica, or the proxy itself reported unregistered). Otherwise
            # verdict is Hypha's answer to the worker: "present" / "absent" are
            # answers and decide service_registered; "unanswered" / "unreachable"
            # mean Hypha could not be asked, so service_registered above is still
            # only the proxy's self-report.
            "service_registration_check": self._registration_check_summary(
                application_id
            ),
            # What the APP says about the registration IT owns, which is a
            # different registration from `service_registered` above. None means
            # NEVER REPORTED and is the normal answer for every app that does
            # not register a service of its own — it is not a problem and must
            # not be rendered as one. Purely diagnostic: nothing in the worker
            # acts on it, deliberately.
            "self_registration": self_registration,
            "start_time": application_info["started_at"],
            "last_updated_at": application_info["last_updated_at"],
            "last_updated_by": application_info["last_updated_by"],
            "auto_redeploy": application_info["auto_redeploy"],
            # None while the app is healthy or still being retried; a timestamp
            # once the worker has STOPPED retrying it after
            # _REDEPLOY_MAX_ATTEMPTS consecutive failures. A caller cannot infer
            # this from `status` alone: DEPLOY_FAILED reads the same whether a
            # redeploy is due in nine minutes or will never come again, and that
            # ambiguity is what let a dead app sit unnoticed for 19 hours.
            "auto_redeploy_exhausted_at": application_info.get(
                "auto_redeploy_exhausted_at"
            ),
            "deployed_by_worker_client_id": application_info.get(
                "deployed_by_worker_client_id"
            ),
            # The serving replica's own figure when it has reported one, because
            # the proxy renews its token and the deploy-time value then
            # describes a token that no longer exists. Reporting the stale one
            # would make a renewed app read as nearly expired and page a
            # watcher that is working correctly.
            "proxy_service_token_issued_at": token_issued_at,
            "proxy_service_token_ttl_seconds": application_info.get(
                "proxy_service_token_ttl_seconds"
            ),
            # Derived so a watcher does not reimplement the arithmetic, and so
            # "this app is about to fail Hypha registration" is readable rather
            # than inferable. Negative once expired. None when either input is
            # missing, which is the case for an app deployed before these were
            # recorded.
            "proxy_service_token_expires_in_seconds": _token_expires_in_seconds(
                token_issued_at,
                application_info.get("proxy_service_token_ttl_seconds"),
            ),
        }

    async def _reported_self_registration(
        self, application_id: str
    ) -> Optional[Dict[str, Any]]:
        """What the app last said about the registration IT owns, if it said anything.

        Purely diagnostic. Nothing in the worker acts on it, and that is the
        whole design: an app whose own Hypha registration has been reaped
        server-side keeps serving its RPC surface, and the only lever Ray Serve
        has is replica replacement, which does not recreate the record and does
        remove the surface the fault is diagnosed with. So the app repairs it in
        place and reports here, rather than failing its health check.

        ``None`` means NEVER REPORTED, which is the normal and correct answer
        for every app that does not register a service of its own — which today
        is all of them but one. It is not evidence of a problem, and a reader
        that renders a missing record as a fault will mark the whole fleet
        broken. Any failure to read also answers ``None``: this is advisory, and
        a status call must not fail because a diagnostic was unavailable.
        """
        try:
            return await _read_proxy_actor(
                self.ray_cluster,
                self.ray_cluster.proxy_actor_handle.get_app_self_registration.remote(
                    application_id
                ),
            )
        except Exception as exc:
            self.logger.debug(
                f"Could not read the self-reported registration for "
                f"'{application_id}': {exc}"
            )
            return None

    async def _reported_token_issued_at(
        self, application_id: str, deployed_at: Optional[float], handle: Any = None
    ) -> Optional[float]:
        """The serving replica's token issue time, falling back to deploy time.

        The proxy renews its own token, so the deploy-time value describes a
        token that may no longer exist. Preferring the replica's report is what
        keeps ``proxy_service_token_expires_in_seconds`` describing the token
        actually in use — otherwise a renewed app reads as nearly expired and
        pages a watcher that is behaving correctly.

        Advisory: any failure, or a replica too old to send the field, falls
        back to the deploy-time value. That is stale rather than wrong — it
        under-states the remaining life, which errs toward alerting.
        """
        try:
            handle = handle or self.ray_cluster.proxy_actor_handle
            reported = await _read_proxy_actor(
                self.ray_cluster,
                handle.get_reported_token_issued_at.remote(application_id),
            )
        except Exception as exc:
            self.logger.debug(
                f"Could not read the reported token issue time for "
                f"'{application_id}': {exc}"
            )
            return deployed_at
        return deployed_at if reported is None else reported

    async def _resolve_artifact_manager_proxy(self, *, grace_s: float = 0.0) -> Any:
        """Resolve ``public/artifact-manager``, tolerating a transient Hypha gap.

        ``grace_s`` defaults to **0**, i.e. one attempt and fail. The grace is opt-in
        per call because this method is NOT boot-only: ``complete_initialization`` runs
        on every reconnect, including the running worker's registration repair, and that
        caller has a 15 s budget for a whole monitoring pass. Waiting 300 s there stalled
        every later step in the tick, staled the 120 s heartbeat so the host census aged
        the worker out, and pushed the repair past the condemn threshold on its FIRST
        attempt. Defaulting to 0 means a caller that has not thought about it gets the
        fail-fast behaviour rather than the 300 s one.

        Every *later* use of this proxy is covered by
        ``_ReconnectingArtifactManager``, which re-resolves on demand. This
        first resolution had no such cover, and the asymmetry decided whether a
        worker survived a Hypha outage: one already running rode it out, while
        one that happened to start during the same window raised out of
        ``complete_initialization`` and left the container crash-looping.

        Retrying here rather than inside ``_re_resolve`` is deliberate. On the
        running path a caller is already holding a request, and that path's rule
        — one visible failure instead of an endless outage, with a write never
        replayed — is load-bearing and tested. At boot there is no caller to
        report to and nothing to replay: the only choices are to wait or to die.

        The wait is bounded. Past ``_ARTIFACT_MANAGER_RESOLVE_GRACE_S`` the last
        error is re-raised, so a worker whose platform is genuinely gone still
        exits and says why instead of hanging forever looking healthy.
        """
        deadline = time.time() + grace_s
        delay = _ARTIFACT_MANAGER_RESOLVE_BACKOFF_INITIAL_S
        attempt = 0
        while True:
            attempt += 1
            try:
                return await self.server.get_service("public/artifact-manager")
            except Exception as error:
                remaining = deadline - time.time()
                if remaining <= 0:
                    self.logger.error(
                        f"Could not resolve 'public/artifact-manager' after "
                        f"{attempt} attempt(s) over "
                        f"{_ARTIFACT_MANAGER_RESOLVE_GRACE_S:.0f}s: {error}"
                    )
                    raise
                self.logger.warning(
                    f"Could not resolve 'public/artifact-manager' (attempt "
                    f"{attempt}, {remaining:.0f}s of grace left): {error}. "
                    f"Retrying in {min(delay, remaining):.0f}s."
                )
                # Never sleep past the deadline: the grace is the budget, and
                # overshooting it would silently widen the window this bounds.
                await asyncio.sleep(min(delay, remaining))
                delay = min(delay * 2, _ARTIFACT_MANAGER_RESOLVE_BACKOFF_MAX_S)

    async def complete_initialization(
        self,
        server: RemoteService,
        admin_users: List[str],
        worker_service_id: str,
        *,
        artifact_manager_grace_s: float = 0.0,
    ) -> None:
        """
        Initialize the deployment manager with Hypha server connections and admin permissions.

        Sets up the complete infrastructure needed for application deployment management
        including server connections, artifact manager access, and automatic startup
        application deployment.

        Initialization Process:
        1. Establishes Hypha server connection and stores admin user list
        2. Connects to the artifact manager service for application storage
        3. Configures the AppBuilder with server connections
        4. Deploys any configured startup applications automatically
        5. Waits for all startup deployments to be ready

        Args:
            server: Active Hypha server connection instance with proper authentication
            admin_users: List of user IDs or email addresses with administrative permissions
                        for managing applications and deployments
            worker_service_id: BioEngine worker service ID
            artifact_manager_grace_s: how long to keep retrying the artifact-manager
                        resolution before giving up, in seconds. **Defaults to 0 —
                        one attempt and raise.** Only the worker's boot path opts
                        into a non-zero grace, because this method also runs on
                        every reconnect, including the running worker's
                        registration repair, and that caller's whole monitoring
                        pass is budgeted at RECONNECT_BUDGET_S. See the comment on
                        _ARTIFACT_MANAGER_RESOLVE_GRACE_S.

        Raises:
            Exception: If server connection fails, the artifact manager is still
                      unavailable after ``artifact_manager_grace_s``, or startup
                      application deployment fails. With the default grace of 0
                      this is immediate; with a grace it can take that long.
        """
        if not server or not isinstance(server, RemoteService):
            raise ValueError("Invalid server connection provided.")
        if not isinstance(admin_users, list):
            raise ValueError(
                f"Invalid admin users: expected a list, got {type(admin_users).__name__}."
            )
        # Name the entries that are wrong. The bare "Invalid admin_users list provided."
        # sent an operator looking at their own --admin-users, which was a valid list of
        # strings -- the offending entry had been added by the worker itself, so no value
        # of that flag could get past it, and each guess cost a full cluster start because
        # this runs after Ray is up. A message that says WHICH entry is wrong turns that
        # into one read.
        not_strings = [user for user in admin_users if not isinstance(user, str)]
        if not_strings:
            raise ValueError(
                f"Invalid admin users: {len(not_strings)} entr"
                f"{'y is' if len(not_strings) == 1 else 'ies are'} not a string: "
                f"{', '.join(repr(user) for user in not_strings)}. "
                f"Full list: {admin_users!r}."
            )

        # Store server connection and list of admin users
        self.server = server
        if self.app_claims:
            self.app_claims.workspace = server.config.workspace
            self.app_claims.client_id = server.config.client_id
        self.admin_users = admin_users

        try:
            # Get artifact manager service. Wrapped because the proxy is cached
            # for the process lifetime and the remote service can change client
            # id without anything restarting. The first resolution is retried
            # (see _resolve_artifact_manager_proxy) because the wrapper can only
            # help once it exists.
            self.artifact_manager = _ReconnectingArtifactManager(
                server=self.server,
                proxy=await self._resolve_artifact_manager_proxy(
                    grace_s=artifact_manager_grace_s
                ),
                logger=self.logger,
            )
            self.logger.info("Successfully connected to artifact manager.")
        except Exception as e:
            self.logger.error(f"Error initializing Ray Deployment Manager: {e}")
            self.server = None
            self.artifact_manager = None
            raise

        # Initialize the AppBuilder with the server and artifact manager
        self.app_builder.complete_initialization(
            server=self.server,
            artifact_manager=self.artifact_manager,
            worker_service_id=worker_service_id,
        )

        # Ensure applications collection exists
        workspace = self.server.config.workspace
        await ensure_applications_collection(
            artifact_manager=self.artifact_manager,
            workspace=workspace,
            logger=self.logger,
        )

    async def _may_adopt(self, application_id: str) -> bool:
        """Whether nobody has stopped an untracked app, or looks after it already.

        The last claim counts, so an app that was stopped here and that another worker
        has deployed since is that worker's, and free once that worker is gone.
        """
        claim = self.app_claims and await self.app_claims.of_another_worker(
            application_id
        )
        if claim and not claim["former"]:
            return (
                claim["action"] == "deploy"
                and claim["silent_for"] >= WORKER_SILENT_AFTER_S
            )
        return application_id not in self._stopped_here

    async def _adopt_late_applications(self) -> None:
        """Adopt the applications that nobody has looked after since the worker started.

        The proxy of an application can be starting, or its node can be busy, when the
        worker starts, and another worker can deploy one and end after that. Without this
        they would get no new tokens. Never raises.
        """
        if time.time() < self._next_late_adoption:
            return
        self._next_late_adoption = time.time() + _LATE_ADOPTION_INTERVAL_SECONDS
        names = await self._serve_application_names()
        if names is None:
            return
        self._not_adoptable &= names  # The name can come back as another application.
        untracked = sorted(
            names - set(self._deployed_applications) - self._not_adoptable
        )
        # All at the same time: one that does not answer takes the whole timeout.
        answers = await asyncio.gather(*map(self._read_app_data, untracked))
        free = {
            application_id
            for application_id, app_data in zip(untracked, answers)
            if app_data is not None and await self._may_adopt(application_id)
        }
        if not free:
            return
        try:
            await self.recover_deployed_applications(only=free)
        except Exception as exc:
            self.logger.warning(f"Could not try to adopt {sorted(free)}: {exc!r}.")

    async def recover_deployed_applications(
        self, only: Optional[Set[str]] = None
    ) -> None:
        """Recover app tracking state for already running Ray Serve BioEngine apps.

        Args:
            only: Look at these applications alone.
        """
        serve_status = await self.ray_cluster.call_with_reconnect(serve.status)
        recovered_count = 0

        for application_id, application in serve_status.applications.items():
            if application_id in self._deployed_applications:
                continue
            if only is not None and application_id not in only:
                continue

            if "ProxyDeployment" not in application.deployments:
                continue

            try:
                app_handle = await self.ray_cluster.call_with_reconnect(
                    serve.get_app_handle, application_id
                )
                app_data = await asyncio.wait_for(
                    app_handle.get_app_data.remote(), timeout=10.0
                )

                if not isinstance(app_data, dict):
                    raise ValueError("get_app_data() did not return a dictionary")

                # v0.6.0 hard break: refuse to recover apps deployed under
                # the legacy v0.5 builder. Missing `format_version` is the
                # most reliable marker (the new builder always sets it).
                recovered_format = app_data.get("format_version")
                if recovered_format != "0.6.0":
                    self._not_adoptable |= {application_id}
                    self.logger.warning(
                        f"Refusing to recover application '{application_id}': "
                        f"app_data carries format_version={recovered_format!r}, "
                        f"expected '0.6.0'. The worker was restarted across a "
                        f"BioEngine major version break — redeploy this app "
                        f"explicitly to bring it under the new builder."
                    )
                    continue

                # When multiple bioengine workers from different Hypha
                # workspaces share a Ray cluster, serve.status() returns
                # every workspace's apps. Adopt only the ones stamped with
                # this worker's workspace.
                if not _belongs_to_worker_workspace(
                    application_id=application_id,
                    app_data=app_data,
                    current_workspace=self.server.config.workspace,
                    logger=self.logger,
                ):
                    self._not_adoptable |= {application_id}
                    continue

                required_keys = {
                    "display_name",
                    "description",
                    "artifact_id",
                    "version",
                    "entry",
                    "application_kwargs",
                    "application_env_vars",
                    "disable_gpu",
                    "max_ongoing_requests",
                    "application_resources",
                    "authorized_users",
                    "available_methods",
                    "started_at",
                    "last_updated_at",
                    "last_updated_by",
                    "auto_redeploy",
                    "debug",
                }
                missing_keys = sorted(required_keys - set(app_data.keys()))
                if missing_keys:
                    self._not_adoptable |= {application_id}
                    raise ValueError(
                        "Missing required app_data keys: " f"{missing_keys}"
                    )

                is_deployed = asyncio.Event()
                is_deployed.set()

                # Inject current admin users into the recovered authorized_users
                # and update the live ProxyDeployment actor in place.
                updated_authorized_users = self._inject_admin_users(
                    app_data["authorized_users"]
                )
                await asyncio.wait_for(
                    app_handle.update_authorized_users.remote(updated_authorized_users),
                    timeout=10.0,
                )

                static_site_url = None
                if app_data.get("frontend_entry"):
                    static_site_url = get_static_site_url(
                        artifact_id=app_data["artifact_id"],
                        server_url=self.server.config.public_base_url,
                    )

                if application_id in self._deployed_applications:
                    continue  # Somebody has deployed it here since the question above.

                self._deployed_applications[application_id] = {
                    "display_name": app_data["display_name"],
                    "description": app_data["description"],
                    "artifact_id": app_data["artifact_id"],
                    "version": app_data["version"],
                    "source_signature": app_data.get("source_signature"),
                    "source_digest": app_data.get("source_digest"),
                    "framework_id": app_data.get("framework_id"),
                    "settings_fingerprint": app_data.get("settings_fingerprint"),
                    "token_dates": app_data.get("token_dates"),
                    "application_kwargs": app_data["application_kwargs"],
                    "application_env_vars": app_data["application_env_vars"],
                    # Names the builder stripped out of application_env_vars
                    # above. Without it the reduced dict is indistinguishable
                    # from an app that declared no secrets.
                    "redacted_env_var_keys": dict(
                        app_data.get("redacted_env_var_keys") or {}
                    ),
                    # Stays None: the builder keeps secrets out of app_data, so
                    # the token is not in the blob. Updating a recovered app
                    # therefore has to pass hypha_token again.
                    "hypha_token": None,
                    "runs_as": None,
                    "disable_gpu": app_data["disable_gpu"],
                    "max_ongoing_requests": app_data["max_ongoing_requests"],
                    "proxy_memory_in_gb": app_data.get("proxy_memory_in_gb", 0.5),
                    "scaling": dict(app_data.get("scaling") or {}),
                    "application_resources": app_data["application_resources"],
                    "authorized_users": updated_authorized_users,
                    "available_methods": app_data["available_methods"],
                    "static_site_url": static_site_url,
                    "started_at": app_data["started_at"],
                    "last_updated_at": app_data["last_updated_at"],
                    "last_updated_by": app_data["last_updated_by"],
                    "deployed_by_worker_client_id": app_data.get(
                        "deployed_by_worker_client_id"
                    ),
                    "proxy_actor_name": app_data.get("proxy_actor_name"),
                    "proxy_service_token_issued_at": app_data.get(
                        "proxy_service_token_issued_at"
                    ),
                    "proxy_service_token_ttl_seconds": app_data.get(
                        "proxy_service_token_ttl_seconds"
                    ),
                    "entry_deployment_name": _entry_deployment_name(app_data["entry"]),
                    # Stays None: an adopted app cannot be rebuilt from here,
                    # which is what _fire_redeploy and
                    # _recover_from_controller_loss both gate on.
                    "built_app": None,
                    "auto_redeploy": app_data["auto_redeploy"],
                    # Stays None: ice_servers is a ProxyDeployment constructor
                    # argument, not part of app_data. None means "fetch a fresh
                    # list", which is what a redeploy wants — lossy only for a
                    # custom static list passed at deploy time, which is not
                    # recoverable here either way.
                    "ice_servers": None,
                    # Stays None: the shortfall is what _check_resources saw of
                    # the cluster at the ORIGINAL deploy, and app_data does not
                    # carry it, so an adopting worker would need historical
                    # cluster state. Measuring it fresh would answer a different
                    # question under the same key.
                    "resource_shortfall": None,
                    "debug": app_data["debug"],
                    "deployment_task": None,
                    "is_deployed": is_deployed,
                    "undeployment_task": None,
                    "recovered_app": True,
                }
                recovered_count += 1
            except Exception as e:
                self.logger.warning(
                    f"Failed to recover application '{application_id}' from Ray Serve: "
                    f"{e!r}."
                    + (
                        ""
                        if application_id in self._not_adoptable
                        else " This worker adopts it once it answers."
                    )
                )

        if recovered_count:
            self.logger.info(
                f"Recovered {recovered_count} application(s) from existing Ray Serve state."
            )
        elif only is None:
            self.logger.info("No existing Ray Serve applications needed recovery.")

    async def deploy_startup_applications(self) -> None:
        """
        Deploy any configured startup applications.
        """
        # Deploy any startup applications if provided
        if self.startup_applications:
            self.logger.info(
                f"Deploying {len(self.startup_applications)} startup application(s)..."
            )

            # Pass the worker owner's token to the startup applications (if not already set)
            startup_applications_token = await self.server.generate_token(
                {
                    "workspace": self.server.config.workspace,
                    "permission": "read_write",
                    "expires_in": 3600 * 24 * 30,  # support application for 30 days
                }
            )

            # Startup applications whose deployment could not even be started
            failed_configs = []

            # Get valid startup config keys
            deploy_app_schema = self.deploy_app.__schema__

            parameters = deploy_app_schema["parameters"]["properties"]

            valid_keys = set(parameters.keys()) - {"context"}

            for app_config in self.startup_applications:
                if not isinstance(app_config, dict):
                    raise ValueError(
                        "Each startup application config must be a dictionary."
                    )

                if "artifact_id" not in app_config:
                    raise ValueError(
                        "Each startup application config must contain an 'artifact_id'."
                    )

                # Check for invalid keys
                invalid_keys = set(app_config.keys()) - valid_keys
                if invalid_keys:
                    raise ValueError(
                        f"Invalid keys in startup application config for artifact '{app_config.get('artifact_id', 'unknown')}': "
                        f"{', '.join(sorted(invalid_keys))}. Valid keys are: {', '.join(sorted(valid_keys))}"
                    )

                self._warn_on_startup_pin_divergence(app_config)

                runs_as = "caller"
                if "hypha_token" not in app_config:
                    runs_as = "worker"
                    app_config = {
                        **app_config,
                        "hypha_token": startup_applications_token,
                    }

                admin_context = create_context(
                    self.admin_users[0] if len(self.admin_users) > 0 else None,
                    self.admin_users[1] if len(self.admin_users) > 1 else None,
                )

                deploy_app_kwargs = {
                    key: value for key, value in app_config.items() if key in valid_keys
                }
                deploy_app_kwargs["context"] = admin_context

                try:
                    await self._deploy_pin(deploy_app_kwargs, runs_as)
                except Exception as e:
                    # One application's bad minute must not take the worker
                    # and its other applications down with it.
                    self.logger.error(
                        f"Failed to start deployment of startup application "
                        f"'{app_config['artifact_id']}': {e}. Continuing without it."
                    )
                    failed_configs.append((deploy_app_kwargs, runs_as))

            if failed_configs:
                self._startup_retry_task = asyncio.create_task(
                    self._retry_startup_applications(failed_configs),
                    name="Retry_startup_applications",
                )

    async def _deploy_pin(
        self, deploy_app_kwargs: Dict[str, Any], runs_as: str
    ) -> None:
        """Deploy a pin of the start, unless it runs already.

        Args:
            runs_as: Whose Hypha token it has, "caller" for that of the pin itself or
                "worker"
        """
        before = _PIN_OF_THE_START.set(runs_as)
        try:
            await self.deploy_app(**deploy_app_kwargs)
        finally:
            _PIN_OF_THE_START.reset(before)

    async def _retry_startup_applications(
        self, app_configs: List[Tuple[Dict[str, Any], str]]
    ) -> None:
        """Keep retrying startup applications whose deployment never started.

        An application that fails inside ``deploy_app`` leaves no entry in
        ``_deployed_applications``, so ``monitor_applications`` cannot see it;
        this reuses that method's backoff schedule to retry it instead.

        Args:
            app_configs: The arguments of ``_deploy_pin`` for the failed applications.
        """
        pending = list(app_configs)
        delay = _REDEPLOY_BACKOFF_INITIAL_SECONDS
        attempts = 0
        while pending and attempts < _REDEPLOY_MAX_ATTEMPTS:
            await asyncio.sleep(delay)
            delay = min(delay * 2, _REDEPLOY_BACKOFF_MAX_SECONDS)
            attempts += 1

            still_pending = []
            for app_config, runs_as in pending:
                artifact_id = app_config["artifact_id"]
                try:
                    await self._deploy_pin(app_config, runs_as)
                    self.logger.info(
                        f"Startup application '{artifact_id}' deployed on retry."
                    )
                except Exception as e:
                    self.logger.warning(
                        f"Retry of startup application '{artifact_id}' failed: {e}"
                    )
                    still_pending.append((app_config, runs_as))
            pending = still_pending

        if pending:
            # Same rule as monitor_applications: bounded attempts, and the
            # give-up is announced. Without this the loop retried a startup
            # application that can never deploy for the worker's whole life.
            self.logger.error(
                f"Giving up on {len(pending)} startup application(s) after "
                f"{_REDEPLOY_MAX_ATTEMPTS} failed attempts: "
                f"{', '.join(c['artifact_id'] for c, _ in pending)}. They will NOT be "
                f"retried again; deploy them explicitly once the cause is fixed."
            )

    def cancel_startup_retry(self) -> None:
        """Stop retrying startup applications that failed to deploy."""
        if self._startup_retry_task and not self._startup_retry_task.done():
            self._startup_retry_task.cancel()
        self._startup_retry_task = None

    async def _proxy_actor_for(self, application_info: Dict[str, Any]) -> Any:
        """The actor from which the replicas of an app read their tokens.

        That of the version which has deployed the app, since the name of the actor has
        the version in it. So for an adopted app it may be another one than the worker's.
        None if the app records no name: a worker from before this way has deployed it,
        and its proxy has its token as an argument.

        Raises:
            ValueError: That actor is gone. Only a new deployment helps.
        """
        name = application_info.get("proxy_actor_name")
        if not name:
            return None
        if name == getattr(self.ray_cluster, "proxy_actor_name", None):
            return self.ray_cluster.proxy_actor_handle
        if not ray.is_initialized():  # The lookup would start a Ray of its own.
            raise RuntimeError("there is no connection to Ray")
        # In a thread: the lookup waits for the head node of Ray.
        return await asyncio.to_thread(ray.get_actor, name, namespace="bioengine")

    async def _clear_tokens(
        self, application_id: str, except_in: Optional[str] = None
    ) -> bool:
        """Clear an app in the proxy actors of all versions, but not in ``except_in``.

        Asks Ray for them instead of remembering the versions that have deployed the app,
        because a worker that ends would forget them. Returns whether all of them did it.
        """
        if not ray.is_initialized():  # The question would start a Ray of its own.
            return False
        try:
            named = await asyncio.to_thread(
                ray.util.list_named_actors, all_namespaces=True
            )
        except Exception as exc:
            self.logger.warning(
                f"Could not look for old tokens of '{application_id}': {exc!r}"
            )
            return False
        done = True
        for name in sorted(
            actor["name"]
            for actor in named
            if actor["namespace"] == "bioengine"
            and actor["name"].startswith(PROXY_ACTOR_NAME_PREFIX)
            and actor["name"] != except_in
        ):
            try:
                actor = await asyncio.to_thread(
                    ray.get_actor, name, namespace="bioengine"
                )
                await _read_proxy_actor(
                    self.ray_cluster,
                    actor.clear_application_replicas.remote(application_id),
                )
            except ValueError:
                continue  # It has ended since.
            except Exception as exc:
                done = False
                self.logger.warning(
                    f"Could not clear the tokens of '{application_id}' in the actor "
                    f"'{name}': {exc!r}"
                )
        return done

    async def _make_proxy_token(self, ttl_seconds: float) -> str:
        return await self.server.generate_token(
            {
                "workspace": self.server.config.workspace,
                "permission": "read_write",
                "expires_in": int(ttl_seconds),
            }
        )

    async def _belongs_to_another_worker(self, application_id: str) -> bool:
        """Whether another worker has deployed or stopped an app after this one.

        Asked right before a token is put into an actor. That worker writes its claim
        first and clears the old tokens last, so none can stay behind after that. The
        look of the monitor at all claims comes too late for this.
        """
        claim = self.app_claims and await self.app_claims.of_another_worker(
            application_id
        )
        if not claim or claim.get("former"):
            return False
        gone = claim["silent_for"] >= WORKER_SILENT_AFTER_S
        info = self._deployed_applications.get(application_id)
        if claim["action"] == "stop" and gone and info:
            if not info.get("failed_stop_logged"):
                info["failed_stop_logged"] = True
                self.logger.warning(
                    f"The worker '{claim['client_id']}' has stopped application "
                    f"'{application_id}' and is gone, but the application still runs. "
                    "It gets no new tokens. Stop it again, or deploy it again."
                )
        return claim["action"] == "stop" or not gone

    async def _refill_tokens(
        self, application_id: str, application_info: Dict[str, Any], app_actor: Any
    ) -> None:
        """Keep valid tokens in the actor of an app, for replicas that start later.

        New ones after two thirds of their life, if Ray has restarted that actor empty,
        and once after this worker has adopted the app, since it does not know how old
        they are. Never raises; the next tick tries again.
        """
        ttl_seconds = application_info.get("proxy_service_token_ttl_seconds")
        if not ttl_seconds or ttl_seconds <= 0:
            return
        made_at = application_info.setdefault("tokens_made_at", {})
        deployed_at = (
            0
            if application_info.get("recovered_app")
            else application_info["proxy_service_token_issued_at"]
        )
        try:
            if not await _read_proxy_actor(
                self.ray_cluster, app_actor.has_proxy_token.remote(application_id)
            ):
                made_at.update(dict.fromkeys(OF_THE_FRAMEWORK, 0))
            # Each has its own time, so that a failure with one is tried again and does
            # not wait for the next renewal of the other.
            for name, make in (
                (PROXY_TOKEN_KEY, lambda: self._make_proxy_token(ttl_seconds)),
                (
                    _ARTIFACT_DOWNLOAD_TOKEN_KEY,
                    lambda: self.app_builder.make_download_token(
                        application_info["artifact_id"], or_raise=True
                    ),
                ),
            ):
                now = time.time()
                if (
                    now - made_at.get(name, deployed_at)
                    < ttl_seconds * _TOKEN_RENEW_AFTER_FRACTION
                ):
                    continue
                if await self._belongs_to_another_worker(application_id):
                    return
                token = await make()
                # Again, since the other worker may have come in between.
                if await self._belongs_to_another_worker(application_id):
                    return
                if token:  # None for the source of a public app
                    await _read_proxy_actor(
                        self.ray_cluster,
                        app_actor.keep_tokens.remote(application_id, {name: token}),
                    )
                    self.logger.info(
                        f"Made a new {name} for the replicas of '{application_id}' that "
                        "start later."
                    )
                made_at[name] = now
        except Exception as exc:
            self.logger.warning(
                f"Could not make sure that a new replica of '{application_id}' gets "
                f"valid tokens: {exc!r}. The next tick tries again."
            )

    async def _clear_old_tokens(
        self, application_id: str, application_info: Dict[str, Any]
    ) -> None:
        """Clear an app that this worker has deployed in the actors of other versions.

        Once, and only when the new deployment runs: until then a replica of the old one
        may still start and need them.
        """
        tries = application_info.get("clear_old_tokens_tries", 5)
        if (
            tries <= 0
            or application_info.get("recovered_app")
            or not application_info.get("proxy_actor_name")
        ):
            return
        done = await self._clear_tokens(
            application_id, except_in=application_info["proxy_actor_name"]
        )
        application_info["clear_old_tokens_tries"] = 0 if done else tries - 1

    async def _renew_proxy_tokens(self) -> None:
        """Mint replacements for proxy tokens that are two-thirds spent.

        The proxy cannot do this itself. Hypha's ``generate_token`` requires
        admin on the target workspace and the proxy is given ``read_write``, so
        it gets ``PermissionError: Only admin can generate token.`` — measured
        against hypha.aicell.io on 2026-10-27, with a ``public`` arm refused for
        a different reason and a nonexistent-workspace arm raising, so the
        refusal is the permission check and not a dead client. The worker holds
        the admin credential, so it mints here and leaves the result in the
        proxy actor for the replica to collect.

        Never raises: renewal has days of margin and the next tick retries, so a
        failure must not cost the caller its own pass.
        """
        if not self.server:
            return

        handle = getattr(self.ray_cluster, "proxy_actor_handle", None)
        if handle is None:
            return

        now = time.time()
        for application_id, application_info in list(
            self._deployed_applications.items()
        ):
            # A stop clears the tokens of the app; nothing may put new ones there.
            removal = application_info.get("undeployment_task")
            if removal is not None and not removal.done():
                continue
            # Another worker has deployed it since, and has cleared the tokens of before.
            claim = application_info.get("handed_over_to")
            if claim and not claim.get("former"):
                continue
            try:
                app_actor = await self._proxy_actor_for(application_info)
                application_info["proxy_actor_is_gone"] = False
            except ValueError:
                app_actor = None
                application_info["proxy_actor_is_gone"] = True
            except Exception as exc:
                self.logger.warning(
                    f"Could not look for the actor with the tokens of "
                    f"'{application_id}': {exc!r}. The next tick tries again."
                )
                continue
            # Before the check below: a deployment ends only when its proxy has started,
            # and that proxy may be waiting for this token.
            if app_actor is not None:
                await self._refill_tokens(application_id, application_info, app_actor)
            if not application_info["is_deployed"].is_set():
                continue
            await self._clear_old_tokens(application_id, application_info)
            token_note = _token_note(application_info)
            if token_note and application_info.get("token_note_logged") != token_note:
                application_info["token_note_logged"] = token_note
                self.logger.warning(f"Application '{application_id}': {token_note}")
            ttl_seconds = application_info.get("proxy_service_token_ttl_seconds")
            if not ttl_seconds or ttl_seconds <= 0:
                continue
            if application_info["proxy_actor_is_gone"]:
                continue  # Nobody would collect it.

            issued_at = None
            try:
                # The proxy collects its renewed token from the actor it was deployed
                # with -- the worker's own for an app this worker deployed, an older
                # version's for an adopted one. Depositing on the worker's own actor
                # would never reach an adopted app's proxy, so it would lose Hypha at
                # the end of the TTL. Fall back to the worker's own only for an app that
                # records no actor (deployed before this token path; its proxy still
                # carries the token itself).
                app_handle = app_actor or handle
                issued_at = await self._reported_token_issued_at(
                    application_id,
                    application_info.get("proxy_service_token_issued_at"),
                    app_handle,
                )
                if issued_at is None:
                    continue
                if now - issued_at < ttl_seconds * _TOKEN_RENEW_AFTER_FRACTION:
                    continue
                if await _read_proxy_actor(
                    self.ray_cluster,
                    app_handle.has_pending_token.remote(application_id),
                ):
                    continue

                if await self._belongs_to_another_worker(application_id):
                    continue
                token = await self._make_proxy_token(ttl_seconds)
                if await self._belongs_to_another_worker(application_id):
                    continue
                await _read_proxy_actor(
                    self.ray_cluster,
                    app_handle.set_pending_token.remote(
                        application_id=application_id,
                        token=token,
                        issued_at=time.time(),
                        ttl_seconds=ttl_seconds,
                    ),
                )
            except Exception as exc:
                spent = (now - (issued_at or now)) / max(ttl_seconds, 1)
                self.logger.warning(
                    f"Could not renew the proxy Hypha token for '{application_id}' "
                    f"({spent:.0%} into a {ttl_seconds / 3600:.0f}-hour TTL): {exc}. "
                    f"Keeping the current token; the next tick retries."
                )

    async def monitor_applications(self) -> None:
        """Auto-redeploy unhealthy apps with per-app exponential backoff.

        Each monitor tick walks every app whose ``deploy_app(..., auto_redeploy=True)``
        flag is set and pulls its Ray Serve status. An app is considered unhealthy
        when ``serve.status`` reports ``DEPLOY_FAILED``, when it reports ``UNHEALTHY``
        and Ray Serve cannot repair it by itself (see ``_serve_cannot_repair``; one
        failed replica among healthy ones is Serve's to replace), or when it
        has been missing from the response for ``_MISSING_FROM_STATUS_TOLERANCE``
        consecutive ticks — absence is treated as unknown until then, since a
        momentarily incomplete report is not a failure verdict. The recovery rule:

        - On the first unhealthy observation, fire a fresh ``_deploy_application``
          task immediately and seed the backoff state (1 consecutive failure,
          next attempt allowed after ``_REDEPLOY_BACKOFF_INITIAL_SECONDS``).
        - On every subsequent tick while still unhealthy, skip the redeploy
          unless the current time has passed the per-app deadline; when it has,
          fire the redeploy and double the backoff (capped at
          ``_REDEPLOY_BACKOFF_MAX_SECONDS``).
        - After ``_REDEPLOY_MAX_ATTEMPTS`` consecutive failures the app is given
          up on: no further redeploy is fired, one error-level line says so, and
          ``auto_redeploy_exhausted_at`` appears on its status. The backoff caps
          how OFTEN a redeploy fires and never capped HOW MANY, so without this
          an app that can never come back was redeployed for the worker's whole
          life.
        - The moment the app is observed healthy again, the per-app backoff
          state is dropped — the next failure restarts from the initial delay,
          and a given-up app is eligible again if something else revives it.

        A worker with no opted-in app does not take that path, but still probes
        for a lost Serve controller and reports one; detection is what every
        recovery and logging path here sits behind, and losing it was how a
        head restart went unmentioned in the one log an operator reads.

        With initial=10 s, max=600 s the retry schedule is
        10, 20, 40, 80, 160, 320, 600, 600, 600 s … — fast for transient
        crashes (controller restart, replica OOM), bounded for persistent
        failures (bad artifact, missing GPU, downstream Hypha outage). Without
        this guard the loop fires a redeploy on every monitor tick (default
        every 10 s) for the entire duration of any persistent crash, which
        spams the worker logs and wastes Ray scheduling cycles.

        Raises:
            Exception: If the monitoring step itself errors (e.g. Ray Serve
                unreachable). The outer monitoring loop catches and applies
                its own exponential backoff.
        """
        # Ahead of the auto-redeploy filter and its early return: a proxy token
        # expires whether or not the app opted into auto-redeploy, and the app
        # that hit this first was an adopted one with the flag unset.
        await self._adopt_late_applications()
        await self._renew_proxy_tokens()
        if self.app_claims:
            await self.app_claims.beat()
            for application_id, app_info in list(self._deployed_applications.items()):
                if not app_info["auto_redeploy"]:  # the others follow below
                    await self._is_left_to_another_worker(application_id)
        # Also ahead of the filter: an app that opted out of auto-redeploy can
        # still lose its Hypha registration, and the remedy is a re-register, not
        # a redeploy.
        await self._check_proxy_registrations()

        apps_to_redeploy = [
            app_id
            for app_id, app_info in self._deployed_applications.items()
            if app_info["auto_redeploy"]
        ]
        # BEFORE the early return below. An orphan is most likely exactly when this worker
        # tracks nothing — which is the state a stop leaves — and the return skips everything
        # after it. The sweep makes its own serve.status call at most once per cooldown, so the
        # hot path pays nothing on the ticks in between.
        await self._report_orphans_if_due()
        # BEFORE the early return, for the same reason the orphan sweep is: an entry a failed
        # stop left behind carries `auto_redeploy` False by design, so it is never in
        # `apps_to_redeploy`, and a reconcile placed after the return would never see the only
        # entries it exists for.
        await self._reconcile_stops_left_behind()

        if not apps_to_redeploy:
            # Noticing is not redeploying. A worker tracking only opted-out apps
            # used to return here and never read Serve's state at all, which made
            # controller loss undetectable for it rather than merely unactioned.
            # The actor lookup is the question being asked and costs a fraction of
            # the serve.status RPC the path below makes, so detection is reported
            # on it alone. No recovery sweep follows — an app that asked not to
            # be redeployed still is not.
            #
            # Since auto_redeploy became True for a new application, reaching here
            # means every tracked app opted out EXPLICITLY, or was deployed before
            # that default changed, or was adopted carrying False. It is now the
            # rare path rather than the common one — but not a dead one, which is
            # why the detection stays. Adoption is unaffected either way: it
            # requires `auto_redeploy` in app_data (see the required_keys check in
            # the recovery path), so an adopted app carries whatever it was
            # deployed with and never picks up this default.
            #
            # The cooldown gates the probe, not just the line: the lookup runs
            # in a thread that outlives its own timeout, so asking once per
            # cooldown rather than once per tick bounds both the added call
            # rate and how often a tick can wait on an unreachable head. The
            # timestamp is written only when something is reported — consuming
            # it on a healthy tick would suppress the first real sweep for an
            # app deployed with auto_redeploy between two ticks.
            if (
                self._deployed_applications
                and time.time() - self._last_controller_recovery
                >= _CONTROLLER_RECOVERY_COOLDOWN_SECONDS
                and await _controller_is_missing_off_loop()
            ):
                self._last_controller_recovery = time.time()
                self.logger.error(
                    f"Ray Serve controller lost (Ray head restart?); "
                    f"{len(self._deployed_applications)} tracked "
                    f"application(s), none with auto_redeploy enabled, so this "
                    f"worker will not re-establish any of them: "
                    f"{sorted(self._deployed_applications)}."
                )
            return

        # Get status of actively running deployments
        await self.ray_cluster.check_connection()
        try:
            serve_status = await self.ray_cluster.call_with_reconnect(serve.status)
        except Exception as exc:
            if (
                _is_serve_controller_gone(exc)
                or await _controller_is_missing_off_loop()
            ):
                # A Ray head restart wiped the Serve controller. The client
                # reconnects (handles refreshed, cached Serve client dropped)
                # but there is no controller until an app is (re)deployed, so
                # redeploy the tracked apps in-place: serve.run bootstraps a
                # fresh controller and recreates the replicas without cycling
                # the pod.
                #
                # The actor lookup is the second half because the exception
                # alone does not always identify the loss: a worker that
                # outlives a head restart gets a bare Exception naming only an
                # actor id. Asking whether the controller exists answers it
                # whatever was raised, and says "present" on anything that is
                # not a clean not-found, so an unrelated Ray failure cannot
                # trigger a sweep.
                await self._recover_from_controller_loss(apps_to_redeploy)
            raise

        if not serve_status.applications and await _controller_is_missing_off_loop():
            # Controller lost, but serve.status reported it as an empty status
            # instead of raising, so the branch above never saw it. Left to the
            # per-app loop below, every tracked app looks individually "absent
            # from the status report" and is only recovered once each has worn
            # through _MISSING_FROM_STATUS_TOLERANCE, under a reason naming the
            # symptom rather than the cause. Skip that loop only when the sweep
            # actually ran: when it is cooling down, falling through preserves
            # the per-app path exactly as it behaves today.
            if await self._recover_from_controller_loss(apps_to_redeploy):
                return

        try:
            instance_details = await _read_proxy_actor(
                self.ray_cluster,
                self.ray_cluster.proxy_actor_handle.get_serve_instance_details.remote(),
            )
        except Exception:
            instance_details = {}

        now = time.time()

        for application_id in apps_to_redeploy:
            application_info = self._deployed_applications.get(application_id)
            if not application_info:
                continue
            if not application_info["is_deployed"].is_set():
                continue

            application = serve_status.applications.get(application_id)
            if await self._is_left_to_another_worker(application_id):
                continue
            state = application.status.value if application else None
            backoff_state = self._redeploy_backoff.get(application_id)

            if application is not None:
                self._missing_from_status.pop(application_id, None)

            if state == "RUNNING":
                # Between two short-lived replicas the application reads RUNNING
                # most of the time, so this is where such a row is usually seen.
                reason = self._serve_keeps_failing(
                    application_info,
                    (instance_details.get("applications") or {}).get(application_id),
                    now,
                )
                if reason is not None:
                    self._fire_redeploy(
                        application_id, application_info, attempt=1, reason=reason
                    )
                    application_info.pop("serve_repair", None)
                    continue
                # Truly healthy — reset the backoff so the next failure
                # restarts from the initial delay.
                if backoff_state is not None:
                    self._redeploy_backoff.pop(application_id, None)
                    self.logger.info(
                        f"Application '{application_id}' recovered; "
                        f"auto-redeploy backoff cleared."
                    )
                # Clear the give-up too. Without this an app that was abandoned
                # and later revived by any other route keeps reporting
                # auto_redeploy_exhausted_at forever, i.e. a healthy app reads
                # as permanently dead.
                application_info.pop("auto_redeploy_exhausted_at", None)
                # RUNNING is not proof the new code is live: Ray Serve can reuse
                # a replica of ANY deployment (not just the entry) after a
                # version bump, serving stale in-memory code. If any live replica
                # loaded the wrong version, delete so the next tick sees it
                # missing and redeploys fresh replicas.
                application_details = (instance_details.get("applications") or {}).get(
                    application_id, {}
                )
                (
                    _,
                    version_verified,
                    code_verified,
                ) = await self._verify_running_identities(
                    application_id, application_details, application_info["version"]
                )
                if version_verified is not False and code_verified is not False:
                    self._identity_warned.discard(application_id)
                if code_verified is False and version_verified is not False:
                    # Same version, different files. Report only: acting on this
                    # would delete on every tick if the two hashes ever disagree
                    # systematically. Redeploy explicitly to clear it.
                    if application_id not in self._identity_warned:
                        self._identity_warned.add(application_id)
                        self.logger.warning(
                            f"Application '{application_id}' reports RUNNING at "
                            f"the expected version "
                            f"{application_info['version']!r}, but a live "
                            f"replica loaded different source content than the "
                            f"deployed bundle. Redeploy it to load the current "
                            f"source."
                        )
                if version_verified is False and application_info.get("version_kept"):
                    continue
                if version_verified is False:
                    if application_info.get("built_app") is None:
                        # Recovered app: deleting it would strand it, since the
                        # redeploy path has no built application to resubmit.
                        # Report the mismatch and leave it serving —
                        # get_app_status carries version_verified=False so the
                        # split-brain is visible instead of silent.
                        if application_id not in self._identity_warned:
                            self._identity_warned.add(application_id)
                            self.logger.warning(
                                f"Application '{application_id}' reports RUNNING "
                                f"but a live replica loaded a version != "
                                f"{application_info['version']!r}. It was "
                                f"recovered from a previous worker, so it cannot "
                                f"be rebuilt here — redeploy it explicitly to "
                                f"load the pinned version."
                            )
                        continue
                    self.logger.warning(
                        f"Application '{application_id}' reports RUNNING but a "
                        f"live replica loaded a version != requested "
                        f"{application_info['version']!r} (reused replica); "
                        f"deleting to force fresh replicas."
                    )
                    try:
                        await self.ray_cluster.call_with_reconnect(
                            serve.delete, application_id
                        )
                        self._deleted_pending_redeploy.add(application_id)
                    except Exception as del_err:
                        self.logger.error(
                            f"Error deleting stale '{application_id}': {del_err}"
                        )
                else:
                    self._deleted_pending_redeploy.discard(application_id)
                continue

            if application is None and application_id in self._deleted_pending_redeploy:
                # Missing because the stale-replica branch above deleted it, so
                # this gap is known, not unknown, and must not wait out the
                # tolerance below.
                self._deleted_pending_redeploy.discard(application_id)
                reason = "deleted to force fresh replicas after a version mismatch"
            elif application is None:
                # Absence is not a verdict. "Ray says it is broken" is a fact;
                # "Ray did not mention it" can just mean the report was
                # incomplete for a tick, and redeploying on that destroys the
                # in-flight state of a healthy app. Tolerate a few, then let it
                # through — an unknown that never converges is its own outage.
                missing_ticks = self._missing_from_status.get(application_id, 0) + 1
                self._missing_from_status[application_id] = missing_ticks
                if missing_ticks < _MISSING_FROM_STATUS_TOLERANCE:
                    self.logger.info(
                        f"Application '{application_id}' is absent from the Ray "
                        f"Serve status report ({missing_ticks}/"
                        f"{_MISSING_FROM_STATUS_TOLERANCE}); treating as unknown "
                        f"rather than unhealthy."
                    )
                    continue
                reason = (
                    f"absent from the Ray Serve status report for "
                    f"{missing_ticks} consecutive checks"
                )
            elif state == "UNHEALTHY":
                reason = self._serve_cannot_repair(
                    application_id,
                    application_info,
                    (instance_details.get("applications") or {}).get(application_id),
                    now,
                )
                if reason is None:
                    continue
            elif state == "DEPLOY_FAILED":
                reason = f"Ray Serve reports status {state}"
            else:
                # Transitional state (NOT_STARTED, DEPLOYING, DELETING) —
                # keep any existing backoff state but wait for the in-flight
                # transition to settle before deciding to retry. The replicas are
                # new ones after it, so Serve gets a fresh chance to repair them.
                application_info.pop("serve_repair", None)
                continue

            # A retry budget belongs to ONE deploy. `deploy_app` bumps
            # `last_updated_at` every time it (re)deploys an application_id, so a
            # budget recorded against an older value is from a deploy that is no
            # longer running and must not be charged to this one. Keying on the
            # deploy rather than relying on `deploy_app` to remember to clear the
            # dict is what makes this hold for every route that replaces a
            # tracking entry — explicit redeploy, startup retry, adoption after a
            # worker restart — rather than only the one that was remembered.
            if backoff_state is not None and backoff_state.get("for_deploy") != (
                application_info.get("last_updated_at")
            ):
                self._redeploy_backoff.pop(application_id, None)
                backoff_state = None

            if backoff_state is None:
                # First failure observation — fire immediately, seed backoff.
                fired = self._fire_redeploy(
                    application_id, application_info, attempt=1, reason=reason
                )
                # The replicas are new ones after it. The transitional state may
                # be too short for a turn to see, so do not wait for that.
                application_info.pop("serve_repair", None)
                self._redeploy_backoff[application_id] = {
                    "consecutive_failures": 1,
                    # How many of the counted attempts never actually ran. An
                    # app recovered from a previous worker carries no built
                    # application, so its "attempt" is a skip — and a give-up
                    # that called 10 skips "10 auto-redeploys all failed" was
                    # saying something untrue of that case.
                    "skipped": 0 if fired else 1,
                    "next_attempt_at": now + _REDEPLOY_BACKOFF_INITIAL_SECONDS,
                    # Which deploy this budget belongs to. See the staleness
                    # check immediately above.
                    "for_deploy": application_info.get("last_updated_at"),
                }
                continue

            # Give up after a bounded number of attempts. The deadline check
            # below would otherwise let this app be redeployed forever: the
            # backoff caps how OFTEN, never HOW MANY TIMES.
            if backoff_state["consecutive_failures"] >= _REDEPLOY_MAX_ATTEMPTS:
                if application_info.get("auto_redeploy_exhausted_at") is None:
                    # Recorded on the app's own state, not on the backoff dict,
                    # so _get_app_status reads only what it already reads. The
                    # first version of this put it on _redeploy_backoff and the
                    # status builder reached across for it, which broke 49 tests
                    # that build an AppsManager with just the attributes the code
                    # under test needs — a status surface should not depend on
                    # the monitor's private bookkeeping existing.
                    application_info["auto_redeploy_exhausted_at"] = now
                    skipped = backoff_state.get("skipped", 0)
                    if skipped >= _REDEPLOY_MAX_ATTEMPTS:
                        what = (
                            f"{_REDEPLOY_MAX_ATTEMPTS} consecutive attempts could "
                            f"not run at all — this application was recovered from "
                            f"a previous worker and carries no built application"
                        )
                    elif skipped:
                        what = (
                            f"{_REDEPLOY_MAX_ATTEMPTS} consecutive attempts failed "
                            f"({skipped} of them could not run)"
                        )
                    else:
                        what = (
                            f"{_REDEPLOY_MAX_ATTEMPTS} consecutive auto-redeploys "
                            f"all failed"
                        )
                    self.logger.error(
                        f"Giving up on application '{application_id}': {what} "
                        f"({reason}). It will NOT be retried again and is left in "
                        f"its failed state; redeploy it explicitly once the cause "
                        f"is fixed."
                    )
                continue

            # Subsequent failure — honour the per-app deadline.
            if now < backoff_state["next_attempt_at"]:
                continue

            attempt = backoff_state["consecutive_failures"] + 1
            fired = self._fire_redeploy(
                application_id, application_info, attempt=attempt, reason=reason
            )
            application_info.pop("serve_repair", None)
            if not fired:
                backoff_state["skipped"] = backoff_state.get("skipped", 0) + 1
            delay = min(
                _REDEPLOY_BACKOFF_MAX_SECONDS,
                _REDEPLOY_BACKOFF_INITIAL_SECONDS * (2 ** (attempt - 1)),
            )
            backoff_state["consecutive_failures"] = attempt
            backoff_state["next_attempt_at"] = now + delay

    def _serve_cannot_repair(
        self,
        application_id: str,
        application_info: Dict[str, Any],
        application_details: Optional[Dict[str, Any]],
        now: float,
    ) -> Optional[str]:
        """Decide whether an UNHEALTHY application needs a redeploy.

        Ray Serve reports an application as UNHEALTHY from the moment one replica
        fails its health check until the replacement runs. It repairs that by
        itself and keeps trying. A redeploy adds nothing then, and it replaces the
        healthy replicas too, with everything that runs on them.

        Args:
            application_id: The application Serve reports as UNHEALTHY
            application_info: Its tracking entry; the repair is recorded there as
                ``serve_repair`` until it has lasted, or until a redeploy
            application_details: Its entry in Serve's instance details, or None if
                they could not be read
            now: Current time

        Returns:
            The reason for a redeploy, or None while Serve is left to repair it.
            Each deployment is judged by its own replicas. One is beyond repair if

            - it has no running replica now, and ``_SERVE_REPAIR_MAX_FAILED_STARTS``
              replacements per replica have failed; or
            - no replica of it has stayed up for ``_SERVE_REPAIR_LASTING_SECONDS``
              in the last ``_SERVE_REPAIR_MAX_SECONDS``. That ends a slow start
              that never finishes, and also a row of replacements that each run
              for a moment, whether or not a turn of the monitor finds it down.

            Unreadable details say neither, so only that time limit applies then.
        """
        repair = application_info.setdefault(
            "serve_repair", {"deployments": {}, "unread_since": None, "logged": None}
        )
        # No deployments listed is not the same as none of them being down.
        deployments = (application_details or {}).get("deployments")
        if not deployments:
            if repair["unread_since"] is None:
                repair["unread_since"] = now
            unread_for = now - repair["unread_since"]
            if unread_for >= _SERVE_REPAIR_MAX_SECONDS:
                return (
                    f"Ray Serve reports status UNHEALTHY, and its replicas could not "
                    f"be read for {unread_for:.0f}s"
                )
            self._log_serve_repair(application_id, repair, None)
            return None

        repair["unread_since"] = None
        down = self._update_serve_repair(repair, deployments, now)
        for name, record in sorted(repair["deployments"].items()):
            if name in down and record["failed"] >= record["limit"]:
                return (
                    f"Ray Serve reports status UNHEALTHY, '{name}' has no running "
                    f"replica, and {record['failed']} replacements of it failed"
                )
            since = record["trouble_since"]
            if since is not None and now - since >= _SERVE_REPAIR_MAX_SECONDS:
                return (
                    f"Ray Serve reports status UNHEALTHY, and no replica of '{name}' "
                    f"has stayed up in the last {now - since:.0f}s"
                )
        self._log_serve_repair(application_id, repair, down)
        return None

    def _log_serve_repair(
        self, application_id: str, repair: Dict[str, Any], down: Optional[List[str]]
    ) -> None:
        """Say once per situation why an UNHEALTHY application is left alone."""
        situation = "serving" if down == [] else "down"
        if repair["logged"] == situation:
            return
        repair["logged"] = situation
        if situation == "serving":
            self.logger.warning(
                f"Application '{application_id}' is UNHEALTHY, but every deployment "
                f"still has a running replica. Ray Serve replaces the failed one; not "
                f"redeploying, which would restart the healthy replicas too."
            )
            return
        what = f"no running replica in {down}" if down else "its replicas are unknown"
        self.logger.warning(
            f"Application '{application_id}' is UNHEALTHY: {what}. Leaving the repair "
            f"to Ray Serve for up to {_SERVE_REPAIR_MAX_FAILED_STARTS} failed starts "
            f"per replica or {_SERVE_REPAIR_MAX_SECONDS:.0f}s before redeploying."
        )

    @staticmethod
    def _update_serve_repair(
        repair: Dict[str, Any], deployments: Dict[str, Any], now: float
    ) -> List[str]:
        """Bring the repair record up to date with one look at Serve's replicas.

        Returns:
            The deployments that have no running replica now, sorted.
        """
        down = []
        for name, deployment in deployments.items():
            # A replica that Serve is stopping does not count as there.
            states = {}
            for replica in deployment.get("replicas") or []:
                state = replica.get("state")
                state = getattr(state, "value", state)
                if state != "STOPPING":
                    states[replica.get("replica_id")] = state
            # PENDING_MIGRATION still serves, on a node that is about to go.
            serving = {
                replica_id
                for replica_id, state in states.items()
                if state in ("RUNNING", "PENDING_MIGRATION")
            }
            target = deployment.get("target_num_replicas")
            is_down = not serving and target != 0
            if is_down:
                down.append(name)

            first_look = name not in repair["deployments"]
            record = repair["deployments"].setdefault(
                name, {"trouble_since": None, "failed": 0, "replicas": {}}
            )
            record["limit"] = _SERVE_REPAIR_MAX_FAILED_STARTS * max(target or 1, 1)
            # Replicas that go because fewer are wanted did not fail.
            scaled_down = (target or 0) < record.get("target", 0)
            record["target"] = target or 0
            failed_before = record["failed"]

            known = record["replicas"]
            for replica_id in set(known) - set(states):
                gone = known.pop(replica_id)
                # One that never ran, beside another that does, says nothing about
                # whether the deployment can run.
                if scaled_down or not gone["replacement"]:
                    continue
                if is_down or gone["up_since"] is not None:
                    record["failed"] += 1
            record["failing_now"] = record["failed"] > failed_before
            for replica_id in states:
                replica = known.setdefault(
                    replica_id,
                    {
                        "up_since": None,
                        # What already ran when the trouble began is no replacement.
                        "replacement": not (first_look and replica_id in serving),
                    },
                )
                if replica_id in serving and replica["up_since"] is None:
                    replica["up_since"] = now

            lasting = [
                known[replica_id]
                for replica_id in serving
                if now - known[replica_id]["up_since"] >= _SERVE_REPAIR_LASTING_SECONDS
            ]
            for replica in lasting:
                replica["replacement"] = False
            if lasting or target == 0:
                record.update(trouble_since=None, failed=0)
            elif record["trouble_since"] is None:
                record["trouble_since"] = now
        return sorted(down)

    def _serve_keeps_failing(
        self,
        application_info: Dict[str, Any],
        application_details: Optional[Dict[str, Any]],
        now: float,
    ) -> Optional[str]:
        """Follow the repair of an application that Serve reports as RUNNING.

        The repair is forgotten once each deployment has a replica that stayed up.
        If none has for ``_SERVE_REPAIR_MAX_SECONDS``, and this look finds one more
        replacement gone, RUNNING is only the moment between two failures.
        Measured with replicas that each broke after about 30 s: the application
        read UNHEALTHY for 14 % of the time, so waiting for a look that finds it so
        would have made the time limit 11 to 28 minutes.

        Returns:
            The reason for a redeploy, or None.
        """
        repair = application_info.get("serve_repair")
        deployments = (application_details or {}).get("deployments")
        if repair is None or not deployments:
            return None
        repair["unread_since"] = None
        self._update_serve_repair(repair, deployments, now)
        for name, record in sorted(repair["deployments"].items()):
            since = record["trouble_since"]
            if (
                since is not None
                and record["failing_now"]
                and now - since >= _SERVE_REPAIR_MAX_SECONDS
            ):
                return (
                    f"Ray Serve reports status RUNNING, but no replica of '{name}' "
                    f"has stayed up in the last {now - since:.0f}s"
                )
        if all(
            record["trouble_since"] is None for record in repair["deployments"].values()
        ):
            application_info.pop("serve_repair", None)
        return None

    async def _is_left_to_another_worker(self, application_id: str) -> bool:
        """Whether another living worker has deployed or stopped this application later.

        Then it is that worker's to repair. Once it is gone, this worker repairs the
        application again, and puts its own version back: at once if the other one has
        ended normally, else after ``KEEP_VERSION_FOR_S``.
        """
        claim = self.app_claims and await self.app_claims.of_another_worker(
            application_id
        )
        if claim and claim["action"] == "stop":
            names = await self._serve_application_names()
            if names is not None and application_id not in names:
                # Also if that worker is gone: a stopped application stays stopped.
                self.logger.info(
                    f"Application '{application_id}' was stopped by the worker "
                    f"'{claim['client_id']}'. This worker no longer tracks it."
                )
                self._deployed_applications.pop(application_id, None)
                self._forget_repairs(application_id)
                return True

        info = self._deployed_applications.get(application_id)
        if info is None:
            return False
        before = info.pop("handed_over_to", None)
        kept = info.pop("version_kept", None)
        if claim and claim["silent_for"] < WORKER_SILENT_AFTER_S:
            info["handed_over_to"] = claim
            if not before and not claim["former"]:
                self.logger.info(
                    f"The worker '{claim['client_id']}' looks after application "
                    f"'{application_id}' now (version '{claim['version']}'). This "
                    "worker neither repairs nor replaces it."
                )
            self._forget_repairs(application_id)
            return True

        # Else this worker cannot or shall not put another version back.
        repairs = info["auto_redeploy"] and info.get("built_app") is not None
        if claim and repairs and claim["version"] != info["version"]:
            versions = (
                f"Application '{application_id}' was last deployed with version "
                f"'{claim['version']}' by the worker '{claim['client_id']}'"
            )
            if claim["silent_for"] < KEEP_VERSION_FOR_S:
                info["version_kept"] = claim
                if not kept:
                    self.logger.warning(
                        f"{versions}, which gives no sign of life. This worker keeps "
                        f"that version for {KEEP_VERSION_FOR_S / 60:.0f} minutes in "
                        "all, if it works, and then puts its own version "
                        f"'{info['version']}' back."
                    )
            elif before or kept:
                self.logger.warning(
                    f"{versions}, which has ended. This worker puts its own version "
                    f"'{info['version']}' back."
                )
        return False

    def _forget_repairs(self, application_id: str) -> None:
        """Drop what the monitor has counted for a repair of this application."""
        self._redeploy_backoff.pop(application_id, None)
        self._missing_from_status.pop(application_id, None)
        self._deleted_pending_redeploy.discard(application_id)

    async def _recover_from_controller_loss(self, application_ids: List[str]) -> bool:
        """Re-establish Ray Serve in-place after the controller was lost.

        A Ray head restart destroys the Serve controller; ``reconnect`` has
        already dropped the cached Serve client, so re-firing each tracked
        app's deploy task lets ``serve.run`` bootstrap a fresh controller and
        recreate the replicas without cycling the worker pod. A deployed app's
        deploy task blocks alive on an event, so we can't gate on it being
        idle; instead a cooldown rate-limits sweeps so an in-flight serve.run
        isn't stomped every tick. Apps recovered from a previous worker carry
        no cached ``built_app``; they can't be rebuilt from here and stay down
        until something redeploys them. They still go through
        ``_fire_redeploy`` so that skip is logged rather than silent — the
        incident that motivated this lost an adopted app and left nothing in
        the worker's own logs to say so.

        Returns:
            Whether a sweep ran. ``False`` means the cooldown suppressed it,
            which is what lets the caller fall back to the per-app path
            instead of starving it.
        """
        now = time.time()
        if now - self._last_controller_recovery < _CONTROLLER_RECOVERY_COOLDOWN_SECONDS:
            return False
        self._last_controller_recovery = now
        for application_id in application_ids:
            info = self._deployed_applications.get(application_id)
            if not info:
                continue
            if await self._is_left_to_another_worker(application_id):
                continue
            if info.get("built_app") is not None:
                self.logger.error(
                    f"Ray Serve controller lost (Ray head restart?); "
                    f"re-establishing application '{application_id}' in-place."
                )
            self._fire_redeploy(
                application_id,
                info,
                attempt=1,
                reason="the Ray Serve controller was lost",
            )
        return True

    def _fire_redeploy(
        self,
        application_id: str,
        application_info: Dict[str, Any],
        attempt: int,
        reason: str,
    ) -> bool:
        """Schedule a redeploy task, logging what triggered it.

        Returns True when a redeploy was actually started, False when the attempt
        was counted against the cap but nothing ran — an application recovered
        from a previous worker carries no built application, so there is nothing
        to resubmit. The caller tallies the Falses so the give-up line can say
        that attempts "could not run" rather than that redeploys "failed".


        ``reason`` is what makes an incident readable afterwards: an explicit
        UNHEALTHY verdict and a missing status entry are different failures and
        used to produce the same line.
        """
        if application_info.get("built_app") is None:
            # Recovered from a previous worker: there is nothing to resubmit,
            # and _deploy_application would only raise on the None built_app.
            # Say so once per attempt instead; recovery is the liveness
            # backstop's pod cycle, or an explicit deploy_app by a user.
            self.logger.warning(
                f"Application '{application_id}' for artifact "
                f"'{application_info['artifact_id']}' is unhealthy ({reason}) "
                f"but was recovered from a previous worker and carries no built "
                f"application; skipping auto-redeploy (attempt #{attempt}). "
                f"Redeploy it explicitly to bring it back under this worker."
            )
            # False: the attempt was COUNTED against the cap but nothing ran, so
            # the give-up line must not claim that redeploys "failed".
            return False
        self.logger.warning(
            f"Application '{application_id}' for artifact "
            f"'{application_info['artifact_id']}' is unhealthy ({reason}); "
            f"triggering redeployment (attempt #{attempt})."
        )
        deployment_task = asyncio.create_task(
            self._deploy_application(application_id=application_id, repair=True),
            name=f"Deploy_{application_id}",
        )
        application_info["deployment_task"] = deployment_task
        return True

    @schema_method
    async def upload_app(
        self,
        files: List[dict] = Field(
            ...,
            description="List of application files to upload. Each file must be a dictionary with 'name' (string), 'content' (file content), and 'type' ('text' for text files or 'base64' for binary files). Must include a 'manifest.yaml' file with application configuration.",
        ),
        workspace: Optional[str] = Field(
            None,
            description="Hypha workspace to upload the application to. When provided together with hypha_token, no admin permissions are required and the artifact is created in the specified workspace. If omitted, the worker's own workspace is used and admin access is required.",
        ),
        hypha_token: Optional[str] = Field(
            None,
            description="Hypha authentication token for the target workspace. Must be provided together with workspace. When both are given the caller does not need to be a worker admin.",
        ),
        context: Dict[str, Any] = Field(
            ...,
            description="Authentication context containing user information, automatically provided by Hypha during service calls.",
        ),
    ) -> str:
        """
        Creates or updates a BioEngine application artifact in the Hypha artifact manager.

        Two usage modes:

        Admin mode (workspace and hypha_token omitted):
            Uploads to the worker's own workspace. Requires the caller to be a worker admin.
            The worker's existing artifact manager connection is reused.

        User mode (workspace and hypha_token both provided):
            Uploads to the specified workspace using the provided token. No admin permission
            is required. A temporary artifact manager connection is created and closed after
            the upload.

        Application Structure:
        - manifest.yaml: Required configuration file defining the application metadata,
          deployment settings, and entry points
        - Python files: Application code and dependencies
        - Data files: Any additional resources needed by the application

        The manifest.yaml file must contain:
        - id: Application identifier
        - type: Must be "ray-serve"
        - name: Human-readable application name
        - description: Application description
        - Additional deployment configuration

        Returns:
            The artifact ID of the created or updated application artifact

        Raises:
            ValueError: If manifest is missing, invalid, artifact ID format is incorrect,
                       or only one of workspace/hypha_token is provided
            PermissionError: If user lacks admin permissions (admin mode only)
            RuntimeError: If artifact creation fails or Hypha connection is unavailable
        """
        self._check_initialized()

        if (workspace is None) != (hypha_token is None):
            raise ValueError(
                "workspace and hypha_token must be provided together or both omitted."
            )

        user_mode = workspace is not None

        if not user_mode:
            # Admin mode: enforce admin permissions, use worker's artifact manager
            check_permissions(
                context=context,
                authorized_users=self.admin_users,
                resource_name="creating or modifying an application",
            )
            artifact_manager = self.artifact_manager
            target_workspace = self.server.config.workspace
        else:
            # User mode: connect with provided credentials, no admin check
            server_url = self.server.config.public_base_url
            remote_server = await connect_to_server(
                {"server_url": server_url, "token": hypha_token, "workspace": workspace}
            )
            artifact_manager = await remote_server.get_service(
                "public/artifact-manager"
            )
            target_workspace = workspace

        try:
            created_artifact_id = await create_application_from_files(
                artifact_manager=artifact_manager,
                files=files,
                workspace=target_workspace,
                user_id=context["user"]["id"],
                logger=self.logger,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to create/update artifact: {e}")
        finally:
            if user_mode:
                await remote_server.disconnect()

        if not user_mode:
            # Verify the artifact is in the worker's collection (admin mode only)
            available_artifacts = await self.list_apps(context=context)
            if created_artifact_id not in available_artifacts:
                raise ValueError(
                    f"Artifact '{created_artifact_id}' could not be created or is not in the collection."
                )

        self.logger.info(
            f"Successfully created/updated application artifact '{created_artifact_id}'."
        )

        return created_artifact_id

    async def _detect_fs_topology(self) -> str:
        """One-time probe: do all Ray nodes share ``apps_workdir`` on disk?

        Writes a unique marker file on one node, reads it from a Ray task on
        every other live node, and infers ``"shared"`` iff every node sees
        the same bytes. Falls back to ``"per_node"`` if any read disagrees
        or fails. Cleans up the marker on all nodes regardless of outcome.

        The result is cached for the AppsManager's lifetime — the probe is
        only triggered lazily by the first ``list_app_directories`` or
        ``clear_app_directory`` call from the dashboard, never at worker
        startup or anywhere else.
        """
        if self._fs_topology_mode is not None:
            return self._fs_topology_mode
        async with self._fs_topology_lock:
            if self._fs_topology_mode is not None:
                return self._fs_topology_mode

            from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

            apps_workdir = str(self.app_builder.apps_workdir)
            alive_nodes = [n for n in ray.nodes() if n.get("Alive")]
            alive_node_ids = [n["NodeID"] for n in alive_nodes]

            if len(alive_node_ids) <= 1:
                self._fs_topology_mode = "shared"
                self.logger.info(f"FS topology: single Ray node ⇒ shared (trivially).")
                return self._fs_topology_mode

            marker_name = f".bioengine_fs_probe_{uuid.uuid4().hex}.txt"
            marker_content = uuid.uuid4().hex

            def _affinity(node_id: str):
                return NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)

            try:
                write_ref = (
                    ray.remote(num_cpus=0)(_fs_probe_write)
                    .options(scheduling_strategy=_affinity(alive_node_ids[0]))
                    .remote(apps_workdir, marker_name, marker_content)
                )
                await asyncio.to_thread(ray.get, write_ref)

                read_refs = [
                    ray.remote(num_cpus=0)(_fs_probe_read)
                    .options(scheduling_strategy=_affinity(nid))
                    .remote(apps_workdir, marker_name, marker_content)
                    for nid in alive_node_ids
                ]
                read_results = await asyncio.to_thread(ray.get, read_refs)
                mode = "shared" if all(read_results) else "per_node"
            finally:
                cleanup_refs = [
                    ray.remote(num_cpus=0)(_fs_probe_delete)
                    .options(scheduling_strategy=_affinity(nid))
                    .remote(apps_workdir, marker_name)
                    for nid in alive_node_ids
                ]
                try:
                    await asyncio.to_thread(ray.get, cleanup_refs)
                except Exception as exc:
                    self.logger.warning(
                        f"FS probe marker cleanup raised (continuing): {exc}"
                    )

            self._fs_topology_mode = mode
            self.logger.info(
                f"FS topology probe across {len(alive_node_ids)} Ray nodes ⇒ {mode}."
            )
            return mode

    @schema_method
    async def list_app_directories(
        self,
        context: Dict[str, Any] = Field(
            ...,
            description="Authentication context containing user information, automatically provided by Hypha during service calls.",
        ),
    ) -> List[Dict[str, Any]]:
        """
        Lists all application working directories under the BioEngine apps workspace.

        In v0.11.4+ the worker pod is filesystem-thin — app caches live on
        the Ray actor pods, not on the worker. The first call probes whether
        ``apps_workdir`` is shared across every Ray node (NFS RWX) or
        per-node (local disk), caches the result, then:

        - **shared FS**: dispatches one Ray task on any node and returns
          its entries directly.
        - **per-node FS**: dispatches one Ray task per Ray node, tags each
          entry with the source node, and returns the union (so the same
          ``application_id`` can appear once per node that cached it).

        This call is meant to be invoked on-demand from the BioEngine
        dashboard. The worker never runs it automatically.

        Returns:
            List of dictionaries, each with:
            - name: directory name as it exists on disk
            - application_id: the deployment id (worker-workspace prefix stripped),
              or None for legacy or unrecognised directories
            - path: absolute path to the directory on the Ray actor pod
            - is_running: True if a currently running app maps to this directory
            - size_bytes: total disk usage of the directory in bytes
            - last_used_unix: the most recent file mtime in the tree, as a
              Unix timestamp (float seconds). None if the directory is empty.
            - node_id: Ray node ID where this entry was observed (useful in
              per-node FS topologies; identifies which node holds the cache).

        Raises:
            PermissionError: If the caller is not a worker admin
            RuntimeError: If the worker is not initialized
        """
        self._check_initialized()
        check_permissions(
            context=context,
            authorized_users=self.admin_users,
            resource_name="listing app directories",
        )

        running = sorted(
            app_id
            for app_id, info in self._deployed_applications.items()
            if info["is_deployed"].is_set()
        )
        worker_workspace = self.server.config.workspace if self.server else "local"
        apps_workdir = str(self.app_builder.apps_workdir)
        prefix = f"{worker_workspace}-"

        mode = await self._detect_fs_topology()
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        alive_nodes = [n for n in ray.nodes() if n.get("Alive")]
        if not alive_nodes:
            return []

        if mode == "shared":
            target_nodes = [alive_nodes[0]]
        else:
            target_nodes = alive_nodes

        refs = [
            ray.remote(num_cpus=0)(_list_dirs_on_node)
            .options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node_id=n["NodeID"], soft=False
                )
            )
            .remote(apps_workdir, prefix, running, n["NodeID"])
            for n in target_nodes
        ]
        per_node_results = await asyncio.to_thread(ray.get, refs)
        merged: List[Dict[str, Any]] = []
        for chunk in per_node_results:
            merged.extend(chunk)
        merged.sort(key=lambda e: (e["name"], e.get("node_id") or ""))
        return merged

    @schema_method
    async def clear_app_directory(
        self,
        application_id: str = Field(
            ...,
            description="Application ID whose working directory should be deleted (e.g. 'model-runner'). Resolves to the worker-workspace-prefixed directory created by the builder, with a fallback to a bare directory name for legacy layouts.",
        ),
        context: Dict[str, Any] = Field(
            ...,
            description="Authentication context containing user information, automatically provided by Hypha during service calls.",
        ),
    ) -> Dict[str, Any]:
        """
        Deletes an application working directory from the BioEngine apps workspace.

        Routes through Ray tasks because the cache lives on the Ray actor
        pods, not on the worker (see ``list_app_directories``). On shared
        FS the deletion runs once on any node; on per-node FS it fans out
        to every node and deletes the directory wherever it exists.

        Refuses to delete if the application is currently running — stop it
        first with ``stop_app()``. Meant to be invoked on-demand from the
        BioEngine dashboard; the worker never runs it automatically.

        Args:
            application_id: Deployment id (e.g. ``"model-runner"``). The worker
                resolves the actual on-disk directory using its own workspace
                prefix (``<worker-workspace>-<application_id>``); a bare
                ``<application_id>`` directory is accepted as a fallback for
                caches created by earlier worker releases.

        Returns:
            Dict with ``mode`` (shared|per_node), ``deleted_on`` (list of node
            IDs where a directory was actually removed), and ``not_found_on``
            (list of node IDs that had no matching directory).

        Raises:
            PermissionError: If the caller is not a worker admin
            RuntimeError: If the worker is not initialized, the app is currently
                running, or every node's delete failed for a reason other than
                "not_found".
            ValueError: If no node had a matching directory, or
                application_id contains path separators or starts with a dot.
        """
        self._check_initialized()
        check_permissions(
            context=context,
            authorized_users=self.admin_users,
            resource_name=f"clearing app directory '{application_id}'",
        )

        # A leading dot is rejected along with path separators: the usage
        # ledger root is a dotted sibling of the app directories, so a bare
        # name is otherwise enough to rmtree every app's cumulative counts.
        if (
            "/" in application_id
            or "\\" in application_id
            or application_id.startswith(".")
        ):
            raise ValueError(
                f"application_id must be a plain name, not a path: '{application_id}'"
            )

        # Refuse if the app is currently running
        if application_id in self._deployed_applications:
            info = self._deployed_applications[application_id]
            if info["is_deployed"].is_set():
                raise RuntimeError(
                    f"Cannot clear directory for '{application_id}': application is currently running. "
                    "Stop it first with stop_app()."
                )

        apps_workdir = str(self.app_builder.apps_workdir)
        worker_workspace = self.server.config.workspace if self.server else "local"

        mode = await self._detect_fs_topology()
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        alive_nodes = [n for n in ray.nodes() if n.get("Alive")]
        if not alive_nodes:
            raise RuntimeError(
                f"No Ray nodes alive — cannot clear directory for '{application_id}'."
            )

        target_nodes = [alive_nodes[0]] if mode == "shared" else alive_nodes
        refs = [
            ray.remote(num_cpus=0)(_clear_dir_on_node)
            .options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node_id=n["NodeID"], soft=False
                )
            )
            .remote(apps_workdir, worker_workspace, application_id, n["NodeID"])
            for n in target_nodes
        ]
        results = await asyncio.to_thread(ray.get, refs)

        deleted_on = [r["node_id"] for r in results if r["ok"]]
        not_found_on = [r["node_id"] for r in results if r["error"] == "not_found"]
        hard_failures = [
            r for r in results if not r["ok"] and r["error"] != "not_found"
        ]

        if hard_failures:
            details = "; ".join(
                f"node={r['node_id']}: {r['error']}" for r in hard_failures
            )
            raise RuntimeError(
                f"Failed to delete directory for '{application_id}': {details}"
            )
        if not deleted_on:
            raise ValueError(
                f"No directory found for application '{application_id}' on any Ray node."
            )

        self.logger.info(
            f"Cleared app directory for '{application_id}' on nodes: {deleted_on}"
        )
        return {
            "mode": mode,
            "deleted_on": deleted_on,
            "not_found_on": not_found_on,
        }

    @schema_method
    async def list_apps(
        self,
        context: Dict[str, Any] = Field(
            ...,
            description="Authentication context containing user information, automatically provided by Hypha during service calls.",
        ),
    ) -> Dict[str, List[str]]:
        """
        Lists all available BioEngine application artifacts stored in the Hypha artifact manager.

        This method retrieves and returns information about all BioEngine applications that have been
        uploaded to the current workspace, including their manifest data and associated files.
        Each application artifact contains the necessary code, configuration, and dependencies
        needed to deploy a BioEngine application.

        Returns:
            Dictionary mapping artifact IDs to their metadata and files. Each entry contains:
            - manifest: Application configuration and deployment specifications
            - files: List of file names included in the artifact package

        Raises:
            PermissionError: If the user lacks admin permissions to list applications
            RuntimeError: If the Hypha server connection is not initialized
        """
        self._check_initialized()

        check_permissions(
            context=context,
            authorized_users=self.admin_users,
            resource_name=f"listing applications",
        )

        collection_id = f"{self.server.config.workspace}/applications"
        bioengine_apps_artifacts = await self.artifact_manager.list(collection_id)
        bioengine_apps = {}
        for artifact in bioengine_apps_artifacts:
            try:
                manifest = await self.artifact_manager.read(artifact.id)
                files = await self.artifact_manager.list_files(artifact.id)
                file_names = [file.name for file in files]
                bioengine_apps[artifact.id] = {
                    "manifest": manifest,
                    "files": file_names,
                }
            except Exception as e:
                self.logger.error(f"Error reading artifact '{artifact.id}': {e}")

        return bioengine_apps

    @schema_method
    async def get_app_manifest(
        self,
        artifact_id: str = Field(
            ...,
            description="Unique identifier of the application artifact to retrieve the manifest for. Can be either the full artifact ID (workspace/artifact-name) or just the artifact name if it belongs to the current workspace.",
        ),
        context: Dict[str, Any] = Field(
            ...,
            description="Authentication context containing user information, automatically provided by Hypha during service calls.",
        ),
    ) -> Dict[str, Any]:
        """
        Retrieves the manifest configuration of a specific BioEngine application artifact.

        This method fetches and returns the manifest.yaml content from the specified
        application artifact stored in the Hypha artifact manager. The manifest contains
        essential metadata and deployment specifications for the BioEngine application.

        Args:
            artifact_id: The unique identifier of the application artifact.

        Returns:
            Dictionary representing the manifest configuration of the application.

        Raises:
            ValueError: If the artifact doesn't exist or cannot be read
            PermissionError: If user lacks admin permissions to access applications
            RuntimeError: If Hypha connection is not available
        """
        self._check_initialized()

        check_permissions(
            context=context,
            authorized_users=self.admin_users,
            resource_name=f"accessing the artifact '{artifact_id}'",
        )

        # Get the full artifact ID
        self.logger.debug(f"Retrieving manifest for artifact '{artifact_id}'...")
        artifact_id = self._get_full_artifact_id(artifact_id)

        # Read and return the manifest
        try:
            manifest = await self.artifact_manager.read(artifact_id)
            return manifest
        except Exception as e:
            raise ValueError(
                f"Failed to read manifest for artifact '{artifact_id}': {e}"
            )

    @schema_method
    async def delete_app(
        self,
        artifact_id: str = Field(
            ...,
            description="Unique identifier of the application artifact to delete. Can be either the full artifact ID (workspace/artifact-name) or just the artifact name if it belongs to the current workspace.",
        ),
        context: Dict[str, Any] = Field(
            ...,
            description="Authentication context containing user information, automatically provided by Hypha during service calls.",
        ),
    ) -> None:
        """
        Permanently deletes a BioEngine application artifact from the Hypha artifact manager.

        This method removes the specified application artifact and all its associated files
        from the artifact manager. Once deleted, the artifact cannot be recovered and any
        running deployments using this artifact should be undeployed first.

        Warning: This operation is irreversible. Ensure you have backups if needed before deletion.

        Args:
            artifact_id: The artifact to delete. Must belong to the current workspace.

        Raises:
            ValueError: If the artifact doesn't exist, doesn't belong to current workspace,
                       or cannot be deleted
            PermissionError: If user lacks admin permissions to delete applications
            RuntimeError: If Hypha connection is not available
        """
        self._check_initialized()

        # Check user permissions
        check_permissions(
            context=context,
            authorized_users=self.admin_users,
            resource_name=f"deleting the artifact '{artifact_id}'",
        )

        # Get the full artifact ID
        self.logger.debug(f"Deleting artifact '{artifact_id}'...")
        artifact_id = self._get_full_artifact_id(artifact_id)

        # Ensure the artifact is in the correct workspace
        workspace = self.server.config.workspace
        if not artifact_id.startswith(f"{workspace}/"):
            raise ValueError(
                f"Artifact ID '{artifact_id}' does not belong to the current workspace '{workspace}'."
            )

        # Delete the artifact
        await self.artifact_manager.delete(artifact_id)

        # Verify deletion
        available_artifacts = await self.list_apps(context=context)
        if artifact_id in available_artifacts:
            raise ValueError(
                f"Artifact '{artifact_id}' could not be deleted. It still exists in the collection."
            )

        self.logger.info(f"Successfully deleted artifact '{artifact_id}'.")

    @schema_method
    async def delete_app_version(
        self,
        artifact_id: str = Field(
            ...,
            description="Identifier of the application artifact. Full ID (workspace/artifact-name) or just the name if it belongs to the current workspace.",
        ),
        version: str = Field(
            ...,
            description="Pre-release version to delete. Currently EVERY version is refused: deleting one, even the newest, can remove files from a released version and leaves files behind that the next upload contains (amun-ai/hypha#1072). Leave the version in place. Once deletes are possible again: the tag must contain 'dev' (e.g. '1.2.3-dev1'), because released versions are immutable, and it must be the artifact's newest committed version.",
        ),
        context: Dict[str, Any] = Field(
            ...,
            description="Authentication context containing user information, automatically provided by Hypha during service calls.",
        ),
    ) -> None:
        """
        Delete a single PRE-RELEASE version of an application artifact.

        CURRENTLY REFUSES EVERY VERSION. Publish 'X.Y.Z' and leave its 'X.Y.Z-devN'
        pre-releases in place. Deleting a version, even the newest, leaves its files
        behind on Hypha. The next upload then contains them, and a released version
        can lose files of the same name (amun-ai/hypha#1072).

        The refusal can be lifted (``_VERSION_DELETES_ARE_SAFE``) when the Hypha server
        runs the fix for that issue and a delete followed by an upload was checked
        there on a throwaway artifact.

        The rules that apply then: only versions whose tag contains 'dev' are
        deletable, so released versions stay permanent; the version must not be
        currently deployed on this worker; and nothing may have been committed
        after it.

        Args:
            artifact_id: The artifact whose version to delete (current workspace).
            version: The pre-release version tag (must contain 'dev').

        Raises:
            ValueError: always, for now (see above). Otherwise: version isn't a
                'dev' pre-release, is currently deployed, has later committed
                versions that the delete would corrupt, or the artifact isn't in
                this workspace.
            PermissionError: If the caller lacks admin permissions.
            RuntimeError: If the worker is not initialized.
        """
        self._check_initialized()

        check_permissions(
            context=context,
            authorized_users=self.admin_users,
            resource_name=f"deleting version '{version}' of artifact '{artifact_id}'",
        )

        if not _VERSION_DELETES_ARE_SAFE:
            raise ValueError(
                f"Refusing to delete version '{version}' of '{artifact_id}': deleting "
                f"any version, even the newest, can remove files from a released "
                f"version, and the next upload would contain files of the deleted one "
                f"(https://github.com/amun-ai/hypha/issues/1072). Leave the version in "
                f"place."
            )

        # Only pre-releases are deletable — a released version is immutable and
        # something may reference it (test-reports, the website version list).
        if "dev" not in str(version).lower():
            raise ValueError(
                f"Refusing to delete version '{version}': only pre-release versions "
                f"whose tag contains 'dev' (e.g. '1.2.3-dev1') can be deleted. "
                f"Released versions are permanent."
            )

        artifact_id = self._get_full_artifact_id(artifact_id)
        workspace = self.server.config.workspace
        if not artifact_id.startswith(f"{workspace}/"):
            raise ValueError(
                f"Artifact ID '{artifact_id}' does not belong to the current workspace '{workspace}'."
            )

        alias = artifact_id.split("/", 1)[1]
        for app_id, info in self._deployed_applications.items():
            if (
                info.get("artifact_id") in (artifact_id, alias)
                and str(info.get("version")) == str(version)
                and info["is_deployed"].is_set()
            ):
                raise ValueError(
                    f"Version '{version}' of '{artifact_id}' is currently deployed "
                    f"as application '{app_id}'. Stop it first with stop_app()."
                )

        # Hypha maps a version to its stored files by POSITION in this list, so
        # deleting one shifts every later version's payload down a slot: the next
        # version starts serving its predecessor's files under its own label, with
        # a 200 and a version list that still looks right. Position is what decides
        # that, not version ordering — the two disagree once a version has been
        # deleted and a lower one re-added. Read failures propagate on purpose: an
        # unverified delete is the one this guard exists to stop.
        artifact = await self.artifact_manager.read(artifact_id)
        committed = [v["version"] for v in (artifact.get("versions") or [])]
        if str(version) in committed:
            later = committed[committed.index(str(version)) + 1 :]
            if later:
                raise ValueError(
                    f"Refusing to delete version '{version}' of '{artifact_id}': "
                    f"{len(later)} version(s) were committed after it "
                    f"({', '.join(later)}), and deleting it would make each of them "
                    f"serve the preceding version's files under its own label, with "
                    f"no error anywhere. Leave the version in place."
                )

        await self.artifact_manager.delete(artifact_id, version=version)
        self.logger.info(
            f"Successfully deleted version '{version}' of artifact '{artifact_id}'."
        )

    async def _get_latest_artifact_version(self, artifact_id: str) -> Optional[str]:
        """The artifact's newest committed version, or None if it can't be read.

        Only used to report a stale inherited version, so a failure here must
        never block the deploy that is asking.
        """
        try:
            artifact = await self.artifact_manager.read(artifact_id)
            return latest_committed_version(artifact)
        except Exception as e:
            self.logger.debug(
                f"Could not read versions of artifact '{artifact_id}': {e}"
            )
            return None

    async def _warn_if_inherited_version_is_stale(
        self, application_id: str, artifact_id: str, version: Optional[str]
    ) -> None:
        """Warn when an update inherited a version the artifact has already moved past.

        An update without an explicit ``version`` redeploys whatever is already
        running, so a caller who has just uploaded newer code gets a successful
        deploy of the old one and nothing anywhere that says so. Pinning to an
        older version stays legal — it just stops being silent. The resolved
        version itself is already logged by the update branch below; only the
        mismatch is new signal.
        """
        if version is None:
            # The running app was itself deployed as "latest", so this update
            # resolves latest again and does roll forward.
            return

        latest_version = await self._get_latest_artifact_version(artifact_id)
        if latest_version and latest_version != version:
            self.logger.warning(
                f"Updating application '{application_id}' without a version: "
                f"keeping the running version {version!r}, but artifact "
                f"'{artifact_id}' now has {latest_version!r}. This redeploys the "
                f"code that is already running — pass version='{latest_version}' "
                f"to roll forward."
            )

    def _stop_left_behind_absences(self) -> dict:
        """Consecutive absences counted for entries a failed stop left behind: id -> count.

        SEPARATE from `_missing_from_status`, and the separation is a fix for a measured defect
        rather than a preference. This reconcile first reused the monitor's counter, reasoning
        that the monitor only walks `auto_redeploy` entries while a marked entry has the flag
        off, so the two could not collide. That is true of the marked ENTRY and false of the
        ID. `_missing_from_status` is keyed by application id, so once a redeploy installs a
        fresh dict under the same id — `auto_redeploy` True, no marker — the monitor reads the
        GHOST's accumulated count as the new application's. One incomplete Serve report then
        fires an immediate redeploy, logged as "absent for N consecutive checks" over checks
        that belonged to the dead entry, which is precisely what that tolerance exists to
        prevent. Recovery BY redeploy is how the measured incident's other ids came back, so
        the window is ordinary.

        Clearing the shared counter at this method's own exits does NOT fix it: the replacement
        dict carries no marker, so it is never a candidate here and no exit of this method ever
        runs for it. Nor may this method clear counts for non-candidates wholesale — the
        monitor's own legitimate counts live in that dict, and wiping them would disable the
        auto-redeploy tolerance outright. Not sharing is the only version with neither failure.

        Lazily, because ``AppsManager`` is also built with ``object.__new__`` on test and
        recovery paths that never run ``__init__``.
        """
        counts = getattr(self, "_stop_left_behind_absence_counts", None)
        if counts is None:
            counts = {}
            self._stop_left_behind_absence_counts = counts
        return counts

    def _in_flight_deploys(self) -> dict:
        """Mid-build deploys: application_id -> the version the caller asked for.

        A mapping rather than a set because the status surface has to be able to say WHICH
        version an update is heading for, and the resolved version does not exist until the
        build finishes. The value is therefore the REQUESTED version, and ``None`` means the
        caller named none and will get the artifact's latest.

        Lazily rather than relied upon from ``__init__``: ``AppsManager`` is also built with
        ``object.__new__`` and partially populated, in tests and on recovery paths that never
        run ``__init__``. Reading a missing attribute there would turn a status read or a
        deploy into an AttributeError — measured, it broke 66 existing arms before this
        accessor existed. A status call must never fail because of bookkeeping it only reads.
        """
        ids = getattr(self, "_deploying_application_ids", None)
        if ids is None:
            ids = {}
            self._deploying_application_ids = ids
        return ids

    @asynccontextmanager
    async def _mark_deploying(self):
        """Yield a function that marks an application id as mid-build, and always unmark.

        The unmark is in a ``finally`` on purpose. A marker left behind would make
        get_app_status report DEPLOYING for ever for a deploy that in fact failed -- a worse
        falsehood than the NOT_RUNNING this exists to replace. Every exit from deploy_app,
        including the ValueErrors it raises before the build and anything the build itself
        raises, therefore clears it.
        """
        marked = []

        def mark(application_id: str, requested_version: Optional[str]) -> None:
            # Store "latest" rather than None when the caller named no version. The value is
            # read back as "the version this deploy is heading for", and None there would be
            # indistinguishable from "no deploy in flight" -- which is the common case for an
            # update, since omitting the version is how a caller says "take the newest". No
            # artifact version is literally "latest", so the sentinel cannot collide with a
            # real one. The RESOLVED version is not available here: it does not exist until
            # the build returns.
            self._in_flight_deploys()[application_id] = requested_version or "latest"
            marked.append(application_id)

        try:
            yield mark
        finally:
            for application_id in marked:
                self._in_flight_deploys().pop(application_id, None)

    @schema_method
    async def deploy_app(
        self,
        artifact_id: str = Field(
            ...,
            description="Identifier of the application artifact to deploy. Can be either the full artifact ID (workspace/artifact-name) or just the artifact name if it belongs to the current workspace.",
        ),
        version: Optional[str] = Field(
            None,
            description="Specific version of the artifact to deploy. If not provided, deploys the latest available version of the artifact. If not specified, uses the latest version for a new application, or preserves the previously deployed version if updating an existing application (only when application_id is specified). The version actually deployed is returned as the 'version' field, and 'version_source' says whether it was 'requested', resolved to 'latest', or 'inherited' from the running application — check it if you omit this parameter and expect to roll forward.",
        ),
        application_id: Optional[str] = Field(
            None,
            description="Unique identifier for this deployment instance. If not provided, a random unique ID will be automatically generated. To update an existing application, provide its application_id.",
        ),
        application_kwargs: Optional[Dict[str, Dict[str, Any]]] = Field(
            None,
            description="Keyword arguments to set for each deployment. Dictionary where keys are deployment class names and values are dictionaries of keyword arguments. If not specified, uses default parameters for a new application, or preserves previous values if updating an existing application (only when application_id is specified).",
            examples=[
                {"DeploymentClass": {"init_parameter": 50.0}},
                {
                    "DeploymentClass1": {"text": "Hello World!"},
                    "DeploymentClass2": {"x": 3, "y": 10},
                },
            ],
        ),
        application_env_vars: Optional[Dict[str, Dict[str, str]]] = Field(
            None,
            description="Environment variables to set for each deployment. Dictionary where keys are deployment class names and values are dictionaries of environment variables. If not specified, uses defaults for a new application, or preserves previous values if updating an existing application (only when application_id is specified).",
            examples=[
                {"DeploymentClass": {"KEY": "VALUE"}},
                {
                    "DeploymentClass1": {"TEST_VARIABLE": "1"},
                    "DeploymentClass2": {"ENV_VAR": "example"},
                },
            ],
        ),
        hypha_token: str = Field(
            None,
            description="Hypha connection token to set as environment variable 'HYPHA_TOKEN' inside the application's Ray actor. Required for apps whose code reads HYPHA_TOKEN at startup (e.g. apps that authenticate to BioEngine datasets, read private artifacts, or call back to Hypha as the logged-in user). Give an app a token only if it needs one, since the app can act with everything that token allows. If omitted: when redeploying an instance this worker deployed (matching application_id), the previously stored token is preserved. To deploy with no token at all, pass an empty string: nothing is injected, and on an update the previously stored token is cleared rather than preserved. The empty string is the only way to express that, because an omitted argument and an explicit null are indistinguishable over RPC. An app the worker adopted rather than deployed holds no stored token, so an omitted hypha_token injects nothing and the update fails like a fresh instance; adoption is what happens after a worker restart, or when the worker attaches to a Ray cluster already running apps. Pass this parameter on every update that needs a token rather than inferring that you can omit it: get_app_status reports 'recovered_app': true for an adopted app, which guarantees no token is stored, but 'recovered_app': false does not guarantee one is. On a fresh instance the actor receives no token and any app reading HYPHA_TOKEN at __init__ will fail. Do not deliver the token through application_env_vars (or the CLI's '--env HYPHA_TOKEN=...' flag) instead: when this parameter is set it is unmasked into the replica environment after the plain variables and overwrites them, and when it is omitted the plain value does reach the replica but is stripped from the state the worker persists to recover applications, so a redeploy of an adopted app loses it. Nothing raises either way. Always use this parameter. This token is per deployment, not per worker: each deploy_app call can carry a different token and each is independently revocable, so instances writing to one shared artifact should each get their own account's token rather than sharing one admin token. It cannot be narrowed below workspace scope, however — Hypha has no artifact-scoped credential an app can connect with — so a token able to write an artifact in workspace W carries W's full reach.",
        ),
        disable_gpu: bool = Field(
            None,
            description="Set to true to disable GPU usage for this deployment, forcing it to run on CPU only. Useful for testing or when GPU resources are limited. If not specified, uses False (GPU enabled if available) for a new application, or preserves the previous setting if updating an existing application (only when application_id is specified).",
        ),
        max_ongoing_requests: int = Field(
            None,
            description="How many callers the application's ProxyDeployment admits at once, across the whole instance — the limit the 'at capacity' rejection is counted against. Higher values allow more parallelism but use more memory. This is NOT the per-replica cap: `@bioengine.app(max_ongoing_requests=...)` in the app's own source is a separate Ray Serve limit on one replica of one deployment, and the two are independent: setting either does not change the other. get_app_status reports this one at the top level and each deployment's decorator value under `deployments.<ClassName>.max_ongoing_requests`. If not specified, uses 10 for a new application, or preserves the previous value if updating an existing application (only when application_id is specified).",
        ),
        proxy_memory_in_gb: float = Field(
            None,
            description="Memory reservation (in GiB) for the application's ProxyDeployment — the actor that terminates the WebSocket/WebRTC connection and forwards client payloads to the compute deployments. Ray uses this as a scheduling hint (places the proxy on a node with at least this much free memory), not a hard runtime cap. Together with `max_ongoing_requests`, it bounds the worst-case memory pressure on whatever node receives the proxy, biasing placement away from resource-tight nodes (e.g. the head). If not specified, uses 0.5 for a new application, or preserves the previous value if updating an existing application (only when application_id is specified). Typical values: 0.5-4 GiB; raise for apps expecting large image/array uploads.",
        ),
        auto_redeploy: bool = Field(
            None,
            description="If set to true, the worker's monitoring loop fires a fresh deploy_app whenever Ray Serve reports this application as DEPLOY_FAILED or missing, or as UNHEALTHY without being able to repair it itself. A single failed replica is replaced by Ray Serve alone, and the healthy replicas and their running work are kept. Subsequent failures back off exponentially per-app (10s, 20s, 40s, … capped at 10 min) so a persistently broken app does not retry-storm; the backoff clears the moment the app is observed healthy again. If not specified, uses True for a new application (including --startup-applications entries), or preserves the previous setting if updating an existing application (only when application_id is specified). Pass false explicitly to opt out. Attempts are bounded: after repeated consecutive failures the worker gives up and reports auto_redeploy_exhausted_at rather than retrying forever.",
        ),
        debug: bool = Field(
            None,
            description="Set to true to enable debug logging for the whole application with all its deployments. If not specified, uses False for a new application, or preserves the previous setting if updating an existing application (only when application_id is specified).",
        ),
        ice_servers: Optional[List[Dict[str, Any]]] = Field(
            None,
            description='Custom ICE server configurations for WebRTC connections. If provided, these are used instead of fetching from the default Hypha TURN server endpoint. Each entry should have a \'urls\' key and optionally \'username\' and \'credential\' for TURN servers. Example: [{"urls": "stun:stun.example.com:19302"}, {"urls": "turn:turn.example.com:3478", "username": "user", "credential": "pass"}]. If not specified, ICE servers are fetched automatically.',
            examples=[
                [{"urls": "stun:stun.example.com:19302"}],
                [
                    {"urls": "stun:stun.example.com:19302"},
                    {
                        "urls": "turn:turn.example.com:3478",
                        "username": "user",
                        "credential": "pass",
                    },
                ],
            ],
        ),
        authorized_users: Optional[Dict[str, List[str]]] = Field(
            None,
            description="Per-method access control for the deployed application. Keys are method names or '*' (wildcard for all methods). Values are lists of allowed user IDs or email addresses; use ['*'] for public access. Method-specific entries take precedence over the wildcard. The user calling deploy_app is always granted access to all methods. If not specified, the manifest's authorized_users field is used as a wildcard rule for all methods, or the previous value is preserved when updating an existing application.",
            examples=[
                {"*": ["*"]},
                {"*": ["user@lab.edu"], "run_inference": ["*"]},
                {"train": ["admin@lab.edu"], "infer": ["*"]},
            ],
        ),
        scaling: Optional[Dict[str, Dict[str, Any]]] = Field(
            None,
            description="Per-user-deployment scaling map keyed by the @bioengine.app class name (as shown under 'deployments' in get_app_status). Each entry is {'num_replicas': int} or {'autoscaling_config': {'min_replicas': int, 'max_replicas': int, ...}} — the two are mutually exclusive per Ray Serve. A class absent from the map gets no override at all: it keeps whatever num_replicas or autoscaling_config its own @bioengine.app decorator declared, and runs at one fixed replica only if the decorator declares neither — so omitting an entry does NOT pin a class that autoscales itself. The ProxyDeployment is always one replica and not addressable. On update (matching application_id) the full map replaces the previous one — pass the previous value back unmodified for any deployment you don't want to change. If not specified: empty map for a new app, preserved from the previous deploy when updating.",
            examples=[
                {"DemoApp": {"num_replicas": 3}},
                {
                    "EntryDeployment": {
                        "autoscaling_config": {
                            "min_replicas": 1,
                            "max_replicas": 8,
                            "target_ongoing_requests": 4,
                        }
                    },
                    "RuntimeDeployment": {"num_replicas": 1},
                },
            ],
        ),
        context: Dict[str, Any] = Field(
            ...,
            description="Authentication context containing user information, automatically provided by Hypha during service calls.",
        ),
    ) -> Dict[str, Any]:
        """
        Deploys or updates a BioEngine application from an artifact to Ray Serve with comprehensive lifecycle management.

        This method downloads the specified application artifact, configures it according to the
        provided parameters, and creates a running deployment in the Ray Serve cluster. The
        deployment will be automatically registered as a service and made available for use.

        Deployment Process:
        1. Downloads and validates the application artifact
        2. Checks resource availability (CPU, GPU, memory)
        3. Configures the Ray Serve deployment with specified parameters
        4. Starts the deployment and monitors its health
        5. Registers the application as a callable service

        Update Process (when application_id already exists):
        1. Preserves the original creation time (started_at)
        2. Uses previous parameter values for any unspecified parameters
        3. Downloads and rebuilds the application from the artifact
        4. Updates last_updated_at and last_updated_by timestamps
        5. Redeploys with new configuration

        The deployment finishes in the background, but this method is NOT immediate, and
        it holds the deployment lock for everything below — so a call also waits out any
        other caller's deploy_app in full, which on a busy worker is the likeliest reason
        for a slow one. Awaited before the background task is created, in this order: the
        in-flight deployment of this application_id is cancelled if there is one (up to
        60 s, update path only), the application is BUILT, the running Serve application is
        deleted if its source changed (update path only), and cluster resources are
        checked. A caller can therefore see its own RPC time out while the deployment goes
        on to SUCCEED. Treat a timeout here as "unknown, probably still running" rather
        than redeploying.

        Pass your own application_id to make that survivable: a retry then resolves to an
        update of the same application, and get_app_status(application_ids=[...]) can be
        read for what actually happened. With application_id omitted, every attempt
        generates a fresh random id, so a retry after a timeout leaves a SECOND instance
        running — and the first one's id was only in the return value the timeout
        discarded.

        Resource Management:
        - Automatically scales Ray cluster if needed (SLURM mode)
        - Validates resource requirements before deployment
        - Supports both CPU and GPU deployments
        - Configurable request concurrency limits

        Returns:
            A dictionary describing what was deployed:

            - ``application_id``: unique ID of the deployment. Use this ID to
              monitor, update, or undeploy the application.
            - ``artifact_id``: fully-qualified ``workspace/artifact-name``, which
              may differ from the ``artifact_id`` argument if a bare name was
              passed.
            - ``version``: the artifact version actually deployed. ``None`` if
              the artifact has no committed versions at all.
            - ``version_source``: how that version was chosen — ``"requested"``
              (the caller named it), ``"latest"`` (the caller named none and got
              the artifact's newest committed version), or ``"inherited"`` (the
              caller named none and got the version already running under this
              ``application_id``). A caller that omits ``version`` expecting to
              roll forward must treat ``"inherited"`` as "this did not deploy my
              new code" — that case is otherwise indistinguishable from success.

            ``"requested"`` is the argument echoed back, not an independent
            confirmation: an explicit ``version`` either resolves to itself or
            raises, so there is no reachable "asked for X, got Y" state to test
            for. Under ``BIOENGINE_LOCAL_ARTIFACT_PATH`` there is no artifact
            history, so ``"latest"`` there means the local manifest's version (or
            the literal ``"local"``), not the newest committed one.

        Raises:
            ValueError: If artifact doesn't exist, deployment configuration is invalid,
                       or insufficient resources are available
            PermissionError: If user lacks admin permissions to deploy applications
            RuntimeError: If Ray cluster is unavailable or deployment initialization fails
        """
        # Only allow one deployment task creation at a time
        # This ensures unique application_id and prevents race conditions
        async with self._deployment_lock, self._mark_deploying() as mark_deploying:
            self._check_initialized()

            # Get the full artifact ID
            artifact_id = self._get_full_artifact_id(artifact_id)

            # Check user permissions
            check_permissions(
                context=context,
                authorized_users=self.admin_users,
                resource_name=f"deploying an application from artifact '{artifact_id}'",
            )
            user_id = context["user"]["id"]

            # Ahead of check_connection below, so a wrong type is named even when
            # the cluster is down: otherwise the caller is told "Ray cluster is not
            # running" and never hears which argument of theirs was wrong. Placed
            # after check_permissions so an unauthorised caller still gets
            # PermissionError first. Re-checked at the call site below, which is
            # where the key names are validated.
            _require_deployment_map(scaling, "scaling")

            # Verify Ray is initialized
            await self.ray_cluster.check_connection()

            # Generate a new application ID if not provided
            if not application_id:
                application_id = await self._generate_application_id()

            runs_as = _PIN_OF_THE_START.get() or "caller"

            # Check if this is an update to an existing application
            is_update = application_id in self._deployed_applications

            # How the deployed version was chosen, reported back to the caller so
            # it never has to re-derive it. "inherited" is the one that surprises:
            # the caller named no version and got the one already running rather
            # than the artifact's newest.
            version_source = "requested" if version is not None else "latest"

            # For updates, preserve original creation time and inherit unspecified parameters
            if is_update:
                existing_app = self._deployed_applications[application_id]
                started_at = existing_app["started_at"]
                last_updated_at = time.time()  # Update time for updates

                # Inherit previous parameters if not specified
                version_inherited = version is None
                if version is None:
                    version = existing_app["version"]
                    if version is not None:
                        version_source = "inherited"
                if application_kwargs is None:
                    application_kwargs = existing_app["application_kwargs"]
                if application_env_vars is None:
                    redacted = existing_app.get("redacted_env_var_keys") or {}
                    if redacted:
                        lost = ", ".join(
                            f"{cls}: {', '.join(keys)}"
                            for cls, keys in sorted(redacted.items())
                        )
                        raise ValueError(
                            f"Application '{application_id}' was adopted from a "
                            f"running Ray Serve application, and the secrets it "
                            f"was deployed with are deliberately not part of the "
                            f"recovery blob ({lost}). Redeploying without "
                            f"application_env_vars would start it with fewer "
                            f"environment variables than the running replicas "
                            f"have. Pass application_env_vars explicitly."
                        )
                    application_env_vars = existing_app["application_env_vars"]
                # Must stay an identity check: an empty hypha_token is an
                # explicit request to run without one, and inheriting on falsy
                # would silently hand the app back the token it asked to drop.
                if hypha_token is None:
                    hypha_token = existing_app["hypha_token"]
                    runs_as = existing_app.get("runs_as") or runs_as
                elif hypha_token == "" and existing_app["hypha_token"]:
                    self.logger.info(
                        f"Update to application '{application_id}' carries an "
                        f"empty hypha_token: clearing the token it was deployed "
                        f"with, replicas will start with no HYPHA_TOKEN. Pass a "
                        f"token to keep one."
                    )
                if disable_gpu is None:
                    disable_gpu = existing_app["disable_gpu"]
                if max_ongoing_requests is None:
                    max_ongoing_requests = existing_app["max_ongoing_requests"]
                if proxy_memory_in_gb is None:
                    proxy_memory_in_gb = existing_app.get("proxy_memory_in_gb", 0.5)
                if auto_redeploy is None:
                    auto_redeploy = existing_app["auto_redeploy"]
                if debug is None:
                    debug = existing_app.get("debug", False)
                if ice_servers is None:
                    ice_servers = existing_app.get("ice_servers", None)
                if authorized_users is None:
                    authorized_users = existing_app.get("authorized_users", None)
                # Inherit per-deployment scaling when caller didn't provide one
                # (same pattern as the other update-inheritance fields above).
                if scaling is None:
                    scaling = dict(existing_app.get("scaling") or {})

                if version_inherited:
                    await self._warn_if_inherited_version_is_stale(
                        application_id, artifact_id, version
                    )
            else:
                # For new applications, set creation time and default values
                started_at = time.time()
                last_updated_at = started_at  # Same as started_at for new applications

                # Set default values for None parameters
                if application_kwargs is None:
                    application_kwargs = {}
                if application_env_vars is None:
                    application_env_vars = {}
                if disable_gpu is None:
                    disable_gpu = False
                if max_ongoing_requests is None:
                    max_ongoing_requests = 10
                if proxy_memory_in_gb is None:
                    proxy_memory_in_gb = 0.5
                if auto_redeploy is None:
                    # TRUE by default. A sub-minute Hypha outage permanently kills
                    # a replica that is still STARTING, while one already RUNNING
                    # rides it out — so the app that dies is the one nobody is
                    # watching yet, and it stays dead until a human notices.
                    # Observed in production as a 19-hour outage of exactly that
                    # shape: a replica died during a brief platform gap and
                    # nothing brought it back.
                    #
                    # Defaulting this on used to mean trading a dead app for
                    # indefinite retries. It no longer does: attempts are bounded
                    # to _REDEPLOY_MAX_ATTEMPTS consecutive failures, after which
                    # the worker gives up, logs it, and reports
                    # auto_redeploy_exhausted_at on the app's status. This default
                    # MUST NOT land without that bound.
                    #
                    # An explicit auto_redeploy=False still opts out, and an UPDATE
                    # that omits the argument still preserves whatever the running
                    # instance had — handled above, not here.
                    auto_redeploy = True
                if debug is None:
                    debug = False
                # ice_servers defaults to None (fetch from URL)
                # authorized_users defaults to None (use manifest value)
                if scaling is None:
                    scaling = {}

            # Caller identity and admin users for injection into authorized_users by the builder
            user_email = context["user"].get("email", "")

            # scaling's TYPE is checked outside _validate_scaling_map below: that
            # one also checks the keys against the user @bioengine.app class
            # names, which only exist after build() has minted a Hypha token and
            # run the introspect Ray task. A wrong type would otherwise cost all
            # of that before raising. The binding check is the copy hoisted above
            # check_connection; this one is kept so the refusal does not depend on
            # a single call site surviving a later edit, and because the update
            # branch above can rebind scaling between the two.
            _require_deployment_map(scaling, "scaling")

            # Validate application_kwargs
            if not isinstance(application_kwargs, dict):
                raise ValueError(
                    "application_kwargs must be a dictionary of keyword arguments."
                )
            # Ensure all values are dictionaries
            for key, value in application_kwargs.items():
                if not isinstance(value, dict):
                    raise ValueError(
                        f"Value for '{key}' in application_kwargs must be a dictionary."
                    )

            # Validate application_env_vars
            if not isinstance(application_env_vars, dict):
                raise ValueError(
                    "application_env_vars must be a dictionary of environment variables."
                )
            for key, value in application_env_vars.items():
                if not isinstance(value, dict):
                    raise ValueError(
                        f"Value for '{key}' in application_env_vars must be a dictionary."
                    )

            # Both strings are built by `describe_deploy_arguments`, which masks a value
            # whose key opts in with an underscore OR whose value is itself credential-
            # shaped. Keying only on the name failed open for every spelling nobody
            # anticipated, and this log outlives the pod that wrote it.
            #
            # It lives in utils.redaction rather than inline here so a test can render its
            # OUTPUT and assert the secret literal is absent. Inline, the only testable
            # property was "deploy_app mentions the matcher somewhere", which stayed true
            # with the guard deleted from the cleartext half.
            kwargs_str, env_vars_str = describe_deploy_arguments(
                application_kwargs, application_env_vars
            )

            if is_update:
                # If already deployed, cancel the existing deployment task to update deployment in a new task
                self.logger.info(
                    f"User '{user_id}' is updating existing application '{application_id}' from artifact '{artifact_id}', "
                    f"version '{version}'; kwargs: {kwargs_str}; env_vars: {env_vars_str}"
                )
                await self._cancel_deployment_process(application_id=application_id)
            else:
                # Create a new application
                self.logger.info(
                    f"User '{user_id}' is deploying new application '{application_id}' from artifact '{artifact_id}', "
                    f"version '{version}'; kwargs: {kwargs_str}; env_vars: {env_vars_str}"
                )

            # Mark the id as mid-build BEFORE the build starts. This window is the only
            # one in which a caller's deploy_app RPC can time out, and until the
            # registration below the application is tracked nowhere else.
            mark_deploying(application_id, version)

            # A pin of the start whose version runs already keeps the files of that
            # deployment, also under a new worker. Only a deploy_app takes others.
            keeps = (
                _PIN_OF_THE_START.get()
                and is_update
                and existing_app["recovered_app"]
                and (artifact_id, version)
                == (existing_app["artifact_id"], existing_app["version"])
            )

            # Build the application first to validate format and catch errors early
            app = await self.app_builder.build(
                application_id=application_id,
                artifact_id=artifact_id,
                version=version,
                application_kwargs=application_kwargs,
                application_env_vars=application_env_vars,
                hypha_token=hypha_token,
                disable_gpu=disable_gpu,
                max_ongoing_requests=max_ongoing_requests,
                proxy_memory_in_gb=proxy_memory_in_gb,
                debug=debug,
                started_at=started_at,
                last_updated_at=last_updated_at,
                last_updated_by=user_id,
                auto_redeploy=auto_redeploy,
                ice_servers=ice_servers,
                authorized_users=authorized_users,
                deploying_user=(user_id, user_email),
                admin_users=self.admin_users,
                scaling=scaling,
                runs_as=runs_as,
                source_digest=existing_app.get("source_digest") if keeps else None,
            )

            # Validate scaling map against the user @bioengine.app classes the
            # introspect task discovered. The ProxyDeployment is intentionally
            # not in the spec — it always runs as a single replica.
            user_deployment_names = sorted(
                meta["qualname"].split(".")[-1] for meta in app.spec["classes"].values()
            )
            _validate_scaling_map(scaling, user_deployment_names, application_id)

            # ADMISSION FIRST. This refuses with a ValueError when no node can
            # hold the request, so nothing below it may have destroyed the
            # running application: a refused update leaves the old one serving
            # at its old version. For an update the check credits this
            # application's own reservation back before comparing, so an update
            # that only fits once the old replicas go is still admitted without
            # deleting them first.
            resource_shortfall = await self._check_resources(
                application_id=application_id,
                required_resources=app.metadata["resources"],
                proxy_memory_in_gb=proxy_memory_in_gb,
            )

            # A content change (new version, different artifact, or the same
            # version string re-staged with different files) must reach every
            # replica. serve.run's in-place update can silently reuse replicas —
            # at num_replicas=1 with no surge headroom (e.g. a single GPU) the
            # old replica keeps serving the module it imported at first start.
            # Delete first so the slot frees and fresh replicas load the new
            # source. Clear is_deployed so the monitor loop doesn't fire a
            # redundant redeploy during the delete→rebuild window.
            #
            # This runs AFTER the build because only the build fingerprints the
            # files it actually synced. A version string cannot see content that
            # changed underneath it, so a re-staged version took the in-place
            # serve.run path while _ensure_source had already refreshed the
            # source on disk.
            #
            # It runs AFTER _check_resources, which is admission: a refused
            # update must not have deleted anything. This block used to run
            # first, justified as releasing the old app's reservation before
            # free capacity was measured — but _check_resources already credits
            # that reservation itself, per node, for an update (see
            # `current_resources` there), so the delete was never what made an
            # in-place update fit. Deleting first only meant that an update
            # which the check then refused left the caller with no running
            # application and no new one.
            if is_update:
                new_signature = app.metadata.get("source_signature")
                # What runs is what the last worker has deployed.
                running = (
                    existing_app.get("handed_over_to")
                    or existing_app.get("version_kept")
                    or existing_app
                )
                old_signature = running.get("source_signature")
                content_changed = (
                    artifact_id != running["artifact_id"]
                    or app.metadata["version"] != running["version"]
                    # Both known and different: files changed under one version.
                    # Either unknown: fall back to the identity check above
                    # rather than restarting a healthy app on a config-only
                    # update (an app recovered from a worker released before
                    # source signatures existed carries none).
                    or (
                        new_signature is not None
                        and old_signature is not None
                        and new_signature != old_signature
                    )
                )
                if self.app_claims:
                    # Before the delete, which the other worker must not repair.
                    await self.app_claims.claim(
                        application_id, "deploy", app.metadata["version"], artifact_id
                    )
                if _PIN_OF_THE_START.get() is not None and await self._is_left_running(
                    application_id, app, hypha_token, runs_as
                ):
                    return {
                        "application_id": application_id,
                        "artifact_id": artifact_id,
                        "version": app.metadata["version"],
                        "version_source": version_source,
                    }
                if content_changed:
                    # Remember whether this application was actually serving, so a failed delete
                    # can put the flag back exactly as it found it rather than guessing.
                    was_deployed = existing_app["is_deployed"].is_set()
                    existing_app["is_deployed"].clear()
                    try:
                        await self.ray_cluster.call_with_reconnect(
                            serve.delete, application_id
                        )
                        self.logger.info(
                            f"Deleted Ray Serve application '{application_id}' "
                            f"before redeploy so replicas are recreated with "
                            f"the new source."
                        )
                    except Exception as delete_err:
                        # ABORT, do not continue. This used to only log, and the redeploy carried
                        # on as though the old application were gone. Measured live with an
                        # injected delete failure: the call RETURNED SUCCESS and `get_app_status`
                        # reported the new version and RUNNING while the OLD code was still
                        # answering. On a cluster with surge headroom `serve.run` then replaced
                        # the replica within seconds, so the stale answer is a WINDOW rather than
                        # a permanent state -- but it is a window in which every observable a
                        # caller or a dashboard reads already says the new version is live, and
                        # only calling the application could tell otherwise.
                        #
                        # Whether it can last indefinitely is NOT measured. The case to suspect is
                        # the one the comment above describes: `num_replicas=1` with nowhere to
                        # put a surge replica, e.g. a single GPU, where there is no second slot to
                        # roll into. That has not been reproduced either way.
                        #
                        # A deploy that reports the requested version must mean that version is
                        # serving by the time it returns; returning the error is what keeps that
                        # true, and it does not depend on how long the window lasts.
                        #
                        # Restoring is_deployed. The tracked entry is only replaced further
                        # below, so nothing else here has moved. How much of the application
                        # survives, though, depends on HOW the delete failed, and this code
                        # cannot tell:
                        #   * the injected fault the tests use raises before Serve is asked to
                        #     do anything, so nothing was torn down;
                        #   * a real failure -- a timeout, say -- can land after Serve has begun
                        #     tearing replicas down, leaving the application partly gone. That
                        #     is why the raised error says it was NOT CONFIRMED deleted.
                        # The flag is restored in BOTH cases deliberately. is_deployed means
                        # "this entry is not mid-redeploy", not "this application is healthy":
                        # with it set, the monitor evaluates the app and reports it UNHEALTHY or
                        # missing from status if it is damaged, which is the honest outcome.
                        # Leaving it clear would instead suppress that reporting and present a
                        # half-deleted application as a redeploy still in progress, which is the
                        # one state that is certainly false.
                        if was_deployed:
                            existing_app["is_deployed"].set()
                        self.logger.error(
                            f"Error deleting Ray Serve application "
                            f"'{application_id}' before redeploy: {delete_err}"
                        )
                        raise RuntimeError(
                            f"Aborting update of application '{application_id}': the running "
                            f"application could not be deleted, so the new version cannot be "
                            f"guaranteed to replace it. No new version was deployed; the old "
                            f"application was NOT CONFIRMED DELETED and may be partially torn "
                            f"down, so check it before relying on it. Recorded version: "
                            f"'{existing_app['version']}'. Cause: {delete_err}"
                        ) from delete_err

            # Derive static site URL from the manifest's frontend_entry field.
            # If frontend_entry is set, view_config was configured during upload_app.
            static_site_url = None
            if app.metadata.get("frontend_entry"):
                static_site_url = get_static_site_url(
                    artifact_id=artifact_id,
                    server_url=self.server.config.public_base_url,
                )

            # Store deployment state with proper timestamps
            self._stopped_here -= {application_id}
            self._deployed_applications[application_id] = {
                "display_name": app.metadata["name"],
                "description": app.metadata["description"],
                "artifact_id": artifact_id,
                "version": app.metadata["version"],
                "source_signature": app.metadata.get("source_signature"),
                "source_digest": app.metadata.get("source_digest"),
                "framework_id": app.metadata.get("framework_id"),
                "settings_fingerprint": app.metadata.get("settings_fingerprint"),
                "token_dates": app.metadata.get("token_dates"),
                "application_kwargs": app.metadata["application_kwargs"],
                "application_env_vars": app.metadata["application_env_vars"],
                "redacted_env_var_keys": {},
                "hypha_token": hypha_token,
                "runs_as": runs_as,
                "disable_gpu": disable_gpu,
                "max_ongoing_requests": max_ongoing_requests,
                "proxy_memory_in_gb": proxy_memory_in_gb,
                "scaling": dict(app.scaling or {}),
                "application_resources": app.metadata["resources"],
                "resource_shortfall": resource_shortfall,
                "authorized_users": app.metadata["authorized_users"],
                "available_methods": app.metadata["available_methods"],
                "static_site_url": static_site_url,
                "started_at": started_at,  # Preserved from original deployment or set for new application
                "last_updated_at": last_updated_at,  # Same as started_at for new, current time for updates
                "last_updated_by": user_id,
                "deployed_by_worker_client_id": app.metadata[
                    "deployed_by_worker_client_id"
                ],
                "proxy_actor_name": app.metadata.get("proxy_actor_name"),
                "proxy_service_token_issued_at": app.metadata[
                    "proxy_service_token_issued_at"
                ],
                "proxy_service_token_ttl_seconds": app.metadata[
                    "proxy_service_token_ttl_seconds"
                ],
                "entry_deployment_name": _entry_deployment_name(
                    app.spec.get("entry_id")
                ),
                "built_app": app,
                "auto_redeploy": auto_redeploy,
                "ice_servers": ice_servers,
                "debug": debug,
                "deployment_task": None,  # Control task for app deployment
                "is_deployed": asyncio.Event(),  # Track the deployment process
                "undeployment_task": None,  # Control task for app undeployment
                "recovered_app": False,
            }

            # Create and start the deployment task
            deployment_task = asyncio.create_task(
                self._deploy_application(application_id=application_id),
                name=f"Deploy_{application_id}",
            )
            self._deployed_applications[application_id][
                "deployment_task"
            ] = deployment_task

            return {
                "application_id": application_id,
                "artifact_id": artifact_id,
                "version": app.metadata["version"],
                "version_source": version_source,
            }

    @schema_method
    async def stop_app(
        self,
        application_id: str = Field(
            ...,
            description="Unique identifier of the deployed application to remove. This is the 'application_id' field of the dictionary that deploy_app() returned.",
        ),
        context: Dict[str, Any] = Field(
            ...,
            description="Authentication context containing user information, automatically provided by Hypha during service calls.",
        ),
    ) -> None:
        """
        Gracefully removes a deployed application from the Ray Serve cluster.

        This method stops the specified application deployment, cleans up all associated
        resources, and removes it from the internal tracking system. The application
        will no longer be available for serving requests after undeployment.

        Undeployment Process:
        1. Validates that the application is currently deployed
        2. Cancels the deployment task to initiate graceful shutdown
        3. Removes the application from Ray Serve
        4. Cleans up internal state and resource tracking
        5. Updates service registrations

        The undeployment happens asynchronously - this method returns immediately
        after initiating the shutdown process. The actual cleanup occurs in the
        background and may take a few moments to complete.

        Args:
            application_id: The deployment to remove. Must be currently deployed.

        Raises:
            RuntimeError: If the application is not currently deployed or if
                         Ray cluster connection is unavailable
            PermissionError: If user lacks admin permissions to undeploy applications

        Note:
            Once undeployed, the application ID becomes available for reuse.
            Any clients connecting to this application will receive errors.
        """
        self._check_initialized()

        # Verify Ray is initialized
        await self.ray_cluster.check_connection()

        # Check user permissions
        check_permissions(
            context=context,
            authorized_users=self.admin_users,
            resource_name=f"undeploying the application '{application_id}'",
        )
        user_id = context["user"]["id"]

        # Check if application is currently deployed
        if application_id not in self._deployed_applications:
            raise RuntimeError(
                f"Application '{application_id}' is not currently deployed. "
                "Applications started outside of BioEngine cannot be stopped using this method."
            )

        # Start the undeployment in the background
        undeployment_task = asyncio.create_task(
            self._undeploy_application(
                application_id=application_id,
                user_id=user_id,
            )
        )
        # Do NOT replace the handle to an undeployment that is still running. A second stop of
        # the same application is a no-op inside _undeploy_application (it returns as soon as it
        # sees `stopping`), so the new task finishes almost at once — and overwriting the handle
        # with it would leave the stored handle pointing at a COMPLETED no-op while the task
        # actually tearing the application down was referenced by nothing. Whoever awaits this
        # handle to decide whether teardown finished would then be told it had: stop_all_apps
        # awaits exactly this, with a timeout. The new task is still created so the no-op logs
        # itself for an operator; only the handle is kept pointing at the real work.
        in_flight = self._deployed_applications[application_id].get("undeployment_task")
        if in_flight is None or in_flight.done():
            self._deployed_applications[application_id][
                "undeployment_task"
            ] = undeployment_task

    @schema_method
    async def stop_all_apps(
        self,
        timeout_seconds: int = Field(
            APP_TEARDOWN_BUDGET_SECONDS,
            description="Timeout in seconds to wait for each application to undeploy gracefully.",
        ),
        context: Dict[str, Any] = Field(
            ...,
            description="Authentication context containing user information, automatically provided by Hypha during service calls.",
        ),
    ) -> None:
        """
        Removes all currently deployed applications and cleans up associated resources.

        This method performs a complete cleanup of the deployment environment by
        undeploying all currently running applications and removing them from both
        the Ray Serve cluster and internal tracking systems.

        Cleanup Process:
        1. Identifies all currently deployed applications
        2. Initiates graceful shutdown for each deployment
        3. Waits for all undeployment tasks to complete (with timeout)
        4. Cleans up any remaining resources and state
        5. Updates service registrations

        This operation is useful for:
        - Preparing for system maintenance
        - Clearing all deployments before shutdown
        - Recovering from problematic deployment states
        - Development and testing scenarios

        The cleanup process handles timeout scenarios gracefully and provides
        detailed logging of the cleanup status for each application.

        Raises:
            PermissionError: If user lacks admin permissions for cleanup operations
            RuntimeError: If Ray cluster connection is unavailable

        Note:
            This operation cannot be undone. All running applications will be stopped
            and will need to be redeployed manually if needed again.
        """
        # Check if any deployments exist
        if not self._deployed_applications:
            self.logger.info("No applications are currently deployed.")
            return

        self._check_initialized()

        # Check user permissions
        check_permissions(
            context=context,
            authorized_users=self.admin_users,
            resource_name="cleaning up all deployments",
        )
        user_id = context["user"]["id"]

        self.logger.info(f"User '{user_id}' is starting cleanup of all deployments...")

        deployed_application_ids = list(self._deployed_applications.keys())

        # Cancel all deployment tasks
        for application_id in deployed_application_ids:
            await self.stop_app(application_id, context)

        async def undeploy_and_track(application_id: str) -> bool:
            try:
                deployment_info = self._deployed_applications.get(application_id)
                if deployment_info:
                    await asyncio.wait_for(
                        deployment_info["undeployment_task"], timeout=timeout_seconds
                    )
                return True
            except asyncio.TimeoutError:
                self.logger.error(
                    f"Timeout after {timeout_seconds} seconds during undeployment of application '{application_id}'."
                )
                return False
            except Exception as e:
                self.logger.error(
                    f"Error during undeployment of application '{application_id}': {e}"
                )
                return False

        # Wait for all undeployment tasks to complete
        undeployment_tasks = [
            undeploy_and_track(application_id)
            for application_id in deployed_application_ids
        ]
        results = await asyncio.gather(*undeployment_tasks)

        failed_attempts = len(deployed_application_ids) - sum(results)
        if failed_attempts != 0:
            self.logger.warning(
                f"Failed to clean up all deployments, {failed_attempts} remaining."
            )

    @schema_method
    async def get_app_status(
        self,
        application_ids: Optional[List[str]] = Field(
            None,
            description="List of application IDs to retrieve status for. If not provided, status for all deployed applications will be returned. The result is always a dictionary keyed by application id, including when exactly one id is requested, so a caller never has to branch on how many it asked for.",
        ),
        logs_tail: int = Field(
            30,
            description="Default number of log lines to retrieve for each deployment replica. Applied to every deployment unless overridden via deployment_logs. Set to 0 to retrieve no log lines at all — the replicas are still listed, with their timestamps and any death cause, so 0 is the value to use to shrink a reply. Set to -1 to retrieve the whole stream. Note what that costs: -1 READS the entire log file off the replica's node, and a long-lived replica's log can be hundreds of megabytes, so -1 can be slow and transfers everything even though at most 4 MiB per stream is returned. Past 4 MiB the oldest bytes are dropped and the first line returned says how many bytes went, so a truncated stream always says it is truncated. The stream resumes at a whole line whenever one survives the cut; the exception is a single log line longer than 4 MiB, which leaves no line break to resume at, so the output opens mid-line. A stream whose transfer stops partway returns the lines that did arrive plus a final line saying it stopped early and why. A stream that could not be retrieved carries one error line in that stream only — the other stream, the timestamps and any death cause are still returned. A value below -1 is REFUSED, with a message naming the allowed ones: it reaches Ray's log agent as a line count below -1, which returns no bytes and then fails the HTTP response with a 500, in both streams, with nothing saying the argument was the problem.",
        ),
        n_previous_replica: int = Field(
            0,
            description="Default number of previous replicas to include in the status for each deployment. Applied to every deployment unless overridden via deployment_logs. Set to -1 to retrieve all previous replicas. A value below -1 is REFUSED, for the same reason as on logs_tail.",
        ),
        deployment_logs: Optional[Dict[str, Dict[str, int]]] = Field(
            None,
            description="Per-deployment overrides for logs_tail and n_previous_replica, keyed by the user @bioengine.app class name (e.g. {'RuntimeApp': {'logs_tail': 200, 'n_previous_replica': 3}}). Each entry may set either or both keys; missing keys fall back to the top-level defaults. Each value is bounded exactly as the top-level argument of the same name is, so a value below -1 in an override is refused too. Overrides naming a deployment that doesn't exist in any queried app are ignored silently — the dashboard may carry stale overrides while the user mutates the app's class set.",
            examples=[
                {"RuntimeApp": {"logs_tail": 200, "n_previous_replica": 3}},
                {"ProxyDeployment": {"logs_tail": 0}},
            ],
        ),
        context: Dict[str, Any] = Field(
            ...,
            description="Authentication context containing user information, automatically provided by Hypha during service calls.",
        ),
    ) -> Dict[str, Any]:
        """
        Retrieve comprehensive status information for deployed applications.

        Without arguments it covers every application. To ask for some, pass a LIST
        as ``application_ids``, also for one: ``application_ids=["model-runner"]``.
        The result is keyed by application id.

        Provides detailed information about application deployments, cross-referencing
        internal state with Ray Serve status to ensure accuracy. Includes deployment
        metadata, resource usage, service endpoints, and health status.

        Authentication is optional and widens the response. Anyone may read an
        application's health, version and service ids — that is how an app author
        watches a deployment come up and how a user checks whether an app is
        answering. Its access list, the environment variables and keyword
        arguments it was deployed with, and its replica logs are returned only to
        a worker admin or to a caller named in the application's own
        authorized_users; a "*" entry does not earn them. See
        PUBLIC_APP_STATUS_FIELDS for the fields an unauthorized caller receives.

        Status Information Includes:
        - Application metadata (name, description, artifact details)
        - Deployment status and health from Ray Serve
        - Resource allocation and usage
        - Service endpoint information for client connections
        - Failure tracking and monitoring data
        - Replica states and deployment details

        For applications that are not deployed, returns a simplified status indicating
        the application is not running with instructions to deploy it.

        Each application's status is read under its own time bound. If one
        application's read does not finish, or raises, that application's entry
        becomes ``{"status": "STATUS_UNAVAILABLE", "message": <the reason>}``
        rather than failing the call, so a caller learns which application could
        not be read instead of losing the whole reply. The reason names the
        per-application bound only when the bound is what fired; a read that
        raised names the exception type and its message, and a cancelled one
        names the cancellation, neither of which carries a limit. Do not pattern
        match on a bound being present.

        ``STATUS_UNAVAILABLE`` means "this worker could not determine the status",
        NOT "the application is unhealthy" — it is the one status value that says
        nothing about the application itself, and an entry carrying it has no
        ``deployments`` key and no ``service_ids``, so check an entry's ``status``
        before indexing into it. The underlying cause goes to the worker log,
        with a traceback where there was one; re-reading that one application on
        its own does NOT surface it, because a single-application call takes this
        same bounded path.

        ⚠ THE BOUND STILL DOES NOT GUARANTEE THAT THE OTHER APPLICATIONS
        SURVIVE, though the main reason it did not has been fixed. It bounds the
        per-application read's own await, so it covers a stall in this process
        and anything the proxy actor has already returned from; it cannot cancel
        work running inside that actor.

        What that used to cost: the actor ran every method on one worker thread,
        so a read stalling THERE held the thread and every other application's
        read queued behind it. The actor now gives its read-only methods their
        own concurrency group (``proxy_actor.py``), so one stalled read no
        longer blocks the others, and the two cluster-wide reads this method
        makes before the per-application fan-out are now bounded too.

        What is left, and why a reply of all ``STATUS_UNAVAILABLE`` is still a
        real outcome rather than a contradiction:

        * The group has a fixed width. Enough simultaneous stalls fill it and
          the queueing returns.
        * ``asyncio.wait_for`` waits for the cancelled inner task to finish
          unwinding, so a read that absorbs its cancellation and keeps working
          delays this call past the bound rather than at it.
        * Anything that affects the worker or the cluster as a whole — the proxy
          actor being unreachable, the Ray connection being down — fails every
          application's read for the same reason.

        So such a reply points at the worker or the cluster rather than at the
        applications, exactly as before.

        Consistency Validation:
        The method validates deployment state by comparing internal tracking with
        Ray Serve status, providing warnings for any inconsistencies found.

        Args:
            application_ids: Optional list of specific application IDs to query.
                           If None, returns status for all tracked applications.

        Returns:
            Always a dictionary KEYED BY application id, whatever the query — including a
            query naming exactly one application. Empty when application_ids is None and
            nothing is deployed.

            The shape does not special-case a single id, so a caller never has to branch on
            how many it asked for:

                status = await get_app_status(application_ids=["app1"])
                app = status["app1"]

            Five top-level fields describe versions, and they answer different questions.
            Three carry a version string (``version``, ``running_version``,
            ``pinned_version``) and two report whether what is running matches what
            was expected (``version_verified``, ``code_verified``). The one that
            misleads is ``running_version``, whose ``None`` does not mean what it
            looks like:

            ``version`` is the version this worker was asked to deploy. **This is the answer
            to "which version is deployed".**

            ``running_version`` is the version BAKED INTO the entry deployment's running
            replica, read out of band so that a replica Ray Serve reused across a version
            bump cannot read as healthy. ``None`` means "no baked version could be read",
            NOT "nothing is running" — use ``version`` for the deployed version and
            ``status`` for liveness. It is ``None`` on four separate paths:

              * no replica of the ENTRY deployment is in state ``RUNNING``. This is the
                NORMAL state for an app whose entry deployment has scaled to zero while
                idle: healthy, serving, and not a fault. Of the four, this is the only one
                that is routine, and the only one where ``None`` says nothing is wrong;
              * ``status`` is not ``RUNNING``, in which case the replica identities are
                never read at all;
              * reading the replica identities failed;
              * a RUNNING entry replica reported no identity entry.

            ``version_verified`` is whether every live replica THAT REPORTED AN IDENTITY,
            across all deployments and not only the entry one, booted the expected version.
            A RUNNING replica whose identity could not be read is skipped rather than held
            against it, so ``True`` can sit beside such a replica — the same path the
            fourth ``running_version`` null cause names. Because it is accumulated
            over all deployments, **it can be ``True`` while ``running_version`` is
            ``None``** — a healthy app with a scaled-down entry deployment reads exactly
            that way, and the pair is not contradictory. It is ``None`` when no replica
            could be checked, which is NOT the same as ``False``: ``False`` means a live
            replica booted something other than the expected version.

            ``code_verified`` is the same check over source content rather than version
            strings, which catches a version re-staged with different files. It is ``None``
            when no expected source signature is known or no replica reported a hash —
            again not the same as ``False``.

            ``pinned_version`` is about the FUTURE, not the present: it is the version this
            worker's startup configuration would restore on its next restart. It is read
            from the running process's own startup arguments, so a worker mid-rollout still
            reports the OLD pin. ``None`` means the app is not a startup application, or is
            listed without a version — in which case a restart redeploys whatever is
            running rather than resetting it. When it disagrees with ``version``, a restart
            will CHANGE the running version, which is worth knowing before restarting a
            worker.

            Each value has the fields built by ``_get_app_status``. Two of them are nested
            deeper than the rest and are easy to mis-read:

            ``deployments`` maps the user's ``@bioengine.app`` class name to that
            deployment's state. Its ``logs`` key is keyed again, mostly by replica id — but
            NOT every entry is a replica record, and the records do not all carry the same
            keys. Handle four shapes:

                logs[<replica_id>] = {                    # a live replica
                    "stdout": list[str], "stderr": list[str],
                    "creation_timestamp": <epoch float>,  # ONLY when known
                    "timezone": <tz name, e.g. "CET">,    # ONLY when known
                }
                logs[<replica_id>] = {                    # abnormally dead; the DEFAULT
                    "stdout": [], "stderr": [],           # n_previous_replica=0 shape
                    "death_cause": ..., "logs_omitted": True,
                }                                         # no timezone, no timestamp
                logs["error"] = "<message>"               # retrieval failed: a STRING value

            So a loop over ``logs.items()`` must not assume the value is a record — the
            ``error`` entry's value is a string — and a record must not be assumed to carry
            ``timezone``: it is added only when the replica's zone is known, which excludes
            the error entry and every abnormally dead replica on default arguments. Treating
            an absent ``timezone`` as UTC is a guess, not a default.

            Two fields live BESIDE ``logs`` rather than inside it, and both are easy to miss.
            **Both are present only sometimes**, so read them with ``.get`` — indexing either
            raises on a perfectly healthy deployment. And for the count, **absent never simply
            means "none"**:

            ``deliberately_stopped_replicas`` is a SUMMARY produced only on the default
            ``n_previous_replica=0`` path, and only when the death-cause lookup succeeded. So it
            is absent — while replicas really were stopped deliberately — whenever

              * ``n_previous_replica != 0`` (including a per-deployment override in
                ``deployment_logs``, which this method's own example uses). On that path the
                stopped replicas appear as ``logs`` entries carrying ``death_cause`` with
                reason ``RAY_KILL``, and no count is emitted at all — **but the page is the
                ``n_previous_replica`` most recently REGISTERED dead replicas, of ANY cause**,
                and all of them only at ``-1``. Two things follow. Counting ``RAY_KILL``
                entries does NOT recover the number stopped: a deployment scaled down thirty
                times, queried with ``n_previous_replica=3``, shows three such entries and no
                count — the bound is a page size, not a total. And abnormal deaths take up
                room in that same page, so with ``n_previous_replica=3`` and two recent
                crashes a single ``RAY_KILL`` entry can be all that is left of thirty stops.
                "Most recently registered" is also not "most recently dead": Ray's
                ``ActorState`` carries no death timestamp, so death order is not knowable
                here at all; or
              * the death-cause lookup failed, which ``death_causes_unavailable`` marks.

            So read an absent count as **"none, or not counted on this query"**. A caller that
            reads it as "none stopped" will report a deployment that was scaled down thirty times
            as having been scaled down never — which is the same mistake as reading an absent
            ``timezone`` as UTC.

            The two fields themselves, for reference — ``deliberately_stopped_replicas`` as
            described above, and ``death_causes_unavailable`` set only when the cause lookup
            FAILED:

                deployments[<class_name>].deliberately_stopped_replicas = <int>
                deployments[<class_name>].death_causes_unavailable = True

            The first is lifted out of the logs map before this method returns, precisely so a
            caller iterating ``logs`` never meets an int where it expects a record — the proxy's
            own ``get_deployment_logs`` does still carry it under
            ``_deliberately_stopped_replicas``, so a caller of THAT must handle it. The second
            exists so "no deaths shown" cannot be read as "nothing died": an empty answer and an
            unanswered question are different, and only this key distinguishes them.

            Be precise about WHAT is missing when it is set, because the plausible reading is the
            wrong one. On the default path the lookup failure returns **before** anything is
            counted or listed, so the dead replicas are **absent from** ``logs`` **altogether** —
            they are not present-but-unexplained. A reader who takes the flag to mean "shown
            without a reason" goes looking for entries that were never emitted, and concludes the
            deployment had no dead replicas.

            **AND NONE OF THE THREE REACHES AN UNAUTHORIZED CALLER AT ALL.** For a caller outside
            the application's roster, ``public_app_status`` keeps only
            ``PUBLIC_DEPLOYMENT_FIELDS`` — ``status``, ``message``, ``replica_states``,
            ``replicas``, ``max_ongoing_requests`` — so ``logs``,
            ``deliberately_stopped_replicas`` and ``death_causes_unavailable`` are **absent**.
            There their absence means WITHHELD: not "zero", not "no deaths", not "nothing to
            show". A client that cannot tell those apart reports a healthy application as having
            no logs and no stopped replicas when it simply was not entitled to see them. Check
            whether you are an admin or named in ``authorized_users`` before reading an absence
            as a value.

            When ``timezone`` IS present it names the zone of the timestamps INSIDE the
            ``stdout``/``stderr`` text — the replica's local zone, not necessarily UTC.
            Comparing those against a UTC clock without applying it shifts every line by the
            offset; which way depends on the offset's sign, and for a zone ahead of UTC the
            lines land in the future, so an "age" computed from them can come out negative.
            ``creation_timestamp``, when present, is a plain epoch value and is the field to
            prefer for arithmetic.

        Raises:
            RuntimeError: If Ray cluster connection is unavailable
            ValueError: If application_ids is not a list or None

        Note:
            Applications in the query list that are not deployed will return a simplified
            status with instructions for deployment.

        Examples:
            # Get all applications (returns dict of all apps)
            all_apps = await get_app_status()
            # Returns: {"app1": {...}, "app2": {...}}

            # Get multiple specific applications (returns dict)
            apps = await get_app_status(application_ids=["app1", "app2"])
            # Returns: {"app1": {...}, "app2": {...}}

            # Get a single application — STILL keyed by its id, not unwrapped
            status = await get_app_status(application_ids=["app1"])
            # Returns: {"app1": {...}}
            app = status["app1"]

            # Replica logs are two levels below the deployment. Not every entry is a
            # record, and a record need not carry a zone — so check both.
            logs = app["deployments"]["MyApp"]["logs"]
            if isinstance(logs.get("error"), str):
                ...                                   # retrieval failed; no replicas here
            for replica_id, rec in logs.items():
                if not isinstance(rec, dict):
                    continue                          # the "error" entry's value is a string
                lines = rec.get("stdout", []) + rec.get("stderr", [])
                zone = rec.get("timezone")            # may be absent; do NOT assume UTC

            # the counts are SIBLINGS of logs, not entries in it
            dep = app["deployments"]["MyApp"]
            dep.get("deliberately_stopped_replicas"), dep.get("death_causes_unavailable")
        """
        _validate_log_counts(logs_tail, n_previous_replica)
        _validate_deployment_logs_map(deployment_logs)

        # Determine which applications to check
        if application_ids is None:
            # Return status for all tracked applications
            apps_to_check = list(self._deployed_applications.keys())
            if not apps_to_check:
                return {}
        else:
            # Return status for specified applications
            if not isinstance(application_ids, list):
                raise ValueError("application_ids must be a list of strings or None")
            if len(application_ids) == 0:
                raise ValueError("application_ids list cannot be empty")
            apps_to_check = application_ids

        # Get Ray Serve status.
        #
        # BOUNDED, and it has to be separately from the per-application bound
        # below: this is one call for the whole reply, so it is not inside any
        # application's wrapper. Unbounded, a slow actor here hung the entire
        # status read with no deadline, before the per-application bound was
        # ever reached.
        #
        # A TIMEOUT RAISES rather than degrading, unlike the death-cause query
        # below. `instance_details` is what every application's status is
        # derived from, so there is no partial answer to give: continuing with
        # an empty mapping would report every application as absent, which
        # reads like "the apps are gone" rather than "the status could not be
        # read" -- the exact confusion the STATUS_UNAVAILABLE contract exists
        # to avoid.
        await self.ray_cluster.check_connection()
        try:
            instance_details = await asyncio.wait_for(
                self.ray_cluster.proxy_actor_handle.get_serve_instance_details.remote(),
                timeout=_PRE_FAN_OUT_STATUS_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError as e:
            raise RuntimeError(
                "Reading the Ray Serve instance details from the proxy actor "
                f"did not complete within {_PRE_FAN_OUT_STATUS_TIMEOUT_SECONDS:g}s. "
                "No application status could be derived, so this is reported "
                "rather than returning a reply that would show every "
                "application as absent."
            ) from e

        # ONE cluster-wide dead-actor query for the whole call. The query takes no
        # deployment filter -- it lists every DEAD actor regardless -- so running it
        # inside each deployment repeated identical work once per deployment, per
        # application. An application has four deployments, so a status over three
        # applications issued twelve copies of the same query; this makes it one.
        #
        # None means the query FAILED, and that is passed down as None rather than as
        # an empty map: the difference decides whether a deployment reports "nothing
        # died" or declines to guess.
        # Guarded: unguarded, a proxy RPC failure here would fail the WHOLE get_app_status,
        # where a per-deployment failure used to degrade to a logged error. The flag is what
        # the deployments are told, because `None` alone cannot say "the query failed" --
        # it already means "no map supplied", and conflating them made a failed hoist re-query
        # once per deployment.
        #
        # BOUNDED on the same reasoning as the instance-details read above, but
        # a timeout DEGRADES here instead of raising: this query only enriches
        # the reply with why a replica died, and the existing failure path
        # already reports "the query failed" distinctly from "nothing died".
        # A timeout is one more way for it to fail, so it joins that path.
        death_causes = None
        death_cause_query_failed = False
        try:
            death_causes = await asyncio.wait_for(
                self.ray_cluster.proxy_actor_handle.get_all_death_causes.remote(),
                timeout=_PRE_FAN_OUT_STATUS_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            # Named separately from the generic failure below so an operator can
            # tell a slow actor from a broken query.
            self.logger.error(
                "Fetching actor death causes did not complete within "
                f"{_PRE_FAN_OUT_STATUS_TIMEOUT_SECONDS:g}s; continuing without "
                "them. Death causes will be reported as unavailable rather "
                "than as 'nothing died'."
            )
        except Exception as e:
            self.logger.error(f"Failed to fetch actor death causes: {e}")
        if death_causes is None:
            death_cause_query_failed = True

        # Iterate over applications to check.
        #
        # ⚠ EACH APPLICATION IS BOUNDED SEPARATELY, AND ITS FAILURE IS ITS OWN.
        # This gather used to be `asyncio.gather(*tasks)` over the bare
        # coroutines, with no per-application timeout and no `return_exceptions`.
        # Three consequences, all of which this wrapper removes:
        #
        #   * the unfiltered call was only as fast as the SLOWEST application;
        #   * one application that never returned hung the ENTIRE call, so the
        #     caller lost every other application's status as well;
        #   * and it failed silently -- no partial result, and nothing saying
        #     WHICH application was stuck.
        #
        # On a live site that call covers sixteen applications, so a caller who
        # could read none of them also could not tell whether the worker itself
        # was wedged. Two lanes drew exactly that inference during an incident
        # and had to withdraw it.
        #
        # `asyncio.wait_for` CANCELS the inner coroutine on expiry, so a wedged
        # application does not keep running behind the reply.
        #
        # ⚠ WHAT THIS BOUND DOES **NOT** COVER. The gap is narrower than it was,
        # but it is not empty, so do not read the paragraph above as "one stuck
        # application can never cost the others their status" without the two
        # qualifications below.
        #
        # `wait_for` cancels the local await. It cannot cancel work already
        # running inside a Ray actor. That used to mean a single stalled read
        # held `BioEngineProxyActor`'s only worker thread and took every other
        # application's status with it -- measured: all three applications came
        # back unavailable, survivors included.
        #
        # THAT IS FIXED. The actor now declares a `reads` concurrency group
        # (`proxy_actor.py`), so its read-only methods -- including the three a
        # per-application read makes, `get_deployment_logs`,
        # `get_app_self_registration` and `get_reported_token_issued_at` -- run
        # on their own threads and a stall in one no longer blocks the rest. The
        # two cluster-wide reads above are now bounded as well.
        #
        # WHAT REMAINS, precisely:
        #
        #   * The group is a BOUND, not an absence of one. Its width is
        #     `_READ_CONCURRENCY` in `proxy_actor.py`; concurrent stalls beyond
        #     that many queue again, and then neighbours do pay.
        #   * MUTATING actor methods are deliberately still serialised in Ray's
        #     default group, because `claim_service_registration` depends on
        #     that. A stall inside a mutator still blocks other mutators. No
        #     mutator is on this status path, so it does not affect the reply
        #     here, but it is the reason this is not simply "the actor is
        #     concurrent now".
        #
        # `test_a_stall_inside_the_shared_actor_no_longer_costs_the_survivors`
        # asserts the fixed outcome and
        # `test_the_proxy_actor_widens_reads_but_not_mutators` pins both halves,
        # so narrowing the group or moving a mutator into it turns an arm red
        # rather than silently restoring the defect.
        async def bounded_status(application_id: str) -> Dict[str, Any]:
            try:
                return await asyncio.wait_for(
                    self._get_app_status(
                        application_id=application_id,
                        instance_details=instance_details,
                        n_previous_replica=n_previous_replica,
                        logs_tail=logs_tail,
                        deployment_logs_overrides=deployment_logs,
                        death_causes=death_causes,
                        death_cause_query_failed=death_cause_query_failed,
                    ),
                    timeout=_PER_APP_STATUS_TIMEOUT_SECONDS,
                )
            except asyncio.TimeoutError:
                # No `exc_info` here on purpose: a timeout's traceback is only
                # this bound firing and tells a reader nothing. Contrast the
                # raising branch below.
                #
                # The message deliberately stops at "abandoned" and does NOT add
                # "every other application's status is returned as normal". That
                # is the claim a stall inside the shared proxy actor falsifies,
                # and this log line is read in exactly the incident where that
                # happens.
                self.logger.error(
                    f"Status read for application '{application_id}' exceeded "
                    f"{_PER_APP_STATUS_TIMEOUT_SECONDS:g}s and was abandoned"
                )
                return _status_unavailable(
                    application_id,
                    f"the read exceeded the "
                    f"{_PER_APP_STATUS_TIMEOUT_SECONDS:g}s per-application bound",
                )
            except Exception as e:
                # Without `return_exceptions`, a single raising application also
                # discarded every other application's status. Reported in the
                # same shape as a timeout: the caller cannot act differently on
                # the distinction, and the message carries which it was.
                #
                # `exc_info` HERE, unlike the timeout branch, because this one
                # catches PROGRAMMING errors too and the traceback is the whole
                # diagnosis. Without it a `KeyError` is reduced to a single line
                # of `type: str` -- quieter than the unhandled raise it replaces,
                # which is a bad trade. The status entry tells the caller to look
                # in this log, so the traceback has to actually be here.
                #
                # The exception OBJECT rather than `True`: inside this `except`
                # the two are equivalent to `logging`, but passing `e` does not
                # depend on ambient `sys.exc_info()` state, and it lets an arm
                # assert the identity of what was logged instead of only that
                # something truthy was.
                self.logger.error(
                    f"Status read for application '{application_id}' failed: "
                    f"{type(e).__name__}: {e}",
                    exc_info=e,
                )
                return _status_unavailable(application_id, f"{type(e).__name__}: {e}")

        # `return_exceptions=True` is what lets the loop below see a CANCELLED
        # child. `bounded_status` catches TimeoutError and Exception, but
        # CancelledError is a BaseException and passes straight through it, so
        # without this a single cancelled child propagates and discards every
        # other application's status -- the defect this bound exists to remove.
        # An outer cancellation still propagates: gather re-raises that itself,
        # before the loop runs.
        status_results = await asyncio.gather(
            *(bounded_status(application_id) for application_id in apps_to_check),
            return_exceptions=True,
        )

        output = {}
        for application_id, status in zip(apps_to_check, status_results):
            if isinstance(status, BaseException):
                # EVERY failed read becomes an unavailable entry, a cancelled one
                # included. There is deliberately no `raise` for CancelledError here,
                # and an earlier revision of this loop had one. It was wrong twice over.
                #
                # It did not do what it claimed. A cancellation of THIS call never
                # reaches this loop: `asyncio.gather` re-raises CancelledError itself
                # when the awaiting task is cancelled, whatever `return_exceptions` is
                # set to, so THIS loop never runs at all. Measured on 3.11: cancelling
                # the outer task 50 ms in raises CancelledError and the result list is
                # never produced.
                #
                # And the only case it COULD catch is one child cancelled on its own,
                # where re-raising discards every other application's status -- the
                # exact one-app-costs-all failure this bound exists to remove, moved
                # to a different exception. Measured: three apps where one child
                # raises CancelledError returned all three keys without the re-raise,
                # and lost the two survivors with it.
                #
                # LOG IT HERE. This was the one failure path that logged nothing,
                # while the entry it builds tells the operator the worker log
                # carries the cause -- so the reply pointed at an empty log and
                # no line named the application. Found in review, measured:
                # `logger.errors == []` for a cancelled child.
                #
                # `str(CancelledError())` is EMPTY, so the reason is built from
                # the type alone when there is no message. Interpolating it
                # unconditionally produced a dangling "CancelledError: " and then
                # a stray "CancelledError: ." once the sentence was appended.
                detail = str(status)
                reason = (
                    f"{type(status).__name__}: {detail}"
                    if detail
                    else type(status).__name__
                )
                # No `exc_info`: a cancellation carries no traceback worth the
                # noise, and unlike the branch above this one is not catching
                # programming errors -- `bounded_status` has already handled and
                # logged every `Exception`. What was missing was a line naming
                # the application at all, not a traceback.
                self.logger.error(
                    f"Status read for application '{application_id}' was "
                    f"cancelled: {reason}"
                )
                status = _status_unavailable(application_id, reason)
            if self._may_read_app_identity(context, application_id):
                output[application_id] = status
            else:
                output[application_id] = public_app_status(status)

        return output
