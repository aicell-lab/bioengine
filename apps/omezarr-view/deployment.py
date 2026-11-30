"""BioEngine app wrapper: serve the OME-Zarr view catalog from a Ray Serve replica.

The view server is an HTTP app — viewers fetch Zarr chunks and image tiles over
plain GET — so this registers it with Hypha as an ASGI service rather than as a
set of RPC methods. Hypha then fronts it at
``{server_url}/{workspace}/apps/{service_id}/``, which is a normal URL a browser,
Vizarr, Neuroglancer or a Python client can use unchanged.

The app source itself is untouched by this: ``create_app`` is the same factory
the standalone server uses.
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import bioengine
from bioengine.utils.registration_verdict import (
    RegistrationVerdict,
    is_definitive_absence,
    verify_registration,
)
from hypha_rpc import connect_to_server

logger = bioengine.logger

APP_DIR = Path(__file__).resolve().parent

# How hard to insist the server actually kept the ASGI registration. A register that returns
# while the server keeps nothing is the measured failure (see `_register_and_confirm`), and
# losing that race once is ordinary, so retry briefly before failing the replica.
_REGISTER_ATTEMPTS = 3
_REGISTER_RETRY_SECONDS = 2.0
# A disconnect is not instantaneous server-side, so the active-client refusal is waited out.
_RECONNECT_ATTEMPTS = 3
SERVICE_ID = "omezarr-view"

# --- the POST-STARTUP self-check ---------------------------------------------------------------
# Startup proves the registration existed once. Nothing re-asked afterwards, so a record the
# server reaped later left this replica healthy, Serve RUNNING and every HTTP path 404 for hours.
#
# How often to re-ask. It rides the health check's own clock, so the effective interval is a
# multiple of `health_check_period_s` (30 s here) -- this is a floor, not a schedule.
_VERIFY_INTERVAL_S = 60.0
# The bound on one ask. Same value the worker's proxy uses, and for the same reason: a definitive
# absence comes back in ~0 s, so anything near this is a server that is not answering.
_VERIFY_TIMEOUT_S = 5.0
# CONSECUTIVE in-place recoveries before the replica stops trying and only reports. Without a cap
# an endless reconnect loop simply replaces the endless restart loop that reporting through the
# health check would have caused, which is not an improvement.
_RECOVERY_ATTEMPT_CAP = 3
# Wait between recoveries, so a server that is refusing for a reason of its own costs one attempt
# per minute rather than one per health check.
_RECOVERY_BACKOFF_S = 60.0
# Cap on the `note` the report carries. Measured against a real server: the absence answer is a
# RemoteException whose message embeds the server's FULL traceback twice -- about 2.5 kB for one
# event. The record is pushed into the worker's app status, which a dashboard polls for every app,
# so an unbounded note is a status payload that grows with the length of somebody else's stack
# trace. The head identifies the error; the rest is the server's own frames.
_NOTE_MAX_CHARS = 300
# R1-1: THE CAP HAS TO BOUND A FLAPPING LOSS, not only a failing repair. A successful recovery
# clears `_consecutive_recoveries`, so a registration reaped again after every repair never reaches
# `_RECOVERY_ATTEMPT_CAP` -- measured at about one reconnect per minute, for ever, every attempt
# labelled "1/3", under the very pinned identity whose collision is the suspected trigger. That is
# the endless reconnect loop the cap exists to prevent, arriving by the one route the consecutive
# counter cannot see. So repairs are ALSO rate-limited: this many successful repairs inside the
# window and the replica stops repairing and only reports.
#
# A RATE LIMIT, NOT A LATCH, and the difference matters to whoever reads the status. The window is
# PRUNED on every count, so a flapping app stops repairing for the remainder of the window and then
# repairs again -- it does not stay 404 until a human intervenes. A registration lost once an hour
# never comes near the limit.
_REPAIR_FLAP_CAP = 3
_REPAIR_FLAP_WINDOW_S = 600.0
# THE HEALTH CHECK MUST NOT WAIT FOR THE RECOVERY, and it must not CANCEL it either. Two measured
# failures, in that order:
#
# 1. awaiting an unbounded recovery inside the health check: with every Hypha call at L seconds and
#    the register never sticking, L=2 gave `_health` 24.0 s and L=3 gave 34.0 s, over this
#    deployment's `health_check_timeout_s=30`. A slow server therefore made the self-check itself
#    fail a Serve health check -- the rejected design arriving through the timeout.
# 2. wrapping it in `asyncio.wait_for` fixed the timing and BROKE the recovery. The cancel lands
#    wherever the recovery happens to be, and `_open_client` disconnects the old client BEFORE the
#    new one is assigned -- an order that is itself required, because the server refuses a second
#    LIVE client under a pinned id. A cancel in between leaves `self.hypha_client` pointing at a
#    DISCONNECTED client, and the non-absence verdicts never reconnect, so the replica loses the
#    RPC surface as well as the HTTP one. Measured: connects started/done 1/0, client closed, then
#    five further checks reporting `unreachable` with no reconnect and `giving_up` false. That is
#    strictly worse than the 404 this check exists to repair.
#
# So the recovery runs as a TASK the health check does not await and never cancels. The pass then
# costs only the verify's bound (<= 5 s against 30 s), and the reconnect always runs to completion.
# A recovery still in flight is not restarted; one that has been in flight for longer than the
# watchdog is reported as stuck rather than cancelled, because cancelling is what caused (2).
_RECOVERY_STUCK_AFTER_S = 120.0
# "ACT ON A CONFIRMED ABSENCE ONLY" is necessary and NOT sufficient, and only the production
# mechanism shows why. Reproduced by that mechanism -- a replacement replica connects under the
# pinned id while the incumbent cannot answer a ping, so the server reaps the incumbent's keys and
# admits the newcomer -- the incumbent's registration really is gone (an outside reader gets a
# clean "Service not found"), but from INSIDE the reaped replica every question TIMES OUT:
# `get_service` and `get_service_info`, bare and workspace-qualified, all of them. The reap takes
# the client's own entry, so its whole RPC path is dead while its socket stays open.
#
# A verdict of UNANSWERED is therefore what the reaped replica actually sees, and a design that
# acts on ABSENT alone does NOTHING in the one state it was built for. So a PERSISTENT no-answer
# earns a reconnect as well -- deliberately on a looser counter than an absence, because one
# timeout still says nothing and tearing a healthy registration down on it is the inversion that
# caused the original outage. This is the same shape, and the same reasoning, as the proxy's own
# `_VERIFY_TIMEOUTS_BEFORE_REBUILD`.
_UNANSWERED_BEFORE_RECONNECT = 6
# DETECTION BOUND, stated rather than implied -- and there are TWO of them, because the two routes
# to the same fault are detected by different paths. Stating only the fast one, as an earlier
# version of this comment did, understates the real exposure by a factor of four.
#
# CONFIRMED ABSENCE (the server answers "not found"): one `_VERIFY_INTERVAL_S` plus one
# `health_check_period_s`, because the interval can expire just after a check, so
#   60 + 30 = <= 90 s, and the recovery is started on that same pass.
#
# REAPED CLIENT (the server has deleted this client's entry, so it cannot answer at all -- the
# route the production mechanism actually takes): every check is UNANSWERED, and it takes
# `_UNANSWERED_BEFORE_RECONNECT` of them before one earns a reconnect. The verify only runs once
# per interval, so
#   6 * 60 + 30 = <= 390 s, about six and a half minutes.
# That is the honest number for the case this check exists for, and it is deliberately slower: one
# unanswered check says nothing about the registration, and tearing a healthy one down on a slow
# server is the inversion that caused the outage this all descends from. Trading six minutes of 404
# for not doing that is the choice, stated so it can be argued with rather than discovered.
#
# BOTH caps still apply on either route: the flap window rate-limits repeated repairs and the
# consecutive cap bounds repeated failures, so neither route can turn into a reconnect loop.


def _short_note(exc: BaseException) -> str:
    """A bounded one-line description of an exception, for a record a dashboard polls.

    Collapses whitespace first, so an embedded traceback becomes one line rather than fifty, then
    truncates. The type name is kept whole because it is the part that identifies the failure.
    """
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    if len(text) <= _NOTE_MAX_CHARS:
        return text
    return text[: _NOTE_MAX_CHARS - 1] + "\u2026"


def _replica_id() -> Optional[str]:
    """This replica's Serve tag, or None outside a replica.

    `BIOENGINE_REPLICA_ID` was read here before and NOTHING in the framework sets it, so the field
    was always None -- a status field that looks like data and never is. Serve's own replica
    context is the real source; it raises outside a replica, which is exactly where None is the
    honest answer.
    """
    try:
        from ray.serve import get_replica_context

        ctx = get_replica_context()
    except Exception:  # noqa: BLE001 - not in a replica, or Serve not importable
        return None
    return getattr(ctx, "replica_tag", None) or getattr(ctx, "replica_id", None)


def _prefixed_note(prefix: str, body: str) -> str:
    """Cap the WHOLE note, prefix included.

    `_short_note` capped its own output and the caller then prefixed it, so the recovery-failure
    note came out at 317 characters against a 300 cap -- a bound applied to the wrong string.
    """
    text = " ".join(f"{prefix}{body}".split())
    if len(text) <= _NOTE_MAX_CHARS:
        return text
    return text[: _NOTE_MAX_CHARS - 1] + "\u2026"


def _read_pip(name: str) -> List[str]:
    path = APP_DIR / name
    if not path.exists():
        return []
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]


@bioengine.app(
    num_cpus=2,
    memory_mb=4096,
    pip=_read_pip("requirements.txt"),
    max_ongoing_requests=32,
    autoscaling_config={"min_replicas": 1, "initial_replicas": 1, "max_replicas": 1},
    health_check_period_s=30.0,
    health_check_timeout_s=30.0,
    graceful_shutdown_timeout_s=60.0,
)
class OmeZarrViewApp:
    """Serves the catalog, the OME-Zarr endpoints, tiles and annotations."""

    def __init__(self, datasets_config: Optional[str] = None) -> None:
        # Inside the cluster HYPHA_SERVER_URL is an in-cluster address, which
        # is fine to connect through but must never be advertised: a browser
        # cannot resolve it. The public base is separate and explicit.
        self.server_url = os.environ.get("HYPHA_SERVER_URL", "https://hypha.aicell.io")
        self.public_server = os.environ.get(
            "HYPHA_PUBLIC_URL", "https://hypha.aicell.io"
        )
        # Pinning the client id keeps the served URL stable across redeploys;
        # otherwise every replica gets a random id and the URL changes.
        self.client_id = os.environ.get("OMEZARR_VIEW_CLIENT_ID", "omezarr-view")
        self._token = os.environ.get("HYPHA_TOKEN")
        self._config = datasets_config or str(APP_DIR / "datasets.yaml")
        self._asgi = None
        self.service_url: Optional[str] = None
        # Post-startup self-check state. `_next_verify_at` starts at 0 so the FIRST health check
        # after startup asks immediately rather than waiting out an interval during which a
        # registration lost at startup-plus-one-second would be invisible.
        self._next_verify_at = 0.0
        self._next_recovery_at = 0.0
        self._consecutive_recoveries = 0
        # MONOTONIC, never reset. `_consecutive_recoveries` is cleared by a success, so on
        # its own the record of a loss that was repaired is indistinguishable from a loss
        # that never happened -- measured on a real server: a confirmed absence repaired
        # inside the same pass reported `verdict: present, recoveries: 0`, and the only
        # trace left was a log line. A flapping registration that self-heals every minute
        # would have been invisible to the one signal this design has.
        self._repairs_total = 0
        # Monotonic clock timestamps of successful repairs, pruned to the flap window.
        self._repair_times: List[float] = []
        # When an absence was last CONFIRMED. The proxy sink is last-write-wins, so the
        # absence report is overwritten by the PRESENT report of the same pass; without a
        # field that survives, the durable record would not show the loss at all.
        self._last_absence_at: Optional[float] = None
        # The in-flight recovery. Never awaited by the health check and never cancelled.
        self._recovery_task = None
        self._recovery_started_at: Optional[float] = None
        self._recovery_stuck = False
        # The finished task's outcome, retrieved by a done-callback the moment it completes rather
        # than by the next health check. An exception on a task nobody has called `.exception()` on
        # is logged by asyncio as "Task exception was never retrieved" WITH THE TRACEBACK -- which
        # in a replica log reads exactly like a crash, and fires precisely in the bad case, a
        # failed recovery outstanding when the replica goes away. Measured: no callback -> the
        # warning fires; with a callback that retrieves -> it does not. A task still PENDING at
        # loop close logs nothing either way, also measured.
        self._recovery_outcome: Any = None
        self._recovery_finished = False
        self._unanswered_streak = 0
        self._last_verdict: Optional[str] = None
        self._last_verified_at: Optional[float] = None
        self._verify_note: Optional[str] = None

    @bioengine.async_init
    async def _async_init(self) -> None:
        if not self._token:
            raise RuntimeError(
                "HYPHA_TOKEN is not set. Pass hypha_token= to deploy_app; the "
                "replica needs it to register its own service."
            )
        await self._open_client()
        workspace = self.hypha_client.config.workspace
        client_id = self.hypha_client.config.client_id

        from omezarr_view.server import create_app

        # Hypha serves this behind its own path prefix, so the app has to build
        # its public URLs from that prefix rather than from the request host.
        # Hypha addresses an ASGI service by CLIENT-scoped id, not by the bare
        # service name.
        public_url = (
            f"{self.public_server}/{workspace}/apps/" f"{client_id}:{SERVICE_ID}"
        )
        self._asgi = create_app(self._config, public_url=public_url)

        await self._register_and_confirm(public_url)
        self.service_url = public_url
        logger.info(f"OME-Zarr view app serving at {public_url}")

    async def _open_client(self) -> None:
        """Open a FRESH connection under the pinned client id, replacing any previous one.

        This is the part a retry cannot do without. The server refuses a registration whose
        client entry it has already torn down by LOGGING and RETURNING, and that refusal keys on
        the absence of the client's own ``:built-in`` key -- which re-registering does not
        recreate. So re-registering through the same connection is refused identically, for ever.
        Only a new connection creates a new client entry.

        THE OLD CLIENT IS DISCONNECTED FIRST, and the order is the whole correctness of this
        method. Hypha refuses a second LIVE client under an id that is already connected --
        ``check_client`` pings the existing one and aborts with ``Client already exists and is
        active`` -- so connecting before disconnecting guarantees the refusal, at the first
        attempt, every time. Measured against a real server: with the old order the reconnect
        raised ``ConnectionAbortedError`` immediately and the attempt budget was never reached,
        and because ``async_init`` re-runs from the health check the replica could never
        self-heal.

        Holding the old client as a fallback was the reason for the old order, and it does not
        apply: in the state that brings us here the server is not honouring that client's
        registrations, so keeping it buys nothing and costs the reconnect.
        """
        previous = getattr(self, "hypha_client", None)
        if previous is not None:
            try:
                await previous.disconnect()
            except Exception as exc:  # noqa: BLE001
                # A failed teardown must never mask the registration outcome.
                logger.warning(
                    "could not disconnect the previous Hypha client cleanly: %s: %s",
                    type(exc).__name__,
                    exc,
                )
        self.hypha_client = await self._connect_pinned()

    async def _connect_pinned(self):
        """Connect under the pinned id, tolerating a server that still sees the old client.

        Disconnecting is not instantaneous server-side: the id can still be held when the new
        connection is attempted, and that is answered with ``Client already exists and is
        active`` rather than a retryable error. So the active-client refusal specifically is
        waited out; anything else propagates.

        DEFENSIVE, and deliberately so: against a real server the disconnect-then-connect pair
        was admitted on the first attempt every time, so this wait has never been observed to
        fire and no test pins it. It is kept because the alternative failure -- a replica that
        cannot re-register under its own pinned id -- is the outage this whole module exists to
        prevent, and one extra attempt costs a single handshake.
        """
        last: Optional[BaseException] = None
        for attempt in range(1, _RECONNECT_ATTEMPTS + 1):
            try:
                return await connect_to_server(
                    {
                        "server_url": self.server_url,
                        "token": self._token,
                        "client_id": self.client_id,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                # One refusal is retryable; every other error propagates.
                if "already exists and is active" not in str(exc).lower():
                    raise
                last = exc
                logger.warning(
                    "the server still holds client %r as active (attempt %d/%d); waiting for "
                    "it to drop before reconnecting.",
                    self.client_id,
                    attempt,
                    _RECONNECT_ATTEMPTS,
                )
                if attempt < _RECONNECT_ATTEMPTS:
                    await asyncio.sleep(_REGISTER_RETRY_SECONDS)
        raise RuntimeError(
            f"could not reconnect as client {self.client_id!r}: the server reports it still "
            f"active after {_RECONNECT_ATTEMPTS} attempts. Last error: {last}"
        )

    @staticmethod
    def _reads_as_absent(exc: BaseException) -> bool:
        """Is this exception the server saying the service is NOT THERE?

        ``get_service`` raises for an absent service, so absence and failure arrive the same way
        and have to be told apart: absence justifies reconnecting and re-registering, while a
        transport failure means ``cannot tell`` and must not trigger either.

        DELEGATES to ``bioengine.utils.registration_verdict.is_definitive_absence``, which is the
        same question the worker's proxy asks one layer down. This method used to carry its own
        copy, and the copy had drifted WIDER: it also matched ``"keyerror"`` anywhere in the
        exception's type name or message, so a ``KeyError`` raised by anything else on the call
        path read as "the server says my service is gone" and earned a reconnect under the very
        pinned identity whose collision is the suspected trigger. The narrow definition loses
        nothing, because Hypha's real answer is a ``RemoteException`` whose message ENDS
        ``KeyError: 'Service not found: <id>@*'`` -- the substring is already there without
        matching on the class.
        """
        return is_definitive_absence(exc)

    async def _confirm_registered(self) -> Tuple[bool, bool, Optional[str]]:
        """Ask the SERVER what it holds. -> (present, reads_as_absent, note).

        The query is CLIENT-SCOPED, and that is the whole point. A bare service id expands to
        ``<workspace>/*:<name>@*``, i.e. ANY client's service of that name -- and the worker's
        proxy registers ``<proxy-client>:omezarr-view`` in this same workspace. So a bare
        read-back finds the proxy's service and reports success in exactly the state this guard
        exists for, and once BOTH are present it matches two keys and asserts
        ``Multiple services found``, failing the healthy case. Neither is a thing this method may
        do.
        """
        scoped = f"{self.hypha_client.config.client_id}:{SERVICE_ID}"
        try:
            found = await self.hypha_client.get_service(scoped)
        except Exception as exc:  # noqa: BLE001 - classified, not swallowed
            return False, self._reads_as_absent(exc), f"{type(exc).__name__}: {exc}"
        return found is not None, False, None

    async def _register_once(self) -> None:
        """Register the ASGI service, treating ``already exists`` as NOT an error.

        That error is raised by the CLIENT, out of its own local service table, before the server
        is contacted -- so it is evidence that this process already registered the id, and no
        evidence at all about what the server holds. Client and server disagreeing is the whole
        defect this method exists for, so the error must not be read as success; it is simply not
        a reason to fail. The read-back that follows is the only authority. Every other error
        propagates.
        """
        try:
            await self.hypha_client.register_service(
                {
                    "id": SERVICE_ID,
                    "name": "OME-Zarr view",
                    "description": "Serves existing image files as lazy OME-Zarr views",
                    "type": "asgi",
                    "config": {"visibility": "public", "require_context": False},
                    "serve": self._serve,
                }
            )
        except Exception as exc:  # noqa: BLE001 - one specific message is not a failure
            if "already exists" in str(exc).lower():
                logger.info(
                    "register_service reports %r already exists; the read-back decides.",
                    SERVICE_ID,
                )
                return
            raise

    async def _register_and_confirm(self, public_url: str) -> None:
        """Register the ASGI service and CONFIRM the server kept it.

        ``register_service`` returning is not evidence the service exists. Measured on this app on
        2026-11-30: the call returned, the caller logged "serving at <url>", and the workspace held
        nothing under the pinned client id -- every HTTP path 404'd with "Service not found" for
        hours while Ray Serve reported the application RUNNING. A register against a client the
        server has already torn down is answered with a log line and a plain return, not an error,
        so a caller judging success by the absence of an exception cannot tell "registered" from
        "silently dropped".

        The client id here is PINNED, which is what exposes this app to it: a replica inherits the
        previous replica's client identity, so a teardown keyed on that id can delete the keys this
        replica just wrote. Every other app in this repository lets the server assign a fresh id
        per connection and cannot reach the state.

        So the registration is read back, CLIENT-SCOPED, and on a confirmed absence the client is
        RECONNECTED before trying again -- retrying through the same connection is refused
        identically however many times it is repeated. A reading that merely fails is treated as
        "cannot tell" and only the read is retried: reconnecting on a transient error would churn
        connections under the very identity whose collision is the suspected trigger.
        """
        note: Optional[str] = None
        for attempt in range(1, _REGISTER_ATTEMPTS + 1):
            await self._register_once()
            present, reads_absent, note = await self._confirm_registered()
            if present:
                if attempt > 1:
                    logger.warning(
                        "ASGI service for %r was confirmed only on attempt %d; an earlier "
                        "register returned without the server keeping the service.",
                        SERVICE_ID,
                        attempt,
                    )
                return
            logger.warning(
                "register_service for %r returned but the server does not hold it under %r "
                "(attempt %d/%d, %s). %s",
                SERVICE_ID,
                self.hypha_client.config.client_id,
                attempt,
                _REGISTER_ATTEMPTS,
                "absent" if reads_absent else "could not tell",
                note or "get_service returned nothing.",
            )
            if attempt < _REGISTER_ATTEMPTS:
                if reads_absent:
                    # Confirmed absent under our own client id: the client entry is the suspect,
                    # and only a new connection recreates it.
                    await self._open_client()
                await asyncio.sleep(_REGISTER_RETRY_SECONDS)

        raise RuntimeError(
            f"Registered the ASGI service {SERVICE_ID!r} {_REGISTER_ATTEMPTS} times, "
            f"reconnecting on each confirmed absence, and the server does not hold it under "
            f"client {self.hypha_client.config.client_id!r}; {public_url} would 404 while this "
            f"replica reported healthy. Last confirmation result: "
            f"{note or 'get_service returned nothing.'}"
        )

    async def _serve(self, args: Dict[str, Any]) -> None:
        """Bridge Hypha's ASGI transport to the FastAPI app."""
        await self._asgi(args["scope"], args["receive"], args["send"])

    @bioengine.method()
    async def get_service_url(self) -> Dict[str, Any]:
        """Where the view catalog is reachable, for clients that only speak RPC."""
        return {
            "service_url": self.service_url,
            "catalog": self.service_url,
            "datasets_api": f"{self.service_url}/api/datasets",
            "note": "zarr endpoints are at {service_url}/zarr/{dataset_id}",
        }

    def _recent_repairs(self) -> int:
        """Successful repairs inside the flap window, pruning as it counts."""
        cutoff = time.monotonic() - _REPAIR_FLAP_WINDOW_S
        self._repair_times = [t for t in self._repair_times if t >= cutoff]
        return len(self._repair_times)

    def _is_giving_up(self) -> bool:
        """Has either cap been reached? Two different ways to churn, one answer.

        `_consecutive_recoveries` bounds a repair that keeps FAILING. `_recent_repairs` bounds a
        repair that keeps SUCCEEDING against a registration that keeps being lost -- which the
        consecutive counter cannot see, because a success clears it.
        """
        return (
            self._consecutive_recoveries >= _RECOVERY_ATTEMPT_CAP
            or self._recent_repairs() >= _REPAIR_FLAP_CAP
        )

    def _report_self_registration(self) -> None:
        """Push the last self-check result to the proxy actor. Fire-and-forget.

        This is the ONLY signal the self-check raises, and it deliberately makes nothing happen.
        Reporting a lost registration through the health check instead would hand it to Ray Serve,
        whose only lever is replica replacement -- which does not recreate a record the server
        reaped, kills the RPC surface the fault is diagnosed with, and in the flapping case
        produces a replacement every ~73-103 s at this deployment's settings while the app status
        reads RUNNING in between. Measured on a live Serve: three consecutive health-check failures
        condemn a replica, and a replacement that comes up and only then goes bad is never charged
        to the startup budget, so the cycle does not terminate.

        A failed report must never affect the replica, and the handle may be absent entirely --
        a single-machine worker, or a framework version without it -- so everything here is
        tolerant and silent on failure except for a debug line.
        """
        handle = getattr(self, "_bioengine_proxy_handle", None)
        if handle is None:
            return
        try:
            handle.report_app_self_registration.remote(
                application_id=os.environ.get("BIOENGINE_APPLICATION_ID", SERVICE_ID),
                verdict=self._last_verdict or RegistrationVerdict.UNANSWERED.value,
                checked_at=self._last_verified_at or 0.0,
                recoveries=self._consecutive_recoveries,
                repairs_total=self._repairs_total,
                last_absence_at=self._last_absence_at,
                giving_up=self._is_giving_up(),
                replica_id=_replica_id(),
                note=self._verify_note,
            )
        except Exception as exc:  # noqa: BLE001
            # Telemetry is not the job. If it cannot be delivered, the self-check still ran.
            logger.debug(
                "could not report the registration self-check: %s: %s",
                type(exc).__name__,
                exc,
            )

    async def _recover_with_fresh_client(self) -> None:
        """Open a NEW connection under the pinned id FIRST, then register and confirm.

        `_register_and_confirm` on its own is not a recovery. It reconnects only when its own
        read-back reads as a DEFINITIVE ABSENCE -- which is right at startup, and useless here:
        measured in the reaped state, every read from inside the replica times out, so the
        read-back comes back "could not tell", the retries go to the SAME dead client, and the
        method raises after its attempts with NO reconnect at all. `connects=0`. The escalation
        that exists for exactly that state was therefore inert, and its arm was green because it
        counted calls to a mocked `_register_and_confirm` -- and a call to the recovery is not a
        reconnect.

        A confirmed absence under our own pinned client id, and a client that cannot answer its own
        questions, both mean the same thing: the CLIENT ENTRY is the suspect, and only a new
        connection recreates it. So the recovery always starts with one, on both routes, rather
        than leaving the decision to a read-back that may be unable to answer.

        Raises on failure, which is what the harvester records.
        """
        await self._open_client()
        await self._register_and_confirm(self.service_url or "")

    def _on_recovery_done(self, task: Any) -> None:
        """Retrieve the task's outcome AT COMPLETION, not at the next health check.

        Runs on the loop the instant the recovery finishes. Retrieving here is what stops asyncio
        logging "Task exception was never retrieved" with a traceback if the replica goes away
        before the next pass -- a line that reads like a crash in a log somebody is debugging.

        Never raises: a callback that raises is itself reported through the loop's exception
        handler, which would be the same problem again.
        """
        self._recovery_finished = True
        try:
            if task.cancelled():
                self._recovery_outcome = None
                return
            self._recovery_outcome = task.exception()
        except Exception:  # noqa: BLE001 - a callback must not raise
            self._recovery_outcome = None

    def _harvest_recovery(self, now: float) -> None:
        """Fold a finished recovery task's outcome into the counters. Never raises.

        The task is started and not awaited, so this is where its result is read. A task that is
        still running is left alone -- the caller decides what to do about that.
        """
        task = self._recovery_task
        if task is None or not task.done():
            return
        # The outcome was retrieved by the done-callback; this reads what it stored rather than
        # asking the task again, so the exception is never left un-retrieved.
        exc = self._recovery_outcome
        self._recovery_task = None
        self._recovery_started_at = None
        self._recovery_stuck = False
        self._recovery_outcome = None
        if not self._recovery_finished:
            # done() is True but the callback has not run yet: it is scheduled on the loop. Leave
            # everything alone and read it next pass rather than guess at the outcome.
            self._recovery_task = task
            return
        self._recovery_finished = False
        if exc is None:
            logger.info(
                "in-place registration recovery for %r succeeded; the server holds it again.",
                SERVICE_ID,
            )
            self._last_verdict = RegistrationVerdict.PRESENT.value
            self._verify_note = None
            self._consecutive_recoveries = 0
            self._repairs_total += 1
            self._repair_times.append(now)
        else:
            logger.error(
                "in-place registration recovery for %r failed: %s: %s",
                SERVICE_ID,
                type(exc).__name__,
                exc,
            )
            self._verify_note = _prefixed_note("recovery failed: ", _short_note(exc))
        self._last_verified_at = time.time()
        self._report_self_registration()

    async def _verify_and_recover(self) -> None:
        """Re-ask the server whether it still holds our registration, and fix it if not.

        NEVER RAISES, by construction: it is called from the health check, and raising there is
        the rejected design. Every outcome is recorded and reported instead.

        Acts on a CONFIRMED ABSENCE ONLY. The three other verdicts -- present, unanswered
        (the server did not reply inside the bound) and unreachable (something replied fast and
        badly) -- are all "no evidence the registration is gone", and reconnecting on them would
        churn connections under the pinned identity whose collision is the suspected trigger.
        That discrimination is not re-implemented here: it is
        `bioengine.utils.registration_verdict`, the same code the worker's proxy uses one layer
        down, which is why there is no second copy of it to drift.
        """
        now = time.monotonic()
        # Collect whatever a previously started recovery did, BEFORE deciding anything. A recovery
        # is a task now, so its outcome arrives between passes rather than inline.
        self._harvest_recovery(now)
        if self._recovery_task is not None and not self._recovery_task.done():
            # One at a time. Starting a second reconnect under the same pinned id while the first
            # is still handshaking is precisely the collision this whole row is about, and
            # cancelling the first is what broke the client last time.
            elapsed = now - (self._recovery_started_at or now)
            if elapsed >= _RECOVERY_STUCK_AFTER_S and not self._recovery_stuck:
                self._recovery_stuck = True
                logger.error(
                    "in-place registration recovery for %r has been running %.0fs, past the %.0fs "
                    "watchdog. NOT cancelling it: a cancel lands mid-reconnect and leaves this "
                    "replica holding a disconnected client, which loses the RPC surface too. "
                    "Reported as stuck instead.",
                    SERVICE_ID,
                    elapsed,
                    _RECOVERY_STUCK_AFTER_S,
                )
                self._verify_note = _prefixed_note(
                    "recovery stuck: ", f"{elapsed:.0f}s and still running"
                )
                self._report_self_registration()
            return
        if now < self._next_verify_at:
            return
        self._next_verify_at = now + _VERIFY_INTERVAL_S

        scoped = f"{self.hypha_client.config.client_id}:{SERVICE_ID}"
        verdict, error, _ = await verify_registration(
            lambda: self.hypha_client.get_service(scoped),
            timeout=_VERIFY_TIMEOUT_S,
        )
        self._last_verdict = verdict.value
        self._last_verified_at = time.time()
        self._verify_note = None if error is None else _short_note(error)

        if verdict is RegistrationVerdict.PRESENT:
            self._unanswered_streak = 0
            # A confirmed presence is the only thing that clears the recovery budget. Clearing it
            # on an unanswered check would make "consecutive" a lie and hand back an unlimited
            # number of reconnects to a server that never answers.
            self._consecutive_recoveries = 0
            self._report_self_registration()
            return

        unanswered_escalation = False
        if verdict is not RegistrationVerdict.ABSENT:
            self._unanswered_streak += 1
            if self._unanswered_streak < _UNANSWERED_BEFORE_RECONNECT:
                logger.warning(
                    "registration self-check for %r could not be answered (%s, %d/%d): %s. NOT "
                    "reconnecting -- no answer is not an absence.",
                    SERVICE_ID,
                    verdict.value,
                    self._unanswered_streak,
                    _UNANSWERED_BEFORE_RECONNECT,
                    self._verify_note,
                )
                self._report_self_registration()
                return
            # A PERSISTENT no-answer is its own stuck state. Measured by the production mechanism:
            # a reaped replica cannot get an answer to ANY question on its own connection, so
            # holding out for a confirmed absence means never recovering from the very fault this
            # check exists for.
            logger.error(
                "registration self-check for %r has been unanswerable %d times running (%s). "
                "Treating that as grounds to reconnect: a reaped client cannot answer its own "
                "questions, so waiting for a confirmed absence would mean waiting for ever.",
                SERVICE_ID,
                self._unanswered_streak,
                verdict.value,
            )
            unanswered_escalation = True
            self._unanswered_streak = 0
        else:
            self._unanswered_streak = 0

        # --- confirmed absent, or a persistent no-answer, from here on
        if not unanswered_escalation:
            self._last_absence_at = time.time()
        if self._recent_repairs() >= _REPAIR_FLAP_CAP:
            logger.error(
                "registration self-check for %r: the server does not hold it, and %d repairs in "
                "the last %.0fs have each been undone. NOT repairing again IN THIS WINDOW: the "
                "registration is flapping, and reconnecting once a minute under the pinned id for "
                "ever is the churn this cap exists to prevent. The window is a rate limit and is "
                "pruned, so repairs resume once the oldest falls out of it.",
                SERVICE_ID,
                self._recent_repairs(),
                _REPAIR_FLAP_WINDOW_S,
            )
            self._report_self_registration()
            return
        if self._consecutive_recoveries >= _RECOVERY_ATTEMPT_CAP:
            logger.error(
                "registration self-check for %r reports the server does not hold it, and %d "
                "consecutive in-place recoveries have not fixed it. NOT trying again: an endless "
                "reconnect loop is no better than the replica restart loop this design avoids. "
                "The surface is 404 and the condition is reported, not acted on.",
                SERVICE_ID,
                self._consecutive_recoveries,
            )
            self._report_self_registration()
            return
        if now < self._next_recovery_at:
            self._report_self_registration()
            return

        self._next_recovery_at = now + _RECOVERY_BACKOFF_S
        self._consecutive_recoveries += 1
        # Report the ABSENCE before trying to repair it. The repair can succeed within this same
        # pass, and the success path resets the verdict to PRESENT -- so without this the only
        # record of the loss would be a log line, and the signal would read exactly like an app
        # that never lost anything.
        self._report_self_registration()
        logger.warning(
            "registration self-check for %r: %s under %r. Recovering in place (attempt %d/%d).",
            SERVICE_ID,
            (
                "no answer for a whole streak"
                if unanswered_escalation
                else "the server does not hold it"
            ),
            self.hypha_client.config.client_id,
            self._consecutive_recoveries,
            _RECOVERY_ATTEMPT_CAP,
        )
        # STARTED, not awaited, and never cancelled. The health check returns as soon as the
        # verify's own bound is spent; the reconnect runs to completion on its own, so it can never
        # be torn off between `_open_client`'s disconnect and its assignment.
        self._recovery_task = asyncio.ensure_future(self._recover_with_fresh_client())
        self._recovery_task.add_done_callback(self._on_recovery_done)
        self._recovery_started_at = now
        self._recovery_stuck = False
        self._recovery_finished = False
        self._recovery_outcome = None
        self._report_self_registration()

    @bioengine.health_check
    async def _health(self) -> Dict[str, Any]:
        """Liveness, plus the post-startup registration self-check.

        The return value is NOT a channel: the framework invokes this hook and DISCARDS what it
        returns (`bioengine/_app/mixin.py`), so raising is the only thing a health check can say to
        Ray Serve -- and raising is the rejected alternative. The self-check therefore reports
        through the proxy actor and this dict stays what it was, for a human reading a log.
        """
        if self._asgi is None:
            return {"status": "starting"}
        await self._verify_and_recover()
        return {
            "status": "ok",
            "registration": self._last_verdict,
            "registration_recoveries": self._consecutive_recoveries,
        }
