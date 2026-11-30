"""A ``ProxyDeployment`` stand-in for tests that no collector has to finalise.

``ProxyDeployment.__del__`` is ``async def`` because a deployment class's only
per-replica shutdown hook in Ray Serve *is* the destructor, and Serve awaits it
(``call_destructor`` in ``ray/serve/_private/replica.py``). CPython's collector
does not await it: it calls ``__del__``, gets a coroutine object back and drops
it. Every hand-built proxy a test leaves behind therefore turns into
``RuntimeWarning: coroutine 'ProxyDeployment.__del__' was never awaited``,
reported against whichever unrelated test the collector happened to run in.

Tests build their stand-ins from :class:`ProxyDouble`, which is the production
class minus that Serve-only hook. Nothing else differs, so source assertions and
behaviour tests should keep using ``PROXY_CLS``.
"""

from __future__ import annotations

from bioengine.apps import proxy_deployment as pd_module

PROXY_CLS = pd_module.ProxyDeployment.func_or_class


class ProxyDouble(PROXY_CLS):
    """``ProxyDeployment`` without the async destructor Ray Serve drives."""

    # The constructor sets both; a zero TTL is the documented "renewal
    # disabled" input. Kept as class defaults so a fixture that drives a path
    # reading either one — ``_report_service_registration``, the renewal log —
    # does not have to carry two attributes for a feature it is not testing.
    _token_ttl_seconds = 0
    _token_issued_at = 0.0

    # Same reasoning for the probe's "slow vs gone" state. ``_maintenance_tick``
    # reads all three on every tick, so without these defaults every fixture
    # that drives the tick for an unrelated reason fails with AttributeError
    # rather than exercising the path it is about. The constructor sets them.
    _registration_absent = False
    _probe_timeouts = 0
    _probe_timeouts_consecutive = 0
    _inplace_failures = 0
    _verify_timeouts = 0

    def _start_background_workers(self) -> None:
        """Drop the Serve-only background startup.

        The production constructor starts the maintenance task here, and that
        task drives the sibling gate, which calls ``serve.status()``. In a test
        process that initialises Ray for real: measured 2026-11-14, it took
        ``tests/apps/test_service_id_registration_gate.py`` from 0.29 s to
        8.5 s and left the interpreter exiting non-zero on a run where all 28
        cases passed. Tests that want the loop drive the steps directly.
        """

    def __del__(self) -> None:
        """Drop the inherited ``async def __del__``.

        No Serve replica owns a test instance, so there is nobody to await the
        production destructor — leaving it in place only hands the collector a
        coroutine it will discard with a warning.
        """
