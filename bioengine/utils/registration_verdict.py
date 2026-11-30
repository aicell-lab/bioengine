"""One definition of "is this service registered, or can I just not tell?".

Two layers ask that question and both act on the answer:

* ``bioengine/apps/proxy_deployment.py`` — the worker's proxy, which re-asserts its
  own services on the existing connection and must not tear a healthy connection
  down because the server was slow;
* an app that registers its own service under a pinned client id, which must not
  reconnect under that identity because a read happened to fail.

They had a copy each, and the copies had already DIVERGED: the proxy matched
``"service not found"`` only, while the app also matched ``"keyerror"`` anywhere
in the exception's type name or message. The second is strictly wider and wrong
in the dangerous direction — a ``KeyError`` raised by anything else on the call
path would be read as "the server says my service is gone" and earn a reconnect
under the very identity whose collision is the suspected trigger. The narrow
definition already covers the real case: Hypha's own answer is a
``RemoteException`` whose message ENDS ``KeyError: 'Service not found: <id>@*'``,
so the substring is present without matching on the exception class.

So: one definition, here, and it is the narrow one.

WHY FOUR OUTCOMES AND NOT TWO. "Registered" and "not registered" is not the
partition the callers need, because the interesting third case is that the
question was never answered. A timeout says nothing about the registration, and
the remedy for an eviction (reconnect, re-register) applied to a registration
that was never lost DESTROYS it. That inversion is what turned a slow Hypha into
a 22-minute production outage. The fourth case — answered, fast, and badly — is
separated because it is the opposite of slow: a transport the client has already
given up on fails in ~0 s and will never recover on its own, so treating it as
"just slow" would retry in place for the life of the replica.

The POLICY is deliberately NOT here. How many consecutive unanswered verifies to
tolerate, what backoff to use, and what to do when the budget runs out differ by
layer: the proxy rebuilds its client, an app re-registers in place. Only the
DISCRIMINATION is shared, because only the discrimination is the same question.
"""

from __future__ import annotations

import asyncio
from enum import Enum
from typing import Any, Awaitable, Callable, Optional, Tuple

# The one substring that counts as the server ANSWERING "I do not have it".
# Against the hypha-server production image with hypha_rpc 0.21.40, a service
# the server does not have comes back in ~0.0 s as a
# ``hypha_rpc.rpc.RemoteException`` whose message ends
# ``KeyError: 'Service not found: <id>@*'``.
_ABSENCE_MARKER = "service not found"


class RegistrationVerdict(str, Enum):
    """What the SERVER said, which is not the same as what is true.

    ``PRESENT`` and ``ABSENT`` are answers. ``UNANSWERED`` and ``UNREACHABLE``
    are the absence of an answer and must never be read as the absence of the
    service — see this module's docstring.
    """

    #: The server answered and knows the service.
    PRESENT = "present"
    #: The server ANSWERED that it does not have the service. The only verdict
    #: that justifies re-registering or reconnecting.
    ABSENT = "absent"
    #: The server did not answer within the bound. Says NOTHING either way.
    UNANSWERED = "unanswered"
    #: Something answered fast and badly — most often a transport the client has
    #: already given up on. Not slow, and will not recover on its own.
    UNREACHABLE = "unreachable"

    @property
    def is_answer(self) -> bool:
        """True only for the two verdicts that are evidence about the service."""
        return self in (RegistrationVerdict.PRESENT, RegistrationVerdict.ABSENT)


def is_definitive_absence(exc: BaseException) -> bool:
    """Whether the server has ANSWERED that the service is not registered.

    FAILS CLOSED: an unrecognised error answers False and nothing is torn down.
    The cost of that direction is an eviction not noticed until the next check,
    which is why callers count their unanswered checks and expose the count
    rather than only logging it. Matching a server-side message format will rot
    across Hypha versions, and when it does it rots towards leaving a working
    service alone.
    """
    return _ABSENCE_MARKER in str(exc).lower()


def classify_registration_error(exc: BaseException) -> RegistrationVerdict:
    """Turn a failed registration check into one of the three non-PRESENT verdicts.

    Order matters and is not interchangeable. A definitive absence is checked
    FIRST, because a server that answers "Service not found" may do so through an
    exception type that would otherwise look like a transport problem; and the
    timeout check comes before the catch-all, because only a timeout earns the
    do-nothing branch.
    """
    if is_definitive_absence(exc):
        return RegistrationVerdict.ABSENT
    # ``asyncio.TimeoutError`` IS ``builtins.TimeoutError`` on Python >= 3.11, so
    # this one branch covers both an ``asyncio.wait_for`` bound expiring and
    # hypha_rpc rejecting a timed-out RPC.
    if isinstance(exc, asyncio.TimeoutError):
        return RegistrationVerdict.UNANSWERED
    return RegistrationVerdict.UNREACHABLE


async def verify_registration(
    ask: Callable[[], Awaitable[Any]],
    *,
    timeout: float,
) -> Tuple[RegistrationVerdict, Optional[BaseException], Any]:
    """Ask the server about a registration under a bound. -> (verdict, error, result).

    ``ask`` is a zero-argument coroutine FUNCTION, not an awaitable, so the call
    is created inside the bound and both shapes of question fit the same helper:
    the proxy's ``server.get_service_info(<id>)`` and an app's client-scoped
    ``client.get_service(f"{client_id}:{service_id}")``.

    ``error`` is the exception for every verdict but ``PRESENT``, so a caller can
    log what actually happened instead of only its classification — a verdict
    without its cause is unactionable in a log.

    A successful call that returns ``None`` is reported ``ABSENT`` rather than
    ``PRESENT``: ``get_service`` can answer with nothing, and reading that as
    present is the same mistake as reading a non-raising ``register_service`` as
    a registration that took.

    .. warning::

       **If you are writing a test double for this, it MUST return an object.**
       The rule above means a double written as a bare counter —

       .. code-block:: python

          async def get_service_info(self, _sid):
              self.pings += 1          # no return statement

       — answers an implicit ``None`` and is therefore classified ``ABSENT``,
       however much it is *named* like a server that answers. The caller then
       takes its absence branch and never reaches the guard the arm exists to
       pin, so **the arm passes no matter what that guard does**. This has
       already happened to three doubles across three files, two of them
       silently. Measured against production Hypha: a service that exists is
       answered with an object and a missing one RAISES ``Service not found`` —
       the server never answers ``None``, so an object is the faithful double
       and a counter is not. To stand for an absence, raise with the marker or
       write ``return None`` explicitly so the intent is on the page.

    Never raises. A check that blows up in the checker is the checker's problem,
    not evidence about the service.
    """
    try:
        result = await asyncio.wait_for(ask(), timeout=timeout)
    except (
        BaseException
    ) as exc:  # noqa: BLE001 - classified and returned, not swallowed
        if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
            # Shutdown is not a verdict about anything.
            raise
        return classify_registration_error(exc), exc, None
    if result is None:
        return (
            RegistrationVerdict.ABSENT,
            None,
            None,
        )
    return RegistrationVerdict.PRESENT, None, result
