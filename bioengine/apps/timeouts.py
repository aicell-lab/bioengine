"""Teardown budgets shared between the worker and the CLI.

This module imports nothing, deliberately. ``bioengine/cli/apps.py`` needs the worker's
teardown budget to choose its own default ``--timeout``, and it must be able to read it
without importing ``bioengine.apps.manager`` — that module pulls in Ray, ``haikunator``
and the rest of the worker-only dependency set, which the CLI does not have and does not
want to pay for on every invocation.

Keeping the number in one place is the point: a CLI that waits for less time than the
worker is allowed to take turns an ordinary slow stop into a reported failure, which is
not a cosmetic mismatch but an inverted verdict.
"""

#: How long the worker allows ONE application to finish undeploying.
#:
#: Used as the default for ``AppsManager.stop_all_apps(timeout_seconds=...)`` and as the
#: floor for ``bioengine apps stop --timeout``. The figure is not arbitrary: the manager
#: records a MEASURED ``serve.delete`` of 60.09 s on a Kubernetes site, followed by a
#: confirmation window of ``_POST_DELETE_CONFIRM_POLLS`` polls, so a single teardown can
#: legitimately run well past a minute.
APP_TEARDOWN_BUDGET_SECONDS = 180
