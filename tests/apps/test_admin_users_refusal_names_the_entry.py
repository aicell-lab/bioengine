"""A refused admin list must say WHICH entry is wrong.

The bare "Invalid admin_users list provided." sent an operator looking at their own
``--admin-users``, which was a valid list of strings -- the offending entry had been
added by the worker itself. No value of that flag could get past it, and each guess
cost a full cluster start, because this validation runs after Ray is already up.
"""

from __future__ import annotations

import pytest

from bioengine.apps.manager import AppsManager


class _RemoteServiceLike:
    """Stands in for the connection; this validator only type-checks it."""


@pytest.fixture(autouse=True)
def _accept_the_stub_server(monkeypatch):
    # The server check runs first and would mask the one under test.
    import bioengine.apps.manager as manager_module

    monkeypatch.setattr(manager_module, "RemoteService", _RemoteServiceLike)


async def _refusal(admin_users):
    manager = object.__new__(AppsManager)
    with pytest.raises(ValueError) as excinfo:
        await AppsManager.complete_initialization(
            manager,
            server=_RemoteServiceLike(),
            admin_users=admin_users,
            worker_service_id="ws/client:bioengine-worker",
        )
    return str(excinfo.value)


@pytest.mark.asyncio
async def test_the_refusal_names_the_offending_entry():
    message = await _refusal(["ok@example.org", None])

    assert "None" in message, (
        f"the refusal did not name the offending entry: {message!r} -- an operator reading "
        "it looks at their own --admin-users, which is valid"
    )
    assert "ok@example.org" not in message.split("Full list:")[0], (
        "the valid entry was named as if it were at fault: " + message
    )


@pytest.mark.asyncio
async def test_several_bad_entries_are_all_named():
    message = await _refusal(["ok@example.org", None, 7])

    assert "None" in message and "7" in message, message
    assert "2 entries" in message, message


@pytest.mark.asyncio
async def test_a_non_list_says_what_it_got():
    message = await _refusal("ops@example.org")

    assert "list" in message and "str" in message, message


@pytest.mark.asyncio
async def test_a_valid_list_is_not_refused_by_this_check():
    """The negative control: these arms mean nothing if everything refuses."""
    manager = object.__new__(AppsManager)
    with pytest.raises(Exception) as excinfo:
        await AppsManager.complete_initialization(
            manager,
            server=_RemoteServiceLike(),
            admin_users=["ok@example.org"],
            worker_service_id="ws/client:bioengine-worker",
        )
    # It fails later, on real initialisation work, NOT on the admin-list validation.
    assert "admin users" not in str(excinfo.value).lower(), str(excinfo.value)
