"""Who may PUBLISH a community pool's next checkpoint, as opposed to deposit into it.

Depositing into a community pool and merging it are different acts with
different consequences, and until now they were the same permission. A deposit
adds one fine-tune for somebody else to judge. The merge picks which deposits
survive, scores them against held-out images the caller supplies, and publishes
the checkpoint every later contributor builds on.

The merge was guarded by nothing but the ability to write the pool artifact --
and depositing writes the pool index, so every contributor already held exactly
that. The two roles were indistinguishable at the only place they could have
been distinguished, which meant a site that contributed one fine-tune could also
decide whose contributions were averaged into the next shared model, and supply
the validation data that justified the decision. The intent was documented: one
parameter description called the token a "COORDINATOR token". Documentation a
caller is trusted to honour is not a check.

THE ALLOW-LIST IS OPERATOR-CONTROLLED AND NOT CALLER-SUPPLIED, which is the
whole point and rules out the two shapes that would otherwise be easier. It is
not a parameter of the call, because then whoever calls chooses. And it is not a
field in the pool artifact, because a contributor can write the pool -- that is
what being a contributor means -- so a coordinator list kept there could be
edited by the people it exists to exclude.

``MODEL_FINETUNE_POOL_COORDINATORS`` (environment variable)
    A comma-separated list of entries. An entry of the form
    ``<pool_artifact_id>=<hypha_user_id>`` makes that user a coordinator OF THAT
    POOL ONLY; name the pool once per coordinator. A bare ``<hypha_user_id>``
    with no ``=`` makes that user a coordinator of EVERY pool this worker
    serves. Set it in the worker image or container environment, or per
    deployment with
    ``application_env_vars={"*": {"MODEL_FINETUNE_POOL_COORDINATORS": "..."}}``.
    Parsed at import by the entry, so a malformed value fails the deployment
    instead of being discovered at the first merge.

    ``=`` is the separator because it appears in neither a Hypha user id
    (``github|49943582``, an OAuth subject, a uuid) nor an artifact id
    (``workspace/alias``), so the two forms cannot be confused for one another.

**SCOPE IT PER POOL UNLESS YOU MEAN OTHERWISE.** A bare id is a real and
sometimes correct configuration -- a single-tenant worker whose operator runs
every campaign on it -- but it is the broader of the two, and the broad reading
is the one that goes wrong quietly. A worker serving two campaigns, configured
with bare ids, lets a person trusted to publish campaign A publish campaign B as
well, choosing the validation data that justifies it; and that person is very
likely a CONTRIBUTOR to B, which is the exact relationship this module exists to
break. Writing ``wsA/pool-a=github|1`` instead costs one token and removes it.
A cross-pool call is refused as ``pool_not_a_coordinator``: being a coordinator
somewhere is not being a coordinator here.

**AND A SCOPED ENTRY MUST NAME THE WORKSPACE.** ``wsA/pool-a=github|1``, never
``pool-a=github|1``. Hypha resolves an artifact id with no ``/`` against the
workspace of the token making the CALL, so an unqualified id is a different
artifact for each caller -- and a scope written that way scopes nothing: it
admits that coordinator to a same-named pool in every workspace they can write,
which is the hole the previous paragraph is about, reached through a value that
looks configured. So an unqualified pool id fails the deployment, and an
unqualified pool id arriving in a CALL is refused as
``pool_artifact_id_not_qualified`` rather than compared. Both sides of the
comparison have to name one artifact each, or the comparison is not one.

**UNSET MEANS NOBODY, NOT EVERYBODY.** This is the one decision in here that
changes behaviour for a deployment that is working today: an operator who has
not configured a coordinator will find the merge refused where it previously
succeeded. The alternative -- treat "unconfigured" as "unrestricted" -- leaves
precisely the hole this module exists to close, on every deployment that has not
yet been told about it, and it does so silently. A refusal is visible, says what
to set, and is undone by one environment variable; the permissive default is
invisible and is undone by nobody. The two states are reported as DIFFERENT
codes, because "nobody is configured here" is an operator's mistake and "you are
not on the list" is an authorisation answer, and an operator debugging the first
should not have to read it as the second.

**A WORKSPACE ADMIN IS NOT IMPLICITLY A COORDINATOR**, which departs from how
this app decides who may mutate a training run. There, administrator access to
``bioimage-io`` is a sensible fallback for a run with no recorded owner. Here it
would reopen the hole: a minted workspace token carries that workspace's whole
reach, so admitting admins admits a large and poorly-bounded set of callers, and
the contributors this is meant to exclude may well be among them. An
administrator who should merge is named in the list like anybody else.

**WHAT THIS DOES NOT CLOSE, stated because the opposite is easy to assume.**
This is an app-side check, so it governs the path through ``aggregate`` and
nothing else. A contributor's pool token still carries Hypha write permission on
the pool artifact -- that is what makes depositing possible -- so a determined
contributor can still write ``pool_index.json`` and the community prefix
directly, bypassing this entirely. Closing that needs a permission boundary in
Hypha, which token scope narrowing cannot currently express. What this removes
is the SUPPORTED path: the merge call is no longer a published API that any
contributor may invoke, and a direct write is no longer something the platform
invites.

Pure standard library on purpose, same as ``training_switch``: this is imported
by the CPU entry, and the pure functions here are what the tests drive.
"""

import os
from typing import Any, Dict, FrozenSet, NamedTuple, Optional

ENV_VAR = "MODEL_FINETUNE_POOL_COORDINATORS"

# Stable codes, so a caller or an operator can branch on WHY a merge was refused
# without matching an English sentence.
REFUSED_NOT_A_COORDINATOR = "pool_not_a_coordinator"
REFUSED_NO_COORDINATORS_CONFIGURED = "pool_no_coordinators_configured"
REFUSED_CALLER_NOT_IDENTIFIED = "pool_caller_not_identified"
# A pool named without its workspace cannot be compared, because Hypha resolves
# a bare id against the WORKSPACE OF THE TOKEN MAKING THE CALL -- so the same
# string names a different artifact for a different caller. See
# `_refuse_unqualified_pool`.
REFUSED_POOL_NOT_QUALIFIED = "pool_artifact_id_not_qualified"


class NotAPoolCoordinator(PermissionError):
    """A pool merge was refused because the caller is not a configured coordinator.

    A ``PermissionError`` subclass so a caller that already handles the app's
    other authorisation refusals handles this one too.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class CoordinatorRules(NamedTuple):
    """Who may merge, and WHERE. Both halves of one parsed setting.

    ``anywhere`` holds ids written bare, which coordinate every pool this worker
    serves. ``by_pool`` maps a pool artifact id to the ids written against it,
    which coordinate that pool and no other. A caller may merge a pool if it is
    in ``anywhere`` or in that pool's own set.

    One object rather than two returned values so the two cannot drift apart at
    a call site: a check handed only ``anywhere`` would silently admit nobody,
    and a check handed only ``by_pool`` would silently refuse every operator who
    configured the worker-wide form.
    """

    anywhere: FrozenSet[str]
    by_pool: Dict[str, FrozenSet[str]]

    def configured(self) -> bool:
        """True if ANY coordinator is configured, for any pool."""
        return bool(self.anywhere) or any(self.by_pool.values())

    def may_merge(self, caller_id: str, pool_artifact_id: Any) -> bool:
        """Whether *caller_id* coordinates *pool_artifact_id*.

        The pool must arrive WORKSPACE-QUALIFIED, and an unqualified one is
        refused rather than compared -- see ``_refuse_unqualified_pool`` for why
        comparing it is not a safe operation. ``parse_env`` enforces the same
        rule on the configured side, so both sides of the comparison name one
        artifact each.
        """
        if not isinstance(pool_artifact_id, str) or not is_qualified_pool(
            pool_artifact_id
        ):
            return False
        if caller_id in self.anywhere:
            return True
        return caller_id in self.by_pool.get(pool_artifact_id, frozenset())


EMPTY_RULES = CoordinatorRules(anywhere=frozenset(), by_pool={})


def parse_env(raw: Optional[str]) -> CoordinatorRules:
    """The configured coordinators. Unset or empty yields EMPTY rules.

    Empty rules mean nobody may merge -- see the module docstring. They are
    returned rather than raised so that an operator who has not configured this
    gets a refusal naming the variable at the moment of the merge, instead of a
    worker that will not deploy.

    An entry is ``<pool_artifact_id>=<user_id>`` or a bare ``<user_id>``. Both
    halves of a scoped entry must be non-empty: ``=github|1`` names no pool and
    ``wsA/p=`` names no coordinator, and either is far more likely to be a typo
    in a deployment string than an intention, so both RAISE rather than being
    discarded. Discarding them would leave an operator staring at a refusal for
    a coordinator they believe they configured.

    A WILDCARD IS REFUSED LOUDLY rather than honoured, in either position. ``*``
    is how somebody in a hurry would reinstate the old behaviour, and it would
    look configured while permitting exactly what this module exists to prevent.
    If every caller really should merge, that is a decision to argue for, not
    one to spell with a star.
    """
    if raw is None or not raw.strip():
        return EMPTY_RULES

    anywhere = set()
    by_pool: Dict[str, set] = {}
    for part in raw.split(","):
        entry = part.strip()
        if not entry:
            continue
        if "=" in entry:
            pool, _, user = entry.partition("=")
            pool, user = pool.strip(), user.strip()
            if not pool or not user:
                raise ValueError(
                    f"{ENV_VAR} entry {entry!r} is incomplete. A scoped entry is "
                    "'<pool_artifact_id>=<hypha_user_id>' and needs both halves."
                )
            _refuse_wildcard(pool)
            _refuse_wildcard(user)
            _refuse_unqualified_pool(pool)
            by_pool.setdefault(pool, set()).add(user)
        else:
            _refuse_wildcard(entry)
            anywhere.add(entry)

    return CoordinatorRules(
        anywhere=frozenset(anywhere),
        by_pool={pool: frozenset(users) for pool, users in by_pool.items()},
    )


def is_qualified_pool(pool_artifact_id: Any) -> bool:
    """True if *pool_artifact_id* names ONE artifact: ``<workspace>/<alias>``.

    Exactly one ``/``, both halves non-empty. A bare alias is not qualified.
    """
    if not isinstance(pool_artifact_id, str):
        return False
    parts = pool_artifact_id.strip().split("/")
    return len(parts) == 2 and all(part.strip() for part in parts)


def _refuse_unqualified_pool(pool: str) -> None:
    """Refuse a configured pool id that does not name its workspace.

    WHY AN UNQUALIFIED POOL ID IS NOT A POOL. Hypha resolves an artifact id with
    no ``/`` against the workspace of the token making the call, so ``cell-pool``
    is a DIFFERENT artifact depending on who asks. A scoped entry written that
    way therefore does not scope anything: a coordinator configured for one
    campaign's ``cell-pool`` would coordinate the ``cell-pool`` of every
    workspace they hold a write token for -- including another campaign they
    merely deposit into, which is precisely the cross-pool hole this scoping was
    added to close.

    So it is refused at parse time, failing the deployment, on the same rule as
    the half-written entry above: a value that would be silently mis-read is far
    more likely a mistake than an intention, and an operator who wrote
    ``cell-pool=`` meaning one campaign would otherwise get a worker that looks
    configured and admits across workspaces. The caller-supplied side is refused
    too, by ``may_merge``, so neither side of the comparison can be ambiguous.
    """
    if is_qualified_pool(pool):
        return
    raise ValueError(
        f"{ENV_VAR} entry names the pool {pool!r}, which has no workspace. An "
        "artifact id without a workspace is resolved against whichever "
        "workspace the CALLER's token belongs to, so this would admit that "
        "coordinator to a same-named pool in any workspace they can write. "
        "Write it as '<workspace>/<alias>'."
    )


def _refuse_wildcard(value: str) -> None:
    if value != "*":
        return
    raise ValueError(
        f"{ENV_VAR} contains '*'. A wildcard would let any caller publish a "
        "pool's next checkpoint, or let one coordinator publish every pool, "
        "which is the behaviour this setting exists to prevent. List the pool "
        "ids and the coordinator ids explicitly."
    )


def configured_coordinators() -> CoordinatorRules:
    """:func:`parse_env` over the live environment."""
    return parse_env(os.getenv(ENV_VAR))


def refusal_code(
    caller_id: Any,
    coordinators: CoordinatorRules,
    *,
    pool_artifact_id: Any = None,
) -> Optional[str]:
    """``None`` if *caller_id* may merge *pool_artifact_id*, else a stable code.

    Order matters. An unconfigured deployment is reported as such even when the
    caller is also unidentified, because that is the one an operator can act on:
    telling them "you are not identified" when in fact no coordinator exists
    anywhere sends them to look at their token.

    A CALLER CONFIGURED FOR A DIFFERENT POOL GETS ``pool_not_a_coordinator``,
    deliberately the same code as a caller configured for nothing. The
    distinction is real but it is not the caller's business: a refusal that said
    "you coordinate a different pool" would confirm, to whoever asked, which
    other pools a given identity can publish.

    Fails closed on every doubt. ``caller_id`` comes from Hypha's injected
    identity, which is ``None`` for an anonymous caller and for a call that
    arrived with no usable context, and neither of those is on any list.
    """
    if not coordinators.configured():
        return REFUSED_NO_COORDINATORS_CONFIGURED
    if not isinstance(caller_id, str) or not caller_id:
        return REFUSED_CALLER_NOT_IDENTIFIED
    # Reported ahead of "not a coordinator" because it is not a statement about
    # the caller at all: the request did not name one pool, so there is nothing
    # to be a coordinator OF. Collapsing it into `pool_not_a_coordinator` would
    # send a rightful coordinator to ask for a permission they already have.
    if not is_qualified_pool(pool_artifact_id):
        return REFUSED_POOL_NOT_QUALIFIED
    if not coordinators.may_merge(caller_id, pool_artifact_id):
        return REFUSED_NOT_A_COORDINATOR
    return None


def refusal_message(code: str) -> str:
    """A sentence for a refusal code. The CODE is the contract."""
    if code == REFUSED_NO_COORDINATORS_CONFIGURED:
        return (
            "This worker has no pool coordinators configured, so nobody may "
            "publish a community checkpoint from it. Depositing into a pool is "
            f"unaffected. An operator sets {ENV_VAR} to a comma-separated list "
            "of '<pool_artifact_id>=<hypha_user_id>' entries naming who may "
            "merge which pool."
        )
    if code == REFUSED_CALLER_NOT_IDENTIFIED:
        return (
            "Publishing a community checkpoint requires an identified caller, "
            "and this call arrived without one. Anonymous callers may not merge "
            "a pool; depositing into one is unaffected."
        )
    if code == REFUSED_POOL_NOT_QUALIFIED:
        return (
            "Name the pool as '<workspace>/<alias>'. An artifact id without a "
            "workspace is resolved against whichever workspace the caller's own "
            "token belongs to, so it does not identify one pool and cannot be "
            "checked against who coordinates it. This is not a statement about "
            "your permissions."
        )
    return (
        "Publishing a community checkpoint is a coordinator's act, and this "
        "caller is not configured as a coordinator for this pool. Depositing "
        "into the pool is unaffected and needs no change. If you should be able "
        f"to merge it, ask an operator to add '<this pool>=<your user id>' to "
        f"{ENV_VAR}."
    )


def check(
    caller_id: Any,
    coordinators: CoordinatorRules,
    *,
    pool_artifact_id: Any = None,
) -> None:
    """Raise :class:`NotAPoolCoordinator` unless *caller_id* may merge that pool.

    The message names what to do and deliberately does NOT list who the
    coordinators are, nor which pool this caller does coordinate: a refusal that
    enumerates either hands an unauthorised caller the set of identities worth
    acquiring, or the set of pools one identity already reaches.
    """
    code = refusal_code(caller_id, coordinators, pool_artifact_id=pool_artifact_id)
    if code is not None:
        raise NotAPoolCoordinator(code, refusal_message(code))
