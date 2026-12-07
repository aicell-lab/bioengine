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
    A comma-separated list of Hypha user ids that may merge. Set it in the
    worker image or container environment, or per deployment with
    ``application_env_vars={"*": {"MODEL_FINETUNE_POOL_COORDINATORS": "..."}}``.
    Parsed at import by the entry, so a malformed value fails the deployment
    instead of being discovered at the first merge.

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

Pure standard library on purpose, same as ``training_switch``: this is imported
by the CPU entry, and the pure functions here are what the tests drive.
"""

import os
from typing import Any, FrozenSet, Optional

ENV_VAR = "MODEL_FINETUNE_POOL_COORDINATORS"

# Stable codes, so a caller or an operator can branch on WHY a merge was refused
# without matching an English sentence.
REFUSED_NOT_A_COORDINATOR = "pool_not_a_coordinator"
REFUSED_NO_COORDINATORS_CONFIGURED = "pool_no_coordinators_configured"
REFUSED_CALLER_NOT_IDENTIFIED = "pool_caller_not_identified"


class NotAPoolCoordinator(PermissionError):
    """A pool merge was refused because the caller is not a configured coordinator.

    A ``PermissionError`` subclass so a caller that already handles the app's
    other authorisation refusals handles this one too.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def parse_env(raw: Optional[str]) -> FrozenSet[str]:
    """The configured coordinator ids. Unset or empty yields an EMPTY set.

    An empty set means nobody may merge -- see the module docstring. It is
    returned rather than raised so that an operator who has not configured this
    gets a refusal naming the variable at the moment of the merge, instead of a
    worker that will not deploy.

    A WILDCARD IS REFUSED LOUDLY rather than honoured. ``*`` is how somebody in
    a hurry would reinstate the old behaviour, and it would look configured while
    permitting exactly what this module exists to prevent. If every caller really
    should merge, that is a decision to argue for, not one to spell with a star.
    """
    if raw is None or not raw.strip():
        return frozenset()
    ids = {part.strip() for part in raw.split(",")}
    ids.discard("")
    if "*" in ids:
        raise ValueError(
            f"{ENV_VAR} contains '*'. A wildcard would let any caller publish "
            "the pool's next checkpoint, which is the behaviour this setting "
            "exists to prevent. List the coordinator ids explicitly."
        )
    return frozenset(ids)


def configured_coordinators() -> FrozenSet[str]:
    """:func:`parse_env` over the live environment."""
    return parse_env(os.getenv(ENV_VAR))


def refusal_code(
    caller_id: Any, coordinators: FrozenSet[str]
) -> Optional[str]:
    """``None`` if *caller_id* may merge, else a stable refusal code.

    Order matters. An unconfigured deployment is reported as such even when the
    caller is also unidentified, because that is the one an operator can act on:
    telling them "you are not identified" when in fact no coordinator exists
    anywhere sends them to look at their token.

    Fails closed on every doubt. ``caller_id`` comes from Hypha's injected
    identity, which is ``None`` for an anonymous caller and for a call that
    arrived with no usable context, and neither of those is on any list.
    """
    if not coordinators:
        return REFUSED_NO_COORDINATORS_CONFIGURED
    if not isinstance(caller_id, str) or not caller_id:
        return REFUSED_CALLER_NOT_IDENTIFIED
    if caller_id not in coordinators:
        return REFUSED_NOT_A_COORDINATOR
    return None


def refusal_message(code: str) -> str:
    """A sentence for a refusal code. The CODE is the contract."""
    if code == REFUSED_NO_COORDINATORS_CONFIGURED:
        return (
            "This worker has no pool coordinators configured, so nobody may "
            "publish a community checkpoint from it. Depositing into a pool is "
            f"unaffected. An operator sets {ENV_VAR} to a comma-separated list "
            "of the Hypha user ids allowed to merge."
        )
    if code == REFUSED_CALLER_NOT_IDENTIFIED:
        return (
            "Publishing a community checkpoint requires an identified caller, "
            "and this call arrived without one. Anonymous callers may not merge "
            "a pool; depositing into one is unaffected."
        )
    return (
        "Publishing a community checkpoint is a coordinator's act, and this "
        "caller is not configured as a coordinator for this worker. Depositing "
        "into the pool is unaffected and needs no change. If you should be able "
        f"to merge, ask an operator to add your user id to {ENV_VAR}."
    )


def check(caller_id: Any, coordinators: FrozenSet[str]) -> None:
    """Raise :class:`NotAPoolCoordinator` unless *caller_id* may merge.

    The message names what to do and deliberately does NOT list who the
    coordinators are: a refusal that enumerates them hands an unauthorised
    caller the set of identities worth acquiring.
    """
    code = refusal_code(caller_id, coordinators)
    if code is not None:
        raise NotAPoolCoordinator(code, refusal_message(code))
