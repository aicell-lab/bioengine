"""Publishing a community checkpoint is a coordinator's act, and it was anybody's.

A community pool has two roles that look alike and are not. A contributor
deposits one fine-tune for somebody else to judge. A coordinator merges: picks
which deposits survive, scores them against held-out images, and publishes the
checkpoint every later contributor builds on. The merge was guarded by nothing
but the ability to write the pool artifact -- and depositing writes the pool
index, so every contributor already held exactly that permission. The two roles
were indistinguishable at the only place they could have been distinguished.

The intent was documented and unenforced: one parameter description called the
token a "COORDINATOR token". A caller is not obliged to read it.

THE ARM THAT MATTERS IS THE PAIR, not either half. "The merge refuses a
contributor" is satisfiable by breaking the merge, and "a deposit still works"
is satisfiable by checking nothing at all. Only asserting both on the SAME
caller in the same run distinguishes a fix from either kind of damage -- which
is why `test_the_same_caller_cannot_merge_but_can_still_deposit` exists and why
it drives both real coroutines rather than two helpers.

Plain pytest: no Ray, no GPU, no Hypha, no pool artifact. The pure allow-list
functions are driven directly, and for the two entry methods only the transport
either side of the check is stubbed -- the authorisation path itself is real.
"""

from __future__ import annotations

import pytest

import pool_authority

COORDINATOR = "github|49943582"
CONTRIBUTOR = "github|11112222"

# Two campaigns on ONE worker. That is the configuration the per-pool scoping
# exists for: a person trusted to publish POOL is very often a CONTRIBUTOR to
# OTHER_POOL, which is precisely the relationship this module breaks.
POOL = "wsA/community-pool-a"
OTHER_POOL = "wsB/community-pool-b"


# --- the allow-list itself -------------------------------------------------


def test_an_unset_allow_list_refuses_everybody_rather_than_anybody():
    """UNSET MEANS NOBODY, and this is the arm that pins the direction.

    The opposite reading -- "unconfigured means unrestricted" -- is the more
    natural default and leaves exactly the hole this closes, silently, on every
    deployment that has not been told about the setting. A refusal is visible
    and is undone by one environment variable.
    """
    for raw in (None, "", "   ", ",", " , "):
        assert not pool_authority.parse_env(raw).configured(), raw

    code = pool_authority.refusal_code(
        COORDINATOR, pool_authority.parse_env(None), pool_artifact_id=POOL
    )
    assert code == pool_authority.REFUSED_NO_COORDINATORS_CONFIGURED, (
        f"an unconfigured deployment answered {code!r} for a merge. Anything "
        "other than a refusal here means the pre-fix behaviour is still live "
        "wherever nobody has set the variable"
    )


def test_a_wildcard_is_refused_loudly_instead_of_honoured():
    """`*` is how somebody in a hurry reinstates the old behaviour.

    It would read as configured while permitting precisely what the setting
    exists to prevent, so it fails the deployment instead. Checked in company,
    too: a wildcard hidden among real ids must not slip through.
    """
    for raw in (
        "*",
        " * ",
        f"{COORDINATOR},*",
        f"*,{CONTRIBUTOR}",
        # In EITHER position of a scoped entry: "every pool for this person" and
        # "this pool for everybody" are both the hole, spelled differently.
        f"*={COORDINATOR}",
        f"{POOL}=*",
    ):
        with pytest.raises(ValueError) as e:
            pool_authority.parse_env(raw)
        assert pool_authority.ENV_VAR in str(e.value), (
            f"the refusal does not name the setting, so an operator cannot tell "
            f"what to fix: {e.value}"
        )


def test_a_configured_coordinator_may_merge_and_a_contributor_may_not():
    """The discrimination arm. Without it every other arm is satisfied by a
    check that refuses everybody."""
    allowed = pool_authority.parse_env(f"  {COORDINATOR} , other|1 ")
    assert allowed.anywhere == frozenset({COORDINATOR, "other|1"}), allowed

    assert (
        pool_authority.refusal_code(COORDINATOR, allowed, pool_artifact_id=POOL) is None
    ), "a configured coordinator was refused, so the merge is simply broken"
    assert (
        pool_authority.refusal_code(CONTRIBUTOR, allowed, pool_artifact_id=POOL)
        == pool_authority.REFUSED_NOT_A_COORDINATOR
    )


# --- scoping: a coordinator SOMEWHERE is not a coordinator HERE -------------


def test_a_coordinator_of_one_pool_cannot_publish_another():
    """THE arm this scoping exists for, and the one the per-worker list failed.

    A worker can serve two campaigns. Under a single worker-wide list, the
    person trusted to publish pool A could publish pool B — choosing the
    validation data that justified it — and that person is very likely a
    CONTRIBUTOR to B, which is the exact relationship the row is about. The
    refusal is deliberately the ordinary ``pool_not_a_coordinator``: telling a
    caller "you coordinate a different pool" would confirm to whoever asked
    which other pools that identity can publish.
    """
    rules = pool_authority.parse_env(f"{POOL}={COORDINATOR},{OTHER_POOL}={CONTRIBUTOR}")

    assert (
        pool_authority.refusal_code(COORDINATOR, rules, pool_artifact_id=OTHER_POOL)
        == pool_authority.REFUSED_NOT_A_COORDINATOR
    ), "a coordinator of one pool was allowed to publish another"

    # CONTROL, without which the assertion above is satisfied by a scoped list
    # that admits nobody at all.
    assert (
        pool_authority.refusal_code(COORDINATOR, rules, pool_artifact_id=POOL) is None
    ), "the coordinator was refused on their OWN pool"
    assert (
        pool_authority.refusal_code(CONTRIBUTOR, rules, pool_artifact_id=OTHER_POOL)
        is None
    )


def test_the_same_pool_can_have_several_coordinators_and_one_person_several_pools():
    """The two shapes an operator will actually write, neither of which may
    collapse into the other: naming a pool twice adds a second coordinator, and
    naming a person twice against different pools does not widen either entry.
    """
    rules = pool_authority.parse_env(
        f"{POOL}={COORDINATOR},{POOL}={CONTRIBUTOR},{OTHER_POOL}={COORDINATOR}"
    )
    assert rules.by_pool[POOL] == frozenset({COORDINATOR, CONTRIBUTOR})
    assert rules.by_pool[OTHER_POOL] == frozenset({COORDINATOR})
    assert (
        rules.anywhere == frozenset()
    ), f"a scoped entry leaked into the worker-wide set: {rules.anywhere}"
    assert (
        pool_authority.refusal_code(CONTRIBUTOR, rules, pool_artifact_id=OTHER_POOL)
        == pool_authority.REFUSED_NOT_A_COORDINATOR
    ), "listing CONTRIBUTOR for one pool made them a coordinator of another"


def test_a_bare_id_coordinates_every_pool_and_a_scoped_one_does_not():
    """The two forms are distinguished by the `=`, and the broad one has to stay
    available: a single-tenant worker whose operator runs every campaign is a
    real configuration. What must not happen is the two being confused — a
    scoped entry silently coordinating everything would reinstate the hole.
    """
    broad = pool_authority.parse_env(COORDINATOR)
    for pool in (POOL, OTHER_POOL, "ws/never-heard-of-it"):
        assert (
            pool_authority.refusal_code(COORDINATOR, broad, pool_artifact_id=pool)
            is None
        ), pool

    scoped = pool_authority.parse_env(f"{POOL}={COORDINATOR}")
    assert (
        pool_authority.refusal_code(COORDINATOR, scoped, pool_artifact_id=POOL) is None
    )
    # A pool that is NAMED PROPERLY but is not theirs: an authorisation answer.
    for pool in (OTHER_POOL, "ws/never-heard-of-it"):
        assert (
            pool_authority.refusal_code(COORDINATOR, scoped, pool_artifact_id=pool)
            == pool_authority.REFUSED_NOT_A_COORDINATOR
        ), f"a pool-scoped entry admitted {pool!r}"

    # A pool that is not NAMED at all: refused under its own code, which is not
    # an answer about this caller. This arm previously expected
    # `pool_not_a_coordinator` for these, which was the behaviour before the
    # qualification rule and would now send a rightful coordinator who wrote a
    # bare alias to ask for a permission they already hold.
    for pool in (None, 7, "bare-alias"):
        assert (
            pool_authority.refusal_code(COORDINATOR, scoped, pool_artifact_id=pool)
            == pool_authority.REFUSED_POOL_NOT_QUALIFIED
        ), f"an unqualified pool {pool!r} was not refused as unqualified"


def test_a_half_written_scoped_entry_fails_the_deployment():
    """`=github|1` names no pool and `wsA/p=` names no coordinator.

    Both are far likelier to be a typo in a deployment string than an
    intention, and silently discarding either leaves an operator staring at a
    refusal for a coordinator they believe they configured. The entry itself is
    quoted back so they can see which one.
    """
    for raw in (f"={COORDINATOR}", f"{POOL}=", f"{POOL}=  ", f" = "):
        with pytest.raises(ValueError) as e:
            pool_authority.parse_env(raw)
        assert pool_authority.ENV_VAR in str(e.value), str(e.value)

    # CONTROL: a well-formed entry alongside a broken one still raises, rather
    # than the parser quietly keeping the good half.
    with pytest.raises(ValueError):
        pool_authority.parse_env(f"{POOL}={COORDINATOR},{OTHER_POOL}=")


def test_a_scoped_entry_without_a_workspace_fails_the_deployment():
    """`pool-a=github|1` scopes NOTHING, so it is refused rather than accepted.

    Hypha resolves an artifact id with no `/` against the workspace of the token
    making the call. So an entry written that way does not name one pool: it
    admits that coordinator to a same-named pool in EVERY workspace they hold a
    write token for — including another campaign they only deposit into, which
    is the cross-pool relationship this module exists to break. It is the same
    hole a bare worker-wide entry has, reached through a value that looks
    scoped, which is why it fails the deployment instead of being tidied up.
    """
    for pool in ("community-pool-a", "pool-a ", " pool-a", "ws/pool/extra"):
        with pytest.raises(ValueError) as e:
            pool_authority.parse_env(f"{pool}={COORDINATOR}")
        assert pool_authority.ENV_VAR in str(e.value), str(e.value)
        assert "workspace" in str(e.value), (
            f"the refusal does not say what is missing, so an operator cannot "
            f"act on it: {e.value}"
        )

    # CONTROL, and it is the one that matters: the QUALIFIED form must still
    # parse. Without it this arm is satisfied by a parser that rejects every
    # scoped entry, which would refuse every coordinator on every deployment.
    rules = pool_authority.parse_env(f"{POOL}={COORDINATOR}")
    assert rules.may_merge(COORDINATOR, POOL) is True, rules

    # CONTROL: a BARE id is still allowed. It is the deliberate worker-wide
    # form, and "needs a workspace" applies to the pool half of a scoped entry,
    # not to a user id — which contains no `/` and is not an artifact.
    assert pool_authority.parse_env(COORDINATOR).may_merge(COORDINATOR, POOL) is True


def test_a_call_naming_an_unqualified_pool_is_refused_not_compared():
    """The caller-supplied side of the same ambiguity, with its own code.

    A configured side that must be qualified is only half the fix: the pool the
    CALL names is also a string, and comparing a qualified configuration against
    an unqualified request is not a comparison of artifacts. It is refused under
    `pool_artifact_id_not_qualified` rather than folded into
    `pool_not_a_coordinator`, because it says nothing about the caller's
    permissions — a rightful coordinator who wrote the short form would
    otherwise be sent to ask for access they already have.

    Fail closed rather than normalise: the obvious alternative is to expand a
    bare id against the caller's own workspace the way Hypha does, but the
    artifact manager here is opened with the caller's POOL TOKEN, and whether
    that token's workspace is the same as the identity's is not established.
    Refusing needs no answer to that question.
    """
    rules = pool_authority.parse_env(f"{POOL}={COORDINATOR}")

    for pool in ("community-pool-a", "", None, 7, "ws/pool/extra"):
        assert (
            pool_authority.refusal_code(COORDINATOR, rules, pool_artifact_id=pool)
            == pool_authority.REFUSED_POOL_NOT_QUALIFIED
        ), f"pool={pool!r} was not refused as unqualified"

    # CONTROL: the qualified pool this caller coordinates is still admitted, so
    # the arm is not satisfied by refusing everything.
    assert (
        pool_authority.refusal_code(COORDINATOR, rules, pool_artifact_id=POOL) is None
    )

    # CONTROL: a worker-wide coordinator does NOT bypass it. The bare form means
    # "every pool on this worker", not "any string in that argument".
    wide = pool_authority.parse_env(COORDINATOR)
    assert (
        pool_authority.refusal_code(
            COORDINATOR, wide, pool_artifact_id="community-pool-a"
        )
        == pool_authority.REFUSED_POOL_NOT_QUALIFIED
    )
    assert pool_authority.refusal_code(COORDINATOR, wide, pool_artifact_id=POOL) is None


def test_an_unidentified_caller_is_refused_under_its_own_code():
    """Anonymous and no-context are both "not a coordinator", and both get a
    code of their own: an operator reading "you are not on the list" would go
    looking at the list, when the real answer is that no identity arrived."""
    allowed = pool_authority.parse_env(COORDINATOR)
    for caller in (None, "", 0, False, {"id": COORDINATOR}, [COORDINATOR]):
        assert (
            pool_authority.refusal_code(caller, allowed, pool_artifact_id=POOL)
            == pool_authority.REFUSED_CALLER_NOT_IDENTIFIED
        ), f"an unusable caller id {caller!r} was not refused as unidentified"


def test_an_unconfigured_deployment_says_so_even_to_an_unidentified_caller():
    """Order of reporting, and it is the operator-actionable one that wins.

    Both conditions hold at once on a fresh deployment reached anonymously.
    Reporting "you are not identified" there sends an operator to look at a
    token when the thing to fix is that no coordinator exists anywhere.
    """
    assert (
        pool_authority.refusal_code(
            None, pool_authority.EMPTY_RULES, pool_artifact_id=POOL
        )
        == pool_authority.REFUSED_NO_COORDINATORS_CONFIGURED
    )


def test_the_three_codes_are_distinct_and_none_of_them_names_a_coordinator():
    """A refusal that enumerates the allow-list hands an unauthorised caller the
    set of identities worth acquiring."""
    codes = {
        pool_authority.REFUSED_NOT_A_COORDINATOR,
        pool_authority.REFUSED_NO_COORDINATORS_CONFIGURED,
        pool_authority.REFUSED_CALLER_NOT_IDENTIFIED,
    }
    assert len(codes) == 3, f"the refusal codes collide: {codes}"

    allowed = pool_authority.parse_env(COORDINATOR)
    with pytest.raises(pool_authority.NotAPoolCoordinator) as e:
        pool_authority.check(CONTRIBUTOR, allowed, pool_artifact_id=POOL)
    text = str(e.value)
    assert pool_authority.REFUSED_NOT_A_COORDINATOR in text, text
    assert (
        COORDINATOR not in text
    ), f"the refusal names a configured coordinator: {text}"
    # And it says that depositing is unaffected, so a refused contributor does
    # not read this as "the pool has stopped accepting my work".
    assert "deposit" in text.lower(), text


def test_the_refusal_is_a_permission_error_carrying_its_code():
    """So a caller already handling this app's other authorisation refusals
    handles this one, and can branch on the code without parsing a sentence."""
    with pytest.raises(PermissionError) as e:
        pool_authority.check(
            CONTRIBUTOR, pool_authority.parse_env(COORDINATOR), pool_artifact_id=POOL
        )
    assert isinstance(e.value, pool_authority.NotAPoolCoordinator)
    assert e.value.code == pool_authority.REFUSED_NOT_A_COORDINATOR

    # CONTROL: `check` is not raising unconditionally.
    pool_authority.check(
        COORDINATOR, pool_authority.parse_env(COORDINATOR), pool_artifact_id=POOL
    )


def test_the_allow_list_is_read_from_the_environment(monkeypatch):
    """Operator-controlled means it comes from the environment, not the call."""
    monkeypatch.setenv(pool_authority.ENV_VAR, f"{COORDINATOR},{POOL}={CONTRIBUTOR}")
    rules = pool_authority.configured_coordinators()
    assert rules.anywhere == frozenset({COORDINATOR})
    assert rules.by_pool == {POOL: frozenset({CONTRIBUTOR})}
    monkeypatch.delenv(pool_authority.ENV_VAR, raising=False)
    assert not pool_authority.configured_coordinators().configured()


# --- the merge call itself -------------------------------------------------


class _Sentinel(RuntimeError):
    """Raised by the stub the moment the real work is reached, so an arm can
    tell "got past the check" from "was refused" without a pool or a GPU."""


class _Replica:
    """Just enough replica to run `aggregate` up to its first real step.

    Everything here is transport AFTER the authorisation check. Each stub
    records that it was called and then raises, which is what lets an arm
    assert the refusal happened BEFORE any of them -- a check that ran late
    would still refuse, but only once an unauthorised caller had made this
    worker read the pool and take a GPU.
    """

    def __init__(self):
        self.reached: list = []

    async def _check_runtime_available(self, model_type):
        self.reached.append(("runtime", model_type))
        raise _Sentinel("reached the merge work")

    async def _pool_service(self, pool_token):
        self.reached.append(("pool", pool_token))
        raise _Sentinel("reached the pool")

    def _runtime_for(self, model_type):
        self.reached.append(("runtime_for", model_type))
        raise _Sentinel("reached the runtime")


def _entry_cls():
    import entry

    return getattr(entry.EntryApp, "func_or_class", entry.EntryApp)


async def _aggregate(replica, context, **kw):
    """The REAL coroutine, bound to the stub. Only the splits are shaped; every
    value below is a placeholder, because no arm here gets far enough to use
    one -- which is itself part of what is being asserted."""
    fn = getattr(_entry_cls(), "aggregate")
    args = dict(
        pool_artifact_id="ws/pool",
        pool_token="tok",
        gate_val_images=["a"],
        gate_val_labels=["a"],
        witness_val_images=["b"],
        witness_val_labels=["b"],
        gate_split={"artifact_id": "ws/A", "sha256": "0" * 64},
        witness_split={"artifact_id": "ws/B", "sha256": "1" * 64},
        context=context,
    )
    args.update(kw)
    return await fn(replica, **args)


def _ctx(user_id):
    return {"user": {"id": user_id, "is_anonymous": False}} if user_id else {}


@pytest.mark.asyncio
async def test_a_contributor_cannot_publish_the_next_checkpoint(monkeypatch):
    """The finding, driven through the real method.

    This is the arm that goes red when the check is removed, and the `reached`
    assertion is what makes it about authorisation rather than about any later
    error: the refusal has to land before the pool is opened and before a GPU
    is claimed.
    """
    import entry

    monkeypatch.setattr(
        entry, "_POOL_COORDINATORS", pool_authority.parse_env(COORDINATOR)
    )
    r = _Replica()

    with pytest.raises(pool_authority.NotAPoolCoordinator) as e:
        await _aggregate(r, _ctx(CONTRIBUTOR))

    assert e.value.code == pool_authority.REFUSED_NOT_A_COORDINATOR, e.value
    assert r.reached == [], (
        f"the merge was refused only AFTER doing work: {r.reached}. An "
        "unauthorised caller still made this worker open the pool or take a GPU"
    )


@pytest.mark.asyncio
async def test_a_coordinator_of_another_pool_cannot_publish_this_one(monkeypatch):
    """The scoping, driven through the real method rather than the parser.

    Two campaigns on one worker. The caller IS a configured coordinator — just
    not of the pool being merged — so this is the one refusal a worker-wide
    allow-list could not produce, and it is the reason the merge check now
    names the pool. The ``reached`` assertion makes it about authorisation: an
    unauthorised publisher must not get as far as opening the pool.
    """
    import entry

    monkeypatch.setattr(
        entry,
        "_POOL_COORDINATORS",
        pool_authority.parse_env(f"{OTHER_POOL}={COORDINATOR}"),
    )
    r = _Replica()

    with pytest.raises(pool_authority.NotAPoolCoordinator) as e:
        await _aggregate(r, _ctx(COORDINATOR), pool_artifact_id=POOL)

    assert e.value.code == pool_authority.REFUSED_NOT_A_COORDINATOR, e.value
    assert r.reached == [], r.reached

    # CONTROL: the SAME caller and the SAME configuration, on the pool they do
    # coordinate. Without it this arm is satisfied by a scoped list that admits
    # nobody, which would read as a fix and be a broken merge.
    ok = _Replica()
    with pytest.raises(_Sentinel):
        await _aggregate(ok, _ctx(COORDINATOR), pool_artifact_id=OTHER_POOL)
    assert ok.reached, "the coordinator was refused on their own pool too"


@pytest.mark.asyncio
async def test_an_unconfigured_worker_publishes_nothing(monkeypatch):
    """The default state of every deployment that has not been configured yet.

    Deliberately a refusal, and deliberately a different code.
    """
    import entry

    monkeypatch.setattr(entry, "_POOL_COORDINATORS", pool_authority.EMPTY_RULES)
    r = _Replica()

    with pytest.raises(pool_authority.NotAPoolCoordinator) as e:
        await _aggregate(r, _ctx(COORDINATOR))

    assert e.value.code == pool_authority.REFUSED_NO_COORDINATORS_CONFIGURED
    assert r.reached == [], r.reached


@pytest.mark.asyncio
async def test_an_anonymous_caller_cannot_publish(monkeypatch):
    """A pool reachable over an anonymous HTTP route must not be mergeable by
    one. Both the no-context and the explicitly-anonymous shapes."""
    import entry

    monkeypatch.setattr(
        entry, "_POOL_COORDINATORS", pool_authority.parse_env(COORDINATOR)
    )
    for context in (None, {}, {"user": {}}, {"user": {"id": ""}}):
        r = _Replica()
        with pytest.raises(pool_authority.NotAPoolCoordinator) as e:
            await _aggregate(r, context)
        assert (
            e.value.code == pool_authority.REFUSED_CALLER_NOT_IDENTIFIED
        ), f"context {context!r} was not refused as unidentified: {e.value}"
        assert r.reached == [], (context, r.reached)


@pytest.mark.asyncio
async def test_a_configured_coordinator_gets_past_the_check(monkeypatch):
    """MUST NOT REFUSE EVERYBODY — the control without which every arm above is
    satisfied by `raise PermissionError` at the top of the method.

    Getting past the check is the whole assertion; the sentinel that follows is
    the stub announcing the real work was reached, and no arm here goes further
    because a real merge is minutes of exclusive GPU.
    """
    import entry

    monkeypatch.setattr(
        entry, "_POOL_COORDINATORS", pool_authority.parse_env(COORDINATOR)
    )
    r = _Replica()

    with pytest.raises(_Sentinel):
        await _aggregate(r, _ctx(COORDINATOR))

    assert r.reached, (
        "a configured coordinator reached none of the work, so the merge is "
        "refusing everybody and the arms above prove nothing"
    )


def test_the_merge_is_declared_as_wanting_the_injected_context():
    """Without `context=True` the proxy forwards nothing, the identity is absent,
    and the check would refuse every caller as unidentified -- a fence that reads
    as present and is absent. Nothing raises when this is wrong, which is why it
    is asserted here on the published schema and on the flag, exactly as the
    run-mutating calls already are."""
    fn = getattr(_entry_cls(), "aggregate")

    schema = getattr(fn, "__schema__", None)
    assert schema, "aggregate carries no __schema__ to check"
    props = (schema.get("parameters") or {}).get("properties") or {}
    assert props, f"the schema exposes no properties at all: {schema!r}"
    # CONTROL: this is aggregate's schema and not some other method's.
    assert (
        "pool_artifact_id" in props
    ), f"reading the wrong schema -- no pool_artifact_id: {sorted(props)[:8]}"
    assert "context" not in props, (
        "`context` is a PUBLISHED parameter of aggregate, which means it was "
        "not declared @bioengine.method(context=True). A caller could then "
        "supply its own identity, and the coordinator check would be deciding "
        "on a value the caller chose"
    )

    flags = [
        getattr(fn, name)
        for name in dir(fn)
        if "context" in name.lower() and isinstance(getattr(fn, name, None), bool)
    ]
    assert flags and any(flags), (
        f"aggregate is not flagged as wanting the injected context; attrs: "
        f"{[n for n in dir(fn) if not n.startswith('__')][:12]}"
    )


# --- the pair: refused the merge, still allowed the deposit ----------------


@pytest.mark.asyncio
async def test_the_same_caller_cannot_merge_but_can_still_deposit(monkeypatch):
    """BOTH HALVES, ONE CALLER, ONE RUN. The arm this change is really about.

    Closing the merge by closing the pool would satisfy every refusal arm above.
    So this takes one caller who is not a coordinator and asserts the merge is
    refused AND the deposit is not -- the deposit's own authorisation (does this
    caller own the run being contributed?) is a different question, already
    enforced, and is stubbed here so that what remains under test is only
    whether the coordinator list reaches a call it must not reach.
    """
    import entry
    import training

    monkeypatch.setattr(
        entry, "_POOL_COORDINATORS", pool_authority.parse_env(COORDINATOR)
    )
    context = _ctx(CONTRIBUTOR)

    # Half one: this caller may not merge.
    with pytest.raises(pool_authority.NotAPoolCoordinator):
        await _aggregate(_Replica(), context)

    # Half two: the same caller may still deposit. The run-ownership check and
    # the status read are the deposit's own gate and its first real step; both
    # are stubbed, so reaching the second means the coordinator list did not
    # intervene.
    monkeypatch.setattr(training, "require_caller_may_mutate", lambda *a, **k: None)
    seen: list = []

    def _status(session_id):
        seen.append(session_id)
        raise _Sentinel("reached the deposit work")

    monkeypatch.setattr(training, "get_status", _status)

    fn = getattr(_entry_cls(), "contribute")
    with pytest.raises(_Sentinel):
        await fn(
            _Replica(),
            session_id="2026-01-02-030405-abcdef12",
            pool_artifact_id="ws/pool",
            pool_token="tok",
            context=context,
        )

    assert seen == ["2026-01-02-030405-abcdef12"], (
        f"the deposit never reached its first real step: {seen}. Closing the "
        "merge must not close depositing -- that would 'fix' this by removing "
        "the thing contributors are for"
    )
