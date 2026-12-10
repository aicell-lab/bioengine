"""Which calls a run identifier alone may make, pinned so it cannot drift.

A run identifier is a timestamp plus 32 random bits. It is not guessable, but it
IS a bearer capability: anyone it has been shared with keeps whatever it grants,
for as long as the run exists, with no way to withdraw it. So the question
"which calls does holding an identifier let you make" has to have one written
answer, and this file is where that answer is enforced rather than described.

The line is NOT "touches the weights". It is whether the call HANDS OUT or
CREATES weights:

* **Open, gated by the run identifier alone** -- status, progress, logs,
  `infer` and `compute_embedding`. These return OUTPUTS computed with the
  model. The caller never receives the checkpoint and no new model derives from
  it. A shared notebook session is built for several people to try one run's
  model, and gating inference would break that.
* **Owner or administrator** -- `export_model` hands out the weights,
  `contribute` publishes them into the shared pool, and stopping acts on
  somebody else's run.
* **Owner, the dataset's managers, or administrator** -- resuming creates a new
  model derived from the weights, and a run's collaborators are its dataset's
  managers, so a colleague can carry the work on. This is the one restricted
  rule that is WIDER than owner-or-admin, and listing it under the line above
  is how it went stale once already: it shipped that way through four review
  rounds after the code had moved.

The tests below read `entry.py` itself rather than a list maintained by hand, so
a method added later that takes a run identifier and decides neither way fails
`test_EVERY_run_keyed_method_is_on_exactly_one_side`. That is the point: the
cost of this file is that a new run-keyed method forces a decision.
"""

import ast
import pathlib

import pytest

ENTRY = pathlib.Path(__file__).with_name("entry.py")
SOURCE = ENTRY.read_text()
TREE = ast.parse(SOURCE)

# THREE gates, and the number is not the point -- the point is that this file
# must not carry a FIXED LIST of them. Each admits a different set of people:
# `require_caller_may_mutate` is owner-or-admin and governs acting on somebody's
# run; `require_caller_may_resume_run` also admits a MANAGER of the run's
# dataset and governs deriving a model from their checkpoint; and
# `require_caller_may_use_export` binds an export handle to the identity that
# created it.
#
# **A fixed list is how this file produced a VACUOUS PASS, twice.** First it had
# one `GATE` constant, so "is it gated" was the question when the question is
# "by WHICH rule". Then it had two, and a third shipped -- and because the
# detector only knew the two, it answered "not gated" for two methods that had
# just been gated, which is the precise failure this file exists to prevent. The
# detector below therefore DISCOVERS gates by prefix instead of being told them,
# and `test_the_FILE_ACCOUNTS_FOR_EVERY_GATE_THE_APP_DEFINES` fails if the app
# grows a fourth that the classification does not name.
MUTATE_GATE = "require_caller_may_mutate"
RESUME_GATE = "require_caller_may_resume_run"
EXPORT_GATE = "require_caller_may_use_export"

# Any callable whose name starts with this is a caller gate. Matching by PREFIX
# rather than by membership is what makes a new gate visible to the open-set
# check on the day it lands, instead of invisible until somebody notices.
GATE_PREFIX = "require_caller_"

# The parameter names by which a call is keyed to somebody's run. `export_id` is
# included because an export handle is a run key like any other: it is minted by
# `export_model` and the methods that take it are gated in their own right.
#
# It used to say holding the handle "is already a granted capability", which is
# contradicted by CREATOR_OR_ADMIN twenty lines below:
# an export_id is bound to the identity that created it, so a holder who is not
# that identity is refused. A comment asserting the opposite of a set defined
# further down the same file is worse than no comment.
RUN_KEY_PARAMS = frozenset({"session_id", "resume_session_id", "export_id"})

OPEN_TO_ANY_HOLDER = frozenset(
    {
        "get_training_status",  # what was trained, and how far it got
        "infer",  # an OUTPUT of the model, not the model
        "compute_embedding",  # likewise
    }
)

# Bound to the identity that MINTED the handle, which is a third rule and not a
# third opinion. `get_export_status` returns the whole export record, and a
# READY record carries `download_url` -- a six-hour presigned link to the
# packaged weights -- plus `resume_checkpoint_file`; `push_export` streams the
# package to any presigned URL the caller supplies. So an export handle hands
# over the weights.
#
# These two spent a while in a set called UNGATED_UNTIL_RESTRICTED, recording
# that the restriction was ruled on but unshipped. It has since shipped, and
# that set is gone: a "not yet" category outlives the thing it describes and
# then quietly asserts something false.
CREATOR_OR_ADMIN = frozenset({"get_export_status", "push_export"})

OWNER_OR_ADMIN = frozenset(
    {
        "stop_training",  # acts on somebody else's run
        "export_model",  # hands out the weights
        "contribute",  # publishes them into the shared pool
    }
)

# Gated, but by the WIDER rule. `start_training` with `resume_session_id`
# derives a model from somebody else's checkpoint, and the shipped decision is
# that a run's collaborators are its dataset's MANAGERS -- so a co-manager may
# resume, while export, contribute and stop stay owner-or-admin. This set used
# to be folded into OWNER_OR_ADMIN, which asserted the narrower rule and went
# red the moment the wider one shipped. The failure was correct: the
# classification had become untrue, and the repair is to name the second rule
# rather than to loosen the first.
OWNER_MANAGER_OR_ADMIN = frozenset({"start_training"})

# A FIFTH ANSWER, and the reason it is not a sixth "undecided" category.
#
# The four sets above classify a METHOD. `get_onnx_model` cannot be classified
# that way, because who may call it depends on what they pass: with a
# `session_id` the bytes are derived from that run's fine-tuned weights and
# only its owner or an admin may have them; without one the bytes are the
# published base model, which any holder could already fetch, and nothing about
# that call has changed. Forcing it into either set would make a declaration
# that is false half the time -- the same failure the retired
# UNGATED_UNTIL_RESTRICTED set caused, where a set outlived the statement it
# was making.
#
# So the classification is recorded as what it is, and three arms below hold it
# to that rather than letting it be a place to put anything awkward: the method
# must carry the OWNER gate, every call to that gate must be INSIDE a branch on
# the run-key parameter, and the parameter must be optional. A method gated
# unconditionally belongs in OWNER_OR_ADMIN; one that never gates belongs in
# OPEN_TO_ANY_HOLDER. Only a method that genuinely does both can sit here.
GATED_ONLY_WHEN_RUN_KEYED = frozenset({"get_onnx_model"})

#: Which run-key parameter decides the gate, per method of the set above. Named
#: rather than inferred, because "it branches on something" is not the claim --
#: the claim is that it branches on the identifier that makes the answer private.
CONDITIONAL_ON = {"get_onnx_model": "session_id"}


def _public_methods():
    """Every public async method of the app class, with its params and body."""
    out = {}
    for node in ast.walk(TREE):
        if not isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)):
            continue
        if node.name.startswith("_"):
            continue
        params = {a.arg for a in node.args.args} | {a.arg for a in node.args.kwonlyargs}
        out[node.name] = (node, params)
    return out


def _gates_called(node) -> frozenset:
    """EVERY caller gate *node* invokes, DISCOVERED by prefix.

    Discovered rather than enumerated, and that is the whole repair. A version
    of this that took the gate names as arguments could only see the gates it
    was handed, so when a third one shipped it reported two freshly-gated
    methods as ungated. Matching `require_caller_*` means a gate nobody has
    told this file about is still visible to the open-set check.
    """
    found = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            fn = sub.func
            name = getattr(fn, "attr", None) or getattr(fn, "id", None)
            if isinstance(name, str) and name.startswith(GATE_PREFIX):
                found.add(name)
    return frozenset(found)


def _calls_the_gate(node, gate: str = MUTATE_GATE) -> bool:
    """Does *node* call this specific gate? Built on the discovery above, so
    the two cannot disagree about what counts as a gate."""
    return gate in _gates_called(node)


METHODS = _public_methods()
RUN_KEYED = {
    name: (node, params)
    for name, (node, params) in METHODS.items()
    if params & RUN_KEY_PARAMS
}


def test_the_PARSE_FOUND_SOMETHING_to_begin_with():
    """THE CONTROL FOR THE FILE.

    Every assertion below is of the form "this set equals that set". A parse
    that silently found nothing makes all of them pass against empty sets --
    the same way a scan that never executed prints the same zero as a clean
    one. So assert the raw counts first.
    """
    assert len(METHODS) > 10, f"only {len(METHODS)} public methods parsed; parse broke"
    assert len(RUN_KEYED) >= 8, (
        f"only {len(RUN_KEYED)} run-keyed methods found: {sorted(RUN_KEYED)}. "
        "Either the signatures changed or RUN_KEY_PARAMS is wrong."
    )
    for gate in (MUTATE_GATE, RESUME_GATE, EXPORT_GATE):
        assert gate in SOURCE, f"{gate} is not in entry.py at all; it was renamed"


def test_the_FILE_ACCOUNTS_FOR_EVERY_GATE_THE_APP_DEFINES():
    """THE CONTROL FOR THE CLASSIFICATION ITSELF, and the repair for a measured
    vacuous pass.

    This file twice reported freshly-gated methods as ungated, because it held a
    FIXED LIST of gate names and the app had grown one it did not know about.
    The detector now discovers gates by prefix, which fixes the open-set check;
    this fixes the other half, the named sets. It reads the gates the app
    DEFINES out of `training.py` and fails if any is not accounted for here.
    So adding a fourth gate breaks this test on the day it lands, and the
    breakage names the gate.
    """
    import re as _re

    training = (pathlib.Path(__file__).with_name("training.py")).read_text()
    defined = set(_re.findall(r"^def (require_caller_\w+)", training, _re.M))
    assert defined, "no caller gates found in training.py; the pattern is wrong"
    accounted = {MUTATE_GATE, RESUME_GATE, EXPORT_GATE}
    assert defined == accounted, (
        f"the app defines {sorted(defined)} but this file accounts for "
        f"{sorted(accounted)}. Unaccounted: {sorted(defined - accounted)}; "
        f"stale: {sorted(accounted - defined)}. Every gate needs a named set, "
        "or a method it guards can be classified as open."
    )


def test_EVERY_run_keyed_method_is_on_exactly_one_side():
    """The reason this file exists: no UNDECIDED category.

    There are four named ones, because the code gives four answers: open to any
    holder of the identifier, owner-or-admin, owner-or-dataset-manager-or-admin,
    and bound to the export's creator. The COUNT is not the rule -- the rule is
    that a method taking a run identifier sits in exactly one of them.

    An earlier version of this docstring said "no third, undecided category"
    while the file carried a set named UNGATED_UNTIL_RESTRICTED. A "not yet"
    category outlives the thing it describes and then asserts something false,
    which is what happened: the restriction shipped and the set did not move.
    """
    declared = (
        OPEN_TO_ANY_HOLDER
        | OWNER_OR_ADMIN
        | OWNER_MANAGER_OR_ADMIN
        | CREATOR_OR_ADMIN
        | GATED_ONLY_WHEN_RUN_KEYED
    )
    undeclared = set(RUN_KEYED) - declared
    assert undeclared == set(), (
        f"these methods take a run identifier and are on neither side: "
        f"{sorted(undeclared)}. Decide, then add each to OPEN_TO_ANY_HOLDER, "
        "OWNER_OR_ADMIN, OWNER_MANAGER_OR_ADMIN, CREATOR_OR_ADMIN or "
        "GATED_ONLY_WHEN_RUN_KEYED above."
    )
    sets = {
        "OPEN_TO_ANY_HOLDER": OPEN_TO_ANY_HOLDER,
        "OWNER_OR_ADMIN": OWNER_OR_ADMIN,
        "OWNER_MANAGER_OR_ADMIN": OWNER_MANAGER_OR_ADMIN,
        "CREATOR_OR_ADMIN": CREATOR_OR_ADMIN,
        "GATED_ONLY_WHEN_RUN_KEYED": GATED_ONLY_WHEN_RUN_KEYED,
    }
    for a_name, a in sets.items():
        for b_name, b in sets.items():
            if a_name < b_name:
                assert not (a & b), (
                    f"a method cannot be in both {a_name} and {b_name}: "
                    f"{sorted(a & b)}"
                )


def test_the_declared_sets_do_not_name_methods_that_no_longer_EXIST():
    """The other direction, so a rename cannot leave a set asserting nothing."""
    missing = (
        OPEN_TO_ANY_HOLDER
        | OWNER_OR_ADMIN
        | OWNER_MANAGER_OR_ADMIN
        | CREATOR_OR_ADMIN
        | GATED_ONLY_WHEN_RUN_KEYED
    ) - set(METHODS)
    assert (
        missing == set()
    ), f"these are declared but are not public methods of the app: {sorted(missing)}"


@pytest.mark.parametrize("name", sorted(OWNER_OR_ADMIN))
def test_an_OWNER_OR_ADMIN_method_actually_carries_the_MUTATE_gate(name):
    node, _params = METHODS[name]
    assert _calls_the_gate(node, MUTATE_GATE), (
        f"{name} is declared owner-or-admin but never calls {MUTATE_GATE}. "
        "Either the gate was dropped, or this method belongs in "
        "OPEN_TO_ANY_HOLDER, or it is now governed by the wider resume rule and "
        "belongs in OWNER_MANAGER_OR_ADMIN."
    )


@pytest.mark.parametrize("name", sorted(OWNER_MANAGER_OR_ADMIN))
def test_an_OWNER_MANAGER_OR_ADMIN_method_carries_the_RESUME_gate(name):
    """The wider rule, asserted as its own thing.

    **This is the delete-control for the resume gate.** Removing the call --
    the always-allow mutant -- makes this red, and so does swapping it for the
    narrower `require_caller_may_mutate`, because that would silently take the
    dataset's managers back out.
    """
    node, _params = METHODS[name]
    assert _calls_the_gate(node, RESUME_GATE), (
        f"{name} is declared owner-manager-or-admin but never calls "
        f"{RESUME_GATE}. Deriving a model from somebody else's checkpoint must "
        "go through the rule that admits the dataset's managers."
    )


@pytest.mark.parametrize("name", sorted(OPEN_TO_ANY_HOLDER))
def test_an_OPEN_method_does_NOT_carry_the_gate(name):
    """The inverse, and the half that catches an accidental tightening.

    Gating inference is a user-visible break of the shared-notebook flow, and it
    would otherwise be an easy thing to add while fixing something else.
    """
    node, _params = METHODS[name]
    gates = _gates_called(node)
    assert gates == frozenset(), (
        f"{name} is open to any holder of the run identifier, but it now calls "
        f"{sorted(gates)}. Several people are meant to be able to try one run's "
        "model. EVERY require_caller_* call counts, not a fixed list of them: a "
        "tightening is a tightening whichever rule it uses, including one this "
        "file has never heard of."
    )


def _gate_calls(node):
    """Every `require_caller_*` call node inside *node*, as nodes not names."""
    out = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            nm = getattr(sub.func, "attr", None) or getattr(sub.func, "id", None)
            if isinstance(nm, str) and nm.startswith(GATE_PREFIX):
                out.append(sub)
    return out


def _gate_calls_guarded_by(node, param: str):
    """Split *node*'s gate calls into (guarded, all) on whether each one sits
    inside an `if` whose test names *param*.

    This is what makes the conditional category mean something. A method that
    gated unconditionally would be indistinguishable, by name alone, from one
    in OWNER_OR_ADMIN -- and a method that gated on something else entirely
    (a truthy checkpoint, a config flag) would read as conditional while
    refusing a caller for an unrelated reason. Matching the *parameter* named
    in the declaration is the only form of the check that can tell those
    apart.
    """
    every = _gate_calls(node)
    by_id = {id(c): c for c in every}
    guarded = {}
    for sub in ast.walk(node):
        if not isinstance(sub, ast.If):
            continue
        names = {n.id for n in ast.walk(sub.test) if isinstance(n, ast.Name)}
        if param not in names:
            continue
        for stmt in sub.body:
            for inner in ast.walk(stmt):
                if id(inner) in by_id:
                    guarded[id(inner)] = inner
    return list(guarded.values()), every


def _declared_default(node, param: str):
    """The default expression for *param*, or the string "<none declared>".

    `Field(...)` is UNWRAPPED to the value it defaults to, because that is the
    default the caller actually gets. Reading the annotation's wrapper whole
    would make the check satisfiable by any `Field(None, ...)` appearing
    anywhere in the signature, including another parameter's description.
    """
    args = node.args
    positional = args.posonlyargs + args.args
    tail = positional[len(positional) - len(args.defaults) :]
    found = "<none declared>"
    for arg, default in zip(tail, args.defaults):
        if arg.arg == param:
            found = default
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        if arg.arg == param and default is not None:
            found = default
    if isinstance(found, ast.Call):
        fn = getattr(found.func, "attr", None) or getattr(found.func, "id", None)
        if fn == "Field":
            for kw in found.keywords:
                if kw.arg == "default":
                    return kw.value
            return found.args[0] if found.args else "<none declared>"
    return found


@pytest.mark.parametrize("name", sorted(GATED_ONLY_WHEN_RUN_KEYED))
def test_a_CONDITIONALLY_gated_method_carries_the_OWNER_gate(name):
    """Leg one of three: when it is gated, it is gated the OWNER way.

    The decision was that a session's decoder belongs to the caller who holds
    that session, so the narrow `require_caller_may_mutate` is the right rule
    and the wider resume rule is not. Dropping the call -- the always-allow
    mutant -- makes this red.
    """
    node, _params = METHODS[name]
    assert _calls_the_gate(node, MUTATE_GATE), (
        f"{name} is declared conditionally gated but never calls "
        f"{MUTATE_GATE}. A decoder exported from a fine-tuned session hands "
        "over what that session learned, so only the caller who holds the "
        "session may ask for it."
    )


@pytest.mark.parametrize("name", sorted(GATED_ONLY_WHEN_RUN_KEYED))
def test_a_CONDITIONALLY_gated_method_gates_ONLY_on_the_run_key(name):
    """Leg two: every gate call is inside an `if` on the declared parameter.

    Without this arm the category degenerates. An unconditional gate would
    satisfy leg one and quietly close the open path -- here, fetching the
    stock decoder for a model type, which is the published browser flow and
    has no owner to check against.
    """
    param = CONDITIONAL_ON[name]
    node, params = METHODS[name]
    assert param in params, (
        f"{name} is declared conditional on {param!r}, but its signature has "
        f"no such parameter: {sorted(params)}. Fix CONDITIONAL_ON."
    )
    guarded, every = _gate_calls_guarded_by(node, param)
    assert every, (
        f"{name} calls no caller gate at all, so there is nothing conditional "
        "about it. It belongs in OPEN_TO_ANY_HOLDER."
    )
    assert len(guarded) == len(every), (
        f"{name} makes {len(every)} caller-gate call(s) but only "
        f"{len(guarded)} of them are inside an `if` testing {param!r}. A gate "
        "outside that branch refuses callers who passed no run identifier at "
        "all, which is the open path this method is also required to serve."
    )


@pytest.mark.parametrize("name", sorted(GATED_ONLY_WHEN_RUN_KEYED))
def test_a_CONDITIONALLY_gated_methods_run_key_is_OPTIONAL(name):
    """Leg three: the run key defaults to absent.

    The two paths have to be reachable from one signature. A required
    parameter makes the open path unreachable without the caller inventing a
    value, and a default that is anything other than None makes the gated path
    the only one there is -- either way the conditional collapses into one of
    the four fixed sets without a single assertion above noticing.
    """
    param = CONDITIONAL_ON[name]
    node, _params = METHODS[name]
    default = _declared_default(node, param)
    assert default != "<none declared>", (
        f"{name}'s {param!r} has no default, so every caller must supply a run "
        "identifier and the ungated path is unreachable."
    )
    assert isinstance(default, ast.Constant) and default.value is None, (
        f"{name}'s {param!r} defaults to {ast.unparse(default)!r}, not None. "
        "Absent has to mean absent: a non-None default sends every caller down "
        "the gated path."
    )


def _declares_context_true(node) -> bool:
    """Is *node* decorated `@bioengine.method(context=True)`?"""
    for dec in node.decorator_list:
        if not isinstance(dec, ast.Call):
            continue
        for kw in dec.keywords:
            if kw.arg == "context" and isinstance(kw.value, ast.Constant):
                if kw.value.value is True:
                    return True
    return False


@pytest.mark.parametrize("name", sorted(GATED_ONLY_WHEN_RUN_KEYED))
def test_a_CONDITIONALLY_gated_method_is_HANDED_a_caller(name):
    """Leg four: the gate has an identity to judge.

    `@bioengine.method` without `context=True` both publishes `context` as a
    caller-supplied parameter and never injects one, so the gate would see no
    identity and refuse everybody who is not an administrator. That fails in
    the safe direction, which is exactly why nothing else here would catch
    it: no test of who is let IN goes red when the answer becomes nobody.
    """
    node, params = METHODS[name]
    assert "context" in params, (
        f"{name} gates on the caller but takes no `context` parameter, so "
        "there is no identity for the gate to read."
    )
    assert _declares_context_true(node), (
        f"{name} is not declared @bioengine.method(context=True). The proxy "
        "would forward no caller, the gate would see none, and every "
        "non-administrator asking for their own session's decoder would be "
        "refused -- a silent outage rather than a loud one."
    )


def test_INFERENCE_is_open_which_is_the_decision_that_was_actually_taken():
    """Named separately because it is the part a reader will doubt.

    `infer` and `compute_embedding` run the trained model. They are open anyway,
    because what comes back is an output and not the checkpoint, and because
    several people trying one run's model is the shared-notebook flow working as
    intended rather than a leak.
    """
    assert {"infer", "compute_embedding"} <= OPEN_TO_ANY_HOLDER
    for name in ("infer", "compute_embedding"):
        node, _params = METHODS[name]
        gates = _gates_called(node)
        assert (
            gates == frozenset()
        ), f"{name} must not require the owner (it calls {sorted(gates)})"


def test_the_WEIGHT_HANDING_methods_are_the_gated_ones():
    """The complement of the above, stated as the rule rather than per method."""
    assert {"export_model", "contribute"} <= OWNER_OR_ADMIN
    # start_training is gated too, by the WIDER rule: a dataset's managers may
    # resume a colleague's checkpoint, while nobody but the owner or an admin
    # may export or contribute it. Asserting the mutate gate here is what went
    # red when that decision shipped.
    assert "start_training" in OWNER_MANAGER_OR_ADMIN
    node, _params = METHODS["start_training"]
    assert _calls_the_gate(node, RESUME_GATE), (
        "resuming derives a new model from somebody else's checkpoint, so "
        "start_training must gate when resume_session_id is given"
    )
    assert not _calls_the_gate(node, MUTATE_GATE), (
        "start_training must NOT use the owner-or-admin gate: that would "
        "exclude the dataset managers the resume rule admits"
    )


def test_the_README_tells_a_reader_that_sharing_the_id_shares_the_run():
    """The rule is only recorded if a reader can find it.

    Checked as text because what matters is what a reader learns -- from the
    app's own documentation, that an identifier grants this and cannot be
    taken back.
    """
    readme = pathlib.Path(__file__).with_name("README.md").read_text().lower()
    for phrase, why in (
        ("cannot be withdrawn", "that the grant is irrevocable"),
        ("run inference", "that inference is included, not just reading"),
    ):
        assert phrase in readme, f"the README does not say {why} ({phrase!r})"


def test_the_TUTORIAL_says_it_too_where_the_id_is_first_obtained():
    """The other half: the README is not the only place the rule has to appear.

    The README is where somebody looks for a rule; the notebook is where
    somebody first holds an identifier and is about to paste it to a colleague.
    The note belongs at that moment, not only in the reference.
    """
    import json

    nb = json.loads(
        pathlib.Path(__file__).with_name("tutorial_model_finetune.ipynb").read_text()
    )
    text = "\n".join(
        "".join(c.get("source", []))
        for c in nb["cells"]
        if c.get("cell_type") == "markdown"
    ).lower()
    assert (
        "cannot be withdrawn" in text
    ), "the tutorial does not tell the reader the grant is irrevocable"
    assert "run inference with its model" in text, (
        "the tutorial does not say inference is included, which is the part a "
        "reader would not guess"
    )


@pytest.mark.parametrize("name", sorted(CREATOR_OR_ADMIN))
def test_a_CREATOR_OR_ADMIN_method_carries_the_EXPORT_gate(name):
    """An export handle is bound to the identity that minted it.

    This replaces a test that asserted these two were UNGATED, which passed for
    a while after they had been gated: the detector it used knew two gate names
    and the export gate was a third, so "not gated" was answered True about
    gated code. The predecessor was written to fail on the day the restriction
    shipped, and it did not. Hence this assertion names the gate, and
    `test_the_FILE_ACCOUNTS_FOR_EVERY_GATE_THE_APP_DEFINES` makes the next new
    gate impossible to miss the same way.
    """
    node, _params = METHODS[name]
    assert _calls_the_gate(node, EXPORT_GATE), (
        f"{name} hands over an export record, which carries a link to the "
        f"weights, so it must call {EXPORT_GATE}"
    )


def test_an_EXPORT_RECORD_really_does_hand_over_the_weights():
    """Why the export handle is not a progress token, pinned to the source.

    The README says an `export_id` is equivalent to the weights. That claim has
    to be anchored to the code, or it becomes another sentence that drifts: if
    `download_url` ever stops being part of what `get_export_status` returns,
    the warning should be revisited rather than left standing.
    """
    assert "download_url" in SOURCE, "the export record no longer mentions download_url"
    node, _params = METHODS["get_export_status"]
    body = ast.get_source_segment(SOURCE, node) or ""
    # Review caught the previous form of this: it asserted `"_" in body`, which
    # every method body in Python satisfies. Assert the actual filter instead.
    assert 'startswith("_")' in body or "startswith('_')" in body, (
        "get_export_status no longer returns the record filtered only by a "
        "leading-underscore convention; re-check what it exposes"
    )
    assert "download_url" in (
        ast.get_docstring(node) or ""
    ), "get_export_status's own docstring no longer documents download_url"


def test_the_RESUME_gate_is_applied_to_the_RESUMED_run_not_the_new_one():
    """Nit from review, and a real hole: the gate's ARGUMENT was never checked.

    `_calls_the_gate` passes when the gate is called anywhere in the body with
    any argument, so `start_training` gating the freshly minted `session_id`,
    or gating unconditionally, would have stayed green while the docstring
    claimed it gates "when resume_session_id is given".

    So this checks BOTH halves of that sentence: the argument is
    `resume_session_id`, and the call sits inside a branch conditioned on it.
    An earlier version checked only the argument while the docstring claimed
    both -- the same gap, one level up.
    """
    node, _params = METHODS["start_training"]
    args_seen = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            fn = sub.func
            if (getattr(fn, "attr", None) or getattr(fn, "id", None)) == RESUME_GATE:
                args_seen.append(
                    [
                        a.id if isinstance(a, ast.Name) else type(a).__name__
                        for a in sub.args
                    ]
                )
    assert args_seen, f"{RESUME_GATE} is not called in start_training at all"
    assert any("resume_session_id" in a for a in args_seen), (
        f"start_training calls {RESUME_GATE} with {args_seen}, never with "
        "resume_session_id. The gate must be applied to the run being resumed."
    )

    # ...and it must be CONDITIONAL on a resume being asked for. Gating every
    # call would refuse an ordinary new run for anyone but the owner of some
    # other run, which no ruling asks for.
    guarded = False
    for sub in ast.walk(node):
        if not isinstance(sub, ast.If):
            continue
        test_src = ast.get_source_segment(SOURCE, sub.test) or ""
        if "resume_session_id" not in test_src:
            continue
        for inner in ast.walk(sub):
            if isinstance(inner, ast.Call):
                fn = inner.func
                if (
                    getattr(fn, "attr", None) or getattr(fn, "id", None)
                ) == RESUME_GATE:
                    guarded = True
    assert guarded, (
        f"{RESUME_GATE} is called in start_training but not under a branch testing "
        "resume_session_id, so it would gate an ordinary new run too."
    )


def test_the_README_warns_that_an_EXPORT_HANDLE_is_the_weights():
    readme = pathlib.Path(__file__).with_name("README.md").read_text().lower()
    assert "download_url" in readme, "the README does not name download_url"
    for phrase in ("export handle", "bound to the identity that created it"):
        assert phrase in readme, f"the README does not say {phrase!r}"

    # THE RETIRED WORDINGS, each of which was true once and is now false. A
    # pinning test is only as good as its pin: this file previously required
    # "will be restricted", so when the restriction SHIPPED the README kept
    # promising a future change that had already happened, and the test held it
    # there. Both the undecided phrasing and the not-yet phrasing are now
    # forbidden, so the documentation cannot drift back to describing the
    # restriction as pending.
    for retired in ("not yet decided", "will be restricted", "until that ships"):
        assert retired not in readme, (
            f"the README still says {retired!r}. The restriction has SHIPPED: "
            "get_export_status and push_export are bound to the export's "
            "creator. A test that pins a pending-change wording freezes a "
            "statement that is no longer true, which is the failure this file "
            "exists to prevent."
        )
    assert "anyone holding the handle" not in readme, (
        "the README table still says an export handle is open to anyone "
        "holding it, which the shipped gate contradicts"
    )


def test_the_TUTORIAL_warns_about_the_export_handle_too():
    import json

    nb = json.loads(
        pathlib.Path(__file__).with_name("tutorial_model_finetune.ipynb").read_text()
    )
    text = "\n".join(
        "".join(c.get("source", []))
        for c in nb["cells"]
        if c.get("cell_type") == "markdown"
    ).lower()
    assert (
        "not a progress token" in text
    ), "the tutorial hands the reader an export_id without saying what it grants"
    assert "bound to the identity that created it" in text, (
        "the tutorial does not tell the reader that an export handle is bound "
        "to its creator, so a reader still believes passing one works"
    )
    assert "to any caller holding the id" not in text, (
        "the tutorial still says the export record goes to any caller holding "
        "the id, which the shipped gate contradicts"
    )


def test_the_README_TABLE_ROW_itself_names_the_weights():
    """Review's surviving mutant: the original wording could come back.

    Restoring "progress of an export already started" in the `get_export_status`
    row left all 20 tests green, because only the separate paragraph below was
    pinned. A reader scanning the table is exactly who the first version of
    this documentation misled, so the row has to carry the warning too.
    """
    readme = pathlib.Path(__file__).with_name("README.md").read_text()
    rows = [
        ln
        for ln in readme.splitlines()
        if ln.startswith("|") and "get_export_status" in ln
    ]
    assert rows, "no README table row for get_export_status"
    for row in rows:
        low = row.lower()
        assert "weights" in low, f"the table row does not name the weights: {row}"
        assert (
            "progress of an export already started" not in low
        ), "the table row has reverted to describing the handle as progress"


# ── the resume rule, pinned to the CODE's own admission legs ───────────────

#: Each leg `caller_may_resume_run` actually calls, and the thing every
#: documented statement of the rule must say because of it.
#:
#: WHY THIS SHAPE, and it is the whole point of this file's existence. The
#: defect it replaces was a wording pin that REQUIRED `"will be restricted"`, so
#: when the restriction shipped the test held the README promising a future
#: change that had already happened. A pin on a phrase alone repeats that. A pin
#: that reads the code's legs and requires the documentation to name each one
#: cannot: narrowing the prose fails because a leg's phrase goes missing, and
#: narrowing the code fails because the leg set no longer matches.
#: FOR EVERY LEG, THE PHRASE EACH DOCUMENTED STATEMENT MUST CARRY BECAUSE OF IT.
#:
#: Nested per statement, and there is NO escape hatch — which is the fourth
#: shape this table has taken and the first one that cannot be satisfied by
#: filling in nothing. The history is worth keeping, because each version
#: claimed an enforcement it did not have:
#:
#:   1. phrases required of the whole README  -> a whole-file grep; narrowing
#:      two of the three statements left it green.
#:   2. phrases per statement, legs checked by INTERSECTION -> a leg added
#:      under a new name was filtered out before the comparison, while the
#:      failure message said "a leg was added".
#:   3. phrases per leg with a `PER_SITE` sentinel for the admin leg, whose
#:      wording differs -> the VALUES were never read, and once they were, the
#:      sentinel became the hole: a review added a leg to the code, marked it
#:      PER_SITE, changed no documentation, and all 29 tests passed.
#:
#: So: every leg names, for every statement, the text that statement must
#: contain. Adding a leg to the code forces three entries here, and filling
#: them with text the README does not contain fails the statement check. There
#: is nothing to write that enforces nothing.
RESUME_ADMISSION_LEGS = {
    # the run's owner AND the dataset's owners/managers, in one helper
    "_owner_or_comanager": {
        "the capability table row": ("the run's owner", "owns or manages the dataset"),
        "the prose beside the table": ("owns or manages the dataset",),
        "the authoritative paragraph": ("its owner", "owns or manages the dataset"),
    },
    # worded `rw`/admin on `bioimage-io` in the table and the prose, and "an
    # administrator" in the authoritative paragraph. That difference is why the
    # table is nested rather than per-leg -- it is NOT a reason to exempt a leg.
    "caller_is_workspace_admin": {
        "the capability table row": ("`rw`/admin on `bioimage-io`",),
        "the prose beside the table": ("`rw`/admin on `bioimage-io`",),
        "the authoritative paragraph": ("an administrator",),
    },
}

#: Names `caller_may_resume_run` calls that are NOT admission legs. Everything
#: else it calls must be a known leg, so a leg added under ANY new name fails.
RESUME_NON_ADMISSION_CALLS = frozenset(
    {
        "read_status",  # how it FINDS the run, not who may use it
        "frozenset",  # the `writable_datasets` default, in the signature
    }
)

#: Where each statement of the rule lives. The locator must match exactly ONE
#: README line, so a statement that moves or is duplicated fails rather than
#: being read loosely.
RESUME_DOC_LOCATORS = {
    "the capability table row": "| `start_training(resume_session_id=…)` |",
    "the prose beside the table": "**Resuming is deliberately wider**",
    "the authoritative paragraph": "**Resuming sits between the two**",
}


def _called_names(func_node) -> frozenset:
    found = set()
    for sub in ast.walk(func_node):
        if isinstance(sub, ast.Call):
            fn = sub.func
            name = getattr(fn, "attr", None) or getattr(fn, "id", None)
            if isinstance(name, str):
                found.add(name)
    return frozenset(found)


def _function(source: str, name: str):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} is not defined in the source read")


def _readme_lines() -> list:
    return (
        (pathlib.Path(__file__).resolve().parent / "README.md").read_text().splitlines()
    )


def _statement(locator: str) -> str:
    hits = [line for line in _readme_lines() if locator in line]
    assert len(hits) == 1, (
        f"{len(hits)} README line(s) contain {locator!r}; expected exactly 1. "
        "The statement moved or was duplicated, and either way this test is no "
        "longer reading what it thinks it is."
    )
    return hits[0]


def test_THE_CODES_RESUME_LEGS_ARE_THE_ONES_THIS_TEST_KNOWS():
    """The half that catches a NARROWED or WIDENED code.

    Every name `caller_may_resume_run` calls must be either a known admission
    leg or on the explicit non-admission list. Dropping a leg fails; adding one
    under any name fails too.
    """
    training_src = (pathlib.Path(__file__).resolve().parent / "training.py").read_text()
    called = _called_names(_function(training_src, "caller_may_resume_run"))
    admissions = called - RESUME_NON_ADMISSION_CALLS

    assert admissions == set(RESUME_ADMISSION_LEGS), (
        f"caller_may_resume_run's admission calls are {sorted(admissions)}; this "
        f"test knows {sorted(RESUME_ADMISSION_LEGS)}. A leg was added, removed "
        "or renamed -- update RESUME_ADMISSION_LEGS and every documented "
        "statement in RESUME_DOC_STATEMENTS together, which is the pairing this "
        "test exists to force. If the new name is not an admission leg, say so "
        "by adding it to RESUME_NON_ADMISSION_CALLS."
    )


@pytest.mark.parametrize("which", sorted(RESUME_DOC_LOCATORS))
def test_EVERY_DOCUMENTED_STATEMENT_OF_THE_RESUME_RULE_IS_WIDE(which):
    """The half that catches a NARROWED DOCUMENT, once per statement.

    Parametrised so a failure names WHICH of the three places went narrow. A
    review narrowed the authoritative paragraph and the prose while an earlier
    version grepped the whole file, and the table row kept supplying the phrase.
    """
    line = _statement(RESUME_DOC_LOCATORS[which])
    missing = [
        phrase
        for per_statement in RESUME_ADMISSION_LEGS.values()
        for phrase in per_statement[which]
        if phrase not in line
    ]
    assert not missing, f"{which} does not name: {missing}\nline: {line}"


def test_EVERY_LEG_NAMES_A_PHRASE_FOR_EVERY_STATEMENT():
    """THE HATCH IS GONE, and this is the test that keeps it gone.

    Version 3 of the table let a leg declare itself `PER_SITE` and name no
    phrases, which a review showed was exactly "a way to enforce nothing": it
    added a leg to the code, marked it PER_SITE, changed no documentation, and
    everything passed. Every leg must now name at least one non-empty phrase
    for every statement, so there is no value that satisfies the table without
    also constraining the README.
    """
    for leg, per_statement in RESUME_ADMISSION_LEGS.items():
        assert set(per_statement) == set(RESUME_DOC_LOCATORS), (
            f"{leg} names {sorted(per_statement)}; the statements are "
            f"{sorted(RESUME_DOC_LOCATORS)}"
        )
        for which, phrases in per_statement.items():
            assert phrases and all(p.strip() for p in phrases), (
                f"{leg} names no usable phrase for {which!r}, so nothing about "
                "it is enforced there"
            )


def test_NO_COMMENT_IN_THIS_FILE_CONTRADICTS_A_SET_DEFINED_BELOW_IT():
    """No comment in this file may state a rule the sets below it contradict.

    Two did: one described an export handle as already being a granted
    capability, and the module docstring listed resuming under owner-or-admin,
    while the gating sets twenty lines further down said the opposite.

    Asserted as absence of the retired claims rather than presence of the right
    ones, because a comment can be correct in any number of wordings and there
    is exactly one wrong one for each.
    """
    src = pathlib.Path(__file__).resolve().read_text()
    body, _, _ = src.partition("def test_NO_COMMENT_IN_THIS_FILE_CONTRADICTS")
    retired = [
        # `CREATOR_OR_ADMIN` says an export handle is bound to its creator.
        "handle is already a granted capability",
        # the module docstring listed resuming under owner-or-admin
        "model derived from them, and stopping acts",
    ]
    present = [phrase for phrase in retired if phrase in body]
    assert (
        not present
    ), f"these comments state a rule the code does not follow: {present}"
