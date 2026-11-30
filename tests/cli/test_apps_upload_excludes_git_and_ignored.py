"""``bioengine apps upload`` and ``apps deploy`` must not publish ``.git`` or ignored files.

Both commands used to walk the app directory themselves, skipping only ``__pycache__``. That
published everything else the directory happened to hold: files the repository ignores, and the
whole of ``.git`` -- including ``.git/config``, which carries remote URLs and therefore any
credential embedded in one. A committed artifact version is immutable, so such a file cannot be
withdrawn afterwards, only superseded.

Two things about the shape of these arms:

* They drive the real **commands** through ``CliRunner``, capturing what is handed to
  ``upload_app``, rather than calling a helper. A helper-only arm could not go RED against the
  unfixed code, because on unfixed code there is no helper -- the walk is inline -- so the import
  would fail and that is a collection ERROR, not a failure.
* ``deploy`` is covered as well as ``upload``, deliberately. The walk was duplicated verbatim in
  the two commands, which is how one of them came to be overlooked in the first place. An arm that
  tested only ``upload`` would have passed over exactly the half that was missed.

The fixture is a real ``git init`` repository, not a mocked ``check-ignore``: the exclusion is
git's answer, and a fake would assert our idea of git's rules rather than git's.
"""

import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from bioengine.cli.apps import apps_group


def _git(*args, cwd):
    subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True)


#: Two DISTINCT markers. The credential arm must be able to fail for exactly one reason.
#: A single shared marker let that arm pass off the ignored file's copy while `.git` was not
#: in the packed tree at all -- it reported green about a file it never examined.
ENV_MARKER = "ENVFILE_MARKER_NOT_A_REAL_TOKEN"
GITCONFIG_MARKER = "GITCONFIG_MARKER_NOT_A_REAL_TOKEN"


@pytest.fixture
def app_repo(tmp_path):
    """An app directory that is ITSELF a repository root, so ``.git`` is inside the bundle.

    The app directory has to be the repository root, not a subdirectory of one. With the app
    one level down, ``.git`` is a SIBLING of the packed tree and ``rglob`` never reaches it --
    so an arm written that way asserts nothing about git internals while appearing to cover
    them. A scratch app made with ``git init`` is the realistic shape of this exposure anyway.
    """
    root = tmp_path / "work"
    root.mkdir()
    app = root / "my-app"
    app.mkdir()
    # init INSIDE the app directory: app_path/.git, which rglob does reach.
    _git("init", "-q", ".", cwd=app)
    # A token in a remote URL is the exposure that matters most; it lands in .git/config.
    _git(
        "remote",
        "add",
        "origin",
        f"https://x-access-token:{GITCONFIG_MARKER}@github.com/org/repo.git",
        cwd=app,
    )
    (app / ".gitignore").write_text("*.env\nsecrets/\n")
    (app / "manifest.yaml").write_text(
        "id: my-app\n"
        'id_emoji: "ok"\n'
        "name: My App\n"
        "description: d\n"
        "type: ray-serve\n"
        "format_version: 0.6.0\n"
        "entry: my_app.deployment:Cls\n"
        "version: 1.0.0\n"
    )
    pkg = app / "my_app"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "deployment.py").write_text("x = 1\n")
    # The two files git is told to ignore.
    (app / "prod.env").write_text(f"TOKEN={ENV_MARKER}\n")
    (app / "secrets").mkdir()
    (app / "secrets" / "key.pem").write_text("key\n")
    # __pycache__ is skipped whatever git says; included so the arm cannot pass merely
    # because the directory was clean.
    cache = pkg / "__pycache__"
    cache.mkdir()
    (cache / "deployment.cpython-311.pyc").write_bytes(b"\x00\x01")
    return app


class _FakeWorker:
    """Captures the file list the command hands to ``upload_app``."""

    def __init__(self, sink):
        self._sink = sink

    async def upload_app(self, **kwargs):
        self._sink.append(kwargs.get("files"))
        return "ws/my-app"

    async def deploy_app(self, **kwargs):
        return {
            "application_id": "my-app",
            "artifact_id": "ws/my-app",
            "version": "1.0.0",
            "version_source": "requested",
        }

    async def get_app_status(self, *a, **k):
        return {"my-app": {"status": "RUNNING", "version": "1.0.0"}}


@pytest.fixture
def captured(monkeypatch):
    """Patch the worker connection and return the list that receives the file lists."""
    sink = []

    def _require_worker(worker_service_id, token, server_url):
        return ("http://server", "ws/worker", "tok")

    async def _connect_worker(server_url, worker_service_id, token):
        return _FakeWorker(sink)

    monkeypatch.setattr("bioengine.cli.apps.require_worker", _require_worker)
    monkeypatch.setattr("bioengine.cli.apps.connect_worker", _connect_worker)
    return sink


def _names(file_list):
    return sorted(f["name"] for f in file_list)


@pytest.mark.parametrize("command", ["upload", "deploy"])
def test_neither_command_publishes_git_internals_or_ignored_files(
    command, app_repo, captured
):
    runner = CliRunner()
    result = runner.invoke(apps_group, [command, str(app_repo)], catch_exceptions=False)

    assert captured, (
        f"`apps {command}` never reached upload_app, so this arm measured nothing. "
        f"exit={result.exit_code} output={result.output!r}"
    )
    names = _names(captured[0])

    # The whole point: git internals must not be in the bundle at all.
    # `.gitignore` is NOT an internal -- git does not ignore it and the packer ships it, so
    # the message reports the same set the assertion tests. A looser filter here listed
    # `.gitignore` as a violation, which would send a reader after a file that is fine.
    internals = [n for n in names if n == ".git" or n.startswith(".git/")]
    assert not internals, f"`apps {command}` published git internals: {internals}"
    # ...and neither may the files git was told to ignore.
    assert (
        "prod.env" not in names
    ), f"`apps {command}` published a git-ignored file: prod.env"
    assert (
        "secrets/key.pem" not in names
    ), f"`apps {command}` published a git-ignored file: secrets/key.pem"
    # __pycache__ is excluded on every version, git or no git.
    assert not [n for n in names if "__pycache__" in n], f"__pycache__ leaked: {names}"

    # THE CONTRACT clause 2 is actually about: the CLI route must agree with the PACKER.
    # `upload` and `deploy` agreeing with each other is structural now that they share one
    # helper; it would still hold if both drifted away from the packer together, which is the
    # divergence this change exists to remove. This comparison has teeth HERE, inside a work
    # tree, where the unfixed CLI packs .git and the packer does not.
    from bioengine.utils.artifact_utils import create_file_list_from_directory

    packer_names = sorted(f["name"] for f in create_file_list_from_directory(app_repo))
    assert names == packer_names, (
        f"`apps {command}` and the packer disagree about what to publish.\n"
        f"  only in CLI   : {sorted(set(names) - set(packer_names))}\n"
        f"  only in packer: {sorted(set(packer_names) - set(names))}"
    )

    # POSITIVE half: the real app files must still be there. Without this, a packer that
    # returned nothing at all would satisfy every assertion above.
    assert "manifest.yaml" in names, f"the manifest was dropped: {names}"
    assert "my_app/deployment.py" in names, f"the deployment file was dropped: {names}"
    assert "my_app/__init__.py" in names, f"the package init was dropped: {names}"


def test_the_credential_bearing_git_config_is_the_specific_file_kept_out(
    app_repo, captured
):
    """Named separately because it is the reason this is a security fix and not tidiness.

    ``.git/config`` holds the remote URL. If the repository was cloned over HTTPS with a
    token in that URL, the token is in this file, and an immutable artifact version is the
    one place you cannot delete it from.
    """
    # The fixture must actually contain the exposure, or the arm proves nothing.
    config = app_repo / ".git" / "config"
    assert config.is_file(), "fixture is wrong: no .git/config"
    assert (
        GITCONFIG_MARKER in config.read_text()
    ), "fixture is wrong: the remote URL carries no credential, so there is nothing to leak"

    runner = CliRunner()
    runner.invoke(apps_group, ["upload", str(app_repo)], catch_exceptions=False)
    assert captured, "upload never reached upload_app"

    blob = "\n".join(f"{f['name']}\n{f.get('content', '')}" for f in captured[0])
    assert (
        GITCONFIG_MARKER not in blob
    ), "the credential from .git/config reached the upload payload"
    # The ignored file carries a DIFFERENT marker, asserted separately. With one shared
    # marker this arm could go red on the env file while .git was never packed at all.
    assert (
        ENV_MARKER not in blob
    ), "the credential from the git-ignored prod.env reached the upload payload"


@pytest.mark.parametrize("command", ["upload", "deploy"])
def test_outside_a_work_tree_both_routes_agree_that_gitignore_is_inert(
    command, tmp_path, captured, monkeypatch
):
    """CHARACTERISATION, not a requirement: outside a work tree there is no git filtering.

    A `.gitignore` beside an app is inert when no repository encloses it, so a file it names IS
    published. What this arm asserts as a CONTRACT is that **both upload routes agree**. That
    the ignored file is published is recorded as current behaviour, and **tightening it later
    would be an improvement, not a regression** -- if the packer is made to filter outside a
    work tree too, update this arm; do not treat it as a reason not to.

    Written that way on review: an arm that pins a leak as required behaviour forces whoever
    closes the leak to first delete a test calling it "deliberate".

    The premise is CHECKED rather than assumed. `tmp_path` is outside a work tree only if the
    basetemp happens to be; run with `--basetemp` inside a checkout, or a TMPDIR inside one, and
    the first version of this arm went RED against perfectly correct code. The ceiling makes the
    premise true, and the assertion below makes a broken premise say so instead of
    masquerading as a behaviour change.
    """
    # Stop git discovery walking above tmp_path, whatever encloses the basetemp.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    app = tmp_path / "loose-app"
    app.mkdir()
    (app / "manifest.yaml").write_text(
        "id: loose-app\n"
        'id_emoji: "ok"\n'
        "name: Loose\n"
        "description: d\n"
        "type: ray-serve\n"
        "format_version: 0.6.0\n"
        "entry: loose.deployment:Cls\n"
        "version: 1.0.0\n"
    )
    pkg = app / "loose"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "deployment.py").write_text("x = 1\n")
    # A .gitignore with no repository around it: inert.
    (app / ".gitignore").write_text("*.env\n")
    (app / "prod.env").write_text(f"TOKEN={ENV_MARKER}\n")

    # PREMISE CHECK before measuring anything: this directory must really be outside a work
    # tree. A failure here is a broken fixture and says so, rather than reading as the
    # behaviour under test having changed.
    inside = subprocess.run(
        ["git", "-C", str(app), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
    )
    assert inside.returncode != 0 or inside.stdout.strip() != "true", (
        "fixture premise broken: this directory IS inside a git work tree "
        f"(git said {inside.stdout.strip()!r}), so it cannot measure the no-work-tree case. "
        "Is the basetemp or TMPDIR inside a checkout?"
    )

    runner = CliRunner()
    result = runner.invoke(apps_group, [command, str(app)], catch_exceptions=False)
    assert captured, (
        f"`apps {command}` never reached upload_app. "
        f"exit={result.exit_code} output={result.output!r}"
    )
    names = _names(captured[0])

    # CURRENT BEHAVIOUR (characterisation): the ignored file is published out here.
    assert "prod.env" in names, (
        "outside a work tree the .gitignore is inert, so prod.env is currently PACKED. If this "
        "now fails because filtering was extended outside work trees, that is an IMPROVEMENT -- "
        f"update this arm rather than reverting the change. Got: {names}"
    )
    assert (
        "manifest.yaml" in names and "loose/deployment.py" in names
    ), f"the real app files must still be packed: {names}"
    # There is no repository here, so there is nothing for the .git exclusion to act on.
    assert not [
        n for n in names if n == ".git" or n.startswith(".git/")
    ], f"there is no repository in this fixture, so no .git entry can be legitimate: {names}"

    # THE ACTUAL CONTRACT: the CLI route must agree with the PACKER, not merely with its own
    # other subcommand. `upload` and `deploy` now share one helper, so their agreeing with each
    # other is structural and would hold even if both drifted away from the packer together --
    # which is the divergence this whole change exists to remove. Comparing against the packer's
    # own output is what makes the claimed contract the thing being tested.
    from bioengine.utils.artifact_utils import create_file_list_from_directory

    packer_names = sorted(f["name"] for f in create_file_list_from_directory(app))
    assert names == packer_names, (
        f"`apps {command}` and the packer disagree about what to publish.\n"
        f"  CLI   : {names}\n"
        f"  packer: {packer_names}"
    )
