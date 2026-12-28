"""What an agent finds when it asks the command line about one method of a service."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner
from hypha_rpc.utils import ObjectProxy

import bioengine.cli.call as call_module
from bioengine.cli.cli import main
from bioengine.cli.utils import condense_traceback, first_sentence

SCHEMA = {
    "name": "infer",
    "description": "Run a model on\nan image. Returns a request id.\n\nMore words.",
    "parameters": {
        "type": "object",
        "properties": {
            "model_id": {"type": "string", "description": "Which one.\nAn id."},
            "items": {"type": "array", "items": {"type": "integer"}, "default": [1]},
            "cache": {"enum": ["use", "skip"], "default": "use"},
            "size": {"anyOf": [{"type": "number"}, {"type": "null"}], "default": None},
            "note": {"type": ["string", "null"]},
        },
        "required": ["model_id"],
    },
}


class Service:
    """Like the one of hypha_rpc: its schemas are not plain dicts."""

    def __init__(self):
        async def infer(**kwargs):
            if "model_id" not in kwargs:
                raise RuntimeError("RemoteError:" + RAY)
            return kwargs

        async def bare():
            return "ok"

        infer.__schema__ = ObjectProxy.fromDict(SCHEMA)
        self.infer, self.bare, self.name = infer, bare, "not a method"


RAY = """Traceback (most recent call last):
  File "/x/hypha_rpc/rpc.py", line 1, in f
    await g()
ray.exceptions.RayTaskError(TypeError): \x1b[36mray::ServeReplica:app:Entry.handle()
  File "/x/replica.py", line 1640, in handle
    raise wrapped from e
          ^^^^^^^
  File "/x/schema.py", line 154, in fill
    raise TypeError(
TypeError: Missing required argument: 'model_id'
Second line of it."""


@pytest.fixture
def ask(monkeypatch):
    async def connect(server_url, service_id, token):
        if service_id == "ws/away":
            raise ConnectionError("no such host")
        if token:
            raise ConnectionError("Authentication error: Signature verification failed")
        return Service()

    monkeypatch.setattr(call_module, "connect_service", connect)
    for name in ("HYPHA_TOKEN", "BIOENGINE_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    return lambda *args: CliRunner().invoke(main, ["call", *args])


def test_the_help_of_one_method(ask) -> None:
    answer = ask("ws/app", "infer", "--help")
    assert answer.exit_code == 0
    assert answer.output.splitlines() == [
        "infer",
        "",
        "Run a model on",
        "an image. Returns a request id.",
        "",
        "More words.",
        "",
        "Parameters:",
        "  model_id  (string, required)",
        "      Which one.",
        "      An id.",
        "  items  (array of integer, default: [1])",
        '  cache  ("use" | "skip", default: "use")',
        "  size  (number | null, default: null)",
        "  note  (string | null, optional)",
    ]
    # Also if the option stands before the method, and with arguments beside it.
    assert ask("--help", "ws/app", "infer").output == answer.output
    assert ask("ws/app", "infer", "--arg", "a=1", "--help").output == answer.output


def test_the_schema_as_json(ask) -> None:
    assert json.loads(ask("ws/app", "infer", "--help", "--json").output) == SCHEMA


def test_a_method_without_a_schema(ask) -> None:
    output = ask("ws/app", "bare", "--help").output
    assert "No description." in output and "It takes no parameters." in output


@pytest.mark.parametrize("args", [["--help"], []])
def test_an_unknown_method_lists_the_ones_there_are(ask, args) -> None:
    answer = ask("ws/app", "inferr", *args)
    assert answer.exit_code == 1
    assert "It has: bare, infer" in answer.output


@pytest.mark.parametrize("args", [["--help"], ["ws/app", "--help"]])
def test_without_a_method_it_is_the_help_of_the_command(ask, args) -> None:
    answer = ask(*args)
    assert answer.exit_code == 0
    assert "Usage: main call [OPTIONS] SERVICE_ID [METHOD]" in answer.output
    assert "<method> --help" in answer.output


def test_without_a_connection_the_general_help_and_the_reason(ask) -> None:
    answer = ask("ws/away", "infer", "--help")
    assert answer.exit_code == 1
    assert "Usage: main call" in answer.output
    assert "No help for 'infer'" in answer.output and "no such host" in answer.output


def test_a_refused_token_is_named(ask) -> None:
    answer = ask("ws/app", "infer", "--token", "x")
    assert "refuses the token" in answer.output and "HYPHA_TOKEN" in answer.output
    assert "Check the service ID" not in answer.output


def test_no_service_id_is_an_error(ask) -> None:
    answer = ask()
    assert answer.exit_code == 2
    assert "Missing argument 'SERVICE_ID'" in answer.output


def test_the_list_says_what_each_method_does(ask, monkeypatch) -> None:
    answer = json.loads(ask("ws/app", "--list-methods").output)
    assert answer["methods"] == ["bare", "infer"]  # names alone, as before
    assert answer["descriptions"] == {"bare": "", "infer": "Run a model on an image."}


@pytest.mark.parametrize(
    "text, first",
    [
        ("One. Two.", "One."),
        ("  Wrapped\n  line, v1.2 of it\n\nSecond.", "Wrapped line, v1.2 of it"),
        (
            "Start, e.g. now; gives it incl. the id. Ask.",
            "Start, e.g. now; gives it incl. the id.",
        ),
        ("No full stop, e.g. this", "No full stop, e.g. this"),
        ("", ""),
        (None, ""),
    ],
)
def test_the_first_sentence(text, first) -> None:
    assert first_sentence(text) == first


def test_the_frames_of_ray_are_dropped_too(ask) -> None:
    cause = "TypeError: Missing required argument: 'model_id'\nSecond line of it."
    assert condense_traceback("Failed: RemoteError:" + RAY) == "Failed: " + cause
    output = ask("ws/app", "infer").output
    assert output.startswith("Error: Call to 'infer' failed: TypeError: Missing")
    assert "File " not in output


def test_the_examples_in_the_help_name_methods_that_exist(ask) -> None:
    """Those of the public model-runner, in its source."""
    root = Path(__file__).parents[2]
    entry = (root / "apps/model-runner/entry.py").read_text()
    texts = [ask("--help").output, CliRunner().invoke(main, ["--help"]).output]
    texts.append(call_module.__doc__)
    named = [
        line.split("bioimage-io/model-runner ")[1].split()[0]
        for text in texts
        for line in text.splitlines()
        if "bioimage-io/model-runner " in line and "e.g." not in line
    ]
    methods = {name for name in named if not name.startswith("-")}
    assert {"infer", "get_status", "search_models"} <= methods
    assert [name for name in methods if f"async def {name}(" not in entry] == []


@pytest.mark.parametrize("package", ["click", "httpx"])
def test_a_missing_package_is_named_and_how_to_get_it(tmp_path, package) -> None:
    """For whoever installs bioengine without the extra ``cli``."""
    (tmp_path / f"{package}.py").write_text(
        f"raise ModuleNotFoundError('it is not here', name={package!r})"
    )
    root = Path(__file__).parents[2]
    run = subprocess.run(
        [sys.executable, "-m", "bioengine.cli", "--help"],
        env={**os.environ, "PYTHONPATH": f"{tmp_path}{os.pathsep}{root}"},
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 1 and "Traceback" not in run.stderr
    assert f"needs the package '{package}'" in run.stderr
    assert "bioengine[cli]" in run.stderr


def test_the_installed_command_starts_there() -> None:
    text = (Path(__file__).parents[2] / "pyproject.toml").read_text()
    assert 'bioengine = "bioengine.cli.start:main"' in text


def test_the_check_of_the_published_page_does_not_ask_for_help() -> None:
    """Every command has ``--help``; the page need not name it for each."""
    path = Path(__file__).parents[2] / "scripts" / "check_published_cli_reference.py"
    spec = importlib.util.spec_from_file_location("check_page", path)
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    options = check.declared_flags(main)["call"]["options"]
    assert "--help" not in options and "--list-methods" in options
