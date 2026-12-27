"""
bioengine call — call any method on any BioEngine service.

Connects to a Hypha service by ID and invokes a method with JSON arguments.
Designed for AI agent use: JSON output by default, structured errors.

Examples:
  bioengine call bioimage-io/model-runner --list-methods
  bioengine call bioimage-io/model-runner infer --help
  bioengine call bioimage-io/model-runner get_status
  bioengine call bioimage-io/model-runner search_models --args '{"keywords": ["nucleus"]}'
  bioengine call bioimage-io/my-app process --arg text=hello --arg max_length=100
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Optional

import click

from bioengine.cli.utils import (
    connect_service,
    describe_method,
    error_exit,
    first_sentence,
    get_server_url,
    get_token,
    plain,
    print_json,
)


def _parse_value(s: str):
    """Auto-type a KEY=VALUE string value: try int, float, bool, else string."""
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _methods(svc) -> dict:
    """The methods of a service with their schemas, which can be empty."""
    found = {}
    for name in dir(svc):
        method = None if name.startswith("_") else getattr(svc, name, None)
        if callable(method):
            found[name] = plain(getattr(method, "__schema__", None) or {})
    return found


def _no_such_method(service_id: str, method: str, methods: dict) -> None:
    error_exit(
        f"Method '{method}' not found on service '{service_id}'. "
        f"It has: {', '.join(methods)}",
        f"bioengine call {service_id} <method> --help shows what one does and takes.",
    )


@click.command("call", add_help_option=False)
@click.argument("service_id", required=False, default=None, metavar="SERVICE_ID")
@click.argument("method", required=False, default=None)
@click.option(
    "--args",
    "args_json",
    default=None,
    metavar="JSON",
    help=(
        'Method arguments as a JSON object, e.g. \'{"key": "value", "n": 10}\'. '
        "Merged with any --arg flags (--arg takes precedence)."
    ),
)
@click.option(
    "--arg",
    "arg_pairs",
    multiple=True,
    metavar="KEY=VALUE",
    help=(
        "Individual argument. Values are auto-typed: integers, floats, booleans, "
        "or strings. Repeat for multiple arguments. "
        "Use --args for complex types (lists, dicts)."
    ),
)
@click.option(
    "--list-methods",
    "list_methods",
    is_flag=True,
    default=False,
    help="List the service's methods, with the first sentence of each.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Output result as JSON (automatically enabled when stdout is not a TTY).",
)
@click.option(
    "--token",
    envvar=["HYPHA_TOKEN", "BIOENGINE_TOKEN"],
    default=None,
    metavar="TOKEN",
    help="Hypha auth token. Can also be set via HYPHA_TOKEN env var.",
)
@click.option("--server-url", envvar="BIOENGINE_SERVER_URL", default=None, hidden=True)
@click.option(
    "--help",
    "show_help",
    is_flag=True,
    default=False,
    help=(
        "Show this message and exit. After a METHOD: its description, parameters, "
        "types and defaults (with --json the schema)."
    ),
)
@click.pass_context
def call_command(
    ctx,
    service_id,
    method,
    args_json,
    arg_pairs,
    list_methods,
    as_json,
    token,
    server_url,
    show_help,
):
    """
    Call any method on any deployed BioEngine service.

    SERVICE_ID is the Hypha service identifier, e.g. 'bioimage-io/model-runner'
    or 'my-workspace/my-app'. METHOD is the name of the method to call.

    Read what a method does, takes and returns before the first call to it. Some
    return a request id to ask with, not the result:

    \b
      bioengine call <service-id> --list-methods
      bioengine call <service-id> <method> --help

    \b
    Arguments are passed as a JSON object via --args, or as individual
    KEY=VALUE pairs via --arg (auto-typed: int, float, bool, or string):
      --args '{"keywords": ["nucleus"], "limit": 5}'
      --arg keywords=nucleus --arg limit=5

    \b
    Examples:
      bioengine call bioimage-io/model-runner infer --help
      bioengine call bioimage-io/model-runner get_status
      bioengine call bioimage-io/model-runner search_models --args '{"keywords": ["nucleus"]}'
      bioengine call bioimage-io/my-app process --arg text=hello --arg max_length=100
    """
    if show_help and not (service_id and method):
        click.echo(ctx.get_help())
        return
    if not service_id:
        raise click.UsageError("Missing argument 'SERVICE_ID'.", ctx)
    server_url = get_server_url(server_url)
    token = get_token(token)
    force_json = as_json or not sys.stdout.isatty()

    async def _run():
        try:
            svc = await connect_service(server_url, service_id, token)
        except Exception as exc:
            if show_help:
                click.echo(ctx.get_help() + "\n")
            hint = "Check the service ID and make sure the service is running."
            if "Authentication error" in str(exc):
                hint = (
                    "The server refuses the token. It comes from --token, HYPHA_TOKEN "
                    "or BIOENGINE_TOKEN. A public service needs none."
                )
            what = f"Could not connect to service '{service_id}'"
            if show_help:
                what = f"No help for '{method}'. {what}"
            error_exit(f"{what}: {exc}", hint)

        methods = _methods(svc)
        if show_help:
            if method not in methods:
                _no_such_method(service_id, method, methods)
            if as_json:
                print_json(methods[method])
            else:
                click.echo(describe_method(method, methods[method]))
            return

        if list_methods:
            texts = {
                m: first_sentence(s.get("description")) for m, s in methods.items()
            }
            if force_json:
                print_json(
                    {
                        "service_id": service_id,
                        "methods": list(methods),
                        "descriptions": texts,
                    }
                )
            else:
                click.echo(f"Methods on '{service_id}':")
                for m, text in texts.items():
                    click.echo(f"  {m}" + (f"  - {text}" if text else ""))
                click.echo(f"\nMore: bioengine call {service_id} <method> --help")
            return

        if not method:
            error_exit(
                "No method specified.",
                "Pass a method name or use --list-methods to see available methods.",
            )

        # Build kwargs
        kwargs = {}
        if args_json:
            try:
                kwargs = json.loads(args_json)
            except json.JSONDecodeError as e:
                error_exit(
                    f"Invalid JSON in --args: {e}",
                    "Wrap the JSON in single quotes and use double quotes inside.",
                )

        for kv in arg_pairs:
            if "=" not in kv:
                error_exit(f"Invalid --arg '{kv}': must be KEY=VALUE format.")
            k, v = kv.split("=", 1)
            kwargs[k] = _parse_value(v)

        fn = getattr(svc, method, None)
        if fn is None:
            _no_such_method(service_id, method, methods)

        try:
            if kwargs:
                result = await fn(**kwargs)
            else:
                result = await fn()
        except Exception as exc:
            error_exit(f"Call to '{method}' failed: {exc}")

        if force_json or isinstance(result, (dict, list)):
            print_json(result)
        else:
            click.echo(str(result))

    asyncio.run(_run())
