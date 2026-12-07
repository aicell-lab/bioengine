#!/usr/bin/env python3
"""Hold the PUBLISHED CLI reference page to what this CLI actually declares.

The page documenting `bioengine`'s commands lives in another repository and is
served from a website. It has drifted from the CLI twice: once with flags that
no longer existed, once with argument lists the CLI never had. Both times the
page looked plausible and nothing noticed, because the only reader who could
tell is the CLI itself.

This check reads the page as published, extracts its `Usage: bioengine ...`
command blocks, and compares each block's flags and argument names against what
click declares for that command. It reads the page's stated conventions FROM
the page, so a convention the page does not declare is not granted.

WHY THIS LIVES IN THIS REPOSITORY. The comparison needs `bioengine` importable,
which is free here and is a new dependency anywhere else.

WHY IT IS NOT A UNIT TEST, and not a pull-request gate. It needs the network,
and the two repositories legitimately disagree for a while after every CLI
change: measured over seven flag-changing commits, the page was updated between
5 hours and 5 days later. A gate on push would therefore be red as a matter of
routine, and a check that is normally red teaches people to ignore it. So this
runs on a schedule and on demand, where a red means "the published page is
stale now", which is exactly true whenever it fires.

EXIT CODES, and the middle one is the point:

    0   every block agrees with the CLI
    1   a disagreement, with each one named
    2   NOTHING WAS CHECKED -- the CLI could not be imported, the page could
        not be retrieved, or the page yielded no command blocks

A retrieval failure must never be a 0. The failure mode this check exists to
prevent is a confident silence, so it refuses rather than passing when it
cannot see its subject.

Usage:
    python3 scripts/check_published_cli_reference.py
    python3 scripts/check_published_cli_reference.py --page path/to/local.md
    python3 scripts/check_published_cli_reference.py --page https://host/p.md

Run it with a plain `python3`, NOT `python3 -I`: `-I` implies `-E`, so it
ignores PYTHONPATH and introspects whatever `bioengine` is installed rather
than the tree you meant to check.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import urllib.error
import urllib.request

PUBLISHED_PAGE = "https://bioimage.io/skills/bioengine/references/cli_reference.md"

# Exit codes, named so the call sites read as intentions.
AGREES = 0
DISAGREES = 1
NOT_CHECKED = 2


def refuse(message: str) -> "NoReturn":  # noqa: F821 - quoted for 3.9/3.10
    """Exit 2 with a message that says nothing was checked."""
    sys.stderr.write(f"REFUSED: {message}\nNO command block was checked.\n")
    raise SystemExit(NOT_CHECKED)


def fetch(page: str, timeout: float, attempts: int) -> str:
    """The page text, or a refusal. A local path is allowed, for the test arms.

    Retries are here because the published page is served from a CDN and a
    single transient 5xx is not news. A persistent failure still refuses: the
    distinction this function must preserve is "the page disagrees" versus "I
    could not read the page", and collapsing the second into the first is the
    whole defect class.
    """
    if not page.startswith(("http://", "https://")):
        if not os.path.exists(page):
            refuse(f"no such local page: {page}")
        with open(page, encoding="utf-8") as handle:
            return handle.read()

    last = ""
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(
                page,
                headers={
                    # Generic on purpose: this runs in CI and the request
                    # should not carry anything about who or what ran it.
                    "User-Agent": "bioengine-cli-reference-check",
                    "Cache-Control": "no-cache",
                },
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = getattr(response, "status", None) or response.getcode()
                if status != 200:
                    last = f"HTTP {status}"
                    continue
                body = response.read().decode("utf-8", "replace")
            if not body.strip():
                last = "an empty body with a 200"
                continue
            return body
        except (urllib.error.URLError, OSError, ValueError) as err:
            last = f"{type(err).__name__}: {err}"
        if attempt < attempts:
            print(f"  retrieval attempt {attempt} failed ({last}); retrying")
    refuse(f"could not retrieve {page} in {attempts} attempt(s): {last}")


def declared_flags(cli) -> dict:
    """Every command's user-facing options and argument names, from click.

    Read from click rather than from rendered `--help` text, because rendered
    help wraps long option names across lines and a text scan truncates them
    without saying so.
    """
    import click

    def walk(cmd, path):
        if isinstance(cmd, click.Group):
            for name, sub in sorted(cmd.commands.items()):
                yield from walk(sub, path + [name])
            return
        options, arguments, optional = set(), [], set()
        for param in cmd.params:
            if isinstance(param, click.Option):
                if getattr(param, "hidden", False):
                    continue
                options |= set(param.opts) | set(param.secondary_opts)
            elif isinstance(param, click.Argument):
                try:
                    metavar = param.make_metavar(click.Context(cmd))
                except TypeError:  # click < 8.2 takes no context
                    metavar = param.make_metavar()
                arguments.append(metavar)
                # Carried separately because the metavar does not always say
                # it: click brackets `[METHOD]` itself but hands back a bare
                # `APP_ID...` for a not-required variadic argument.
                if not param.required:
                    optional.add(metavar)
        yield " ".join(path), {
            "options": sorted(options),
            "arguments": arguments,
            "optional": sorted(optional),
        }

    return dict(walk(cli, []))


LABEL = re.compile(r"^\s*(?:Options:|Arguments:)?\s*")
TOKEN = re.compile(r"^(-[-\w/]*)")
ANYFLAG = re.compile(r"(--?[a-zA-Z][-\w]*)")  # unanchored: `-n/--tail` has `/`


def page_flags(buf: list) -> dict:
    """The flags a block DECLARES, keyed to the line that declared them.

    Structural rather than a text scan for flag-shaped strings, because prose
    inside a block mentions flags too and a scan cannot tell the two apart.
    """
    out = {}
    for line in buf[1:]:
        if re.match(r"^\s*Options:\s*\S", line):  # one-line, comma-separated
            for flag in ANYFLAG.findall(line):
                out.setdefault(flag, line.strip())
            continue
        token = TOKEN.match(LABEL.sub("", line))
        if not token:
            continue
        for flag in ANYFLAG.findall(token.group(1)):
            out.setdefault(flag, line.strip())
    return out


def command_blocks(lines: list) -> dict:
    """Every fenced block whose first line is a `Usage: bioengine ...`.

    The fence rules follow CommonMark where it matters here: an opener may be
    indented up to three spaces, and a closer must carry nothing after its
    marker, or a block's own example fence closes it early.
    """
    blocks, fence, buf, start = {}, None, [], 0
    for number, line in enumerate(lines, 1):
        match = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if match:
            marker, after = match.group(1), match.group(2)
            if fence is None:
                fence, buf, start = marker, [], number
            elif (
                marker[0] == fence[0]
                and len(marker) >= len(fence)
                and after.strip() == ""
            ):
                fence = None
                if buf and buf[0].startswith("Usage: bioengine "):
                    name = buf[0][len("Usage: bioengine ") :].split(" [")[0].strip()
                    blocks[name] = (start, list(buf))
            continue
        if fence is not None:
            buf.append(line)
    return blocks


def compare(decl: dict, text: str) -> list:
    """Findings, one per disagreement, each naming the command and the line."""
    lines = text.split("\n")

    # The conventions the page declares ABOUT ITSELF. A convention the page
    # does not state is not granted, which is why these are read and not
    # hard-coded: that is the difference between checking the page against the
    # CLI and checking it against this script's opinion of how to write it.
    conv_arguments = bool(
        re.search(
            r"it adds an \*\*`Arguments:`\*\* section, which click does not print",
            text,
        )
    )
    conv_brackets = bool(
        re.search(r"it wraps an optional positional in brackets", text)
    )

    # The shared-options sentence names WHICH commands it covers, and the scope
    # is read from the sentence rather than assumed: an earlier version applied
    # the exemption to every block, including one the sentence never mentioned,
    # and deleting a genuinely-documented flag there passed.
    shared, shared_scope = set(), ()
    match = re.search(
        r"\*\*Every ((?:`[a-z]+`(?: and )?)+) command[^*]*?also takes "
        r"((?:`--?[-\w]+[^`]*`[^*]*)+)\*\*",
        text,
    )
    if match:
        shared_scope = tuple(g + " " for g in re.findall(r"`([a-z]+)`", match.group(1)))
        shared = set(re.findall(r"`(--?[-\w]+)", match.group(2)))

    blocks = command_blocks(lines)
    if not blocks:
        refuse(
            "the page yielded no `Usage: bioengine ...` command blocks. Either "
            "the page moved, or its block format changed and this parser no "
            "longer sees it. Both are reasons to refuse rather than report a "
            "clean page"
        )

    print(
        f"page conventions declared: Arguments-section={conv_arguments}  brackets={conv_brackets}"
    )
    print(
        f"  shared options {sorted(shared) or 'NONE'} scoped to {list(shared_scope) or 'NOTHING'}"
    )
    print(f"blocks found: {len(blocks)}\n")

    findings = []
    for cmd, (start, buf) in sorted(blocks.items()):
        declared = decl.get(cmd)
        if declared is None:
            findings.append((cmd, start, "names a command this CLI does not have"))
            continue

        options, seen = set(declared["options"]), page_flags(buf)
        in_scope = shared if cmd.startswith(shared_scope) else set()
        for flag in sorted(set(seen) - options):
            findings.append(
                (cmd, start, f"documents `{flag}`, which the CLI does not declare")
            )
        for flag in sorted(options - set(seen) - in_scope):
            findings.append((cmd, start, f"omits `{flag}`, which the CLI declares"))

        # ARGUMENT NAMES, from the page's two sources, compared SEPARATELY --
        # a removal in either hides behind the other when they are unioned.
        # They are held to different claims because they make different ones:
        # the `Usage:` line reproduces click's metavars and so carries
        # optionality, while the `Arguments:` section is a glossary the page
        # adds and lists bare names. Optionality is therefore pinned on the
        # Usage line only, and that is deliberate rather than an oversight.
        want = set(declared["arguments"])
        optional = set(declared["optional"])
        variants = {}
        if conv_brackets:
            for arg in declared["arguments"]:
                if arg in optional and "[" not in arg:
                    # The page may wrap the whole metavar or just the name;
                    # both say the same thing, and neither is accepted for an
                    # argument click reports as required.
                    variants[f"[{arg}]"] = arg
                    variants[re.sub(r"^(\w+)", r"[\1]", arg)] = arg

        usage = re.sub(r"^Usage: bioengine \S+(?: \S+)?\s*", "", buf[0])
        usage_got = {
            variants.get(token, token)
            for token in usage.split()
            if token != "[OPTIONS]"
        }
        if usage_got != want:
            findings.append(
                (
                    cmd,
                    start,
                    "the `Usage:` line's arguments disagree with the CLI: page "
                    f"{sorted(usage_got) or 'none'}, CLI {sorted(want) or 'none'}",
                )
            )

        args_got, in_args = set(), False
        for line in buf[1:]:
            if re.match(r"^\s*Arguments:", line):
                in_args = True
                continue
            if re.match(r"^\s*[A-Za-z][\w ]*:", line) or line.strip() == "":
                in_args = False
                continue
            if not in_args:
                continue
            token = re.match(r"^\s*(\[?[A-Z][A-Z_]{1,}(?:\.\.\.)?\]?)(?:\s|$)", line)
            if token:
                args_got.add(token.group(1))

        def bare(token: str) -> str:
            return token.replace("[", "").replace("]", "")

        has_section = any(re.match(r"^\s*Arguments:", line) for line in buf)
        if has_section and {bare(a) for a in args_got} != {bare(a) for a in want}:
            findings.append(
                (
                    cmd,
                    start,
                    "the `Arguments:` section disagrees with the CLI: page "
                    f"{sorted(bare(a) for a in args_got) or 'none'}, "
                    f"CLI {sorted(bare(a) for a in want) or 'none'}",
                )
            )
        if has_section and not conv_arguments:
            findings.append(
                (
                    cmd,
                    start,
                    "uses an `Arguments:` section, which click never prints, "
                    "without the page declaring that convention",
                )
            )
    return findings


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--page",
        default=PUBLISHED_PAGE,
        help="URL or local path of the reference page (default: the published one)",
    )
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args(argv)

    try:
        import bioengine
        from bioengine.cli.cli import main as cli
    except Exception as err:  # noqa: BLE001 - any import failure means no check
        refuse(
            f"cannot import the bioengine CLI ({err}). Install it first:\n"
            '  pip install -e ".[cli]"'
        )

    print(
        f"CLI measured: bioengine {bioengine.__version__} "
        f"from {os.path.dirname(bioengine.__file__)}"
    )
    print(f"page: {args.page}")

    text = fetch(args.page, args.timeout, args.attempts)
    findings = compare(declared_flags(cli), text)

    if not findings:
        print(
            f"OK: the published page agrees with CLI {bioengine.__version__}, "
            "under the conventions the page declares."
        )
        return AGREES

    print(f"FAIL: {len(findings)} finding(s)\n")
    for cmd, line, what in findings:
        print(f"  {cmd}  (page line {line})\n      {what}")
    print(
        "\nThe published page is stale with respect to this CLI. It lives in "
        "the website repository; update it there."
    )
    return DISAGREES


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
