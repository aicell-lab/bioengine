#!/usr/bin/env python3
"""Hold the PUBLISHED CLI reference page to what this CLI actually declares.

The page documenting `bioengine`'s commands lives in another repository and is
served from a website. It has drifted from the CLI twice: once with flags that
no longer existed, once with argument lists the CLI never had. Both times the
page looked plausible and nothing noticed, because the only reader who could
tell is the CLI itself.

This check reads the page as published and compares it against what the code
declares, on all THREE surfaces the page documents:

  1. `Usage: bioengine ...` fenced blocks, against click, flag by flag and
     argument by argument. The page's stated conventions are read FROM the
     page, so a convention the page does not declare is not granted.
  2. the option TABLES for `bioengine worker start`, `stop` and `logs`, which
     the page writes as tables rather than blocks, against click.
  3. the option tables for `python -m bioengine.worker`, against that module's
     own argparse parser.

It then asserts COVERAGE both ways: every command this CLI declares must be
documented somewhere on the page, and every command the page announces in a
heading must have been compared by one of the three. Knowing what the parser
found cannot tell you what it missed, and "a command the page documents and
this check cannot read" is an unchecked page, not a clean one -- so that
refuses rather than passes.

WHY THIS LIVES IN THIS REPOSITORY. The comparison needs `bioengine`
importable, which is free here and is a new dependency anywhere else.

WHY IT IS NOT A UNIT TEST, and not a pull-request gate -- stated carefully,
because the obvious version of this claim is false. It needs the network, so it
is not a unit test. It introspects THIS checkout, so it compares the page
against `main`, and it is red in exactly the windows a push gate would be red:
between a flag change landing here and the page being updated there. Running
on a schedule does not avoid those reds. All it changes is that a red blocks no
merge here, and the fix belongs in the website repository either way.

Measured 2026-12-08 over all ten commits since 2026-09-01 that changed the set
of flags this CLI declares, the page caught up after 5 hours (twice), 18 hours,
120 hours, and -- for four flags reconciled in one later edit -- 406 to 476
hours. One flag that landed on 2026-12-07 is undocumented as this is written,
and a flag REMOVED from the CLI stayed on the page a further 19 days. Reds
lasting days are the normal shape of this signal.

EXIT CODES, and the middle one is the point:

    0   every surface agrees with the CLI
    1   a disagreement, with each one named
    2   NOTHING WAS CHECKED -- the CLI could not be imported, the page could
        not be retrieved or read, it yielded no command blocks, a surface the
        page announces could not be parsed, or the comparison itself crashed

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


# How many commands have been compared when a refusal happens. `refuse` reads it
# so the message can be true: a page can legitimately be refused over ONE
# unparseable surface after other commands were compared fine, and the flat
# "NO command block was checked" then contradicted the line above it, which read
# "commands compared: 1 of 13".
_COMPARED = 0


def refuse(message: str) -> "NoReturn":  # noqa: F821 - quoted for 3.9/3.10
    """Exit 2: nothing was checked, or not enough of it to judge the page."""
    tail = (
        "NO command block was checked."
        if not _COMPARED
        else f"{_COMPARED} command(s) were compared before this, but the surface "
        "named above could not be read, so this run does NOT clear the page."
    )
    sys.stderr.write(f"REFUSED: {message}\n{tail}\n")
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
        # `exists` is not `readable`. A directory and a non-UTF-8 file both pass
        # it and then raise, and an unhandled raise here used to exit 1 -- the
        # code that means "the page disagrees with the CLI". That is the exact
        # collapse this function exists to prevent, so the read refuses instead.
        try:
            with open(page, encoding="utf-8") as handle:
                return handle.read()
        except (OSError, UnicodeDecodeError) as err:
            refuse(f"cannot read local page {page} ({type(err).__name__}: {err})")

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
                # Every command has `--help`; `call` declares its own.
                flags = set(param.opts) | set(param.secondary_opts)
                options |= flags - {"-h", "--help"}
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

    Maps a command name to a LIST of occurrences, never to one. An earlier
    version keyed a dict by name, so a second block for the same command
    silently replaced the first — and a planted flag in the overwritten block
    was then never reported. Every occurrence is compared, and the duplication
    is itself reported, because a page documenting one command twice can
    disagree with itself in the half nobody reads.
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
                    blocks.setdefault(name, []).append((start, list(buf)))
            continue
        if fence is not None:
            buf.append(line)
    return blocks


HEADING = re.compile(r"^(#{2,4}) +(.*?)\s*$")


def announced_sections(lines: list) -> dict:
    """What the page ANNOUNCES it documents, and where each announcement ends.

    Returns `{command name: (heading line number, [section lines])}`. A heading
    may name more than one command (`` `bioengine worker stop` / `bioengine
    worker logs` ``), in which case every name maps to the same section.

    WHY THIS EXISTS. Knowing only what the parser FOUND cannot tell you what it
    MISSED, and the refusal that matters is "this page documents a command I did
    not compare". Measured on the previous version: deleting a single opening
    fence took a block out of the parser's view and the check printed OK with
    three commands silently unchecked. The headings are the page's own statement
    of its scope, so they are the thing to hold the parser against.
    """
    out = {}
    for number, _level, title, body in heading_sections(lines):
        for name in re.findall(r"`bioengine ([a-z][a-z ]*?)`", title):
            out[" ".join(name.split())] = (number, body)
    return out


def heading_sections(lines: list) -> list:
    """`(line number, level, title, body)` for every ATX heading, body = its span.

    A section runs to the next heading at the same or a higher level, so a `##`
    section contains its `###` children. Written once and shared, because the
    two surfaces below both need it and a second copy of a parser is the defect
    class this whole check exists to catch.
    """
    heads = []
    for number, line in enumerate(lines, 1):
        match = HEADING.match(line)
        if match:
            heads.append((number, len(match.group(1)), match.group(2)))

    out = []
    for index, (number, level, title) in enumerate(heads):
        end = len(lines)
        for later_number, later_level, _ in heads[index + 1 :]:
            if later_level <= level:
                end = later_number - 1
                break
        out.append((number, level, title, lines[number - 1 : end]))
    return out


WORKER_PROCESS = "python -m bioengine.worker"


def _compare_worker_process_surface(lines: list) -> list:
    """Findings for the `python -m bioengine.worker` flag tables.

    This is the THIRD documented surface and the previous version compared none
    of it. It is not a click command, so it never appears as a `Usage:` block:
    the page documents it as option tables grouped into `### … options`
    sections, and the flags come from the worker's own argparse parser.

    Measured 2026-12-08, which is why this exists: the parser declares 48 flags
    and the page documents 47. `--enable-gpu-churn-brake` has been user-facing
    since the commit that added it and the page has never mentioned it — and the
    old check printed OK, because it could not see this surface at all.

    The launcher-only table is EXCLUDED, and the page is what excludes it: its
    heading says the flags belong to the SLURM launcher script rather than to
    this module, so comparing them against argparse would be comparing the page
    against the wrong program. Renaming that heading makes them compared and
    turns the run red, which is the loud failure and the one to prefer.
    """
    sections = heading_sections(lines)
    top = [s for s in sections if WORKER_PROCESS in s[2]]
    if not top:
        if WORKER_PROCESS in "\n".join(lines):
            refuse(
                f"the page mentions `{WORKER_PROCESS}` but has no heading for "
                "it, so its flag tables could not be located. The page was "
                "restructured and this parser no longer sees that surface"
            )
        return [
            (
                WORKER_PROCESS,
                0,
                "the page documents no section for the worker process's own "
                "flags, which it declares and users pass",
            )
        ]

    number, level, _title, body = top[0]
    declared = worker_process_flags()

    page, where, excluded = {}, {}, []
    for sub_number, sub_level, sub_title, sub_body in heading_sections(body):
        if sub_level <= level:
            continue
        if "Launcher-only" in sub_title:
            excluded.append(sub_title)
            continue
        table = option_table_flags(sub_body)
        for flag, row in table.items():
            page.setdefault(flag, row)
            where.setdefault(flag, number + sub_number - 1)

    print(
        f"worker-process flags: page {len(page)}, declared {len(declared)}"
        + (f"; excluded by the page's own heading: {excluded}" if excluded else "")
    )
    if not page:
        refuse(
            f"the `{WORKER_PROCESS}` section yielded no option table rows. Its "
            "table format changed and this parser no longer reads it, which is "
            "a reason to refuse rather than report a clean page"
        )

    findings = []
    for flag in sorted(set(page) - set(declared)):
        findings.append(
            (
                WORKER_PROCESS,
                where.get(flag, number),
                f"documents `{flag}`, which the worker does not declare",
            )
        )
    for flag in sorted(set(declared) - set(page)):
        findings.append(
            (
                WORKER_PROCESS,
                number,
                f"omits `{flag}`, which the worker declares",
            )
        )
    return findings


FLAG_ONLY = re.compile(r"^--?[a-zA-Z][-\w]*$")


def option_table_flags(section: list) -> dict:
    """Flags DECLARED by a Markdown option table, keyed to the row that did it.

    Only the first cell of each row is read: the other cells are prose about
    defaults and behaviour and mention flags freely, so reading them would
    invent declarations the page never made.

    Within that cell this reads the DECLARATION rather than scanning for
    flag-shaped text, because two measured cases make a scan wrong in both
    directions:

      `--mode {single-machine,slurm,external-cluster}`
          an unanchored scan reports `-machine` and `-cluster`, which are
          substrings of the choice values and not flags at all;
      `--gpu-slurm-flag '--gres=gpu:{n}'`
          the cell carries a DEFAULT VALUE that is itself a flag of another
          program, and a scan reports `--gres` as declared here.

    A left word boundary fixes the first and not the second. So: take the first
    backticked span, split it on the separators the page uses between aliases
    (`,` and `/`), and keep each piece's leading token when that token is
    nothing but a flag. `-d, --detach` and `--census / --no-census` both yield
    their pair; a choice list or a quoted default yields nothing. A trailing
    `=METAVAR` is dropped, because a flag the page says to join with `=` is
    written `--further-slurm-args=STR` and is the same flag. The quoted default
    above survives that: its token still carries the opening quote, so it is not
    a flag by this definition and never reaches the `=`.

    Rows are split on UNESCAPED pipes only. A plain `split("|")` cuts
    `` `--runtime [auto\|docker\|podman]` `` in half at the first escaped pipe,
    leaving an unterminated backtick span and no flags at all — measured: both
    worker tables then reported `--runtime` as omitted when the page documents
    it.
    """
    out = {}
    for line in section:
        if not line.lstrip().startswith("|"):
            continue
        cells = re.split(r"(?<!\\)\|", line)
        if len(cells) < 3:
            continue
        if set(cells[1].strip()) <= {"-", ":", " "}:  # the header's rule row
            continue
        span = re.search(r"`([^`]+)`", cells[1])
        if not span:
            continue
        for piece in re.split(r"[,/]", span.group(1)):
            token = piece.strip().split(" ")[0].split("=")[0].strip()
            if FLAG_ONLY.match(token):
                out.setdefault(token, line.strip())
    return out


def worker_process_flags() -> dict:
    """Every flag `python -m bioengine.worker` declares, from argparse.

    Read from the parser object rather than from `--help` text or a regex over
    the source: `--help` wraps long names across lines, and a source scan both
    misses pairs written as `"--gpus/--no-gpus"`-style declarations and invents
    flags from the `--rm`/`--nv`/`--bind` arguments this module builds for
    docker and apptainer, which are not BioEngine flags at all.

    Imported the ordinary way when the `worker` extra is installed. With only
    the `cli` extra, `bioengine.worker.__init__` pulls in ray, which is not
    there — so the module is then loaded BY PATH with that package stubbed,
    which reaches `create_parser` without importing ray.

    FAILS CLOSED. If neither route yields a parser, this refuses: the surface is
    either compared or the run says nothing was checked. It is never skipped
    quietly, which is what let a flag live undocumented for as long as it did.
    """
    try:
        from bioengine.worker.__main__ import create_parser
    except Exception:  # noqa: BLE001 - fall back to the stubbed path load
        import importlib.util
        import types

        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(here, "bioengine", "worker", "__main__.py")
        if not os.path.exists(path):
            try:
                import bioengine as _pkg

                path = os.path.join(
                    os.path.dirname(_pkg.__file__), "worker", "__main__.py"
                )
            except Exception:  # noqa: BLE001
                refuse("cannot locate bioengine/worker/__main__.py")
        if not os.path.exists(path):
            refuse(f"cannot locate the worker entry point (looked at {path})")

        package = sys.modules.setdefault("bioengine", types.ModuleType("bioengine"))
        if not hasattr(package, "__path__"):
            package.__path__ = []
        worker = types.ModuleType("bioengine.worker")
        worker.__path__ = []
        # `__main__.py` imports this name at module level; the parser never uses
        # it, so a placeholder is enough to reach `create_parser` without ray.
        worker.BioEngineWorker = type("BioEngineWorker", (), {})
        saved = sys.modules.get("bioengine.worker")
        sys.modules["bioengine.worker"] = worker
        try:
            spec = importlib.util.spec_from_file_location(
                "bioengine.worker.__main__", path
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            create_parser = module.create_parser
        except Exception as err:  # noqa: BLE001
            refuse(
                "cannot read the worker process's own flags "
                f"({type(err).__name__}: {err}). That surface is documented on "
                "the page, so a run that cannot read it has not checked the page"
            )
        finally:
            if saved is not None:
                sys.modules["bioengine.worker"] = saved

    parser = create_parser()
    out = {}
    for action in parser._actions:
        for flag in action.option_strings:
            if flag in ("-h", "--help"):
                continue
            out[flag] = getattr(action, "help", "") or ""
    if not out:
        refuse("the worker argument parser declared no flags, which cannot be right")
    return out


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
    announced = announced_sections(lines)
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
    # The ghost count is printed, not just counted, because the previous banner
    # reported only `announced ∩ CLI` and so could not show what it dropped.
    ghosts = sorted(set(announced) - set(decl) - {c.split(" ")[0] for c in decl})
    print(
        f"blocks found: {sum(len(v) for v in blocks.values())} "
        f"for {len(blocks)} command(s); page announces "
        f"{len(set(announced) & set(decl))} command(s) this CLI has"
        + (f"; headings naming NO such command: {ghosts}" if ghosts else "")
        + "\n"
    )

    findings = []
    compared = set()
    for cmd, occurrences in sorted(blocks.items()):
        if len(occurrences) > 1:
            findings.append(
                (
                    cmd,
                    occurrences[1][0],
                    f"is documented by {len(occurrences)} separate `Usage:` "
                    "blocks. Each is compared below, but one command described "
                    "twice can disagree with itself in the copy nobody reads",
                )
            )
        for start, buf in occurrences:
            findings += _compare_usage_block(
                cmd,
                start,
                buf,
                decl,
                conv_arguments,
                conv_brackets,
                shared,
                shared_scope,
            )
            if cmd in decl:
                compared.add(cmd)

    # GHOST HEADINGS — a heading naming a command this CLI does NOT have.
    #
    # Everything below this point only ever looked at `announced ∩ decl`, so a
    # heading for a command that does not exist was dropped silently and the
    # banner's count could not show the drop either. Measured on the otherwise
    # clean page: a `### `bioengine worker restart`` section with a `--grace`
    # table gave rc=0, and so did widening the shared `stop` / `logs` heading to
    # include a `worker status` that is not a command — while the SAME ghost
    # written as a `Usage:` block was caught and named. Which Markdown shape the
    # page happened to use decided whether a removed command was reported, and
    # the three `worker` commands are exactly the ones written as tables.
    #
    # A GROUP heading is not a ghost: `## `bioengine apps` — deploy and manage
    # applications` announces the group, not a command, and `worker`, `apps` and
    # `cluster` all legitimately appear that way. So a name is accepted when it
    # is a command OR a prefix of one; anything else is reported with its own
    # heading line, which is what makes the finding actionable.
    groups_of = {c.split(" ")[0] for c in decl}
    for name in sorted(set(announced) - set(decl)):
        if name in groups_of:
            continue
        findings.append(
            (
                name,
                announced[name][0],
                "is announced by a heading, but this CLI has no such command "
                "and it is not a command group either. Either the page "
                "documents a command that was removed, or the heading is "
                "misspelled — a page naming a command that does not exist is "
                "drift whichever it is",
            )
        )

    # SURFACE 2 — commands the page announces but documents as an option TABLE
    # rather than a `Usage:` block. `bioengine worker start`, `stop` and `logs`
    # are written that way, and the previous version never compared any of them:
    # it compared 10 of the CLI's 13 commands, did not say which 3 it skipped,
    # and still printed OK. A planted row in the `worker start` table passed.
    #
    # A single heading may serve several commands (`stop` / `logs` share one
    # table), so commands are grouped BY SECTION and the group's declared
    # options are unioned. Holding each command to the shared table on its own
    # would report `logs`-only flags as undeclared for `stop`.
    groups = {}
    for cmd in set(announced) & set(decl) - compared:
        number, section = announced[cmd]
        groups.setdefault(number, (section, []))[1].append(cmd)

    for number, (section, cmds) in sorted(groups.items()):
        table = option_table_flags(section)
        label = " / ".join(sorted(cmds))
        if not table:
            # A FINDING, not a refusal — and the distinction was measured rather
            # than assumed. Refusing here printed "NO command block was checked"
            # after ten blocks HAD been compared, which is simply false, and it
            # exited before the `Usage:` block naming an unknown command could be
            # reported. Renaming a block's command then produced exit 2 with no
            # mention of the bogus name, where the previous version produced exit
            # 1 and named it: a strictly worse answer.
            #
            # Exit 1 still fails the run, so the defect this guards against — a
            # partial parse reporting a CLEAN page — stays fixed either way. The
            # only outcome that would be wrong is 0, and "nothing was checked" is
            # reserved for when nothing actually was: see the `compared` check
            # below.
            findings.append(
                (
                    label,
                    number,
                    "is announced by the page, but this check found neither a "
                    "`Usage:` block nor an option table in that section, so this "
                    "command was NOT compared. Either the page's format changed "
                    "under the parser, or it documents the command somewhere this "
                    "check cannot see",
                )
            )
            continue
        options = set()
        for cmd in cmds:
            options |= set(decl[cmd]["options"])
            compared.add(cmd)
        shared_note = f" (table shared by {label}, compared against the union)"
        for flag in sorted(set(table) - options):
            findings.append(
                (
                    label,
                    number,
                    f"its option table documents `{flag}`, which the CLI does "
                    f"not declare{shared_note if len(cmds) > 1 else ''}",
                )
            )
        for flag in sorted(options - set(table)):
            findings.append(
                (
                    label,
                    number,
                    f"its option table omits `{flag}`, which the CLI declares"
                    f"{shared_note if len(cmds) > 1 else ''}",
                )
            )

    # COVERAGE — every command this CLI has must be documented somewhere, and
    # every command the page announces must have been compared by one of the
    # surfaces above. Neither statement was made before, which is why a flag
    # could be added to the CLI and the page stay green.
    if not compared:
        # The one place "nothing was checked" is literally true. Reaching here
        # means the page yielded blocks but not one of them matched a command this
        # CLI has, which is what a wholesale format change or a moved page looks
        # like — as opposed to one command going unread, which is a finding above.
        refuse(
            "not one command on this page could be compared against this CLI. "
            f"The CLI declares {sorted(decl)} and none of them was matched, so "
            "the page moved or its format changed wholesale"
        )

    uncompared = sorted(set(decl) - compared)
    if uncompared:
        findings.append(
            (
                "coverage",
                0,
                f"the CLI declares {sorted(decl)} but this page documents no "
                f"section for {uncompared}. A command absent from the page is "
                "drift the page cannot show you",
            )
        )
    print(f"commands compared: {len(compared)} of {len(decl)} the CLI declares")

    # Published so a refusal from the surface below can say what HAD been
    # compared. Without it the worker-process refusal printed "NO command block
    # was checked" directly under "commands compared: 1 of 13" -- the exit code
    # was right and the sentence was false, which is the same confusion this
    # check exists to remove, pointed the other way.
    global _COMPARED
    _COMPARED = len(compared)
    return findings + _compare_worker_process_surface(lines)


def _compare_usage_block(
    cmd, start, buf, decl, conv_arguments, conv_brackets, shared, shared_scope
) -> list:
    """Findings for one `Usage:` block, against what click declares for it."""
    findings = []
    declared = decl.get(cmd)
    if declared is None:
        return [(cmd, start, "names a command this CLI does not have")]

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
        variants.get(token, token) for token in usage.split() if token != "[OPTIONS]"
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
    # Any unexpected failure inside the comparison is "nothing was checked",
    # never "the page disagrees". Without this the two outcomes share exit 1 and
    # a crash in the parser reads as a stale page -- someone would go and edit a
    # page that was fine. `SystemExit` is re-raised so `refuse`'s own exit 2
    # still travels.
    try:
        findings = compare(declared_flags(cli), text)
    except SystemExit:
        raise
    except Exception as err:  # noqa: BLE001 - a crash here checked nothing
        import traceback

        traceback.print_exc()
        refuse(
            f"the comparison itself failed ({type(err).__name__}: {err}). The "
            "page may be fine; this run did not establish either way"
        )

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
