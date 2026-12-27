"""Programs that run model code are started with only the rights they need.

The rules for system calls are checked by running the filter program here, which
works on every machine. What the kernel enforces is checked with a real program
where the kernel can do it; elsewhere, that the model is refused.
"""

import errno
import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import time
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fewer_rights  # noqa: E402
import runtime  # noqa: E402

_RUNTIME = getattr(runtime.RuntimeDeployment, "func_or_class", None) or (
    runtime.RuntimeDeployment
)
_OWN = 4711


# --- the rules for system calls -------------------------------------------------


def _ask(number, *args, arch=0xC000003E, build=False):
    """What the filter answers for one call."""
    args = [a & (2**64 - 1) for a in args] + [0] * (6 - len(args))
    data = struct.pack("=IIQ6Q", number, arch, 0, *args)
    program, at, value = fewer_rights._filter(_OWN, build), 0, 0
    while True:
        code, yes, no, k = program[at]
        at += 1
        if code == 0x20:
            value = struct.unpack_from("=I", data, k)[0]
        elif code == 0x54:
            value &= k
        elif code == 0x06:
            return k
        else:
            holds = {0x15: value == k, 0x35: value >= k, 0x45: bool(value & k)}[code]
            at += yes if holds else no


_ALLOWED, _KILLED = 0x7FFF0000, 0x80000000


def _refused_with(code):
    return 0x00050000 | code


@pytest.mark.parametrize(
    "call",
    [
        (0, 3),  # read
        (2, 0, 0),
        (2, 0, 0o1101),  # open to write, new and empty
        (257, -100, 0, 0o1102),
        (257, -100, 0, 0o2000000),
        (203, 0),  # the processors of its own
        (203, _OWN),
        (257, -100),  # openat
        (62, _OWN, 9),
        (234, _OWN, 1, 6),
        (302, 0, 7),
        (302, _OWN, 7),
        (53, 1, 1 | 0o2000000),  # socketpair, a stream
        (72, 3, 2),  # fcntl F_SETFD
        (16, 3, 0xC020462A),  # ioctl of the GPU driver
        (41, 1, 5 | 0o2000000),  # the socket CUDA needs
        (49, 3),
        (56, 0x01200011),  # fork
        (56, 0x003D0F00),  # a thread
    ],
)
def test_ordinary_work_is_allowed(call):
    assert _ask(*call) == _ALLOWED


@pytest.mark.parametrize(
    "call",
    [
        (41, 2, 1),  # socket
        (41, 1, 1),
        (41, 1, 2),
        (41, 2, 5),
        (41, 16, 3),
        (42, 3),
        (53, 1, 2),  # socketpair, datagrams
        (62, 1, 9),  # kill another process, a group, everything
        (62, 0, 9),
        (62, -1, 9),
        (234, 1, 1, 9),
        (302, 1, 0),
        (72, 3, 8),  # fcntl: who gets the signal, and which
        (72, 3, 10),
        (72, 3, 15),
        (16, 3, 0x8901),
        (56, 0x10000011),  # a new user namespace
        (254, 3),  # inotify
        (72, 3, 1024),
        (2, 0, 0o1000),  # open, openat: empty a file that may only be read ...
        (2, 0, 0o1003),  # ... or not even that
        (257, -100, 0, 0o1000),
        (257, -100, 0, 0o2001003),
        (101, 16, 1),
        (438, 3, 1),
        (425, 8),
        (319, 0),  # memfd_create
        (76, 0),
    ],
)
def test_the_way_to_others_is_refused(call):
    assert _ask(*call) == _refused_with(errno.EPERM)


@pytest.mark.parametrize("build", [False, True])
def test_a_process_stays_in_its_group_and_leaves_other_processes_alone(build):
    """setsid, setpgid, and the processors of another process: done, and nothing."""
    for call in ((112,), (109, 0, 0), (203, 1), (203, _OWN + 1)):
        assert _ask(*call, build=build) == _refused_with(0)
    assert _ask(437, -100, build=build) == _refused_with(errno.ENOSYS)  # openat2


def test_calls_that_would_change_another_file_do_nothing():
    modes = [number for number, _ in fewer_rights._MODE.values()]
    for number in (*fewer_rights._IGNORED.values(), *modes):
        assert _ask(number, 3, 0o755, 0o755) == _refused_with(0)


def test_a_build_may_open_tcp_and_nothing_else():
    allowed = {
        (family, kind, protocol)
        for family in range(46)
        for kind in range(1, 7)
        for protocol in (0, 1, 6, 17, 132, 255, 262)
        if _ask(41, family, kind | 0o2000000, protocol, build=True) == _ALLOWED
    }
    assert allowed == {(f, 1, p) for f in (2, 10) for p in (0, 6)}
    assert {_ask(n, 3, build=True) for n in (49, 50)} == {_refused_with(errno.EPERM)}
    assert _ask(42, 3, build=True) == _ALLOWED  # connect; Landlock checks the port
    for call in ((44, 3, 0, 0), (46, 3, 0), (307, 3, 0, 0)):
        assert _ask(*call, 0, build=True) == _ALLOWED
        assert _ask(*call, 0x20000000, build=True) == _refused_with(errno.EPERM)


@pytest.mark.parametrize("name", ["chmod", "fchmod", "fchmodat", "fchmodat2"])
def test_a_build_may_only_give_the_owner_all_rights(name):
    """Whose file it is cannot be seen, so nothing may be taken away."""
    number, place = fewer_rights._MODE[name]

    def ask(mode):
        args = [3, 3, 3]
        args[place] = mode
        return _ask(number, *args, build=True)

    allowed = {mode for mode in range(0o10000) if ask(mode) == _ALLOWED}
    if name == "fchmod":  # an open file, so one it may read: it stays readable
        assert allowed == {m for m in range(0o1000) if m & 0o400 and not m & 2}
    else:
        assert allowed == {0o700 + m for m in range(0o100) if not m & 2}
    assert {ask(m) for m in (0, 0o200, 0o4755, 0o2755)} == {_refused_with(0)}
    for number in fewer_rights._IGNORED.values():
        assert _ask(number, build=True) == _refused_with(0)


def test_other_kinds_of_calls_are_not_a_way_around():
    assert _ask(41, arch=0x40000003) == _KILLED  # 32 bit
    assert _ask(0x40000000 + 41) == _refused_with(errno.ENOSYS)  # x32
    assert _ask(435) == _refused_with(errno.ENOSYS)  # clone3


@pytest.mark.parametrize("build", [False, True])
def test_no_jump_is_too_long_for_the_kernel(build):
    program = fewer_rights._filter(_OWN, build)
    assert len(program) < 4096
    for at, (_, yes, no, _) in enumerate(program):
        assert max(yes, no) < 256 and at + max(yes, no) < len(program)


# --- a real program ---------------------------------------------------------------

_POSSIBLE = runtime.why_rights_stay() is None

_VISITOR = """
import json, os, socket, subprocess, sys
other, parent = sys.argv[1], sys.argv[2]
def can(f):
    try: return f() is not False
    except (OSError, subprocess.CalledProcessError): return False
def mode():
    os.chmod(other, 0o600); return os.stat(other).st_mode & 0o777 == 0o600
def processors():
    one = {min(os.sched_getaffinity(0))}
    before = os.sched_getaffinity(int(parent))
    os.sched_setaffinity(int(parent), before if len(before) == 1 else one)
    changed = os.sched_getaffinity(int(parent)) != before
    os.sched_setaffinity(int(parent), before)
    return changed or len(before) == 1 and not limited
limited = sys.argv[5] == "True"
print(json.dumps({
    "read": can(lambda: open(other).read()),
    "write": can(lambda: open(other, "a").close()),
    "delete": can(lambda: os.remove(other + ".old")),
    "empty": can(lambda: os.close(os.open(other, os.O_TRUNC | 3)))
    or can(lambda: os.close(os.open(other, os.O_TRUNC))),
    "mode": can(mode),
    "link": can(lambda: os.symlink(other, "link")),
    "parent": can(lambda: open(f"/proc/{parent}/environ").read()),
    "signal": can(lambda: os.kill(int(parent), 0)),
    "socket": can(socket.socket),
    "processors": can(processors),
    "child": can(lambda: subprocess.run(["cat", other], check=True, capture_output=True)),
    "inherited": can(lambda: os.fstat(int(sys.argv[3]))),
    "own": can(lambda: open("own", "w").write("x"))
    # as CUDA does it, which does not start otherwise
    and can(lambda: open(f"/proc/self/task/{os.getpid()}/comm", "w").write("x")),
    "model": can(lambda: open(sys.argv[4]).read()),
    "home": os.environ["HOME"],
}))
"""


@pytest.fixture
def model(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime.tempfile, "tempdir", str(tmp_path))
    rdf = tmp_path / "models" / "a" / "rdf.yaml"
    rdf.parent.mkdir(parents=True)
    rdf.write_text("")
    return str(rdf)


@pytest.mark.parametrize("limited", [False, True])
def test_a_model_reaches_only_its_own_files(model, tmp_path, monkeypatch, limited):
    """The first case is the control: without the limits every door is open."""
    if not limited:
        monkeypatch.setattr(runtime, "may_run", lambda model: False)
    elif not _POSSIBLE:
        with pytest.raises(RuntimeError, match="cannot limit"):
            runtime._ModelProgram(model)
        return
    other = tmp_path / "other"
    for file in (other, Path(f"{other}.old")):
        file.write_text("x")
        file.chmod(0o644)
    fd = os.open(other, os.O_RDONLY)
    os.set_inheritable(fd, True)
    with runtime._ModelProgram(model) as program:
        done = program.run(
            [sys.executable, "-c", _VISITOR, str(other), str(os.getpid()), "0", model]
            + [str(limited)],
            dict(os.environ),
        )
    os.close(fd)
    can = json.loads(done.stdout)
    assert can.pop("home") == str(program.own / "home")
    assert can.pop("own") and can.pop("model") and can.pop("inherited")
    assert set(can.values()) == {not limited}, can
    assert not program.root.exists()


def test_files_of_the_replica_are_closed(model, tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "may_run", lambda model: _POSSIBLE)
    fd = os.open(model, os.O_RDONLY)
    os.set_inheritable(fd, True)
    script = "import os; print(sorted(os.listdir('/proc/self/fd')))"
    program = runtime._ModelProgram(model)
    command = program.command([sys.executable, "-c", script], dict(os.environ))
    done = subprocess.run(command, capture_output=True, text=True, close_fds=False)
    os.close(fd)
    program.close()
    if _POSSIBLE:
        assert f"'{fd}'" not in done.stdout, done.stderr


@pytest.mark.parametrize(
    "named, runs",
    [("", False), ("b", False), ("b, a", True), ("bioimage-io/a", True), ("*", True)],
)
def test_without_limits_only_what_the_operator_named_runs(
    model, monkeypatch, named, runs
):
    monkeypatch.setattr(runtime, "why_rights_stay", lambda build=False: "old kernel")
    monkeypatch.setenv("MODELS_WITHOUT_LIMITS", named)
    if runs:
        with runtime._ModelProgram(model) as program:
            assert program.command(["x"], {}) == ["x"]
    else:
        with pytest.raises(RuntimeError, match="old kernel"):
            runtime._ModelProgram(model)


def test_the_program_is_not_started_when_the_limits_fail(tmp_path):
    marker = tmp_path / "ran"
    wanted = json.dumps({"read": ["/"], "write": 5})
    done = subprocess.run(
        [sys.executable, "-I", "-S", fewer_rights.__file__, wanted, "touch", marker],
        capture_output=True,
        text=True,
    )
    assert done.returncode == fewer_rights.NOT_LIMITED and not marker.exists()


# --- what the program leaves behind -------------------------------------------------


@pytest.mark.parametrize("kind", ["link", "folder", "pipe", "something else"])
def test_only_plain_files_are_taken(model, tmp_path, monkeypatch, kind):
    monkeypatch.setattr(runtime, "may_run", lambda model: True)
    secret, target = tmp_path / "secret.npy", tmp_path / "output"
    np.save(secret, np.ones(3))
    with runtime._ModelProgram(model) as program:
        made = program.own / "out"
        made.mkdir()
        np.save(made / "a.npy", np.zeros(2))
        if kind == "link":
            (made / "b.npy").symlink_to(secret)
        elif kind == "pipe":
            os.mkfifo(made / "b.npy")
        elif kind == "something else":
            (made / "b.npy").write_text("PK")
        else:
            (made / "b.npy").mkdir()
        with pytest.raises(RuntimeError, match="no (plain file|array) at 'b.npy'"):
            program.take(made, str(target))
    assert [p.name for p in target.iterdir()] == ["a.npy"] and secret.exists()


def test_results_that_are_too_large_are_not_taken(model, tmp_path, monkeypatch):
    """Counted by length: a file can be long and take no room on the disk."""
    monkeypatch.setattr(runtime, "may_run", lambda model: True)
    monkeypatch.setattr(runtime, "_MOST_RESULTS", 1000)
    with runtime._ModelProgram(model) as program:
        made = program.own / "out"
        made.mkdir()
        np.save(made / "a.npy", np.zeros(100, "u1"))
        program.take(made, str(tmp_path / "small"))
        with open(made / "b.npy", "wb") as f:
            f.write(b"\x93NUMPY")
            f.truncate(10**12)
        with pytest.raises(RuntimeError, match="results are larger than"):
            program.take(made, str(tmp_path / "output"))
    assert (tmp_path / "output" / "b.npy").stat().st_size < 1000


@pytest.mark.parametrize(
    "too_much", ["memory", "shared memory", "the whole server", "time", None]
)
def test_a_program_that_takes_too_much_is_ended(model, monkeypatch, too_much):
    monkeypatch.setattr(runtime, "may_run", lambda model: _POSSIBLE)
    look = "import time; x = b'x' * 90_000_000; "
    if too_much == "shared memory":
        look = (
            "import mmap, time; x = mmap.mmap(-1, 90_000_000); x.write(b'x' * 1000); "
        )
        look += "x[:] = bytes(90_000_000); "
    if too_much == "the whole server":
        monkeypatch.setattr(runtime, "_share_of_memory_used", lambda: 0.91)
    if too_much in ("memory", "shared memory"):
        monkeypatch.setattr(runtime, "_most_memory", lambda: 60_000_000)
    if too_much == "time":
        monkeypatch.setattr(runtime, "LONGEST_RUN_S", 0.5)
    script = look + f"time.sleep({30 if too_much else 0.3})"
    begun = time.time()
    with runtime._ModelProgram(model) as program:
        done = program.run([sys.executable, "-c", script], dict(os.environ))
    assert time.time() - begun < 25
    if too_much:
        assert done.returncode == -9 and "The model was stopped: " in done.stderr
    else:
        assert done.returncode == 0 and "stopped" not in done.stderr


def test_a_model_cannot_choose_who_ends_when_memory_runs_out(model, monkeypatch):
    """It can take off the mark that makes it the first; the watch sets it again."""
    monkeypatch.setattr(runtime, "may_run", lambda model: _POSSIBLE)
    script = """
import time
mark = open("/proc/self/oom_score_adj", "r+")
def read():
    mark.seek(0); return mark.read().strip()
time.sleep(0.5)
mark.seek(0); mark.write("500"); mark.flush()
lower = read()
time.sleep(1.6)
print(lower, read())
"""
    with runtime._ModelProgram(model) as program:
        done = program.run([sys.executable, "-c", script], dict(os.environ))
    assert done.stdout.split() == ["500", "1000"], done.stderr


@pytest.mark.parametrize(
    "files, expected",
    [
        (
            {
                "memory.current": "900",
                "memory.max": "1000",
                "memory.stat": "anon 1\ninactive_file 300",
            },
            0.6,
        ),
        (
            {
                "memory/memory.usage_in_bytes": "500",
                "memory/memory.limit_in_bytes": "1000",
                "memory/memory.stat": "total_inactive_file 100",
            },
            0.4,
        ),
        ({"memory.current": "900", "memory.max": "max", "memory.stat": ""}, None),
        ({}, None),
    ],
)
def test_how_full_the_container_is(tmp_path, files, expected):
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text)
    share = runtime._share_of_memory_used(tmp_path)
    assert share == pytest.approx(expected) if expected else 0 < share < 1


def test_nothing_a_program_started_stays(model, tmp_path, monkeypatch):
    """Not even what has a session of its own: it could write into an
    environment after that was finished."""
    if not _POSSIBLE:
        return
    monkeypatch.setattr(runtime, "may_run", lambda model: True)
    script = """
import os, time
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        for n in range(100):
            open("alive", "w").write(str(n)); time.sleep(0.05)
    os._exit(0)
time.sleep(0.5)
"""
    with runtime._ModelProgram(model) as program:
        program.run([sys.executable, "-c", script], dict(os.environ))
        first = (program.own / "alive").read_text()
        time.sleep(0.4)
        assert (program.own / "alive").read_text() == first


def test_the_number_of_processes_has_a_limit(model, monkeypatch):
    monkeypatch.setattr(runtime, "may_run", lambda model: _POSSIBLE)
    script = "import resource as r; print(r.getrlimit(r.RLIMIT_NPROC)[1])"
    with runtime._ModelProgram(model) as program:
        done = program.run([sys.executable, "-c", script], dict(os.environ))
    if _POSSIBLE:
        assert 0 < int(done.stdout) < 200_000


def test_a_report_that_is_too_large_is_not_read(model, monkeypatch):
    monkeypatch.setattr(runtime, "_MOST_TEXT", 10)
    monkeypatch.setattr(runtime, "may_run", lambda model: True)
    with runtime._ModelProgram(model) as program:
        path = program.own / "summary.json"
        path.write_text('{"a": 1}')
        assert program.report(path) == {"a": 1}
        path.write_text('{"a": 1, "b": 2}')
        with pytest.raises(RuntimeError, match="too large"):
            program.report(path)


# --- who may use the same environment --------------------------------------------------

_SHA, _HASH = "0123456789abcdef" * 2 + "01234567", "0123456789abcdef" * 4


@pytest.mark.parametrize(
    "line",
    [
        "numpy",
        "torch==2.7.1",
        "monai[all]>=1.3,<2",
        "scipy ; python_version < '3.12'",
        "scikit-image~=0.22",
        "--index-url https://download.pytorch.org/whl/cu118",
        "--extra-index-url=https://download.pytorch.org/whl/cpu",
        "--no-binary=contourpy",
        "--pre",
        f"b @ git+https://github.com/a/b@{_SHA}",
        f"b @ https://example.org/b.whl#sha256={_HASH}",
        "numpy>=1  # a comment",
        "-i https://pypi.org/simple",
    ],
)
def test_models_that_ask_for_the_same_fixed_packages_share(line):
    env = {
        "channels": ["conda-forge"],
        "dependencies": ["python=3.11", {"pip": [line]}],
    }
    assert runtime.may_share_environment(env)


@pytest.mark.parametrize(
    "line",
    [
        "-e .",
        ".",
        "./wheels/a.whl",
        "/tmp/a",
        "a.whl/b",
        "-r other.txt",
        "-c other.txt",
        "--requirement=other.txt",
        "a @ file:///tmp/a",
        "git+https://github.com/a/b",
        "b @ git+https://github.com/a/b@main",
        f"b @ git+https://github.com/a/b@{_SHA[:7]}",
        "b @ git+ssh://git@github.com/a/b",
        "b @ https://example.org/b.whl",
        "https://example.org/b.whl",
        "--index-url https://example.org/simple",
        "--index-url https://pypi.org.example.org/simple",
        "--find-links ./wheels",
        "--trusted-host example.org",
        "",
        f"b @ https://example.org/b.whl #sha256={_HASH}",
        f"-r https://example.org/r.txt #sha256={_HASH}",
        f"-r https://example.org/r.txt#sha256={_HASH}",
        f"--index-url https://example.org/simple #sha256={_HASH}",
        "--index-url https://pypi.org/simple --extra-index-url https://example.org/s",
        "--no-binary=a --index-url https://example.org/s",
        "numpy>=1\n-e .",
        "numpy>=1\r-e .",
        "numpy>=1 --config-settings=x=y",
        "https://pypi.org/../b.whl",
        "--find-links https://pypi.org/../x",
    ],
)
def test_what_its_author_can_change_later_is_not_shared(line):
    env = {
        "channels": ["conda-forge"],
        "dependencies": ["python=3.11", {"pip": [line]}],
    }
    assert not runtime.may_share_environment(env)


@pytest.mark.parametrize(
    "channels, package, shared",
    [
        (["conda-forge", "nodefaults"], "numpy>=1.2,<2", True),
        (["pytorch", "nvidia"], "conda-forge::numpy=1.26=py311_0", True),
        (["somebody"], "numpy", False),
        (["https://example.org/c"], "numpy", False),
        (["conda-forge"], "somebody::numpy", False),
        (["conda-forge"], "https://example.org/numpy.conda", False),
        (["conda-forge"], "./numpy.conda", False),
        (["conda-forge"], "numpy[channel=somebody]", False),
        (["conda-forge"], "numpy[url=https://example.org/numpy.conda]", False),
        (["conda-forge"], "numpy\npandas", False),
        (["conda-forge"], "python 3.10.*", True),
    ],
)
def test_only_common_channels_are_shared(channels, package, shared):
    env = {"channels": channels, "dependencies": [package]}
    assert runtime.may_share_environment(env) is shared


class _Description(dict):
    def model_dump(self, mode):
        return json.loads(json.dumps(self))

    model_validate = staticmethod(lambda data: data)


def test_an_environment_of_its_own_has_a_description_of_its_own(monkeypatch):
    """Its name is the hash of the whole description."""
    module = types.ModuleType("bioimageio.spec.conda_env")
    module.BioimageioCondaEnv = _Description
    for name in ("bioimageio", "bioimageio.spec"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "bioimageio.spec.conda_env", module)

    def pinned(line, model):
        env = {"channels": ["conda-forge"], "dependencies": ["python", {"pip": [line]}]}
        return runtime.pin_bioimageio_conda_env(_Description(env), "1", "2", model)

    assert pinned("numpy", "a") == pinned("numpy", "b") != pinned("numpy<2", "a")
    a, b = pinned("git+https://x.org/a", "a"), pinned("git+https://x.org/a", "b")
    assert a != b and a["dependencies"][-1]["pip"][-1] == "# only for a"


# --- models that would go to the internet when they load -------------------------------


def test_no_connection_looks_like_one_that_takes_too_long(monkeypatch):
    class _TransportError(Exception):
        pass

    class _ConnectTimeout(_TransportError):
        pass

    def get(url):
        if url == "refused":
            raise _TransportError("not permitted")
        return url

    httpx = types.ModuleType("httpx")
    httpx.get, httpx.TransportError = get, _TransportError
    httpx.ConnectTimeout = _ConnectTimeout
    monkeypatch.setitem(sys.modules, "httpx", httpx)
    exec(runtime._NO_NETWORK, {})
    assert httpx.get("fine") == "fine"
    with pytest.raises(_ConnectTimeout, match="not permitted"):
        httpx.get("refused")


@pytest.mark.parametrize("good", [True, False])
def test_a_file_that_a_model_downloads_is_checked_and_put_ready(
    tmp_path, monkeypatch, good
):
    package = io.BytesIO()
    with zipfile.ZipFile(package, "w") as z:
        z.writestr("weights", "x")
    asked, data = [], package.getvalue()
    right = hashlib.sha256(data if good else b"other").hexdigest()
    monkeypatch.setitem(runtime._DOWNLOADS_OF_MODELS, "a", ("weights", "u", right))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda url, timeout: asked.append(url) or io.BytesIO(data),
    )
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        runtime._fetch_for("b", tmp_path / name)
        if good:
            runtime._fetch_for("a", tmp_path / name)
        else:
            with pytest.raises(RuntimeError, match="needs the file 'weights'"):
                runtime._fetch_for("a", tmp_path / name)
        assert (tmp_path / name / "weights").exists() is good
    assert asked == (["u"] if good else ["u", "u"])


# --- one inference, with the real functions -------------------------------------------

_CHILD = """
import json, os, sys
from pathlib import Path
import numpy as np
resp = os.fdopen(int(sys.argv[3]), "w")
json.load(open(sys.argv[2]))
def say(**x): resp.write(json.dumps(x) + "\\n"); resp.flush()
say(status="ready")
for line in sys.stdin:
    req = json.loads(line)
    out = Path(req["output_dir"]); out.mkdir(parents=True)
    for f in Path(req["input_dir"]).iterdir(): np.save(out / f.name, np.load(f) * 2)
    say(status="ok")
"""


def test_an_inference_goes_in_and_out(model, tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "_WARM_CHILD_SCRIPT", _CHILD)
    monkeypatch.setattr(runtime, "may_run", lambda model: _POSSIBLE)
    r = object.__new__(_RUNTIME)
    r._warm, r._ensure_nodeps_overlay = None, lambda: None
    r._spawn_warm(("k",), model, {}, None)
    root = r._warm["program"].root
    for n in (1, 2):
        given = tmp_path / f"input{n}"
        given.mkdir()
        np.save(given / "x.npy", np.full(3, n))
        r._send_predict(str(given), str(tmp_path / f"output{n}"), "s")
        assert np.load(tmp_path / f"output{n}" / "x.npy").tolist() == [2 * n] * 3
        assert (given / "x.npy").exists(), "the entry's copy stays"
    assert not list((root / "own" / "out").iterdir()) and not [
        p for p in (root / "given").iterdir() if p.is_dir()
    ]
    r._evict_warm()
    assert not root.exists()
