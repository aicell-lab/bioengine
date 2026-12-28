"""Start a program that runs model code with only the rights it needs.

    python -I -S fewer_rights.py '<json: read, write, keep_fds, env, build>' program arg ...

Uses only the standard library and needs no privilege. The limits hold for the
program and everything it starts, and cannot be taken back:

* files (Landlock): read ``read``, change only ``write``;
* system calls (seccomp): no sockets, no access to other processes.

With ``"build": true`` the program installs packages: it may also open TCP
connections, but only to the ports 443 and 53 (names, see ``limited_build``),
make links and make files executable.

Model code runs as the same user as the replica, so ordinary file permissions
do not separate the two.
"""

import ctypes
import errno
import json
import os
import platform
import resource
import struct
import sys

_LARGEST_FILE = 16 * 1024**3
_MORE_PROCESSES = 8192
_MOST_OPEN_FILES = 65536

#: Exit code when the limits could not be set. The program was not started.
NOT_LIMITED = 97

# --- Landlock ------------------------------------------------------------------

_EXECUTE, _WRITE, _READ, _LIST = 1 << 0, 1 << 1, 1 << 2, 1 << 3
_REMOVE_DIR, _REMOVE_FILE, _MAKE_DIR, _MAKE_FILE = 1 << 4, 1 << 5, 1 << 7, 1 << 8
_MAKE_LINK, _MOVE, _TRUNCATE, _DEVICE_IOCTL = 1 << 12, 1 << 13, 1 << 14, 1 << 15
_ON_FILES = _EXECUTE | _WRITE | _READ | _TRUNCATE | _DEVICE_IOCTL
_READING = _EXECUTE | _READ | _LIST
# Not in here, so refused everywhere: making symbolic links, pipes, sockets and
# device files. The replica reads what the program leaves behind.
_CHANGING = (
    _READING | _WRITE | _REMOVE_DIR | _REMOVE_FILE | _MAKE_DIR | _MAKE_FILE
) | (_MOVE | _TRUNCATE)

# O_PATH. conda's Python does not know the name.
_ONLY_THE_PATH = 0o10000000
_CREATE_RULESET, _ADD_RULE, _RESTRICT_SELF = 444, 445, 446

_libc = ctypes.CDLL(None, use_errno=True)


def _call(name, *args):
    result = getattr(_libc, name)(*args)
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, f"{name}: {os.strerror(code)}")
    return result


def landlock_version():
    """0 where the kernel does not have it."""
    return max(0, _libc.syscall(_CREATE_RULESET, None, ctypes.c_size_t(0), 1))


def _limit_files(read, write, devices, build=False):
    version = landlock_version()
    if version < 1:
        raise OSError(errno.ENOSYS, "this kernel has no Landlock")
    if build and version < 4:
        raise OSError(errno.ENOSYS, "this kernel cannot limit connections to a port")
    # Everything the kernel can control is controlled, so what is not allowed
    # below is refused. Bits an older kernel does not know are left out.
    known = (1 << {1: 13, 2: 14, 3: 15, 4: 15}.get(version, 16)) - 1
    attributes = struct.pack("Q", known)
    if version >= 4:
        attributes += struct.pack("Q", 3)  # no TCP, neither bind nor connect
    if version >= 6:
        attributes += struct.pack("Q", 3)  # no abstract sockets or signals out
    rules = _call(
        "syscall", _CREATE_RULESET, attributes, ctypes.c_size_t(len(attributes)), 0
    )
    changing = _CHANGING | (_MAKE_LINK if build else 0)
    # CUDA names its threads through /proc/self and empties the file for that.
    # Without this right it does not start, from Landlock 3 on.
    device = _READ | _WRITE | _LIST | _TRUNCATE | _DEVICE_IOCTL
    for paths, rights in ((read, _READING), (write, changing), (devices, device)):
        for path in paths:
            try:
                fd = os.open(path, _ONLY_THE_PATH | os.O_CLOEXEC)
            except OSError:
                continue  # not on this machine
            allowed = rights & known
            if not os.path.isdir(f"/proc/self/fd/{fd}"):
                allowed &= _ON_FILES
            _call("syscall", _ADD_RULE, rules, 1, struct.pack("=Qi", allowed, fd), 0)
            os.close(fd)
    if build:
        for port in (443, 53):
            connect = struct.pack("QQ", 2, port)  # not bind
            _call("syscall", _ADD_RULE, rules, 2, connect, 0)
    _call("syscall", _RESTRICT_SELF, rules, 0)
    os.close(rules)


# --- seccomp -------------------------------------------------------------------

_LOAD, _EQUAL, _AT_LEAST, _ANY_BIT, _RETURN = 0x20, 0x15, 0x35, 0x45, 0x06
_AND = 0x54
_ALLOW, _KILL = 0x7FFF0000, 0x80000000
_NUMBER, _ARCH = 0, 4  # offsets in struct seccomp_data
_X86_64, _X32 = 0xC000003E, 0x40000000


def _refuse(code):
    return 0x00050000 | code


# x86_64 numbers. Refused with EPERM.
_REFUSED = {
    # other processes
    "ptrace": 101,
    "process_vm_readv": 310,
    "process_vm_writev": 311,
    "process_madvise": 440,
    "process_mrelease": 448,
    "pidfd_open": 434,
    "pidfd_getfd": 438,
    "pidfd_send_signal": 424,
    "kcmp": 312,
    "tkill": 200,
    "rt_sigqueueinfo": 129,
    "rt_tgsigqueueinfo": 297,
    "setpriority": 141,
    "sched_setparam": 142,
    "sched_setscheduler": 144,
    "sched_setattr": 314,
    "ioprio_set": 251,
    "syslog": 103,
    # the names of new files in a folder that may not be read
    "inotify_add_watch": 254,
    "migrate_pages": 256,
    "move_pages": 279,
    # memory and queues shared by name with other programs of the same user
    "shmget": 29,
    "shmat": 30,
    "shmctl": 31,
    "semget": 64,
    "semop": 65,
    "semctl": 66,
    "semtimedop": 220,
    "msgget": 68,
    "msgsnd": 69,
    "msgrcv": 70,
    "msgctl": 71,
    "mq_open": 240,
    # memory that is not counted as the program's own, see _Watch in runtime.py
    "memfd_create": 319,
    "memfd_secret": 447,
    "mq_unlink": 241,
    # ways around the other rules, or into the kernel
    "io_uring_setup": 425,
    "io_uring_enter": 426,
    "io_uring_register": 427,
    "truncate": 76,  # by path: Landlock covers it only from version 3
    "unshare": 272,
    "setns": 308,
    "mount": 165,
    "umount2": 166,
    "pivot_root": 155,
    "chroot": 161,
    "open_tree": 428,
    "move_mount": 429,
    "fsopen": 430,
    "fsconfig": 431,
    "fsmount": 432,
    "fspick": 433,
    "mount_setattr": 442,
    "add_key": 248,
    "request_key": 249,
    "keyctl": 250,
    "bpf": 321,
    "perf_event_open": 298,
    "userfaultfd": 323,
    "init_module": 175,
    "finit_module": 313,
    "delete_module": 176,
    "kexec_load": 246,
    "kexec_file_load": 320,
    "setxattr": 188,
    "lsetxattr": 189,
    "fsetxattr": 190,
    "removexattr": 197,
    "lremovexattr": 198,
    "fremovexattr": 199,
    "setxattrat": 463,
    "removexattrat": 466,
    "file_setattr": 469,
}

# Every process stays in the group it was started in, so that ending the group
# ends them all, also what a build leaves behind. Programs such as ninja stop if
# this is refused, so it does nothing and reports success.
_GROUPS = {"setpgid": 109, "setsid": 112}

# Landlock does not cover the mode, owner and dates of a file, so these would
# reach every file of the same user. They do nothing and report success: copying
# a file, for one, sets its mode at the end and would fail otherwise.
_MODE = {"chmod": (90, 1), "fchmod": (91, 1), "fchmodat": (268, 2)}
_MODE["fchmodat2"] = (452, 2)  # the number of the call, and which argument it is
_IGNORED = {
    "chown": 92,
    "fchown": 93,
    "lchown": 94,
    "fchownat": 260,
    "utime": 132,
    "utimes": 235,
    "futimesat": 261,
    "utimensat": 280,
}

_NEW_NAMESPACES = 0x7E020000


def _filter(own_pid, build=False):
    """The program as a list of ``(code, jump if true, jump if false, value)``."""
    refuse, allow = (_RETURN, 0, 0, _refuse(errno.EPERM)), (_RETURN, 0, 0, _ALLOW)

    def arg(n):
        return (_LOAD, 0, 0, 16 + 8 * n)  # the low half; little endian

    def only_when(number, body):
        return [(_EQUAL, 0, len(body), number), *body]

    def pid_is_own(n, *also):
        body = [arg(n)]
        for value in (own_pid, *also):
            body += [(_EQUAL, 0, 1, value), allow]
        return body + [refuse]

    program = [
        (_LOAD, 0, 0, _ARCH),
        (_EQUAL, 1, 0, _X86_64),
        (_RETURN, 0, 0, _KILL),
        (_LOAD, 0, 0, _NUMBER),
        (_AT_LEAST, 0, 1, _X32),
        (_RETURN, 0, 0, _refuse(errno.ENOSYS)),
    ]
    for number in _REFUSED.values():
        program += only_when(number, [refuse])
    nothing = (_RETURN, 0, 0, _refuse(0))
    for number in (*_IGNORED.values(), *_GROUPS.values()):
        program += only_when(number, [nothing])
    # Which processors a process may use: its own choice only. For its threads it
    # does nothing, their numbers cannot be told from those of other processes.
    own = [arg(0), (_EQUAL, 1, 0, 0), (_EQUAL, 0, 1, own_pid), allow, nothing]
    program += only_when(203, own)
    # Landlock 1 and 2 do not control emptying a file while it is opened. With
    # the right to write it, they do; without (0 and 3), refuse it here.
    for number, flags in ((2, 1), (257, 2)):
        body = [arg(flags), (_AND, 0, 0, 0o1003)]
        body += [(_EQUAL, 1, 0, 0o1000), (_EQUAL, 0, 1, 0o1003), refuse, allow]
        program += only_when(number, body)
    program += only_when(437, [(_RETURN, 0, 0, _refuse(errno.ENOSYS))])  # openat2
    for name, (number, argument) in _MODE.items():
        # A build makes programs executable. A mode with all rights for the owner
        # and no writing for others does no harm, whichever file it is set on.
        # Writing for the group stays possible: compilers use 0775 where new files
        # are made that way, and all apps run as one user anyway.
        mask, right = 0o7702, 0o700
        if name == "fchmod":
            # This one needs an open file, so not one of another app. Who copies a
            # package to another disk makes each file unreadable first and sets
            # its real mode, such as 0644, at the end.
            mask, right = 0o7402, 0o400
        good = [arg(argument), (_AND, 0, 0, mask), (_EQUAL, 0, 1, right), allow]
        program += only_when(number, [*good, nothing] if build else [nothing])
    if build:
        program += _connections(only_when, arg, refuse, allow)
    else:
        program += only_when(42, [refuse])  # connect
    # kill, tgkill and prlimit64 only for the program itself
    program += only_when(62, pid_is_own(0))
    program += only_when(234, pid_is_own(0))
    program += only_when(302, pid_is_own(0, 0))
    # CUDA does not start without a Unix socket of the kind SEQPACKET, which it
    # binds. Such a socket reaches nobody without connect.
    kind = [arg(1), (_AND, 0, 0, 0xF)]
    program += only_when(
        41 if not build else 0xFFFF,
        [arg(0), (_EQUAL, 1, 0, 1), refuse, *kind, (_EQUAL, 0, 1, 5), allow, refuse],
    )
    # socketpair: connected streams only, a datagram socket can be sent anywhere
    program += only_when(53, [*kind, (_EQUAL, 0, 1, 1), allow, refuse])
    # fcntl and ioctl can make the kernel send a signal to another process, and
    # ioctl can type into a terminal; a lease (1024) delays others at a file
    for number, commands in (
        (72, (8, 10, 15, 1024, 1026)),
        (16, (0x8901, 0x8902, 0x5412, 0x541C)),
    ):
        body = [arg(1)]
        for command in commands:
            body += [(_EQUAL, 0, 1, command), refuse]
        program += only_when(number, body + [allow])
    # clone3 hides its flags in memory; without it libc uses clone
    program += only_when(435, [(_RETURN, 0, 0, _refuse(errno.ENOSYS))])
    program += only_when(56, [arg(0), (_ANY_BIT, 0, 1, _NEW_NAMESPACES), refuse, allow])
    return program + [allow]


def _connections(only_when, arg, refuse, allow):
    """TCP for a build, nothing else. Landlock allows the ports; it does not see
    other protocols, nor data sent with the opening packet (MSG_FASTOPEN)."""
    tcp = [
        *(arg(0), (_EQUAL, 1, 0, 2), (_EQUAL, 0, 7, 10)),  # internet, 4 or 6
        *(arg(1), (_AND, 0, 0, 0xF), (_EQUAL, 0, 4, 1)),  # a stream
        *(arg(2), (_EQUAL, 1, 0, 0), (_EQUAL, 0, 1, 6), allow, refuse),
    ]
    rules = only_when(41, tcp)
    for number in (49, 50):  # bind and listen
        rules += only_when(number, [refuse])
    for number, flags in ((44, 3), (46, 2), (307, 3)):
        body = [arg(flags), (_ANY_BIT, 0, 1, 0x20000000), refuse, allow]
        rules += only_when(number, body)
    return rules


def _limit_system_calls(build=False):
    if platform.machine() != "x86_64" or sys.maxsize < 2**32:
        raise OSError(errno.ENOSYS, "written for 64-bit x86 only")
    program = _filter(os.getpid(), build)
    code = ctypes.create_string_buffer(
        b"".join(struct.pack("=HBBI", *line) for line in program)
    )

    class _Program(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ushort), ("code", ctypes.c_void_p)]

    pointer = _Program(len(program), ctypes.cast(code, ctypes.c_void_p))
    _call("prctl", 22, 2, ctypes.byref(pointer), 0, 0)


# --- what every program needs ----------------------------------------------------

_SYSTEM = ["/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc", "/sys"] + [
    f"/proc/{name}"
    for name in (
        "cpuinfo meminfo stat version filesystems devices modules loadavg uptime sys "
        "driver"
    ).split()
]
_DEVICES = [f"/dev/{name}" for name in ("null", "zero", "full", "random", "urandom")]


def _gpu_devices():
    names = [name for name in os.listdir("/dev") if name.startswith("nvidia")]
    return [f"/dev/{name}" for name in names]


def _limit_processes():
    """The kernel counts all processes and threads of the user, also those of
    other programs, so leave room above what runs already."""
    running = 0
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                running += len(os.listdir(f"/proc/{name}/task"))
            except OSError:
                pass
    _, most = resource.getrlimit(resource.RLIMIT_NPROC)
    wanted = running + _MORE_PROCESSES
    if most == resource.RLIM_INFINITY or wanted < most:
        resource.setrlimit(resource.RLIMIT_NPROC, (wanted, wanted))


def limit(read, write, build=False):
    """Limit this process and whatever it starts from now on."""
    _call("prctl", 38, 1, 0, 0, 0)  # no program may give new rights
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (_LARGEST_FILE, _LARGEST_FILE))
    _limit_processes()
    _, most = resource.getrlimit(resource.RLIMIT_NOFILE)
    if most == resource.RLIM_INFINITY or most > _MOST_OPEN_FILES:
        resource.setrlimit(resource.RLIMIT_NOFILE, (_MOST_OPEN_FILES,) * 2)
    try:  # the first to go when memory runs out
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass
    # Its own folder in /proc to write as well: CUDA names its threads there.
    own = f"/proc/{os.getpid()}"
    devices = [own, *_DEVICES, *([] if build else _gpu_devices())]
    _limit_files([*_SYSTEM, *read], write, devices, build)
    _limit_system_calls(build)


def _close_all_but(keep):
    for name in os.listdir("/proc/self/fd"):
        fd = int(name)
        if fd > 2 and fd not in keep:
            try:
                os.close(fd)
            except OSError:
                pass


if __name__ == "__main__":
    wanted = json.loads(sys.argv[1])
    try:
        _close_all_but(set(wanted.get("keep_fds", ())))
        limit(wanted["read"], wanted["write"], bool(wanted.get("build")))
    except Exception as e:
        print(f"The rights could not be limited: {e}", file=sys.stderr, flush=True)
        os._exit(NOT_LIMITED)
    # Not given as this program's own environment: a model's environment can
    # name a library to load, and that must not happen before the limits.
    os.execvpe(sys.argv[2], sys.argv[2:], {**os.environ, **wanted.get("env", {})})
