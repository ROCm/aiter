# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Log the repository files and directories Python reads during the aiter
prebuild.

aiter_wheel_build.sh loads this module into every Python process of a full
build through a .pth file that calls start(log_dir, root), so it does not
depend on the environment a child process gets. Each process appends to
<log_dir>/<pid>.log:
  * F <path>  a file under ``root`` opened for reading, imports included,
              whether or not it exists;
  * D <path>  a directory under ``root`` listed (os.listdir, os.scandir,
              glob.glob) by code other than the import system.
aiter_build_input_hash.py --check-reads then fails if one of them is not
hashed. A read that cannot be logged, or a Python child started with another
interpreter or without site (-S), is written to <log_dir>/<pid>.err, which
also fails the check.

setuptools, distutils and wheel copying package files into the wheel are not
logged: packaging does not change the compiled modules.
"""

import os
import sys

_started = False


def start(log_dir, root):
    global _started
    if _started:
        return
    _started = True

    import sysconfig
    import threading

    root = os.path.realpath(root)
    root_sep = root + os.sep
    paths = sysconfig.get_paths()
    stdlib = tuple(
        {os.path.realpath(paths[k]) + os.sep for k in ("stdlib", "platstdlib")}
    )
    site_dirs = {os.path.realpath(paths[k]) for k in ("purelib", "platlib")}
    packaging = tuple(
        os.path.join(d, name) + os.sep
        for d in site_dirs
        for name in ("setuptools", "_distutils_hack", "wheel", "pkg_resources")
    ) + tuple(os.path.join(s, "distutils") for s in stdlib)
    executable = os.path.realpath(sys.executable)
    this_file = os.path.realpath(__file__)
    write_flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_TRUNC
    state = {"pid": None, "fd": None}
    # Per thread: setup.py builds modules from a thread pool.
    local = threading.local()
    seen = set()
    kinds = {}

    def frame_kind(filename):
        kind = kinds.get(filename)
        if kind is None:
            if filename.startswith("<frozen"):
                kind = "import"
            else:
                real = os.path.realpath(filename)
                if real == this_file:
                    kind = "stdlib"  # skipped like the standard library
                elif real.startswith(packaging):
                    kind = "packaging"
                elif real.startswith(stdlib) and not any(
                    real.startswith(d + os.sep) for d in site_dirs
                ):
                    kind = "stdlib"
                else:
                    kind = "code"
            kinds[filename] = kind
        return kind

    def caller():
        """The kind of the innermost frame outside the standard library."""
        f = sys._getframe(1)
        while f is not None:
            kind = frame_kind(f.f_code.co_filename)
            if kind != "stdlib":
                return kind
            f = f.f_back
        return "stdlib"

    def write(line):
        pid = os.getpid()
        if state["pid"] != pid:
            seen.clear()
            state["pid"] = pid
            state["fd"] = os.open(
                os.path.join(log_dir, f"{pid}.log"),
                os.O_WRONLY | os.O_APPEND | os.O_CREAT,
                0o600,
            )
        if line in seen:
            return
        seen.add(line)
        os.write(state["fd"], (line + "\n").encode(errors="surrogateescape"))

    def error(msg):
        with open(os.path.join(log_dir, f"{os.getpid()}.err"), "a") as f:
            f.write(msg + "\n")

    def under_root(path):
        path = os.fsdecode(path)
        if not os.path.isabs(path):
            path = os.path.join(os.getcwd(), path)
        path = os.path.realpath(path)
        return path if path == root or path.startswith(root_sep) else None

    def on_open(args):
        path, mode, flags = args
        if path is None or isinstance(path, int):
            return
        if isinstance(mode, str):
            if any(c in mode for c in "wax") and "+" not in mode:
                return
        elif isinstance(flags, int) and flags & write_flags and not flags & os.O_RDWR:
            return
        path = under_root(path)
        if path is None or os.path.isdir(path) or caller() == "packaging":
            return
        write(f"F {path}")

    def on_list(path):
        if path is None or isinstance(path, int):
            path = "."
        path = under_root(path)
        # The import system lists package directories to cache them; what
        # it then imports is logged as a read.
        if path is None or caller() in ("packaging", "import"):
            return
        write(f"D {path}")

    def on_glob(pattern):
        pattern = os.fsdecode(pattern)
        # The directory part before the first wildcard is listed.
        head = []
        for part in pattern.split(os.sep):
            if any(c in part for c in "*?["):
                break
            head.append(part)
        on_list(os.sep.join(head) or ".")

    def on_child(args):
        """A child process: check a Python child, and log the repository
        paths on any child's command line, since a compiler or shell script
        reads them where this hook cannot see."""
        exe, argv, cwd = args
        if isinstance(argv, (str, bytes)):
            # A shell command line.
            argv = os.fsdecode(argv).split()
        argv = [os.fsdecode(a) for a in (argv or [])]
        exe = os.fsdecode(exe) if exe is not None else (argv or [""])[0]
        if caller() == "packaging":
            return
        if os.path.basename(exe).startswith("python"):
            check_python_child(exe, argv)
        cwd = os.fsdecode(cwd) if cwd is not None else os.getcwd()
        for token in argv[1:]:
            token = token.strip("'\"")
            if token.startswith("-"):
                # -I/path, -L/path, --flag=path
                token = token.split("=", 1)[1] if "=" in token else token[2:]
            elif "=" in token:
                token = token.split("=", 1)[1]
            if "/" not in token or any(c in token for c in "*?$`"):
                continue
            path = token if os.path.isabs(token) else os.path.join(cwd, token)
            path = under_root(path)
            if path is not None:
                write(f"{'D' if os.path.isdir(path) else 'F'} {path}")

    def check_python_child(exe, argv):
        import shutil

        found = shutil.which(exe) or exe
        if os.path.realpath(found) != executable:
            error(f"Python child with another interpreter: {argv!r}")
            return
        for a in argv[1:]:
            if not a.startswith("-") or a.startswith("--"):
                break
            if "S" in a[1:].split("c")[0].split("m")[0]:
                error(f"Python child without site: {argv!r}")
                break
            if "c" in a or "m" in a:
                break

    def hook(event, args):
        if getattr(local, "busy", False):
            return
        if event == "open":
            handler, arg = on_open, args
        elif event in ("os.listdir", "os.scandir"):
            handler, arg = on_list, args[0]
        elif event == "glob.glob":
            handler, arg = on_glob, args[0]
        elif event == "subprocess.Popen":
            handler, arg = on_child, (args[0], args[1], args[2])
        elif event in ("os.exec", "os.posix_spawn"):
            handler, arg = on_child, (args[0], args[1], None)
        elif event == "os.system":
            handler, arg = on_child, (None, args[0], None)
        else:
            return
        local.busy = True
        try:
            handler(arg)
        except Exception as e:  # noqa: BLE001 - never break the build
            # A read that could not be logged fails --check-reads.
            try:
                error(f"{event} {args!r}: {e!r}")
            except Exception:  # noqa: BLE001, S110
                pass
        finally:
            local.busy = False

    sys.addaudithook(hook)


# Tests load the module with the environment instead of the .pth call.
if os.environ.get("AITER_CI_READ_LOG") and os.environ.get("AITER_CI_READ_ROOT"):
    start(os.environ["AITER_CI_READ_LOG"], os.environ["AITER_CI_READ_ROOT"])
