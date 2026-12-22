# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Log the repository files Python reads during the aiter prebuild.

aiter_wheel_build.sh loads this module into every Python process of a full
build through a .pth file. With AITER_CI_READ_LOG set, each process appends
the files under AITER_CI_READ_ROOT that it opens for reading, imports
included, to AITER_CI_READ_LOG/<pid>.log. aiter_build_input_hash.py
--check-reads then fails if one of them is tracked but not hashed.

setuptools, distutils and wheel copying package files into the wheel are not
logged: packaging does not change the compiled modules.
"""

import os
import sys

_LOG_DIR = os.environ.get("AITER_CI_READ_LOG")
_ROOT = os.environ.get("AITER_CI_READ_ROOT")


def _install():
    import sysconfig
    import threading

    root = os.path.realpath(_ROOT) + os.sep
    stdlib = tuple(
        {
            os.path.realpath(sysconfig.get_paths()[k]) + os.sep
            for k in ("stdlib", "platstdlib")
        }
    )
    packaging = (
        os.sep + "setuptools" + os.sep,
        os.sep + "distutils" + os.sep,
        os.sep + "_distutils" + os.sep,
        os.sep + "wheel" + os.sep,
        os.sep + "pkg_resources" + os.sep,
    )
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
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
                if real.startswith(stdlib) and "site-packages" not in real:
                    kind = "stdlib"
                elif any(p in real for p in packaging):
                    kind = "packaging"
                else:
                    kind = "code"
            kinds[filename] = kind
        return kind

    def by_packaging():
        f = sys._getframe(2)
        while f is not None:
            kind = frame_kind(f.f_code.co_filename)
            if kind != "stdlib":
                return kind == "packaging"
            f = f.f_back
        return False

    def write(path):
        pid = os.getpid()
        if state["pid"] != pid:
            seen.clear()
            state["pid"] = pid
            state["fd"] = os.open(
                os.path.join(_LOG_DIR, f"{pid}.log"),
                os.O_WRONLY | os.O_APPEND | os.O_CREAT,
                0o644,
            )
        if path in seen:
            return
        seen.add(path)
        os.write(state["fd"], (path + "\n").encode(errors="surrogateescape"))

    def hook(event, args):
        if event != "open" or getattr(local, "busy", False):
            return
        path, mode, flags = args
        if path is None or isinstance(path, int):
            return
        if isinstance(mode, str):
            if any(c in mode for c in "wax") and "+" not in mode:
                return
        elif isinstance(flags, int) and flags & write_flags and not flags & os.O_RDWR:
            return
        local.busy = True
        try:
            path = os.fsdecode(path)
            if not os.path.isabs(path):
                path = os.path.join(os.getcwd(), path)
            path = os.path.realpath(path)
            if not path.startswith(root) or os.path.isdir(path):
                return
            if by_packaging():
                return
            write(path)
        except Exception as e:  # noqa: BLE001 - never break the build
            # A read that could not be logged fails --check-reads.
            try:
                with open(os.path.join(_LOG_DIR, f"{os.getpid()}.err"), "a") as f:
                    f.write(f"{path!r}: {e!r}\n")
            except Exception:  # noqa: BLE001, S110
                pass
        finally:
            local.busy = False

    sys.addaudithook(hook)


if _LOG_DIR and _ROOT:
    _install()
