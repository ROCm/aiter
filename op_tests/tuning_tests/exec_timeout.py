# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Subprocess timeout that does not count native JIT build time.

A tuner started on a cold checkout compiles its CK modules first, which takes
far longer than any sensible limit on running the tuner itself. The limit here
covers execution only: the clock is paused while the subprocess tree contains
a compiler process. A build that outlives ``build_timeout`` is still stopped,
as a hung compiler would otherwise never end.
"""

import os
import signal
import subprocess
import threading
import time

import psutil

BUILD_TIMEOUT = int(os.getenv("AITER_TUNE_TEST_BUILD_TIMEOUT", "7200"))
_BUILD_PROCESS_PREFIXES = ("ninja", "hipcc", "clang", "ld.lld", "lld", "cc1")


def _is_building(root_pid):
    try:
        descendants = psutil.Process(root_pid).children(recursive=True)
    except psutil.NoSuchProcess:
        return False
    for proc in descendants:
        try:
            if proc.name().startswith(_BUILD_PROCESS_PREFIXES):
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return False


def _kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def run_with_exec_timeout(
    cmd, timeout, build_timeout=None, poll_interval=0.5, **popen_kwargs
):
    """Run ``cmd`` like ``subprocess.run(capture_output=True, text=True)``.

    ``timeout`` limits the seconds spent outside native builds. Raises
    ``subprocess.TimeoutExpired`` (with the output so far) when execution time
    exceeds ``timeout`` or total build time exceeds ``build_timeout``.
    """
    if build_timeout is None:
        build_timeout = BUILD_TIMEOUT
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        **popen_kwargs,
    )
    chunks = {"out": [], "err": []}

    def drain(stream, key):
        chunks[key].append(stream.read())

    readers = [
        threading.Thread(target=drain, args=(proc.stdout, "out"), daemon=True),
        threading.Thread(target=drain, args=(proc.stderr, "err"), daemon=True),
    ]
    for reader in readers:
        reader.start()

    exec_seconds = 0.0
    build_seconds = 0.0
    last = time.monotonic()
    expired = None
    while proc.poll() is None:
        time.sleep(poll_interval)
        now = time.monotonic()
        elapsed, last = now - last, now
        if _is_building(proc.pid):
            build_seconds += elapsed
            if build_timeout and build_seconds > build_timeout:
                expired = build_timeout
        else:
            exec_seconds += elapsed
            if timeout is not None and exec_seconds > timeout:
                expired = timeout
        if expired is not None:
            _kill_group(proc)
            break
    proc.wait()
    for reader in readers:
        reader.join(timeout=5)
    proc.stdout.close()
    proc.stderr.close()
    stdout, stderr = "".join(chunks["out"]), "".join(chunks["err"])
    if expired is not None:
        raise subprocess.TimeoutExpired(cmd, expired, output=stdout, stderr=stderr)
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
