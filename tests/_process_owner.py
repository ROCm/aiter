# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Linux process fixtures shared by the liveness-probe regression tests."""

import contextlib
import io
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock as mock


def proc_state(pid):
    """Return (state, num_threads) from /proc/<pid>/stat."""
    data = pathlib.Path(f"/proc/{pid}/stat").read_bytes()
    rparen = data.rfind(b")")
    if rparen < 0:
        raise ValueError(f"pid {pid}: malformed stat comm field")
    fields = data[rparen + 1 :].split()
    if len(fields) < 18:
        raise ValueError(f"pid {pid}: incomplete stat fields")
    return fields[0], int(fields[17])


def wait_for_zombie(pid, min_threads=1):
    """Wait until the thread-group leader is an unreaped zombie."""
    deadline = time.monotonic() + 5.0
    last = None
    while time.monotonic() < deadline:
        try:
            last = proc_state(pid)
        except FileNotFoundError:
            raise AssertionError(f"pid {pid} disappeared before becoming a zombie")
        if last[0] == b"Z" and last[1] >= min_threads:
            return last
        time.sleep(0.01)
    raise AssertionError(f"pid {pid} did not reach the expected zombie state: {last}")


@contextlib.contextmanager
def pidfd_unavailable():
    """Force the /proc fallback in probes that prefer pidfd."""
    with mock.patch.object(
        os, "pidfd_open", side_effect=OSError("pidfd unavailable"), create=True
    ):
        yield


class ThreadGroupOwner:
    def __init__(self, pid, proc, directory, lock_path, heartbeat_path):
        self.pid = pid
        self.proc = proc
        self.lock_path = lock_path
        self._directory = directory
        self._heartbeat_path = heartbeat_path
        self._stop_path = directory / "stop"

    def heartbeat(self):
        try:
            return int(self._heartbeat_path.read_text())
        except (FileNotFoundError, ValueError):
            return 0

    def wait_for_heartbeat(self, previous=0):
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            value = self.heartbeat()
            if value > previous:
                return value
            time.sleep(0.02)
        raise AssertionError("worker heartbeat stopped")

    def stop(self):
        self._stop_path.touch()


_CHILD = r"""
import ctypes
import importlib.util
import os
import pathlib
import sys
import threading
import time

baton_path, lock_path, ready_path, heartbeat_path, stop_path = sys.argv[1:]
ready_path = pathlib.Path(ready_path)
heartbeat_path = pathlib.Path(heartbeat_path)
stop_path = pathlib.Path(stop_path)
spec = importlib.util.spec_from_file_location("thread_group_baton", baton_path)
baton_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baton_module)


def worker():
    baton = baton_module.FileBaton(lock_path)
    if not baton.try_acquire():
        raise RuntimeError("worker could not acquire the test baton")
    ready_path.write_text("ready\n")
    count = 0
    while not stop_path.exists():
        count += 1
        heartbeat_path.write_text(str(count))
        time.sleep(0.02)
    os._exit(0)


thread = threading.Thread(target=worker)
thread.start()
deadline = time.monotonic() + 5.0
while time.monotonic() < deadline:
    if ready_path.exists():
        break
    time.sleep(0.01)
else:
    raise RuntimeError("worker did not acquire the baton")
# Terminate only the initial thread. The process becomes a zombie leader while
# the worker remains alive and keeps the thread group (and its baton) active.
ctypes.CDLL(None).pthread_exit(None)
os._exit(99)
"""


@contextlib.contextmanager
def fake_proc_stat(pid, data=None, error=None):
    """Serve synthetic /proc stat bytes after pidfd is forced unavailable."""
    real_open = open

    def fake_open(file, mode="r", *args, **kwargs):
        try:
            path = os.fspath(file)
        except TypeError:
            path = None
        if path == f"/proc/{pid}/stat":
            if error is not None:
                raise error
            return io.BytesIO(data)
        return real_open(file, mode, *args, **kwargs)

    with pidfd_unavailable(), mock.patch("builtins.open", side_effect=fake_open):
        yield


def zombie_stat(pid, num_threads=1, field_count=18):
    fields = [b"0"] * field_count
    fields[0] = b"Z"
    if field_count >= 18:
        fields[17] = str(num_threads).encode()
    return f"{pid} (owner) ".encode() + b" ".join(fields)


def assert_conservative_proc_fallback(testcase, pid_alive):
    """Unreliable stat data must never classify an existing PID as dead."""
    pid = os.getpid()
    cases = [
        ("multiple threads", zombie_stat(pid, num_threads=2), None),
        ("truncated fields", zombie_stat(pid, field_count=17), None),
        ("malformed stat", b"not a proc stat entry", None),
        ("wrong pid", zombie_stat(pid + 1), None),
        ("read denied", None, PermissionError("denied")),
    ]
    for label, data, error in cases:
        with testcase.subTest(case=label), fake_proc_stat(pid, data, error):
            testcase.assertTrue(pid_alive(pid))


@contextlib.contextmanager
def live_thread_group_leader(baton_path):
    """Create a zombie leader whose live worker owns a real FileBaton."""
    if not sys.platform.startswith("linux"):
        raise unittest.SkipTest("/proc and pthread_exit are Linux only")
    directory = pathlib.Path(tempfile.mkdtemp(prefix="aiter_thread_group_owner_"))
    lock_path = directory / "baton.lock"
    ready_path = directory / "ready"
    heartbeat_path = directory / "heartbeat"
    stop_path = directory / "stop"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _CHILD,
            str(baton_path),
            str(lock_path),
            str(ready_path),
            str(heartbeat_path),
            str(stop_path),
        ]
    )
    owner = ThreadGroupOwner(proc.pid, proc, directory, lock_path, heartbeat_path)
    try:
        deadline = time.monotonic() + 5.0
        while not ready_path.exists():
            if proc.poll() is not None:
                raise AssertionError("thread-group child exited before becoming ready")
            if time.monotonic() >= deadline:
                raise AssertionError("thread-group child did not become ready")
            time.sleep(0.01)
        wait_for_zombie(proc.pid, min_threads=2)
        owner.wait_for_heartbeat()
        yield owner
    finally:
        stop_path.touch()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        shutil.rmtree(directory, ignore_errors=True)
