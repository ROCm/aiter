# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Cached host-only HIP attributes used by the complete main dispatch rules."""

import ctypes
import fcntl
from functools import cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess


@cache
def _library():
    source = Path(__file__).resolve().parents[3] / "csrc/flydsl_main_contract_device.cpp"
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    directory = Path("/tmp/aiter-flydsl-main-contract-host") / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / "device_attributes.so"
    with (directory / "build.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not library.is_file():
            temporary = directory / f"device_attributes.{os.getpid()}.so"
            command = [shutil.which("hipcc") or "/opt/rocm/bin/hipcc",
                       "-std=c++17", "-shared", "-fPIC", str(source), "-o", str(temporary)]
            result = subprocess.run(command, text=True, capture_output=True)
            if result.returncode:
                raise RuntimeError(f"Host-only HIP attribute helper build failed: {result.stderr[-8000:]}")
            temporary.replace(library)
    result = ctypes.CDLL(str(library))
    for name in ("rank1_read_native_mhc_dispatch_attributes", "rank4_post_device_limits"):
        function = getattr(result, name)
        function.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        function.restype = ctypes.c_int
    return result


@cache
def device_attributes(index):
    library = _library()
    xccs, cus = ctypes.c_int(), ctypes.c_int()
    status = library.rank1_read_native_mhc_dispatch_attributes(index, ctypes.byref(xccs), ctypes.byref(cus))
    if status:
        raise RuntimeError(f"Main mHC HIP attribute query failed: {status}")
    post_cus, max_threads = ctypes.c_int(), ctypes.c_int()
    status = library.rank4_post_device_limits(index, ctypes.byref(post_cus), ctypes.byref(max_threads))
    if status or cus.value <= 0 or xccs.value <= 0 or cus.value != post_cus.value or max_threads.value <= 0:
        raise RuntimeError(f"Main post HIP attribute query failed: status={status}")
    return xccs.value, cus.value, max_threads.value
