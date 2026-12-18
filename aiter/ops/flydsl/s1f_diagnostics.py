# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Opt-in, file-backed S1F failure records that survive a worker abort.

Registration happens during eager arena initialization, never graph capture.
The normal kernel does not read or write this buffer. Only a failing wave
publishes a record before executing the existing trap.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import mmap
import os
from pathlib import Path


RECORD_BYTES = 128
RECORD_FIELDS = (
    "site", "rank", "generation", "ticket_word", "block", "wave", "tokens",
    "tile_m", "producers", "slot_id", "xcc", "info0", "info1", "info2",
    "info3", "clock_lo", "clock_hi", "peer0", "peer1", "peer2", "peer3",
    "peer4", "peer5", "peer6", "peer7",
)
TRAP_SITES = {
    1: "producer LDS sequence timeout",
    2: "producer piece extends beyond run block lookahead",
    3: "producer run bounds invalid",
    4: "producer routed index invalid",
    5: "producer piece counter reuse timeout",
    6: "producer record ring full timeout",
    7: "loader record bounds invalid",
    8: "loader record or free slot timeout",
    9: "storer piece counter underflow",
    10: "storer row count invalid",
    11: "storer full slot timeout",
    12: "consumer work steal timeout",
    13: "consumer source mask invalid",
    14: "consumer peer tile flag timeout",
    15: "consumer wave0 LDS token timeout",
}


class S1FDiagnostics:
    """Own a HIP-mapped shared file for one stage-1 arena instance."""

    def __init__(self, directory, *, config, workers):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        self.workers = int(workers)
        self.size = self.workers * 4 * RECORD_BYTES
        # Each rank owns several target/draft arenas; exclusive names preserve
        # both their identity and records from earlier failed workers.
        serial = 0
        while True:
            path = root / f"s1f_p{os.getpid()}_r{config.rank}_a{serial}.bin"
            try:
                self.file = path.open("x+b")
                break
            except FileExistsError:
                serial += 1
        self.path = path
        self.file.truncate(self.size)
        self.mapping = mmap.mmap(self.file.fileno(), self.size, access=mmap.ACCESS_WRITE)
        self._anchor = ctypes.c_char.from_buffer(self.mapping)
        self.host_ptr = ctypes.addressof(self._anchor)
        self.hip = ctypes.CDLL(ctypes.util.find_library("amdhip64") or "libamdhip64.so")
        self.hip.hipHostRegister.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint)
        self.hip.hipHostRegister.restype = ctypes.c_int
        self.hip.hipHostGetDevicePointer.argtypes = (
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint)
        self.hip.hipHostGetDevicePointer.restype = ctypes.c_int
        self.hip.hipHostUnregister.argtypes = (ctypes.c_void_p,)
        self.hip.hipHostUnregister.restype = ctypes.c_int
        status = self.hip.hipHostRegister(self.host_ptr, self.size, 0x2)
        if status:
            raise RuntimeError(f"S1F diagnostics hipHostRegister failed: {status}")
        pointer = ctypes.c_void_p()
        status = self.hip.hipHostGetDevicePointer(ctypes.byref(pointer), self.host_ptr, 0)
        if status:
            self.hip.hipHostUnregister(self.host_ptr)
            raise RuntimeError(f"S1F diagnostics hipHostGetDevicePointer failed: {status}")
        self.device_ptr = int(pointer.value)
        metadata = {
            "pid": os.getpid(), "rank": int(config.rank), "arena_serial": serial,
            "world_size": int(config.world_size), "experts_per_rank": int(config.experts_per_rank),
            "topk": int(config.topk), "hidden_dim": int(config.hidden_dim),
            "max_tokens_per_rank": int(config.max_tokens_per_rank), "workers": self.workers,
            "record_bytes": RECORD_BYTES, "record_fields": RECORD_FIELDS,
            "trap_sites": TRAP_SITES, "host_ptr": self.host_ptr, "device_ptr": self.device_ptr,
        }
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")

    def close(self):
        """Call only after the arena's kernels have completed."""
        if self.mapping is None:
            return
        status = self.hip.hipHostUnregister(self.host_ptr)
        if status:
            raise RuntimeError(f"S1F diagnostics hipHostUnregister failed: {status}")
        self.mapping.flush()
        del self._anchor
        self.mapping.close()
        self.file.close()
        self.mapping = None
