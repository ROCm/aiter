# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Load-time, page-aligned gfx1250 weight storage with a known IOD origin."""

import ctypes
import functools
import threading
import weakref
from pathlib import Path

import torch

from aiter.jit.utils.hip_runtime import get_hip_runtime_version, load_hip_runtime

PAGE = 2 << 20
PERIOD = 128 << 20
_CONTIGUOUS = 0x4
_OOM = 2


@functools.cache
def _supported(index):
    # Older HIP maps contiguous memory uncached. Do not silently probe instead.
    if (get_hip_runtime_version() or ()) < (7, 17, 26405):
        return False
    bdf = ctypes.create_string_buffer(64)
    if load_hip_runtime().hipDeviceGetPCIBusId(bdf, len(bdf), index):
        return False
    root = Path("/sys/bus/pci/devices") / bdf.value.decode().lower()
    try:
        return all(
            (root / f"current_{kind}_partition").read_text().strip().upper() == mode
            for kind, mode in (("compute", "SPX"), ("memory", "NPS1"))
        )
    except OSError:
        return False


class _Slab:
    def __init__(self, ptr, size):
        self.ptr = ptr
        self.size = size
        self.used = 0
        weakref.finalize(self, load_hip_runtime().hipFree, ptr).atexit = False


class _Region:
    """An independent Torch storage retaining its slab, including through .data."""

    def __init__(self, slab, offset, size):
        self.slab = slab
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "typestr": "|u1",
            "data": (slab.ptr.value + offset, False),
            "version": 3,
        }


# Keep only the unfinished slab per device. A weak reference lets model
# teardown release even a partially used slab. Never recycle live regions.
_tails = weakref.WeakValueDictionary()
_lock = threading.Lock()


def reserve(size, device, *, page_offset=0):
    """Reserve padded bytes, or return None for the ordinary checkpoint loader.

    The contiguous flag is best effort. Fragmentation can reduce locality,
    never correctness: pack and read use the same predicted phase bits.
    """
    device = torch.device(device)
    if size <= 0 or size % PAGE or page_offset < 0:
        raise ValueError("expected whole IOD pages")
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("allocate IOD storage before graph capture")
        index = torch.cuda.current_device()
        if not _supported(index):
            return None
        required = size + page_offset * PAGE
        with _lock:
            slab = _tails.get(index) if required <= PERIOD else None
            if slab is None or slab.used + required > slab.size:
                hip = load_hip_runtime()
                ptr = ctypes.c_void_p()
                capacity = max(PERIOD, required)
                rc = hip.hipExtMallocWithFlags(
                    ctypes.byref(ptr),
                    ctypes.c_size_t(capacity),
                    ctypes.c_uint(_CONTIGUOUS),
                )
                if rc == _OOM:
                    hip.hipGetLastError()
                    return None
                if rc or not ptr.value:
                    raise MemoryError(f"hipExtMallocWithFlags failed: hipError {rc}")
                slab = _Slab(ptr, capacity)
                if required < PERIOD:
                    _tails[index] = slab
            offset = slab.used + page_offset * PAGE
            slab.used += required
        buf = torch.as_tensor(_Region(slab, offset, size), device=device)
        buf.untyped_storage()._iod_first_page = offset // PAGE
        return buf
