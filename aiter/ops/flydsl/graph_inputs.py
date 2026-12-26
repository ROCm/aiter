# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Graph-captured inputs read in place by the peers: the IPC views of the captured allocations and a device table
of the ranks' input addresses per captured call, filled when the capture ends (as custom all-reduce's
register_graph_buffers does)."""

import contextlib
import ctypes

import torch

from .ipc_heap import IpcHeap


class IpcRegistry:
    """The peers' views of graph-captured input allocations, opened once per handle."""

    def __init__(self):
        self.opened: dict[bytes, int] = {}
        hip = IpcHeap._load_hip()
        hip.hipMemGetAddressRange.restype = ctypes.c_int
        hip.hipMemGetAddressRange.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
        ]
        self._hip = hip

    def export(self, ptr: int) -> tuple[int, bytes]:
        """(base of the allocation holding *ptr*, its IPC handle)."""
        base, size = ctypes.c_void_p(), ctypes.c_size_t()
        rc = self._hip.hipMemGetAddressRange(
            ctypes.byref(base), ctypes.byref(size), ctypes.c_void_p(ptr)
        )
        if rc != 0:
            raise RuntimeError(f"hipMemGetAddressRange failed: {rc}")
        return int(base.value), IpcHeap.get_mem_handle_bytes(int(base.value))

    def open(self, handle: bytes) -> int:
        if handle not in self.opened:
            self.opened[handle] = IpcHeap.open_mem_handle(handle)
        return self.opened[handle]

    def close(self):
        for base in self.opened.values():
            try:
                IpcHeap.close_mem_handle(base)
            except RuntimeError:
                pass
        self.opened.clear()


class GraphInputTable:
    """One device row of WORLD input addresses per call recorded inside ``capture()``. ``row(x)`` takes the next
    row for this rank's input *x* (inside the capture; the kernel reads the row on replay); the rows are filled when
    ``capture()`` exits, a collective: every rank captures the same calls in the same order.
    """

    def __init__(self, group, rank, world, device, max_entries=1 << 12):
        self.group, self.rank, self.world = group, int(rank), int(world)
        self.device = device
        self.max_entries = int(max_entries)
        self.table = torch.zeros(
            (self.max_entries, self.world), dtype=torch.int64, device=device
        )
        self._registry = IpcRegistry()
        self._inputs = []  # this rank's input address per row
        self._filled = 0
        self.capturing = False

    def full(self):
        return len(self._inputs) >= self.max_entries

    def row(self, x):
        """The table row (a [WORLD] int64 view) for this rank's input *x*."""
        n = len(self._inputs)
        if n >= self.max_entries:
            raise RuntimeError("GraphInputTable: address table full")
        self._inputs.append(x.data_ptr())
        return self.table[n]

    @contextlib.contextmanager
    def capture(self):
        self.capturing = True
        try:
            yield
        except BaseException:
            # a failed capture is discarded: its rows would never be filled
            del self._inputs[self._filled :]
            raise
        finally:
            self.capturing = False
        self.register()

    def register(self):
        """Fill the rows taken since the last call with every rank's input address (a collective)."""
        new = self._inputs[self._filled :]
        counts = IpcHeap.gather_object_list_via_broadcast(self.group, len(new))
        if len(set(counts)) != 1:
            raise RuntimeError(f"GraphInputTable: captured calls differ {counts}")
        if not new:
            return
        handles, index, metas = [], {}, []
        for p in new:
            base, raw = self._registry.export(p)
            if base not in index:
                index[base] = len(handles)
                handles.append(raw)
            metas.append((index[base], p - base))
        every = IpcHeap.gather_object_list_via_broadcast(self.group, (handles, metas))
        rows = torch.empty((len(new), self.world), dtype=torch.int64)
        for r, (hs, ms) in enumerate(every):
            if r == self.rank:
                rows[:, r] = torch.tensor(new, dtype=torch.int64)
                continue
            bases = [self._registry.open(bytes(h)) for h in hs]
            rows[:, r] = torch.tensor([bases[i] + off for i, off in ms])
        self.table[self._filled : self._filled + len(new)].copy_(rows)
        torch.cuda.synchronize(self.device)
        self._filled += len(new)

    def close(self):
        self._registry.close()
