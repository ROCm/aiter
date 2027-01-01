# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at a526f0d.
# Source files: atom/mono/runtime/peer_memory.py and atom/mono/runtime/consensus.py.
"""Uncached symmetric peer memory for DCP mailbox kernels."""

from contextlib import contextmanager

import torch
import torch.distributed as dist

from aiter.ops.flydsl.ipc_heap import IpcHeap


class _DeviceBytes:
    """``__cuda_array_interface__`` of ``nbytes`` bytes at a raw device address, for a
    non-owning torch view."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


@contextmanager
def agreed(group, what: str):
    """Run a local step of a collective setup, and raise on every rank if it failed on
    one: a rank that raised at once would leave its peers waiting in the next collective
    until the process group times out. ``group`` is None for a rank without peers."""
    failure = None
    try:
        yield
    except Exception as err:  # noqa: BLE001
        failure = err
    if not _all_ok(failure is None, group):
        raise RuntimeError(
            f"{what} failed on {'this' if failure else 'another'} TP rank"
        ) from failure


class PeerBuffer:
    """Map one uncached buffer from each rank and expose their addresses.

    Every byte of it is ``fill`` before a peer can write."""

    def __init__(
        self,
        nbytes: int,
        group,
        rank: int,
        npes: int,
        device: torch.device,
        *,
        fill: int = 0,
    ):
        self.device = device
        self.rank = rank
        self.bytes = self.addresses = None
        self._opened: list[int] = []
        self.local, handles = 0, [None]
        group = group if npes > 1 else None
        try:
            with agreed(group, "peer memory allocation"), torch.cuda.device(device):
                self.local = IpcHeap.alloc_uncached(nbytes)
                if npes > 1:
                    handles = [IpcHeap.get_mem_handle_bytes(self.local)]
            if npes > 1:
                handles = IpcHeap.gather_object_list_via_broadcast(group, handles[0])
            with agreed(group, "peer memory handshake"), torch.cuda.device(device):
                addresses = []
                for peer, handle in enumerate(handles):
                    if peer == rank:
                        addresses.append(self.local)
                    else:
                        self._opened.append(IpcHeap.open_mem_handle(handle))
                        addresses.append(self._opened[-1])
                self.addresses = torch.tensor(
                    addresses, dtype=torch.int64, device=device
                )
                # a view, not an owner: close() frees the memory under it
                view = _DeviceBytes(self.local, nbytes)
                self.bytes = torch.as_tensor(view, device=device).fill_(fill)
                torch.cuda.synchronize(device)
        except Exception:
            self.close()
            raise

    def close_peers(self) -> None:
        """Close the mappings of every peer buffer."""
        opened, self._opened = self._opened, []
        for base in opened:
            IpcHeap.close_mem_handle(base)

    def close(self) -> None:
        """Close peer mappings and free the local buffer.

        Call ``close_peers`` and a group barrier first when peers are alive:
        a buffer freed while a peer still maps it cannot export a new handle.
        """
        self.close_peers()
        self.bytes = None
        if self.local:
            IpcHeap.free_device_mem(self.local)
            self.local = 0
        self.addresses = None


def _all_ok(ok: bool, group) -> bool:
    """Return true when *ok* is true on every rank."""
    if group is None:
        return ok
    flag = torch.tensor([int(ok)], dtype=torch.int32, device="cpu")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())
