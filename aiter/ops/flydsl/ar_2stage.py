# SPDX-License-Identifier: MIT
"""IPC buffers and flags of the exact two-stage all-reduce, the base of FlyQuickAllReduceAttnResPrefill. Layout: kernels/comm/fused_attn_res_layout.py."""

import torch

from aiter.ops.flydsl.kernels.comm.fused_attn_res_layout import FLAG_WORDS
from aiter.ops.flydsl.kernels.comm.transport import WORLD


class FlyAR2Stage:
    """IPC buffers (registered input, tmp, flags) on symmetric heaps, one set per (group, max size)."""

    def __init__(
        self, group, device, rank, max_numel, world=WORLD, data_mem="finegrained"
    ):
        from aiter.ops.flydsl.communication_ops_host_utils import IpcSymmetricHeap

        self.group = group
        self.data_mem = data_mem
        self.rank = int(rank)
        self.device = device
        self.max_numel = int(max_numel)
        self.world = int(world)
        if not 2 <= self.world <= WORLD:
            raise ValueError(
                f"FlyAR2Stage: world size 2..{WORLD} (the flag layout has TP8 slots), got {self.world}"
            )
        if data_mem not in ("uncached", "finegrained"):
            raise ValueError(
                f"FlyAR2Stage: data_mem must be 'uncached' or 'finegrained', got {data_mem!r}"
            )

        def heap(memory):
            return IpcSymmetricHeap(
                rank=rank,
                world_size=self.world,
                device=device,
                group=group,
                memory=memory,
            )

        self.heap_data = heap(data_mem)
        self.heap_flag = heap("uncached")
        self._heaps = [self.heap_data, self.heap_flag]
        self._launch = {}
        # An allocation that fails on one rank (an OOM) is passed into every heap's publish, which every rank
        # joins: the failure is voted and raised on all of them instead of leaving the peers waiting in it.
        error = None
        try:
            self.inbuf = self.heap_data.create_tensor((self.max_numel,), torch.bfloat16)
            self.tmp = self.heap_data.create_tensor(
                (self.max_numel // self.world + 64,), torch.bfloat16
            )
            self.flags = self.heap_flag.create_tensor((FLAG_WORDS,), torch.int32)
            self.flags.zero_()
            self._alloc_local()
            torch.cuda.synchronize(device)
        except Exception as exc:  # noqa: BLE001
            error = exc
        try:
            for h in self._heaps:
                h.publish(error=error)
        except Exception:
            # every rank raised at the same publish, so closing (a collective) is safe on all of them
            self.close()
            raise
        self.in_tab = self.heap_data.p2p_table(self.inbuf)
        self.tmp_tab = self.heap_data.p2p_table(self.tmp)
        self.flag_tab = self.heap_flag.p2p_table(self.flags)

    def _alloc_local(self):
        """A subclass's own (local) allocations, made where a failure is voted with the heaps' publish."""

    def close(self):
        for h in self._heaps:
            h.close()
