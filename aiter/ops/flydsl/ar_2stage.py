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

        self.rank = int(rank)
        self.device = device
        self.max_numel = int(max_numel)
        self.world = int(world)
        if not 2 <= self.world <= WORLD:
            raise ValueError(
                f"FlyAR2Stage: world size 2..{WORLD} (the flag layout has TP8 slots), got {self.world}"
            )
        from aiter.ops.flydsl.ipc_heap import IpcHeap

        def heap(memory):
            return IpcSymmetricHeap(
                rank=rank,
                world_size=self.world,
                device=device,
                group=group,
                memory=memory,
            )

        if data_mem in ("coarse_in", "coarse"):
            # hipDeviceMallocDefault (coarse-grained, L2-cached) input buffer, as production CA's torch.empty input
            # pool; the tmp too ("coarse") or uncached like CA's meta buffer that holds its tmp ("coarse_in")
            self.heap_data = heap("finegrained")
            self.heap_data._flags = IpcHeap._HIP_DEVICE_MALLOC_DEFAULT
            self.heap_tmp = self.heap_data if data_mem == "coarse" else heap("uncached")
        else:
            self.heap_data = heap(data_mem)
            self.heap_tmp = self.heap_data
        self.heap_flag = heap("uncached")
        self.inbuf = self.heap_data.create_tensor((self.max_numel,), torch.bfloat16)
        self.tmp = self.heap_tmp.create_tensor(
            (self.max_numel // self.world + 64,), torch.bfloat16
        )
        self.flags = self.heap_flag.create_tensor((FLAG_WORDS,), torch.int32)
        self.flags.zero_()
        torch.cuda.synchronize(device)
        self._heaps = (
            [self.heap_data]
            + ([self.heap_tmp] if self.heap_tmp is not self.heap_data else [])
            + [self.heap_flag]
        )
        for h in self._heaps:
            h.publish()
        self.in_tab = self.heap_data.p2p_table(self.inbuf)
        self.tmp_tab = self.heap_tmp.p2p_table(self.tmp)
        self.flag_tab = self.heap_flag.p2p_table(self.flags)
        self._launch = {}

    def close(self):
        for h in self._heaps:
            h.close()
