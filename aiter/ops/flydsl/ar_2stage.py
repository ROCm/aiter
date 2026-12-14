# SPDX-License-Identifier: MIT
"""Host side of the exact two-stage all-reduce: IPC buffers, flags and launches. Kernel: kernels/comm/ar_2stage.py."""

import flydsl.compiler as flyc
import torch

from aiter.ops.flydsl.kernels.comm.ar_2stage import (
    FLAG_WORDS,
    WORLD,
    build,
)
from aiter.ops.flydsl.kernels.tensor_shim import current_stream_arg


class FlyAR2Stage:
    """IPC buffers (registered input, tmp, flags) on a symmetric heap and the launch, one per (group, max size)."""

    def __init__(
        self, group, device, rank, max_numel, world=WORLD, data_mem="finegrained"
    ):
        from aiter.ops.flydsl.communication_ops_host_utils import IpcSymmetricHeap

        self.rank = int(rank)
        self.device = device
        self.max_numel = int(max_numel)
        self.world = int(world)
        assert 2 <= self.world <= WORLD, "the flag layout has TP8 slots"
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

    def all_reduce(self, inp, out, nwg, nwaves):
        n = inp.numel()
        assert (
            n <= self.max_numel
            and n % (self.world * 8) == 0
            and inp.dtype == torch.bfloat16
        )
        self.inbuf[:n].copy_(inp.view(-1))  # copy-in, as main's eager path
        key = (n, int(nwg), int(nwaves))
        args = (
            self.in_tab,
            self.tmp_tab,
            self.flag_tab,
            out,
            current_stream_arg(inp.device),
        )
        if (cf := self._launch.get(key)) is None:
            # compile once per geometry: a plain call of a @flyc.jit function re-traces it (ms of host time)
            cf = flyc.compile(build(n // 8, nwg, nwaves, self.rank, self.world), *args)
            self._launch[key] = cf
        else:
            cf(*args)
        return out

    def close(self):
        for h in self._heaps:
            h.close()
