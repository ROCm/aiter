# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# fmt: off

import collections

import torch
import torch.distributed as dist

from . import common, decode, entry, sdma, xfer

_AR_SENTINEL_I32 = common.AR_SENTINEL - (1 << 32)

DecodeH = collections.namedtuple("DecodeH", "heap land exit ltab xtab gpar dpar")
DecodeEntry = collections.namedtuple("DecodeEntry", "heap flags etab ecnt pcnt")
StreamAR = collections.namedtuple("StreamAR", "heap land box ptab xtab lpar upar")


class Comm:
    def __init__(self, group, cpu_group, device):
        self._own_cpu_group = None
        if cpu_group is None:
            ranks = dist.get_process_group_ranks(group) if group is not None else list(range(dist.get_world_size()))
            cpu_group = self._own_cpu_group = dist.new_group(ranks=ranks, backend="gloo")
        self.group, self.cpu_group, self.device = group, cpu_group, device

    def close(self):
        if self._own_cpu_group is not None:
            dist.barrier(group=self._own_cpu_group)
            dist.destroy_process_group(self._own_cpu_group)
            self._own_cpu_group = None


_SHARED: dict = {}


def acquire(key, make):
    if key not in _SHARED:
        _SHARED[key] = [make(), 0]
    _SHARED[key][1] += 1
    return _SHARED[key][0]


def release(key):
    held = _SHARED.get(key)
    if held is not None:
        held[1] -= 1
        if held[1] <= 0:
            del _SHARED[key]
            held[0].close()


def _table(heap, *bufs):
    return torch.stack([heap.p2p_table(t) for t in bufs]).view(torch.int32)


class Workspace:
    def __init__(self, comm, rank, world, H, m_max, sdma_engines=None):
        self.comm, self.rank, self.world = comm, rank, world
        self.H, self.m_max, self.sdma_engines = H, m_max, sdma_engines
        self.qheap = self.qinbox = self.qflags = self.qtab = self.qepoch = None
        self.gheap = self.gland = self.gflags = self.gcnt = self.gtab = self.gepoch = None
        self.glheap = self.grows = self.growb = self.gsdma = self.gcheap = None
        self.gpheap = self.gpush = self.gptab = self.gstage = None
        self.hheap = self.hland = self.htab = None
        self.xheap = self.xrow = self.xneed = self.xstage = self.xtab = self.xperm = None
        self.dh, self.dentry, self.har = {}, {}, {}

    def _heap(self, *bufs, memory="uncached"):
        from ...communication_ops_host_utils import IpcSymmetricHeap

        with torch.cuda.device(self.comm.device):
            capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            raise RuntimeError(
                "MegaMoeTPGfx942: this batch's first use of a workspace buffer (collective, synchronizing) is inside "
                "CUDA graph capture; run the batch size eagerly first (prepare(), or the warm-up before capture)"
            )
        heap = IpcSymmetricHeap(rank=self.rank, world_size=self.world, device=self.comm.device,
                                group=self.comm.cpu_group, memory=memory)
        made, error = [], None
        try:
            made = [heap.create_tensor(shape, dtype) for shape, dtype, _ in bufs]
            for t, (_, _, fill) in zip(made, bufs):
                if fill is not None:
                    t.fill_(fill)
            torch.cuda.synchronize(self.comm.device)
        except Exception as exc:  # noqa: BLE001
            error = exc
        heap.publish(error)
        return heap, made

    def add_entry(self):
        if self.qinbox is not None:
            return
        nbytes = entry.ag_inbox_bytes(self.H, self.m_max)
        assert nbytes < 2**31, nbytes
        flag_words = (entry.ag_entry_flag_words(self.world),)
        heap, (inbox, flags) = self._heap(((nbytes,), torch.uint8, None), (flag_words, torch.int32, 0))
        self.qtab = _table(heap, inbox, flags)
        self.qepoch = torch.zeros(entry.AG_EPOCH_WORDS, dtype=torch.int32, device=self.comm.device)
        self.qheap, self.qinbox, self.qflags = heap, inbox, flags

    def add_dhsplit(self, mode, topk, inter):
        dest, words = (mode, topk, inter), decode.fused_h_landing_words(topk, inter, self.world)
        if dest in self.dh:
            assert self.dh[dest].land.numel() == words, (self.dh[dest].land.numel(), words)
            return self.dh[dest]
        xwords = decode.fused_h_exit_words(self.H, self.world)
        heap, (land, xslots) = self._heap(
            ((words,), torch.int32, decode.SENTINEL), ((xwords,), torch.int32, decode.SENTINEL)
        )
        dev = self.comm.device
        g, d = (torch.zeros(n, dtype=torch.int32, device=dev) for n in decode.fused_parity_words(topk, inter, self.H))
        tabs = (heap.p2p_table(t).view(torch.int32) for t in (land, xslots))
        self.dh[dest] = DecodeH(heap, land, xslots, *tabs, g, d)
        return self.dh[dest]

    def add_decode_entry(self, topk, inter):
        key = (topk, inter)
        dh = self.add_dhsplit("ag_rs", topk, inter)
        if key not in self.dentry:
            heap, (flags,) = self._heap(((decode.FUSED_FLAG_BYTES // 4,), torch.int32, 0))
            etab = torch.stack([self.qtab.view(torch.int64)[0], heap.p2p_table(flags)]).view(torch.int32)
            dev, words = self.comm.device, decode.fused_entry_words(topk, inter, self.world)
            cnt = (torch.zeros(n, dtype=torch.int32, device=dev) for n in words)
            self.dentry[key] = DecodeEntry(heap, flags, etab, *cnt)
        return dh, self.dentry[key]

    def add_stream_ar(self, topk, inter, rows, rowb, units):
        key = (topk, inter)
        if key in self.har:
            har = self.har[key]
            assert har.land.shape == (2, self.world, rows * rowb), (har.land.shape, rows, rowb)
            assert har.upar.numel() == units, (har.upar.numel(), units)
            return har
        heap, (land, box) = self._heap(
            ((2 * self.world * rows * rowb // 4,), torch.int32, _AR_SENTINEL_I32),
            ((xfer.cat_inbox_words(units, self.world, xfer.cat_unit_cols(self.H // self.world)),), torch.int32, -1),
        )
        dev, slot = self.comm.device, rows * rowb
        bases = heap.p2p_table(land)
        ptab = torch.zeros(common.ar_ptab_words(self.world) // 2, dtype=torch.int64, device=dev)
        for k in range(self.world - 1):
            ptab[k] = bases[(self.rank + 1 + k) % self.world] + self.rank * slot
        xtab = heap.p2p_table(box).view(torch.int32)
        lpar, upar = torch.zeros(2, dtype=torch.int32, device=dev), torch.zeros(units, dtype=torch.int32, device=dev)
        land = land.view(torch.uint8).view(2, self.world, slot)
        self.har[key] = StreamAR(heap, land, box, ptab.view(torch.int32), xtab, lpar, upar)
        return self.har[key]

    def add_xag(self):
        if self.gheap is not None:
            return
        i32, dev = torch.int32, self.comm.device
        heap, (flags,) = self._heap(((xfer.flag_words(self.world),), i32, 0))
        ftab = heap.p2p_table(flags)
        self.gheap, self.gflags = heap, flags
        self.gtab = torch.stack([torch.zeros_like(ftab), ftab]).view(i32)
        self.gepoch = torch.zeros(1, dtype=i32, device=dev)
        ids = [None] * self.world
        dist.all_gather_object(ids, sdma.kfd_gpu_id(dev.index), group=self.comm.cpu_group)
        peers = [ids[(self.rank + 1 + k) % self.world] for k in range(self.world - 1)]
        self.gsdma = sdma.SdmaQueues(dev, sdma.push_engines(ids[self.rank], peers, self.sdma_engines))
        torch.cuda.synchronize(dev)
        dist.barrier(group=self.comm.cpu_group)

    def add_gcnt(self, words):
        if self.gcnt is not None:
            assert self.gcnt.numel() >= words, (self.gcnt.numel(), words)
            return
        self.gcheap, (self.gcnt,) = self._heap(((words,), torch.int32, 0))

    def add_midag(self, rows, rowb):
        if self.gland is not None:
            assert self.grows >= rows and self.growb >= rowb, (self.grows, rows, self.growb, rowb)
            return
        self.add_xag()
        self.add_gcnt(xfer.CH_MAX + rows // xfer.ROWS)
        heap, (land,) = self._heap(((self.world, rows, rowb), torch.uint8, 0))
        table = heap.p2p_table(land)
        self.gtab.view(torch.int64)[0].copy_(table)
        if self.gptab is not None:
            self.gptab.view(torch.int64)[0].copy_(table)
        self.glheap, self.gland = heap, land
        self.grows, self.growb = rows, rowb
        torch.cuda.synchronize(self.comm.device)
        dist.barrier(group=self.comm.cpu_group)

    def add_push(self, nbytes):
        if self.gpush is not None:
            assert self.gpush.shape[1] >= nbytes, (self.gpush.shape, nbytes)
            return
        heap, (push, stage) = self._heap(
            ((self.world, nbytes), torch.uint8, None), ((self.world * nbytes // 2,), torch.bfloat16, None)
        )
        self.gpheap, self.gpush, self.gstage = heap, push, stage
        ptab, ftab = heap.p2p_table(push), self.gheap.p2p_table(self.gflags)
        land = self.glheap.p2p_table(self.gland) if self.gland is not None else torch.zeros_like(ptab)
        self.gptab = torch.stack([land, ptab, ftab]).view(torch.int32)

    def add_hland(self, nbytes):
        if self.hland is not None:
            assert self.hland.shape[1] >= nbytes, (self.hland.shape, nbytes)
            return
        heap, (land,) = self._heap(((self.world, nbytes), torch.uint8, 0), memory="finegrained")
        self.hheap, self.hland = heap, land
        self.htab = torch.stack([heap.p2p_table(land), self.gheap.p2p_table(self.gflags)]).view(torch.int32)

    def add_xorder(self, experts):
        if self.xheap is not None:
            assert self.xneed.shape[1] == experts, (self.xneed.shape, experts)
            return
        heap, (xrow, xneed, xstage) = self._heap(
            ((self.m_max,), torch.int32, 0),
            ((self.world, experts), torch.int32, 0),
            ((self.m_max // self.world, self.H), torch.uint8, None),
        )
        self.xheap, self.xrow, self.xneed, self.xstage = heap, xrow, xneed, xstage
        self.xtab = _table(heap, xrow, xneed)
        self.xperm = torch.empty((self.m_max // self.world,), dtype=torch.int64, device=self.comm.device)

    def entry_views(self, M, width):
        inbox, xs0 = self.qinbox, M * self.H
        ids0 = xs0 + M * 4
        tw0 = ids0 + M * width * 4
        return (
            inbox[:xs0].view(torch.float8_e4m3fnuz).view(M, self.H),
            inbox[xs0:ids0].view(torch.float32),
            inbox[ids0:tw0].view(torch.int32).view(M, width),
            inbox[tw0 : tw0 + M * width * 4].view(torch.float32).view(M, width),
        )

    def reset(self):
        torch.cuda.synchronize(self.comm.device)
        dist.barrier(group=self.comm.cpu_group)
        for dh in self.dh.values():
            dh.land.fill_(decode.SENTINEL)
            dh.exit.fill_(decode.SENTINEL)
            dh.gpar.zero_()
            dh.dpar.zero_()
        for e in self.dentry.values():
            for t in (e.flags, e.ecnt, e.pcnt):
                t.zero_()
        for har in self.har.values():
            har.land.view(torch.int32).fill_(_AR_SENTINEL_I32)
            har.box.fill_(-1)
            har.lpar.zero_()
            har.upar.zero_()
        for t in (self.qflags, self.qepoch, self.gflags, self.gepoch, self.gcnt):
            if t is not None:
                t.zero_()
        torch.cuda.synchronize(self.comm.device)
        dist.barrier(group=self.comm.cpu_group)

    def close(self):
        for state in (*self.dh.values(), *self.dentry.values(), *self.har.values()):
            state.heap.close()
        for heap in (self.qheap, self.gpheap, self.xheap):
            if heap is not None:
                heap.close()
        if self.gheap is not None:
            torch.cuda.synchronize(self.comm.device)
            dist.barrier(group=self.comm.cpu_group)
            self.gsdma.close()
            for heap in (self.glheap, self.gcheap, self.gheap, self.hheap):
                if heap is not None:
                    heap.close()
