# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Puts with arrival counters for sequence-parallel attention (host side; the kernels are in
kernels/comm/arrival_put.py).

``SdmaGather``: the K/V all-gather of one host. A symmetric arena holds every rank's gathered
K and V, [H, R * SL, D] each, optionally double-buffered. Slot 0 holds the rank's own chunk and
slots 1..R-1 the other ranks' chunks in rank order (``slot_rank``), so the last rank's chunk,
which carries any trailing sequence padding, ends the remote segment on every other rank.
``put`` sends this rank's chunk to every peer, K then V for each head, on queue h % NQ. Head h
from peer p has landed once ``counter[p][h % NQ] >= base + 2 * (h // NQ + 1)``. Any head count
works: queues without a head in the last round put padding instead (see arrival_put.py).

``SdmaPieceGather``: the same all-gather for operands whose own chunk and receive buffer differ
in layout, the block-scaled MHA v4 recipes: named arena regions (send and receive, per buffer)
and a table of per-head pieces, each one put, so head h has landed once the counters reach
``base + len(pieces) * (h // NQ + 1)``.

``SdmaExchange`` and ``RdmaExchange``: the Q / partial-output exchange between the R ranks of a
Q group (the ranks with the same index in each node of the grid), over SDMA (one host) or RDMA
(MORI GDA, across hosts). ``put_q`` sends this rank's Q chunk (and its scales, for a
block-scaled recipe) to every peer as ``puts`` puts per head, so the K/V gather's arrival rule
holds; ``put_o`` returns the partial O and LSE of each visiting Q, one put each per head.

The caller must keep a peer from overwriting a buffer that this rank still reads. The SDMA
classes need MORI_ENABLE_SDMA=1 and HSA_ENABLE_IPC_MODE_LEGACY=1 in the environment.
"""

import itertools
import os
import socket
import time
import zlib

import torch
import torch.distributed as dist

from aiter.ops.communication import SdmaComm, _mori_env

from .kernels.comm.arrival_put import (
    PAD_BYTES,
    build_gda_head_put_kernel,
    build_gda_slots_kernel,
    build_kv_put_kernel,
    build_sdma_head_put_kernel,
    build_sdma_slots_kernel,
    rounds,
)
from .kernels.tensor_shim import _run_compiled

__all__ = ["RdmaExchange", "SdmaExchange", "SdmaGather", "SdmaPieceGather"]


class _ArrivalPeers:
    """Arrival-counter access: a subclass sets R, rank, NQ, dev, dc and calls _init_counters
    once its device communicator exists."""

    def _init_counters(self, build_slots):
        self.slots = torch.zeros(self.R * self.NQ, dtype=torch.int64, device=self.dev)
        self._ctr = torch.zeros(self.R * self.NQ, dtype=torch.int32, device=self.dev)
        self._read_args = (self.dc, self.slots.data_ptr(), self._ctr.data_ptr())
        self._read = build_slots(self.R, self.NQ)
        _run_compiled(self._read, *self._read_args, torch.cuda.current_stream())
        others = [p for p in range(self.R) if p != self.rank]
        # The counter addresses of every other sender: the list that an arrival wait polls.
        self.wait_addrs = (
            self.slots.view(self.R, self.NQ)[others].reshape(-1).contiguous()
        )

    def counters(self):
        """This rank's arrival counters, [R, NQ] by sender (own row unused)."""
        _run_compiled(self._read, *self._read_args, torch.cuda.current_stream())
        torch.cuda.synchronize()
        return self._ctr.view(self.R, self.NQ).clone()

    def _settled_base(self, timeout_s=2.0):
        """The common counter value once the puts in flight (compiling a put launches it once)
        have landed."""
        others = [p for p in range(self.R) if p != self.rank]
        last, since = None, time.monotonic()
        deadline = since + timeout_s
        while time.monotonic() < deadline:
            c = self.counters()[others]
            if (
                last is not None
                and torch.equal(c, last)
                and time.monotonic() - since > 0.05
            ):
                break
            if last is None or not torch.equal(c, last):
                last, since = c, time.monotonic()
            time.sleep(0.005)
        if not bool((last == last.flatten()[0]).all()):
            raise RuntimeError(f"uneven arrival counters after setup: {last.tolist()}")
        return int(last.flatten()[0].item())


class SdmaGather(_ArrivalPeers):
    """K/V all-gather over SDMA between the ranks of `group` (one host).

    heads, local_seq, head_dim: the per-rank K/V chunk [heads, local_seq, head_dim].
    num_queues: SDMA queues per peer.
    buffers: receive buffers (2 for double buffering; ``flip`` moves to the next).
    """

    def __init__(
        self,
        heads,
        local_seq,
        head_dim=128,
        num_queues=8,
        group=None,
        dtype=torch.bfloat16,
        buffers=1,
    ):
        self.R = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.H, self.SL, self.D, self.NQ = heads, local_seq, head_dim, num_queues
        self.S = self.R * local_seq
        if (self.R - 1) * num_queues > 64:
            raise ValueError(
                f"{num_queues} queues to {self.R - 1} peers is not supported"
            )
        self.group = group
        self.dtype = dtype
        esize = torch.empty(0, dtype=dtype).element_size()
        nbytes = heads * self.S * head_dim * esize
        sd = self.sd = SdmaComm(group=group, num_queues=num_queues)
        for b in range(buffers):
            sd.reserve(f"k{b}", nbytes)
            sd.reserve(f"v{b}", nbytes)
        sd.reserve("pad", PAD_BYTES)
        sd.commit()
        self.dev = sd.device
        self.buffers, self.cur = buffers, 0
        self.k_bufs = [
            sd.view(f"k{b}", (heads, self.S, head_dim), dtype) for b in range(buffers)
        ]
        self.v_bufs = [
            sd.view(f"v{b}", (heads, self.S, head_dim), dtype) for b in range(buffers)
        ]
        self.dc = int(sd.dev_comm.ptr)
        self.puts_per_queue = 2 * rounds(heads, num_queues)
        self._init_counters(build_sdma_slots_kernel)

        self._put = build_kv_put_kernel(
            self.R, num_queues, heads, local_seq, head_dim, esize
        )
        self._put_args = [
            (
                self.dc,
                int(sd.bases.data_ptr()),
                int(sd.base),
                int(sd.offset(f"k{b}")),
                int(sd.offset(f"v{b}")),
                int(sd.offset("pad")),
                self.rank,
            )
            for b in range(buffers)
        ]
        _run_compiled(self._put, *self._put_args[0], torch.cuda.current_stream())
        dist.barrier(group=group)
        self.sig_base = self._settled_base()
        dist.barrier(group=group)
        self.err = torch.zeros(1, dtype=torch.int32, device=self.dev)

    def slot_rank(self, j):
        """The rank whose chunk slot ``j`` of this rank's receive buffer holds."""
        if j == 0:
            return self.rank
        return j - 1 if j <= self.rank else j

    @property
    def k_recv(self):
        return self.k_bufs[self.cur]

    @property
    def v_recv(self):
        return self.v_bufs[self.cur]

    def flip(self):
        """Move to the next receive buffer: the next put goes there."""
        self.cur = (self.cur + 1) % self.buffers

    def own_k(self):
        return self.k_recv[:, : self.SL]

    def own_v(self):
        return self.v_recv[:, : self.SL]

    def put(self):
        """Send slot 0 of the current buffer to every peer, on the current stream."""
        _run_compiled(self._put, *self._put_args[self.cur], torch.cuda.current_stream())
        self.sig_base += self.puts_per_queue

    def close(self):
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        self.sd.close()


class SdmaPieceGather(_ArrivalPeers):
    """All-gather of per-head pieces over SDMA between the ranks of `group` (one host).

    regions: {name: bytes}, carved once per buffer and zeroed, so that reads past a region's
        end stay in mapped, zeroed memory.
    pieces(offsets): the piece table of one buffer (see build_sdma_head_put_kernel), given the
        arena offset of each of its regions by name; every head's pieces are puts in order.
    buffers: copies of every region (2 for double buffering; ``flip`` moves to the next).
    """

    def __init__(
        self, heads, regions, pieces, num_queues=8, group=None, buffers=2, name="kv"
    ):
        self.R = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.H, self.NQ = heads, num_queues
        if (self.R - 1) * num_queues > 64:
            raise ValueError(
                f"{num_queues} queues to {self.R - 1} peers is not supported"
            )
        self.group = group
        sd = self.sd = SdmaComm(group=group, num_queues=num_queues)
        for b in range(buffers):
            for region, nbytes in regions.items():
                sd.reserve(f"{region}{b}", nbytes)
        sd.reserve("pad", PAD_BYTES)
        sd.commit()
        self.dev = sd.device
        self.buffers, self.cur = buffers, 0
        self._views = [
            {r: sd.view(f"{r}{b}", (n,), torch.uint8) for r, n in regions.items()}
            for b in range(buffers)
        ]
        for views in self._views:
            for view in views.values():
                view.zero_()
        self.dc = int(sd.dev_comm.ptr)
        tables = [
            pieces({r: int(sd.offset(f"{r}{b}")) for r in regions})
            for b in range(buffers)
        ]
        self.puts_per_head = len(tables[0])
        self.puts_per_queue = self.puts_per_head * rounds(heads, num_queues)
        self._init_counters(build_sdma_slots_kernel)
        tag = zlib.crc32(repr((self.R, num_queues, heads, tables)).encode())
        self._puts = [
            build_sdma_head_put_kernel(
                self.R,
                num_queues,
                heads,
                table,
                int(sd.offset("pad")),
                f"arrival_sdma_{name}{b}_{tag:08x}",
            )
            for b, table in enumerate(tables)
        ]
        self._args = (self.dc, int(sd.bases.data_ptr()), int(sd.base), self.rank)
        for launch in self._puts:
            _run_compiled(launch, *self._args, torch.cuda.current_stream())
        dist.barrier(group=group)
        self.sig_base = self._settled_base()
        dist.barrier(group=group)
        self.err = torch.zeros(1, dtype=torch.int32, device=self.dev)

    def region(self, name, buffer=None):
        """Region `name` of the current buffer (or of `buffer`), as uint8."""
        return self._views[self.cur if buffer is None else buffer][name]

    def flip(self):
        """Move to the next buffer: the next put goes there."""
        self.cur = (self.cur + 1) % self.buffers

    def put(self):
        """Put the current buffer's pieces to every peer, on the current stream."""
        _run_compiled(self._puts[self.cur], *self._args, torch.cuda.current_stream())
        self.sig_base += self.puts_per_queue

    def close(self):
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        self.sd.close()


def _split(nbytes, parts, align=256):
    """`parts` (offset, size) ranges covering nbytes, cut at multiples of `align`."""
    cuts = [0] + [nbytes * i // parts // align * align for i in range(1, parts)]
    cuts.append(nbytes)
    if any(b <= a for a, b in itertools.pairwise(cuts)):
        raise ValueError(f"cannot split {nbytes} bytes into {parts} puts")
    return [(a, b - a) for a, b in itertools.pairwise(cuts)]


class _Exchange(_ArrivalPeers):
    """Q / partial-output exchange between the R ranks of a Q group. Arena (single
    buffered; the caller orders reuse):
    q_send [H, SL, D]: this rank's Q, head-major, for put_q.
    q_recv [H, (R-1)*SL, D]: the other ranks' Q chunks; slot s is the s-th other rank.
    q_parts replaces the bf16 Q with named parts, each [H, SL, row] / [H, (R-1)*SL, row] as
        {name}_send / {name}_recv: (name, row elements, dtype), the data first. put_q splits
        the data into puts - (parts - 1) puts per head and puts every other part whole.
    send_o [H, (R-1)*SL, D], send_lse [H, (R-1)*SL]: the partials of the visiting Q, as in
        q_recv; tokens [i*SL, (i+1)*SL) of each head go back to the i-th other rank.
    all_o [2+R-1, H, SL, D], all_lse [2+R-1, H, SL]: two local partials, then the partial each
        other rank computed for this rank's Q (slot 2+s).

    A subclass allocates the arena (_alloc returns each region's offset in it), sets dev and dc,
    and builds its put kernels from the piece tables (_build_put)."""

    def __init__(
        self,
        heads,
        local_seq,
        head_dim=128,
        num_queues=8,
        group=None,
        q_parts=None,
        puts=2,
    ):
        self.R = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.H, self.SL, self.D, self.NQ = heads, local_seq, head_dim, num_queues
        n = self.R - 1
        if n * num_queues > 64:
            raise ValueError(f"{num_queues} queues to {n} peers is not supported")
        self.group = group
        H, SL, D = heads, local_seq, head_dim
        bf, f32 = torch.bfloat16, torch.float32
        q_parts = q_parts or (("q", D, bf),)
        if puts < len(q_parts):
            raise ValueError(
                f"{len(q_parts)} Q parts need at least as many puts, not {puts}"
            )
        shapes = {}
        for name, width, dt in q_parts:
            shapes[f"{name}_send"] = ((H, SL, width), dt)
            shapes[f"{name}_recv"] = ((H, n * SL, width), dt)
        shapes.update(
            {
                "send_o": ((H, n * SL, D), bf),
                "send_lse": ((H, n * SL), f32),
                "all_o": ((2 + n, H, SL, D), bf),
                "all_lse": ((2 + n, H, SL), f32),
                "pad": ((PAD_BYTES,), torch.uint8),
            }
        )
        off = self._alloc(shapes)
        row, lrow = SL * D * 2, SL * 4
        q_pieces = []
        for i, (name, width, dt) in enumerate(q_parts):
            block = SL * width * dt.itemsize
            q_pieces += [
                (
                    off[f"{name}_send"] + start,
                    block,
                    0,
                    off[f"{name}_recv"] + start,
                    n * block,
                    block,
                    size,
                )
                for start, size in _split(
                    block, puts - len(q_parts) + 1 if i == 0 else 1
                )
            ]
        o_pieces = [
            (
                off["send_o"],
                n * row,
                row,
                off["all_o"] + 2 * H * row,
                row,
                H * row,
                row,
            ),
            (
                off["send_lse"],
                n * lrow,
                lrow,
                off["all_lse"] + 2 * H * lrow,
                lrow,
                H * lrow,
                lrow,
            ),
        ]
        self._q_per_queue = len(q_pieces) * rounds(heads, num_queues)
        self._o_per_queue = len(o_pieces) * rounds(heads, num_queues)
        q_tag = "_".join(f"{name}{width}" for name, width, _ in q_parts)
        self._put_q = self._build_put(
            q_pieces, off["pad"], f"q_r{self.R}_h{H}_s{SL}_d{D}_{q_tag}_p{puts}"
        )
        self._put_o = self._build_put(
            o_pieces, off["pad"], f"o_r{self.R}_h{H}_s{SL}_d{D}"
        )
        for launch in (self._put_q, self._put_o):
            _run_compiled(launch, *self._args, torch.cuda.current_stream())
        dist.barrier(group=group)
        self.sig_base = self._settled_base()
        dist.barrier(group=group)

    def put_q(self):
        """Send q_send to every other rank; returns the arrival base its wait uses."""
        before = self.sig_base
        _run_compiled(self._put_q, *self._args, torch.cuda.current_stream())
        self.sig_base += self._q_per_queue
        return before

    def put_o(self):
        """Send send_o / send_lse to their ranks; returns the counter value that marks the
        return of every other rank's partial for this rank's Q."""
        _run_compiled(self._put_o, *self._args, torch.cuda.current_stream())
        self.sig_base += self._o_per_queue
        return self.sig_base


class SdmaExchange(_Exchange):
    """The Q group's exchange over SDMA (every rank of the group on one host)."""

    def _alloc(self, shapes):
        sd = self.sd = SdmaComm(group=self.group, num_queues=self.NQ)
        for name, (shape, dt) in shapes.items():
            sd.reserve(name, torch.Size(shape).numel() * dt.itemsize)
        sd.commit()
        self.dev = sd.device
        for name, (shape, dt) in shapes.items():
            setattr(self, name, sd.view(name, shape, dt))
        self.dc = int(sd.dev_comm.ptr)
        self._init_counters(build_sdma_slots_kernel)
        self._args = (self.dc, int(sd.bases.data_ptr()), int(sd.base), self.rank)
        return {name: sd.offset(name) for name in shapes}

    def _build_put(self, pieces, pad_off, name):
        return build_sdma_head_put_kernel(
            self.R, self.NQ, self.H, pieces, pad_off, f"arrival_sdma_{name}"
        )

    def close(self):
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        self.sd.close()


def gda_connection(group, connection=None):
    """MORI GDA connection type: `connection` or AITER_ARRIVAL_GDA_CONNECTION ("full" or
    "crossnode"), else CROSSNODE when every rank of `group` is on its own host and FULL (QPs to
    same-host peers too, through the NIC) otherwise."""
    with _mori_env():
        from mori.cco import GDA_CONNECTION_CROSSNODE, GDA_CONNECTION_FULL

    kinds = {"full": GDA_CONNECTION_FULL, "crossnode": GDA_CONNECTION_CROSSNODE}
    connection = connection or os.environ.get("AITER_ARRIVAL_GDA_CONNECTION")
    if connection:
        return kinds[connection.lower()]
    hosts = [None] * dist.get_world_size(group)
    dist.all_gather_object(hosts, socket.gethostname(), group=group)
    return (
        GDA_CONNECTION_CROSSNODE
        if len(set(hosts)) == len(hosts)
        else GDA_CONNECTION_FULL
    )


class RdmaExchange(_Exchange):
    """The Q group's exchange over RDMA (MORI GDA): the arena is one MORI window, registered with
    the NIC, and each put is an RDMA write plus a remote signal increment. `connection` as in
    gda_connection."""

    def __init__(
        self,
        heads,
        local_seq,
        head_dim=128,
        num_queues=8,
        group=None,
        q_parts=None,
        puts=2,
        connection=None,
    ):
        self._connection = connection
        super().__init__(heads, local_seq, head_dim, num_queues, group, q_parts, puts)

    def _alloc(self, shapes):
        with _mori_env():
            from mori.cco import CCODevCommRequirements, Communicator
            from mori.tensor_utils import from_gpu_ptr

        align = 4096
        offsets, total = {}, 0
        for name, (shape, dt) in shapes.items():
            offsets[name] = total
            total += -(-torch.Size(shape).numel() * dt.itemsize // align) * align
        conn = gda_connection(self.group, self._connection)
        self.dev = torch.device("cuda", torch.cuda.current_device())

        uid = [Communicator.get_unique_id() if self.rank == 0 else None]
        src0 = dist.get_global_rank(self.group, 0) if self.group else 0
        dist.broadcast_object_list(uid, src=src0, group=self.group)
        err = ""
        try:
            self.comm = Communicator.init(
                self.R,
                self.rank,
                uid[0],
                per_rank_vmm=max(1 << 30, -(-total // (1 << 30)) << 30),
            )
            self.mem = self.comm.alloc_mem(total)
            self.win = self.comm.register_window(self.mem.ptr, total)
            reqs = CCODevCommRequirements()
            reqs.gda_connection_type = conn
            reqs.gda_context_count = self.NQ
            reqs.gda_signal_count = self.R * self.NQ
            reqs.gda_counter_count = 0
            reqs.sdma_queue_count = 0
            self.dev_comm = self.comm.create_dev_comm(reqs)
        except Exception as exc:  # noqa: BLE001 (reported on every rank below)
            err = f"{type(exc).__name__}: {exc}"
        errs = [None] * self.R
        dist.all_gather_object(errs, err, group=self.group)
        bad = {r: e for r, e in enumerate(errs) if e}
        if bad:
            raise RuntimeError(f"RdmaExchange: MORI GDA setup failed on ranks {bad}")

        storage = from_gpu_ptr(self.mem.ptr, (total,), torch.uint8)
        storage.zero_()
        for name, (shape, dt) in shapes.items():
            n = torch.Size(shape).numel() * dt.itemsize
            setattr(
                self,
                name,
                storage[offsets[name] : offsets[name] + n].view(dt).view(shape),
            )
        self.dc = int(self.dev_comm.ptr)
        self._init_counters(build_gda_slots_kernel)
        torch.cuda.synchronize()
        ok = [None] * self.R
        dist.all_gather_object(ok, bool(self.slots[0] != 0), group=self.group)
        if not all(ok):
            bad = [r for r, o in enumerate(ok) if not o]
            raise RuntimeError(
                f"RdmaExchange: MORI created no GDA signals on ranks {bad} "
                "(no usable RDMA NIC?)"
            )
        self._args = (self.dc, int(self.win.handle), self.rank)
        dist.barrier(group=self.group)
        return offsets

    def _build_put(self, pieces, pad_off, name):
        return build_gda_head_put_kernel(
            self.R, self.NQ, self.H, pieces, pad_off, f"arrival_rdma_{name}"
        )

    def close(self):
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        # Window, then its memory; the dev comm goes with the communicator (closing it first
        # aborts MORI's teardown).
        try:
            self.win.close()
            self.mem.close()
        finally:
            self.comm.destroy()
