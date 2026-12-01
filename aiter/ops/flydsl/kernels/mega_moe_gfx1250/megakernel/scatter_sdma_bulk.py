# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Peer-contiguous BF16 scatter with a dedicated native STREAM comm CTA.

X1 already contains the complete route-count matrix. CTA 0 derives exact S/R
runs and chunk prefixes from it, before opening the compute gates. GEMM2 only
writes local S and counts completed N slices; CTA 0 submits one contiguous put
per peer/chunk. Either CTA 0 or each GEMM2 N=0 slice fills inv. The last put
signals completion. A receiver's
last reduce CTA publishes consumed, protecting S, R and inv across replays.
"""

import os

import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from ... import communication_ops_utils as comm_ops
from ...tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor
from ..compact_plan import _wave32_inclusive_scan_i32
from ..s1f_stage1 import SCOPE_DEV, SCOPE_SYS, _rawbar, _uniform
from .protocol import (
    FLAG_STRIDE, TR_FIRST_G2, TR_ITEMS, TR_LANDED, TR_LAST_ITEM, device_fn,
)
from .scatter_sdma import _queue_probe, supports


def selected():
    value = os.environ.get("AITER_MEGAKERNEL_SDMA_LAYOUT", "chunk")
    if value not in ("chunk", "legacy"):
        raise ValueError("AITER_MEGAKERNEL_SDMA_LAYOUT must be chunk or legacy")
    return value == "chunk"


def chunk_tiles():
    value = int(os.environ.get("AITER_MEGAKERNEL_SDMA_CHUNK_MTILES", "8"))
    if not 1 <= value <= 256:
        raise ValueError("SDMA chunk needs 1..256 GEMM M tiles")
    return value


def inv_from_g2(*, default=False):
    value = os.environ.get("AITER_MEGAKERNEL_SDMA_INV_FROM_G2", str(int(default)))
    if value not in ("0", "1"):
        raise ValueError("AITER_MEGAKERNEL_SDMA_INV_FROM_G2 must be 0 or 1")
    return value == "1"


def reuse_from_x1():
    value = os.environ.get("AITER_MEGAKERNEL_SDMA_REUSE_X1", "0")
    if value not in ("0", "1"):
        raise ValueError("AITER_MEGAKERNEL_SDMA_REUSE_X1 must be 0 or 1")
    return value == "1"


def queue_count(*, default=1):
    value = int(os.environ.get("AITER_MEGAKERNEL_SDMA_QUEUES", str(default)))
    if value not in (1, 2, 4):
        raise ValueError("SDMA bulk needs 1, 2, or 4 channels per peer")
    return value


def inv_scalar_load():
    value = os.environ.get("AITER_MEGAKERNEL_SDMA_INV_SCALAR", "0")
    if value not in ("0", "1"):
        raise ValueError("AITER_MEGAKERNEL_SDMA_INV_SCALAR must be 0 or 1")
    return value == "1"


def inv_uniform_load(*, default=False):
    value = os.environ.get("AITER_MEGAKERNEL_SDMA_INV_UNIFORM", str(int(default)))
    if value not in ("0", "1"):
        raise ValueError("AITER_MEGAKERNEL_SDMA_INV_UNIFORM must be 0 or 1")
    return value == "1"


def g2_routed_first(*, default=False):
    value = os.environ.get("AITER_MEGAKERNEL_SDMA_G2_ROUTED_FIRST", str(int(default)))
    if value not in ("0", "1"):
        raise ValueError("AITER_MEGAKERNEL_SDMA_G2_ROUTED_FIRST must be 0 or 1")
    return value == "1"


def dispatch_options():
    """Optional token-wire SDMA dispatch, using queues after scatter's queues."""
    enabled = os.environ.get("AITER_MEGAKERNEL_DISPATCH_SDMA", "0")
    if enabled not in ("0", "1"):
        raise ValueError("AITER_MEGAKERNEL_DISPATCH_SDMA must be 0 or 1")
    queues = int(os.environ.get("AITER_MEGAKERNEL_DISPATCH_QUEUES", "4"))
    chunk = int(os.environ.get("AITER_MEGAKERNEL_DISPATCH_CHUNK_ROWS", "256"))
    batch = int(os.environ.get("AITER_MEGAKERNEL_DISPATCH_BATCH", "1"))
    if queues not in (1, 2, 4) or not 16 <= chunk <= 8192 or not 1 <= batch <= 32:
        raise ValueError("dispatch needs 1/2/4 queues, 16..8192 rows, and batch 1..32")
    return enabled == "1", queues, chunk, batch


def dispatch_addresses(*, default=False):
    value = os.environ.get("AITER_MEGAKERNEL_SDMA_ADDRPREP", str(int(default)))
    if value not in ("0", "1"):
        raise ValueError("AITER_MEGAKERNEL_SDMA_ADDRPREP must be 0 or 1")
    return value == "1"


def bulk_options(*, production=False):
    """Resolve the same options for resource allocation and kernel compilation.

    The accepted M128 profile defaults to direct inv, four SDMA queues, uniform
    inv loads, routed-first GEMM2 and prepared dispatch addresses. Other profiles
    keep their previous defaults; explicit tuning overrides remain available.
    """
    dispatch, queues, chunk, batch = dispatch_options()
    inv_g2 = inv_from_g2(default=production)
    inv_scalar = inv_scalar_load()
    return (
        chunk_tiles(), inv_g2, reuse_from_x1(),
        queue_count(default=4 if production else 1), inv_scalar,
        inv_uniform_load(default=production and not inv_scalar),
        g2_routed_first(default=production), dispatch, queues, chunk, batch,
        dispatch_addresses(default=production and inv_g2 and not dispatch),
    )


class BulkLayout:
    """One symmetric window, with identical capacities/offsets on every rank.

    S has the dispatch's maximum row capacity, so it cannot overflow on a
    valid receive bound. R holds at most this origin's max_tok*topk routes.
    Byte products and window offsets are 64-bit: S may exceed 4 GiB. TDM's
    row indices are i32, just as in the existing large peer-VA scatter.
    """

    def __init__(self, *, npes, epr, send_rows, recv_rows, hidden, mt_cap, chunk,
                  inv_g2=False, reuse_x1=False, queues=1, inv_scalar=False,
                  inv_uniform=False, g2_routed_first=False, dispatch=False,
                  dispatch_queues=4, input_chunk_rows=256, input_batch=1,
                  max_tokens=0, topk=0, wire_row_bytes=0, addrprep=False):
        self.npes, self.epr = int(npes), int(epr)
        self.send_rows, self.recv_rows = int(send_rows), int(recv_rows)
        self.row_bytes, self.mt_cap = int(hidden) * 2, int(mt_cap)
        self.chunk = int(chunk)
        self.inv_g2 = bool(inv_g2)
        self.reuse_x1 = bool(reuse_x1)
        self.queues = int(queues)
        self.inv_scalar = bool(inv_scalar)
        self.inv_uniform = bool(inv_uniform)
        self.g2_routed_first = bool(g2_routed_first)
        if self.inv_scalar and self.inv_uniform:
            raise ValueError("SDMA inv scalar and uniform modes are mutually exclusive")
        if self.queues not in (1, 2, 4):
            raise ValueError("SDMA bulk needs 1, 2, or 4 channels per peer")
        self.dispatch = bool(dispatch)
        self.addrprep = bool(addrprep)
        if self.addrprep and (not self.inv_g2 or self.dispatch):
            raise ValueError("dispatch address preparation requires TDM dispatch and direct inv")
        self.dispatch_queues = int(dispatch_queues) if self.dispatch else 0
        # Both submit_input and comm_role are called by CTA0, in that order.
        # No two workgroups reserve/write these shared FIFO queues concurrently.
        if self.dispatch_queues > self.queues:
            raise ValueError("Shared input queues must fit inside the scatter queue bank")
        self.total_queues = self.queues
        if self.total_queues > 8:
            raise ValueError("MORI supports at most eight channels per ordered peer pair")
        self.max_tokens, self.topk = int(max_tokens), int(topk)
        self.wire_row_bytes = int(wire_row_bytes)
        self.input_chunk_rows, self.input_batch = int(input_chunk_rows), int(input_batch)
        if self.dispatch and (self.max_tokens < 1 or self.topk < 1 or self.wire_row_bytes < 1):
            raise ValueError("SDMA dispatch needs nonempty token/route/wire capacities")
        self.input_chunks = ((self.max_tokens + self.input_chunk_rows - 1)
                             // self.input_chunk_rows) if self.dispatch else 0
        self.input_signals = tuple(2 * int(q == 0) + max(
            0, (self.input_chunks - q + self.dispatch_queues - 1) // self.dispatch_queues)
            for q in range(self.dispatch_queues))
        self.nchunks = (self.mt_cap + self.chunk - 1) // self.chunk

        def align(n):
            return (n + 127) // 128 * 128

        self.off_s = 0
        self.off_r = self.send_rows * self.row_bytes
        self.off_inv = align(self.off_r + self.recv_rows * self.row_bytes)
        self.off_idx = align(self.off_inv + self.recv_rows * 4)
        self.off_seg = align(self.off_idx + self.send_rows * 4)
        self.off_cursor = align(self.off_seg + self.npes * self.epr * 4)
        self.off_tiles = align(self.off_cursor + 3 * self.npes * 4)
        self.off_ready = align(self.off_tiles + (self.mt_cap + 1) * self.npes * 4)
        self.off_done = align(self.off_ready + self.nchunks * 128)
        self.off_fin = self.off_done + self.npes * 128
        self.off_sig = self.off_fin + 128
        # Disjoint receive scratch and immutable zero-copy sources for dummy
        # completions, one dword per sender/queue in each half.
        self.sig_half_bytes = self.npes * self.total_queues * 4
        self.total_bytes = self.off_sig + max(128, align(2 * self.sig_half_bytes))
        self.off_sbase = align(self.total_bytes)
        self.off_ibase = align(self.off_sbase + self.npes * self.epr * 4)
        if self.addrprep:
            self.total_bytes = align(self.off_ibase + self.npes * self.epr * 4)
        self.metadata_end = self.total_bytes
        if self.dispatch:
            self.off_input_epoch = align(self.total_bytes)
            self.off_input_meta_ready = self.off_input_epoch + 128
            self.off_input_ready = self.off_input_meta_ready + self.npes * 128
            self.metadata_end = align(self.off_input_ready + self.npes * self.input_chunks * 4)
            self.input_wts_stride = self.max_tokens * self.topk * 4
            self.input_send_stride = self.epr * self.max_tokens * 4
            self.input_wire_stride = self.max_tokens * self.wire_row_bytes
            self.off_input_wts = self.metadata_end
            self.off_input_send = align(self.off_input_wts + self.npes * self.input_wts_stride)
            self.off_input_recv = align(self.off_input_send + self.npes * self.input_send_stride)
            self.off_input_wire = align(self.off_input_recv + self.npes * self.input_send_stride)
            self.total_bytes = self.off_input_wire + self.npes * self.input_wire_stride


class BulkSdmaScatter:
    """Own per-peer SDMA channels and an S/R/inv window outside capture."""

    mode = 2

    def __init__(self, device, config, rows, tile):
        import socket

        import torch
        import torch.distributed as dist
        from mori.cco import CCODevCommRequirements, Communicator, GDA_CONNECTION_NONE

        if os.environ.get("MORI_ENABLE_SDMA", "0") != "1":
            raise ValueError("SDMA scatter requires MORI_ENABLE_SDMA=1")
        if not dist.is_initialized():
            raise RuntimeError("SDMA scatter requires an initialized torch.distributed group")
        rank, npes = config.rank, config.world_size
        if dist.get_rank() != rank or dist.get_world_size() != npes:
            raise ValueError("SDMA scatter requires the default group to match the EP ranks")
        self.comm = None
        self.dev_comm = self.mem = self.window = None
        self.device, self._connected = device, False
        production = tile["tile_m"] == 128 and supports(config, tile, 512, True)
        (chunk, inv_g2, reuse_x1, queues, inv_scalar, inv_uniform, routed_first,
         input_enabled, input_queues, input_chunk, input_batch, addrprep) = bulk_options(
            production=production
        )
        self.layout = BulkLayout(
            npes=npes, epr=config.experts_per_rank,
            send_rows=rows,
            recv_rows=config.geometry.max_tokens_per_rank * config.topk,
            hidden=config.hidden_dim, mt_cap=rows // tile["tile_m"],
            chunk=chunk, inv_g2=inv_g2, reuse_x1=reuse_x1, queues=queues,
            inv_scalar=inv_scalar, inv_uniform=inv_uniform,
            g2_routed_first=routed_first, addrprep=addrprep,
            dispatch=input_enabled, dispatch_queues=input_queues,
            input_chunk_rows=input_chunk, input_batch=input_batch,
            max_tokens=config.geometry.max_tokens_per_rank, topk=config.topk,
            wire_row_bytes=(config.hidden_dim // 2 + config.hidden_dim // 32 + 127) // 128 * 128,
        )

        hosts = [None] * npes
        dist.all_gather_object(hosts, socket.gethostname())
        if len(set(hosts)) != 1:
            raise ValueError("SDMA scatter requires all EP ranks on one host")
        uid = [Communicator.get_unique_id() if rank == 0 else None]
        dist.broadcast_object_list(uid, src=0)
        # Like PR #7196, S/R owns a separate symmetric heap. A valid compact
        # receive capacity can require more than the main arena's 4 GiB slot.
        # CCO rounds per_rank_vmm to 4 GiB; this profile therefore gets 8 GiB.
        per_rank_vmm = max(
            Communicator.DEFAULT_PER_RANK_VMM, self.layout.total_bytes + (256 << 20)
        )
        error = None
        try:
            self.comm = Communicator.init(npes, rank, uid[0], per_rank_vmm=per_rank_vmm)
            self.mem = self.comm.alloc_mem(self.layout.total_bytes)
        except Exception as exc:
            error = f"rank {rank}: {type(exc).__name__}: {exc}"
        # alloc_mem is local, but register_window is collective. Report local
        # allocation failures before a healthy peer enters that collective.
        self._check_errors(error, npes)
        error = None
        try:
            self.window = self.comm.register_window(self.mem.ptr, self.mem.size)
            # Payload is overwritten before it is read. Only protocol metadata
            # needs initialization; avoid clearing multi-GiB payload arenas.
            class MetadataView:
                __cuda_array_interface__ = {
                    "shape": (self.layout.metadata_end - self.layout.off_inv,),
                    "typestr": "|u1",
                    "data": (self.mem.ptr + self.layout.off_inv, False),
                    "version": 3,
                }

            torch.as_tensor(MetadataView(), device=device).zero_()
            reqs = CCODevCommRequirements()
            reqs.gda_connection_type = GDA_CONNECTION_NONE
            reqs.gda_signal_count = reqs.gda_counter_count = 0
            reqs.sdma_queue_count = self.layout.total_queues
            self.dev_comm = self.comm.create_dev_comm(reqs)
            if self.dev_comm.lsa_size != npes or self.dev_comm.lsa_rank != rank:
                raise ValueError("SDMA scatter requires all peers in one LSA domain")
            slots = torch.empty(npes * self.layout.total_queues, dtype=torch.int64, device=device)
            _queue_probe(npes, self.layout.total_queues)(
                self.dev_comm.ptr, slots.data_ptr(),
                fx.Stream(torch.cuda.current_stream(device)),
            )
            torch.cuda.synchronize(device)
            values = slots.cpu().view(npes, self.layout.total_queues).tolist()
            if any(not v for pe, row in enumerate(values) if pe != rank for v in row):
                raise RuntimeError("MORI did not materialize all requested SDMA queues")
        except Exception as exc:
            error = f"rank {rank}: {type(exc).__name__}: {exc}"
        self._check_errors(error, npes)
        self.comm.barrier()
        self._connected = True

    def _check_errors(self, error, npes):
        import torch.distributed as dist

        errors = [None] * npes
        dist.all_gather_object(errors, error)
        errors = [item for item in errors if item is not None]
        if errors:
            # Construction failed before a kernel can read this window. Do
            # not enter the normal close barrier on only the failing ranks.
            self._release()
            raise RuntimeError("; ".join(errors))

    def _release(self):
        if self.comm is not None:
            self.comm.destroy()
            self.comm = None
        self.dev_comm = self.window = self.mem = None
        self._connected = False

    def close(self):
        """Collective: release only after every peer's final reduce is done."""
        import torch

        if self.comm is None:
            return
        if self._connected:
            # A finished reduce waited for every sender's last FIFO signal,
            # so this also covers independent SDMA engines' source reads.
            torch.cuda.synchronize(self.device)
            self.comm.barrier()
        self._release()


@device_fn
def bind(kc, holder, window_handle, dev_comm):
    """Bind shared-window views and the GEMM2 row-address callback."""
    lay, rank = kc.BULK_LAY, kc.rank
    win = cco.CachedWindow(window_handle)
    win_base, win_stride = win.base, win.stride
    local = win.base + fx.Int64(rank) * win.stride
    seg = ptr_buf_tensor(local + fx.Int64(lay.off_seg), fx.Int32)
    cursor = ptr_buf_tensor(local + fx.Int64(lay.off_cursor), fx.Int32)
    tiles = ptr_buf_tensor(local + fx.Int64(lay.off_tiles), fx.Int32)
    idx = ptr_buf_tensor(local + fx.Int64(lay.off_idx), fx.Int32)
    inv = ptr_buf_tensor(local + fx.Int64(lay.off_inv), fx.Int32)
    meta2_holder, dest_stride, epr = kc.meta2_holder, kc.DEST_STRIDE, kc.EPR

    def index(sorted_row, destination):
        srow = destination
        if const_expr(not lay.addrprep):
            peer = destination // fx.Int32(dest_stride)
            peer = fx.Int32(((peer >= fx.Int32(0)) & (peer < fx.Int32(lay.npes))).select(
                peer, fx.Int32(0)))
            expert = meta2_holder[0][0]
            delta = fx.Int32(buf_copy_load(seg, peer * fx.Int32(epr) + expert,
                                          cache_modifier=SCOPE_DEV))
            srow = sorted_row + delta
        return srow

    def store_index(srow, destination):
        if const_expr(lay.inv_g2):
            peer = destination // fx.Int32(dest_stride)
            send_base = fx.Int32(buf_copy_load(cursor, peer, cache_modifier=SCOPE_DEV))
            land = fx.Int32(buf_copy_load(cursor, peer + fx.Int32(2 * lay.npes),
                                         cache_modifier=SCOPE_DEV))
            remote_row = fx.Int32(lay.send_rows) + land + srow - send_base
            # Keep the callback's result in one SSA scope; a branch-local
            # value cannot escape the nested runtime branch during tracing.
            landed = fx.Int32((peer == fx.Int32(rank)).select(srow, remote_row))
            comm_ops.store_i32_global_system_monotonic(
                win_base + fx.Int64(peer) * win_stride + fx.Int64(lay.off_inv)
                + fx.Int64(destination % fx.Int32(dest_stride)) * fx.Int64(4), landed)
        else:
            buf_copy_store(idx, srow, destination % fx.Int32(dest_stride),
                           cache_modifier=SCOPE_SYS)

    holder[0] = {"send": local + fx.Int64(lay.off_s),
                 "send_rows": lay.send_rows, "row_elems": kc.H,
                 "index": index, "store_index": store_index,
                 "inv_from_dispatch": lay.addrprep}
    kc.bulk_window, kc.bulk_local, kc.bulk_dev_comm = window_handle, local, dev_comm
    kc.bulk_win_base, kc.bulk_win_stride = win.base, win.stride
    kc.bulk_seg, kc.bulk_cursor, kc.bulk_tiles = seg, cursor, tiles
    kc.bulk_idx, kc.bulk_inv = idx, inv
    if const_expr(lay.addrprep):
        kc.bulk_sbase = ptr_buf_tensor(local + fx.Int64(lay.off_sbase), fx.Int32)
        kc.bulk_ibase = ptr_buf_tensor(local + fx.Int64(lay.off_ibase), fx.Int32)


@device_fn
def wait_reusable(kc):
    """CTA 0: retain the existing previous-phase S/R/inv protection."""
    lay, local, phase = kc.BULK_LAY, kc.bulk_local, kc.bulk_phase
    lane, peer = kc.lane, kc.wave
    spin_end, alive, spin_fail = kc.spin_end, kc.alive, kc.spin_fail
    if const_expr(not lay.reuse_x1):
        # Prior consumed also covers the SDMA source reads: every receiver
        # waited for this sender's last FIFO signal before publishing done.
        if lane == fx.Int32(0):
            done_addr = local + fx.Int64(lay.off_done) + fx.Int64(peer) * fx.Int64(128)
            done = fx.Int64(comm_ops.load_i64_acquire(done_addr))
            end, live = spin_end(), fx.Int32(1)
            while (done < phase - fx.Int64(1)) & (live != fx.Int32(0)):
                rocdl.s_sleep(1)
                done = fx.Int64(comm_ops.load_i64_acquire(done_addr))
                live = alive(end)
            if done < phase - fx.Int64(1):
                spin_fail(6)
    # Under the serialized native-call contract, current X1 tags arrive only
    # after every origin's preceding kernel returned. Its reduce waited for
    # all incoming SDMA signals. The complete current X1 matrix therefore
    # protects previous S/R/inv too, without another per-grid done counter.
    _rawbar()


@device_fn
def prepare_dispatch_addresses(kc):
    """CTA 0: this origin's final S/inv segment bases, before GATE_R.

    Each wave owns one destination. X1 supplies all source counts, while
    send-list order inside a segment is unchanged. No numerical work or
    output-ready gate is moved, and the original S/R reuse guard runs first.
    """
    wait_reusable(kc)
    lay, rank, dest, lane = kc.BULK_LAY, kc.rank, kc.wave, kc.lane
    npes, epr, ech, segs, l_m = kc.npes, kc.EPR, kc.EPR_CH, kc.SEGS_PAD, kc.l_m
    send_base, land = fx.Int32(0), fx.Int32(0)
    for ch in range_constexpr(ech):
        e = lane + fx.Int32(ch * 32)
        valid = e < fx.Int32(epr)
        s_sum, r_sum = fx.Int32(0), fx.Int32(0)
        for src in range_constexpr(rank):
            n = fx.Int32(comm_ops.load_i32_lds(fx.Int64(
                l_m + (fx.Int32(src * segs) + dest * fx.Int32(epr) + e) * 4)))
            s_sum = s_sum + fx.Int32(valid.select(n, fx.Int32(0)))
        for d in range_constexpr(npes):
            n = fx.Int32(comm_ops.load_i32_lds(fx.Int64(
                l_m + (fx.Int32(rank * segs + d * epr) + e) * 4)))
            keep = valid & (dest > fx.Int32(d)) & (fx.Int32(rank) != fx.Int32(d))
            r_sum = r_sum + fx.Int32(keep.select(n, fx.Int32(0)))
        s_incl = _wave32_inclusive_scan_i32(s_sum, lane)
        r_incl = _wave32_inclusive_scan_i32(r_sum, lane)
        send_base = send_base + _uniform(rocdl.readlane(T.i32, arith.unwrap(s_incl), 31))
        land = land + _uniform(rocdl.readlane(T.i32, arith.unwrap(r_incl), 31))
    carry = fx.Int32(0)
    for ch in range_constexpr(ech):
        e = lane + fx.Int32(ch * 32)
        valid = e < fx.Int32(epr)
        count = fx.Int32(comm_ops.load_i32_lds(fx.Int64(
            l_m + (fx.Int32(rank * segs) + dest * fx.Int32(epr) + e) * 4)))
        count = fx.Int32(valid.select(count, fx.Int32(0)))
        incl = _wave32_inclusive_scan_i32(count, lane) + carry
        prefix = incl - count
        carry = _uniform(rocdl.readlane(T.i32, arith.unwrap(incl), 31))
        if valid:
            sbase = send_base + prefix
            ibase = fx.Int32((dest == fx.Int32(rank)).select(
                sbase, fx.Int32(lay.send_rows) + land + prefix))
            key = dest * fx.Int32(epr) + e
            buf_copy_store(kc.bulk_sbase, key, sbase, cache_modifier=SCOPE_DEV)
            buf_copy_store(kc.bulk_ibase, key, ibase, cache_modifier=SCOPE_DEV)
    # Stores return done at their specified scope (CDNA5 ISA 4.1). Every
    # wave retires before CTA 0 can publish the existing producer gate.
    rocdl.s_wait_storecnt(0)
    _rawbar()


@device_fn
def plan_layout(kc):
    """CTA 0: derive exact peer runs and M-boundary prefixes from X1 in LDS."""
    lay, local = kc.BULK_LAY, kc.bulk_local
    tid, lane, peer, rank = kc.tid, kc.lane, kc.wave, kc.rank
    npes, epr, ech, tm = kc.npes, kc.EPR, kc.EPR_CH, kc.TM
    l_m, l_st, l_scan, bc = kc.l_m, kc.l_st, kc.l_scan, kc.bc
    segs, cap = kc.SEGS_PAD, kc.i32_rows
    seg, cursor, tiles = kc.bulk_seg, kc.bulk_cursor, kc.bulk_tiles

    def lds(addr):
        return fx.Int32(comm_ops.load_i32_lds(fx.Int64(addr)))

    if const_expr(not lay.addrprep):
        wait_reusable(kc)
    else:
        # The address-table preparation already executed the same guard.
        _rawbar()

    carry = fx.Int32(0)
    for ch in range_constexpr(ech):
        e = lane + fx.Int32(ch * 32)
        count = lds(l_m + (peer * fx.Int32(segs) + fx.Int32(rank * epr) + e) * 4)
        count = fx.Int32((e < fx.Int32(epr)).select(count, fx.Int32(0)))
        incl = _wave32_inclusive_scan_i32(count, lane) + carry
        carry = _uniform(rocdl.readlane(T.i32, arith.unwrap(incl), 31))
    if lane == fx.Int32(0):
        comm_ops.store_i32_lds(fx.Int64(l_scan + peer * fx.Int32(4)), carry)
    _rawbar()
    send_base, total_send = fx.Int32(0), fx.Int32(0)
    for p in range_constexpr(npes):
        count = lds(l_scan + fx.Int32(p * 4))
        send_base = send_base + fx.Int32((peer > fx.Int32(p)).select(count, fx.Int32(0)))
        total_send = total_send + count
    if (tid == fx.Int32(0)) & (total_send > fx.Int32(lay.send_rows)):
        comm_ops._device_trap()

    # R on origin peer excludes its self run, which is read from its own S.
    land_sum = fx.Int32(0)
    for ch in range_constexpr(ech):
        e = lane + fx.Int32(ch * 32)
        for d in range_constexpr(rank):
            count = lds(l_m + (peer * fx.Int32(segs) + fx.Int32(d * epr) + e) * 4)
            keep = (peer != fx.Int32(d)) & (e < fx.Int32(epr))
            land_sum = land_sum + fx.Int32(keep.select(count, fx.Int32(0)))
    land_incl = _wave32_inclusive_scan_i32(land_sum, lane)
    land = _uniform(rocdl.readlane(T.i32, arith.unwrap(land_incl), 31))
    if lane == fx.Int32(0):
        buf_copy_store(cursor, peer, send_base, cache_modifier=SCOPE_DEV)
        buf_copy_store(cursor, peer + fx.Int32(npes), carry, cache_modifier=SCOPE_DEV)
        buf_copy_store(cursor, peer + fx.Int32(2 * npes), land, cache_modifier=SCOPE_DEV)

    carry = fx.Int32(0)
    for ch in range_constexpr(ech):
        e = lane + fx.Int32(ch * 32)
        count = lds(l_m + (peer * fx.Int32(segs) + fx.Int32(rank * epr) + e) * 4)
        valid = e < fx.Int32(epr)
        count = fx.Int32(valid.select(count, fx.Int32(0)))
        incl = _wave32_inclusive_scan_i32(count, lane) + carry
        packed_before = incl - count
        carry = _uniform(rocdl.readlane(T.i32, arith.unwrap(incl), 31))
        if valid:
            raw_base = lds(l_st + e * fx.Int32(4))
            source_before, total = fx.Int32(0), fx.Int32(0)
            for src in range_constexpr(npes):
                n = lds(l_m + (fx.Int32(src * segs + rank * epr) + e) * 4)
                source_before = source_before + fx.Int32((peer > fx.Int32(src)).select(n, fx.Int32(0)))
                total = total + n
            source_start = raw_base + source_before
            buf_copy_store(seg, peer * fx.Int32(epr) + e,
                           send_base + packed_before - source_start,
                           cache_modifier=SCOPE_DEV)
            m0 = raw_base // fx.Int32(tm)
            m1 = m0 + (total + fx.Int32(tm - 1)) // fx.Int32(tm)
            for m in range(m0, m1):
                n = m * fx.Int32(tm) - source_start
                n = fx.Int32((n < fx.Int32(0)).select(fx.Int32(0), n))
                n = fx.Int32((n > count).select(count, n))
                buf_copy_store(tiles, m * fx.Int32(npes) + peer,
                               packed_before + n, cache_modifier=SCOPE_DEV)
    n_mt = _uniform(lds(bc + fx.Int32(8)))
    if lane == fx.Int32(0):
        buf_copy_store(tiles, n_mt * fx.Int32(npes) + peer, carry, cache_modifier=SCOPE_DEV)
    ready = ptr_buf_tensor(local + fx.Int64(lay.off_ready), fx.Int32)
    for c in range(tid, lay.nchunks, 128):
        buf_copy_store(ready, c * fx.Int32(32), fx.Int32(0), cache_modifier=SCOPE_DEV)
    rocdl.s_wait_storecnt(0)
    _rawbar()


@device_fn
def publish_tile(kc, m):
    """The GEMM task already retired every wave's local S/idx writes."""
    lay, local, is_t0 = kc.BULK_LAY, kc.bulk_local, kc.is_t0
    if is_t0:
        comm_ops.atomic_add_agent(
            local + fx.Int64(lay.off_ready) + fx.Int64(m // fx.Int32(lay.chunk)) * fx.Int64(128),
            fx.Int32(1),
        )


@device_fn
def comm_role(kc, n_mt):
    """CTA 0: four peer waves, one lane/queue issuer for each remote peer."""
    lay, local = kc.BULK_LAY, kc.bulk_local
    peer, rank, npes, lane, tid = kc.wave, kc.rank, kc.npes, kc.lane, kc.tid
    cursor, tiles, idx = kc.bulk_cursor, kc.bulk_tiles, kc.bulk_idx
    base, stride = kc.bulk_win_base, kc.bulk_win_stride
    win = cco.Window(kc.bulk_window)
    sdma = cco.DevComm(kc.bulk_dev_comm).sdma()
    phase, gen, nt2 = kc.bulk_phase, kc.gen, kc.NT2
    spin_end, alive, spin_fail = kc.spin_end, kc.alive, kc.spin_fail
    TRACE, stamp = kc.TRACE, kc.stamp
    peer_va, off_ctl, cf_off = kc.peer_va, kc.off_ctl, kc.CF_OFF
    send_base = fx.Int32(buf_copy_load(cursor, peer, cache_modifier=SCOPE_DEV))
    land = fx.Int32(buf_copy_load(cursor, peer + fx.Int32(2 * npes), cache_modifier=SCOPE_DEV))
    nchunks = (n_mt + fx.Int32(lay.chunk - 1)) // fx.Int32(lay.chunk)
    last_nonempty = fx.Int32(0)

    def put(lo, hi, signal):
        sdma.put(
            peer, win,
            fx.Int64(lay.off_r) + fx.Int64(land + lo) * fx.Int64(lay.row_bytes),
            win, fx.Int64(lay.off_s) + fx.Int64(send_base + lo) * fx.Int64(lay.row_bytes),
            fx.Int64(hi - lo) * fx.Int64(lay.row_bytes), lane,
            coop=cco.CoopScope.THREAD, local_signal=False, remote_signal=signal,
        )

    for c in range(nchunks):
        m0 = c * fx.Int32(lay.chunk)
        m1 = m0 + fx.Int32(lay.chunk)
        m1 = fx.Int32((m1 > n_mt).select(n_mt, m1))
        if tid == fx.Int32(0):
            addr = local + fx.Int64(lay.off_ready) + fx.Int64(c) * fx.Int64(128)
            goal = (m1 - m0) * fx.Int32(nt2)
            cur = fx.Int32(comm_ops.load_i32_global_agent(addr))
            end, live = spin_end(), fx.Int32(1)
            while (cur < goal) & (live != fx.Int32(0)):
                rocdl.s_sleep(1)
                cur = fx.Int32(comm_ops.load_i32_global_agent(addr))
                live = alive(end)
            if cur < goal:
                spin_fail(4)
            comm_ops.fence_agent_acquire()
        _rawbar()
        if const_expr(TRACE):
            # CTA 0 has no GEMM items or producer role, so its slots 24/25
            # can hold the first/last chunk-ready times without a new buffer.
            if c == fx.Int32(0):
                stamp(TR_ITEMS)
            if c == nchunks - fx.Int32(1):
                stamp(TR_LAST_ITEM)
        lo = fx.Int32(buf_copy_load(tiles, m0 * fx.Int32(npes) + peer, cache_modifier=SCOPE_DEV))
        hi = fx.Int32(buf_copy_load(tiles, m1 * fx.Int32(npes) + peer, cache_modifier=SCOPE_DEV))
        if const_expr(not lay.inv_g2):
            inv_base = base + fx.Int64(peer) * stride + fx.Int64(lay.off_inv)
            # Load a batch before issuing its stores, hiding idx load latency.
            for start in range(lo + lane * fx.Int32(8), hi, 32 * 8):
                slots = []
                for u in range_constexpr(8):
                    row = start + fx.Int32(u)
                    safe = fx.Int32((row < hi).select(row, lo))
                    slots.append(fx.Int32(buf_copy_load(idx, send_base + safe, cache_modifier=SCOPE_SYS)))
                for u in range_constexpr(8):
                    row = start + fx.Int32(u)
                    landed = fx.Int32((peer == fx.Int32(rank)).select(
                        send_base + row, fx.Int32(lay.send_rows) + land + row))
                    if row < hi:
                        comm_ops.store_i32_global_system_monotonic(
                            inv_base + fx.Int64(slots[u]) * fx.Int64(4), landed)
        rocdl.s_wait_storecnt(0)
        # On c3-2 KFD recommends every engine for each peer link (0xffff).
        # MORI anvil assigns channel q to engines[q % count]. One lane per
        # channel submits disjoint contiguous row stripes, without sharing
        # a queue reservation between independent compute workgroups.
        span = hi - lo
        stripe_lo = lo + span * lane // fx.Int32(lay.queues)
        stripe_hi = lo + span * (lane + fx.Int32(1)) // fx.Int32(lay.queues)
        if (lane < fx.Int32(lay.queues)) & (peer != fx.Int32(rank)) & (stripe_hi > stripe_lo):
            # MORI's signal option is constexpr; keep True/False in separate
            # traced branches, rather than passing a runtime fx.Boolean.
            if c == nchunks - fx.Int32(1):
                put(stripe_lo, stripe_hi, True)
            else:
                put(stripe_lo, stripe_hi, False)
        last_nonempty = fx.Int32((stripe_hi > stripe_lo).select(fx.Int32(1), fx.Int32(0)))
    if (lane < fx.Int32(lay.queues)) & (peer != fx.Int32(rank)) & (last_nonempty == fx.Int32(0)):
        sdma.put(peer, win,
                 fx.Int64(lay.off_sig) + fx.Int64(fx.Int32(rank * lay.queues) + lane) * fx.Int64(4),
                 win, fx.Int64(lay.off_sig + lay.sig_half_bytes)
                 + fx.Int64(peer * fx.Int32(lay.queues) + lane) * fx.Int64(4),
                 fx.Int64(4), lane, coop=cco.CoopScope.THREAD,
                 local_signal=False, remote_signal=True)
    rocdl.s_wait_storecnt(0)
    if lane == fx.Int32(0):
        comm_ops.store_i32_global_system_monotonic(
            peer_va(peer, off_ctl) + fx.Int64(cf_off + rank * FLAG_STRIDE), gen)
    if const_expr(TRACE):
        # The timestamp must cover all four peer waves, not only wave 0
        # (which is the self peer on rank 0). No barrier is added when off.
        rocdl.s_wait_storecnt(0)
        _rawbar()
    stamp(5)


@device_fn
def wait_signals(kc):
    """Called by CTA 0's flag-polling wave before it opens the reduce gates."""
    lane, rank, npes, phase = kc.lane, kc.rank, kc.npes, kc.bulk_phase
    TRACE, stamp = kc.TRACE, kc.stamp
    sdma = cco.DevComm(kc.bulk_dev_comm).sdma()
    if const_expr(TRACE):
        # CTA 0's slots 26/27 bracket all incoming SDMA completion waits.
        stamp(TR_FIRST_G2)
    if (lane < fx.Int32(npes)) & (lane != fx.Int32(rank)):
        # Each queue has its own monotonic counter. A last-chunk or dummy
        # signal is sent on every queue, including an empty final stripe.
        for q in range_constexpr(kc.BULK_LAY.queues):
            # Every launch contributes its input signals, then exactly one
            # last-chunk/dummy scatter signal, on each shared queue.
            per_call = 1 + (kc.BULK_LAY.input_signals[q]
                            if q < kc.BULK_LAY.dispatch_queues else 0)
            sdma.wait_signal(lane, q, phase * fx.Int64(per_call))
    if const_expr(kc.BULK_LAY.dispatch):
        from .dispatch_sdma import wait_all_input

        # Include chunks not referenced by any route: SDMA must finish every
        # old source read before the next epoch is allowed to quantize.
        wait_all_input(kc)
    comm_ops.fence_system_acquire()
    if const_expr(TRACE):
        stamp(TR_LANDED)


@device_fn
def consumed(kc):
    """After every reduce CTA's last load, the last one publishes consumed."""
    lay, local, phase, grid = kc.BULK_LAY, kc.bulk_local, kc.bulk_phase, kc.G
    tid, wave, lane, rank, npes = kc.tid, kc.wave, kc.lane, kc.rank, kc.npes
    base, stride = kc.bulk_win_base, kc.bulk_win_stride
    rocdl.s_wait_loadcnt(0)
    rocdl.s_wait_storecnt(0)
    _rawbar()
    if const_expr(not lay.reuse_x1 or lay.dispatch):
        if wave == fx.Int32(0):
            old = fx.Int32(0)
            if tid == fx.Int32(0):
                old = fx.Int32(comm_ops.atomic_add_agent(local + fx.Int64(lay.off_fin), fx.Int32(1)))
            old = _uniform(rocdl.readlane(T.i32, arith.unwrap(old), 0))
            if old == fx.Int32(grid - 1):
                if lane == fx.Int32(0):
                    comm_ops.atomic_add_agent(local + fx.Int64(lay.off_fin), fx.Int32(-grid))
                if lane < fx.Int32(npes):
                    comm_ops.store_i64_global_system(
                        base + fx.Int64(lane) * stride + fx.Int64(lay.off_done + rank * 128), phase)
