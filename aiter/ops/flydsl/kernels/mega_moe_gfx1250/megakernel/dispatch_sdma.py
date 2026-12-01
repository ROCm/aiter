# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Token-deduplicated SDMA input COPY with receiver-side local TDM gather.

Input and scatter share CTA0-owned FIFO queues. Per-queue i64 completion
counts include all input signals plus one final scatter signal per call;
unused/tail chunks also signal. Outgoing quiet and the next complete X1
matrix protect source and receive-window reuse across calls.
"""

import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import ballot
from flydsl.expr.typing import T

from ... import communication_ops_utils as comm_ops
from ..s1f_stage1 import _rawbar, _uniform
from .protocol import device_fn


@device_fn
def epoch_gate(kc):
    """Before any quant write, retire all previous input/scatter source reads."""
    lay, local, phase = kc.BULK_LAY, kc.bulk_local, kc.bulk_phase
    gen, bid, lane, peer = kc.gen, kc.bid, kc.lane, kc.wave
    end, alive, fail = kc.spin_end, kc.alive, kc.spin_fail
    if bid == fx.Int32(0):
        if lane == fx.Int32(0):
            address = local + fx.Int64(lay.off_done) + fx.Int64(peer) * 128
            limit, live = end(), fx.Int32(1)
            done = fx.Int64(comm_ops.load_i64_acquire(address))
            while (done < phase - fx.Int64(1)) & (live != fx.Int32(0)):
                rocdl.s_sleep(1)
                done = fx.Int64(comm_ops.load_i64_acquire(address))
                live = alive(limit)
            if done < phase - fx.Int64(1):
                fail(6)
        _rawbar()
        if kc.is_t0:
            comm_ops.store_i32_global_agent_release(local + fx.Int64(lay.off_input_epoch), gen)
    else:
        if lane == fx.Int32(0):
            address = local + fx.Int64(lay.off_input_epoch)
            limit, live = end(), fx.Int32(1)
            ready = fx.Int32(comm_ops.load_i32_global_agent(address))
            while (ready != gen) & (live != fx.Int32(0)):
                rocdl.s_sleep(1)
                ready = fx.Int32(comm_ops.load_i32_global_agent(address))
                live = alive(limit)
            if ready != gen:
                fail(6)
        comm_ops.fence_agent_acquire()
        _rawbar()


@device_fn
def submit_input(kc):
    """CTA 0: one wave per peer, one lane per input queue; no chunk quiet."""
    lay, local = kc.BULK_LAY, kc.bulk_local
    rank, peer, lane, gen = kc.rank, kc.wave, kc.lane, kc.gen
    sdma = cco.DevComm(kc.bulk_dev_comm).sdma()
    win = cco.Window(kc.bulk_window)
    # QDONE was acquired after every source store retired. Publish those
    # local writes to the independent SDMA engines before ringing doorbells.
    comm_ops.fence_agent_acquire()
    comm_ops.fence_system_release()
    if peer == fx.Int32(rank):
        if lane == fx.Int32(0):
            comm_ops.store_i32_global_agent_release(
                local + fx.Int64(lay.off_input_meta_ready + rank * 128), gen)
        for c in range(lane, lay.input_chunks, 32):
            comm_ops.store_i32_global_agent_release(
                local + fx.Int64(lay.off_input_ready)
                + fx.Int64(fx.Int32(rank * lay.input_chunks) + c) * 4, gen)
    else:
        if lane < fx.Int32(lay.dispatch_queues):
            qid = lane
            if lane == fx.Int32(0):
                sdma.put(peer, win, fx.Int64(lay.off_input_recv + rank * lay.input_send_stride),
                         win, fx.Int64(lay.off_input_send)
                         + fx.Int64(peer) * fx.Int64(lay.input_send_stride),
                         fx.Int64(lay.input_send_stride), qid,
                         coop=cco.CoopScope.THREAD, local_signal=False,
                         remote_signal=True, aggregate=True)
                sdma.put(peer, win, fx.Int64(lay.off_input_wts + rank * lay.input_wts_stride),
                         win, fx.Int64(lay.off_input_wts + rank * lay.input_wts_stride),
                         fx.Int64(lay.input_wts_stride), qid,
                         coop=cco.CoopScope.THREAD, local_signal=False,
                         remote_signal=True, aggregate=True)
                sdma.commit(peer, qid, coop=cco.CoopScope.THREAD)
            pending = fx.Int32(0)
            for c in range(lane, lay.input_chunks, lay.dispatch_queues):
                lo = c * fx.Int32(lay.input_chunk_rows)
                hi = lo + fx.Int32(lay.input_chunk_rows)
                hi = fx.Int32((hi > kc.tok).select(kc.tok, hi))
                if hi > lo:
                    offset = fx.Int64(lay.off_input_wire + rank * lay.input_wire_stride)
                    offset = offset + fx.Int64(lo) * fx.Int64(lay.wire_row_bytes)
                    sdma.put(peer, win, offset, win, offset,
                             fx.Int64(hi - lo) * fx.Int64(lay.wire_row_bytes), qid,
                             coop=cco.CoopScope.THREAD, local_signal=False,
                             remote_signal=True, aggregate=True)
                else:
                    # Fixed queue counter increments also cover an empty
                    # source/tail. Dummy source bytes are never overwritten.
                    sdma.put(peer, win, fx.Int64(lay.off_sig)
                             + fx.Int64(fx.Int32(rank * lay.total_queues) + qid) * 4,
                             win, fx.Int64(lay.off_sig + lay.sig_half_bytes)
                             + fx.Int64(peer * fx.Int32(lay.total_queues) + qid) * 4,
                             fx.Int64(4), qid, coop=cco.CoopScope.THREAD,
                             local_signal=False, remote_signal=True, aggregate=True)
                pending = pending + fx.Int32(1)
                if (pending == fx.Int32(lay.input_batch)) | (
                    c + fx.Int32(lay.dispatch_queues) >= fx.Int32(lay.input_chunks)
                ):
                    sdma.commit(peer, qid, coop=cco.CoopScope.THREAD)
                    pending = fx.Int32(0)
    rocdl.s_wait_storecnt(0)
    _rawbar()


@device_fn
def receive_progress(kc):
    """CTA 1: acquire independent queue completions and publish local gates."""
    lay, rank, source, lane = kc.BULK_LAY, kc.rank, kc.wave, kc.lane
    phase, gen, local = kc.bulk_phase, kc.gen, kc.bulk_local
    sdma = cco.DevComm(kc.bulk_dev_comm).sdma()
    if (source != fx.Int32(rank)) & (lane < fx.Int32(lay.dispatch_queues)):
        qid = lane
        per_call = fx.Int64(0)
        for q in range_constexpr(lay.dispatch_queues):
            per_call = per_call + fx.Int64((lane == fx.Int32(q)).select(
                fx.Int32(lay.input_signals[q]), fx.Int32(0)))
        # The preceding launch also emitted one final scatter signal on
        # this queue. Its ordinal cannot be mistaken for new input readiness.
        base = (phase - fx.Int64(1)) * (per_call + fx.Int64(1))
        ordinal = fx.Int64(0)
        if lane == fx.Int32(0):
            ordinal = fx.Int64(2)
            sdma.wait_signal(source, qid, base + ordinal)
            comm_ops.fence_system_acquire()
            comm_ops.store_i32_global_agent_release(
                local + fx.Int64(lay.off_input_meta_ready) + fx.Int64(source) * 128, gen)
        for c in range(lane, lay.input_chunks, lay.dispatch_queues):
            ordinal = ordinal + fx.Int64(1)
            sdma.wait_signal(source, qid, base + ordinal)
            comm_ops.fence_system_acquire()
            comm_ops.store_i32_global_agent_release(
                local + fx.Int64(lay.off_input_ready)
                + fx.Int64(source * fx.Int32(lay.input_chunks) + c) * 4, gen)
    rocdl.s_wait_storecnt(0)
    _rawbar()


@device_fn
def wait_all_input(kc):
    """Wait final counters, including wire chunks not used by an active route."""
    lay, lane, rank = kc.BULK_LAY, kc.lane, kc.rank
    sdma = cco.DevComm(kc.bulk_dev_comm).sdma()
    if (lane < fx.Int32(kc.npes)) & (lane != fx.Int32(rank)):
        for q in range_constexpr(lay.dispatch_queues):
            input_end = ((kc.bulk_phase - fx.Int64(1))
                         * fx.Int64(lay.input_signals[q] + 1)
                         + fx.Int64(lay.input_signals[q]))
            sdma.wait_signal(lane, q, input_end)
        # Before this rank's kernel returns, retire its own outgoing COPY
        # source reads too. Next quant/tally can then proceed immediately.
        # submit_input runs only after the complete current X1 matrix: every
        # peer's new X1 implies its previous serialized kernel returned, so
        # its old receive wire/weights/sendlist have also stopped being read.
        for q in range_constexpr(lay.dispatch_queues):
            sdma.quiet_queue(lane, q)


def producer_input_fields(kc):
    """W1 validates metadata and token chunks before publishing LDS records."""
    lay, local, gen = kc.BULK_LAY, kc.bulk_local, kc.gen
    alive, spin_end, spin_fail = kc.alive, kc.spin_end, kc.spin_fail

    @device_fn
    def wait_metadata(source, owned):
        safe_source = fx.Int32(owned.select(source, fx.Int32(0)))
        address = local + fx.Int64(lay.off_input_meta_ready) + fx.Int64(safe_source) * 128
        ready = fx.Int32(comm_ops.load_i32_global_agent(address))
        missing = _uniform(ballot(T.i32, owned & (ready != gen)))
        end, live = spin_end(), fx.Int32(1)
        while (missing != fx.Int32(0)) & (live != fx.Int32(0)):
            rocdl.s_sleep(1)
            ready = fx.Int32(comm_ops.load_i32_global_agent(address))
            missing = _uniform(ballot(T.i32, owned & (ready != gen)))
            live = alive(end)
        if missing != fx.Int32(0):
            spin_fail(7)
        comm_ops.fence_agent_acquire()

    @device_fn
    def wait_tokens(source, routes, nrows, owned):
        end, live = spin_end(), fx.Int32(1)
        missing = fx.Int32(1)
        while (missing != fx.Int32(0)) & (live != fx.Int32(0)):
            pending = owned != owned
            for k in range_constexpr(kc.R_RUN):
                active = owned & (fx.Int32(k) < nrows)
                chunk = routes[k] // fx.Int32(kc.K * lay.input_chunk_rows)
                index = source * fx.Int32(lay.input_chunks) + chunk
                safe = fx.Int32(active.select(index, fx.Int32(0)))
                ready = fx.Int32(comm_ops.load_i32_global_agent(
                    local + fx.Int64(lay.off_input_ready) + fx.Int64(safe) * 4))
                pending = pending | (active & (ready != gen))
            missing = _uniform(ballot(T.i32, pending))
            if missing != fx.Int32(0):
                rocdl.s_sleep(1)
            live = alive(end)
        if missing != fx.Int32(0):
            spin_fail(7)
        comm_ops.fence_agent_acquire()

    return {"INPUT_RECEIVER": True, "INPUT_WIRE_STRIDE": lay.input_wire_stride,
            "INPUT_WTS_STRIDE": lay.input_wts_stride // 4,
            "wait_metadata": wait_metadata, "wait_tokens": wait_tokens}
