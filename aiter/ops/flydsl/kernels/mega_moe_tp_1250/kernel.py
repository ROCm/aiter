# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One persistent grid from the router to the all-reduced layer output."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Constexpr
from flydsl.expr.typing import Vector as Vec

from ..gemm_common_gfx1250 import INST_PREFETCH, prefetch_kernel_code
from ..kernels_common import ceildiv
from ..mxfp4_preshuffle_gfx1250_tdm import build_gemm_a8w4_tdm_task
from ..tensor_shim import set_kernarg_preload
from . import combine, router
from . import schedule as s
from .device import (
    AGENT,
    MONO,
    place,
    publish,
    quant_block,
    read_block,
    reset,
    uniform,
    wait_ready,
    wide,
)

POINTERS = 35


def make_task(tile, arena):
    """Specialize the existing grouped GEMM for one of the four TP tasks."""
    meta, ready = [None], [None]
    wm = 2 if tile.shared else 1
    task, threads, _, _, layout = build_gemm_a8w4_tdm_task(
        K=s.HIDDEN if tile.up else s.INTER,
        tile_m=tile.m,
        tile_n=tile.n,
        tile_k=tile.k,
        m_warp=wm,
        n_warp=s.WAVES // wm // tile.split,
        out_is_f16=0,
        num_buffers=tile.depth,
        a_is_fp4=int(not tile.shared),
        n_experts=1 if tile.shared else s.EXPERTS,
        stage1_act=2 if tile.up else 0,
        has_bias=0,
        stage1_quant_out=int(tile.up),
        quant_wmma_rep=1,
        cluster_n=1,
        cluster_m=1,
        next_stage_prefetch=0,
        num_waves_per_tensor_tdm=tile.owners,
        tdm_as_in_prologue=0,
        tdm_b_th=tile.hint,
        enable_ep_scatter=0,
        ep_arena_handle=0,
        ep_combine_input_offset=0,
        ep_slot_stride_bytes=0,
        ep_destination_stride=0,
        ep_world_size=0,
        ep_quant_bits=0,
        row_major_ascale=int(tile.up),
        a_row_stride_bytes=0,
        a_scale_row_stride_bytes=0,
        lds_soa_load_interleave=0,
        rolled_drain=0,
        persistent_workers=s.CTAS,
        a_preshuffled=0,
        m_align=0,
        explicit_tile=1,
        lds_base=arena,
        a_ready=ready,
        tile_meta=meta,
        k_waves=tile.split,
        tdm_snop=1,
        tp_tile=tile,
    )
    if threads != s.THREADS or layout["arena"] > s.ARENA_BYTES:
        raise ValueError(f"TP tile does not fit the persistent grid: {tile}")

    def run(out, a, b, sa, sb, scale_out, mt, nt, expert, live, flag, target, error):
        meta[0] = (expert, live)
        ready[0] = lambda: wait_ready(flag, target, error)
        # The explicit plan replaces the psum and expert table. No bias,
        # scatter map or EP locality table is accessed on this path.
        task(
            out,
            a,
            b,
            sa,
            sb,
            a,
            a,
            scale_out,
            a,
            a,
            fx.Int32(s.MAX_TOKENS if tile.shared else s.ROWS),
            fx.Int32(2 * s.INTER if tile.up else s.HIDDEN),
            fx.Float32(7.0),
            fx.Float32(1.0),
            fx.Float32(1.0),
            mt,
            nt,
        )

    return run


@flyc.jit
def _place_routed(
    saved,
    ids,
    token,
    tid,
    hist,
    starts,
    bank,
    rows,
    a1,
    a1s,
    slot_words: Constexpr[int],
):
    """Quantize once per token and fan the result out to the four selected rows."""
    dests = starts + s.EXPERTS + 1
    owner = fx.Int32(-1)
    if tid < s.TOPK:
        slot = token * s.TOPK + tid
        expert = fx.Int32(fx.generic_load(ids + slot))
        dest = fx.Int32(-1)
        if (expert >= 0) & (expert < s.EXPERTS):
            owner = expert
            dest = fx.Int32(fx.ptr_load(starts + expert))
            if const_expr(slot_words):
                bit = fx.Int32(1) << (slot % s.WAVE)
                for word in range_constexpr(slot_words):
                    bits = fx.Int32(fx.ptr_load(hist + word * s.EXPERTS + expert))
                    mask = s.before_lane(word, slot // s.WAVE, bit)
                    dest = dest + fx.Int32(fx.math.ctpop(bits & mask))
            else:
                dest = dest + fx.Int32(
                    fx.atomic_add(bank + s.FILL + expert, fx.Int32(1), syncscope=AGENT)
                )
        fx.ptr_store(dest, dests + tid)
        fx.generic_store(rows + slot, dest)
    gpu.barrier()

    # Three waves own two full 32-value blocks per lane. No global copy
    # of an intermediate token-major quantization is necessary.
    blocks = s.HIDDEN // 64
    if tid < blocks:
        positions = [uniform(fx.ptr_load(dests + k)) for k in range_constexpr(s.TOPK)]
        for i in range_constexpr(2):
            data = [Vec(saved[i * 4 + j].load()) for j in range_constexpr(4)]
            packed, exponent = quant_block(data, False)
            for k in range_constexpr(s.TOPK):
                if positions[k] >= 0:
                    place(a1, a1s, positions[k], tid + i * blocks, packed, exponent)
    gpu.barrier()
    if owner >= 0:
        publish(bank + s.PLACED + owner)
    if tid == 0:
        publish(bank + s.ROW_READY + token)


def build(plan, tp, full):
    """Four wave32s per CTA, two CTAs per CU. All producers must be resident."""
    if tp not in (1, 4):
        raise ValueError("TP4 or a single shard required")
    if (plan.lds_bytes + 1023) // 1024 * 2 > 320:
        raise ValueError("not enough LDS for two TP workers per CU")
    up, down = plan.up, plan.down
    sup, sdown = plan.shared_up, plan.shared_down
    down_cols = plan.stripe // down.n
    dense_cols = plan.stripe // sdown.n
    if plan.stripe % down.n or plan.stripe % sdown.n or plan.stripes > s.MAX_STRIPES:
        raise ValueError("FC2 columns must partition the sender stripes")
    name = (
        f"mega_moe_tp{tp}_gfx1250_{'layer' if full else 'ar'}_n{up.n}x{down.n}_s{sup.n}x{sdown.n}"
        f"_h{plan.hist_unroll}_w{plan.slot_words}_p{plan.shared_pool}"
        f"_iod{int(up.mirror)}{int(down.mirror)}"
    )

    @flyc.jit
    def launch(
        x: fx.Pointer,
        ids: fx.Pointer,
        w1: fx.Pointer,
        w1s: fx.Pointer,
        w2: fx.Pointer,
        w2s: fx.Pointer,
        sw1: fx.Pointer,
        sw1s: fx.Pointer,
        sw2: fx.Pointer,
        sw2s: fx.Pointer,
        a1: fx.Pointer,
        a1s: fx.Pointer,
        a2: fx.Pointer,
        a2s: fx.Pointer,
        sa1: fx.Pointer,
        sa1s: fx.Pointer,
        sa2: fx.Pointer,
        sa2s: fx.Pointer,
        routed: fx.Pointer,
        rows: fx.Pointer,
        shared: fx.Pointer,
        ctrl: fx.Pointer,
        weights: fx.Pointer,
        gate: fx.Pointer,
        bias: fx.Pointer,
        partials: fx.Pointer,
        residual: fx.Pointer,
        norm: fx.Pointer,
        output: fx.Pointer,
        q: fx.Pointer,
        scales: fx.Pointer,
        inbox: fx.Pointer,
        peer1: fx.Pointer,
        peer2: fx.Pointer,
        peer3: fx.Pointer,
        rank: fx.Int32,
        tokens: fx.Int32,
        stream: fx.Stream,
    ):
        arena = [None]
        fc1 = make_task(up, arena)
        fc2 = make_task(down, arena)
        shared_fc1 = make_task(sup, arena)
        shared_fc2 = make_task(sdown, arena)

        @flyc.kernel(name=name, known_block_size=[s.THREADS, 1, 1])
        def kernel(
            x: fx.Pointer,
            ids: fx.Pointer,
            w1: fx.Pointer,
            w1s: fx.Pointer,
            w2: fx.Pointer,
            w2s: fx.Pointer,
            sw1: fx.Pointer,
            sw1s: fx.Pointer,
            sw2: fx.Pointer,
            sw2s: fx.Pointer,
            a1: fx.Pointer,
            a1s: fx.Pointer,
            a2: fx.Pointer,
            a2s: fx.Pointer,
            sa1: fx.Pointer,
            sa1s: fx.Pointer,
            sa2: fx.Pointer,
            sa2s: fx.Pointer,
            routed: fx.Pointer,
            rows: fx.Pointer,
            shared: fx.Pointer,
            ctrl: fx.Pointer,
            weights: fx.Pointer,
            gate: fx.Pointer,
            bias: fx.Pointer,
            partials: fx.Pointer,
            residual: fx.Pointer,
            norm: fx.Pointer,
            output: fx.Pointer,
            q: fx.Pointer,
            scales: fx.Pointer,
            inbox: fx.Pointer,
            peer1: fx.Pointer,
            peer2: fx.Pointer,
            peer3: fx.Pointer,
            rank: fx.Int32,
            tokens: fx.Int32,
        ):
            if const_expr(INST_PREFETCH):
                prefetch_kernel_code(s.WAVES)
            tid = fx.Int32(fx.thread_idx.x)
            bid = fx.Int32(fx.block_idx.x)
            lane = tid % s.WAVE
            wave = uniform(tid // s.WAVE)
            arena[0] = (
                fx.SharedAllocator().allocate(plan.lds_bytes, alignment=1024)._ptr
            )
            hist = fx.recast_iter(fx.Int32, arena[0])
            tile_map = hist + s.MAP // 4

            # All launches on this workspace are stream ordered. Clear only
            # the inactive bank; the final arriving CTA advances the epoch.
            serial = wide(ctrl + s.EPOCH)
            epoch = (
                fx.Int64(
                    fx.generic_load(
                        serial, memory_order=MONO, syncscope=AGENT, volatile=True
                    )
                )
                + 1
            )
            parity = fx.Int32(epoch) & 1
            bank = ctrl + s.BANK + parity * s.BANK_WORDS
            other = ctrl + s.BANK + (1 - parity) * s.BANK_WORDS
            idx = bid * s.THREADS + tid
            if idx < s.BANK_WORDS:
                reset(other + idx)
            error = ctrl + s.ERROR
            placed = bank + s.PLACED
            arrived = bank + s.ARRIVED

            def signal(mt):
                return bank + s.READY + mt * 8 if plan.ready else arrived + mt

            def publish_fc1(mt, writers):
                # The tile body has already drained its TDM and scale stores.
                if tid == 0:
                    old = publish(arrived + mt)
                    if const_expr(plan.ready):  # noqa: SIM102 - trace-time gate
                        if old == writers - 1:
                            fx.memory_fence(
                                ordering=fx.AtomicOrdering.Acquire, syncscope=AGENT
                            )
                            fx.generic_store(
                                signal(mt),
                                fx.Int32(writers),
                                memory_order=fx.AtomicOrdering.Release,
                                syncscope=AGENT,
                            )

            # The router, FP8 placement and shared worker pool are disjoint
            # even at T256. Only the routed branch needs the top-4 results.
            front = s.router_ctas(tokens, plan.router_splits) if full else fx.Int32(0)
            if const_expr(full):  # noqa: SIM102 - trace-time gate
                if bid < front:
                    router.route(
                        x,
                        gate,
                        bias,
                        partials,
                        weights,
                        ids,
                        bank,
                        error,
                        tokens,
                        bid,
                        tid,
                        wave,
                        lane,
                        plan.router_splits,
                    )

            producer = (bid + s.CTAS - front) % s.CTAS
            wid = (producer + s.CTAS - tokens) % s.CTAS
            dense_tiles = ceildiv(tokens, s.SHARED_M)
            dense_up = dense_tiles * sup.columns
            dense_total = dense_tiles * (sup.columns + sdown.columns)
            pool = fx.min(dense_total, fx.Int32(plan.shared_pool))
            if wid < pool:
                for ticket in range(wid, dense_up, plan.shared_pool):
                    mt = ticket % dense_tiles
                    live = fx.min(tokens - mt * s.SHARED_M, fx.Int32(s.SHARED_M))
                    shared_fc1(
                        sa2,
                        sa1,
                        sw1,
                        sa1s,
                        sw1s,
                        sa2s,
                        mt,
                        ticket // dense_tiles,
                        fx.Int32(0),
                        live,
                        placed + s.EXPERTS,
                        tokens,
                        error,
                    )
                    publish_fc1(s.ROUTED_TILES + mt, sup.columns)
                first = (
                    wid + plan.shared_pool - dense_up % plan.shared_pool
                ) % plan.shared_pool
                for ticket in range(
                    first, dense_tiles * sdown.columns, plan.shared_pool
                ):
                    mt = ticket % dense_tiles
                    nt = ticket // dense_tiles
                    live = fx.min(tokens - mt * s.SHARED_M, fx.Int32(s.SHARED_M))
                    shared_fc2(
                        shared,
                        sa2,
                        sw2,
                        sa2s,
                        sw2s,
                        sa2s,
                        mt,
                        nt,
                        fx.Int32(0),
                        live,
                        signal(s.ROUTED_TILES + mt),
                        fx.Int32(sup.columns),
                        error,
                    )
                    if tid == 0:
                        publish(
                            bank + s.down_counter(s.ROUTED_TILES + mt, nt // dense_cols)
                        )

            # Producers have wid >= CTAS - tokens, so they skip the entire
            # shared pool above. Start their live ranges here, outside both
            # shared GEMMs. Keep each BF16 row for its later FP4 fan-out.
            saved = [fx.make_rmem_tensor(4, fx.Int32) for _ in range_constexpr(8)]
            if producer < tokens:
                if tid < s.HIDDEN // 64:
                    for i in range_constexpr(2):
                        block = tid + i * (s.HIDDEN // 64)
                        data = read_block(x, producer, block)
                        for j in range_constexpr(4):
                            saved[i * 4 + j].store(Vec(data[j]))
                        packed, exponent = quant_block(data, True)
                        place(sa1, sa1s, producer, block, packed, exponent)
                gpu.barrier()
                if tid == 0:
                    publish(placed + s.EXPERTS)

            if const_expr(full):
                if tid == 0:
                    wait_ready(bank + s.GATED, tokens // s.WAVES, error, 2)
                gpu.barrier()

            # Each CTA builds the same compact map. The shared expert is
            # implicit and never competes for a routed histogram slot.
            routes = tokens * s.TOPK
            if const_expr(plan.slot_words):
                for word in range_constexpr(plan.slot_words):
                    fx.ptr_store(fx.Int32(0), hist + word * s.EXPERTS + tid)
                gpu.barrier()
                expert = fx.Int32(fx.ptr_load(ids + fx.min(tid, routes - 1)))
                bit = fx.Int32(1) << lane
                valid = (tid < routes) & (expert >= 0) & (expert < s.EXPERTS)
                if valid:
                    fx.atomic_add(
                        hist + wave * s.EXPERTS + expert, bit, syncscope="workgroup"
                    )
                gpu.barrier()
                count = fx.Int32(0)
                for word in range_constexpr(plan.slot_words):
                    bits = fx.Int32(fx.ptr_load(hist + word * s.EXPERTS + tid))
                    count = count + fx.Int32(fx.math.ctpop(bits))
            else:
                fx.ptr_store(fx.Int32(0), hist + tid)
                gpu.barrier()
                for j in range_constexpr(plan.hist_unroll):
                    r = tid + j * s.THREADS
                    eid = fx.Int32(fx.ptr_load(ids + fx.min(r, routes - 1)))
                    if (r < routes) & (eid >= 0) & (eid < s.EXPERTS):
                        fx.atomic_add(hist + eid, fx.Int32(1), syncscope="workgroup")
                gpu.barrier()
                count = fx.Int32(fx.ptr_load(hist + tid))

            # One thread per expert, with a wave scan and four wave totals.
            # The bitmap is still live until all short-step slots are assigned.
            sums = hist + 4 * s.EXPERTS
            starts = sums + s.WAVES
            padded = ceildiv(count, s.M) * s.M
            scan = padded
            for j in range_constexpr(5):
                prev = fx.Int32(gpu.shuffle_up(scan, 1 << j, s.WAVE))
                scan = scan + (lane >= (1 << j)).select(prev, fx.Int32(0))
            if lane == s.WAVE - 1:
                fx.ptr_store(scan, sums + wave)
            gpu.barrier()
            start = scan - padded
            for j in range_constexpr(s.WAVES - 1):
                start = start + (wave > j).select(
                    fx.Int32(fx.ptr_load(sums + j)), fx.Int32(0)
                )
            fx.ptr_store(start, starts + tid)
            if tid == s.EXPERTS - 1:
                fx.ptr_store((start + padded) // s.M, starts + s.EXPERTS)
            for mt in range(start // s.M, (start + padded) // s.M):
                fx.ptr_store(s.pack_tile(tid, count, start + count), tile_map + mt)
            gpu.barrier()
            tiles = uniform(fx.ptr_load(starts + s.EXPERTS))

            if producer < tokens:
                _place_routed(
                    saved,
                    ids,
                    producer,
                    tid,
                    hist,
                    starts,
                    bank,
                    rows,
                    a1,
                    a1s,
                    plan.slot_words,
                )
            # Every wave must have read the tile count before the arena is reused.
            gpu.barrier()

            # Shared workers rejoin at the end of the first round. No CTA
            # waits on a producer that needs a future ticket to start.
            wid = (wid + s.CTAS - pool) % s.CTAS
            nup = tiles * up.columns
            total = nup + tiles * down.columns
            gap = (
                s.rejoin_gap(tiles, up.columns, total, pool)
                if plan.delay
                else fx.Int32(0)
            )
            first = (wid < s.CTAS - gap).select(wid, wid + s.CTAS)
            for seq in range(first, total + gap, s.CTAS):
                idx = (seq < s.CTAS).select(seq, seq - gap)
                job = s.routed_ticket(idx, tiles, up.columns, down_cols)
                if job < nup:
                    mt, nt = s.tile_mn(job, tiles, up.columns)
                    info = uniform(fx.ptr_load(tile_map + mt))
                    eid = info & 255
                    live = fx.min((info >> 19) - mt * s.M, fx.Int32(s.M))
                    fc1(
                        a2,
                        a1,
                        w1,
                        a1s,
                        w1s,
                        a2s,
                        mt,
                        nt,
                        eid,
                        live,
                        placed + eid,
                        (info >> 8) & 2047,
                        error,
                    )
                    publish_fc1(mt, up.columns)
                else:
                    index = job - nup
                    if const_expr(down.n == 768):
                        mt, nt = s.tile_mn(index, tiles, down.columns)
                    else:
                        stripe = fx.max(tiles * down_cols, fx.Int32(1))
                        mt, sub = s.tile_mn(index % stripe, tiles, down_cols)
                        nt = index // stripe * down_cols + sub
                    info = uniform(fx.ptr_load(tile_map + mt))
                    live = fx.min((info >> 19) - mt * s.M, fx.Int32(s.M))
                    fc2(
                        routed,
                        a2,
                        w2,
                        a2s,
                        w2s,
                        a2s,
                        mt,
                        nt,
                        info & 255,
                        live,
                        signal(mt),
                        fx.Int32(up.columns),
                        error,
                    )
                    if tid == 0:
                        publish(bank + s.down_counter(mt, nt // down_cols))

            # Consume stripes independently while other CTAs are still in FC2.
            # T is a multiple of four, hence no partial sender CTA can enter.
            stop = total + gap
            send_cta = (wid + s.CTAS - stop % s.CTAS) % s.CTAS
            if send_cta < tokens * plan.stripes // s.WAVES:
                token, slab = s.sender(send_cta, wave, tokens)
                combine.send(
                    token,
                    slab,
                    tid,
                    lane,
                    bank,
                    error,
                    rows,
                    weights,
                    routed,
                    shared,
                    (inbox, peer1, peer2, peer3),
                    rank,
                    parity,
                    epoch,
                    tp,
                    plan.stripe,
                    down_cols,
                    dense_cols,
                )
            row = s.row_owner(wid, stop, tokens, plan.stripes)
            if row < tokens:
                combine.receive(
                    row,
                    tid,
                    wave,
                    lane,
                    hist,
                    inbox,
                    parity,
                    epoch,
                    error,
                    residual,
                    norm,
                    output,
                    q,
                    scales,
                    tp,
                    plan.stripes,
                    full,
                    plan.router_splits == 4,
                )

            # No CTA can observe the next epoch until every CTA has retired.
            gpu.barrier()
            if tid == 0:
                group = bid // s.SYNC_GROUP
                last = publish(bank + s.DONE + group * 32)
                if last == s.SYNC_GROUP - 1:
                    top = publish(bank + s.SYNC_TOP)
                    if top == s.CTAS // s.SYNC_GROUP - 1:
                        fx.generic_store(
                            serial,
                            epoch,
                            memory_order=fx.AtomicOrdering.Release,
                            syncscope=AGENT,
                        )

        kernel(
            x,
            ids,
            w1,
            w1s,
            w2,
            w2s,
            sw1,
            sw1s,
            sw2,
            sw2s,
            a1,
            a1s,
            a2,
            a2s,
            sa1,
            sa1s,
            sa2,
            sa2s,
            routed,
            rows,
            shared,
            ctrl,
            weights,
            gate,
            bias,
            partials,
            residual,
            norm,
            output,
            q,
            scales,
            inbox,
            peer1,
            peer2,
            peer3,
            rank,
            tokens,
        ).launch(grid=(s.CTAS, 1, 1), block=(s.THREADS, 1, 1), stream=stream)

    launch.compile_hints["waves_per_eu"] = 2
    set_kernarg_preload(launch, count=32)
    return launch
