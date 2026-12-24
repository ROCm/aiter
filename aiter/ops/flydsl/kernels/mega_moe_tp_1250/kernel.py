# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One persistent grid for placement, routed A4W4 and shared A8W8 GEMMs."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Vector as Vec

from ..gemm_common_gfx1250 import INST_PREFETCH, prefetch_kernel_code
from ..kernels_common import ceildiv
from ..mxfp4_preshuffle_gfx1250_tdm import build_gemm_a8w4_tdm_task
from ..tensor_shim import set_kernarg_preload
from . import schedule as s
from .device import AGENT, counter, publish, quant_block, reset, uniform, wait_ready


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


def build(plan):
    """Four wave32s per CTA, two CTAs per CU. All producers must be resident."""
    if (plan.lds_bytes + 1023) // 1024 * 2 > 320:
        raise ValueError("not enough LDS for two TP workers per CU")
    up, down = plan.up, plan.down
    sup, sdown = plan.shared_up, plan.shared_down
    stripes = 1 if down.n == 768 else 1024 // down.n
    name = (
        f"mega_moe_tp4_gfx1250_n{up.n}x{down.n}_s{sup.n}x{sdown.n}"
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
            tokens: fx.Int32,
        ):
            if const_expr(INST_PREFETCH):
                prefetch_kernel_code(s.WAVES)
            tid = fx.Int32(fx.thread_idx.x)
            bid = fx.Int32(fx.block_idx.x)
            lane = tid % s.WAVE
            wave = uniform(tid // s.WAVE)
            worker = bid * s.WAVES + wave
            arena[0] = (
                fx.SharedAllocator().allocate(plan.lds_bytes, alignment=1024)._ptr
            )
            hist = fx.recast_iter(fx.Int32, arena[0])
            tile_map = hist + s.MAP // 4
            slots = hist + s.SLOTS // 4

            # All launches on this workspace are stream ordered. Clear only
            # the inactive bank; the final arriving CTA advances the epoch.
            parity = counter(ctrl + s.EPOCH) & 1
            bank = ctrl + s.BANK + parity * s.BANK_WORDS
            other = ctrl + s.BANK + (1 - parity) * s.BANK_WORDS
            idx = bid * s.THREADS + tid
            if idx < s.BANK_WORDS:
                reset(other + idx)
            error = ctrl + s.ERROR
            placed = bank + s.PLACED
            arrived = bank + s.ARRIVED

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

            if const_expr(plan.slot_words):
                pos = fx.Int32(-1)
                if valid:
                    pos = fx.Int32(fx.ptr_load(starts + expert))
                    for word in range_constexpr(plan.slot_words):
                        bits = fx.Int32(fx.ptr_load(hist + word * s.EXPERTS + expert))
                        earlier = s.before_lane(word, wave, bit)
                        pos = pos + fx.Int32(fx.math.ctpop(bits & earlier))
                if tid < routes:
                    fx.ptr_store(pos, slots + tid)
                    if bid == 0:
                        fx.ptr_store(pos, rows + tid)
                gpu.barrier()

            # One wave per route; the fifth wave for a token produces FP8.
            # Prefetch the input before reserving an ordinal for longer steps.
            token = worker // (s.TOPK + 1)
            route = worker % (s.TOPK + 1)
            slot = token * s.TOPK + route
            shared_row = route == s.TOPK
            owner = fx.Int32(-1)
            if token < tokens:
                base = x + token * (s.HIDDEN // 2) + lane * 16
                data = [
                    [
                        fx.generic_load(base + j * s.WAVE * 16 + k * 4, count=4)
                        for k in range_constexpr(4)
                    ]
                    for j in range_constexpr(s.HIDDEN // (32 * s.WAVE))
                ]
                dest = fx.Int32(-1)
                if lane == 0:
                    if shared_row:
                        owner = fx.Int32(s.EXPERTS)
                        dest = token
                    else:
                        eid = fx.Int32(fx.ptr_load(ids + slot))
                        if (eid >= 0) & (eid < s.EXPERTS):
                            owner = eid
                            if const_expr(plan.slot_words):
                                dest = fx.Int32(fx.ptr_load(slots + slot))
                            else:
                                ordinal = fx.atomic_add(
                                    bank + s.FILL + eid, fx.Int32(1), syncscope=AGENT
                                )
                                dest = fx.Int32(fx.ptr_load(starts + eid)) + fx.Int32(
                                    ordinal
                                )
                        if const_expr(not plan.slot_words):
                            fx.ptr_store(dest, rows + slot)
                row = uniform(dest)

                def place(payload, scales, fp8):
                    width = 8 if fp8 else 4
                    sc = fx.recast_iter(fx.Int8, scales)
                    for j in range_constexpr(s.HIDDEN // (32 * s.WAVE)):
                        words, exponent = quant_block(data[j], fp8)
                        off = row * (s.HIDDEN // 32) + j * s.WAVE + lane
                        for part in range_constexpr(width // 4):
                            v = Vec.from_elements(
                                words[part * 4 : part * 4 + 4], fx.Int32
                            )
                            fx.generic_store(payload + off * width + part * 4, v)
                        fx.generic_store(sc + off, exponent)

                if shared_row:
                    place(sa1, sa1s, True)
                elif row >= 0:
                    place(a1, a1s, False)

            # All waves must have finished reading the prefix before GEMM
            # overwrites it. Only the owner lane publishes the complete row.
            gpu.barrier()
            if owner >= 0:
                publish(placed + owner)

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

            producers = ceildiv(tokens * (s.TOPK + 1), s.WAVES)
            wid = (bid + s.CTAS - producers) % s.CTAS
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
                    live = fx.min(tokens - mt * s.SHARED_M, fx.Int32(s.SHARED_M))
                    shared_fc2(
                        shared,
                        sa2,
                        sw2,
                        sa2s,
                        sw2s,
                        sa2s,
                        mt,
                        ticket // dense_tiles,
                        fx.Int32(0),
                        live,
                        signal(s.ROUTED_TILES + mt),
                        fx.Int32(sup.columns),
                        error,
                    )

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
                job = s.routed_ticket(idx, tiles, up.columns, stripes)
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
                        stripe = fx.max(tiles * stripes, fx.Int32(1))
                        mt, sub = s.tile_mn(index % stripe, tiles, stripes)
                        nt = index // stripe * stripes + sub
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

            # No FC2 polling or grid wait: the consumer follows on this stream.
            gpu.barrier()
            if tid == 0:
                group = bid // s.SYNC_GROUP
                last = publish(bank + s.DONE + group * 32)
                if last == s.SYNC_GROUP - 1:
                    top = publish(bank + s.SYNC_TOP)
                    if top == s.CTAS // s.SYNC_GROUP - 1:
                        publish(ctrl + s.EPOCH)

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
            tokens,
        ).launch(grid=(s.CTAS, 1, 1), block=(s.THREADS, 1, 1), stream=stream)

    launch.compile_hints["waves_per_eu"] = 2
    set_kernarg_preload(launch, count=32)
    return launch


@flyc.jit
def gather(
    routed: fx.Pointer,
    rows: fx.Pointer,
    weights: fx.Pointer,
    shared: fx.Pointer,
    output: fx.Pointer,
    tokens: fx.Int32,
    stream: fx.Stream,
):
    """Form each rank's BF16 partial if the caller has no fused AR consumer."""
    block = 256
    blocks = s.HIDDEN // (block * 8)

    @flyc.kernel(name="mega_moe_tp4_gfx1250_gather", known_block_size=[block, 1, 1])
    def kernel(
        routed: fx.Pointer,
        rows: fx.Pointer,
        weights: fx.Pointer,
        shared: fx.Pointer,
        output: fx.Pointer,
    ):
        bid = fx.Int32(fx.block_idx.x)
        token = bid // blocks
        col = (bid % blocks * block + fx.Int32(fx.thread_idx.x)) * 4
        off = token * (s.HIDDEN // 2) + col
        gate = fx.recast_iter(fx.Float32, weights)
        acc = [fx.Float32(0) for _ in range_constexpr(8)]
        for k in range_constexpr(s.TOPK):
            idx = token * s.TOPK + k
            row = fx.Int32(fx.ptr_load(rows + idx))
            scale = fx.Float32(fx.ptr_load(gate + idx))
            src = routed + fx.max(row, fx.Int32(0)) * (s.HIDDEN // 2) + col
            v = Vec(fx.generic_load(src, count=4)).bitcast(fx.BFloat16).to(fx.Float32)
            for i in range_constexpr(8):
                acc[i] = acc[i] + (row >= 0).select(v[i] * scale, fx.Float32(0))
        # The routed reduction rounds before scaling. Do not scale the dense row.
        partial = Vec.from_elements(acc, fx.Float32).to(fx.BFloat16).to(fx.Float32)
        scaled = Vec.from_elements(
            [partial[i] * 2.0 for i in range_constexpr(8)], fx.Float32
        )
        dense = Vec(fx.generic_load(shared + off, count=4)).bitcast(fx.BFloat16)
        y = scaled.to(fx.BFloat16).to(fx.Float32) + dense.to(fx.Float32)
        fx.generic_store(output + off, y.to(fx.BFloat16).bitcast(fx.Int32))

    kernel(routed, rows, weights, shared, output).launch(
        grid=(tokens * blocks, 1, 1), block=(block, 1, 1), stream=stream
    )
