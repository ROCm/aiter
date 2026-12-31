# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Expert layout and A quant of a grouped MoE call in one launch on gfx1250.

In place of the route, psum + remap and quant launches: from ``topk_ids`` (M, topk) it
writes ``psum`` (E,) and ``rows_out`` (M * topk,) of the contiguous layout (expert starts
aligned to ``tile_m``, an expert's rows in token order, DROPPED_ROUTE_ROW for an id outside
[0, E)) and the MX payload / row-major e8m0 scales of every routed row, through the quant
kernels' own ``_emit_quant_block_loop``. With ``expert_map`` it also writes the packed map
of contiguous_psum_remap, for GEMMs that look their expert up by tile: per
``expert_tile_m`` rows, the expert (bit 31 past its first tile) and the end of its rows.

Every workgroup reads all ids and derives the whole layout itself, so nothing waits across
workgroups. Per expert it keeps in LDS the routes in all and those of tokens below the
workgroup's first token (one packed counter), and the routes of each of the workgroup's own
tokens; a route's row is then start + routes of the tokens below. An expert repeated within
a token (a pad row filled with one id) is counted as often, and its routes share the first
of these rows: a row's result depends only on its token and expert. A wave quantizes
``groups_per_wave`` of one token's K groups; its hidden slice is loaded first, so that
latency runs under the plan.
"""

import functools
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import Int32, T

from aiter.ops.flydsl.aot_launch import aot_factory
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.moe_fused_route_quant_scatter import (
    _SCALE_RSRC_MAX_BYTES,
    BLOCK_THREADS,
    _emit_quant_block_loop,
    _pack_block_group_dword,
    _quant_layout,
    _token_multidest_live_rows,
)
from aiter.ops.flydsl.kernels.moe_route_maps import DROPPED_ROUTE_ROW
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    ptr_buf_tensor,
)

WAVE = 32
WAVES_PER_BLOCK = BLOCK_THREADS // WAVE
MAX_TOKENS = 1024
# counts[e]: routes in all | routes of the tokens below the workgroup's own, << ROWS_BITS.
ROWS_BITS = 14
ROWS_MASK = (1 << ROWS_BITS) - 1
# own[e]: a field of OWN_BITS per own token (a workgroup has at most one a wave).
OWN_BITS = 32 // WAVES_PER_BLOCK
MAX_TOPK = (1 << OWN_BITS) - 1
assert OWN_BITS == 4 and MAX_TOKENS * MAX_TOPK <= ROWS_MASK
# Ids a lane takes per load, and tokens a build is sized in steps of (few builds serve
# every m).
IDS_PER_LOAD = 4
TOKEN_STEP = 256


def _lds_atomic_add(ptr, value):
    llvm.AtomicRMWOp(
        llvm.AtomicBinOp.add,
        ptr.llvm_ptr,
        fx.Int32(value).ir_value(),
        llvm.AtomicOrdering.monotonic,
        syncscope="workgroup",
        alignment=4,
    )


def plan_quant_shape(m: int, block_iters: int, groups_per_wave: int | None = None):
    """(route_tokens, groups_per_wave, workgroups) at m tokens."""
    if groups_per_wave is None:
        groups_per_wave = 2 if m <= 400 else 5
    waves = m * (block_iters // groups_per_wave)
    return (
        -(-m // TOKEN_STEP) * TOKEN_STEP,
        groups_per_wave,
        -(-waves // WAVES_PER_BLOCK),
    )


@aot_factory("moe_plan_quant")
@functools.cache
def build_moe_plan_quant_module(
    feat_dim: int,
    quant_mode: str,
    experts: int,
    topk: int,
    route_tokens: int,
    groups_per_wave: int,
    expert_map: bool = False,
):
    """The kernel for at most ``route_tokens`` tokens."""
    L = _quant_layout(feat_dim, quant_mode, 1)
    if not L.use_pk8 or L.warps_per_block != WAVES_PER_BLOCK:
        raise NotImplementedError("the MoE plan + quant needs gfx1250 pk8, wave32")
    assert route_tokens <= MAX_TOKENS and topk <= MAX_TOPK
    assert L.block_iters % groups_per_wave == 0
    # A wave's K group is two dwords of scales, a row a whole number of groups.
    assert L.mx_blocks_per_wave_iter == 8 and feat_dim % 256 == 0
    scale_dwords = feat_dim // 128
    n_parts = L.block_iters // groups_per_wave
    id_loads = -(-(route_tokens * topk) // (BLOCK_THREADS * IDS_PER_LOAD))
    per_lane = -(-experts // WAVE)
    slots = per_lane * WAVE
    module_name = (
        f"moe_plan_quant_fd{feat_dim}_{quant_mode}_{L.native_tag}"
        f"_e{experts}_k{topk}_t{route_tokens}_g{groups_per_wave}"
        f"{'_map' if expert_map else ''}"
    )

    @fx.struct
    class PlanStorage:
        # The counters of expert e (0 past the last expert), packed as above.
        counts: fx.Array[fx.Int32, slots, 16]
        own: fx.Array[fx.Int32, slots, 16]
        # starts[w * slots + e]: tile-aligned start of expert e, written and read by
        # wave w alone.
        starts: fx.Array[fx.Int32, WAVES_PER_BLOCK * slots, 16]

    @flyc.kernel(name=module_name, known_block_size=[BLOCK_THREADS, 1, 1])
    def plan_quant_kernel(
        topk_ids: fx.Pointer,  # (M * topk,) i32
        hidden: fx.Pointer,  # (M, feat_dim) bf16
        grouped_payload: fx.Pointer,
        grouped_scale: fx.Pointer,
        psum_out: fx.Pointer,  # (experts,) i32
        rows_out: fx.Pointer,  # (M * topk,) i32
        map_out: fx.Pointer,  # (tiles of expert_tile_m rows,) i64, with expert_map
        m: Int32,
        tile_m: Int32,
        expert_tile_m: Int32,
    ):
        i32 = T.i32
        c0_i32 = fx.Int32(0)

        tid = fx.Uint32(fx.thread_idx.x)
        bid = fx.Uint32(fx.block_idx.x)
        wave = fx.Uint32(rocdl.readfirstlane(i32, fx.Uint32(tid // WAVE)))
        lane = tid - wave * WAVE
        n_routes = fx.Int32(m) * topk
        block_in_wave = lane // fx.Uint32(L.lanes_per_mx_block)
        lane_in_block = lane - block_in_wave * L.lanes_per_mx_block

        # ---- this wave's part of a token: its hidden slice and the token's ids ----
        unit0 = bid * WAVES_PER_BLOCK
        token0 = unit0 // n_parts
        unit = unit0 + wave
        q_ok = unit < fx.Uint32(m) * n_parts
        unit_eff = q_ok.select(unit, fx.Uint32(0))
        q_tok = unit_eff // n_parts
        part = unit_eff - q_tok * n_parts
        group0 = part * groups_per_wave
        h_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(hidden)), num_records_bytes=fx.Int32(m) * (feat_dim * 2)
        )
        hidden_data = []
        for g in range_constexpr(groups_per_wave):
            col = (
                (group0 + g) * L.mx_blocks_per_wave_iter + block_in_wave
            ) * 32 + lane_in_block * L.elems_per_lane
            hidden_data.append(
                buffer_ops.buffer_load(
                    h_rsrc,
                    fx.Int32(q_tok * (feat_dim // 2) + (col >> 1)),
                    vec_width=4,
                    dtype=i32,
                )
            )
        ids_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(topk_ids)), num_records_bytes=n_routes * 4
        )
        k_own = (lane < topk).select(lane, fx.Uint32(topk - 1))
        own_off = fx.Int32(q_tok * topk + k_own)
        e_own = fx.Int32(
            buffer_ops.buffer_load(ids_rsrc, own_off, vec_width=1, dtype=i32)
        )
        # All ids, every load issued before the first use. The last load is moved back to
        # end with the ids: one that crosses the end would return nothing.
        firsts = [
            fx.Int32(tid + it * BLOCK_THREADS) * IDS_PER_LOAD
            for it in range_constexpr(id_loads)
        ]
        bases = [fx.min(first, n_routes - IDS_PER_LOAD) for first in firsts]
        loaded = [
            fx.Vector(
                buffer_ops.buffer_load(
                    ids_rsrc, base, vec_width=IDS_PER_LOAD, dtype=i32
                )
            )
            for base in bases
        ]

        lds = fx.SharedAllocator().allocate(PlanStorage).peek()
        counts = lds.counts.ptr
        own = lds.own.ptr
        starts = lds.starts.ptr
        for j in range_constexpr(-(-slots // BLOCK_THREADS)):
            e = tid + j * BLOCK_THREADS
            if e < slots:
                counts[e] = c0_i32
                own[e] = c0_i32
        gpu.barrier()

        # ---- count the routes ----
        for first, base, ids in zip(firsts, bases, loaded):
            for q in range_constexpr(IDS_PER_LOAD):
                j = base + q
                e = fx.Int32(ids[q])
                nth = fx.Int32(fx.Uint32(j) // topk) - fx.Int32(token0)
                if (j >= first) & (e >= 0) & (e < experts):
                    below = (nth < 0).select(fx.Int32(1 << ROWS_BITS), c0_i32)
                    _lds_atomic_add(counts + e, below + 1)
                    if (nth >= 0) & (nth < WAVES_PER_BLOCK):
                        _lds_atomic_add(own + e, fx.Int32(1) << (nth * OWN_BITS))
        gpu.barrier()

        # ---- expert starts: every wave scans all experts (lane l: experts l + 32 i, one
        # butterfly of xor shuffles per i, whose total ends up in every lane) ----
        tile_mask = fx.Uint32(tile_m) - 1
        tile_floor = fx.Uint32(0) - fx.Uint32(tile_m)
        rows_of = [
            fx.Uint32(counts[lane + i * WAVE]) & ROWS_MASK
            for i in range_constexpr(per_lane)
        ]
        aligned = [fx.Int32((n + tile_mask) & tile_floor) for n in rows_of]
        inclusive = list(aligned)
        totals = list(aligned)
        for offset in (1, 2, 4, 8, 16):
            upper = (lane & fx.Uint32(offset)) != fx.Uint32(0)
            for i in range_constexpr(per_lane):
                peer = fx.shuffle_xor(totals[i], offset, WAVE)
                inclusive[i] = inclusive[i] + upper.select(peer, c0_i32)
                totals[i] = totals[i] + peer
        w_starts = starts + fx.Int32(wave * slots)
        base = c0_i32
        begins = []
        ends = []
        for i in range_constexpr(per_lane):
            start = base + inclusive[i] - aligned[i]
            w_starts[lane + i * WAVE] = start
            begins.append(start)
            ends.append(start + fx.Int32(rows_of[i]))
            base = base + totals[i]
        if (bid == 0) & (wave == 0):
            p_t = ptr_buf_tensor(psum_out)
            for i in range_constexpr(per_lane):
                e = lane + i * WAVE
                if e < experts:
                    p_t[e] = ends[i]
        if const_expr(expert_map):
            map_t = ptr_buf_tensor(map_out, fx.Int64)
            for i in range_constexpr(per_lane):
                if (bid == 0) & (wave == i % WAVES_PER_BLOCK):
                    first_tile = fx.Uint32(begins[i]) // fx.Uint32(expert_tile_m)
                    n_tiles = fx.Uint32(aligned[i]) // fx.Uint32(expert_tile_m)
                    for t in range(n_tiles):
                        later = (fx.Uint32(t) > 0).select(
                            fx.Int64(1 << 31), fx.Int64(0)
                        )
                        map_t[first_tile + fx.Uint32(t)] = (
                            (fx.Int64(fx.Uint32(ends[i])) << fx.Int64(32))
                            | fx.Int64(fx.Uint32(lane + i * WAVE))
                            | later
                        )
        # Other lanes of this wave read these starts below (LDS runs in order within a
        # wave); the fence only keeps the compiler from hoisting those reads.
        fx.memory_fence(syncscope="wavefront", ordering=fx.AtomicOrdering.AcqRel)

        # ---- the rows of this wave's token: lane k computes the row of route k ----
        routed = (e_own >= 0) & (e_own < experts)
        e_eff = routed.select(e_own, c0_i32)
        # The fields of the own tokens below this one, summed.
        fields = fx.Uint32(own[e_eff]) & (
            (fx.Uint32(1) << ((q_tok - token0) * OWN_BITS)) - fx.Uint32(1)
        )
        fields = (fields & 0x0F0F0F0F) + ((fields >> 4) & 0x0F0F0F0F)
        row_own = routed.select(
            fx.Int32(w_starts[e_eff])
            + fx.Int32(fx.Uint32(counts[e_eff]) >> ROWS_BITS)
            + fx.Int32((fields * 0x01010101) >> 24),
            fx.Int32(DROPPED_ROUTE_ROW),
        )
        if q_ok & (part == 0) & (lane < topk):
            r_t = ptr_buf_tensor(rows_out)
            r_t[own_off] = row_own

        # ---- quant: this wave's K groups to the token's rows ----
        rows, any_live = _token_multidest_live_rows(
            [
                fx.Int32(
                    rocdl.readlane(i32, row_own.ir_value(), fx.Int32(k).ir_value())
                )
                for k in range_constexpr(topk)
            ]
        )
        live = q_ok & any_live
        scale_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(grouped_scale)),
            num_records_bytes=live.select(fx.Int32(_SCALE_RSRC_MAX_BYTES), c0_i32),
        )

        def store_scales(groups):
            """The scales of the wave's K groups, row-major: lane ``n k + i`` of the store
            sequence takes the two dwords of group i of n in the row of route k."""
            n = len(groups)
            pairs = []
            for scale in groups:
                packed = fx.Int32(_pack_block_group_dword(qc, scale)).ir_value()
                pairs.append(
                    [
                        fx.Int32(rocdl.readlane(i32, packed, fx.Int32(at).ir_value()))
                        for at in (0, WAVE // 2)
                    ]
                )
            for first in range_constexpr(0, n * topk, WAVE):
                unit = lane + first
                k = unit // n
                i = unit - k * n
                row, (low, high) = fx.Int32(rows[0]), pairs[0]
                for at in range_constexpr(1, topk):
                    row = (k == at).select(fx.Int32(rows[at]), row)
                for at in range_constexpr(1, n):
                    low = (i == at).select(pairs[at][0], low)
                    high = (i == at).select(pairs[at][1], high)
                buffer_ops.buffer_store(
                    fx.Vector.from_elements([low, high], fx.Int32),
                    scale_rsrc,
                    row * scale_dwords + fx.Int32((group0 + i) * 2),
                    mask=unit < n * topk,
                )

        qc = SimpleNamespace(
            i32=i32,
            f32=T.f32,
            block_iters=groups_per_wave,
            mx_group_base=fx.Int32(group0),
            payload_base=fx.Int64(ptrtoint(grouped_payload)),
            payload_bytes_per_row=L.payload_bytes_per_row,
            hidden_base=fx.Int64(ptrtoint(hidden)),
            feat_bytes_per_row=feat_dim * 2,
            feat_row_i32=q_tok,
            payload_num_records=live.select(fx.Int32(L.payload_bytes_per_row), c0_i32),
            prequantized=False,
            payload_dwords_per_lane=L.payload_bytes_per_lane // 4,
            src_scale_base=fx.Int64(0),
            src_scale_bytes_per_row=0,
            mx_blocks_per_wave_iter=L.mx_blocks_per_wave_iter,
            mx_blocks_per_row=L.mx_blocks_per_row,
            amax_shuffle_dists=L.amax_shuffle_dists,
            is_fp8=L.is_fp8,
            use_native=L.use_native,
            use_pk8=L.use_pk8,
            mx_dtype=L.mx_dtype,
            c0_i32=c0_i32,
            c1_i32=fx.Int32(1),
            c4_i32=fx.Int32(4),
            c23_i32=fx.Int32(23),
            c254_i32=fx.Int32(254),
            c0_f32=fx.Float32(0.0),
            c_wave=fx.Int32(WAVE),
            c_elems_per_lane=fx.Int32(L.elems_per_lane),
            c_payload_bytes_per_block=fx.Int32(L.payload_bytes_per_block),
            c_payload_bytes_per_lane=fx.Int32(L.payload_bytes_per_lane),
            block_in_wave=block_in_wave,
            lane_in_block=lane_in_block,
            is_block_lead=lane_in_block == c0_i32,
            dests=[SimpleNamespace(payload_row_i32=row) for row in rows],
            store_scales=store_scales,
            hidden_chunks=1,
            chunk_prefetch=None,
            # The emitter's slice loads, in its order: the ones issued at kernel start.
            hidden_lds_load=lambda _idx, _off, slices=iter(hidden_data): next(slices),
            hidden_lds_idx=None,
            hidden_lds_row_off=c0_i32,
            hidden_slot_bytes=0,
        )
        _emit_quant_block_loop(qc)

    @flyc.jit
    def launch_plan_quant(
        topk_ids: fx.Pointer,
        hidden: fx.Pointer,
        grouped_payload: fx.Pointer,
        grouped_scale: fx.Pointer,
        psum_out: fx.Pointer,
        rows_out: fx.Pointer,
        map_out: fx.Pointer,
        m: fx.Int32,
        tile_m: fx.Int32,
        expert_tile_m: fx.Int32,
        blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        plan_quant_kernel(
            topk_ids,
            hidden,
            grouped_payload,
            grouped_scale,
            psum_out,
            rows_out,
            map_out,
            m,
            tile_m,
            expert_tile_m,
        ).launch(
            grid=(fx.Int64(blocks), 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    launch_plan_quant.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }
    return launch_plan_quant
