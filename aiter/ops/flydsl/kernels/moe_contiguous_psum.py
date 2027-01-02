# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepGEMM-contiguous M-tile prefix sum (FlyDSL).

Computes tile-aligned exclusive prefix sum of per-expert counts for the
contiguous grouped-GEMM scheduler. The parallel scan replaces torch.cumsum
(avoids rocprim trampoline overhead for small E).

The block is ``MAX_EXPERTS_PER_BLOCK`` threads wide but E is not bounded by it:
the scan sweeps the experts in block-sized chunks and carries the running offset
between chunks in LDS. Kimi-K3 (E=896) is the first model to exceed one chunk.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import Int32, T

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.ops.flydsl.kernels.kernels_common import get_warp_size
from aiter.ops.flydsl.kernels.moe_route_maps import DROPPED_ROUTE_ROW
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    ptr_buf_tensor,
)
from aiter.ops.flydsl.kernels.topk.topk_common import _warp_inclusive_prefix_i32

MAX_EXPERTS_PER_BLOCK = 512

# The ep_rowmap remap is grid-strided across this many blocks. Each block re-derives
# the tiny per-expert prefix sum in LDS (barrier-free across blocks), so no cross-block
# sync is needed. Sized to fill the 256-CU gfx1250; the grid-stride loop stays
# correct for any token count.
EP_REMAP_NBLK = 256

# Routes a lane of the plain remap takes; its grid follows from the route count.
REMAP_ROUTES_PER_LANE = 4

# Widest E the remap can serve: it keeps one exclusive start per expert in LDS so
# the scatter never reads them back from global. The bound is LDS, not the
# 512-lane scan -- the scan already sweeps E in chunks. 2048 starts cost 8KB of
# the 320KB budget, against Kimi-K3's E=896 as the widest routed MoE we ship.
MAX_REMAP_EXPERTS = 2048


@fx.struct
class _PsumStorage:
    """LDS for the prefix-scan kernels.

    ``lds0``/``lds1`` are ping-pong buffers: each Hillis-Steele step reads one
    and writes the other, then the two swap. ``carry`` accumulates the total of
    the chunks already scanned, so an E wider than the block still gets one
    continuous prefix sum. The trailing 16 is the byte alignment of each array.
    """

    lds0: fx.Array[fx.Int32, MAX_EXPERTS_PER_BLOCK, 16]
    lds1: fx.Array[fx.Int32, MAX_EXPERTS_PER_BLOCK, 16]
    carry: fx.Array[fx.Int32, 1, 16]


@fx.struct
class _RoutePsumStorage:
    """LDS for the fused route+psum kernel.

    Adds ``cnt`` -- the per-expert counter the route phase bumps with LDS
    atomics -- to the ping-pong scan buffers of :class:`_PsumStorage`.
    """

    cnt: fx.Array[fx.Int32, MAX_EXPERTS_PER_BLOCK, 16]
    lds0: fx.Array[fx.Int32, MAX_EXPERTS_PER_BLOCK, 16]
    lds1: fx.Array[fx.Int32, MAX_EXPERTS_PER_BLOCK, 16]


@fx.struct
class _PsumRemapEpStorage:
    """LDS for the EP remap kernel: the scan ping-pong buffers only.

    No ``carry``: EP shards the experts across ranks, so the local count always
    fits one chunk. The buffer left free by the last scan step doubles as the
    per-block copy of the exclusive starts the scatter reads.
    """

    lds0: fx.Array[fx.Int32, MAX_EXPERTS_PER_BLOCK, 16]
    lds1: fx.Array[fx.Int32, MAX_EXPERTS_PER_BLOCK, 16]


@fx.struct
class _PsumRemapStorage:
    """LDS for the remap kernel.

    ``wave_rows`` holds the tile-aligned rows of each wave's experts. ``starts`` is
    what lets the blocks stay independent: each one keeps the full exclusive-start
    table, so the remap resolves ``starts[expert]`` from LDS and never waits on
    another block's scan.
    """

    wave_rows: fx.Array[fx.Int32, 32, 16]
    starts: fx.Array[fx.Int32, MAX_REMAP_EXPERTS, 16]


# The scans below are written out in every kernel rather than shared:
# @flyc.kernel AST-transforms only the decorated body, so a dynamic `for`/`if`
# does not survive being factored into a plain helper.


def build_moe_contiguous_psum_module():
    """JIT launcher: tile-aligned prefix sum over per-expert counts."""

    @flyc.kernel(
        name="moe_contiguous_psum",
        known_block_size=[MAX_EXPERTS_PER_BLOCK, 1, 1],
    )
    def psum_kernel(
        masked_m: fx.Pointer,  # (E,) int32 in
        starts: fx.Pointer,  # (E,) int32 out
        psum: fx.Pointer,  # (E,) int32 out
        contiguous_m: fx.Pointer,  # (1,) int32 out
        experts: Int32,
        tile_m: Int32,
    ):
        # Uint32: every value here is a non-negative count/index, so `<`, `>=`
        # and `//` lower to ult/uge/divui rather than their signed forms.
        tid = fx.Uint32(fx.thread_idx.x)
        tile_v = fx.Uint32(tile_m)
        tile_minus_1 = tile_v - 1

        lds = fx.SharedAllocator().allocate(_PsumStorage).peek()
        lds0 = lds.lds0.ptr
        lds1 = lds.lds1.ptr
        carry = lds.carry.ptr

        m_p = ptr_buf_tensor(masked_m)
        s_p = ptr_buf_tensor(starts)
        p_p = ptr_buf_tensor(psum)
        c_p = ptr_buf_tensor(contiguous_m)

        is_lane0 = tid == 0
        if is_lane0:
            carry[0] = fx.Int32(0)
        gpu.barrier()

        # One Hillis-Steele scan spans exactly one thread per lane, so a single
        # pass covers at most MAX_EXPERTS_PER_BLOCK experts -- it used to be the
        # whole kernel, which silently left starts/psum unwritten for every
        # expert past 512 (Kimi-K3 has 896: garbage offsets, then a memory fault
        # in the GEMM that indexes with them).
        #
        # So sweep E in block-sized chunks instead. Each chunk scans as before
        # and then adds ``carry``, the tile-aligned total of all chunks already
        # scanned, which is what makes the per-chunk scans one continuous prefix
        # sum. ``carry`` has to be LDS, not a register: it is produced by lane 0
        # and consumed by all of them on the next iteration.
        #
        # Lanes past ``experts`` feed 0 into the scan -- they keep the last lane
        # holding the true chunk total, and write no output.
        for base in range(0, experts, MAX_EXPERTS_PER_BLOCK):
            e = fx.Uint32(base) + tid
            in_expert = e < fx.Uint32(experts)
            m_e = fx.Uint32(0)
            if in_expert:
                m_e = fx.Uint32(m_p[e])
            lds0[tid] = fx.Int32((m_e + tile_minus_1) // tile_v * tile_v)
            gpu.barrier()

            src = lds0
            dst = lds1
            for offset in range_constexpr(1, MAX_EXPERTS_PER_BLOCK):
                if const_expr((offset & (offset - 1)) != 0):
                    continue
                val = src[tid]
                has_prev = tid >= offset
                prev = fx.Int32(0)
                if has_prev:
                    prev = src[tid - offset]
                dst[tid] = val + prev
                gpu.barrier()
                src, dst = dst, src

            base_off = carry[0]
            if in_expert:
                is_not_first = tid != 0
                excl = fx.Int32(0)
                if is_not_first:
                    excl = src[tid - 1]
                start = excl + base_off
                s_p[e] = start
                p_p[e] = start + fx.Int32(m_e)

            # Fold this chunk's total in before the next one overwrites lds0.
            chunk_total = src[MAX_EXPERTS_PER_BLOCK - 1]
            gpu.barrier()
            if is_lane0:
                carry[0] = base_off + chunk_total
            gpu.barrier()

        if is_lane0:
            total = carry[0]
            gt = total > fx.Int32(tile_v)
            c_p[0] = gt.select(total, tile_v)

    @flyc.jit
    def launch_psum(
        masked_m: fx.Pointer,
        starts: fx.Pointer,
        psum: fx.Pointer,
        contiguous_m: fx.Pointer,
        experts: fx.Int32,
        tile_m: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        psum_kernel(masked_m, starts, psum, contiguous_m, experts, tile_m).launch(
            grid=(1, 1, 1),
            block=(MAX_EXPERTS_PER_BLOCK, 1, 1),
            stream=stream,
        )

    launch_psum.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }

    return launch_psum


@aot_factory("moe_contiguous_psum_remap")
@functools.cache
def build_moe_contiguous_psum_remap_module(
    packed_expert_map: bool = False, max_experts: int = MAX_REMAP_EXPERTS
):
    """JIT launcher: contiguous psum + in-place masked-to-contiguous row remap.

    The scan spans E and costs nothing; the remap walks every route. Running both
    in one workgroup would pin the remap to a single CU, so instead every block
    re-runs the scan into its own LDS start table and remaps its share of the
    routes -- reading starts from LDS is what keeps the blocks independent. Only
    block 0 writes the global starts/psum/contiguous_m; the expert map's tiles are
    dealt out over the blocks, as one expert can own most of them.

    Every load is issued before the first wait: the counts (a wave scans its
    ``max_experts / 16`` consecutive experts with xor shuffles, the waves' totals
    meet in LDS) and the block's routes.

    Requires ``experts <= max_experts``, a multiple of the block.
    """
    assert max_experts % MAX_EXPERTS_PER_BLOCK == 0
    assert 0 < max_experts <= MAX_REMAP_EXPERTS
    wave_size = get_warp_size()
    waves = MAX_EXPERTS_PER_BLOCK // wave_size
    assert waves <= wave_size
    per_lane = max_experts // MAX_EXPERTS_PER_BLOCK
    routes_per_block = MAX_EXPERTS_PER_BLOCK * REMAP_ROUTES_PER_LANE

    @flyc.kernel(
        name=(
            f"moe_contiguous_psum_remap_e{max_experts}"
            f"{'_packed' if packed_expert_map else ''}"
        ),
        known_block_size=[MAX_EXPERTS_PER_BLOCK, 1, 1],
    )
    def psum_remap_kernel(
        masked_m: fx.Pointer,
        topids_to_rows: fx.Pointer,
        starts: fx.Pointer,
        psum: fx.Pointer,
        contiguous_m: fx.Pointer,
        expert_tile_map: fx.Pointer,
        numel: Int32,
        experts: Int32,
        route_max_m: Int32,
        tile_m: Int32,
        expert_tile_m: Int32,
        num_valid_routes: fx.Pointer,
        row_to_token: fx.Pointer,
        topk: Int32,
        blocks: Int32,
    ):
        zero = fx.Int32(0)
        tid = fx.Uint32(fx.thread_idx.x)
        bid = fx.Uint32(fx.block_idx.x)
        wave = fx.Uint32(rocdl.readfirstlane(T.i32, fx.Uint32(tid // wave_size)))
        lane = tid - wave * wave_size
        is_blk0 = bid == 0
        tile_v = fx.Uint32(tile_m)

        m_p = ptr_buf_tensor(masked_m)
        rows_p = ptr_buf_tensor(topids_to_rows)
        r2t_p = ptr_buf_tensor(row_to_token)
        s_p = ptr_buf_tensor(starts)
        p_p = ptr_buf_tensor(psum)
        c_p = ptr_buf_tensor(contiguous_m)
        expert_map_p = ptr_buf_tensor(
            expert_tile_map,
            fx.Int64 if packed_expert_map else fx.Int32,
        )

        expert_ids = [
            (wave * per_lane + i) * wave_size + lane for i in range_constexpr(per_lane)
        ]
        in_range = [e < fx.Uint32(experts) for e in expert_ids]
        counts = [
            m_p[ok.select(e, fx.Uint32(0))] for e, ok in zip(expert_ids, in_range)
        ]
        routes = [
            bid * routes_per_block + tid + j * MAX_EXPERTS_PER_BLOCK
            for j in range_constexpr(REMAP_ROUTES_PER_LANE)
        ]
        raw_rows = [
            rows_p[(route < fx.Uint32(numel)).select(route, fx.Uint32(0))]
            for route in routes
        ]
        counts = [
            fx.Uint32(ok.select(fx.Int32(n), zero)) for n, ok in zip(counts, in_range)
        ]

        lds = fx.SharedAllocator().allocate(_PsumRemapStorage).peek()
        wave_rows = lds.wave_rows.ptr
        starts_lds = lds.starts.ptr

        # The wave's own prefix: lane l holds experts l + wave_size * i of its range, one
        # butterfly per i, whose total ends up in every lane.
        aligned = [fx.Int32((n + tile_v - 1) // tile_v * tile_v) for n in counts]
        inclusive = list(aligned)
        totals = list(aligned)
        for offset in range_constexpr(1, wave_size):
            if const_expr((offset & (offset - 1)) != 0):
                continue
            upper = (lane & fx.Uint32(offset)) != fx.Uint32(0)
            for i in range_constexpr(per_lane):
                peer = fx.shuffle_xor(totals[i], offset, wave_size)
                inclusive[i] = inclusive[i] + upper.select(peer, zero)
                totals[i] = totals[i] + peer
        local_starts = []
        rows_before = zero
        for i in range_constexpr(per_lane):
            local_starts.append(rows_before + inclusive[i] - aligned[i])
            rows_before = rows_before + totals[i]
        if lane == 0:
            wave_rows[wave] = rows_before
        gpu.barrier()

        # The rows of the waves below, and of all of them.
        other = fx.Int32(wave_rows[(lane < waves).select(lane, fx.Uint32(0))])
        below = (lane < wave).select(other, zero)
        total = (lane < waves).select(other, zero)
        for offset in range_constexpr(1, wave_size):
            if const_expr((offset & (offset - 1)) != 0):
                continue
            below = below + fx.shuffle_xor(below, offset, wave_size)
            total = total + fx.shuffle_xor(total, offset, wave_size)
        expert_starts = [start + below for start in local_starts]
        for i in range_constexpr(per_lane):
            starts_lds[expert_ids[i]] = expert_starts[i]
        if is_blk0:
            for i in range_constexpr(per_lane):
                if in_range[i]:
                    s_p[expert_ids[i]] = expert_starts[i]
                    p_p[expert_ids[i]] = expert_starts[i] + fx.Int32(counts[i])
            if tid == 0:
                c_p[0] = (total > fx.Int32(tile_v)).select(total, fx.Int32(tile_v))
        gpu.barrier()

        # Use map to find experts instead of binary search
        expert_map_is_set = fx.Int64(ptrtoint(expert_tile_map)) != 0
        if expert_map_is_set:
            fine_tile = fx.Uint32(expert_tile_m)
            for i in range_constexpr(per_lane):
                map_start = fx.Uint32(expert_starts[i]) // fine_tile
                map_count = fx.Uint32(aligned[i]) // fine_tile
                for local_tile in range(bid, map_count, fx.Uint32(blocks)):
                    if const_expr(packed_expert_map):
                        expert_end = fx.Uint32(expert_starts[i]) + counts[i]
                        # bit 31 flags that this expert's weights are
                        # reusable (reuse_resident_b policy).
                        reusable = (fx.Uint32(local_tile) > 0).select(
                            fx.Int64(1 << 31), fx.Int64(0)
                        )
                        expert_map_p[map_start + fx.Uint32(local_tile)] = (
                            (fx.Int64(expert_end) << fx.Int64(32))
                            | fx.Int64(expert_ids[i])
                            | reusable
                        )
                    else:
                        expert_map_p[map_start + fx.Uint32(local_tile)] = fx.Int32(
                            expert_ids[i]
                        )

        # Only remap valid routes ([0, valid_route_count)); dead-tail routes hold
        # unwritten rows from the route kernel and must not be used as a row index.
        # When truncation is disabled the caller passes a null pointer instead of a
        # (1,) tensor, so the load must not run unconditionally.
        num_valid_routes_is_set = fx.Int64(ptrtoint(num_valid_routes)) != 0
        valid_route_count = fx.Uint32(numel)
        if num_valid_routes_is_set:
            valid_route_count = fx.Uint32(
                ptr_buf_tensor(num_valid_routes)[fx.Uint32(0)]
            )
        write_row_to_token = fx.Int64(ptrtoint(row_to_token)) != 0
        m = fx.Uint32(route_max_m)
        for j in range_constexpr(REMAP_ROUTES_PER_LANE):
            # An EP route with no grouped row carries the negative
            # DROPPED_ROUTE_ROW sentinel: the row math would turn it into a wild
            # expert index, and downstream consumers check for the sentinel, so
            # leave the slot untouched.
            row_is_mapped = (fx.Int32(raw_rows[j]) >= 0) & (
                routes[j] < valid_route_count
            )
            if row_is_mapped:
                row = fx.Uint32(raw_rows[j])
                expert = row // m
                final_row = fx.Uint32(starts_lds[expert]) + (row - expert * m)
                rows_p[routes[j]] = final_row
                if write_row_to_token:
                    r2t_p[final_row] = routes[j] // fx.Uint32(topk)

    @flyc.jit
    def launch_psum_remap(
        masked_m: fx.Pointer,
        topids_to_rows: fx.Pointer,
        starts: fx.Pointer,
        psum: fx.Pointer,
        contiguous_m: fx.Pointer,
        expert_tile_map: fx.Pointer,
        numel: fx.Int32,
        experts: fx.Int32,
        route_max_m: fx.Int32,
        tile_m: fx.Int32,
        expert_tile_m: fx.Int32,
        num_valid_routes: fx.Pointer,
        row_to_token: fx.Pointer,
        topk: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        blocks = (fx.Int32(numel) + routes_per_block - 1) // routes_per_block
        blocks = (blocks > 0).select(blocks, fx.Int32(1))
        psum_remap_kernel(
            masked_m,
            topids_to_rows,
            starts,
            psum,
            contiguous_m,
            expert_tile_map,
            numel,
            experts,
            route_max_m,
            tile_m,
            expert_tile_m,
            num_valid_routes,
            row_to_token,
            topk,
            blocks,
        ).launch(
            grid=(fx.Int64(blocks), 1, 1),
            block=(MAX_EXPERTS_PER_BLOCK, 1, 1),
            stream=stream,
        )

    launch_psum_remap.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }

    return launch_psum_remap


def build_moe_contiguous_psum_remap_ep_module():
    """psum + masked->contiguous remap, fused with the gemm2 EP ep_rowmap build.

    Same prefix-sum and in-place row remap as
    ``build_moe_contiguous_psum_remap_module``, but the remap pass also scatters,
    for each kept local route, the packed dest (origin_pe*slot_stride +
    origin_lid*topk + k) plus f32 weight bits into ep_rowmap[final_row], reusing
    the row it just computed. ep_rowmap is a flat (cap_rows+1, 2) i32 tensor;
    rows no kept route claims keep the -1 sentinel the host memset wrote.
    """

    @flyc.kernel(
        name="moe_contiguous_psum_remap_ep",
        known_block_size=[MAX_EXPERTS_PER_BLOCK, 1, 1],
    )
    def psum_remap_ep_kernel(
        masked_m: fx.Pointer,
        topids_to_rows: fx.Pointer,
        starts: fx.Pointer,
        psum: fx.Pointer,
        contiguous_m: fx.Pointer,
        experts: Int32,
        route_max_m: Int32,
        tile_m: Int32,
        num_valid_routes: fx.Pointer,
        gather_w: fx.Pointer,  # (numel,) bf16, 0 for dropped/remote
        tis: fx.Pointer,  # (recv_cap,) i32 recv_slot -> origin enc
        ep_rowmap: fx.Pointer,  # (cap_rows+1, 2) i32 flat out
        topk: Int32,
        max_tok: Int32,
        slot_stride: Int32,
        row_to_token: fx.Pointer,
    ):
        # Uint32 for the same reason as psum_remap_kernel: all counts/indices.
        tid = fx.Uint32(fx.thread_idx.x)
        tile_v = fx.Uint32(tile_m)
        tile_minus_1 = tile_v - 1

        lds = fx.SharedAllocator().allocate(_PsumRemapEpStorage).peek()
        lds0 = lds.lds0.ptr
        lds1 = lds.lds1.ptr

        m_p = ptr_buf_tensor(masked_m)
        rows_p = ptr_buf_tensor(topids_to_rows)
        s_p = ptr_buf_tensor(starts)
        p_p = ptr_buf_tensor(psum)
        c_p = ptr_buf_tensor(contiguous_m)
        w_p = ptr_buf_tensor(gather_w, fx.BFloat16)
        tis_p = ptr_buf_tensor(tis)
        ep_p = ptr_buf_tensor(ep_rowmap)
        r2t_p = ptr_buf_tensor(row_to_token)

        # Lanes past ``experts`` stay out of the scan entirely: they never write
        # lds0, and an in-range lane only ever reads indices below its own, so
        # it never picks up their uninitialised slots.
        in_expert = tid < fx.Uint32(experts)
        if in_expert:
            m_e = fx.Uint32(m_p[tid])
            lds0[tid] = fx.Int32((m_e + tile_minus_1) // tile_v * tile_v)

        gpu.barrier()

        src = lds0
        dst = lds1
        for offset in range_constexpr(1, MAX_EXPERTS_PER_BLOCK):
            if const_expr((offset & (offset - 1)) != 0):
                continue
            if in_expert:
                val = src[tid]
                has_prev = tid >= offset
                prev = fx.Int32(0)
                if has_prev:
                    prev = src[tid - offset]
                dst[tid] = val + prev
            gpu.barrier()
            src, dst = dst, src

        bid = fx.Uint32(fx.block_idx.x)
        gtid = bid * MAX_EXPERTS_PER_BLOCK + tid
        is_blk0 = bid == 0
        # Multi-block: every block keeps its exclusive per-expert starts in LDS so the
        # grid-strided scatter reads starts from LDS (never global -> no cross-block
        # barrier). Only block 0 writes the global starts/psum/contiguous_m outputs.
        starts_lds = dst  # spare ping-pong buffer now holds the exclusive starts
        if in_expert:
            is_not_first = tid != 0
            start = fx.Int32(0)
            if is_not_first:
                start = src[tid - 1]
            starts_lds[tid] = start
            if is_blk0:
                m_tid = m_p[tid]
                s_p[tid] = start
                p_p[tid] = start + fx.Int32(m_tid)
                is_last = tid == fx.Uint32(experts) - 1
                if is_last:
                    total = src[tid]
                    gt = total > fx.Int32(tile_v)
                    c_p[0] = gt.select(total, tile_v)

        gpu.barrier()

        # ep_rowmap is pre-filled with the (-1, 0) sentinel by a host-side memset
        # ordered before this launch, so the scatter below only writes kept rows.
        nvr = fx.Uint32(ptr_buf_tensor(num_valid_routes)[fx.Uint32(0)])
        topk_v = fx.Uint32(topk)
        write_row_to_token = fx.Int64(ptrtoint(row_to_token)) != 0
        max_tok_v = fx.Uint32(max_tok)
        # Fused remap + ep_rowmap scatter over valid routes ([0, nvr)).
        for route in range(gtid, nvr, EP_REMAP_NBLK * MAX_EXPERTS_PER_BLOCK):
            row_raw = rows_p[route]
            # A route with no grouped row carries DROPPED_ROUTE_ROW: the
            # masked->contiguous math would turn it into a wild expert index (OOB
            # LDS read of starts) and there is nothing to scatter. The route
            # kernel gives exactly the gather_w == 0 routes this sentinel.
            row_is_mapped = fx.Int32(row_raw) >= 0
            if row_is_mapped:
                row = fx.Uint32(row_raw)
                m = fx.Uint32(route_max_m)
                expert = row // m
                slot = row - expert * m
                final_row = fx.Uint32(starts_lds[expert]) + slot
                rows_p[route] = final_row
                if write_row_to_token:
                    r2t_p[final_row] = route // topk_v
                # ep_rowmap scatter for this row: packed dest + f32 weight bits.
                w_f32 = w_p[route].to(fx.Float32)
                t = fx.Uint32(route) // topk_v
                k = fx.Uint32(route) - t * topk_v
                enc = fx.Uint32(tis_p[t])
                origin_pe = enc // max_tok_v
                origin_lid = enc - origin_pe * max_tok_v
                packed = origin_pe * fx.Uint32(slot_stride) + origin_lid * topk_v + k
                ep_base = final_row * 2
                ep_p[ep_base] = packed
                ep_p[ep_base + 1] = w_f32.bitcast(fx.Int32)

    @flyc.jit
    def launch_psum_remap_ep(
        masked_m: fx.Pointer,
        topids_to_rows: fx.Pointer,
        starts: fx.Pointer,
        psum: fx.Pointer,
        contiguous_m: fx.Pointer,
        experts: fx.Int32,
        route_max_m: fx.Int32,
        tile_m: fx.Int32,
        num_valid_routes: fx.Pointer,
        gather_w: fx.Pointer,
        tis: fx.Pointer,
        ep_rowmap: fx.Pointer,
        topk: fx.Int32,
        max_tok: fx.Int32,
        slot_stride: fx.Int32,
        row_to_token: fx.Pointer,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        psum_remap_ep_kernel(
            masked_m,
            topids_to_rows,
            starts,
            psum,
            contiguous_m,
            experts,
            route_max_m,
            tile_m,
            num_valid_routes,
            gather_w,
            tis,
            ep_rowmap,
            topk,
            max_tok,
            slot_stride,
            row_to_token,
        ).launch(
            grid=(EP_REMAP_NBLK, 1, 1),
            block=(MAX_EXPERTS_PER_BLOCK, 1, 1),
            stream=stream,
        )

    launch_psum_remap_ep.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }

    return launch_psum_remap_ep


@aot_factory("moe_route_psum_fused")
@functools.cache
def build_moe_route_psum_fused_module(emit_aux: bool = True):
    """JIT launcher: single-workgroup fused route + atomic + psum + remap.

    For small token counts every route fits in one workgroup, so the three
    pre-GEMM launches (route-maps, contiguous-psum, remap) collapse into one
    kernel. The per-expert atomic counter lives in LDS (workgroup-scope
    atomics, no global round-trip), and the tile-aligned prefix sum + in-place
    masked->contiguous row remap reuse the single-block scan below.

    Outputs match ``topids_to_rows`` (contiguous layout) + ``masked_m`` counts
    + ``psum`` (m_tile_map) of the split-kernel path bit-for-bit.
    """

    wave_size = get_warp_size()
    num_waves = MAX_EXPERTS_PER_BLOCK // wave_size

    @flyc.kernel(
        name="moe_route_psum_fused" + ("" if emit_aux else "_lean"),
        known_block_size=[MAX_EXPERTS_PER_BLOCK, 1, 1],
    )
    def route_psum_fused_kernel(
        topk_ids: fx.Pointer,  # (numel,) i32 in
        topids_to_rows: fx.Pointer,  # (numel,) i32 out (contiguous rows)
        masked_m: fx.Pointer,  # (E,) i32 out (per-expert counts)
        starts: fx.Pointer,  # (E,) i32 out (contiguous row base per expert)
        psum: fx.Pointer,  # (E,) i32 out (= m_tile_map)
        expert_tile_map: fx.Pointer,  # optional fine tile -> expert i32 map
        numel: Int32,
        experts: Int32,
        max_m: Int32,
        tile_m: Int32,
        expert_tile_m: Int32,
    ):
        # Uint32: every value here is a non-negative count/index, so `<`, `>=`
        # and `//` lower to ult/uge/divui rather than their signed forms.
        tid = fx.Uint32(fx.thread_idx.x)
        tile_v = fx.Uint32(tile_m)
        tile_minus_1 = tile_v - 1

        lds = fx.SharedAllocator().allocate(_RoutePsumStorage).peek()
        lds_cnt = lds.cnt.ptr
        lds0 = lds.lds0.ptr
        lds1 = lds.lds1.ptr

        topk_p = ptr_buf_tensor(topk_ids)
        rows_p = ptr_buf_tensor(topids_to_rows)
        m_p = ptr_buf_tensor(masked_m)
        s_p = ptr_buf_tensor(starts)
        p_p = ptr_buf_tensor(psum)
        expert_map_p = ptr_buf_tensor(expert_tile_map)

        in_expert = tid < fx.Uint32(experts)

        # Phase A: zero the LDS per-expert atomic counter.
        if in_expert:
            lds_cnt[tid] = fx.Int32(0)
        gpu.barrier()

        # Phase B: route + workgroup-scope LDS atomic -> masked-layout rows.
        # The allocator's typed pointer keeps the counter in shared memory.
        # A route to expert -1, or to an id at or past E, claims no slot and
        # gets DROPPED_ROUTE_ROW, as in the split-kernel route. The store is in
        # the else so a valid route is written once.
        numel_i32 = fx.Uint32(numel)
        for route_i32 in range(tid, numel_i32, MAX_EXPERTS_PER_BLOCK):
            e = fx.Int32(topk_p[route_i32])
            routed = (e >= fx.Int32(0)) & (e < experts)
            if routed:
                ptr = lds_cnt + e
                slot = fx.atomic_add(ptr, fx.Int32(1), syncscope="workgroup")
                row = fx.Uint32(slot) + fx.Uint32(e) * fx.Uint32(max_m)
                rows_p[route_i32] = row
            else:
                rows_p[route_i32] = fx.Int32(DROPPED_ROUTE_ROW)
        gpu.barrier()

        # Phase C: tile-aligned scan. Scan within each wave in registers, then
        # scan the wave totals with one wave (0).

        # first subphase of psum reducing, local psums
        lane = fx.Int32(tid % wave_size)
        wave = fx.Int32(tid // wave_size)
        aligned_rows = fx.Int32(0)
        # round expert count up so all experts begin on a gemm tile boundary
        if in_expert:
            m = fx.Uint32(lds_cnt[tid])
            aligned_rows = fx.Int32((m + tile_minus_1) // tile_v * tile_v)
            if const_expr(emit_aux):
                m_p[tid] = m
        # find local psum counts in each wave
        inclusive = _warp_inclusive_prefix_i32(aligned_rows, lane, wave_size)
        if lane == wave_size - 1:
            lds0[wave] = inclusive
        gpu.barrier()

        # second subphase of psum reducing, accumulate partial psums in one wave
        if wave == 0:
            active = lane < num_waves
            safe_lane = active.select(lane, fx.Int32(0))
            wave_total = active.select(lds0[safe_lane], fx.Int32(0))
            wave_offset = (
                _warp_inclusive_prefix_i32(wave_total, lane, wave_size) - wave_total
            )
            if active:
                lds0[lane] = wave_offset
        gpu.barrier()

        # define beginning + end of token rows for each expert
        if in_expert:
            start = lds0[wave] + inclusive - aligned_rows
            m_tid = lds_cnt[tid]
            lds1[tid] = start
            if const_expr(emit_aux):
                s_p[tid] = start
            p_p[tid] = start + m_tid
            expert_map_is_set = fx.Int64(ptrtoint(expert_tile_map)) != 0
            if expert_map_is_set:
                aligned_rows = (fx.Uint32(m_tid) + tile_minus_1) // tile_v * tile_v
                fine_tile = fx.Uint32(expert_tile_m)
                map_start = fx.Uint32(start) // fine_tile
                map_count = aligned_rows // fine_tile
                for local_tile in range(map_count):
                    expert_map_p[map_start + fx.Uint32(local_tile)] = fx.Int32(tid)
        gpu.barrier()

        # Phase D: in-place masked -> contiguous row remap.
        for route_i32 in range(tid, numel_i32, MAX_EXPERTS_PER_BLOCK):
            row_raw = rows_p[route_i32]
            if fx.Int32(row_raw) >= 0:
                row = fx.Uint32(row_raw)
                m = fx.Uint32(max_m)
                expert = row // m
                slot = row - expert * m
                start = fx.Uint32(lds1[expert])
                rows_p[route_i32] = start + slot

    @flyc.jit
    def launch_route_psum_fused(
        topk_ids: fx.Pointer,
        topids_to_rows: fx.Pointer,
        masked_m: fx.Pointer,
        starts: fx.Pointer,
        psum: fx.Pointer,
        expert_tile_map: fx.Pointer,
        numel: fx.Int32,
        experts: fx.Int32,
        max_m: fx.Int32,
        tile_m: fx.Int32,
        expert_tile_m: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        route_psum_fused_kernel(
            topk_ids,
            topids_to_rows,
            masked_m,
            starts,
            psum,
            expert_tile_map,
            numel,
            experts,
            max_m,
            tile_m,
            expert_tile_m,
        ).launch(
            grid=(1, 1, 1),
            block=(MAX_EXPERTS_PER_BLOCK, 1, 1),
            stream=stream,
        )

    launch_route_psum_fused.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }

    return launch_route_psum_fused
