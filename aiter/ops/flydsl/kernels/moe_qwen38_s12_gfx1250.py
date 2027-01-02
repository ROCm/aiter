# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Decode MoE GEMM1 (with its requant epilogue) and GEMM2 in one launch (gfx1250).

One workgroup cluster per m-tile of the contiguous rows: workgroup ``j`` runs
n-tile ``j`` of GEMM1 (``j < n_tiles1``) and then n-tile ``j`` of GEMM2
(``j < n_tiles2``) on the m-tile's requantized rows, which the GEMM1 tiles of
its own cluster wrote. A cluster barrier between the two hands the rows over.
Nothing waits outside its own cluster and the hardware co-schedules a
cluster, so there is no residency precondition (occupancy only decides how
many clusters run at once).

Each tile runs the tile body of the grouped launches (``build_gemm_a8w4_tdm_task``)
with their K-side parameters, so every GEMM1 row and every GEMM2 output is
bit-identical to the two-launch path.

Hand-off: the GEMM1 body retires its TDM payload store (SCOPE_DEV) and its
e8m0 scale stores before its closing barrier; a cluster-scope release before
the barrier signal and an acquire after the wait make them visible to the
GEMM2 loads, as in the decode front end. Only GEMM2's A / A-scale waves wait:
its weight loads start under the barrier. Every workgroup signals the cluster
barrier once and does not end before it completes: a workgroup without a GEMM2
tile (GEMM1 has more n-tiles, or the m-tile is past the rows) waits on one
wave. GEMM2 may run on fewer waves than GEMM1's split-K workgroup: the spare
waves end after the workgroup barrier, and an ended wave leaves it.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.rocdl import cluster
from flydsl.expr.typing import Constexpr, T

from .gemm_common_gfx1250 import INST_PREFETCH, prefetch_kernel_code
from .kernels_common import ceildiv
from .mxfp4_preshuffle_gfx1250_tdm import (
    AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE,
    build_gemm_a8w4_tdm_task,
)
from .tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    ptr_buf_tensor,
)

#: gfx12 CPol SCOPE field (bits [4:3]) at device scope: GEMM1's rows are read
#: back by the other workgroups of the cluster.
SCOPE_DEV = 2 << 3
WAVE = 32
MAX_CLUSTER = 16
#: Every workgroup of a cluster must be resident at once, one per WGP at most.
LDS_PER_WGP = 320 * 1024


def build_s12_tasks(
    *,
    N1,
    K1,
    tile_m,
    tile_n1,
    tile_k1,
    m_warp1,
    n_warp1,
    num_buffers1,
    k_waves1,
    stage1_act,
    quant_wmma_rep,
    waves_per_tensor1,
    N2,
    K2,
    tile_n2,
    tile_k2,
    m_warp2,
    n_warp2,
    num_buffers2,
    waves_per_tensor2,
    out_is_f16,
    a_is_fp4,
    n_experts,
    next_stage_prefetch,
    tdm_b_th,
    lds_soa_load_interleave,
    rolled_drain,
    ds_first_n,
    mma_prio,
    w_pad=0,
    lds_holder=None,
    meta_holder=None,
    a_ready_holder=None,
):
    """The two tile bodies and the launch geometry ``(task1, task2, block,
    waves1, waves2, n_tiles1, n_tiles2, lds_bytes, attrs)``. The GEMM2 body's
    A / A-scale waves call ``a_ready_holder[0]`` before their first A load;
    its B loads do not wait. ``w_pad``: the stored experts are this much wider
    than K2 (GEMM1's N, gate and up together, by twice that)."""
    common = dict(
        tile_m=tile_m,
        out_is_f16=out_is_f16,
        a_is_fp4=a_is_fp4,
        n_experts=n_experts,
        has_bias=0,
        cluster_n=1,
        cluster_m=1,
        next_stage_prefetch=next_stage_prefetch,
        tdm_b_th=tdm_b_th,
        enable_ep_scatter=0,
        ep_arena_handle=0,
        ep_combine_input_offset=0,
        ep_slot_stride_bytes=0,
        ep_destination_stride=0,
        ep_world_size=0,
        ep_quant_bits=0,
        row_major_ascale=0,
        a_row_stride_bytes=0,
        a_scale_row_stride_bytes=0,
        lds_soa_load_interleave=lds_soa_load_interleave,
        persistent_workers=1,
        rolled_drain=rolled_drain,
        a_preshuffled=0,
        m_align=0,
        explicit_tile=1,
        lds_base=[None] if lds_holder is None else lds_holder,
        tile_meta=[None] if meta_holder is None else meta_holder,
        ds_first_n=ds_first_n,
        mma_prio=mma_prio,
    )
    task1, block1, _, _, layout1 = build_gemm_a8w4_tdm_task(
        K=K1,
        tile_n=tile_n1,
        tile_k=tile_k1,
        m_warp=m_warp1,
        n_warp=n_warp1,
        num_buffers=num_buffers1,
        stage1_act=stage1_act,
        stage1_quant_out=1,
        quant_wmma_rep=quant_wmma_rep,
        num_waves_per_tensor_tdm=waves_per_tensor1,
        tdm_as_in_prologue=0,
        k_waves=k_waves1,
        explicit_k_waves=int(k_waves1 > 1),
        c_cache_modifier=SCOPE_DEV,
        b_pad_n=2 * w_pad,
        **common,
    )
    task2, block2, _, _, layout2 = build_gemm_a8w4_tdm_task(
        K=K2,
        tile_n=tile_n2,
        tile_k=tile_k2,
        m_warp=m_warp2,
        n_warp=n_warp2,
        num_buffers=num_buffers2,
        stage1_act=0,
        stage1_quant_out=0,
        quant_wmma_rep=1,
        num_waves_per_tensor_tdm=waves_per_tensor2,
        # GEMM2's A is GEMM1's output: no A loads in its prologue, before the wait.
        tdm_as_in_prologue=0,
        a_ready=a_ready_holder,
        b_pad_k=w_pad,
        **common,
    )
    assert N1 % tile_n1 == 0 and N2 % tile_n2 == 0
    n_tiles1 = N1 // tile_n1
    n_tiles2 = N2 // tile_n2
    assert max(n_tiles1, n_tiles2) <= MAX_CLUSTER
    # Spare waves can sit out GEMM2 (they end), not GEMM1.
    assert block1 >= block2
    block = block1
    attrs = {**layout2["kernel_attrs"], **layout1["kernel_attrs"]}
    lds_bytes = max(layout1["arena_total"], layout2["arena_total"])
    return (
        task1,
        task2,
        block,
        block1 // WAVE,
        block2 // WAVE,
        n_tiles1,
        n_tiles2,
        lds_bytes,
        attrs,
    )


@flyc.jit
def launch_moe_qwen38_s12(
    arg_out: fx.Pointer,
    arg_a2: fx.Pointer,
    arg_a2_scale: fx.Pointer,
    arg_a1: fx.Pointer,
    arg_w1: fx.Pointer,
    arg_a1_scale: fx.Pointer,
    arg_w1_scale: fx.Pointer,
    arg_w2: fx.Pointer,
    arg_w2_scale: fx.Pointer,
    arg_psum: fx.Pointer,
    i32_m: fx.Int32,
    f32_swiglu_limit: fx.Float32,
    stream: fx.Stream,
    N1: Constexpr[int],
    K1: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n1: Constexpr[int],
    tile_k1: Constexpr[int],
    m_warp1: Constexpr[int],
    n_warp1: Constexpr[int],
    num_buffers1: Constexpr[int],
    k_waves1: Constexpr[int],
    stage1_act: Constexpr[int],
    quant_wmma_rep: Constexpr[int],
    waves_per_tensor1: Constexpr[int],
    N2: Constexpr[int],
    K2: Constexpr[int],
    tile_n2: Constexpr[int],
    tile_k2: Constexpr[int],
    m_warp2: Constexpr[int],
    n_warp2: Constexpr[int],
    num_buffers2: Constexpr[int],
    waves_per_tensor2: Constexpr[int],
    out_is_f16: Constexpr[int],
    a_is_fp4: Constexpr[int],
    n_experts: Constexpr[int],
    next_stage_prefetch: Constexpr[int],
    tdm_b_th: Constexpr[int],
    lds_soa_load_interleave: Constexpr[int],
    rolled_drain: Constexpr[int],
    ds_first_n: Constexpr[int],
    mma_prio: Constexpr[int],
    w_pad: Constexpr[int],
):
    """``arg_out`` is the (contiguous_m, N2) GEMM2 output, ``arg_a2`` /
    ``arg_a2_scale`` the GEMM1 output (fp8 payload, preshuffled e8m0 scales)
    that GEMM2 reads back, ``arg_psum`` the (E,) unpadded expert ends with
    every expert starting on a ``tile_m`` boundary. ``i32_m`` is contiguous_m
    (the launch capacity)."""
    lds_holder = [None]
    meta_holder = [None]
    a_ready_holder = [None]
    (
        task1,
        task2,
        block,
        _,
        waves2,
        n_tiles1,
        n_tiles2,
        lds_bytes,
        attrs,
    ) = build_s12_tasks(
        N1=N1,
        K1=K1,
        tile_m=tile_m,
        tile_n1=tile_n1,
        tile_k1=tile_k1,
        m_warp1=m_warp1,
        n_warp1=n_warp1,
        num_buffers1=num_buffers1,
        k_waves1=k_waves1,
        stage1_act=stage1_act,
        quant_wmma_rep=quant_wmma_rep,
        waves_per_tensor1=waves_per_tensor1,
        N2=N2,
        K2=K2,
        tile_n2=tile_n2,
        tile_k2=tile_k2,
        m_warp2=m_warp2,
        n_warp2=n_warp2,
        num_buffers2=num_buffers2,
        waves_per_tensor2=waves_per_tensor2,
        out_is_f16=out_is_f16,
        a_is_fp4=a_is_fp4,
        n_experts=n_experts,
        next_stage_prefetch=next_stage_prefetch,
        tdm_b_th=tdm_b_th,
        lds_soa_load_interleave=lds_soa_load_interleave,
        rolled_drain=rolled_drain,
        ds_first_n=ds_first_n,
        mma_prio=mma_prio,
        w_pad=w_pad,
        lds_holder=lds_holder,
        meta_holder=meta_holder,
        a_ready_holder=a_ready_holder,
    )
    # The caller lowers GEMM1's buffers until this holds, or takes the two launches.
    assert (
        lds_bytes <= LDS_PER_WGP
    ), f"S12 needs {lds_bytes} B of LDS per workgroup, more than a WGP's {LDS_PER_WGP}"
    width = max(n_tiles1, n_tiles2)

    def take_gemm1_rows():
        cluster.cluster_wait()
        fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Acquire)

    # Only waves that load A wait; the barrier completes on the signals.
    a_ready_holder[0] = take_gemm1_rows

    @flyc.kernel(
        name=(
            f"moe_qwen38_s12_t{tile_m}_n{tile_n1}x{tile_n2}_w{n_warp1}x{n_warp2}"
            f"_kw{k_waves1}_b{num_buffers1}x{num_buffers2}_K{K1}x{K2}_act{stage1_act}"
            f"{f'_wpad{w_pad}' if w_pad else ''}"
        ),
        known_block_size=[block, 1, 1],
    )
    def kernel(
        arg_out: fx.Pointer,
        arg_a2: fx.Pointer,
        arg_a2_scale: fx.Pointer,
        arg_a1: fx.Pointer,
        arg_w1: fx.Pointer,
        arg_a1_scale: fx.Pointer,
        arg_w1_scale: fx.Pointer,
        arg_w2: fx.Pointer,
        arg_w2_scale: fx.Pointer,
        arg_psum: fx.Pointer,
        i32_m: fx.Int32,
        f32_swiglu_limit: fx.Float32,
    ):
        if const_expr(INST_PREFETCH):
            prefetch_kernel_code(block // WAVE)
        smem = fx.SharedAllocator(static=False)
        arena_ptr = smem.allocate(lds_bytes, 128)._ptr
        lds_holder[0] = arena_ptr

        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % WAVE
        wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // WAVE))
        bid = fx.Int32(fx.block_idx.x)
        # The cluster is the m-tile: every member sees the same has_work.
        m_tile = bid // width
        n_tile = bid - m_tile * width
        blk_m = m_tile * tile_m

        psum_t = ptr_buf_tensor(arg_psum)
        valid_rows = fx.Int32(psum_t[n_experts - 1])
        has_work = blk_m < valid_rows
        # The owning expert is the count of experts ending at or before blk_m
        # (psum is sorted), as in the tile body's own lookup. Past the last
        # expert it is E (clamped below; those tiles do no work).
        hits = fx.Int32(0)
        for i in range_constexpr(ceildiv(n_experts, WAVE)):
            e_idx = lane + i * WAVE
            if const_expr((i + 1) * WAVE <= n_experts):
                end_e = fx.Int32(psum_t[e_idx])
                hits = hits + (end_e <= blk_m).select(1, 0)
            else:
                e_ok = e_idx < n_experts
                end_e = fx.Int32(psum_t[e_ok.select(e_idx, n_experts - 1)])
                hits = hits + (e_ok & (end_e <= blk_m)).select(1, 0)
        for sh in range_constexpr(int.bit_length(WAVE) - 1):
            hits = hits + hits.shuffle_xor(fx.Int32(1 << sh), fx.Int32(WAVE))
        expert = fx.Int32(rocdl.readfirstlane(T.i32, hits))
        expert = (expert < n_experts).select(expert, fx.Int32(n_experts - 1))
        rows = fx.Int32(psum_t[expert]) - blk_m
        rows = fx.Int32(
            rocdl.readfirstlane(T.i32, (rows < tile_m).select(rows, fx.Int32(tile_m)))
        )
        meta_holder[0] = (expert, rows)

        if has_work & (n_tile < n_tiles1):
            task1(
                arg_a2,
                arg_a1,
                arg_w1,
                arg_a1_scale,
                arg_w1_scale,
                arg_psum,
                arg_a1,
                arg_a2_scale,
                arg_a2,
                arg_a2,
                i32_m,
                fx.Int32(N1),
                f32_swiglu_limit,
                fx.Float32(1.0),
                fx.Float32(1.0),
                m_tile,
                n_tile,
            )
        # The GEMM1 body ends in a workgroup barrier after every wave's
        # storecnt and tensorcnt waits; publish its rows to the cluster.
        fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Release)
        gpu.barrier()
        cluster.cluster_signal_once_per_wg()
        # A workgroup may not end before a barrier it signalled completes. Those
        # with a GEMM2 tile wait in their A loads; the others (past GEMM2's tiles,
        # or in a cluster without rows) wait here.
        if (wave == 0) & ((n_tile >= n_tiles2) | (blk_m >= valid_rows)):
            cluster.cluster_wait()
        if wave < waves2:
            if has_work & (n_tile < n_tiles2):
                task2(
                    arg_out,
                    arg_a2,
                    arg_w2,
                    arg_a2_scale,
                    arg_w2_scale,
                    arg_psum,
                    arg_out,
                    arg_out,
                    arg_out,
                    arg_out,
                    i32_m,
                    fx.Int32(N2),
                    fx.Float32(0.0),
                    fx.Float32(1.0),
                    fx.Float32(1.0),
                    m_tile,
                    n_tile,
                )

    m_tiles = ceildiv(i32_m, tile_m)
    kernel(
        arg_out,
        arg_a2,
        arg_a2_scale,
        arg_a1,
        arg_w1,
        arg_a1_scale,
        arg_w1_scale,
        arg_w2,
        arg_w2_scale,
        arg_psum,
        i32_m,
        f32_swiglu_limit,
        value_attrs={**attrs, "rocdl.cluster_dims": f"{width},1,1"},
    ).launch(
        grid=(m_tiles * width, 1, 1),
        block=(block, 1, 1),
        stream=stream,
        cluster=(width, 1, 1),
    )


launch_moe_qwen38_s12.compile_hints["llvm_options"] = {
    "amdgpu-expert-scheduling-mode": AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE,
    "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
    "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
}
