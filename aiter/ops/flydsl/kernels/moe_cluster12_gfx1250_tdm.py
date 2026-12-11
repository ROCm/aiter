# SPDX-License-Identifier: MIT
"""Hardware cluster=(8,1,1) in-place fused MoE Stage-1 + Stage-2 on gfx1250 (FlyDSL).

Zero global L2 atomics, zero counter buffer (CUDA-graph-capture-safe on first call):
- 1 hardware cluster of (8, 1, 1) WGs owns 1 m_tile across BOTH Stage-1 and Stage-2:
    * Stage 1: N1=1024 = 8 x tile_n1=128 (a1 MCAST 0xFF, a2/a2_scale SCOPE_DEV=16 stores)
    * Drain: s_wait_storecnt(0) + tensor_wait(0) -> hardware cluster_barrier() (~0.15 us)
    * Stage 2: N2=2048 = 8 x tile_n2=256 (a2/a2_scale MCAST 0xFF with SCOPE_DEV=16)
- 100% bitwise identical to unfused s1 + s2.
"""
from __future__ import annotations

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.rocdl import cluster as rocdl_cluster
from flydsl.expr.typing import Constexpr

from .moe_fused12_gfx1250_tdm import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE,
    FUSED12_EXPERT_VEC,
    SUPPORT_EXPLICIT_VGPR_PARTITION,
    _Fused12Hooks,
    _build_a8w4_task,
    _l2_prefetch,
    ceildiv,
    fence_agent_release,
)

CPOL_SCOPE_DEV = 16


@flyc.jit
def launch_moe_cluster12_a8w4_tdm(
    arg_out2: fx.Tensor,
    arg_a1: fx.Pointer,
    arg_w1: fx.Pointer,
    arg_a1_scale: fx.Tensor,
    arg_w1_scale: fx.Tensor,
    arg_a2: fx.Tensor,
    arg_a2_scale: fx.Tensor,
    arg_a2_scale_i32: fx.Tensor,
    arg_w2: fx.Pointer,
    arg_w2_scale: fx.Tensor,
    arg_m_tile_map: fx.Pointer,
    i32_m: fx.Int32,
    i32_sched_m: fx.Int32,
    stream: fx.Stream,
    N1: fx.Int32,
    N2: fx.Int32,
    K1: Constexpr[int],
    K2: Constexpr[int],
    cluster_n: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    num_buffers: Constexpr[int],
    tile_n2: Constexpr[int],
    tile_k2: Constexpr[int],
    m_warp2: Constexpr[int],
    n_warp2: Constexpr[int],
    num_buffers2: Constexpr[int],
    out_is_f16: Constexpr[int],
    a_is_fp4: Constexpr[int],
    n_experts: Constexpr[int],
    stage1_act: Constexpr[int],
    f32_swiglu_limit: fx.Float32,
    quant_wmma_rep: Constexpr[int],
    wpt1: Constexpr[int],
    wpt2: Constexpr[int],
    next_stage_prefetch: Constexpr[int] = 0,
    tdm_b_th: Constexpr[int] = 0,
    lds_soa_load_interleave: Constexpr[int] = 0,
    rolled_drain: Constexpr[int] = 0,
    f32_situ_beta: fx.Float32 = 1.0,
    f32_situ_linear_beta: fx.Float32 = 1.0,
    sa_mcast: Constexpr[int] = 1,
    use_fence: Constexpr[int] = 0,
    prefetch_w2: Constexpr[int] = 0,
    ev: Constexpr[int] = 0,
    variant: Constexpr[str] = "",
):
    h1 = _Fused12Hooks()
    h2 = _Fused12Hooks()
    hk = _Fused12Hooks()
    h1.sa_mcast = bool(sa_mcast)
    h2.load_a_cm = CPOL_SCOPE_DEV
    h2.sa_mcast = bool(sa_mcast)

    N2C = cluster_n * tile_n2
    B2_LINES = tile_n2 * K2 // 2 // 128
    SB2_LINES = max(1, tile_n2 * K2 // 32 // 128)
    BLOCK_SZ = m_warp * n_warp * 32

    if const_expr(prefetch_w2 == 1):
        @flyc.jit
        def s1_pre(_m_tile, expert, blk_n, _waves, _owns):
            tid = fx.Int32(fx.thread_idx.x)
            e64 = fx.Int64(expert)
            n64 = fx.Int64(blk_n * fx.Int32(tile_n2 // tile_n))
            b0 = fx.Int64(fx.ptrtoint(hk.w2)) + (e64 * (N2C // 16) + n64 // 16) * (K2 // 2 * 16)
            sb0 = fx.Int64(fx.ptrtoint(hk.sw2)) + ((n64 // 32) * (K2 // 4) + e64 * (N2C // 32) * (K2 // 4)) * 4
            for i in range_constexpr((B2_LINES + BLOCK_SZ - 1) // BLOCK_SZ):
                line = tid + fx.Int32(i * BLOCK_SZ)
                line = (line < fx.Int32(B2_LINES)).select(line, fx.Int32(B2_LINES - 1))
                _l2_prefetch(b0 + fx.Int64(line) * 128)
            sline = (tid < fx.Int32(SB2_LINES)).select(tid, fx.Int32(SB2_LINES - 1))
            _l2_prefetch(sb0 + fx.Int64(sline) * 128)
        h1.pre = s1_pre

    @flyc.jit
    def s1_cluster_barrier(_m_tile):
        if const_expr(use_fence):
            fence_agent_release()
        rocdl_cluster.cluster_barrier()

    h1.post = s1_cluster_barrier

    task1, block1, arena1, kname1 = _build_a8w4_task(
        None, None, None, None, None, None, None, None,
        K1, tile_m, tile_n, tile_k, m_warp, n_warp, out_is_f16, num_buffers, a_is_fp4,
        None, n_experts, stage1_act, 0, None, None,
        1, quant_wmma_rep, None, cluster_n, 1,
        next_stage_prefetch, wpt1, 0, tdm_b_th,
        lds_soa_load_interleave=lds_soa_load_interleave,
        rolled_drain=rolled_drain,
        fused=h1,
    )
    task2, block2, arena2, kname2 = _build_a8w4_task(
        None, None, None, None, None, None, None, None,
        K2, tile_m, tile_n2, tile_k2, m_warp2, n_warp2, out_is_f16, num_buffers2, a_is_fp4,
        None, n_experts, 0, 0, None, None,
        0, 1, None, cluster_n, 1,
        next_stage_prefetch, wpt2, 0, tdm_b_th,
        lds_soa_load_interleave=lds_soa_load_interleave,
        rolled_drain=rolled_drain,
        fused=h2,
    )
    assert block1 == block2, f"cluster12: block sizes differ ({block1} vs {block2})"
    block = block1
    arena = max(arena1, arena2)
    _ev = "_ev" if (ev or FUSED12_EXPERT_VEC) else ""
    _pw = f"_pw{prefetch_w2}" if prefetch_w2 else ""
    kname = f"a8w4c12_cl{cluster_n}_sm{sa_mcast}{_pw}_{kname1[9:]}__{kname2[9:]}{_ev}{variant}"

    @flyc.kernel(name=kname, known_block_size=[block, 1, 1])
    def cluster12_kernel(
        arg_c2: fx.Pointer,
        arg_a1: fx.Pointer,
        arg_w1: fx.Pointer,
        arg_sa1: fx.Pointer,
        arg_sw1: fx.Pointer,
        arg_a2: fx.Pointer,
        arg_sa2: fx.Pointer,
        arg_sa2_i32: fx.Pointer,
        arg_w2: fx.Pointer,
        arg_sw2: fx.Pointer,
        arg_map: fx.Pointer,
        i32_m: fx.Int32,
        i32_sched_m: fx.Int32,
        i32_n1: fx.Int32,
        i32_n2: fx.Int32,
        f32_swiglu_limit: fx.Float32,
        f32_situ_beta: fx.Float32,
        f32_situ_linear_beta: fx.Float32,
    ):
        _smem = fx.SharedAllocator(static=True)
        base = _smem.allocate(arena)._ptr
        h1.lds_base = base
        h2.lds_base = base
        hk.w2 = arg_w2
        hk.sw2 = arg_sw2
        bid = fx.Int32(fx.block_idx.x)

        # Stage 1: a1 MCAST (0xFF), writes a2 & a2_scale with SCOPE_DEV=16,
        # drains s_wait_storecnt(0)+tensor_wait(0), then h1.post -> cluster_barrier()!
        task1(
            arg_a2,
            arg_a1,
            arg_w1,
            arg_sa1,
            arg_sw1,
            arg_map,
            arg_a1,
            arg_sa2,
            arg_a1,
            i32_m,
            i32_n1,
            f32_swiglu_limit,
            f32_situ_beta,
            f32_situ_linear_beta,
            arg_w1,
            arg_sw1,
            arg_a1,
            arg_a1,
            bid,
            i32_sched_m,
        )
        # Stage 2: in-place on SAME m_tile; loads a2 & a2_scale with MCAST (0xFF) + SCOPE_DEV=16
        task2(
            arg_c2,
            arg_a2,
            arg_w2,
            arg_sa2_i32,
            arg_sw2,
            arg_map,
            arg_a2,
            arg_c2,
            arg_c2,
            i32_m,
            i32_n2,
            f32_swiglu_limit,
            f32_situ_beta,
            f32_situ_linear_beta,
            arg_w2,
            arg_sw2,
            arg_a2,
            arg_a2,
            bid,
            i32_sched_m,
        )

    m_tiles = ceildiv(i32_sched_m, tile_m)
    cluster12_kernel(
        fx.get_iter(arg_out2),
        arg_a1,
        arg_w1,
        fx.get_iter(arg_a1_scale),
        fx.get_iter(arg_w1_scale),
        fx.get_iter(arg_a2),
        fx.get_iter(arg_a2_scale),
        fx.get_iter(arg_a2_scale_i32),
        arg_w2,
        fx.get_iter(arg_w2_scale),
        arg_m_tile_map,
        i32_m,
        i32_sched_m,
        N1,
        N2,
        f32_swiglu_limit,
        f32_situ_beta,
        f32_situ_linear_beta,
        value_attrs={"rocdl.cluster_dims": f"{cluster_n},1,1"},
    ).launch(
        grid=(m_tiles * cluster_n, 1, 1),
        block=(block, 1, 1),
        stream=stream,
        cluster=(cluster_n, 1, 1),
    )


launch_moe_cluster12_a8w4_tdm.compile_hints["llvm_options"] = {
    "amdgpu-expert-scheduling-mode": AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE,
    "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
    "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
}
if SUPPORT_EXPLICIT_VGPR_PARTITION:
    launch_moe_cluster12_a8w4_tdm.compile_hints["waves_per_eu"] = 1
    launch_moe_cluster12_a8w4_tdm.compile_hints["maxnreg"] = 1024
