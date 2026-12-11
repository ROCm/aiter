# SPDX-License-Identifier: MIT
"""Hardware cluster=(8,1,1) MoE Stage-1 + Stage-2 V1C & V2 (W2 LDS Preload) on gfx1250 (FlyDSL).

Modes (all zero global atomics, 100% bitwise):
- mode=1 (V1C-epi,   block=64 ): Waves 0-1 preload W2+SW2 into [9KiB, 77KiB) right after S1 mainloop
  (overlaps S1 epilogue + a2 store + cluster_barrier; 77 KiB LDS -> 4 WGs/CU at tk256 nb3!).
- mode=2 (V1C-drain, block=64 ): Waves 0-1 preload W2+SW2 into [arena1, arena1+68KiB) right after S1
  issues its last K-tile (overlaps all nb1 drain K-tiles + S1 epilogue!).
- mode=3 (V2,        block=128): Wave-specialized 4-wave cluster! Waves 0-1 run S1 (w1x2) while
  Waves 2-3 preload all 68 KiB of W2+SW2 into disjoint LDS (lockstep barrier-shadowing, zero named
  barriers!), then hardware cluster_barrier(), then all 4 waves run S2 (w1x4, tk2=512, nb2=1) with
  W2+SW2 already resident in LDS (loading only 8.5 KiB local-XCD L2-hot A2+SA2 via MCAST 0xFF!).
"""
from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl, tdm_ops
from flydsl.expr.rocdl import cluster as rocdl_cluster
from flydsl.expr.typing import Constexpr, T

from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import workgroup_barrier
from aiter.ops.flydsl.kernels.moe_fused12_gfx1250_tdm import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE,
    FUSED12_EXPERT_VEC,
    SUPPORT_EXPLICIT_VGPR_PARTITION,
    _Fused12Hooks,
    _build_a8w4_task,
    _expert_lookup_vec,
    ceildiv,
)

CPOL_SCOPE_DEV = 16


@flyc.jit
def launch_moe_cluster12_v2_a8w4_tdm(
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
    num_buffers: Constexpr[int],
    tile_n2: Constexpr[int],
    out_is_f16: Constexpr[int],
    a_is_fp4: Constexpr[int],
    n_experts: Constexpr[int],
    stage1_act: Constexpr[int],
    f32_swiglu_limit: fx.Float32,
    quant_wmma_rep: Constexpr[int],
    wpt1: Constexpr[int],
    wpt2: Constexpr[int],
    f32_situ_beta: fx.Float32 = 1.0,
    f32_situ_linear_beta: fx.Float32 = 1.0,
    mode: Constexpr[int] = 3,
    w2_delay_bar: Constexpr[int] = 0,
    sa_mcast: Constexpr[int] = 1,
    ev: Constexpr[int] = 1,
    variant: Constexpr[str] = "",
):
    assert mode in (1, 2, 3), f"unsupported mode={mode}"
    assert K2 == 512 and tile_n2 == 256 and tile_n == 128 and tile_m == 16 and cluster_n == 8

    # First build task1 dry-run layout params to know exact arena1
    h1 = _Fused12Hooks()
    h2 = _Fused12Hooks()
    hk = _Fused12Hooks()
    h1.sa_mcast = bool(sa_mcast)
    h2.load_a_cm = CPOL_SCOPE_DEV
    h2.sa_mcast = bool(sa_mcast)

    N2C = cluster_n * tile_n2  # 2048
    K2P16 = (K2 // 2) * 16     # 4096 bytes per 16-row N group
    K2_4 = K2 // 4             # 128 i32s per 32-row N-super
    N2_SUPERS = N2C // 32      # 64
    B2_BYTES = (tile_n2 // 16) * K2P16     # 65536 B
    SB2_BYTES = (tile_n2 // 32) * K2_4 * 4  # 4096 B

    # Pre-compute S1 arena1 analytically to place W2+SW2 cleanly
    _a_row_b = tile_k + 16
    _stage_a1 = ceildiv(tile_m * _a_row_b, 16) * 16
    _stage_b1 = ceildiv((tile_n // 16) * (tile_k // 2) * 16, 16) * 16
    _stage_sa1 = ceildiv((tile_k // 128) * 16 * 4, 16) * 16
    _stage_sb1 = ceildiv((tile_n // 32) * (tile_k // 4) * 4, 16) * 16
    _pitch1 = ceildiv(_stage_a1 + _stage_b1 + _stage_sa1 + _stage_sb1, 512) * 512
    _arena1_est = num_buffers * _pitch1

    if const_expr(mode == 1):
        # V1C-epi: S1 input ring is dead; S1 a2 staging uses [0, 1024), S2 A2+SA2 & C2 use [0, 8704)
        W2_LDS_OFF = 9216
    else:
        # V1C-drain / V2: disjoint from S1 input ring
        W2_LDS_OFF = ceildiv(_arena1_est, 512) * 512
    SW2_LDS_OFF = W2_LDS_OFF + B2_BYTES
    PRELOAD_END = SW2_LDS_OFF + SB2_BYTES

    h2.preloaded_b_off = W2_LDS_OFF
    h2.preloaded_sb_off = SW2_LDS_OFF

    p8_shared = fx.PointerType.get(
        elem_ty=fx.Int8.ir_type, address_space=fx.AddressSpace.Shared, alignment=16
    )
    p32_shared = fx.PointerType.get(
        elem_ty=fx.Int32.ir_type, address_space=fx.AddressSpace.Shared, alignment=16
    )

    def _tv(ptr, shape, stride):
        return fx.Tensor(fx.make_view(ptr, fx.make_layout(shape, stride)))

    def _emit_w2_preload(expert, blk_n2, base_ptr, hw):
        """Each of 2 waves (hw in {0, 1}) issues 2 TDM loads: 32 KiB W2 + 2 KiB W2_scale."""
        gB = fx.recast_iter(fx.Int8, hk.w2)
        gSB = fx.recast_iter(fx.Int32, hk.sw2)
        b_i8 = fx.recast_iter(p8_shared, base_ptr)
        b_i32 = fx.recast_iter(p32_shared, base_ptr)
        e64 = fx.Int64(expert)
        n64 = fx.Int64(blk_n2)

        # W2: 16 groups of 4096 B -> 8 groups per wave
        b_off0 = (e64 * (N2C // 16) + n64 // 16) * K2P16
        w_b_off = hw * fx.Int32(8)
        gtB = _tv(gB + (b_off0 + fx.Int64(w_b_off) * K2P16), (8, K2P16), (K2P16, 1))
        atomB = fx.rocdl.make_tdm_atom(
            gtB, [None, None], strides=[K2P16, None], num_warps=1, early_timeout=False
        )
        dstB = _tv(b_i8 + (W2_LDS_OFF + w_b_off * K2P16), (8, K2P16), (K2P16, 1))
        fx.copy(atomB, gtB, dstB)

        # W2_scale: 8 super-rows of 128 i32 -> 4 super-rows per wave
        sb_off0 = e64 * (N2_SUPERS * K2_4) + (n64 // 32) * K2_4
        w_sb_off = hw * fx.Int32(4)
        gtSB = _tv(gSB + (sb_off0 + fx.Int64(w_sb_off) * K2_4), (4, K2_4), (K2_4, 1))
        atomSB = fx.rocdl.make_tdm_atom(
            gtSB, [None, None], strides=[K2_4, None], num_warps=1, early_timeout=False
        )
        dstSB = _tv(b_i32 + (SW2_LDS_OFF // 4 + w_sb_off * K2_4), (4, K2_4), (K2_4, 1))
        fx.copy(atomSB, gtSB, dstSB)

    if const_expr(mode == 1):
        @flyc.jit
        def s1_pre_epi(_m_tile, expert, blk_n, base_ptr, wave):
            _emit_w2_preload(expert, blk_n * fx.Int32(2), base_ptr, wave)
        h1.pre_epi = s1_pre_epi

        @flyc.jit
        def s1_post(_m_tile):
            rocdl_cluster.cluster_barrier()
        h1.post = s1_post
    elif const_expr(mode == 2):
        h1.extra_drain_tdm = 2

        @flyc.jit
        def s1_post_steady(_m_tile, expert, blk_n, base_ptr, wave):
            _emit_w2_preload(expert, blk_n * fx.Int32(2), base_ptr, wave)
        h1.post_steady = s1_post_steady

        @flyc.jit
        def s1_post(_m_tile):
            rocdl_cluster.cluster_barrier()
        h1.post = s1_post
    else:
        # mode == 3 (V2): cluster_barrier runs after Waves 0-1 and Waves 2-3 reconverge!
        h1.post = None

    n_warp2 = 4 if mode == 3 else 2

    task1, block1, arena1, kname1 = _build_a8w4_task(
        None, None, None, None, None, None, None, None,
        K1, tile_m, tile_n, tile_k, 1, 2, out_is_f16, num_buffers, a_is_fp4,
        None, n_experts, stage1_act, 0, None, None,
        1, quant_wmma_rep, None, cluster_n, 1,
        0, wpt1, 0, 0,
        fused=h1,
    )
    task2, block2, arena2, kname2 = _build_a8w4_task(
        None, None, None, None, None, None, None, None,
        K2, tile_m, tile_n2, K2, 1, n_warp2, out_is_f16, 1, a_is_fp4,
        None, n_experts, 0, 0, None, None,
        0, 1, None, cluster_n, 1,
        0, wpt2, 0, 0,
        fused=h2,
    )
    assert mode == 1 or W2_LDS_OFF >= arena1, f"W2_LDS_OFF={W2_LDS_OFF} < arena1={arena1}"
    assert arena2 <= W2_LDS_OFF, f"S2 arena2={arena2} overlaps W2_LDS_OFF={W2_LDS_OFF}"
    block = 128 if mode == 3 else 64
    arena = max(arena1, arena2, PRELOAD_END)

    K_TILES1 = ceildiv(K1, tile_k)
    N_S1_BARRIERS = 2 * (K_TILES1 - num_buffers) + num_buffers + 2

    _ev = "_ev" if (ev or FUSED12_EXPERT_VEC) else ""
    kname = f"a8w4c12v2_m{mode}_d{w2_delay_bar}_sm{sa_mcast}_{kname1[9:]}__{kname2[9:]}{_ev}{variant}"

    @flyc.kernel(name=kname, known_block_size=[block, 1, 1])
    def cluster12_v2_kernel(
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

        if const_expr(mode == 3):
            tid = fx.Int32(fx.thread_idx.x)
            wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(32)))
            lane = tid & fx.Int32(31)
            m_tile = bid // fx.Int32(cluster_n)
            cl_rank = bid - m_tile * fx.Int32(cluster_n)
            blk_m = m_tile * fx.Int32(tile_m)
            i32_ptr = fx.PointerType.get(
                elem_ty=fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
            )
            tile_map = fx.recast_iter(i32_ptr, arg_map)
            has_work = blk_m < tile_map[n_experts - 1]
            if has_work:
                if wave < fx.Int32(2):
                    task1(
                        arg_a2, arg_a1, arg_w1, arg_sa1, arg_sw1, arg_map, arg_a1, arg_sa2, arg_a1,
                        i32_m, i32_n1, f32_swiglu_limit, f32_situ_beta, f32_situ_linear_beta,
                        arg_w1, arg_sw1, arg_a1, arg_a1, bid, i32_sched_m,
                    )
                else:
                    expert, _end = _expert_lookup_vec(tile_map, blk_m, lane, n_experts, 32)
                    hw = wave - fx.Int32(2)
                    blk_n2 = cl_rank * fx.Int32(tile_n2)
                    for b_idx in range_constexpr(N_S1_BARRIERS):
                        if const_expr(b_idx == w2_delay_bar):
                            _emit_w2_preload(expert, blk_n2, base, hw)
                        rocdl.s_barrier_signal(-1)
                        rocdl.s_barrier_wait(-1)
                        rocdl.sched_barrier(0)
                    if const_expr(w2_delay_bar >= N_S1_BARRIERS):
                        _emit_w2_preload(expert, blk_n2, base, hw)
                    tdm_ops.tensor_wait(0)
                rocdl_cluster.cluster_barrier()
                task2(
                    arg_c2, arg_a2, arg_w2, arg_sa2_i32, arg_sw2, arg_map, arg_a2, arg_c2, arg_c2,
                    i32_m, i32_n2, f32_swiglu_limit, f32_situ_beta, f32_situ_linear_beta,
                    arg_w2, arg_sw2, arg_a2, arg_a2, bid, i32_sched_m,
                )
        else:
            task1(
                arg_a2, arg_a1, arg_w1, arg_sa1, arg_sw1, arg_map, arg_a1, arg_sa2, arg_a1,
                i32_m, i32_n1, f32_swiglu_limit, f32_situ_beta, f32_situ_linear_beta,
                arg_w1, arg_sw1, arg_a1, arg_a1, bid, i32_sched_m,
            )
            task2(
                arg_c2, arg_a2, arg_w2, arg_sa2_i32, arg_sw2, arg_map, arg_a2, arg_c2, arg_c2,
                i32_m, i32_n2, f32_swiglu_limit, f32_situ_beta, f32_situ_linear_beta,
                arg_w2, arg_sw2, arg_a2, arg_a2, bid, i32_sched_m,
            )

    m_tiles = ceildiv(i32_sched_m, tile_m)
    cluster12_v2_kernel(
        fx.get_iter(arg_out2),
        arg_a1, arg_w1, fx.get_iter(arg_a1_scale), fx.get_iter(arg_w1_scale),
        fx.get_iter(arg_a2), fx.get_iter(arg_a2_scale), fx.get_iter(arg_a2_scale_i32),
        arg_w2, fx.get_iter(arg_w2_scale), arg_m_tile_map,
        i32_m, i32_sched_m, N1, N2,
        f32_swiglu_limit, f32_situ_beta, f32_situ_linear_beta,
        value_attrs={"rocdl.cluster_dims": f"{cluster_n},1,1"},
    ).launch(
        grid=(m_tiles * cluster_n, 1, 1),
        block=(block, 1, 1),
        stream=stream,
        cluster=(cluster_n, 1, 1),
    )


launch_moe_cluster12_v2_a8w4_tdm.compile_hints["llvm_options"] = {
    "amdgpu-expert-scheduling-mode": AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE,
    "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
    "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
}
if SUPPORT_EXPLICIT_VGPR_PARTITION:
    launch_moe_cluster12_v2_a8w4_tdm.compile_hints["waves_per_eu"] = 1
    launch_moe_cluster12_v2_a8w4_tdm.compile_hints["maxnreg"] = 1024
