# SPDX-License-Identifier: MIT
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.
# Adapted from aiter/ops/flydsl/kernels/fmha_gfx950/flash_attn_fp8_gfx950.py.

"""Causal prefill attention of bf16 queries over a paged e4m3 KV cache on BF16 MFMAs (gfx950), one launch for the
cached prefix and the new causal block.

Per workgroup: one query head, 256 rows (8 waves x 32), 64-key tiles. K and V are converted from e4m3 to bf16 once per
workgroup and tile into MFMA operand images in LDS (op_lds), so the 8 waves share one conversion. Per tile t a wave
runs PV(t-1) and QK(t+1) as one stream of 32 MFMAs, its operands read from the images two MFMAs ahead, with the
online softmax of tile t (fp32, exp2, lazy rescale) and its share of the image conversion spread between the MFMAs;
the two waves of a SIMD run freely, one barrier per tile pair hands the images over. Pairs whose tiles lie wholly below
every row's diagonal skip the causal mask. Workgroups are regrouped so that the 8 heads of a query block share an XCD
(and its L2). Split-K over the KV range with a combine kernel for small grids.

With the new tokens' bf16 K/V (``new_kv``) a workgroup runs two phases of the same pipeline on one online softmax: the
prefix tiles from the cache (keys past the prefix masked), then the causal block of the new tokens, whose operand
images come straight from global by LDS DMA: K from its bf16 rows, V from per-tile images that a small pass
(``new_v_image_kernel``) transposes into the PV operand layout first. Between the phases O takes ``v_descale`` and the
running max ``k_descale`` (the new K/V are unscaled).

Adapted from AITER's gfx950 FlyDSL fp8 flash attention: the kernel context and traits (pipeline), the paged V DMA
into the transpose layout, the causal mask, the split-K partial store and combine (op_epilog, op_combine), the
launch wrapper.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw
from flydsl.runtime.device import get_rocm_arch as get_hip_arch

from aiter.ops.flydsl.kernels import buffer_ops

from .op_combine import (
    DualwaveSplitKCombineContext,
    DualwaveSplitKCombineHelper,
)
from .op_epilog import DualwaveFp8StoreHelper
from .op_gemm import DualwaveFp8GemmHelper
from .op_lds import KvStager
from .op_softmax import DualwaveFp8SoftmaxHelper
from .pipeline import (
    IMG_TILE_BYTES,
    RING,
    VF8_TILE_BYTES,
    DualwaveFp8KernelContext,
    _cu_load,
    _make_dualwave_swp_fp8_traits,
    _reduction_pair,
)


def build_fp8kv_prefill_bf16mfma_module(
    num_heads,
    head_dim,
    num_kv_heads,
    rescale_threshold=8.0,
    num_kv_splits=1,
    block_m=256,
    new_kv=False,
    causal=True,
    daz=True,
    return_lse=False,
    head_dim_v=None,
):
    """Build the launcher (packed varlen; split-K with ``num_kv_splits`` > 1)."""
    gpu_arch = get_hip_arch()

    if not gpu_arch.startswith("gfx950"):
        raise RuntimeError(
            f"fp8kv_prefill_bf16mfma requires gfx950 (ds_read_b64_tr_b8, v_cvt_scalef32_pk_bf16_fp8), got {gpu_arch}"
        )
    if head_dim_v is None:
        head_dim_v = head_dim

    if num_kv_heads is None:
        num_kv_heads = num_heads
    assert num_heads % num_kv_heads == 0
    NUM_KV_SPLITS = int(num_kv_splits)
    assert NUM_KV_SPLITS >= 1

    # All compile-time tile/layout constants live in the fp8 traits object.
    traits = _make_dualwave_swp_fp8_traits(
        num_heads,
        num_kv_heads,
        head_dim,
        head_dim_v=head_dim_v,
        block_m=block_m,
        causal=causal,
        daz=daz,
        rescale_threshold=rescale_threshold,
        num_kv_splits=num_kv_splits,
        varlen=True,
        cross_seqlen=True,
        return_lse=return_lse,
        new_kv=new_kv,
    )
    # Builder-level aliases used by SharedStorage and the launch/compile wrappers.
    SPLITK = traits.SPLITK
    BLOCK_M = traits.BLOCK_M
    BLOCK_SIZE = traits.BLOCK_SIZE
    HEAD_DIM = traits.HEAD_DIM
    NUM_HEADS_Q = traits.NUM_HEADS_Q
    BATCH_INTERLEAVE_GROUP = traits.BATCH_INTERLEAVE_GROUP
    RETURN_LSE = traits.RETURN_LSE
    NEW_KV = traits.NEW_KV
    DEFAULT_STRIDE_Q_N = traits.DEFAULT_STRIDE_Q_N
    DEFAULT_STRIDE_O_N = traits.DEFAULT_STRIDE_O_N

    @fx.struct
    class SharedStorage:
        vf8: fx.Array[fx.Int8, RING * VF8_TILE_BYTES, 128]
        kimg: fx.Array[fx.Int8, RING * IMG_TILE_BYTES, 16]
        vimg: fx.Array[fx.Int8, RING * IMG_TILE_BYTES, 16]

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def fp8kv_bf16mfma_prefill_kernel(
        Q: fx.Tensor,
        KV: fx.Tensor,
        BlockTable: fx.Tensor,
        O: fx.Tensor,
        Workspace: fx.Tensor,
        CuSeqQ: fx.Tensor,
        SeqLensKv: fx.Tensor,
        QDescale: fx.Tensor,
        KDescale: fx.Tensor,
        VDescale: fx.Tensor,
        LSE: fx.Tensor,
        KNew: fx.Tensor,
        VImg: fx.Tensor,
        seq_len: fx.Int32,
        bt_stride: fx.Int32,
        stride_q_n: fx.Int32,
        page_stride: fx.Int32,
        softmax_scale: fx.Float32,
        lse_stride_h: fx.Int32,
        stride_kn: fx.Int32,
    ):
        ctx = DualwaveFp8KernelContext(
            traits,
            Q,
            KV,
            BlockTable,
            O,
            Workspace,
            CuSeqQ,
            SeqLensKv,
            QDescale,
            KDescale,
            VDescale,
            LSE,
            seq_len,
            bt_stride,
            stride_q_n,
            page_stride,
            softmax_scale,
            lse_stride_h,
            KNew=KNew,
            VImg=VImg,
            stride_kn=stride_kn,
        )
        ctx.init_types_and_constants()
        ctx.init_runtime_indices()
        ctx.init_lds(SharedStorage)
        ctx.init_thread_mapping()
        if const_expr(traits.CAUSAL):
            ctx.init_causal_lpt_order()
        ctx.init_sequence_lengths()
        ctx.init_descriptors()
        ctx.init_atoms_and_lds_ptrs()
        ctx.init_dma_thread_offsets()
        ctx.init_descale()
        if const_expr(NEW_KV):
            ctx.init_tile_bounds_new()
        else:
            ctx.init_tile_bounds()
        ctx.init_workspace_io()

        gemm_helper = DualwaveFp8GemmHelper(ctx)
        softmax_helper = DualwaveFp8SoftmaxHelper(ctx)
        stager = KvStager(ctx)
        output_store = DualwaveFp8StoreHelper(ctx)
        if const_expr(NEW_KV):
            stager.init_new_kv()

        BN = traits.BLOCK_N
        D_CHUNKS = traits.D_CHUNKS

        def _step(
            p_prev, v_tile, k_tile, v_s, tile, m_row, l_row, v_o, masked, lims, extra=()
        ):
            """PV(v_tile) and QK(k_tile) on the MFMAs, the online softmax of tile ``tile`` (scores ``v_s``) and the
            ``extra`` VALU closures in between; returns (P(tile), S(k_tile), m, l, O).
            """
            if const_expr(masked):
                v_s = softmax_helper.causal_mask_if_needed(v_s, tile, lims)
            sm = {}
            chunks = softmax_helper.softmax_chunks(v_s, m_row, l_row, sm) + list(extra)
            v_o, v_s_next = gemm_helper.stream(
                p_prev, stager, v_tile, k_tile, q_ops, v_o, chunks
            )
            v_o = softmax_helper.rescale_o(v_o, sm["corr"], sm["all_below"])
            return sm["p_ops"], v_s_next, sm["m"], sm["l"], v_o

        ctx.init_q_row()
        q_row = ctx.q_row
        q_ops = gemm_helper.load_q_bf16()
        p_zero = [fx.full(4, 0, fx.Int32).ir_value() for _ in range_constexpr(4)]
        PPT = BN // traits.PAGE_SIZE
        K_LOADS_PER_PAIR = const_expr(16 // traits.NUM_WAVES)

        def _cache_phase(t0, t_end, t_diag, lims, m_row, l_row, v_o, idle=False):
            """Tiles [t0, t_end) (an even count) of the paged e4m3 cache, positions 64 t. ``idle``: a wave whose 32
            query rows all lie past the sequence's end runs only its share of the DMAs, image conversion and barriers
            (no MFMAs, no softmax), so its SIMD's other wave runs alone; m, l and O come back unchanged.
            """
            pg01 = ctx.load_pages4(fx.Int32(t0) * PPT)
            pg23 = ctx.load_pages4(fx.Int32(t0) * PPT + 4)
            pg45 = ctx.load_pages4(fx.Int32(t0) * PPT + 8)
            k01 = stager.load_k_pair(fx.Int32(t0) * BN, pg01)
            k23 = stager.load_k_pair((fx.Int32(t0) + 2) * BN, pg23)
            k34 = stager.load_k_pair((fx.Int32(t0) + 3) * BN, pg23[2:4] + pg45[0:2])
            stager.dma_v(fx.Int32(t0) * BN, fx.Int32(t0), pg01[0:2])
            stager.dma_v((fx.Int32(t0) + 1) * BN, fx.Int32(t0) + 1, pg01[2:4])
            stager.dma_v((fx.Int32(t0) + 2) * BN, fx.Int32(t0) + 2, pg23[0:2])
            rocdl.s_waitcnt(vmcnt=0)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            stager.store_k_pair(k01, t0)
            stager.store_k_pair(k23, fx.Int32(t0) + 2)
            stager.convert_v_pair(t0)
            stager.zero_v(fx.Int32(t0) - 1)
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

            if const_expr(idle):
                v_s0 = (ctx.c_zero_v16f32, ctx.c_zero_v16f32)
            else:
                _, v_s0 = gemm_helper.stream(None, stager, None, t0, q_ops, v_o)
            # every wave's QK(t0) reads are done before the first pair refills K(t0)'s slot
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

            # Per tile t a wave runs PV(t-1) and QK(t+1) on the MFMAs with softmax(t) on the VALU in between; the
            # two waves of a SIMD interleave freely. Per tile pair (j, j+1), one barrier hands over the LDS images:
            # this pair reads K(j+1), K(j+2), V(j-1), V(j) and writes K(j+3), K(j+4), V(j+1), V(j+2); V(j+3),
            # V(j+4) arrive as e4m3 by DMA (waited before the barrier).
            pg67 = ctx.load_pages4(fx.Int32(t0) * PPT + 12)
            init_args = (
                [m_row, l_row] + v_o + list(v_s0) + p_zero + pg23 + pg45 + pg67 + k34
            )

            def _pair(j, loop_args, masked):
                m_row = loop_args[0]
                l_row = loop_args[1]
                n = 2 + D_CHUNKS
                v_o = [loop_args[2 + i] for i in range_constexpr(D_CHUNKS)]
                v_s = (loop_args[n], loop_args[n + 1])
                p_ops = [loop_args[n + 2 + i] for i in range_constexpr(4)]
                pg_a = [loop_args[n + 6 + i] for i in range_constexpr(4)]
                pg_b = [loop_args[n + 10 + i] for i in range_constexpr(4)]
                pg_c = [loop_args[n + 14 + i] for i in range_constexpr(4)]
                k_regs = [
                    loop_args[n + 18 + i] for i in range_constexpr(K_LOADS_PER_PAIR)
                ]

                stager.dma_v((j + 3) * BN, j + 3, pg_a[2:4])
                stager.dma_v((j + 4) * BN, j + 4, pg_b[0:2])
                # the images of this pair's hand-over are built between the first step's MFMAs (the V tr8 reads go
                # ahead of its operand reads, so the first operand wait covers them)
                v_raw = stager.read_v_pair(j + 1)
                conv = stager.k_chunks(k_regs, j + 3) + stager.v_chunks(v_raw, j + 1)
                if const_expr(idle):
                    # the tr8 reads are inline asm: no compiler wait covers them (the live path's first operand
                    # wait does)
                    rocdl.s_waitcnt(lgkmcnt=0)
                    rocdl.sched_barrier(0)
                    for c in conv:
                        c()
                    k_regs = stager.load_k_pair((j + 5) * BN, pg_b[2:4] + pg_c[0:2])
                else:
                    p_ops, v_s, m_row, l_row, v_o = _step(
                        p_ops,
                        fx.Int32(j) - 1,
                        j + 1,
                        v_s,
                        j,
                        m_row,
                        l_row,
                        v_o,
                        masked,
                        lims,
                        conv,
                    )
                    k_regs = stager.load_k_pair((j + 5) * BN, pg_b[2:4] + pg_c[0:2])
                    p_ops, v_s, m_row, l_row, v_o = _step(
                        p_ops, j, j + 2, v_s, j + 1, m_row, l_row, v_o, masked, lims
                    )

                # this pair's V DMAs (issued first) and image writes land before the hand-over
                rocdl.s_waitcnt(vmcnt=K_LOADS_PER_PAIR, lgkmcnt=0)
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)
                pg_d = ctx.load_pages4(fx.Int32(j) * PPT + 16)
                return (
                    [m_row, l_row]
                    + v_o
                    + list(v_s)
                    + p_ops
                    + pg_b
                    + pg_c
                    + pg_d
                    + k_regs
                )

            # pairs whose tiles lie wholly below every row's last visible key skip the mask
            n_free = (t_diag - fx.Int32(t0)) // 2
            n_free = (n_free > fx.Int32(0)).select(n_free, fx.Int32(0))
            t_mid = fx.Int32(t0) + 2 * n_free
            t_mid = fx.Index((t_mid < fx.Int32(t_end)).select(t_mid, fx.Int32(t_end)))
            loop_results = init_args
            for j, loop_args in range(fx.Index(t0), t_mid, 2, init=init_args):
                loop_results = yield _pair(j, loop_args, False)
            mid = loop_results
            for j, loop_args in range(t_mid, fx.Index(t_end), 2, init=mid):
                loop_results = yield _pair(j, loop_args, True)
            m_row = loop_results[0]
            l_row = loop_results[1]
            v_o = [loop_results[2 + i] for i in range_constexpr(D_CHUNKS)]
            p_last = [loop_results[4 + D_CHUNKS + i] for i in range_constexpr(4)]
            if const_expr(not idle):
                v_o, _ = gemm_helper.stream(
                    p_last, stager, fx.Int32(t_end) - 1, None, q_ops, v_o
                )
            return m_row, l_row, v_o

        def _new_phase(u0, u_end, m_row, l_row, v_o, idle=False):
            """New-token tiles [u0, u_end) (an even count), new-token indices 64 u, from the bf16 K rows and V
            images: LDS DMAs straight into the image slots, no conversion. Same hand-over as the cache phase.
            """
            lims = (ctx.q_start_pos_i32, ctx.q_row_i32)
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            stager.dma_new(u0, u0)
            stager.dma_new(fx.Int32(u0) + 1, None)
            stager.dma_new(fx.Int32(u0) + 2, None)
            stager.zero_v(fx.Int32(u0) - 1)
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
            if const_expr(idle):
                v_s0 = (ctx.c_zero_v16f32, ctx.c_zero_v16f32)
            else:
                _, v_s0 = gemm_helper.stream(None, stager, None, u0, q_ops, v_o)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
            init_args = [m_row, l_row] + v_o + list(v_s0) + p_zero

            def _pair_new(j, loop_args, masked):
                m_row = loop_args[0]
                l_row = loop_args[1]
                n = 2 + D_CHUNKS
                v_o = [loop_args[2 + i] for i in range_constexpr(D_CHUNKS)]
                v_s = (loop_args[n], loop_args[n + 1])
                p_ops = [loop_args[n + 2 + i] for i in range_constexpr(4)]
                stager.dma_new(j + 3, j + 1)
                stager.dma_new(j + 4, j + 2)
                if const_expr(not idle):
                    p_ops, v_s, m_row, l_row, v_o = _step(
                        p_ops,
                        fx.Int32(j) - 1,
                        j + 1,
                        v_s,
                        j,
                        m_row,
                        l_row,
                        v_o,
                        masked,
                        lims,
                    )
                    p_ops, v_s, m_row, l_row, v_o = _step(
                        p_ops, j, j + 2, v_s, j + 1, m_row, l_row, v_o, masked, lims
                    )
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)
                return [m_row, l_row] + v_o + list(v_s) + p_ops

            t_diag = fx.Int32(ctx.q_start) // BN
            n_free = (t_diag - fx.Int32(u0)) // 2
            n_free = (n_free > fx.Int32(0)).select(n_free, fx.Int32(0))
            u_mid = fx.Int32(u0) + 2 * n_free
            u_mid = fx.Index((u_mid < fx.Int32(u_end)).select(u_mid, fx.Int32(u_end)))
            loop_results = init_args
            for j, loop_args in range(fx.Index(u0), u_mid, 2, init=init_args):
                loop_results = yield _pair_new(j, loop_args, False)
            mid = loop_results
            for j, loop_args in range(u_mid, fx.Index(u_end), 2, init=mid):
                loop_results = yield _pair_new(j, loop_args, True)
            m_row = loop_results[0]
            l_row = loop_results[1]
            v_o = [loop_results[2 + i] for i in range_constexpr(D_CHUNKS)]
            p_last = [loop_results[4 + D_CHUNKS + i] for i in range_constexpr(4)]
            if const_expr(not idle):
                v_o, _ = gemm_helper.stream(
                    p_last, stager, fx.Int32(u_end) - 1, None, q_ops, v_o
                )
            return m_row, l_row, v_o

        # Seed the running max at the floor `floor_masked_max` clamps every tile max to, not -inf (fast math makes
        # a compile-time -inf poison).
        m_row = ctx.c_neg_floor
        l_row = ctx.c_zero_f
        v_o = [ctx.c_zero_v16f32 for _ in range_constexpr(D_CHUNKS)]
        # a wave whose rows all lie past its sequence's end (the tail q-block of a ragged sequence) skips the MFMAs
        # and the softmax but keeps its share of the image conversion and every barrier; wave-uniform (SGPR) branch
        live_i32 = (fx.Int32(ctx.q_start_pos_i32) < fx.Int32(ctx.seqlen_q_v)).select(
            fx.Int32(1), fx.Int32(0)
        )
        wave_live = fx.Int32(
            rocdl.readfirstlane(T.i32, live_i32.ir_value())
        ) != fx.Int32(0)
        if const_expr(NEW_KV):
            # prefix from the cache (raw e4m3 logits and values; every key below the prefix end is visible), then the
            # causal block of the new tokens in bf16; between them O and m move to the unscaled units
            p_last_pos = ctx.delta_i32 - 1
            # an empty phase (no prefix, or a split without new-token tiles) skips its prologue too
            if ctx.ph1_t1 > ctx.ph1_t0:
                if wave_live:
                    m_row, l_row, v_o = _cache_phase(
                        ctx.ph1_t0,
                        ctx.ph1_t1,
                        ctx.delta_i32 // BN,
                        (p_last_pos, p_last_pos),
                        m_row,
                        l_row,
                        v_o,
                    )
                else:
                    m_row, l_row, v_o = _cache_phase(
                        ctx.ph1_t0,
                        ctx.ph1_t1,
                        ctx.delta_i32 // BN,
                        (p_last_pos, p_last_pos),
                        m_row,
                        l_row,
                        v_o,
                        True,
                    )
            softmax_helper.scale_o(v_o, ctx.vd_fp8)
            m_row = (fx.Float32(m_row) > fx.Float32(-1.0e30)).select(
                fx.Float32(m_row) * ctx.kd_fp8, ctx.c_neg_floor
            )
            softmax_helper.c_logit_scale = ctx.c_logit_scale_new
            output_store.c_logit_scale = ctx.c_logit_scale_new
            if ctx.ph2_u1 > ctx.ph2_u0:
                if wave_live:
                    m_row, l_row, v_o = _new_phase(
                        ctx.ph2_u0, ctx.ph2_u1, m_row, l_row, v_o
                    )
                else:
                    m_row, l_row, v_o = _new_phase(
                        ctx.ph2_u0, ctx.ph2_u1, m_row, l_row, v_o, True
                    )
            v_scale = fx.Float32(1.0)
        else:
            if wave_live:
                m_row, l_row, v_o = _cache_phase(
                    ctx.split_t0,
                    ctx.split_t_end,
                    (fx.Int32(ctx.q_start) + ctx.delta_i32) // BN,
                    None,
                    m_row,
                    l_row,
                    v_o,
                )
            else:
                m_row, l_row, v_o = _cache_phase(
                    ctx.split_t0,
                    ctx.split_t_end,
                    (fx.Int32(ctx.q_start) + ctx.delta_i32) // BN,
                    None,
                    m_row,
                    l_row,
                    v_o,
                    True,
                )
            v_scale = ctx.vd_fp8
        l_lo, l_hi = _reduction_pair(l_row)
        l_row = fx.Float32(l_lo) + fx.Float32(l_hi)

        inv_l_rcp = rocdl.rcp(T.f32, _raw(l_row))
        inv_l = fx.Float32(
            (fx.Float32(l_row) > ctx.c_zero_f).select(inv_l_rcp, ctx.c_zero_f)
        )
        inv_l = inv_l * v_scale
        softmax_helper.scale_o(v_o, inv_l)
        rocdl.s_barrier()
        if const_expr(not SPLITK):
            output_store.store_final_o(v_o, q_row, m_row, l_row)
        else:
            output_store.store_splitk_partial_o(v_o, m_row, l_row, q_row)
            output_store.store_empty_split()

    # V images of the new tokens (bf16 new K/V): per sequence and 64-token tile, the 16 PV operands (b = 4 j + dc)
    # of the 64 lanes, lane l holding V[key, 32 dc + l % 32] for the keys of P's k-slots (op_lds), 16 KiB; tile u of
    # sequence b at tile cu[b] // 64 + b + u (disjoint across sequences), keys past the sequence read zeros.
    @flyc.kernel(known_block_size=[256, 1, 1])
    def new_v_image_kernel(
        VNew: fx.Tensor, VImg: fx.Tensor, CuSeqQ: fx.Tensor, stride_vn: fx.Int32
    ):
        u = fx.Int32(fx.Index(gpu.block_idx.x)) // 4
        j = fx.Int32(fx.Index(gpu.block_idx.x)) % 4
        b = fx.Index(gpu.block_idx.y)
        tid = fx.Int32(fx.Index(gpu.thread_idx.x))
        cu_div = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(CuSeqQ), fx.make_layout(1, 1)
        )
        cu_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        cu_t = Vec.make_type(1, fx.Int32)
        q0 = fx.Int32(_cu_load(cu_div, b, cu_atom, cu_t))
        n = fx.Int32(_cu_load(cu_div, b + 1, cu_atom, cu_t)) - q0
        stride = fx.Int32(stride_vn)
        src_addr = fx.Int64(fx.ptrtoint(fx.get_iter(VNew))) + fx.Int64(q0) * fx.Int64(
            stride * 2
        )
        src = buffer_ops.create_buffer_resource_from_addr(
            _raw(src_addr), num_records_bytes=_raw(fx.Int64(n) * fx.Int64(stride * 2))
        )
        tile0 = q0 // 64 + fx.Int32(b)
        dst_addr = (
            fx.Int64(fx.ptrtoint(fx.get_iter(VImg))) + fx.Int64(tile0) * IMG_TILE_BYTES
        )
        dst = buffer_ops.create_buffer_resource_from_addr(
            _raw(dst_addr),
            num_records_bytes=_raw(fx.Int64((n + 63) // 64) * IMG_TILE_BYTES),
        )
        dc = tid // 64
        lane = tid % 64
        base = (u * 64 + j * 16 + (lane // 32) * 4) * stride + dc * 32 + lane % 32
        vals = []
        for i in range_constexpr(8):
            key = 8 * (i // 4) + i % 4
            vals.append(
                buffer_ops.buffer_load(
                    src, _raw(base + key * stride), vec_width=1, dtype=T.bf16
                )
            )
        pack = Vec.from_elements(vals, fx.BFloat16).bitcast(fx.Int32)
        off = u * IMG_TILE_BYTES + (4 * j + dc) * 1024 + lane * 16
        buffer_ops.buffer_store(pack.ir_value(), dst, _raw(off), offset_is_bytes=True)

    # Combine kernel: out = sum_s w_s * O_s / sum_s w_s * l_s, w_s = exp2(m_s - m_max).
    # One wave row of 32 lanes covers a (b, h, s) row, 4 contiguous cols/lane.
    COMBINE_BLOCK = 256
    COMBINE_LANES_PER_ROW = traits.HEAD_DIM_V // 4
    COMBINE_ROWS_PER_BLOCK = COMBINE_BLOCK // COMBINE_LANES_PER_ROW

    @flyc.kernel(known_block_size=[COMBINE_BLOCK, 1, 1])
    def flash_attn_splitk_combine_kernel(
        O: fx.Tensor,
        WS: fx.Tensor,
        CuSeqQ: fx.Tensor,
        LSE: fx.Tensor,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
        stride_o_n: fx.Int32,
        lse_stride_h: fx.Int32,
    ):
        ctx = DualwaveSplitKCombineContext(
            traits,
            O,
            WS,
            batch_size,
            seq_len,
            stride_o_n,
            CuSeqQ=CuSeqQ,
            LSE=LSE,
            lse_stride_h=lse_stride_h,
        )
        ctx.init_types_and_constants()
        ctx.init_runtime_indices()
        ctx.init_thread_mapping(COMBINE_ROWS_PER_BLOCK, COMBINE_LANES_PER_ROW)
        ctx.init_workspace()
        ctx.init_descriptors()

        combine = DualwaveSplitKCombineHelper(ctx)
        m_s, l_s = combine.load_ml_rows()
        m_max = combine.reduce_m_max(m_s)
        acc, den = combine.accumulate_splits(m_s, l_s, m_max)
        if const_expr(RETURN_LSE):
            combine.store_lse(m_max, den)
        o_pack = combine.pack_output(acc, den)
        combine.store_output(o_pack)

    @flyc.jit
    def launch_fp8kv_bf16mfma_prefill(
        Q: fx.Tensor,
        KV: fx.Tensor,
        BlockTable: fx.Tensor,
        O: fx.Tensor,
        Workspace: fx.Tensor,
        CuSeqQ: fx.Tensor,
        SeqLensKv: fx.Tensor,
        QDescale: fx.Tensor,
        KDescale: fx.Tensor,
        VDescale: fx.Tensor,
        LSE: fx.Tensor,
        KNew: fx.Tensor,
        VNew: fx.Tensor,
        VImg: fx.Tensor,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
        bt_stride: fx.Int32,
        stride_q_n: fx.Int32,
        page_stride: fx.Int32,
        softmax_scale: fx.Float32,
        lse_stride_h: fx.Int32,
        stride_kn: fx.Int32,
        stride_vn: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008  framework idiom
    ):
        bs_idx = fx.Index(batch_size)
        sl_idx = fx.Index(seq_len)
        num_q_blocks = (sl_idx + BLOCK_M - 1) // BLOCK_M
        if const_expr(SPLITK):
            grid_z = bs_idx * NUM_KV_SPLITS
        elif const_expr(BATCH_INTERLEAVE_GROUP > 1):
            grid_z = bs_idx // BATCH_INTERLEAVE_GROUP
        else:
            grid_z = bs_idx

        passthrough_entries = (
            [
                ["denormal-fp-math-f32", "preserve-sign,preserve-sign"],
                ["no-nans-fp-math", "true"],
                ["unsafe-fp-math", "true"],
            ]
            if const_expr(daz)
            else None
        )
        if const_expr(NEW_KV):
            new_v_image_kernel(VNew, VImg, CuSeqQ, stride_vn).launch(
                grid=((sl_idx + 63) // 64 * 4, bs_idx, 1),
                block=(256, 1, 1),
                stream=stream,
            )
        fp8kv_bf16mfma_prefill_kernel(
            Q,
            KV,
            BlockTable,
            O,
            Workspace,
            CuSeqQ,
            SeqLensKv,
            QDescale,
            KDescale,
            VDescale,
            LSE,
            KNew,
            VImg,
            seq_len,
            bt_stride,
            stride_q_n,
            page_stride,
            softmax_scale,
            lse_stride_h,
            stride_kn,
            value_attrs={
                "rocdl.waves_per_eu": 1,
                "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
                "passthrough": passthrough_entries,
            },
        ).launch(
            grid=(NUM_HEADS_Q * BATCH_INTERLEAVE_GROUP, num_q_blocks, grid_z),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
        )
        if const_expr(SPLITK):
            # One batch per y block keeps the combine kernel's O descriptor wave-uniform.
            combine_rows = NUM_HEADS_Q * sl_idx
            combine_blocks = (
                combine_rows + (COMBINE_ROWS_PER_BLOCK - 1)
            ) // COMBINE_ROWS_PER_BLOCK
            if const_expr(traits.HEAD_DIM_V == HEAD_DIM):
                stride_o_n = stride_q_n
            else:
                stride_o_n = fx.Int32(DEFAULT_STRIDE_O_N)
            flash_attn_splitk_combine_kernel(
                O, Workspace, CuSeqQ, LSE, batch_size, seq_len, stride_o_n, lse_stride_h
            ).launch(
                grid=(combine_blocks, bs_idx, 1),
                block=(COMBINE_BLOCK, 1, 1),
                stream=stream,
            )

    _dualwave_swp_llvm_options = {
        "enable-post-misched": False,
        "lsr-drop-solution": True,
        "disable-machine-sink": True,
    }

    _dualwave_swp_compile_hints = {
        "fast_fp_math": True,
        "unsafe_fp_math": True,
        "llvm_options": _dualwave_swp_llvm_options,
    }

    def _prepare(
        Q,
        KV,
        BlockTable,
        O,
        batch_size,
        seq_len,
        *,
        cu_seqlens_q,
        seq_lens_kv,
        page_stride,
        softmax_scale,
        q_descale,
        k_descale,
        v_descale,
        workspace=None,
        lse=None,
        lse_stride_h=0,
        k_new=None,
        v_new=None,
        v_img=None,
        stream=None,
    ):
        if NEW_KV and (k_new is None or v_new is None or v_img is None):
            raise ValueError("new_kv=True takes k_new, v_new and the v_img scratch")
        if SPLITK and workspace is None:
            raise ValueError("num_kv_splits > 1 requires a fp32 workspace")
        if RETURN_LSE and (lse is None or not lse_stride_h):
            raise ValueError(
                "return_lse=True requires a fp32 lse tensor and lse_stride_h"
            )
        return (
            Q,
            KV,
            BlockTable,
            O,
            workspace if SPLITK else O,
            cu_seqlens_q,
            seq_lens_kv,
            q_descale,
            k_descale,
            v_descale,
            O if lse is None else lse,
            k_new if NEW_KV else Q,
            v_new if NEW_KV else Q,
            v_img if NEW_KV else O,
            batch_size,
            seq_len,
            BlockTable.stride(0),
            DEFAULT_STRIDE_Q_N,
            page_stride,
            softmax_scale,
            lse_stride_h,
            k_new.stride(0) if NEW_KV else 0,
            v_new.stride(0) if NEW_KV else 0,
            fx.Stream(stream),
        )

    def _launch(*args, **kwargs):
        with CompilationContext.compile_hints(_dualwave_swp_compile_hints):
            a = _prepare(*args, **kwargs)
            cf = getattr(launch_fp8kv_bf16mfma_prefill, "_cf", None)
            if cf is None:
                launch_fp8kv_bf16mfma_prefill._cf = flyc.compile(
                    launch_fp8kv_bf16mfma_prefill, *a
                )
            else:
                cf(*a)

    def _compile(*args, **kwargs):
        with CompilationContext.compile_hints(_dualwave_swp_compile_hints):
            return flyc.compile(
                launch_fp8kv_bf16mfma_prefill, *_prepare(*args, **kwargs)
            )

    _launch.compile = _compile

    return _launch
