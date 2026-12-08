# SPDX-License-Identifier: MIT
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""gfx950 DUALWAVE_SWP FP8 flash attention."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.runtime.device import get_rocm_arch as get_hip_arch

from aiter.ops.flydsl.kernels.fmha_gfx950.op_combine import (
    DualwaveSplitKCombineContext,
    DualwaveSplitKCombineHelper,
)
from aiter.ops.flydsl.kernels.fmha_gfx950.op_epilog import DualwaveFp8StoreHelper
from aiter.ops.flydsl.kernels.fmha_gfx950.op_gemm import DualwaveFp8GemmHelper
from aiter.ops.flydsl.kernels.fmha_gfx950.op_lds import (
    DualwaveFp8KvGmemToLdsLoader,
    DualwaveFp8KvLdsToVgprLoader,
    DualwaveFp8QLoader,
)
from aiter.ops.flydsl.kernels.fmha_gfx950.op_softmax import DualwaveFp8SoftmaxHelper
from aiter.ops.flydsl.kernels.fmha_gfx950.pipeline import (
    DualwaveFp8KernelContext,
    _make_dualwave_swp_fp8_traits,
    _s_setprio,
    _stagger_extra_barrier_if_one,
    _waitcnt_vm_n,
    bn64_logical_block,
    dualwave_fp8_dma_per_iter,
)
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

# conventional_bn64 wave priorities: K reads + QK above V reads + PV above softmax.
BN64_QK_PRIO = 2
BN64_PV_PRIO = 1
# D256 (2 waves/SIMD) measured faster with PV at 3; the 3-waves/SIMD head dims keep BN64_PV_PRIO.
BN64_PV_PRIO_D256 = 3


def build_flash_attn_dualwave_swp_fp8_module(
    num_heads,
    head_dim,
    head_dim_v=None,
    causal=True,
    num_kv_heads=None,
    daz=True,
    dualwave_swp_lazy_rescale=True,
    rescale_threshold=6.0,
    dualwave_swp_setprio=True,
    dualwave_swp_enable_stagger=True,
    num_kv_splits=1,
    varlen=False,
    cross_seqlen=False,
    block_m=256,
    batch_interleave_group=1,
    return_lse=False,
    paged=False,
    kv_cache_layout="linear",
    out_dtype="bf16",
    body_variant="default",
    gqa_pack_m=False,
    batch_chunks=1,
    interleaved=False,
    xcd_remap=0,
    split_tile=None,
    o_staged=None,
    o_store_nt=None,
    kv_strides=None,
    kv_page_size=None,
):
    """Build the gfx950 dual-wave fp8 launcher (dense, packed varlen, or split-K).

    conventional_bn64 only: ``batch_chunks`` (>= ceil((batch + 1) / 64)) sizes the on-device cu_seqlens_q scan, and
    ``interleaved`` orders a uniform causal batch's q-blocks rank-major; both are compile-time. ``o_staged`` (None:
    on wherever it applies) stages O through LDS for 1 KB contiguous stores; ``o_store_nt`` (None: follows
    ``o_staged``) makes O stores non-temporal. ``kv_strides`` (paged linear) is the compile-time
    (page, token, head) element stride of K and V; None is the dense layout. ``kv_page_size`` is the cache's
    tokens per page (None: BLOCK_N); 16 and 32 are conventional_bn64 linear only, with each pool below 2**31 bytes.
    """
    gpu_arch = get_hip_arch()

    if not gpu_arch.startswith("gfx950"):
        raise RuntimeError(
            f"flash_attn_dualwave_swp requires gfx950+ (uses ds_read_tr16_b64), got {gpu_arch}"
        )
    if head_dim_v is None:
        head_dim_v = head_dim
    if paged and int(num_kv_splits) > 1 and body_variant != "conventional_bn64":
        raise NotImplementedError("paged split-K is conventional_bn64 only")
    if out_dtype == "f16" and int(num_kv_splits) > 1:
        # The split-K combine packs and decodes bf16 partials.
        raise NotImplementedError("f16 output with split-K is not built yet")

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
        dualwave_swp_lazy_rescale=dualwave_swp_lazy_rescale,
        rescale_threshold=rescale_threshold,
        dualwave_swp_setprio=dualwave_swp_setprio,
        dualwave_swp_enable_stagger=dualwave_swp_enable_stagger,
        num_kv_splits=num_kv_splits,
        varlen=varlen,
        cross_seqlen=cross_seqlen,
        batch_interleave_group=batch_interleave_group,
        return_lse=return_lse,
        paged=paged,
        kv_cache_layout=kv_cache_layout,
        out_dtype=out_dtype,
        body_variant=body_variant,
        gqa_pack_m=gqa_pack_m,
        batch_chunks=batch_chunks,
        interleaved=interleaved,
        xcd_remap=xcd_remap,
        split_tile=split_tile,
        o_staged=o_staged,
        o_store_nt=o_store_nt,
        kv_strides=kv_strides,
        kv_page_size=kv_page_size,
    )
    # Builder-level aliases used by SharedStorage and the launch/compile wrappers.
    SPLITK = traits.SPLITK
    BLOCK_M = traits.BLOCK_M
    BLOCK_SIZE = traits.BLOCK_SIZE
    HEAD_DIM = traits.HEAD_DIM
    NUM_HEADS_Q = traits.NUM_HEADS_Q
    BATCH_INTERLEAVE_GROUP = traits.BATCH_INTERLEAVE_GROUP
    RETURN_LSE = traits.RETURN_LSE
    # Scalar softmax FMAs and row-sum adds for conventional_bn64 (needs SLP off, see the llvm options below).
    BN64_SCALAR_SOFTMAX = traits.BODY_VARIANT == "conventional_bn64"
    # The bound test is the lazy threshold's test without the row max; eager rescale keeps the max-based fast loop.
    BN64_MAX_FREE = BN64_SCALAR_SOFTMAX and traits.DUALWAVE_SWP_LAZY_RESCALE
    DEFAULT_STRIDE_Q_N = traits.DEFAULT_STRIDE_Q_N
    DEFAULT_STRIDE_O_N = traits.DEFAULT_STRIDE_O_N
    DEFAULT_STRIDE_KV_N = traits.DEFAULT_STRIDE_KV_N
    _lds_elem_dtype = fx.Float8E4M3FN

    # fx.Array rejects a length of 0.
    _q_lds_elems = BLOCK_M * HEAD_DIM if traits.QLDS else 16

    if traits.PAGED and traits.BODY_VARIANT != "conventional_bn64":

        @fx.struct
        class SharedStorage:
            kv: fx.Array[_lds_elem_dtype, traits.LDS_KV_TOTAL_SIZE, 16]
            vt: fx.Array[fx.BFloat16, traits.VT_BF16_TOTAL, 16]
            q: fx.Array[_lds_elem_dtype, _q_lds_elems, 16]
            bt: fx.Array[fx.Int32, traits.PAGED_BT_LDS_SIZE, 16]

    elif traits.BODY_VARIANT == "conventional_bn64":
        # The staged O epilogue overlays each half of its tile on one ring buffer once the last tile is consumed.
        # Two unions keep kv and vt distinct LDS objects, so the backend keeps their alias scopes: a K/V DMA into
        # one ring buffer does not serialise ds_reads of the other. Each O half stays in bounds of its own object.
        @fx.union
        class KvOrOLo:
            kv: fx.Array[_lds_elem_dtype, traits.LDS_KV_TOTAL_SIZE, 16]
            o: fx.Array[fx.Int8, traits.O_STAGE_BYTES // 2, 16]

        @fx.union
        class VtOrOHi:
            vt: fx.Array[fx.BFloat16, traits.VT_BF16_TOTAL, 16]
            o: fx.Array[fx.Int8, traits.O_STAGE_BYTES // 2, 16]

        @fx.struct
        class SharedStorage:
            ko: KvOrOLo
            vo: VtOrOHi
            q: fx.Array[_lds_elem_dtype, _q_lds_elems, 16]

    else:

        @fx.struct
        class SharedStorage:
            kv: fx.Array[_lds_elem_dtype, traits.LDS_KV_TOTAL_SIZE, 16]
            vt: fx.Array[fx.BFloat16, traits.VT_BF16_TOTAL, 16]
            q: fx.Array[_lds_elem_dtype, _q_lds_elems, 16]

    def _init_fwd_helpers(ctx):
        ctx.init_types_and_constants()
        ctx.init_runtime_indices()
        ctx.init_lds(SharedStorage)
        ctx.init_thread_mapping()
        if const_expr(BN64_SCALAR_SOFTMAX):
            # Descales first: they ride the sequence lookup's round trip instead of adding one before tile 0's DMAs.
            ctx.issue_descale_loads()
        elif const_expr(traits.CAUSAL):
            # bn64's sequence lookup orders its q-blocks longest-first itself.
            ctx.init_causal_lpt_order()
        ctx.init_sequence_lengths()
        ctx.init_descriptors()
        ctx.init_atoms_and_lds_ptrs()
        ctx.init_dma_thread_offsets()
        if const_expr(not BN64_SCALAR_SOFTMAX):
            ctx.init_descale()
        ctx.init_tile_bounds()
        if const_expr(traits.BODY_VARIANT == "default" or SPLITK):
            ctx.init_workspace_io()

        return (
            DualwaveFp8QLoader(ctx),
            DualwaveFp8GemmHelper(ctx),
            DualwaveFp8SoftmaxHelper(ctx),
            DualwaveFp8KvGmemToLdsLoader(ctx),
            DualwaveFp8KvLdsToVgprLoader(ctx),
            DualwaveFp8StoreHelper(ctx),
        )

    @flyc.jit
    def _fwd_body(ctx):
        (
            q_loader,
            gemm_helper,
            softmax_helper,
            kv_gmem_to_lds,
            kv_lds_to_regs,
            output_store,
        ) = _init_fwd_helpers(ctx)

        BN = traits.BLOCK_N
        D_CHUNKS = traits.D_CHUNKS
        NPF = const_expr(traits.NUM_PREFETCH_K)
        NPF_I = const_expr(fx.Index(NPF))
        t0 = ctx.split_t0
        t_end = ctx.split_t_end

        def _pp_prio(v):
            if const_expr(traits.DUALWAVE_SWP_SETPRIO):
                _s_setprio(v)

        DMA_PER_ITER = const_expr(dualwave_fp8_dma_per_iter(traits))

        def _phase_bar():
            _waitcnt_vm_n(DMA_PER_ITER)
            rocdl.sched_barrier(0)
            fx.gpu.barrier()
            rocdl.sched_barrier(0)

        def _softmax_part(v_s, l_row, m_new):
            v_s = softmax_helper.sub_m(v_s, m_new)
            v_p = softmax_helper.exp2(v_s, 0)
            v_p = softmax_helper.exp2(v_p, 16)
            l_row = softmax_helper.reduce_sum(l_row, v_p)
            v_p = gemm_helper.cast_p_fp8_direct(v_p)
            return v_p, l_row

        def _pv_part(v_p, v_v, v_o):
            v_o = gemm_helper.pv(v_p, v_v, v_o)
            return softmax_helper.anchor_v_o(v_o)

        def _mask_sub(v_s, tile_idx):
            if const_expr(traits.CAUSAL):
                return v_s
            return softmax_helper.seq_pad_mask_if_needed(v_s, tile_idx)

        def _mask_pair(v_s_a, v_s_b, j):
            if const_expr(traits.CAUSAL):
                return softmax_helper.causal_mask_pair_if_needed(v_s_a, v_s_b, j)
            return v_s_a, v_s_b

        def _correct_o(v_o, m_row, l_row, m_tile):
            if const_expr(traits.DUALWAVE_SWP_LAZY_RESCALE):
                return softmax_helper.lazy_correct_o(v_o, m_row, l_row, m_tile)
            m_new, corr = softmax_helper.rescale_from_tile_max(m_row, m_tile)
            softmax_helper.scale_o(v_o, corr)
            return v_o, m_new, softmax_helper.apply_l_rescale(l_row, corr)

        def _merge_tile_max(v_s_a, v_s_b):
            m_tile = softmax_helper.max2(
                softmax_helper.reduce_max(v_s_a), softmax_helper.reduce_max(v_s_b)
            )
            m_tile = softmax_helper.floor_masked_max(m_tile)
            return m_tile

        def _load_q_regs():
            ctx.init_q_row()
            return ctx.q_row, gemm_helper.load_q_wide()

        if const_expr(not traits.QLDS):
            q_row, q_wide = _load_q_regs()
        else:
            q_row, q_wide = None, None

        pages = [None] * 4
        if const_expr(traits.PAGED):
            kv_gmem_to_lds.load_block_table_to_lds()
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.gpu.barrier()
            pages = kv_gmem_to_lds.end_page_ids(
                kv_gmem_to_lds.begin_page_ids(
                    [fx.Index(t0) + i for i in range_constexpr(4)]
                )
            )

        kv_gmem_to_lds.load_k(t0 * BN, t0 % NPF_I, pages[0])
        if const_expr(traits.QLDS):
            q_loader.stage_q_to_lds()
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            rocdl.sched_barrier(0)
            fx.gpu.barrier()
            q_row, q_wide = _load_q_regs()

        kv_gmem_to_lds.load_k((t0 + 1) * BN, (t0 + 1) % NPF_I, pages[1])
        kv_gmem_to_lds.load_v(t0 * BN, t0 % NPF_I, pages[0])
        kv_gmem_to_lds.load_v((t0 + 1) * BN, (t0 + 1) % NPF_I, pages[1])
        kv_gmem_to_lds.load_k((t0 + 2) * BN, (t0 + 2) % NPF_I, pages[2])
        kv_gmem_to_lds.load_k((t0 + 3) * BN, (t0 + 3) % NPF_I, pages[3])
        kv_gmem_to_lds.load_v((t0 + 2) * BN, (t0 + 2) % NPF_I, pages[2])
        kv_gmem_to_lds.load_v((t0 + 3) * BN, (t0 + 3) % NPF_I, pages[3])
        if const_expr(traits.QLDS):
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        else:
            _waitcnt_vm_n(DMA_PER_ITER)
        rocdl.sched_barrier(0)
        fx.gpu.barrier()
        rocdl.sched_barrier(0)

        if const_expr(traits.DUALWAVE_SWP_ENABLE_STAGGER):
            _stagger_extra_barrier_if_one(ctx.stagger_i32)
        _pp_prio(1)

        # Seed the running max at the same floor `floor_masked_max` clamps every
        # tile max to, not -inf: max(floor, m_tile) == max(-inf, m_tile) for any
        # tile the kernel can produce, but the kernel compiles with fast fp math
        # (nnan+ninf), under which a *compile-time* -inf reaching an arithmetic op
        # is poison. A q-block whose causal window is empty skips the tile loop
        # entirely and carries this seed straight into `m_row * c_logit_scale` in
        # the epilogue, so with -inf that multiply yields a garbage register and
        # the fully-masked row's LSE comes out NaN instead of -inf.
        m_row = ctx.c_neg_floor
        l_row = ctx.c_zero_f
        v_o = [ctx.c_zero_v16f32 for _ in range_constexpr(D_CHUNKS)]

        def _ring_wrap(x):
            return (x >= NPF_I).select(x - NPF_I, x)

        init_args = [m_row, l_row] + v_o + [t0 % NPF_I]
        loop_results = init_args
        for j, loop_args in range(fx.Index(t0), t_end, 2, init=init_args):
            m_row = loop_args[0]
            l_row = loop_args[1]
            v_o = [loop_args[2 + i] for i in range_constexpr(D_CHUNKS)]

            a_buf = loop_args[2 + D_CHUNKS]
            b_buf = _ring_wrap(a_buf + 1)
            nn_a_buf = _ring_wrap(a_buf + 2)
            f_a_buf = _ring_wrap(a_buf + 4)
            f_b_buf = _ring_wrap(a_buf + 5)

            future_pages = [None, None]
            if const_expr(traits.PAGED):
                future_pages = kv_gmem_to_lds.end_page_ids(
                    kv_gmem_to_lds.begin_page_ids([j + 4, j + 5])
                )

            v_k_a = kv_lds_to_regs.load_k(a_buf)
            v_k_b = kv_lds_to_regs.load_k(b_buf)

            v_s_a = gemm_helper.qk(v_k_a, q_wide)
            v_s_b = gemm_helper.qk(v_k_b, q_wide)
            v_v_a = kv_lds_to_regs.load_v(a_buf, j * BN if traits.V_SHUFFLED else None)

            kv_gmem_to_lds.load_k((j + 4) * BN, f_a_buf, future_pages[0])
            kv_gmem_to_lds.load_k((j + 5) * BN, f_b_buf, future_pages[1])
            kv_gmem_to_lds.load_v((j + 4) * BN, f_a_buf, future_pages[0])
            kv_gmem_to_lds.load_v((j + 5) * BN, f_b_buf, future_pages[1])

            _phase_bar()
            _pp_prio(0)
            v_s_a = _mask_sub(v_s_a, j)
            v_s_b = _mask_sub(v_s_b, j + 1)
            v_s_a, v_s_b = _mask_pair(v_s_a, v_s_b, j)
            m_tile = _merge_tile_max(v_s_a, v_s_b)
            v_o, m_new, l_row = _correct_o(v_o, m_row, l_row, m_tile)
            v_o = softmax_helper.anchor_v_o(v_o)
            v_p_a, l_row = _softmax_part(v_s_a, l_row, m_new)
            _phase_bar()
            _pp_prio(1)
            v_v_b = kv_lds_to_regs.load_v(
                b_buf, (j + 1) * BN if traits.V_SHUFFLED else None
            )
            v_o = _pv_part(v_p_a, v_v_a, v_o)
            _phase_bar()
            _pp_prio(0)
            v_p_b, l_row = _softmax_part(v_s_b, l_row, m_new)
            m_row = m_new

            _pp_prio(1)
            v_o = _pv_part(v_p_b, v_v_b, v_o)
            _phase_bar()
            loop_results = yield [m_row, l_row] + v_o + [nn_a_buf]
        m_row = loop_results[0]
        l_row = loop_results[1]
        v_o = [loop_results[2 + i] for i in range_constexpr(D_CHUNKS)]

        # No stable approximate-reciprocal API at FlyDSL 0.5.0: 1.0 / x lowers to arith.divf (IEEE).
        inv_l_rcp = rocdl.rcp(T.f32, fx.as_ir_value(l_row))
        inv_l = fx.Float32(
            (fx.Float32(l_row) > ctx.c_zero_f).select(inv_l_rcp, ctx.c_zero_f)
        )
        inv_l = inv_l * ctx.vd_fp8
        softmax_helper.scale_o(v_o, inv_l)
        fx.gpu.barrier()
        if const_expr(not SPLITK):
            output_store.store_final_o(v_o, q_row, m_row, l_row)
        else:
            output_store.store_splitk_partial_o(v_o, m_row, l_row, q_row)
            output_store.store_empty_split()

    @flyc.jit
    def _conventional_bn64_main(
        ctx, gemm_helper, softmax_helper, kv_gmem_to_lds, kv_lds_to_regs, output_store
    ):
        BN = traits.BLOCK_N
        D_CHUNKS = traits.D_CHUNKS
        t0 = fx.Int64(ctx.split_t0)
        t_end = fx.Int64(ctx.split_t_end)

        # A tile's pages ride the loop carry as SGPRs: one, or KV_SUBPAGES when the cache page is below BLOCK_N.
        NPG = traits.KV_SUBPAGES

        def _pages(raw):
            return fx.Int64(raw[0]) if const_expr(NPG == 1) else list(raw)

        # Tile 0's page came with the sequence lookup; each later page is one scalar load ahead of its DMA.
        page = _pages([ctx.page0] if NPG == 1 else ctx.page_ids(t0))
        # Tile 0's K/V DMAs ahead of Q's global loads: the first barrier's vmcnt(0) waits on the slowest of them.
        kv_gmem_to_lds.load_k(t0 * BN, fx.Int32(0), page)
        kv_gmem_to_lds.load_v(t0 * BN, fx.Int32(0), page)
        next_page = ctx.page_ids(t0 + fx.Int64(1))
        # Q comes straight from global (no LDS stage) so 3 WGs fit per CU.
        ctx.init_q_row()
        q_row = ctx.q_row
        q_wide = gemm_helper.load_q_wide()
        # The logit scale's readfirstlane after tile 0's DMAs and Q's loads issue, so no descale wait precedes them.
        ctx.init_descale()
        # Helpers copied the context before the descales existed.
        for helper in (gemm_helper, softmax_helper, kv_lds_to_regs, output_store):
            helper.c_logit_scale = ctx.c_logit_scale
            helper.vd_fp8 = ctx.vd_fp8

        # Carries nsm = bias - scale * m (not m) and l as this lane's half-row sum.
        nsm = softmax_helper.nsm_init()
        l_row = ctx.c_zero_f
        v_o = [ctx.c_zero_v16f32 for _ in range_constexpr(D_CHUNKS)]
        init_args = [nsm, l_row] + v_o + next_page

        pv_prio = BN64_PV_PRIO_D256 if traits.HEAD_DIM_V == 256 else BN64_PV_PRIO

        def _bn64_prio(v):
            # sched_barrier keeps the priority switch at its phase boundary.
            if const_expr(traits.DUALWAVE_SWP_SETPRIO):
                rocdl.sched_barrier(0)
                _s_setprio(v)
                rocdl.sched_barrier(0)

        def _tile_top():
            # Publish the prefetched tile and release the slot all waves last read.
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            # Keep the scheduler from moving LDS accesses across the barrier; FlyDSL 0.5.0 exports no stable equivalent.
            rocdl.sched_barrier(0)
            fx.gpu.barrier()
            # Same fence after the barrier; no stable sched_barrier equivalent in FlyDSL 0.5.0.
            rocdl.sched_barrier(0)
            # The just-synchronised WG gets the SIMDs for its K reads and QK so its waves reach the next barrier together.
            _bn64_prio(BN64_QK_PRIO)

        def _tile_softmax_pv(j, loop_args, buf, v_s, masked, hi_vis=None):
            nsm = loop_args[0]
            l_row = loop_args[1]
            v_o = [loop_args[2 + i] for i in range_constexpr(D_CHUNKS)]
            if const_expr(masked):
                if const_expr(traits.CAUSAL):
                    v_s = softmax_helper.causal_mask_diag(v_s, fx.Int32(j), hi_vis)
                else:
                    v_s = softmax_helper.seq_pad_mask_if_needed(v_s, fx.Int32(j))
            m_half = softmax_helper.half_row_max(v_s)
            if const_expr(traits.DUALWAVE_SWP_LAZY_RESCALE):
                v_o, nsm, l_row = softmax_helper.lazy_correct_o_nsm(
                    v_o, nsm, l_row, m_half
                )
            else:
                v_o, nsm, l_row = softmax_helper.rebase_nsm(v_o, nsm, l_row, m_half)
            v_s = softmax_helper.sub_nsm(v_s, nsm, BN64_SCALAR_SOFTMAX)
            # A skipped high strip's floor scores exp to exactly 0; branching its exps away costs ~12 VGPRs.
            v_p = softmax_helper.exp2(v_s, 0)
            v_p = softmax_helper.exp2(v_p, 16)
            # Past its exps a wave feeds the matrix pipe (V reads, PV); waves still in softmax yield to it.
            # Held to the next barrier.
            _bn64_prio(pv_prio)
            # Row sum before PV so P's fp32 copy dies before the V reads (3 waves/SIMD budget).
            l_row = softmax_helper.half_row_sum(l_row, v_p, BN64_SCALAR_SOFTMAX)
            v_p = gemm_helper.cast_p_fp8_direct(v_p)
            if const_expr(not masked):
                # Without the general loop's full-tile branch the V reads would hoist into the softmax and spill.
                rocdl.sched_barrier(0)
            if const_expr(V_HALVES):
                return [nsm, l_row] + _pv_v_halves(buf, v_p, v_o)
            # A fast tile is full, so its V needs no invalid-token masking.
            v_v = kv_lds_to_regs.load_v(
                buf,
                j * BN if traits.V_SHUFFLED else None,
                full=not masked,
            )
            if const_expr(not traits.V_SHUFFLED):
                # Inline transpose reads are invisible to LLVM's wait insertion.
                rocdl.s_waitcnt(lgkmcnt=0)
            v_o = gemm_helper.pv(v_p, v_v, v_o)
            return [nsm, l_row] + v_o

        # Fast tiles [t0, t_main) are full, prefetch a real tile and need no mask. Causal: tile j ends at or below
        # the block's first row's diagonal (64 j + 63 <= q_start + delta), so every row sees all its keys, and
        # q_start + delta < seqlen_kv (active block) makes it full. Non-causal: every tile but the last is full.
        # The general loop finishes the rest: the last tile, and causal diagonal tiles.
        t_main = t_end - fx.Int64(1)
        if const_expr(traits.CAUSAL):
            diag_first = fx.Int32(ctx.q_start) + ctx.delta_i32 + fx.Int32(1)
            diag_first = (diag_first > fx.Int32(0)).select(diag_first, fx.Int32(0))
            t_full = fx.Int64(fx.arith.shrui(diag_first, fx.Int32(BN.bit_length() - 1)))
            t_main = (t_main < t_full).select(t_main, t_full)
        t_main = (t_main > t0).select(t_main, t0)

        def _pv_v_halves(buf, v_p, v_o):
            # D256 linear: V read and PV per half of the D chunks, so only half of V's operands are live at once.
            half = D_CHUNKS // 2
            for h in range_constexpr(2):
                dcs = tuple(range(h * half, (h + 1) * half))
                v_v = kv_lds_to_regs.load_v(buf, dcs=dcs)
                rocdl.s_waitcnt(lgkmcnt=0)
                v_o = gemm_helper.pv(v_p, v_v, v_o, dcs)
                rocdl.sched_barrier(0)
            return v_o

        # Without the halves D256 still fits 2 waves (253 VGPR) but measured 10-20% slower.
        V_HALVES = traits.HEAD_DIM_V > 128 and not traits.V_SHUFFLED

        def _fast_softmax_pv(j, loop_args, buf, v_s, first):
            """Max-free softmax (softmax_helper.merged_test_rebase): no row max unless a tile fails the bound test."""
            nsm = loop_args[0]
            l_row = loop_args[1]
            v_o = [loop_args[2 + i] for i in range_constexpr(D_CHUNKS)]
            if const_expr(first is not None):
                nsm = softmax_helper.first_tile_offset(v_s, nsm, first)
            p_lo, p_hi, l_tile, mb = softmax_helper.exp_and_bound(v_s, nsm)
            _bn64_prio(pv_prio)

            def _recompute_s():
                # K is still in this tile's LDS buffer: no barrier since the first read.
                return gemm_helper.qk(kv_lds_to_regs.load_k(buf), q_wide)

            v_o, nsm, l_row, p_lo, p_hi, l_tile = softmax_helper.merged_test_rebase(
                v_o, nsm, l_row, p_lo, p_hi, l_tile, mb, _recompute_s
            )
            # Anchored so the sum, and P's fp32 copy, die before the V reads.
            l_row = softmax_helper.anchor_scalar_f32(fx.Float32(l_row) + l_tile)
            p_lists = softmax_helper.v_s_vec_to_lists((p_lo, p_hi))
            if const_expr(traits.V_SHUFFLED and traits.CAUSAL):
                # V's LDS reads between P's two fp8 packing halves, so the second half's conversions cover their
                # latency before PV's first wait. Packing all of P after the reads kept its fp32 copy live under V
                # and spilled (168 VGPRs, 56 B scratch); the anchored first half frees 16 of those first. Drained
                # first: a pending LDS read would make PV's partial waits lgkmcnt(0).
                # Non-causal measured no gain (0.997).
                rocdl.s_waitcnt(lgkmcnt=0)
                p_lo8 = gemm_helper.cast_p_fp8_half(p_lists, 0)
                # Raw rocdl op: no sched_barrier wrapper in FlyDSL 0.5.0 (only sched_mfma/vmem/dsrd/dswr).
                rocdl.sched_barrier(0)
                v_v = kv_lds_to_regs.load_v(buf, j * BN, full=True)
                v_p = gemm_helper.join_p_fp8_halves(
                    p_lo8, gemm_helper.cast_p_fp8_half(p_lists, 1)
                )
            elif const_expr(V_HALVES):
                v_p = gemm_helper.cast_p_fp8_direct(p_lists)
                rocdl.sched_barrier(0)
                return [nsm, l_row] + _pv_v_halves(buf, v_p, v_o)
            else:
                v_p = gemm_helper.cast_p_fp8_direct(p_lists)
                # Raw rocdl op: no sched_barrier wrapper in FlyDSL 0.5.0.
                rocdl.sched_barrier(0)
                v_v = kv_lds_to_regs.load_v(
                    buf, j * BN if traits.V_SHUFFLED else None, full=True
                )
            if const_expr(not traits.V_SHUFFLED):
                # Inline transpose reads are invisible to LLVM's wait insertion.
                rocdl.s_waitcnt(lgkmcnt=0)
            v_o = gemm_helper.pv(v_p, v_v, v_o)
            return [nsm, l_row] + v_o

        def _fast_tile(j, loop_args, buf, next_buf, first=None):
            _tile_top()
            # pf <= t_main < t_end: a real tile, so no prefetch branch. pf < t_main is full; pf == t_main may be
            # partial (or causal-masked) only in its K tail, which the general loop masks, so K skips the tail sentinel.
            pf = j + fx.Int64(1)
            page = _pages(loop_args[2 + D_CHUNKS :])
            kv_gmem_to_lds.load_k(pf * BN, next_buf, page, real_tile=True, full=True)
            kv_gmem_to_lds.load_v(pf * BN, next_buf, page, real_tile=True)
            # As the general loop's prefetch branch: keep the DMA address math out of QK.
            rocdl.sched_barrier(0)
            v_k = kv_lds_to_regs.load_k(buf)
            v_s = gemm_helper.qk(v_k, q_wide)
            # Stands in for the mask branch: the max/exp would otherwise interleave into QK and spill Q.
            rocdl.sched_barrier(0)
            # The page two tiles ahead after QK, so K's LDS-read waits do not also wait on it; it lands in the
            # softmax. j + 2 >= 2 needs no lower clamp.
            pf_page = ctx.page_ids(j + fx.Int64(2), lower_clamp=False)
            _bn64_prio(0)
            if const_expr(BN64_MAX_FREE):
                out = _fast_softmax_pv(j, loop_args, buf, v_s, first)
            else:
                out = _tile_softmax_pv(j, loop_args, buf, v_s, False)
            return out + pf_page

        # Unrolled by two over a unit-step pair counter: t0 is 0 (bn64 has no split-K), so pair halves read the
        # fixed LDS buffers 0 and 1. An odd leftover tile runs the dynamic body once.
        if const_expr(SPLITK):
            # A split starts at t0 in LDS buffer 0, so the pair counter and buffer parity count from t0.
            n_pairs = fx.Int64(fx.arith.shrui(fx.Int32(t_main - t0), fx.Int32(1)))
            pair_lo = fx.Int64(0)
            tail_lo = t0 + n_pairs * fx.Int64(2)
        else:
            n_pairs = fx.Int64(fx.arith.shrui(fx.Int32(t_main), fx.Int32(1)))
            pair_lo = t0
            tail_lo = n_pairs * fx.Int64(2)

        def _buf_of(j):
            if const_expr(SPLITK):
                return fx.Int32(j - t0) % fx.Int32(2)
            return fx.Int32(j) % fx.Int32(2)

        def _epilogue(loop_results):
            l_row = softmax_helper.finish_half_row_sum(loop_results[1])
            v_o = [loop_results[2 + i] for i in range_constexpr(D_CHUNKS)]
            _bn64_prio(0)
            # No stable approximate-reciprocal API at FlyDSL 0.5.0: 1.0 / x lowers to arith.divf (IEEE).
            inv_l_rcp = rocdl.rcp(T.f32, fx.as_ir_value(l_row))
            inv_l = fx.Float32(
                (fx.Float32(l_row) > ctx.c_zero_f).select(inv_l_rcp, ctx.c_zero_f)
            )
            softmax_helper.scale_o(v_o, inv_l * ctx.vd_fp8)
            if const_expr(SPLITK):
                # P = exp2(scale * s + nsm) folds the fp8 headroom into nsm, so -nsm is the split's log2 reference.
                output_store.store_bn64_partial(v_o, q_row, loop_results[0], l_row)
            else:
                # Paged has no LSE, so the epilogue needs neither m nor l.
                output_store.store_final_o(v_o, q_row)

        # A wave whose first token is past the sequence end (decode or short-q tiles: at G16 three of four waves)
        # has no row to store. Branching once around the whole tile loop keeps the live path's code and carry
        # identical to the unskipped kernel; a per-tile branch that yields O/nsm/l spilled at 256 VGPRs. The empty
        # path takes the same barriers and issues its share of the cooperative K/V DMA. Uniform: q_start and
        # seqlen_q come from the lane scan's readlanes, the wave id from readfirstlane.
        @flyc.jit
        def _live_main():
            pair_results = init_args
            for p, loop_args in range(pair_lo, n_pairs, fx.Int64(1), init=init_args):
                j = fx.Int64(p) * fx.Int64(2)
                if const_expr(SPLITK):
                    j = j + t0
                args = _fast_tile(j, list(loop_args), 0, 1, j == t0)
                args = _fast_tile(j + fx.Int64(1), args, 1, 0)
                pair_results = yield args
            tail_args = list(pair_results)
            fast_results = tail_args
            for j, loop_args in range(tail_lo, t_main, fx.Int64(1), init=tail_args):
                j = fx.Int64(j)
                buf = _buf_of(j)
                fast_results = yield _fast_tile(
                    j, loop_args, buf, fx.Int32(1) - buf, j == t0
                )

            gen_args = list(fast_results)
            loop_results = gen_args
            for j, loop_args in range(t_main, t_end, fx.Int64(1), init=gen_args):
                j = fx.Int64(j)
                buf = _buf_of(j)
                next_buf = fx.Int32(1) - buf
                _tile_top()
                pf = j + fx.Int64(1)
                prefetch_page = _pages(loop_args[2 + D_CHUNKS :])
                if pf < t_end:
                    prefetch_loader = kv_gmem_to_lds
                    prefetch_loader.load_k(pf * BN, next_buf, prefetch_page)
                    prefetch_loader.load_v(pf * BN, next_buf, prefetch_page)
                if const_expr(traits.CAUSAL):
                    # A wave whose last row sees no key of the high 32-key strip skips its K reads, MFMAs and
                    # mask; the floor scores leave the max alone and P there is exactly 0.
                    wave_tokens = traits.ROWS_PER_WAVE
                    if const_expr(traits.GQA_PACK_M):
                        wave_tokens = traits.ROWS_PER_WAVE // traits.GQA_GROUP_SIZE
                    if const_expr(BLOCK_M % traits.GQA_GROUP_SIZE == 0):
                        q_last_pos = ctx.q_start_pos_i32 + fx.Int32(wave_tokens - 1)
                    else:
                        q_last_pos = ctx.q_last_pos_i32
                    hi_vis = q_last_pos + ctx.delta_i32 >= fx.Int32(j * BN) + fx.Int32(
                        BN // 2
                    )
                    v_s_lo = gemm_helper.qk_strip(
                        kv_lds_to_regs.load_k_strip(buf, 0), q_wide
                    )
                    v_s = (
                        v_s_lo,
                        gemm_helper.qk_strip_if(kv_lds_to_regs, buf, q_wide, hi_vis),
                    )
                else:
                    hi_vis = None
                    v_k = kv_lds_to_regs.load_k(buf)
                    v_s = gemm_helper.qk(v_k, q_wide)
                pf_page = ctx.page_ids(j + fx.Int64(2), lower_clamp=False)
                _bn64_prio(0)
                loop_results = (
                    yield _tile_softmax_pv(j, loop_args, buf, v_s, True, hi_vis)
                    + pf_page
                )
            _epilogue(loop_results)

        @flyc.jit
        def _empty_main():
            # The live path's barrier and DMA sequence with no K reads, QK, softmax or PV. Its O is zero and
            # every epilogue drops rows past seqlen_q; the staged epilogue still needs this wave at its barrier.
            def _as_list(v):
                # A one-page carry comes back from the loop as a scalar, not a one-element list.
                return list(v) if isinstance(v, (list, tuple)) else [v]

            # One loop over [t0, t_end): fast tiles' full-tile DMA and the general loop's guarded one issue the
            # same copies for a real tile, and only the last tile has no prefetch.
            for j, loop_args in range(t0, t_end, fx.Int64(1), init=list(next_page)):
                j = fx.Int64(j)
                _tile_top()
                buf_n = fx.Int32(1) - _buf_of(j)
                pf = j + fx.Int64(1)
                prefetch_page = _pages(_as_list(loop_args))
                if pf < t_end:
                    prefetch_loader = kv_gmem_to_lds
                    prefetch_loader.load_k(pf * BN, buf_n, prefetch_page)
                    prefetch_loader.load_v(pf * BN, buf_n, prefetch_page)
                # _tile_top raised this wave to the QK priority; it has no QK, so it yields the SIMD.
                _bn64_prio(0)
                yield ctx.page_ids(j + fx.Int64(2), lower_clamp=False)
            if const_expr(traits.O_STAGED and not SPLITK):
                # The staged final-O epilogue's barrier, which the live waves' O staging waits on; this wave
                # stores nothing. The split-K partial store has no barrier.
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                rocdl.sched_barrier(0)
                fx.gpu.barrier()
                rocdl.sched_barrier(0)

        if ctx.q_start_pos_i32 < fx.Int32(ctx.seqlen_q_v):
            _live_main()
        else:
            _empty_main()

    @flyc.jit
    def _conventional_bn64_body(ctx):
        (
            _q_loader,
            gemm_helper,
            softmax_helper,
            kv_gmem_to_lds,
            kv_lds_to_regs,
            output_store,
        ) = _init_fwd_helpers(ctx)

        def _main():
            _conventional_bn64_main(
                ctx,
                gemm_helper,
                softmax_helper,
                kv_gmem_to_lds,
                kv_lds_to_regs,
                output_store,
            )

        if const_expr(traits.SPLIT_TILE):
            # A split past this tile's own count (known only after the sequence scan) skips the loads, loop
            # and epilogue; the entry check already dropped splits past S_cap. Opaque closure: no carried state.
            if ctx.split_live:
                _main()
        else:
            _main()

    # BN128: two BLOCK_N=64 KV tiles per iteration, one merged softmax correction.
    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def flash_attn_dualwave_swp_fp8_bn128_kernel(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,
        Workspace: fx.Tensor,
        CuSeqQ: fx.Tensor,
        CuSeqKv: fx.Tensor,
        QDescale: fx.Tensor,
        KDescale: fx.Tensor,
        VDescale: fx.Tensor,
        LSE: fx.Tensor,
        seq_len: fx.Int32,
        seq_len_kv: fx.Int32,
        stride_q_n: fx.Int32,
        stride_kv_n: fx.Int32,
        softmax_scale: fx.Float32,
        lse_stride_h: fx.Int32,
    ):
        ctx = DualwaveFp8KernelContext(
            traits,
            Q,
            K,
            V,
            O,
            Workspace,
            CuSeqQ,
            CuSeqKv,
            QDescale,
            KDescale,
            VDescale,
            LSE,
            seq_len,
            seq_len_kv,
            stride_q_n,
            stride_kv_n,
            softmax_scale,
            lse_stride_h,
        )
        _fwd_body(ctx)

    if traits.PAGED:

        @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
        def flash_attn_dualwave_swp_fp8_paged_kernel(
            Q: fx.Tensor,
            K: fx.Tensor,
            V: fx.Tensor,
            O: fx.Tensor,
            Workspace: fx.Tensor,
            CuSeqQ: fx.Tensor,
            CuSeqKv: fx.Tensor,
            QDescale: fx.Tensor,
            KDescale: fx.Tensor,
            VDescale: fx.Tensor,
            LSE: fx.Tensor,
            seq_len: fx.Int32,
            seq_len_kv: fx.Int32,
            stride_q_n: fx.Int32,
            stride_kv_n: fx.Int32,
            softmax_scale: fx.Float32,
            lse_stride_h: fx.Int32,
            BlockTable: fx.Tensor,
            block_table_stride: fx.Int32,
        ):
            ctx = DualwaveFp8KernelContext(
                traits,
                Q,
                K,
                V,
                O,
                Workspace,
                CuSeqQ,
                CuSeqKv,
                QDescale,
                KDescale,
                VDescale,
                LSE,
                seq_len,
                seq_len_kv,
                stride_q_n,
                stride_kv_n,
                softmax_scale,
                lse_stride_h,
                BlockTable=BlockTable,
                block_table_stride=block_table_stride,
            )
            _fwd_body(ctx)

    if BN64_SCALAR_SOFTMAX:
        # One name per compile-time grid mapping, so dumps and AOT artifacts stay distinguishable.
        @flyc.kernel(
            name=(
                "flash_attn_dualwave_swp_fp8_paged_bn64_kernel"
                f"_bc{traits.BATCH_CHUNKS}_il{int(traits.INTERLEAVED)}"
                + (f"_xcdg{traits.XCD_GROUP}" if traits.XCD_GROUP else "")
                + ("_spt" if traits.SPLIT_TILE else "")
                + (
                    f"_kv{traits.KV_PAGE_STRIDE}x{traits.KV_TOKEN_STRIDE}x{traits.KV_HEAD_STRIDE}"
                    if traits.KV_STRIDED
                    else ""
                )
                + (f"_ps{traits.KV_PAGE_SIZE}" if traits.KV_SUBPAGES > 1 else "")
            ),
            known_block_size=[BLOCK_SIZE, 1, 1],
        )
        def flash_attn_dualwave_swp_fp8_paged_bn64_kernel(
            Q: fx.Tensor,
            K: fx.Tensor,
            V: fx.Tensor,
            O: fx.Tensor,
            Workspace: fx.Tensor,
            CuSeqQ: fx.Tensor,
            CuSeqKv: fx.Tensor,
            QDescale: fx.Tensor,
            KDescale: fx.Tensor,
            VDescale: fx.Tensor,
            LSE: fx.Tensor,
            seq_len: fx.Int32,
            seq_len_kv: fx.Int32,
            stride_q_n: fx.Int32,
            stride_kv_n: fx.Int32,
            softmax_scale: fx.Float32,
            lse_stride_h: fx.Int32,
            BlockTable: fx.Tensor,
            block_table_stride: fx.Int32,
            batch_size: fx.Int32,
            kv_splits_rt: fx.Int32,
        ):
            def _live_body():
                ctx = DualwaveFp8KernelContext(
                    traits,
                    Q,
                    K,
                    V,
                    O,
                    Workspace,
                    CuSeqQ,
                    CuSeqKv,
                    QDescale,
                    KDescale,
                    VDescale,
                    LSE,
                    seq_len,
                    seq_len_kv,
                    stride_q_n,
                    stride_kv_n,
                    softmax_scale,
                    lse_stride_h,
                    BlockTable=BlockTable,
                    block_table_stride=block_table_stride,
                    batch_size=batch_size,
                    kv_splits_rt=kv_splits_rt,
                )
                _conventional_bn64_body(ctx)

            if const_expr(SPLITK):
                # Splits >= s_rt are dead. Decided from block ids alone, before the sequence scan, Q, K/V loads
                # or LDS setup, so a dead WG is one uniform branch. The body is an opaque closure so the
                # runtime if lowers to scf.if with no carried state.
                if bn64_logical_block(traits)[1] < kv_splits_rt:
                    _live_body()
            else:
                _live_body()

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
        ctx.init_descriptors()
        ctx.init_workspace()

        combine = DualwaveSplitKCombineHelper(ctx)
        if const_expr(combine.token_mode):
            m_max, acc, den = combine.combine_live_splits()
        else:
            m_s, l_s = combine.load_ml_rows()
            m_max = combine.reduce_m_max(m_s)
            acc, den = combine.accumulate_splits(m_s, l_s, m_max)
        if const_expr(RETURN_LSE):
            combine.store_lse(m_max, den)
        o_pack = combine.pack_output(acc, den)
        combine.store_output(o_pack)

    @flyc.jit
    def launch_flash_attn_dualwave_swp(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,
        Workspace: fx.Tensor,
        CuSeqQ: fx.Tensor,
        CuSeqKv: fx.Tensor,
        QDescale: fx.Tensor,
        KDescale: fx.Tensor,
        VDescale: fx.Tensor,
        LSE: fx.Tensor,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
        seq_len_kv: fx.Int32,
        stride_q_n: fx.Int32,
        stride_kv_n: fx.Int32,
        softmax_scale: fx.Float32,
        lse_stride_h: fx.Int32,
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
        flash_attn_dualwave_swp_fp8_bn128_kernel(
            Q,
            K,
            V,
            O,
            Workspace,
            CuSeqQ,
            CuSeqKv,
            QDescale,
            KDescale,
            VDescale,
            LSE,
            seq_len,
            seq_len_kv,
            stride_q_n,
            stride_kv_n,
            softmax_scale,
            lse_stride_h,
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

    if traits.PAGED:

        @flyc.jit
        def launch_flash_attn_dualwave_swp_paged(
            Q: fx.Tensor,
            K: fx.Tensor,
            V: fx.Tensor,
            O: fx.Tensor,
            Workspace: fx.Tensor,
            CuSeqQ: fx.Tensor,
            CuSeqKv: fx.Tensor,
            QDescale: fx.Tensor,
            KDescale: fx.Tensor,
            VDescale: fx.Tensor,
            LSE: fx.Tensor,
            batch_size: fx.Int32,
            seq_len: fx.Int32,
            seq_len_kv: fx.Int32,
            stride_q_n: fx.Int32,
            stride_kv_n: fx.Int32,
            softmax_scale: fx.Float32,
            lse_stride_h: fx.Int32,
            BlockTable: fx.Tensor,
            block_table_stride: fx.Int32,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008  framework idiom
        ):
            bs_idx = fx.Index(batch_size)
            sl_idx = fx.Index(seq_len)
            num_q_blocks = (sl_idx + BLOCK_M - 1) // BLOCK_M
            grid_heads = NUM_HEADS_Q
            if const_expr(traits.GQA_PACK_M):
                block_q = BLOCK_M // traits.GQA_GROUP_SIZE
                num_q_blocks = (sl_idx + block_q - 1) // block_q
                grid_heads = traits.NUM_HEADS_KV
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
            flash_attn_dualwave_swp_fp8_paged_kernel(
                Q,
                K,
                V,
                O,
                Workspace,
                CuSeqQ,
                CuSeqKv,
                QDescale,
                KDescale,
                VDescale,
                LSE,
                seq_len,
                seq_len_kv,
                stride_q_n,
                stride_kv_n,
                softmax_scale,
                lse_stride_h,
                BlockTable,
                block_table_stride,
                value_attrs={
                    "rocdl.waves_per_eu": 1,
                    "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
                    "passthrough": passthrough_entries,
                },
            ).launch(
                grid=(grid_heads * BATCH_INTERLEAVE_GROUP, num_q_blocks, grid_z),
                block=(BLOCK_SIZE, 1, 1),
                stream=stream,
            )

        launch_flash_attn_dualwave_swp = launch_flash_attn_dualwave_swp_paged

    if BN64_SCALAR_SOFTMAX:

        @flyc.jit
        def launch_flash_attn_dualwave_swp_paged_bn64(
            Q: fx.Tensor,
            K: fx.Tensor,
            V: fx.Tensor,
            O: fx.Tensor,
            Workspace: fx.Tensor,
            CuSeqQ: fx.Tensor,
            CuSeqKv: fx.Tensor,
            QDescale: fx.Tensor,
            KDescale: fx.Tensor,
            VDescale: fx.Tensor,
            LSE: fx.Tensor,
            batch_size: fx.Int32,
            seq_len: fx.Int32,
            seq_len_kv: fx.Int32,
            stride_q_n: fx.Int32,
            stride_kv_n: fx.Int32,
            softmax_scale: fx.Float32,
            lse_stride_h: fx.Int32,
            BlockTable: fx.Tensor,
            block_table_stride: fx.Int32,
            total_q: fx.Int32,
            kv_splits_rt: fx.Int32,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008  framework idiom
        ):
            passthrough_entries = (
                [
                    ["denormal-fp-math-f32", "preserve-sign,preserve-sign"],
                    ["no-nans-fp-math", "true"],
                    ["unsafe-fp-math", "true"],
                ]
                if const_expr(daz)
                else None
            )
            # Compact 1D grid over (slot, KV head): total_q // block_q + batch slots cover every sequence's
            # q-blocks (pipeline._init_compact_sequence). It depends only on total_q and the batch size, so a
            # captured graph stays valid for any cu_seqlens_q with the same totals. Grid x avoids y's 65535 cap.
            # No XCD remap: the K/V a q-block reuses is its sequence's page set, which on a prefill is far larger
            # than L2 per XCD, so co-locating sibling q-blocks was not expected to cut HBM traffic; a remap would
            # also break the longest-first dispatch order the slot order encodes. Not A/B measured.
            block_q = BLOCK_M // traits.GQA_GROUP_SIZE
            num_slots = fx.Index(total_q) // block_q + fx.Index(batch_size)
            flash_attn_dualwave_swp_fp8_paged_bn64_kernel(
                Q,
                K,
                V,
                O,
                Workspace,
                CuSeqQ,
                CuSeqKv,
                QDescale,
                KDescale,
                VDescale,
                LSE,
                seq_len,
                seq_len_kv,
                stride_q_n,
                stride_kv_n,
                softmax_scale,
                lse_stride_h,
                BlockTable,
                block_table_stride,
                batch_size,
                kv_splits_rt,
                value_attrs={
                    # BN64 fits 3 waves/SIMD (<=168 VGPR, 3 WGs of LDS per CU) at D128. D256 fits 2 (253 VGPR, no
                    # spill) only with K reads paced through QK (op_gemm.qk) and V read per half (_pv_v_halves).
                    "rocdl.waves_per_eu": 3 if traits.HEAD_DIM <= 128 else 2,
                    "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
                    "passthrough": passthrough_entries,
                },
            ).launch(
                # Grid y is S_cap (NUM_KV_SPLITS); splits >= kv_splits_rt are dead (pipeline.init_tile_bounds).
                grid=(traits.NUM_HEADS_KV * num_slots, NUM_KV_SPLITS, 1),
                block=(BLOCK_SIZE, 1, 1),
                stream=stream,
            )
            if const_expr(SPLITK):
                # Rows are (token, head) over all total_q packed tokens, so the grid (like the partial workspace)
                # depends on total_q only and a graph captured on a uniform batch combines a ragged replay fully.
                combine_blocks = (
                    NUM_HEADS_Q * fx.Index(total_q) + (COMBINE_ROWS_PER_BLOCK - 1)
                ) // COMBINE_ROWS_PER_BLOCK
                flash_attn_splitk_combine_kernel(
                    O,
                    Workspace,
                    CuSeqQ,
                    LSE,
                    batch_size,
                    seq_len,
                    stride_q_n,
                    lse_stride_h,
                ).launch(
                    grid=(combine_blocks, 1, 1),
                    block=(COMBINE_BLOCK, 1, 1),
                    stream=stream,
                )

        launch_flash_attn_dualwave_swp = launch_flash_attn_dualwave_swp_paged_bn64

    _dualwave_swp_llvm_options = {
        "enable-post-misched": False,
        "lsr-drop-solution": True,
        "disable-machine-sink": True,
    }
    if BN64_SCALAR_SOFTMAX:
        # Keeps SLP from re-packing the scalar softmax into v_pk ops, which wait for the matrix pipe. Per variant:
        # the option is global LLVM state for the compile, and the default body's ISA must not change.
        _dualwave_swp_llvm_options["slp-threshold"] = 100000

    _dualwave_swp_compile_hints = {
        "fast_fp_math": True,
        "unsafe_fp_math": True,
        "llvm_options": _dualwave_swp_llvm_options,
    }

    def _prepare(
        Q,
        K,
        V,
        O,
        batch_size,
        seq_len,
        stride_kv_n=None,
        stride_q_n=None,
        *,
        softmax_scale=None,
        seq_len_kv=None,
        workspace=None,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        lse=None,
        lse_stride_h=0,
        block_table=None,
        block_table_stride=None,
        total_q=None,
        kv_splits=None,
        stream=None,
    ):
        """Normalise the launch arguments shared by the run and compile paths."""
        if stride_kv_n is None:
            stride_kv_n = DEFAULT_STRIDE_KV_N
        if stride_q_n is None:
            stride_q_n = DEFAULT_STRIDE_Q_N
        if softmax_scale is None:
            softmax_scale = HEAD_DIM**-0.5
        # seq_len_kv defaults to seq_len (self-attention / equal Q,KV lengths).
        if seq_len_kv is None:
            seq_len_kv = seq_len
        if BATCH_INTERLEAVE_GROUP > 1 and batch_size % BATCH_INTERLEAVE_GROUP:
            raise ValueError(
                f"flash_attn_dualwave_swp fp8: batch_interleave_group={BATCH_INTERLEAVE_GROUP} requires "
                f"batch_size divisible by it, got batch_size={batch_size}"
            )
        if SPLITK and workspace is None:
            raise ValueError(
                "num_kv_splits > 1 requires a fp32 workspace (see dualwave_splitk_workspace_elems)"
            )
        # O contains 16-bit output, not fp32 LSE. A nonzero lse_stride_h is required
        # to bound the LSE descriptor.
        if RETURN_LSE and (lse is None or not lse_stride_h):
            raise ValueError(
                "return_lse=True requires a fp32 lse tensor and a non-zero "
                f"lse_stride_h, got lse={'None' if lse is None else 'tensor'}, "
                f"lse_stride_h={lse_stride_h}"
            )
        if traits.PAGED:
            if block_table is None or cu_seqlens_q is None or cu_seqlens_kv is None:
                raise ValueError(
                    "paged requires block_table, cu_seqlens_q and per-sequence KV lengths"
                )
            # bn64 reads page ids directly, so only the default body's LDS window caps the length.
            if (
                not BN64_SCALAR_SOFTMAX
                and seq_len_kv > traits.PAGED_BT_LDS_SIZE * traits.BLOCK_N
            ):
                raise ValueError(
                    "paged KV length exceeds the 2048-page LDS block-table limit"
                )
            if block_table_stride is None:
                block_table_stride = block_table.stride(0)
            # bn64's router declines a narrow table (_shapes_ok); the default body stages a row into LDS.
            if not BN64_SCALAR_SOFTMAX and block_table_stride < -(
                -seq_len_kv // traits.BLOCK_N
            ):
                raise ValueError(
                    "block_table_stride is smaller than the maximum KV page count"
                )
            if BN64_SCALAR_SOFTMAX:
                if total_q is None:
                    raise ValueError(
                        "conventional_bn64 requires total_q (query rows, q.shape[0])"
                    )
                # Runtime split count; defaults to the compile-time S_cap (every split live).
                if kv_splits is None:
                    kv_splits = NUM_KV_SPLITS
                if not 1 <= kv_splits <= NUM_KV_SPLITS:
                    raise ValueError(
                        f"kv_splits={kv_splits} must lie in [1, {NUM_KV_SPLITS}] (S_cap)"
                    )
                if batch_size + 1 > traits.BATCH_CHUNKS * 64:
                    raise ValueError(
                        f"batch_size={batch_size} needs batch_chunks >= "
                        f"{-(-(batch_size + 1) // 64)}, built with {traits.BATCH_CHUNKS}"
                    )

        ws = workspace if SPLITK else O
        args = (
            Q,
            K,
            V,
            O,
            ws,
            O if cu_seqlens_q is None else cu_seqlens_q,
            O if cu_seqlens_kv is None else cu_seqlens_kv,
            O if q_descale is None else q_descale,
            O if k_descale is None else k_descale,
            O if v_descale is None else v_descale,
            O if lse is None else lse,
            batch_size,
            seq_len,
            seq_len_kv,
            stride_q_n,
            stride_kv_n,
            softmax_scale,
            lse_stride_h,
            fx.Stream(stream),
        )
        if traits.PAGED:
            paged_args = (block_table, block_table_stride)
            if BN64_SCALAR_SOFTMAX:
                paged_args += (total_q, kv_splits)
            args = args[:-1] + paged_args + (args[-1],)
        return args

    # Hints ride the launcher (public JitFunction attribute) instead of a
    # CompilationContext scope around each call.
    launch_flash_attn_dualwave_swp.compile_hints = dict(_dualwave_swp_compile_hints)

    def _launch(*args, **kwargs):
        return _run_compiled(launch_flash_attn_dualwave_swp, *_prepare(*args, **kwargs))

    def _compile(*args, **kwargs):
        return flyc.compile(launch_flash_attn_dualwave_swp, *_prepare(*args, **kwargs))

    _launch.compile = _compile
    # The @flyc.jit launcher _launch runs, for binding to the AOT cache.
    _launch.launcher = launch_flash_attn_dualwave_swp

    return _launch
