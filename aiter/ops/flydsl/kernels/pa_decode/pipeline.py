# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""PA decode prologue and single-/multi-query tile pipelines.

The pipeline owns instruction ordering. Operation helpers keep descriptors and
compile-time policy; loop-carried K/V, maxima, denominators and outputs remain
explicit SSA values. Every LDS publication/retirement barrier stays here.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import ReductionOp, T

from ..pa_decode_plan import CLUSTER_PARTITIONS
from ..tensor_shim import buf_base_i64
from ..utils import rcp_f32
from .op_epilog import PaDecodeEpilogue
from .op_gemm import Gfx1250Gemm, PaDecodeGemm
from .op_lds import (
    Gfx1250Memory,
    Gfx1250Mxfp4Loader,
    PaDecodeKVLoader,
    PaDecodeLds,
    PaDecodeQueryLoader,
    _gptr,
)
from .op_merge import Gfx1250PartitionMerge
from .op_softmax import PaDecodeSoftmax
from .traits import (
    KV_COMPUTE_BLOCK,
    LOG2E,
    MFMA_ACC_ELEMS,
    MFMA_MNK,
    MXFP4_KV_DTYPE,
    MXFP4_P_EXP_SHIFT,
    STREAM_K_DEPTH,
    STREAM_K_GROUPS,
    STREAM_V_DEPTH,
    WAVE,
)


def _store_quantized(ctx, mem, merge, final, state_stride=None, scale=None):
    """Write a single task's final rows with the FP8 output (gfx1250).

    With ``state_stride`` each wave holds a D slice of every 16-row M-tile;
    without, one tile per wave and all of D. ``scale`` is the packed V factor
    that ``final`` still carries.
    """
    t = ctx.traits
    if state_stride is None:
        layout = [
            (ctx.warp * 16, 0, [(d * 16, 2 + d) for d in range(t.head_dim // 16)])
        ]
    else:
        layout = [
            (
                m * 16,
                m * state_stride,
                [
                    (vh * 64 + ctx.warp * 16, m * state_stride + 2 + vh)
                    for vh in range(t.head_dim // 64)
                ],
            )
            for m in range(t.m_tiles)
        ]
    tiles = []
    for row, stats, chunks in layout:
        denom = final[stats + 1]
        inv = fx.Float32(rcp_f32((denom > 0.0).select(denom, fx.Float32(1.0))))
        norm = fx.Vector.from_elements(
            [fx.Float32(inv if scale is None else inv * scale)], dtype=fx.Float32
        ).broadcast_to(8)
        row = row + ctx.lane16
        tiles.append(
            (
                row,
                [(final[i] * norm).to(t.q_dtype) for _, i in chunks],
                [merge.output_offset(row, d + ctx.half * 8) for d, _ in chunks],
            )
        )
    ctx.quant.store_cta(
        mem,
        ctx.planned_seq,
        ctx.lane,
        fx.Int32(0) if state_stride is None else ctx.warp,
        1 if state_stride is None else t.NWARP,
        tiles,
        fx.recast_iter(t.q_dtype, ctx.output_ptr if t.merged_output else ctx.pout_ptr),
    )


class PaDecodePipeline:
    def __init__(self, ctx):
        self.ctx = ctx
        self.traits = ctx.traits
        self.lds = PaDecodeLds(ctx.traits, ctx.shared_storage, ctx.lds_buf)
        self.gemm = PaDecodeGemm(ctx.traits)
        self.query = PaDecodeQueryLoader(ctx, self.lds, self.gemm)
        self.kv = PaDecodeKVLoader(ctx, self.lds)
        self.softmax = PaDecodeSoftmax(ctx, self.lds, self.kv, self.gemm)
        self.epilogue = PaDecodeEpilogue(ctx, self.lds)

    @flyc.jit
    def run(self):
        """Initialize resources in load order, then compute and store one CTA."""
        if const_expr(self.traits.BF16_MTP_FUSED):
            self.run_bf16_fused()
        else:
            self.run_generic()

    @flyc.jit
    def run_bf16_fused(self):
        """Q, then tile-0 K and V, then tile-1 page ids: in-order vmcnt waits
        for an earlier group never drain a later one."""
        self.ctx.init_thread_mapping()
        self.epilogue.init_outputs()
        self.kv.init_loaders()
        # V is consumed once and last (PV): stream it, keep K's lines cacheable.
        self.kv._v_load_vector = self.bf16_nt_loader(self.ctx.value_cache_ptr)
        self.query.init_loaders()
        self.ctx.init_query_mapping()
        q_units = self.bf16_q_prefetch()
        self.ctx.init_context_length()
        self.kv.init_page_table()
        self.ctx.init_partition_bounds()
        self.lds.allocate()
        # The kernel runs a task only when part_start < part_end.
        pages0 = self.tile_pages(self.ctx.part_start)
        k_pf0 = self.kv.load_k_from_pages(
            fx.Vector.from_elements([pages0[0]], dtype=fx.Int32)
        )
        v_pf0 = []
        for vh in range_constexpr(self.traits.VHE_CHUNKS):
            v_pf0.extend(
                self.kv.load_v(fx.Vector.from_elements([pages0[1]], dtype=fx.Int32), vh)
            )
        pages1 = self.tile_pages(self.ctx.part_start + 1)
        self.ctx.init_scales(None, None)
        self.bf16_stage_q(q_units)
        gpu.barrier()
        self.softmax.init_mask()
        self.ctx.init_causal_offsets()
        o_zero = fx.full(self.traits.OP_ELEMS, 0.0, fx.Float32)
        init_state = [k_pf0, pages1]
        for _m in range_constexpr(self.traits.M_TILES):
            init_state.extend(
                [o_zero] * self.traits.VHE_CHUNKS + [self.ctx.NEG_INF, self.ctx.ZERO_F]
            )
        init_state.append(fx.Vector.from_elements(v_pf0, dtype=fx.Int64))
        # The task's last tile is peeled: it carries the V tail mask and
        # issues no next-tile loads, so the loop body has no branches.
        for loop_i, ostate in range(
            self.ctx.part_start, self.ctx.part_end - 1, 1, init=init_state
        ):
            next_state = self.bf16_fused_tile(ostate, fx.Int32(loop_i), False)
            results = yield next_state
        o_final = self.bf16_fused_tile(results, self.ctx.part_end - 1, True)
        self.epilogue.store(o_final)

    def bf16_nt_loader(self, tensor_ptr):
        """Nontemporal 16-byte loads at BF16 element ``elem_idx``."""
        base = buf_base_i64(tensor_ptr)
        ptr_ty = fx.PointerType.get(
            fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=16
        )

        def _load(elem_idx):
            ptr = fx.Pointer(fx.inttoptr(ptr_ty, base + fx.Int64(elem_idx) * 2))
            return fx.generic_load(ptr, dtype=fx.Int32, count=4, nontemporal=True)

        return _load

    def tile_pages(self, tt):
        """[page of this warp's K chunk, page of this rgroup's V run] of tile tt.

        Past the context the table load is pinned to page 0, which a tile
        never consumes.
        """
        base_page = tt * (KV_COMPUTE_BLOCK // self.traits.block_size)
        k_page = self.kv.load_pages(
            base_page
            + (self.ctx.warp * self.traits.TOK_PER_WARP) // self.traits.block_size
        )
        v_page = self.kv.load_pages(
            base_page
            + (self.ctx.rgroup * self.traits.TOK_PER_WARP) // self.traits.block_size
        )
        return fx.Vector.from_elements([k_page, v_page], dtype=fx.Int32)

    def bf16_q_prefetch(self):
        # Full M-tiles load Q ahead of the K/V bursts; a padded tile loads late.
        q_units = []
        for m in range_constexpr(self.traits.M_TILES):
            if const_expr((m + 1) * MFMA_MNK <= self.traits.CTA_ROWS):
                flat_idx = m * MFMA_MNK + self.ctx.qh_local
                qi = flat_idx // self.traits.query_group_size
                gs_head = flat_idx - qi * self.traits.query_group_size
                q_units.append(self.query.load_row(qi, gs_head))
            else:
                q_units.append(None)
        return q_units

    @flyc.jit
    def bf16_stage_q(self, q_units):
        """Stage Q rows at Q_ROW_BYTES, zero-filling rows past CTA_ROWS."""
        t = self.traits
        for m in range_constexpr(t.M_TILES):
            flat_idx = m * MFMA_MNK + self.ctx.qh_local
            row_off = flat_idx * t.Q_ROW_BYTES + self.ctx.lane16 * (
                t.QCHUNK * t.QP_ELEM_BYTES
            )
            if const_expr((m + 1) * MFMA_MNK <= t.CTA_ROWS):
                for u in range_constexpr(t.N_QLOADS):
                    self.lds.store(
                        row_off + u * t.QLOAD_UNIT * 2, fx.BFloat16, q_units[m][u]
                    )
            elif flat_idx < t.CTA_ROWS:
                qi = flat_idx // t.query_group_size
                gs_head = flat_idx - qi * t.query_group_size
                units = self.query.load_row(qi, gs_head)
                for u in range_constexpr(t.N_QLOADS):
                    self.lds.store(
                        row_off + u * t.QLOAD_UNIT * 2, fx.BFloat16, units[u]
                    )
            else:
                for u in range_constexpr(t.N_QLOADS):
                    self.lds.store(
                        row_off + u * t.QLOAD_UNIT * 2,
                        fx.BFloat16,
                        fx.full(t.QLOAD_UNIT, 0.0, fx.BFloat16),
                    )

    def bf16_q_ops(self, m):
        """One M-tile's QK B operands in PaDecodeKVLoader.load_k_chunk's order."""
        t = self.traits
        ops = []
        for qkhe in range_constexpr(t.QKHE_LOOP):
            he_idx = qkhe * t.RGROUP_QUARTERS + self.ctx.rgroup
            # Volatile: a reread must not merge with (and extend the live
            # range of) an earlier chunk group's Q operands.
            chunk = fx.generic_load(
                self.lds.pointer(
                    (m * MFMA_MNK + self.ctx.lane16) * t.Q_ROW_BYTES
                    + he_idx * t.QK_CHUNK_ELEMS * t.QP_ELEM_BYTES,
                    fx.Int64,
                ),
                dtype=fx.Int64,
                count=4,
                volatile=True,
            )
            for qkr in range_constexpr(4):
                ops.append(chunk[qkr])
        return ops

    def bf16_pv(self, ostate, m, v_cur, corr, last, v_masks, tile_valid, v_next):
        """O_m = O_m * corr + P_m V; with ``v_next`` (a list), each retired V
        chunk is refilled with the next tile's V right after its last MFMA."""
        t = self.traits
        l_new = ostate[t.l_slot(m)] * corr + self.softmax.fused_row_sum(m)
        p_ops = self.lds.load(
            self.softmax.p_offset(m)
            + self.ctx.lane16 * t.SP_ROW_BYTES
            + self.ctx.rgroup * t.TOK_PER_WARP * t.QP_ELEM_BYTES,
            fx.Int64,
            t.NVOPS,
        )
        corr_b = fx.full(t.OP_ELEMS, corr, fx.Float32)
        o_acc = []
        for vh in range_constexpr(t.VHE_CHUNKS):
            if const_expr(last and m == 0):
                v_cur[vh] = self.kv.mask_v_chunk(v_cur[vh], v_masks, tile_valid)
            o_acc.append(
                self.gemm.pv_bf16_k32(
                    v_cur[vh], p_ops, ostate[t.o_slot(m, vh)] * corr_b
                )
            )
            if const_expr(v_next is not None):
                v_next[0].extend(self.kv.load_v(v_next[1], vh))
        return o_acc, l_new

    @flyc.jit
    def bf16_fused_tile(self, ostate, tt, last):
        """QK -> max barrier -> P of the first half of the M-tiles -> barrier ->
        their PV overlapping the second half's P -> barrier -> its PV.

        ``last`` peels the task's final tile: it masks V rows past the context
        and issues no next-tile loads. Other tiles issue next K as scores die
        and next V while the final M-tile's PV retires the current V.
        """
        t = self.traits
        k_cur = ostate[t.K_SLOT]
        pages_next = ostate[t.V_SLOT]
        v_carried = ostate[t.V_DATA_SLOT]
        v_cur = [
            [v_carried[vh * t.NVOPS + i] for i in range_constexpr(t.NVOPS)]
            for vh in range_constexpr(t.VHE_CHUNKS)
        ]
        tile_valid = self.ctx.context_len - tt * KV_COMPUTE_BLOCK

        # K chunk groups outer: each K chunk dies after its last M-tile.
        frags = [[None] * t.NCHUNK for _m in range_constexpr(t.M_TILES)]
        for g in range_constexpr(t.NCHUNK // t.QK_AGROUP):
            for m in range_constexpr(t.M_TILES):
                q_ops = self.bf16_q_ops(m)
                for j in range_constexpr(t.QK_AGROUP):
                    a = g * t.QK_AGROUP + j
                    frags[m][a] = self.gemm.qk_bf16_k32(k_cur, q_ops, a)
        masked_saved = self.softmax.fused_scores(frags, tile_valid)
        for m in range_constexpr(t.M_TILES):
            self.softmax.fused_stage_max(masked_saved[m], m)
        gpu.barrier()

        half = t.M_TILES // 2
        m_new = [None] * t.M_TILES
        corr = [None] * t.M_TILES
        for m in range_constexpr(half):
            m_new[m], corr[m] = self.softmax.pack_fused_bf16(
                masked_saved[m], m, ostate[t.m_slot(m)]
            )
        k_flat = []
        k_page = fx.Int32(pages_next[0])
        if const_expr(not last):
            # The first half's scores are dead: start next K.
            for a in range_constexpr(t.NCHUNK // 2):
                k_flat.extend(self.kv.load_k_chunk(k_page, a))
        gpu.barrier()

        v_masks = self.kv.tail_masks(tile_valid) if const_expr(last) else None
        o_res = [None] * t.M_TILES
        l_res = [None] * t.M_TILES
        # Published PV MFMAs overlap the second half's exp/pack VALU.
        for i in range_constexpr(t.M_TILES - half):
            if const_expr(i < half):
                o_res[i], l_res[i] = self.bf16_pv(
                    ostate, i, v_cur, corr[i], last, v_masks, tile_valid, None
                )
            m_new[half + i], corr[half + i] = self.softmax.pack_fused_bf16(
                masked_saved[half + i], half + i, ostate[t.m_slot(half + i)]
            )
        next_pages = pages_next
        if const_expr(not last):
            for a in range_constexpr(t.NCHUNK // 2, t.NCHUNK):
                k_flat.extend(self.kv.load_k_chunk(k_page, a))
        gpu.barrier()

        v_next = []
        for m in range_constexpr(half, t.M_TILES):
            refill = None
            if const_expr(not last and m == t.M_TILES - 1):
                # Ahead of V on vmcnt: next K's wait never drains V.
                next_pages = self.tile_pages(tt + 2)
                refill = (
                    v_next,
                    fx.Vector.from_elements([pages_next[1]], dtype=fx.Int32),
                )
            o_res[m], l_res[m] = self.bf16_pv(
                ostate, m, v_cur, corr[m], last, v_masks, tile_valid, refill
            )

        next_state = [
            (
                k_cur
                if const_expr(last)
                else fx.Vector.from_elements(k_flat, dtype=fx.Int64)
            ),
            next_pages,
        ]
        for m in range_constexpr(t.M_TILES):
            next_state.extend([*o_res[m], m_new[m], l_res[m]])
        if const_expr(last):
            next_state.append(v_carried)
        else:
            next_state.append(fx.Vector.from_elements(v_next, dtype=fx.Int64))
        return next_state

    @flyc.jit
    def run_generic(self):
        """Initialize resources in load order, then compute and store one CTA."""
        self.ctx.init_thread_mapping()
        self.epilogue.init_outputs()
        self.kv.init_loaders()
        self.query.init_loaders()
        self.ctx.init_query_mapping()
        # Fused MTP starts every Q load before the first K/page/scale prefetch.
        q_units_prefetched = self.query.prefetch()
        self.ctx.init_context_length()
        self.kv.init_page_table()
        self.ctx.init_partition_bounds()
        self.lds.allocate(self.ctx.group)
        self.kv.init_scale_loaders()
        page1_next = fx.Int32(0) if const_expr(self.traits.block_size == 1) else None
        if const_expr(self.traits.block_size == 1):
            page1_first = self.kv.load_page1_ids(self.ctx.part_start)
            if const_expr(not self.traits.single_tile_plan):
                page1_next = self.kv.load_page1_ids(self.ctx.part_start + 1)
            self.kv.store_page1_ids(page1_first)
        elif const_expr(self.traits.stage_page_capacity):
            self.kv.stage_page_ids()
            gpu.barrier()
        pages1 = None
        if const_expr(self.traits.FP8_MTP4_PAGES_AHEAD):
            k_pf0, v_page_pf0, pages1, scale_stores = self.fp8_mtp4_prefetch()
            self.ctx.init_scales(self.kv.key_scale, self.kv.value_scale)
            self.query.stage(q_units_prefetched)
            self.kv.store_scales(scale_stores)
        elif const_expr(self.traits.FP8_SCALES_AFTER_Q):
            # Scale LDS stores wait on vmcnt behind K: issue them after Q
            # staging, so every Q row quantizes while K is in flight.
            k_pf0, scale_stores = self.kv.prefetch_first_scales_deferred()
            self.ctx.init_scales(self.kv.key_scale, self.kv.value_scale)
            self.query.stage(q_units_prefetched)
            self.kv.store_scales(scale_stores)
        else:
            k_pf0 = self.kv.prefetch_first()
            if const_expr(self.traits.kv_dtype == MXFP4_KV_DTYPE):
                v_page_pf0 = self.kv.mxfp4_prefetch("v")
            self.ctx.init_scales(self.kv.key_scale, self.kv.value_scale)
            self.query.stage(q_units_prefetched)
        if const_expr(self.traits.PAGE1_K_ROWS):
            fx.rocdl.sched_barrier(0)
            if self.ctx.part_start < self.ctx.part_end:
                k_dmas = self.traits.NHD_K_LOADS
                self.kv.first_k_dma((k_dmas // 2, k_dmas))
            # gpu.barrier() would also wait for the first tile's K DMA.
            self.lds.barrier_keep_dma()
        else:
            gpu.barrier()
        if const_expr(
            self.traits.kv_dtype != MXFP4_KV_DTYPE
            and not self.traits.FP8_MTP4_PAGES_AHEAD
        ):
            v_page_pf0 = (
                page1_next
                if const_expr(self.traits.block_size == 1)
                else self.kv.read_v_pages()
            )
        if const_expr(self.traits.STREAM_KV):
            # Streamed tiles stage the next tile's page ids at the tile start;
            # every wave must have read the first tile's ids before that.
            gpu.barrier()
        q_ops_all = (
            None
            if const_expr(self.traits.FP8_MTP4_Q_LDS)
            else self.query.load_operands()
        )
        self.softmax.init_mask()
        self.ctx.init_causal_offsets()
        o_final = self.mainloop(k_pf0, v_page_pf0, q_ops_all, pages1)
        if const_expr(
            (self.traits.kv_dtype == MXFP4_KV_DTYPE) and self.traits.DUAL_GROUP
        ):
            # Lane-wise (O, max, sum) merge, then group 0's four-wave merge;
            # its barrier passes once group 1's waves have ended.
            o_final = self.merge_groups(o_final)
            if self.ctx.group == 0:
                self.epilogue.store_mxfp4(o_final)
        elif const_expr(self.traits.kv_dtype == MXFP4_KV_DTYPE):
            self.epilogue.store_mxfp4(o_final)
        elif const_expr(self.traits.DUAL_GROUP):
            o_final = self.merge_groups(o_final)
            if self.ctx.group == 0:
                self.epilogue.store(o_final)
        elif const_expr(not self.traits.STREAM_PARTIALS):
            self.epilogue.store(o_final)

    def publish_group_state(self, o_final, slot):
        """Write this lane's (O, m, l) at byte ``slot`` of the whole allocation."""
        t = self.traits
        for vh in range_constexpr(t.VHE_CHUNKS):
            fx.ptr_store(
                o_final[t.o_slot(0, vh)],
                self.lds.root_pointer(slot + vh * t.OP_ELEMS * 4, fx.Float32),
            )
        fx.ptr_store(
            fx.Vector.from_elements(
                [o_final[t.m_slot(0)], o_final[t.l_slot(0)]], dtype=fx.Float32
            ),
            self.lds.root_pointer(slot + t.VHE_CHUNKS * t.OP_ELEMS * 4, fx.Float32),
        )

    @flyc.jit
    def merge_groups(self, o_final):
        """Fold dual group 1's online-softmax state into group 0's.

        Lanes of both groups hold the same rows and head dims. After a barrier
        retires every tile's LDS use, group 1 publishes (O, m, l) per lane over
        the whole allocation; group 0 rescales both to the shared maximum.
        """
        t = self.traits
        n = t.VHE_CHUNKS * t.OP_ELEMS
        slot = self.ctx.tid * ((n + 2) * 4)
        gpu.barrier()
        if self.ctx.group == 1:
            self.publish_group_state(o_final, slot)
        gpu.barrier()
        ml = fx.ptr_load(
            self.lds.root_pointer(slot + n * 4, fx.Float32),
            result_type=fx.Vector.make_type(2, fx.Float32),
        )
        m0 = o_final[t.m_slot(0)]
        m1 = fx.Float32(ml[0])
        m = fx.maxnumf(m0, m1)
        safe = (m > self.ctx.NEG_INF).select(m, self.ctx.ZERO_F)
        a0 = fx.Float32(fx.exp2(m0 - safe, fastmath="fast"))
        a1 = fx.Float32(fx.exp2(m1 - safe, fastmath="fast"))
        merged = list(o_final)
        a0_b = fx.full(t.OP_ELEMS, a0, fx.Float32)
        a1_b = fx.full(t.OP_ELEMS, a1, fx.Float32)
        for vh in range_constexpr(t.VHE_CHUNKS):
            o1 = fx.ptr_load(
                self.lds.root_pointer(slot + vh * t.OP_ELEMS * 4, fx.Float32),
                result_type=fx.Vector.make_type(t.OP_ELEMS, fx.Float32),
            )
            merged[t.o_slot(0, vh)] = (
                o_final[t.o_slot(0, vh)] * a0_b + fx.Vector(o1) * a1_b
            )
        merged[t.m_slot(0)] = m
        merged[t.l_slot(0)] = o_final[t.l_slot(0)] * a0 + fx.Float32(ml[1]) * a1
        if const_expr(t.kv_dtype == MXFP4_KV_DTYPE):
            # The MXFP4 store merges its waves through LDS that overlaps the
            # merge slots: every lane reads its slot first.
            gpu.barrier()
        return merged

    def fp8_mtp4_prefetch(self):
        """First tile's scales and K, then the next tile's page ids.

        The scales lead on vmcnt, so their LDS stores (after Q staging) do
        not drain K. V issues after the barrier (V with K delays QK).
        """
        pages0 = self.tile_pages(self.ctx.part_start)
        k_page0 = fx.Vector.from_elements([pages0[0]], dtype=fx.Int32)
        scale_stores = self.kv.stage_scales(
            k_page0,
            self.kv.scale_buffer_offset(fx.Int32(self.ctx.part_start)),
            self.ctx.part_start,
            defer=True,
        )
        k_pf0 = self.kv.load_k_from_pages(k_page0)
        pages1 = self.tile_pages(self.ctx.part_start + 1)
        v_page0 = fx.Vector.from_elements([pages0[1]], dtype=fx.Int32)
        return k_pf0, v_page0, pages1, scale_stores

    @flyc.jit
    def mainloop(self, k_pf0, v_page_pf0, q_ops_all, pages_next=None):
        """Carry prefetch operands and online-softmax state between KV tiles.

        ``pages_next`` (FP8_MTP4_PAGES_AHEAD) replaces the carried V page ids
        with the next tile's K/V page ids.
        """
        o_zero = fx.full(self.traits.OP_ELEMS, 0.0, fx.Float32)
        init_state = [
            k_pf0,
            v_page_pf0 if const_expr(pages_next is None) else pages_next,
        ]
        for _m in range_constexpr(self.traits.M_TILES):
            init_state.extend(
                [o_zero] * self.traits.VHE_CHUNKS + [self.ctx.NEG_INF, self.ctx.ZERO_F]
            )
        # Reuse carried V registers only after the final query consumes a chunk.
        if const_expr(self.traits.MTP4_PREFETCH_V):
            v_pf0 = fx.full(self.traits.VHE_CHUNKS * self.traits.NVOPS, 0, fx.Int64)
            if self.ctx.part_start < self.ctx.part_end:
                v_flat0 = []
                for vh in range_constexpr(self.traits.VHE_CHUNKS):
                    v_flat0.extend(self.kv.load_v(v_page_pf0, vh))
                v_pf0 = fx.Vector.from_elements(v_flat0, dtype=fx.Int64)
            init_state.append(v_pf0)
        if const_expr(self.traits.NHD_V_BUFS == 2):  # noqa: SIM102
            if self.ctx.part_start < self.ctx.part_end:
                self.kv.nhd_v_dma(
                    self.ctx.part_start,
                    0,
                    (
                        (0, self.traits.NHD_DMAS // 2)
                        if const_expr(self.traits.PAGE1_V_SPLIT)
                        else None
                    ),
                )
        if const_expr(self.traits.PAGE1_K_ROWS):
            # These tiles carry the next tile's scores in place of its K.
            v_dmas = self.traits.NHD_DMAS
            init_state[self.traits.K_SLOT] = self.kv.read_first_k(
                lambda k_ops: self.gemm.qk_chunk(k_ops, q_ops_all),
                (
                    (
                        lambda: self.kv.nhd_v_dma(
                            self.ctx.part_start, 0, (v_dmas // 2, v_dmas)
                        )
                    )
                    if const_expr(
                        self.traits.PAGE1_V_SPLIT and not self.traits.single_tile_plan
                    )
                    else None
                ),
            )
        # The d256 pipe keeps its M-tiles on the single-tile schedule.
        multi_query = self.traits.M_TILES > 1 and not self.traits.D256_PIPE
        if const_expr(self.traits.single_tile_plan):
            # Single-tile plans eliminate loop/history but keep absolute tt for
            # addressing and masks; the outer guard excludes padded tasks.
            o_final = self.tile(
                init_state,
                fx.Int32(self.ctx.part_start),
                multi_query,
                q_ops_all,
                True,
                has_next=not self.traits.PAGE1_PEEL,
            )
        elif const_expr(self.traits.nhd_layout):
            # NHD DMA zero-fills the V tail, so it skips V byte masking, but a
            # multi-tile final partial tile still needs score masking. Page 1
            # peels the last tile (the outer guard ensures nonempty tasks) but
            # masks every tile, so its scores round as page 64's do.
            loop_end = self.ctx.part_end
            if const_expr(self.traits.PAGE1_PEEL):
                loop_end = self.ctx.part_end - 1
            for loop_i, ostate in range(
                self.ctx.part_start, loop_end, 1, init=init_state
            ):
                next_state = self.tile(
                    ostate, fx.Int32(loop_i), multi_query, q_ops_all, True
                )
                results = yield next_state
            o_final = results
            if const_expr(self.traits.PAGE1_PEEL):
                o_final = self.tile(
                    results, loop_end, multi_query, q_ops_all, True, has_next=False
                )
        elif const_expr(self.traits.DUAL_GROUP):
            # Group tiles part_start + 2j; only the peeled last one can hold
            # the task's tail or lie past it.
            for loop_j, ostate in range(0, self.ctx.dual_iters - 1, 1, init=init_state):
                next_state = self.tile(
                    ostate,
                    self.ctx.part_start + fx.Int32(loop_j) * 2,
                    multi_query,
                    q_ops_all,
                    False,
                )
                results = yield next_state
            o_final = self.tile(
                results,
                self.ctx.part_start + 2 * (self.ctx.dual_iters - 1),
                multi_query,
                q_ops_all,
                True,
            )
        else:
            # Only a sequence's last tile reads rows past its context, so the
            # loop leaves out the V tail mask and the task's last tile is
            # peeled to carry it. The outer guard ensures part_start < part_end.
            for loop_i, ostate in range(
                self.ctx.part_start, self.ctx.part_end - 1, 1, init=init_state
            ):
                next_state = self.tile(
                    ostate, fx.Int32(loop_i), multi_query, q_ops_all, False
                )
                results = yield next_state
            o_final = self.tile(
                results,
                self.ctx.part_end - 1,
                multi_query,
                q_ops_all,
                True,
                has_next=not (
                    self.traits.DECODE_LAST_V_AFTER_QK
                    or self.traits.FP8_LOOP_SCALES_LATE
                    or self.traits.FP8_MTP4_PAGES_AHEAD
                ),
            )
        return o_final

    @flyc.jit
    def tile(self, ostate, tt, multi_query, q_ops_all, mask_tail, has_next=True):
        """Run one KV tile; ``mask_tail`` emits the V mask for rows past the context.

        ``has_next=False`` marks the task's last tile: it emits no next-tile loads.
        """
        k_cur = ostate[
            self.traits.K_SLOT
        ]  # this tile's prefetched K, as one (NCHUNK*N_SUBCHUNKS,) i64 vector
        v_page_cur = ostate[
            self.traits.V_SLOT
        ]  # this tile's V pages, as one PAGES_PER_CHUNK-wide i32 vector;
        # page 1: the next tile's id this lane loaded
        tok0 = tt * KV_COMPUTE_BLOCK
        nhd_buf = (tt - self.ctx.part_start) & 1
        # Interleave MFMA with VALU/LDS or page16 V loads.
        if const_expr(
            (not self.traits.per_token_kv and multi_query) or self.traits.PAGE16_VPIPE
        ):
            fx.rocdl.iglp_opt(0)

        tt1 = tt + (2 if const_expr(self.traits.DUAL_GROUP) else 1)

        cur_kv_buf = self.kv.scale_buffer_offset(tt)

        # Exclude unwritten-tail scales from FP8 normalization using the
        # context bound, not a per-query causal bound, for shared MTP scales.
        tile_valid = self.ctx.context_len - tok0
        window_left = None
        if const_expr(self.traits.sliding_window > 0):
            # Clamp before subtracting MTP offsets to avoid int32 underflow;
            # negative left edges exclude no tile-relative token.
            window_left = tile_valid - self.traits.sliding_window
            window_left = (window_left > 0).select(window_left, 0)

        scale_bounds = None
        if const_expr(self.traits.per_token_kv):
            scale_bounds = self.softmax.scale_mask(tile_valid, window_left)

        # Next page ids go ahead of this tile's V (PAGE16_PAGES_FIRST). Past
        # the task they read masked ids, which only the guarded staging sees.
        pages_ahead = None
        if const_expr(self.traits.PAGE16_PAGES_FIRST and has_next):
            pages_ahead = self.kv.load_tile_pages(tt1)
        # The next tile's page ids lead this tile's V loads on the in-order
        # vmcnt chain, so waiting for them does not also wait for V.
        pages_early = None
        if const_expr(self.traits.PAGES_EARLY):
            pages_early = self.kv.warp_pages_raw(tt1)
            fx.rocdl.sched_barrier(0)
        # Independent V loads overlap QK/softmax and are shared across M-tiles.
        v_vh_shared = None
        if const_expr(self.traits.MTP4_PREFETCH_V):
            v_carried = ostate[self.traits.V_DATA_SLOT]
            v_vh_shared = [
                [
                    v_carried[vh * self.traits.NVOPS + i]
                    for i in range_constexpr(self.traits.NVOPS)
                ]
                for vh in range_constexpr(self.traits.VHE_CHUNKS)
            ]
        elif const_expr(
            (
                self.traits.M_TILES > 1
                and not self.traits.MTP4_FUSED
                and not self.traits.STREAM_KV
            )
            or (self.traits.prefetch_v and not self.traits.SCALES_BEFORE_CURRENT_V)
        ):
            if const_expr(self.traits.nhd_layout):
                if const_expr(self.traits.NHD_V_BUFS == 1):
                    self.kv.nhd_v_dma(tt, 0)
            else:
                v_vh_shared = [
                    self.kv.load_v(v_page_cur, vh)
                    for vh in range_constexpr(self.traits.VHE_CHUNKS)
                ]

        q_scale_vec = None
        if const_expr(self.traits.M_TILES > 1 and self.traits.kv_dtype != fx.BFloat16):
            q_scale_vec = self.lds.load(
                self.traits.sQscale_off
                + self.ctx.lane16 * (self.traits.M_TILES * self.traits.f32),
                fx.Float32,
                self.traits.M_TILES,
            )

        # All query tiles share one K/V tile; each path retains its publication barriers.
        if const_expr(multi_query and self.traits.STREAM_KV):
            return self.stream_multi_query_tile(
                ostate,
                k_cur,
                v_page_cur,
                tt1,
                tile_valid,
                window_left,
                cur_kv_buf,
                scale_bounds,
                q_scale_vec,
                q_ops_all,
                mask_tail,
            )
        if const_expr(multi_query):
            return self.multi_query_tile(
                ostate,
                k_cur,
                v_page_cur,
                tt1,
                tile_valid,
                window_left,
                cur_kv_buf,
                scale_bounds,
                v_vh_shared,
                q_scale_vec,
                q_ops_all,
                mask_tail,
                has_next,
                pages_early,
            )
        if const_expr(self.traits.kv_dtype == MXFP4_KV_DTYPE):
            # Masks tail scores/V by tile_valid at runtime, so it ignores mask_tail.
            return self.single_query_tile_mxfp4(
                ostate, k_cur, tt1, tile_valid, q_ops_all
            )
        return self.single_query_tile(
            ostate,
            k_cur,
            v_page_cur,
            tt1,
            tile_valid,
            window_left,
            cur_kv_buf,
            scale_bounds,
            v_vh_shared,
            q_ops_all,
            nhd_buf,
            q_scale_vec,
            mask_tail,
            has_next,
            pages_ahead,
            pages_early,
        )

    @flyc.jit
    def multi_query_tile(
        self,
        ostate,
        k_cur,
        v_page_cur,
        tt1,
        tile_valid,
        window_left,
        cur_kv_buf,
        scale_bounds,
        v_vh_shared,
        q_scale_vec,
        q_ops_all,
        mask_tail,
        has_next=True,
        pages_early=None,
    ):
        """Publish all query maxima together, then consume shared K/V per query."""
        next_state = [None, None]
        masked_chunks_saved = [None] * self.traits.M_TILES
        # FP8_MTP4_PAGES_AHEAD: v_page_cur holds the next tile's page ids.
        pages_ahead = self.traits.FP8_MTP4_PAGES_AHEAD

        # Reread V scales after Phase A to reduce peak register liveness.
        k_scale_shared = None
        if const_expr(self.traits.per_token_kv):
            v_scale_A = [
                self.kv.load_scale(self.traits.sVScale_off, a, cur_kv_buf)
                for a in range_constexpr(self.traits.NCHUNK)
            ]
            self.softmax.stage_v_scale_max(v_scale_A, scale_bounds)
            k_scale_shared = [
                self.kv.load_scale(self.traits.sKScale_off, a, cur_kv_buf)
                for a in range_constexpr(self.traits.NCHUNK)
            ]

        row_scales = [None] * self.traits.M_TILES
        lane_maxes = [None] * self.traits.M_TILES
        q_ops_tile = None
        if const_expr(self.traits.FP8_MTP4_Q_LDS):
            # One LDS round trip for every M-tile; each dies after its QK.
            q_ops_tile = [
                self.query.load_operands_m(m)
                for m in range_constexpr(self.traits.M_TILES)
            ]
        for m in range_constexpr(self.traits.M_TILES):
            if const_expr(self.traits.FP8_MTP4_Q_LDS):
                frag_Ss = self.gemm.qk(k_cur, q_ops_tile[m], 0)
            else:
                frag_Ss = self.gemm.qk(k_cur, q_ops_all, m)

            scale = (
                self.ctx.scale_qk
                if const_expr(self.traits.kv_dtype == fx.BFloat16)
                else self.ctx.scale_qk * fx.Float32(q_scale_vec[m])
            )
            masked_chunks = self.softmax.multi_scores(
                frag_Ss, scale, k_scale_shared, tile_valid, window_left, m
            )

            if const_expr(self.traits.FP8_MTP4_LEAN):
                # Unscaled row max. A zero-Q row has scale 0 and all-zero
                # scores: scale 1 keeps them, and -inf * 0 never occurs.
                lane_maxes[m] = self.softmax.lane_row_max(masked_chunks)
                row_scales[m] = (scale > self.ctx.ZERO_F).select(scale, fx.Float32(1.0))
            else:
                self.softmax.stage_row_max(
                    masked_chunks, self.softmax.lmax_offset(m), scale, True
                )

            masked_chunks_saved[m] = masked_chunks

        if const_expr(self.traits.FP8_MTP4_LEAN):
            self.softmax.stage_max4(lane_maxes)
        # Publish next pages/scales with the Phase A barrier.
        k_next = (
            fx.full(self.traits.NCHUNK * self.traits.N_SUBCHUNKS, 0, fx.Int64)
            if const_expr(self.traits.MTP4_FUSED)
            else k_cur
        )
        next_scale_stores = None
        pages_after = v_page_cur
        if const_expr(pages_ahead):
            if const_expr(has_next):
                # Page ids are in registers: the next scales issue without a
                # wait and land in LDS before the second barrier.
                next_scale_stores = self.kv.stage_scales(
                    fx.Vector.from_elements([v_page_cur[0]], dtype=fx.Int32),
                    self.kv.scale_buffer_offset(tt1),
                    tt1,
                    defer=True,
                )
                pages_after = self.tile_pages(tt1 + 1)
        elif const_expr(not self.traits.single_tile_plan) and tt1 < self.ctx.part_end:
            if const_expr(self.traits.MTP4_FUSED):
                # Defer K until P packing releases saved score registers.
                phys_vec1 = self.kv.fetch_v_pages(tt1)
                self.kv.stage_scales(phys_vec1, self.kv.scale_buffer_offset(tt1), tt1)
            elif const_expr(self.traits.PAGES_EARLY):
                phys_vec1 = self.kv.pin_warp_pages(pages_early)
                k_next = self.kv.load_k_from_pages(phys_vec1)
                self.kv.stage_v_pages(phys_vec1)
                if const_expr(self.traits.per_token_kv):
                    self.kv.stage_scales(
                        phys_vec1, self.kv.scale_buffer_offset(tt1), tt1
                    )
            else:
                k_next, phys_vec1 = self.kv.load_k(tt1)
                self.kv.fetch_v_pages(tt1)
                if const_expr(self.traits.per_token_kv):
                    self.kv.stage_scales(
                        phys_vec1, self.kv.scale_buffer_offset(tt1), tt1
                    )
        next_state[self.traits.K_SLOT] = k_next

        gpu.barrier()

        v_page_next = v_page_cur
        if const_expr(pages_ahead):
            v_page_next = fx.Vector.from_elements([v_page_cur[1]], dtype=fx.Int32)
            next_state[self.traits.V_SLOT] = pages_after
        else:
            if const_expr(not self.traits.single_tile_plan) and tt1 < self.ctx.part_end:
                v_page_next = self.kv.read_v_pages()
            next_state[self.traits.V_SLOT] = v_page_next

        # Large M-tile groups reread scale chunks to bound VGPR liveness.
        v_scale_shared = None
        if const_expr(self.traits.per_token_kv and self.traits.M_TILES < 4):
            v_scale_shared = [
                self.kv.load_scale(self.traits.sVScale_off, a, cur_kv_buf)
                for a in range_constexpr(self.traits.NCHUNK)
            ]

        if const_expr(self.traits.MTP4_FUSED):
            if const_expr(not self.traits.MTP4_PREFETCH_V and not self.traits.trans_v):
                # Hide plain V's strided loads behind P packing.
                v_vh_shared = [
                    self.kv.load_v(v_page_cur, vh)
                    for vh in range_constexpr(self.traits.VHE_CHUNKS)
                ]
            # V-scale normalization is shared by all query rows.
            v_max_scaled, norm_factor_b = self.softmax.v_scale_normalization()
            if const_expr(self.traits.FP8_MTP4_LEAN):
                m_new_saved = self.softmax.pack_fused_lean(
                    masked_chunks_saved, ostate, cur_kv_buf, norm_factor_b, row_scales
                )
            else:
                # Private P/Lsum slots share one barrier without overwrite races.
                m_new_saved = self.softmax.pack_fused(
                    masked_chunks_saved, ostate, cur_kv_buf, norm_factor_b
                )
            if const_expr(not self.traits.MTP4_PREFETCH_V and self.traits.trans_v):
                # Overlap current V with next K and the P barrier.
                v_vh_shared = [
                    self.kv.load_v(v_page_cur, vh)
                    for vh in range_constexpr(self.traits.VHE_CHUNKS)
                ]
            if const_expr(pages_ahead):
                if const_expr(has_next):
                    k_next = self.kv.load_k_from_pages(
                        fx.Vector.from_elements([v_page_cur[0]], dtype=fx.Int32)
                    )
                    # Behind next K on vmcnt; read after this barrier.
                    self.kv.store_scales(next_scale_stores)
            elif (
                const_expr(not self.traits.single_tile_plan) and tt1 < self.ctx.part_end
            ):
                # Saved scores are dead; next K can overlap the P barrier/PV.
                k_next = self.kv.load_k_from_pages(self.kv.read_k_pages())
            next_state[self.traits.K_SLOT] = k_next

            gpu.barrier()

            v_masks = self.kv.tail_masks(tile_valid) if const_expr(mask_tail) else None
            v_next_chunks = []
            for m in range_constexpr(self.traits.M_TILES):
                p_base = self.traits.sP_off + m * MFMA_MNK * self.traits.SP_ROW_BYTES
                lsum_base = (
                    self.traits.sLsum_off
                    + m * MFMA_MNK * self.traits.NWARP_PAD * self.traits.f32
                )
                o_acc = [
                    ostate[self.traits.o_slot(m, vh)]
                    for vh in range_constexpr(self.traits.VHE_CHUNKS)
                ]
                m_prev = ostate[self.traits.m_slot(m)]
                l_prev = ostate[self.traits.l_slot(m)]
                m_new = m_new_saved[m]
                safe_max = (m_new > self.ctx.NEG_INF).select(m_new, self.ctx.ZERO_F)
                corr_reg = (
                    self.ctx.ZERO_F
                    if const_expr(self.traits.single_tile_plan)
                    else fx.Float32(fx.exp2(m_prev - safe_max, fastmath="fast"))
                )
                gsum = self.lds.load_wave(lsum_base, self.ctx.lane16).reduce(
                    ReductionOp.ADD
                )
                l_new = (
                    gsum
                    if const_expr(self.traits.single_tile_plan)
                    else l_prev * corr_reg + gsum
                )
                p_ops = self.lds.load(
                    p_base
                    + self.ctx.lane16 * self.traits.SP_ROW_BYTES
                    + self.ctx.rgroup * 64 * self.traits.QP_ELEM_BYTES,
                    fx.Int64,
                    self.traits.NVOPS,
                )
                corr_b = fx.full(self.traits.OP_ELEMS, fx.Float32(corr_reg), fx.Float32)
                for vh in range_constexpr(self.traits.VHE_CHUNKS):
                    if const_expr(mask_tail and m == 0):
                        v_vh_shared[vh] = self.kv.mask_v_chunk(
                            v_vh_shared[vh], v_masks, tile_valid
                        )
                    v_vh = v_vh_shared[vh]
                    op = self.gemm.pv(v_vh, p_ops) * fx.full(
                        self.traits.OP_ELEMS, v_max_scaled, fx.Float32
                    )
                    o_acc[vh] = (
                        op
                        if const_expr(self.traits.single_tile_plan)
                        else o_acc[vh] * corr_b + op
                    )
                    if const_expr(
                        self.traits.MTP4_PREFETCH_V
                        and m == self.traits.M_TILES - 1
                        and not self.traits.single_tile_plan
                    ):
                        # Reuse the dead V chunk while the final PV finishes.
                        v_next_chunk = fx.full(self.traits.NVOPS, 0, fx.Int64)
                        if const_expr(pages_ahead):
                            if const_expr(has_next):
                                v_next_chunk = fx.Vector.from_elements(
                                    self.kv.load_v(v_page_next, vh), dtype=fx.Int64
                                )
                        elif (
                            const_expr(not self.traits.single_tile_plan)
                            and tt1 < self.ctx.part_end
                        ):
                            v_next_chunk = fx.Vector.from_elements(
                                self.kv.load_v(v_page_next, vh), dtype=fx.Int64
                            )
                        v_next_chunks.append(v_next_chunk)
                next_state.extend([*o_acc, m_new, l_new])
                if const_expr(m < self.traits.M_TILES - 1):
                    fx.rocdl.sched_barrier(0)
            if const_expr(self.traits.MTP4_PREFETCH_V):
                if const_expr(self.traits.single_tile_plan):
                    # Preserve the unused next-V slot in the loop state.
                    v_next = ostate[self.traits.V_DATA_SLOT]
                else:
                    v_next = fx.Vector.from_elements(
                        [
                            v_next_chunks[vh][i]
                            for vh in range_constexpr(self.traits.VHE_CHUNKS)
                            for i in range_constexpr(self.traits.NVOPS)
                        ],
                        dtype=fx.Int64,
                    )
        else:
            for m in range_constexpr(self.traits.M_TILES):
                p_base = (
                    self.traits.sP_off
                    + (m % self.traits.P_BUFFERS) * MFMA_MNK * self.traits.SP_ROW_BYTES
                )
                lsum_base = (
                    self.traits.sLsum_off
                    + (m % self.traits.P_BUFFERS)
                    * MFMA_MNK
                    * self.traits.NWARP_PAD
                    * self.traits.f32
                )
                o_acc = [
                    ostate[self.traits.o_slot(m, vh)]
                    for vh in range_constexpr(self.traits.VHE_CHUNKS)
                ]
                m_prev = ostate[
                    self.traits.m_slot(m)
                ]  # this thread's own running max, carried from last tile
                l_prev = ostate[
                    self.traits.l_slot(m)
                ]  # this thread's own running denom, carried from last tile

                masked_chunks = masked_chunks_saved[m]

                v_max_scaled = None
                norm_factor_b = None
                if const_expr(self.traits.per_token_kv):
                    v_max_scaled, norm_factor_b = self.softmax.v_scale_normalization()

                m_new, corr_reg = self.softmax.pack_multi(
                    masked_chunks,
                    m,
                    m_prev,
                    p_base,
                    lsum_base,
                    v_scale_shared,
                    cur_kv_buf,
                    norm_factor_b,
                )
                gpu.barrier()
                gsum = self.lds.load_wave(lsum_base, self.ctx.lane16).reduce(
                    ReductionOp.ADD
                )
                l_new = (
                    gsum
                    if const_expr(self.traits.single_tile_plan)
                    else l_prev * corr_reg + gsum
                )

                p_ops = self.lds.load(
                    p_base
                    + self.ctx.lane16 * self.traits.SP_ROW_BYTES
                    + self.ctx.rgroup * 64 * self.traits.QP_ELEM_BYTES,
                    fx.Int64,
                    self.traits.NVOPS,
                )

                corr_b = fx.full(self.traits.OP_ELEMS, fx.Float32(corr_reg), fx.Float32)
                if const_expr(mask_tail and m == 0):
                    v_masks = self.kv.tail_masks(tile_valid)
                for vh in range_constexpr(self.traits.VHE_CHUNKS):
                    if const_expr(mask_tail and m == 0):
                        v_vh_shared[vh] = self.kv.mask_v_chunk(
                            v_vh_shared[vh], v_masks, tile_valid
                        )
                    v_vh = v_vh_shared[vh]
                    op = self.gemm.pv(v_vh, p_ops)
                    if const_expr(self.traits.per_token_kv):
                        op = op * fx.full(
                            self.traits.OP_ELEMS, v_max_scaled, fx.Float32
                        )
                    o_acc[vh] = (
                        op
                        if const_expr(self.traits.single_tile_plan)
                        else o_acc[vh] * corr_b + op
                    )
                next_state.extend([*o_acc, m_new, l_new])
                # Single P/Lsum slots need a read-retirement barrier.
                # Alternating slots use the next write barrier; Phase A
                # protects loop boundaries. The fence bounds live registers.
                if const_expr(m < self.traits.M_TILES - 1):
                    if const_expr(self.traits.P_BUFFERS == 1):
                        gpu.barrier()
                    fx.rocdl.sched_barrier(0)
        if const_expr(self.traits.MTP4_PREFETCH_V):
            next_state.append(v_next)
        return next_state

    @flyc.jit
    def stream_multi_query_tile(
        self,
        ostate,
        k_cur,
        v_page_cur,
        tt1,
        tile_valid,
        window_left,
        cur_kv_buf,
        scale_bounds,
        q_scale_vec,
        q_ops_all,
        mask_tail,
    ):
        """STREAM_KV with several M-tiles: K and V stream once for all of them.

        Every M-tile packs P into a private slot behind one barrier, so each V
        head chunk is loaded once and feeds every M-tile's PV.
        """
        t = self.traits
        next_state = [None, None]
        k_scale_shared = None
        if const_expr(t.per_token_kv):
            v_scale_A = [
                self.kv.load_scale(t.sVScale_off, a, cur_kv_buf)
                for a in range_constexpr(t.NCHUNK)
            ]
            self.softmax.stage_v_scale_max(v_scale_A, scale_bounds)
            k_scale_shared = [
                self.kv.load_scale(t.sKScale_off, a, cur_kv_buf)
                for a in range_constexpr(t.NCHUNK)
            ]
        # k_cur holds this warp's page ids; fetch the next tile's first.
        k_next = k_cur
        if const_expr(not t.single_tile_plan) and tt1 < self.ctx.part_end:
            k_next = self.kv.fetch_v_pages(tt1)
            if const_expr(t.per_token_kv):
                self.kv.stage_scales(k_next, self.kv.scale_buffer_offset(tt1), tt1)
        next_state[t.K_SLOT] = k_next
        frag_all = self.stream_qk(k_cur, q_ops_all)
        masked_chunks_saved = [None] * t.M_TILES
        for m in range_constexpr(t.M_TILES):
            scale = (
                self.ctx.scale_qk
                if const_expr(t.kv_dtype == fx.BFloat16)
                else self.ctx.scale_qk * fx.Float32(q_scale_vec[m])
            )
            masked_chunks = self.softmax.multi_scores(
                frag_all[m], scale, k_scale_shared, tile_valid, window_left, m
            )
            self.softmax.stage_row_max(
                masked_chunks, self.softmax.lmax_offset(m), scale, True
            )
            masked_chunks_saved[m] = masked_chunks
        gpu.barrier()
        v_page_next = v_page_cur
        if const_expr(not t.single_tile_plan) and tt1 < self.ctx.part_end:
            v_page_next = self.kv.read_v_pages()
        next_state[t.V_SLOT] = v_page_next
        v_scale_shared = None
        v_max_scaled = None
        norm_factor_b = None
        if const_expr(t.per_token_kv):
            v_scale_shared = [
                self.kv.load_scale(t.sVScale_off, a, cur_kv_buf)
                for a in range_constexpr(t.NCHUNK)
            ]
            v_max_scaled, norm_factor_b = self.softmax.v_scale_normalization()
        m_new = []
        corr_reg = []
        for m in range_constexpr(t.M_TILES):
            m_new_m, corr_m = self.softmax.pack_multi(
                masked_chunks_saved[m],
                m,
                ostate[t.m_slot(m)],
                t.sP_off + m * MFMA_MNK * t.SP_ROW_BYTES,
                t.sLsum_off + m * MFMA_MNK * t.NWARP_PAD * t.f32,
                v_scale_shared,
                cur_kv_buf,
                norm_factor_b,
            )
            m_new.append(m_new_m)
            corr_reg.append(corr_m)
        gpu.barrier()
        o_acc = []
        l_new = []
        p_ops = []
        corr_b = []
        for m in range_constexpr(t.M_TILES):
            o_acc.append(
                [ostate[t.o_slot(m, vh)] for vh in range_constexpr(t.VHE_CHUNKS)]
            )
            gsum = self.lds.load_wave(
                t.sLsum_off + m * MFMA_MNK * t.NWARP_PAD * t.f32, self.ctx.lane16
            ).reduce(ReductionOp.ADD)
            l_new.append(
                gsum
                if const_expr(t.single_tile_plan)
                else ostate[t.l_slot(m)] * corr_reg[m] + gsum
            )
            p_ops.append(
                self.lds.load(
                    t.sP_off
                    + m * MFMA_MNK * t.SP_ROW_BYTES
                    + self.ctx.lane16 * t.SP_ROW_BYTES
                    + self.ctx.rgroup * 64 * t.QP_ELEM_BYTES,
                    fx.Int64,
                    t.NVOPS,
                )
            )
            corr_b.append(fx.full(t.OP_ELEMS, fx.Float32(corr_reg[m]), fx.Float32))
        v_masks = self.kv.tail_masks(tile_valid) if const_expr(mask_tail) else None
        depth = STREAM_V_DEPTH
        v_bufs = {}
        for vh in range_constexpr(min(depth, t.VHE_CHUNKS)):
            v_bufs[vh] = self.kv.load_v(v_page_cur, vh)
        for vh in range_constexpr(t.VHE_CHUNKS):
            if const_expr(vh + depth < t.VHE_CHUNKS):
                v_bufs[vh + depth] = self.kv.load_v(v_page_cur, vh + depth)
            v_vh = v_bufs.pop(vh)
            if const_expr(mask_tail):
                v_vh = self.kv.mask_v_chunk(v_vh, v_masks, tile_valid)
            for m in range_constexpr(t.M_TILES):
                op = self.gemm.pv(v_vh, p_ops[m])
                if const_expr(t.per_token_kv):
                    op = op * fx.full(t.OP_ELEMS, v_max_scaled, fx.Float32)
                o_acc[m][vh] = (
                    op
                    if const_expr(t.single_tile_plan)
                    else o_acc[m][vh] * corr_b[m] + op
                )
            fx.rocdl.sched_barrier(0)
        for m in range_constexpr(t.M_TILES):
            next_state.extend([*o_acc[m], m_new[m], l_new[m]])
        return next_state

    @flyc.jit
    def single_query_tile(
        self,
        ostate,
        k_cur,
        v_page_cur,
        tt1,
        tile_valid,
        window_left,
        cur_kv_buf,
        scale_bounds,
        v_vh_shared,
        q_ops_all,
        nhd_buf,
        q_scale_vec,
        mask_tail,
        has_next=True,
        pages_ahead=None,
        pages_early=None,
    ):
        """Overlap QK, page/scale prefetch and PV for up to two padded query tiles.

        Every M-tile reuses one K tile and one V gather, owns private P and Lsum
        slots, and keeps its own accumulator chain. The tile's memory-op sequence
        is independent of M_TILES, so the vmcnt counts below hold for any M.
        """
        next_state = [None, None]
        o_acc = [
            [
                ostate[self.traits.o_slot(m, vh)]
                for vh in range_constexpr(self.traits.VHE_CHUNKS)
            ]
            for m in range_constexpr(self.traits.M_TILES)
        ]
        # Running max and denominator, carried from the last tile.
        m_prev = [
            ostate[self.traits.m_slot(m)] for m in range_constexpr(self.traits.M_TILES)
        ]
        l_prev = [
            ostate[self.traits.l_slot(m)] for m in range_constexpr(self.traits.M_TILES)
        ]
        k_next = k_cur
        if const_expr(self.traits.PAGE1_K_ROWS):
            # ``k_cur`` holds scores; the next tile's rows are raw K.
            k_next = fx.full(self.traits.NCHUNK * self.traits.N_SUBCHUNKS, 0, fx.Int64)
        if const_expr(self.traits.STREAM_KV):
            # k_cur holds this warp's page ids; fetch the next tile's first so
            # the page-table wait does not drain the K stream.
            if const_expr(not self.traits.single_tile_plan) and tt1 < self.ctx.part_end:
                k_next = self.kv.fetch_v_pages(tt1)
                if const_expr(self.traits.per_token_kv):
                    self.kv.stage_scales(k_next, self.kv.scale_buffer_offset(tt1), tt1)
            frag_Ss = self.stream_qk(k_cur, q_ops_all)
        elif const_expr(self.traits.PAGE1_K_ROWS):
            frag_Ss = [
                self.gemm.carried_scores(k_cur, m)
                for m in range_constexpr(self.traits.M_TILES)
            ]
        else:
            frag_Ss = [
                self.gemm.qk(k_cur, q_ops_all, m)
                for m in range_constexpr(self.traits.M_TILES)
            ]
        if const_expr(self.traits.nhd_layout and self.traits.NHD_V_BUFS == 1):
            # Finish V before the next K load joins the vmcnt chain.
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            v_vh_shared = self.kv.nhd_v_gather(0)
        page1_next = v_page_cur
        page1_loop = (
            self.traits.block_size == 1
            and has_next
            and not self.traits.single_tile_plan
        )
        if const_expr(page1_loop):
            # This tile's id lookups are done, and QK's wait for K retired the
            # next tile's ids: stage them. The scheduler would hoist the store
            # above QK, where its wait holds the first MFMA until all of K has
            # landed. (Whole-row plans ran this QK at the end of the previous one.)
            fx.rocdl.sched_barrier(0)
            self.kv.store_page1_ids(v_page_cur)
        v_after_qk = self.traits.DECODE_LAST_V_AFTER_QK and not has_next
        # Page-1 loop tiles always have a next tile, so its branch folds away
        # and no longer bounds the scheduler: fence where it stood.
        page1_fence = self.traits.PAGE1_PEEL and has_next
        k_split = self.traits.PAGE1_K_SPLIT and has_next
        half_k = self.traits.NHD_K_LOADS // 2
        k_head = fx.full(2 * half_k, 0, fx.Int64)
        if const_expr(page1_fence):
            fx.rocdl.sched_barrier(0)
        if const_expr(v_after_qk):
            # No next K to load: issue V behind QK so its latency overlaps
            # the softmax barriers.
            v_vh_shared = [
                self.kv.load_v(v_page_cur, vh)
                for vh in range_constexpr(self.traits.VHE_CHUNKS)
            ]
        late_scales = self.traits.FP8_LOOP_SCALES_LATE and has_next
        scale_stores = None
        if const_expr(late_scales):
            # Loop tiles always have a next tile.
            k_next, next_pages = self.kv.load_k(tt1)
            self.kv.fetch_v_pages(tt1)
            scale_stores = self.kv.stage_scales(
                next_pages, self.kv.scale_buffer_offset(tt1), tt1, defer=True
            )
        if const_expr(
            has_next
            and not late_scales
            and not self.traits.single_tile_plan
            and not self.traits.STREAM_KV
        ) and (tt1 < self.ctx.part_end):
            if const_expr(page1_loop):
                # The ids of the tile after next, ahead of K so that waiting for
                # K covers them. Loaded outside this branch they would be the
                # newest load where K is skipped, and any later use of their
                # register would wait for vmcnt(0), which drains K.
                page1_next = self.kv.load_page1_ids(tt1 + 1)
            if const_expr(self.traits.PAGES_EARLY):
                phys_vec1 = self.kv.pin_warp_pages(pages_early)
                self.kv.stage_v_pages(phys_vec1)
                if const_expr(self.traits.per_token_kv):
                    self.kv.stage_scales(
                        phys_vec1, self.kv.scale_buffer_offset(tt1), tt1
                    )
                if const_expr(not self.traits.PAGE16_VPIPE):
                    k_next = self.kv.load_k_from_pages(phys_vec1)
            elif const_expr(k_split):
                if const_expr(self.traits.per_token_kv):
                    # Ahead of K on vmcnt, as below.
                    self.kv.stage_scales(None, self.kv.scale_buffer_offset(tt1), tt1)
                k_head = self.kv.load_k_whole_rows((0, half_k))
            elif const_expr(self.traits.REUSE_KV_PAGES):
                # Stage scales before K so scale waits cannot drain K;
                # page16 defers K until the P barrier.
                phys_vec1 = self.kv.fetch_v_pages(tt1)
                if const_expr(self.traits.per_token_kv):
                    self.kv.stage_scales(
                        phys_vec1, self.kv.scale_buffer_offset(tt1), tt1
                    )
                if const_expr(not self.traits.PAGE16_VPIPE):
                    k_next = self.kv.load_k_from_pages(phys_vec1)
            elif const_expr(pages_ahead is not None):
                self.kv.stage_v_pages(pages_ahead)
                if const_expr(self.traits.PAGE16_EARLY_K):
                    k_next = self.kv.load_k_from_pages(pages_ahead)
            else:
                k_next, phys_vec1 = self.kv.load_k(tt1)
                self.kv.fetch_v_pages(tt1)
                if const_expr(self.traits.per_token_kv):
                    self.kv.stage_scales(
                        phys_vec1, self.kv.scale_buffer_offset(tt1), tt1
                    )
        if const_expr(page1_fence):
            fx.rocdl.sched_barrier(0)
        if const_expr(self.traits.SCALES_BEFORE_CURRENT_V):
            # Issue V after scale staging so scale waits do not drain V.
            v_vh_shared = [
                self.kv.load_v(v_page_cur, vh)
                for vh in range_constexpr(self.traits.VHE_CHUNKS)
            ]
        scales = []
        masked_chunks = []
        v_scale_vecs = None
        # Single-query head-256 decode without a window: only the task's
        # peeled last tile can hold tokens past the context, so interior tiles
        # skip the score mask. (On the page-16 V pipe the masks are free.)
        score_mask = mask_tail or not (
            self.traits.D256_PIPE
            and self.traits.query_length == 1
            and self.traits.sliding_window == 0
        )
        for m in range_constexpr(self.traits.M_TILES):
            if const_expr(self.traits.kv_dtype == fx.BFloat16):
                scale = self.ctx.scale_qk
            elif const_expr(self.traits.M_TILES > 1):
                scale = self.ctx.scale_qk * fx.Float32(q_scale_vec[m])
            else:
                scale = self.ctx.scale_qk * self.lds.load_scalar(
                    self.traits.sQscale_off, self.ctx.lane16
                )
            scales.append(scale)
            chunks, v_scale_vecs = self.softmax.single_scores(
                frag_Ss[m],
                scale,
                tile_valid,
                window_left,
                cur_kv_buf,
                scale_bounds,
                m,
                score_mask,
            )
            masked_chunks.append(chunks)
        if const_expr(self.traits.NHD_V_BUFS == 2):
            self.lds.barrier_keep_dma()
            # Every wave has finished PV(t-1), so its buffer is free.
            if const_expr(has_next):
                self.kv.nhd_v_dma(tt1, nhd_buf ^ 1)
            elif const_expr(self.traits.PAGE1_V_SPLIT and self.traits.single_tile_plan):
                self.kv.nhd_v_dma(
                    tt1 - 1,
                    nhd_buf,
                    (self.traits.NHD_DMAS // 2, self.traits.NHD_DMAS),
                )
        else:
            gpu.barrier()
        v_page_next = v_page_cur
        if const_expr(late_scales):
            v_page_next = self.kv.read_v_pages()
        if const_expr(
            has_next
            and not late_scales
            and not self.traits.single_tile_plan
            and self.traits.block_size != 1
        ) and (tt1 < self.ctx.part_end):
            v_page_next = self.kv.read_v_pages()
        next_state[self.traits.V_SLOT] = (
            page1_next if const_expr(self.traits.block_size == 1) else v_page_next
        )
        v_max_scaled = None
        norm_factor_b = None
        if const_expr(self.traits.per_token_kv):
            v_max_scaled, norm_factor_b = self.softmax.v_scale_normalization()
        m_new = []
        corr_reg = []
        for m in range_constexpr(self.traits.M_TILES):
            m_new_m, corr_m = self.softmax.pack_single(
                masked_chunks[m],
                m_prev[m],
                scales[m],
                v_scale_vecs,
                cur_kv_buf,
                norm_factor_b,
                m,
                score_mask,
            )
            m_new.append(m_new_m)
            corr_reg.append(corr_m)
        if const_expr(self.traits.NHD_V_BUFS == 2):
            # vmcnt retires in issue order. This tile's DMA is followed by the
            # next tile's page-1 id and K loads (none on the last tile) and DMA;
            # any other later load only makes the wait stricter. A split K has
            # half its loads out by now. The half that followed this tile's DMA is
            # not counted: the first tile's K has none.
            fx.rocdl.sched_barrier(0)
            if const_expr(not has_next):
                # Only this tile's DMA is in flight.
                fx.rocdl.s_waitcnt(vmcnt=0)
            elif const_expr(not self.traits.single_tile_plan) and (
                tt1 < self.ctx.part_end
            ):
                next_loads = self.traits.NHD_K_LOADS + (1 if page1_loop else 0)
                if const_expr(k_split):
                    next_loads -= half_k
                fx.rocdl.s_waitcnt(vmcnt=next_loads + self.traits.NHD_DMAS)
            else:
                fx.rocdl.s_waitcnt(vmcnt=self.traits.NHD_DMAS)
            self.lds.barrier_keep_dma()
        else:
            gpu.barrier()
        if const_expr(  # noqa: SIM102
            self.traits.PAGE16_VPIPE and not self.traits.PAGE16_EARLY_K
        ):
            # Next K can now overlap P reads/PV.
            if const_expr(has_next and not self.traits.single_tile_plan) and (
                tt1 < self.ctx.part_end
            ):
                k_next = self.kv.load_k_from_pages(self.kv.read_k_pages())
        if const_expr(k_split):
            # The next tile's ids stay staged until its own QK is done.
            fx.rocdl.sched_barrier(0)
            k_tail = self.kv.load_k_whole_rows((half_k, self.traits.NHD_K_LOADS))
            fx.rocdl.sched_barrier(0)
            k_next = fx.Vector.from_elements(
                [k_head[i] for i in range_constexpr(2 * half_k)]
                + [k_tail[i] for i in range_constexpr(2 * half_k)],
                dtype=fx.Int64,
            )
        next_state[self.traits.K_SLOT] = k_next
        l_new = []
        p_ops = []
        corr_b = []
        for m in range_constexpr(self.traits.M_TILES):
            gsum = self.lds.load_wave(
                self.softmax.lsum_offset(m), self.ctx.lane16
            ).reduce(ReductionOp.ADD)
            l_new.append(
                gsum
                if const_expr(self.traits.single_tile_plan)
                else l_prev[m] * corr_reg[m] + gsum
            )
            p_ops.append(
                self.lds.load(
                    self.softmax.p_offset(m)
                    + self.ctx.lane16 * self.traits.SP_ROW_BYTES
                    + self.ctx.rgroup * 64 * self.traits.QP_ELEM_BYTES,
                    fx.Int64,
                    self.traits.NVOPS,
                )
            )
            corr_b.append(
                fx.full(self.traits.OP_ELEMS, fx.Float32(corr_reg[m]), fx.Float32)
            )
        stream_out = self.traits.STREAM_PARTIALS and not has_next
        if const_expr(self.traits.NHD_V_BUFS == 2):
            # Issue the sums and P reads ahead of the V transposes so PV waits
            # only for its own chunk.
            fx.rocdl.sched_barrier(0)
            if const_expr(not stream_out):
                v_vh_shared = self.kv.nhd_v_gather(nhd_buf)
        if const_expr(stream_out):
            self.stream_partials(
                nhd_buf, p_ops, v_max_scaled, o_acc, corr_b, m_new, l_new
            )
        elif const_expr(self.traits.STREAM_KV):
            v_masks = self.kv.tail_masks(tile_valid) if const_expr(mask_tail) else None
            # STREAM_V_DEPTH head chunks in flight; one fence per chunk keeps
            # the scheduler from hoisting every V load.
            depth = STREAM_V_DEPTH
            v_bufs = {}
            for vh in range_constexpr(min(depth, self.traits.VHE_CHUNKS)):
                v_bufs[vh] = self.kv.load_v(v_page_cur, vh)
            for vh in range_constexpr(self.traits.VHE_CHUNKS):
                if const_expr(vh + depth < self.traits.VHE_CHUNKS):
                    v_bufs[vh + depth] = self.kv.load_v(v_page_cur, vh + depth)
                v_vh = v_bufs.pop(vh)
                if const_expr(mask_tail):
                    v_vh = self.kv.mask_v_chunk(v_vh, v_masks, tile_valid)
                op = self.gemm.pv(v_vh, p_ops[0])
                if const_expr(self.traits.per_token_kv):
                    op = op * fx.full(self.traits.OP_ELEMS, v_max_scaled, fx.Float32)
                o_acc[0][vh] = (
                    op
                    if const_expr(self.traits.single_tile_plan)
                    else o_acc[0][vh] * corr_b[0] + op
                )
                fx.rocdl.sched_barrier(0)
        else:
            if const_expr(self.traits.prefetch_v or v_after_qk):
                v_vh_batch = v_vh_shared
            else:
                v_vh_batch = [
                    self.kv.load_v(v_page_cur, vh)
                    for vh in range_constexpr(self.traits.VHE_CHUNKS)
                ]
            v_masks = self.kv.tail_masks(tile_valid) if const_expr(mask_tail) else None
            if const_expr(
                not mask_tail
                and self.traits.block_size >= 64
                and not self.traits.nhd_layout
            ):
                # Without the tail-mask branch, the scheduler sinks page64/128 V
                # loads next to their PV MFMAs and exposes their latency.
                fx.rocdl.sched_barrier(0)
            # vh outer, m inner: each M-tile is a separate accumulator chain on the
            # same V operand.
            for vh in range_constexpr(self.traits.VHE_CHUNKS):
                v_vh = v_vh_batch[vh]
                if const_expr(mask_tail):
                    v_vh = self.kv.mask_v_chunk(v_vh, v_masks, tile_valid)
                for m in range_constexpr(self.traits.M_TILES):
                    op = self.gemm.pv(v_vh, p_ops[m])
                    if const_expr(self.traits.per_token_kv):
                        op = op * fx.full(
                            self.traits.OP_ELEMS, v_max_scaled, fx.Float32
                        )
                    o_acc[m][vh] = (
                        op
                        if const_expr(self.traits.single_tile_plan)
                        else o_acc[m][vh] * corr_b[m] + op
                    )
        if const_expr(self.traits.PAGE1_K_ROWS and has_next):
            # Behind PV, so waiting for K holds up nothing of this tile.
            fx.rocdl.sched_barrier(0)
            next_state[self.traits.K_SLOT] = self.kv.transpose_k(
                k_next, lambda k_ops: self.gemm.qk_chunk(k_ops, q_ops_all)
            )
        if const_expr(late_scales):
            # The next tile reads only its own wave's scale slots.
            self.kv.store_scales(scale_stores)
        for m in range_constexpr(self.traits.M_TILES):
            next_state.extend([*o_acc[m], m_new[m], l_new[m]])
        return next_state

    def stream_partials(
        self, nhd_buf, p_ops, v_max_scaled, o_acc, corr_b, m_new, l_new
    ):
        """PV of a page-1 task's last tile, which stores the task's partials.

        Behind all of PV the stores wait for head chunks that finished long before,
        and the tasks of an even grid send them in one burst. So each pair of chunks
        reads its V, runs PV and is stored before the next pair's reads; the fences
        keep that order. Reading all of V first instead ran at 0.995x.
        """
        t = self.traits
        slot = self.epilogue.partial_slot_buffer()
        o_scales = [self.epilogue.output_scale(l_row) for l_row in l_new]
        for first in range_constexpr(0, t.VHE_CHUNKS, 2):
            pair = range(first, first + 2)
            v_ops = self.kv.nhd_v_gather(nhd_buf, pair)
            for m in range_constexpr(t.M_TILES):
                for vh, v_vh in zip(pair, v_ops, strict=True):
                    op = self.gemm.pv(v_vh, p_ops[m])
                    if const_expr(t.per_token_kv):
                        op = op * fx.full(t.OP_ELEMS, v_max_scaled, fx.Float32)
                    o_acc[m][vh] = (
                        op
                        if const_expr(t.single_tile_plan)
                        else o_acc[m][vh] * corr_b[m] + op
                    )
                self.epilogue.store_lines(
                    slot, o_acc[m][first : first + 2], m, o_scales[m], first
                )
                fx.rocdl.sched_barrier(0)
        for m in range_constexpr(t.M_TILES):
            self.epilogue.store_row_state(m, m_new[m], l_new[m])

    def stream_qk(self, phys_vec, q_ops_all):
        """QK of every M-tile, K loaded in pieces of STREAM_K_GROUPS head groups
        with STREAM_K_DEPTH pieces in flight; returns [M-tile][chunk] scores."""
        t = self.traits
        packs_per_group = t.N_SUBCHUNKS // t.QKHE_LOOP
        piece = min(STREAM_K_GROUPS, t.QKHE_LOOP)
        pieces = [
            (a, lo, min(lo + piece, t.QKHE_LOOP))
            for a in range_constexpr(t.NCHUNK)
            for lo in range_constexpr(0, t.QKHE_LOOP, piece)
        ]
        loaded = {}

        def issue(i):
            a, lo, hi = pieces[i]
            phys = fx.Int32(phys_vec[(a * MFMA_MNK) // t.block_size])
            loaded[i] = self.kv.load_k_chunk(phys, a, lo, hi)

        accs = [
            [
                fx.full(MFMA_ACC_ELEMS, 0.0, fx.Float32)
                for _ in range_constexpr(t.NCHUNK)
            ]
            for _ in range_constexpr(t.M_TILES)
        ]
        for i in range_constexpr(min(STREAM_K_DEPTH, len(pieces))):
            issue(i)
        for i in range_constexpr(len(pieces)):
            if i + STREAM_K_DEPTH < len(pieces):
                issue(i + STREAM_K_DEPTH)
            a, lo, hi = pieces[i]
            k_ops = loaded.pop(i)
            for m in range_constexpr(t.M_TILES):
                accs[m][a] = self.gemm.mfma(
                    k_ops,
                    q_ops_all,
                    0,
                    m * t.N_SUBCHUNKS + lo * packs_per_group,
                    (hi - lo) * packs_per_group,
                    accs[m][a],
                )
            fx.rocdl.sched_barrier(0)
        return [[fx.Vector(acc) for acc in row] for row in accs]

    @flyc.jit
    def single_query_tile_mxfp4(
        self,
        ostate,
        k_cur,
        tt1,
        tile_valid,
        q_ops_all,
    ):
        """MXFP4 tile: one wave, its own 64 tokens, all 128 dims: QK, online softmax,
        PV with P in registers (no barrier). Next-tile K/V loads are issued early;
        the four waves merge once after the loop."""
        t = self.traits
        o_acc = [ostate[t.o_slot(0, vh)] for vh in range_constexpr(t.VHE_CHUNKS)]
        m_prev = ostate[t.m_slot(0)]
        l_prev = ostate[t.l_slot(0)]
        v_raw = ostate[t.V_SLOT]
        # Unconditional: a branch around the loads makes the compiler's vmcnt counts
        # assume they were skipped and drain them at issue. The last tile re-reads itself.
        base = self.kv.mxfp4_base(
            self.kv.mxfp4_pages(fx.min(tt1, self.ctx.part_end - 1))
        )
        k_scales = [
            self.kv.mxfp4_e8m0_byte(k_cur[a * 5]) for a in range_constexpr(t.NCHUNK)
        ]
        # q_scale = 2**e * mantissa: 2**e is Q's e8m0 MFMA scale, the mantissa is applied
        # after, so the accumulator holds the logit, not the e4m3-normalized (up to 448x) one.
        q_bits = self.lds.load(
            self.lds.row_offset(t.sQscale_off, self.ctx.lane16, 1, fx.Float32),
            fx.Int32,
            1,
        )[0]
        q_mantissa = fx.Vector.from_elements(
            [(q_bits & fx.Int32(0x7FFFFF)) | fx.Int32(0x3F800000)], dtype=fx.Int32
        ).bitcast(fx.Float32)[0]
        frag_Ss = self.gemm.qk_mxfp4(k_cur, k_scales, q_ops_all[0], q_bits >> 23)
        k_next = self.kv.mxfp4_load("k", base)
        # Widen V while the softmax runs.
        for a in range_constexpr(t.NCHUNK):
            self.kv.mxfp4_stage_v_bf16(v_raw, a, tile_valid)
        scale_b = fx.full(4, self.ctx.scale_qk * q_mantissa, fx.Float32)
        scores = [frag_Ss[a] * scale_b for a in range_constexpr(t.NCHUNK)]
        if (
            tile_valid < KV_COMPUTE_BLOCK
        ):  # only a sequence's last tile has masked tokens
            thr, _ = self.softmax.row_thresholds(tile_valid, None, 0)
            neg4 = fx.full(4, float("-inf"), fx.Float32)
            scores = [
                self.softmax.score_mask(a, thr, None).select(scores[a], neg4)
                for a in range_constexpr(t.NCHUNK)
            ]
        nnan = self.ctx.fm_nnan
        m_tile = scores[0].reduce(ReductionOp.MAX, fastmath=nnan)
        for a in range_constexpr(1, t.NCHUNK):
            m_tile = fx.maxnumf(
                m_tile, scores[a].reduce(ReductionOp.MAX, fastmath=nnan), fastmath=nnan
            )
        for sh in (16, 32):
            m_tile = fx.maxnumf(m_tile, m_tile.shuffle_xor(sh, WAVE), fastmath=nnan)
        m_new = fx.maxnumf(m_prev, m_tile, fastmath=nnan)
        # Relative to 0 while nothing is valid yet: no -inf - -inf.
        safe = fx.Float32((m_new > self.ctx.NEG_INF).select(m_new, self.ctx.ZERO_F))
        safe_b = fx.full(4, safe, fx.Float32)
        alpha = fx.Float32(fx.exp2(m_prev - safe, fastmath="fast"))
        probs = [
            fx.Vector(fx.exp2(scores[a] - safe_b, fastmath="fast"))
            for a in range_constexpr(t.NCHUNK)
        ]
        l_new = l_prev * alpha
        for a in range_constexpr(t.NCHUNK):
            l_new = l_new + probs[a].reduce(ReductionOp.ADD)  # this lane's tokens
        # S^T[token 4g+v][head] is already the PV B operand layout. P is scaled by
        # 2**-MXFP4_P_EXP_SHIFT (l_new is not); ``store_mxfp4`` restores it.
        p_shift = fx.full(4, 2.0**-MXFP4_P_EXP_SHIFT, fx.Float32)
        p_ops = [
            (probs[a] * p_shift).to(fx.BFloat16).bitcast(fx.Int64)[0]
            for a in range_constexpr(t.NCHUNK)
        ]
        # V loads follow K's by part of a tile so the bursts do not queue together.
        v_next = self.kv.mxfp4_load("v", base)
        alpha_b = fx.full(t.OP_ELEMS, alpha, fx.Float32)
        o_acc = [o_acc[vh] * alpha_b for vh in range_constexpr(t.VHE_CHUNKS)]
        for a in range_constexpr(t.NCHUNK):
            v_ops = self.kv.mxfp4_read_staged_v_bf16(a)
            for vh in range_constexpr(t.VHE_CHUNKS):
                o_acc[vh] = fx.Vector(
                    self.gemm.mfma([v_ops[vh]], [p_ops[a]], 0, 0, 1, o_acc[vh])
                )
        return [k_next, v_next, *o_acc, m_new, l_new]


class Gfx1250Bf16Pipeline:
    """Four waves share packed BF16 pages and retain Q/PV operands."""

    def __init__(self, ctx):
        self.ctx, self.t = ctx, ctx.traits
        self.mem = Gfx1250Memory(ctx)
        self.merge = Gfx1250PartitionMerge(ctx, self.mem)

    @flyc.jit
    def _stage(self, token_base, end, buffer, slot, preload=None):
        if token_base < end:
            self.mem.stage_bf16_page(token_base, buffer, slot, preload)

    @flyc.jit
    def run(self):
        ctx, t = self.ctx, self.t
        ctx.tid = fx.Int32(gpu.thread_id("x"))
        ctx.warp, ctx.lane = ctx.tid // t.WAVE, ctx.tid % t.WAVE
        ctx.lane16, ctx.half = ctx.lane % 16, ctx.lane // 16
        ctx.kv_h = fx.Int32(gpu.block_id("y")) // t.query_splits
        ctx.query_begin = (fx.Int32(gpu.block_id("y")) % t.query_splits) * (
            t.query_length // t.query_splits
        )
        self.mem.allocate()
        query = fx.recast_iter(t.q_dtype, ctx.query_ptr)
        q_operands = []
        initial = []
        for m in range_constexpr(t.m_tiles):
            row = m * 16 + ctx.lane16
            qbase = (
                fx.Int64(ctx.planned_seq) * t.query_length
                + ctx.query_begin
                + row // t.query_group_size
            ) * ctx.stride_q_row + (
                ctx.kv_h * t.query_group_size + row % t.query_group_size
            ) * ctx.stride_q_head
            operands = []
            for d in range_constexpr(t.head_dim // 32):
                values = []
                for j in range_constexpr(2):
                    fragment = fx.Vector.filled(8, 0.0, fx.BFloat16)
                    if row < t.rows:
                        fragment = fx.Vector(
                            fx.ptr_load(
                                fx.add_offset(
                                    query, qbase + d * 32 + ctx.half * 8 + j * 16
                                ),
                                result_type=fx.Vector.make_type(8, t.q_dtype),
                            )
                        ).to(fx.BFloat16)
                    values.extend([fragment[i] for i in range_constexpr(8)])
                operands.append(fx.Vector.from_elements(values, dtype=fx.BFloat16))
            q_operands.append(operands)
            initial.extend([fx.Float32(float("-inf")), fx.Float32(0.0)])
            initial.extend(
                [
                    fx.Vector.filled(8, 0.0, fx.Float32)
                    for _ in range_constexpr(t.head_dim // 64)
                ]
            )
        state_stride = 2 + t.head_dim // 64
        begin, end = (
            ctx.planned_start * KV_COMPUTE_BLOCK,
            ctx.planned_end * KV_COMPUTE_BLOCK,
        )
        # Keep the Q loads ahead of the first page's table lookup.
        fx.rocdl.sched_barrier(0)
        # Pages per softmax step; each keeps the one-page LDS layout.
        step = t.TOKENS
        pages = step // 128
        page_bytes = 128 * t.head_dim * 2
        for p in range_constexpr(pages):
            self._stage(begin + p * 128, end, fx.Int32(0), p, p)
        if const_expr(t.cluster_runs):
            # Preloaded page ids cover the first step only.
            ctx.stage_pages = None
        for token_i, state in range(begin, end, step, init=initial):
            token_base = fx.Int32(token_i)
            buffer = ((token_base - begin) // step) % 2
            tdm_ops.tensor_wait(0)
            gpu.barrier()
            kv_off = t.q_bytes + buffer * t.kv_stride
            for p in range_constexpr(pages):
                self._stage(token_base + step + p * 128, end, 1 - buffer, p)
            next_state = []
            for m in range_constexpr(t.m_tiles):
                row = m * 16 + ctx.lane16
                upper = ctx.planned_context
                if const_expr(t.causal_rows or t.sliding_window > 0):
                    # The row's causal bound; the window starts W keys before it.
                    causal_upper = (
                        upper
                        - t.query_length
                        + ctx.query_begin
                        + row // t.query_group_size
                        + 1
                    )
                    if const_expr(t.causal_rows):
                        upper = causal_upper
                    elif const_expr(t.sliding_window < t.query_length):
                        upper = causal_upper + fx.min(
                            upper - causal_upper, fx.Int32(t.sliding_window - 1)
                        )
                units = []
                for n in range_constexpr(step // 64):
                    scores = fx.Vector.filled(8, 0.0, fx.Float32)
                    # Wave w's tokens of the step lie in page w // (4 // pages).
                    wave_token = ctx.warp * (step // 4) + n * 16
                    for d in range_constexpr(t.head_dim // 32):
                        k = self.mem.bf16_k_operand(
                            kv_off + wave_token // 128 * page_bytes,
                            wave_token % 128,
                            d * 32,
                            ctx.lane16,
                            ctx.half,
                        )
                        scores = Gfx1250Gemm.mma(k, q_operands[m][d], scores, 32, True)
                    for r in range_constexpr(8):
                        token = token_base + wave_token + ctx.half * 8 + r
                        visible = (token < upper) & (row < t.rows)
                        if const_expr(t.sliding_window > 0):
                            visible = visible & (
                                token >= causal_upper - t.sliding_window
                            )
                        units.append(
                            visible.select(
                                scores[r] * fx.Float32(t.softmax_scale * LOG2E),
                                fx.Float32(float("-inf")),
                            )
                        )
                scores = fx.Vector.from_elements(units, dtype=fx.Float32)
                tile_max = scores.reduce(ReductionOp.MAX)
                tile_max = fx.maxnumf(tile_max, tile_max.shuffle_xor(16, t.WAVE))
                if ctx.half == 0:
                    self.mem.store(
                        t.stats_offset + (ctx.lane16 * 4 + ctx.warp) * 4,
                        tile_max,
                        fx.Float32,
                    )
                gpu.barrier()
                tile_max = self.mem.load(
                    t.stats_offset + ctx.lane16 * 16, fx.Float32, 4
                ).reduce(ReductionOp.MAX)
                old_max = state[m * state_stride]
                new_max = fx.maxnumf(old_max, tile_max)
                safe_max = (new_max > fx.Float32(float("-inf"))).select(
                    new_max, fx.Float32(0.0)
                )
                corr = fx.Float32(fx.exp2(old_max - safe_max, fastmath="afn"))
                probs = fx.Vector(
                    fx.exp2(
                        scores
                        - fx.Vector.from_elements(
                            [safe_max], dtype=fx.Float32
                        ).broadcast_to(step // 8),
                        fastmath="afn",
                    )
                )
                tile_sum = probs.reduce(ReductionOp.ADD)
                tile_sum = tile_sum + tile_sum.shuffle_xor(16, t.WAVE)
                if ctx.half == 0:
                    self.mem.store(
                        t.stats_offset + 256 + (ctx.lane16 * 4 + ctx.warp) * 4,
                        tile_sum,
                        fx.Float32,
                    )
                for n in range_constexpr(step // 64):
                    p = fx.Vector.from_elements(
                        [probs[n * 8 + r] for r in range_constexpr(8)], dtype=fx.Float32
                    ).to(fx.BFloat16)
                    self.mem.store(
                        t.p_offset
                        + ctx.lane16 * t.v_stride
                        + (ctx.warp * (step // 4) + n * 16 + ctx.half * 8) * 2,
                        p,
                        fx.BFloat16,
                    )
                gpu.barrier()
                denom = state[m * state_stride + 1] * corr + self.mem.load(
                    t.stats_offset + 256 + ctx.lane16 * 16, fx.Float32, 4
                ).reduce(ReductionOp.ADD)
                next_state.extend([new_max, denom])
                p_operands = [
                    self.mem.operand(
                        t.p_offset + d * 64, t.v_stride, 32, ctx.lane16, ctx.half
                    )
                    for d in range_constexpr(step // 32)
                ]
                for vh in range_constexpr(t.head_dim // 64):
                    # Rescale the running accumulator before PV's fused adds.
                    out = state[m * state_stride + 2 + vh] * fx.Vector.from_elements(
                        [corr],
                        dtype=fx.Float32,
                    ).broadcast_to(8)
                    for d in range_constexpr(step // 32):
                        v = self.mem.bf16_v_operand(
                            kv_off + t.k_bytes,
                            vh * 64 + ctx.warp * 16,
                            d * 32,
                            ctx.lane16,
                            ctx.half,
                        )
                        out = Gfx1250Gemm.mma(v, p_operands[d], out, 32, True)
                    next_state.append(out)
                # The next query tile writes P and its sum only after its max
                # barrier, which every wave reaches after these reads.
            final = yield next_state
        slot = fx.Int64(ctx.kv_h) * fx.Int64(ctx.capacity) + fx.Int64(ctx.task_slot)

        def store(direct):
            if const_expr(direct and t.quant_output):
                return _store_quantized(ctx, self.mem, self.merge, final, state_stride)
            # Direct stores write final rows; other tasks store packed partials.
            pout = fx.recast_iter(
                t.q_dtype,
                ctx.output_ptr if t.merged_output and direct else ctx.pout_ptr,
            )
            pmax = fx.recast_iter(fx.Float32, ctx.pmax_ptr)
            psum = fx.recast_iter(fx.Float32, ctx.psum_ptr)
            for m in range_constexpr(t.m_tiles):
                row = m * 16 + ctx.lane16
                output_row = ctx.query_begin * t.query_group_size + row
                partial_row = slot * (t.rows * t.query_splits) + output_row
                denom = final[m * state_stride + 1]
                inv = fx.Float32(rcp_f32((denom > 0.0).select(denom, fx.Float32(1.0))))
                if row < t.rows:
                    for vh in range_constexpr(t.head_dim // 64):
                        d = vh * 64 + ctx.warp * 16 + ctx.half * 8
                        value = (
                            final[m * state_stride + 2 + vh]
                            * fx.Vector.from_elements(
                                [inv],
                                dtype=fx.Float32,
                            ).broadcast_to(8)
                        ).to(t.q_dtype)
                        offset = (
                            self.merge.output_offset(output_row, d)
                            if direct
                            else partial_row * t.head_dim + d
                        )
                        if const_expr(t.merge_partitions and not direct):
                            self.merge.publish(fx.add_offset(pout, offset), value)
                        else:
                            fx.ptr_store(value, fx.add_offset(pout, offset))
                    if const_expr(not direct):  # noqa: SIM102
                        if ctx.warp == 0 and ctx.half == 0:
                            row_max = final[m * state_stride] * fx.Float32(1.0 / LOG2E)
                            if const_expr(t.merge_partitions):
                                self.merge.publish(
                                    fx.add_offset(pmax, partial_row), row_max
                                )
                                self.merge.publish(
                                    fx.add_offset(psum, partial_row), denom
                                )
                            else:
                                pmax[partial_row] = row_max
                                psum[partial_row] = denom

        if const_expr(t.merged_output):
            if ctx.task_count == 1:
                store(True)
            else:
                store(False)
                if const_expr(t.merge_partitions):
                    self.merge.arrive()
        else:
            store(t.direct_output)


class Gfx1250Bf16WavePipeline:
    """Wave pairs share two 16-row BF16 query tiles across 128-token pages.

    Each wave covers half of every page for both tiles, so one K or V operand
    feeds two WMMAs and a wave reads half the page from LDS. Half-wave h of QK
    token tile i holds tokens 16 i + 8 h + r, which is how PV's 32-token P
    operand splits its contraction, so P stays in registers. A pair merges its
    two online-softmax states once, after the last page.
    """

    def __init__(self, ctx):
        self.ctx, self.t = ctx, ctx.traits
        self.mem = Gfx1250Memory(ctx)
        self.merge = Gfx1250PartitionMerge(ctx, self.mem)
        # Bytes between eight-element chunks: K's eight dims span a page's
        # 128 tokens, V's eight tokens span the head. Both are 2048 at D128.
        self.k_chunk, self.v_chunk = 128 * 16, self.t.head_dim * 16

    @flyc.jit
    def _stage_next(self, token_base, begin, end, buffer):
        # The prologue stages the second page.
        if (token_base != begin) & (token_base + 128 < end):
            self.mem.stage_bf16_page(token_base + 128, 1 - buffer)

    @flyc.jit
    def _wait(self, token_base, begin, end):
        # The second page's K and V copies may stay in flight; a partial
        # page's extra V copies only lengthen this wait.
        if (token_base == begin) & (begin + 128 < end):
            tdm_ops.tensor_wait(2)
        else:
            tdm_ops.tensor_wait(0)

    def _operand(self, base, offset, chunk_bytes):
        # Half-wave h holds eight-element chunks h and h + 2 of a 32-wide
        # contraction slice. Packed K spaces chunks a 128-token page apart
        # (2048 bytes); transposed V spaces them a head row apart (16 D bytes).
        words = []
        for j in range_constexpr(2):
            pointer = fx.recast_iter(
                fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16),
                fx.add_offset(self.mem.base, base + offset + 2 * chunk_bytes * j),
            )
            fragment = fx.Vector(
                fx.ptr_load(pointer, result_type=fx.Vector.make_type(4, fx.Int32))
            )
            words.extend([fragment[w] for w in range_constexpr(4)])
        return fx.Vector.from_elements(words, dtype=fx.Int32).bitcast(fx.BFloat16)

    def _page(self, token_base, begin, end, state, q_operands, uppers, bases, masked):
        """Consume half a page; ``masked`` applies the causal and window bounds."""
        t = self.t
        # A positive scale commutes with the maximum and fuses into the
        # exponent; masked scores stay -inf.
        fused = t.softmax_scale > 0
        scale = fx.Float32(t.softmax_scale * LOG2E)
        buffer = ((token_base - begin) // 128) % 2
        self._wait(token_base, begin, end)
        gpu.barrier()
        self._stage_next(token_base, begin, end, buffer)
        # Selecting a precomputed base keeps every K/V load at a single base
        # register plus an immediate offset.
        kbase = (buffer == 0).select(bases[0][0], bases[0][1])
        vbase = (buffer == 0).select(bases[1][0], bases[1][1])
        tiles = [
            [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range_constexpr(4)]
            for _ in range_constexpr(2)
        ]
        for i in range_constexpr(4):
            for d in range_constexpr(t.head_dim // 32):
                k = self._operand(kbase, 4 * self.k_chunk * d + 256 * i, self.k_chunk)
                for m in range_constexpr(2):
                    tiles[m][i] = Gfx1250Gemm.mma(
                        k, q_operands[m][d], tiles[m][i], 32, True
                    )
        stride = 2 + t.head_dim // 16
        next_state, p_operands, outs = [], [], []
        for m in range_constexpr(2):
            limit = uppers[m] - token_base
            units = []
            for i in range_constexpr(4):
                for r in range_constexpr(8):
                    value = tiles[m][i][r]
                    if const_expr(not fused):
                        value = value * scale
                    if const_expr(masked):
                        # Rows never mix, and padded rows are never stored.
                        visible = fx.Int32(16 * i + r) < limit
                        if const_expr(t.sliding_window > 0):
                            visible = visible & (
                                fx.Int32(16 * i + r) >= limit - t.sliding_window
                            )
                        value = visible.select(value, fx.Float32(float("-inf")))
                    units.append(value)
            maxima = units
            while len(maxima) > 1:
                maxima = [
                    fx.maxnumf(maxima[k], maxima[k + 1])
                    for k in range_constexpr(0, len(maxima), 2)
                ]
            tile_max = fx.maxnumf(maxima[0], maxima[0].shuffle_xor(16, t.WAVE))
            if const_expr(fused):
                tile_max = tile_max * scale
            old_max = state[m * stride]
            new_max = fx.maxnumf(old_max, tile_max)
            safe_max = (new_max > fx.Float32(float("-inf"))).select(
                new_max, fx.Float32(0.0)
            )
            corr = fx.Float32(fx.exp2(old_max - safe_max, fastmath="afn"))
            scores = fx.Vector.from_elements(units, dtype=fx.Float32)
            if const_expr(fused):
                exponent = fx.fma(
                    scores,
                    fx.Vector.from_elements([scale], dtype=fx.Float32).broadcast_to(32),
                    fx.Vector.from_elements(
                        [-fx.Float32(safe_max)], dtype=fx.Float32
                    ).broadcast_to(32),
                )
            else:
                exponent = scores - fx.Vector.from_elements(
                    [fx.Float32(safe_max)], dtype=fx.Float32
                ).broadcast_to(32)
            probs = fx.Vector(fx.exp2(exponent, fastmath="afn"))
            pairs = [
                fx.Vector.from_elements([probs[k], probs[k + 1]], dtype=fx.Float32)
                for k in range_constexpr(0, 32, 2)
            ]
            while len(pairs) > 1:
                pairs = [
                    pairs[k] + pairs[k + 1] for k in range_constexpr(0, len(pairs), 2)
                ]
            tile_sum = pairs[0][0] + pairs[0][1]
            tile_sum = tile_sum + tile_sum.shuffle_xor(16, t.WAVE)
            p_operands.append(
                [
                    fx.Vector.from_elements(
                        [probs[16 * s + k] for k in range_constexpr(16)],
                        dtype=fx.Float32,
                    ).to(fx.BFloat16)
                    for s in range_constexpr(2)
                ]
            )
            next_state.append([new_max, state[m * stride + 1] * corr + tile_sum])
            # Rescale the running accumulator before PV's fused adds.
            factor = fx.Vector.from_elements([corr], dtype=fx.Float32).broadcast_to(8)
            outs.append(
                [
                    state[m * stride + 2 + d] * factor
                    for d in range_constexpr(t.head_dim // 16)
                ]
            )
        for d in range_constexpr(t.head_dim // 16):
            for s in range_constexpr(2):
                v = self._operand(
                    vbase,
                    t.k_bytes + 4 * self.v_chunk * s + 256 * d,
                    self.v_chunk,
                )
                for m in range_constexpr(2):
                    outs[m][d] = Gfx1250Gemm.mma(
                        v, p_operands[m][s], outs[m][d], 32, True
                    )
        return next_state[0] + outs[0] + next_state[1] + outs[1]

    @flyc.jit
    def run(self):
        ctx, t = self.ctx, self.t
        ctx.tid = fx.Int32(gpu.thread_id("x"))
        ctx.warp, ctx.lane = ctx.tid // t.WAVE, ctx.tid % t.WAVE
        ctx.lane16, ctx.half = ctx.lane % 16, ctx.lane // 16
        ctx.kv_h = fx.Int32(gpu.block_id("y")) // t.query_splits
        ctx.query_begin = (fx.Int32(gpu.block_id("y")) % t.query_splits) * (
            t.query_length // t.query_splits
        )
        self.mem.allocate()
        begin, end = (
            ctx.planned_start * KV_COMPUTE_BLOCK,
            ctx.planned_end * KV_COMPUTE_BLOCK,
        )
        # Wave 2 g + p takes tokens [64 p, 64 p + 64) of each page for tiles
        # 2 g and 2 g + 1. Its slot 0 holds tile 2 g + p, the one it stores.
        part = ctx.warp % 2
        query = fx.recast_iter(t.q_dtype, ctx.query_ptr)
        # Pages ending at or before the first query's bound mask nothing.
        unmasked_end = ctx.planned_context - t.query_length + ctx.query_begin + 1
        q_operands, uppers = [], []
        for m in range_constexpr(2):
            row = (ctx.warp - part + (part ^ m)) * 16 + ctx.lane16
            qbase = (
                fx.Int64(ctx.planned_seq) * t.query_length
                + ctx.query_begin
                + row // t.query_group_size
            ) * ctx.stride_q_row + (
                ctx.kv_h * t.query_group_size + row % t.query_group_size
            ) * ctx.stride_q_head
            operands = []
            for d in range_constexpr(t.head_dim // 32):
                values = []
                for j in range_constexpr(2):
                    fragment = fx.Vector.filled(8, 0.0, fx.BFloat16)
                    if row < t.rows:
                        fragment = fx.Vector(
                            fx.ptr_load(
                                fx.add_offset(
                                    query, qbase + d * 32 + ctx.half * 8 + j * 16
                                ),
                                result_type=fx.Vector.make_type(8, t.q_dtype),
                            )
                        ).to(fx.BFloat16)
                    values.extend([fragment[i] for i in range_constexpr(8)])
                operands.append(fx.Vector.from_elements(values, dtype=fx.BFloat16))
            q_operands.append(operands)
            # This lane's tokens are page offsets 64 part + 8 half + c for
            # constant c.
            uppers.append(
                unmasked_end + row // t.query_group_size - 8 * ctx.half - 64 * part
            )
        # Keep the Q loads ahead of the first page's table lookup.
        fx.rocdl.sched_barrier(0)
        self.mem.stage_bf16_page(begin, fx.Int32(0), preload=0)
        # After the query loads, which the first page's QK waits for too.
        if begin + 128 < end:
            self.mem.stage_bf16_page(begin + 128, fx.Int32(1), preload=1)
        if const_expr(t.cluster_runs):
            # Preloaded page ids cover the first two pages only.
            ctx.stage_pages = None
        pages = (end - begin) // 128
        split = (
            begin
            + fx.max(fx.min((unmasked_end - begin) // 128, pages), fx.Int32(0)) * 128
        )
        k_lanes = t.q_bytes + ctx.half * self.k_chunk + ctx.lane16 * 16
        v_lanes = t.q_bytes + ctx.half * self.v_chunk + ctx.lane16 * 16
        kbase = k_lanes + part * 64 * 16
        vbase = v_lanes + part * 8 * self.v_chunk
        bases = ((kbase, kbase + t.kv_stride), (vbase, vbase + t.kv_stride))
        initial = []
        for _ in range_constexpr(2):
            initial.extend([fx.Float32(float("-inf")), fx.Float32(0.0)])
            initial.extend(
                [
                    fx.Vector.filled(8, 0.0, fx.Float32)
                    for _ in range_constexpr(t.head_dim // 16)
                ]
            )
        head, head_state = begin, initial
        if const_expr(t.sliding_window > 0):
            # Pages starting before the last query's window edge are masked.
            window_begin = (
                ctx.planned_context
                - t.query_length
                + ctx.query_begin
                + t.query_length // t.query_splits
                - t.sliding_window
            )
            head = (
                begin
                + fx.max(
                    fx.min((window_begin - begin + 127) // 128, pages), fx.Int32(0)
                )
                * 128
            )
            split = fx.max(split, head)
            for token_i, state in range(begin, head, 128, init=initial):
                next_state = self._page(
                    fx.Int32(token_i),
                    begin,
                    end,
                    state,
                    q_operands,
                    uppers,
                    bases,
                    True,
                )
                head_state = yield next_state
        for token_i, state in range(head, split, 128, init=head_state):
            next_state = self._page(
                fx.Int32(token_i), begin, end, state, q_operands, uppers, bases, False
            )
            interior = yield next_state
        for token_i, state in range(split, end, 128, init=interior):
            next_state = self._page(
                fx.Int32(token_i), begin, end, state, q_operands, uppers, bases, True
            )
            final = yield next_state
        # Pass slot 1 to the partner through the buffer the last page left
        # unused; nothing reads or stages it any more.
        stride = 2 + t.head_dim // 16
        mine, sent = final[:stride], final[stride:]
        area = (1 - fx.max(pages - 1, fx.Int32(0)) % 2) * t.kv_stride
        slot_bytes = (t.head_dim // 16) * t.WAVE * 32 + t.WAVE * 8
        stats = (t.head_dim // 16) * t.WAVE * 32 + ctx.lane * 8
        outgoing = area + (ctx.warp ^ 1) * slot_bytes
        for d in range_constexpr(t.head_dim // 16):
            self.mem.store(
                outgoing + (d * t.WAVE + ctx.lane) * 32, sent[2 + d], fx.Float32
            )
        self.mem.store(
            outgoing + stats,
            fx.Vector.from_elements([sent[0], sent[1]], dtype=fx.Float32),
            fx.Float32,
        )
        gpu.barrier()
        incoming = area + ctx.warp * slot_bytes
        partner = self.mem.load(incoming + stats, fx.Float32, 2)
        new_max = fx.maxnumf(mine[0], fx.Float32(partner[0]))
        safe_max = (new_max > fx.Float32(float("-inf"))).select(
            new_max, fx.Float32(0.0)
        )
        own = fx.Float32(fx.exp2(mine[0] - safe_max, fastmath="afn"))
        other = fx.Float32(fx.exp2(fx.Float32(partner[0]) - safe_max, fastmath="afn"))
        final = [new_max, mine[1] * own + fx.Float32(partner[1]) * other]
        for d in range_constexpr(t.head_dim // 16):
            final.append(
                mine[2 + d]
                * fx.Vector.from_elements([own], dtype=fx.Float32).broadcast_to(8)
                + self.mem.load(incoming + (d * t.WAVE + ctx.lane) * 32, fx.Float32, 8)
                * fx.Vector.from_elements([other], dtype=fx.Float32).broadcast_to(8)
            )
        row = ctx.warp * 16 + ctx.lane16
        slot = fx.Int64(ctx.kv_h) * fx.Int64(ctx.capacity) + fx.Int64(ctx.task_slot)
        output_row = ctx.query_begin * t.query_group_size + row
        partial_row = slot * (t.rows * t.query_splits) + output_row
        denom = final[1]
        inv = fx.Float32(rcp_f32((denom > 0.0).select(denom, fx.Float32(1.0))))

        def store(direct):
            if const_expr(direct and t.quant_output):
                return _store_quantized(ctx, self.mem, self.merge, final)
            # Direct stores write final rows; other tasks store packed partials.
            pout = fx.recast_iter(
                t.q_dtype,
                ctx.output_ptr if t.merged_output and direct else ctx.pout_ptr,
            )
            pmax = fx.recast_iter(fx.Float32, ctx.pmax_ptr)
            psum = fx.recast_iter(fx.Float32, ctx.psum_ptr)
            if row < t.rows:
                for d in range_constexpr(t.head_dim // 16):
                    dim = d * 16 + ctx.half * 8
                    value = (
                        final[2 + d]
                        * fx.Vector.from_elements([inv], dtype=fx.Float32).broadcast_to(
                            8
                        )
                    ).to(t.q_dtype)
                    target = fx.add_offset(
                        pout,
                        (
                            self.merge.output_offset(output_row, dim)
                            if direct
                            else partial_row * t.head_dim + dim
                        ),
                    )
                    if const_expr(t.merge_partitions and not direct):
                        self.merge.publish(target, value)
                    else:
                        fx.ptr_store(value, target)
                if const_expr(not direct):  # noqa: SIM102
                    if ctx.half == 0:
                        row_max = final[0] * fx.Float32(1.0 / LOG2E)
                        if const_expr(t.merge_partitions):
                            self.merge.publish(
                                fx.add_offset(pmax, partial_row), row_max
                            )
                            self.merge.publish(fx.add_offset(psum, partial_row), denom)
                        else:
                            pmax[partial_row] = row_max
                            psum[partial_row] = denom

        if const_expr(t.merged_output):
            if ctx.task_count == 1:
                store(True)
            else:
                store(False)
                if const_expr(t.merge_partitions):
                    self.merge.arrive()
        else:
            store(t.direct_output)


class Gfx1250WavePipeline:
    """Four FP8 D128 query tiles over page128 caches, in wave pairs.

    Wave 2 g + p covers tokens [64 p, 64 p + 64) of every page for tiles 2 g
    and 2 g + 1: each K or V operand it reads from LDS feeds two WMMAs, so a
    page costs each wave half the LDS reads of a wave owning one tile. QK reads
    K rows in PV's K64 contraction order, P stays in registers, and P keeps the
    page's V normalization. The pair merges its two
    online-softmax states once, through the page buffer the last page left
    unused.
    """

    def __init__(self, ctx):
        self.ctx, self.t = ctx, ctx.traits
        # One K128 WMMA spans each query tile's QK contraction.
        assert self.t.head_dim == 128, "the FP8 wave pipeline requires D128"
        self.mem = Gfx1250Memory(ctx)
        self.merge = Gfx1250PartitionMerge(ctx, self.mem)

    @flyc.jit
    def _stage_next(self, token_base, end, buffer):
        if token_base + self.t.TOKENS < end:
            self.mem.stage_kv(token_base + self.t.TOKENS, 1 - buffer)

    def _page(self, token_base, begin, end, state, q_operands, scales, uppers, masked):
        ctx, t = self.ctx, self.t
        part = ctx.warp % 2
        fused = not masked and t.per_token_kv and t.softmax_scale >= 0
        buffer = ((token_base - begin) // t.TOKENS) % 2
        tdm_ops.tensor_wait(0)
        fx.rocdl.s_wait_asynccnt(0)
        gpu.barrier()
        kv_off = t.q_bytes + buffer * t.kv_stride
        self._stage_next(token_base, end, buffer)
        stride = 2 + t.head_dim // 16
        scale_base = kv_off + t.k_bytes + t.v_bytes
        if const_expr(t.per_token_kv):
            vscale = scale_base + t.TOKENS * 4
            vmax = fx.Float32(self.mem.load(vscale + ctx.lane * 4, fx.Float32)[0])
            for k in range_constexpr(1, t.TOKENS // t.WAVE):
                vmax = fx.maxnumf(
                    vmax,
                    fx.Float32(
                        self.mem.load(vscale + (ctx.lane + k * t.WAVE) * 4, fx.Float32)[
                            0
                        ]
                    ),
                )
            for shift in (16, 8, 4, 2, 1):
                vmax = fx.maxnumf(vmax, vmax.shuffle_xor(shift, t.WAVE))
            vfactor = vmax * fx.Float32(1.0 / t.FP8_MAX)
            # Empty planned tails carry no new mass. Keep the prior scale
            # so their zero V contribution preserves the output.
            vfactor = (vfactor > 0.0).select(vfactor, fx.Float32(state[-1]))
            # P normalization and output restoration share the floored factor.
            vfactor = fx.maxnumf(vfactor, fx.Float32(1e-20))
            vnorm = fx.Float32(rcp_f32(vfactor))
        else:
            value_scale = fx.recast_iter(fx.Float32, ctx.value_scale_ptr)
            vfactor = fx.Float32(value_scale[0]) * fx.Float32(1.0 / t.FP8_MAX)
            # A zero scalar V scale must produce zero without 0 * inf.
            vnorm = fx.Float32(
                rcp_f32((vfactor != 0.0).select(vfactor, fx.Float32(1.0)))
            )
        # This wave's 64 tokens: piece s of its 16-token chunks starts at
        # token 64 part + 16 half + 8 (s ^ half).
        piece = [16 * ctx.half + 8 * (s ^ ctx.half) for s in range_constexpr(2)]
        raw = [[None] * 4 for _ in range_constexpr(2)]
        for i in range_constexpr(4):
            first, s = 32 * (i // 2), i % 2
            # Rows 0-7 and 8-15 read opposite chunk halves: distinct LDS banks.
            row_half = ctx.lane16 // 8
            token = (
                part * 64 + first + 16 * row_half + 8 * (s ^ row_half) + ctx.lane16 % 8
            )
            words = []
            for j in range_constexpr(4):
                frag = self.mem.load(
                    kv_off + (ctx.half + 2 * j) * t.TOKENS * 16 + token * 16,
                    fx.Int32,
                    4,
                )
                words.extend([frag[k] for k in range_constexpr(4)])
            k_operand = fx.Vector.from_elements(words, dtype=fx.Int32)
            for m in range_constexpr(2):
                raw[m][i] = Gfx1250Gemm.mma(
                    k_operand,
                    q_operands[m],
                    fx.Vector.filled(8, 0.0, fx.Float32),
                    128,
                )
        token_scales = []
        for i in range_constexpr(4):
            first, s = 32 * (i // 2), i % 2
            if const_expr(t.per_token_kv):
                token_scales.append(
                    (
                        self.mem.load(
                            scale_base + (part * 64 + first + piece[s]) * 4,
                            fx.Float32,
                            8,
                        ),
                        self.mem.load(
                            scale_base + (t.TOKENS + part * 64 + first + piece[s]) * 4,
                            fx.Float32,
                            8,
                        ),
                    )
                )
        next_state, p_operands, outs = [], [], []
        tokens = 32
        lower = ctx.half == 0
        for m in range_constexpr(2):
            limit = [
                uppers[m] - token_base - 8 * (s ^ ctx.half) for s in range_constexpr(2)
            ]
            units = []
            for i in range_constexpr(4):
                first, s = 32 * (i // 2), i % 2
                for r in range_constexpr(8):
                    if const_expr(fused):
                        value = raw[m][i][r] * fx.Float32(token_scales[i][0][r])
                    else:
                        value = raw[m][i][r] * scales[m]
                        if const_expr(t.per_token_kv):
                            value = value * fx.Float32(token_scales[i][0][r])
                    if const_expr(masked):
                        value = (fx.Int32(first + r) < limit[s]).select(
                            value, fx.Float32(float("-inf"))
                        )
                    units.append(value)
            scores = fx.Vector.from_elements(units, dtype=fx.Float32)
            tile_max = scores.reduce(ReductionOp.MAX)
            tile_max = fx.maxnumf(tile_max, tile_max.shuffle_xor(16, t.WAVE))
            if const_expr(fused):
                tile_max = tile_max * scales[m]
            old_max = state[m * stride]
            new_max = fx.maxnumf(old_max, tile_max)
            safe_max = (new_max > fx.Float32(float("-inf"))).select(
                new_max, fx.Float32(0.0)
            )
            corr = fx.Float32(fx.exp2(old_max - safe_max, fastmath="afn"))
            if const_expr(fused):
                probs = fx.Vector(
                    fx.exp2(
                        fx.fma(
                            scores,
                            fx.Vector.from_elements(
                                [scales[m]], dtype=fx.Float32
                            ).broadcast_to(tokens),
                            fx.Vector.from_elements(
                                [
                                    fx.Float32(fx.log2(vnorm, fastmath="afn"))
                                    - fx.Float32(safe_max)
                                ],
                                dtype=fx.Float32,
                            ).broadcast_to(tokens),
                        ),
                        fastmath="afn",
                    )
                )
            else:
                probs = fx.Vector(
                    fx.exp2(
                        scores
                        - fx.Vector.from_elements(
                            [fx.Float32(safe_max)], dtype=fx.Float32
                        ).broadcast_to(tokens),
                        fastmath="afn",
                    )
                )
            pairs = [
                fx.Vector.from_elements([probs[k], probs[k + 1]], dtype=fx.Float32)
                for k in range_constexpr(0, tokens, 2)
            ]
            while len(pairs) > 1:
                pairs = [
                    pairs[k] + pairs[k + 1] for k in range_constexpr(0, len(pairs), 2)
                ]
            tile_sum = pairs[0][0] + pairs[0][1]
            tile_sum = tile_sum + tile_sum.shuffle_xor(16, t.WAVE)
            if const_expr(fused):
                tile_sum = tile_sum * vfactor
            pieces = []
            for i in range_constexpr(4):
                if const_expr(fused):
                    pvalues = [
                        probs[i * 8 + r] * fx.Float32(token_scales[i][1][r])
                        for r in range_constexpr(8)
                    ]
                elif const_expr(t.per_token_kv):
                    pvalues = [
                        probs[i * 8 + r] * fx.Float32(token_scales[i][1][r]) * vnorm
                        for r in range_constexpr(8)
                    ]
                else:
                    pvalues = [
                        probs[i * 8 + r] * fx.Float32(t.FP8_MAX)
                        for r in range_constexpr(8)
                    ]
                pieces.append(
                    self.mem.fp8(fx.Vector.from_elements(pvalues, dtype=fx.Float32))
                )
            # Half-wave 1 holds each chunk's upper piece in its even token tile.
            words = []
            for i in range_constexpr(0, 4, 2):
                for w in range_constexpr(2):
                    words.append(lower.select(pieces[i][w], pieces[i + 1][w]))
                for w in range_constexpr(2):
                    words.append(lower.select(pieces[i + 1][w], pieces[i][w]))
            p_operands.append(fx.Vector.from_elements(words, dtype=fx.Int32))
            next_state.append([new_max, state[m * stride + 1] * corr + tile_sum])
            # Outputs remain normalized by the previous V factor. Rescale
            # before WMMA to fuse its accumulation.
            factor = fx.Vector.from_elements(
                [corr * state[-1] * vnorm], dtype=fx.Float32
            ).broadcast_to(8)
            outs.append(
                [
                    state[m * stride + 2 + d] * factor
                    for d in range_constexpr(t.head_dim // 16)
                ]
            )
        for d in range_constexpr(t.head_dim // 16):
            v_operand = self.mem.packed_operand(
                kv_off + t.k_bytes + d * 16 * 16 + part * 4 * t.head_dim * 16,
                t.head_dim,
                64,
                ctx.lane16,
                ctx.half,
            )
            for m in range_constexpr(2):
                outs[m][d] = Gfx1250Gemm.mma(v_operand, p_operands[m], outs[m][d], 64)
        return next_state[0] + outs[0] + next_state[1] + outs[1] + [vfactor]

    @flyc.jit
    def run(self):
        ctx, t = self.ctx, self.t
        ctx.tid = fx.Int32(gpu.thread_id("x"))
        ctx.warp, ctx.lane = ctx.tid // t.WAVE, ctx.tid % t.WAVE
        ctx.lane16, ctx.half = ctx.lane % 16, ctx.lane // 16
        ctx.kv_h = fx.Int32(gpu.block_id("y")) // t.query_splits
        ctx.query_begin = (fx.Int32(gpu.block_id("y")) % t.query_splits) * (
            t.query_length // t.query_splits
        )
        self.mem.allocate()
        begin, end = (
            ctx.planned_start * KV_COMPUTE_BLOCK,
            ctx.planned_end * KV_COMPUTE_BLOCK,
        )
        # Q loads overlap the table lookup and the first page's DMA issue;
        # the LDS regions are disjoint.
        q_tiles = self.mem.load_query()
        self.mem.stage_kv(begin, fx.Int32(0))
        if const_expr(t.cluster_runs):
            # Preloaded page ids cover the first step only.
            ctx.stage_pages = None
        self.mem.store_query(q_tiles)
        gpu.barrier()
        # Wave 2 g + p holds tiles 2 g + p (slot 0, the one it stores) and
        # 2 g + (p ^ 1).
        part = ctx.warp % 2
        unmasked_end = ctx.planned_context - t.query_length + ctx.query_begin + 1
        q_operands, scales, uppers = [], [], []
        for m in range_constexpr(2):
            tile = ctx.warp - part + (part ^ m)
            row = tile * 16 + ctx.lane16
            q_operands.append(
                self.mem.operand(
                    tile * 16 * t.q_stride, t.q_stride, 128, ctx.lane16, ctx.half
                )
            )
            scale = fx.Float32(
                self.mem.load(row * t.q_stride + t.head_dim, fx.Float32)[0]
            ) * fx.Float32(t.softmax_scale * LOG2E)
            if const_expr(not t.per_token_kv):
                key_scale = fx.recast_iter(fx.Float32, ctx.key_scale_ptr)
                scale = scale * fx.Float32(key_scale[0])
            scales.append(scale)
            # This lane's tokens are page offsets 64 part + 16 half + c.
            uppers.append(
                unmasked_end + row // t.query_group_size - 16 * ctx.half - 64 * part
            )
        pages = (end - begin) // t.TOKENS
        split = (
            begin
            + fx.max(
                fx.min((unmasked_end - begin) // t.TOKENS, pages),
                fx.Int32(0),
            )
            * t.TOKENS
        )
        initial = []
        for _ in range_constexpr(2):
            initial.extend([fx.Float32(float("-inf")), fx.Float32(0.0)])
            initial.extend(
                [
                    fx.Vector.filled(8, 0.0, fx.Float32)
                    for _ in range_constexpr(t.head_dim // 16)
                ]
            )
        initial.append(fx.Float32(1.0))
        for token_i, state in range(begin, split, t.TOKENS, init=initial):
            next_state = self._page(
                fx.Int32(token_i), begin, end, state, q_operands, scales, uppers, False
            )
            interior = yield next_state
        for token_i, state in range(split, end, t.TOKENS, init=interior):
            next_state = self._page(
                fx.Int32(token_i), begin, end, state, q_operands, scales, uppers, True
            )
            final = yield next_state
        # Pass slot 1 to the partner through the buffer the last page left
        # unused; nothing reads or stages it any more.
        stride = 2 + t.head_dim // 16
        vfactor = final[-1]
        mine, sent = final[:stride], final[stride : 2 * stride]
        area = t.q_bytes + (1 - fx.max(pages - 1, fx.Int32(0)) % 2) * t.kv_stride
        slot_bytes = (t.head_dim // 16) * t.WAVE * 32 + t.WAVE * 8
        stats = (t.head_dim // 16) * t.WAVE * 32 + ctx.lane * 8
        outgoing = area + (ctx.warp ^ 1) * slot_bytes
        for d in range_constexpr(t.head_dim // 16):
            self.mem.store(
                outgoing + (d * t.WAVE + ctx.lane) * 32, sent[2 + d], fx.Float32
            )
        self.mem.store(
            outgoing + stats,
            fx.Vector.from_elements([sent[0], sent[1]], dtype=fx.Float32),
            fx.Float32,
        )
        gpu.barrier()
        incoming = area + ctx.warp * slot_bytes
        partner = self.mem.load(incoming + stats, fx.Float32, 2)
        new_max = fx.maxnumf(mine[0], fx.Float32(partner[0]))
        safe_max = (new_max > fx.Float32(float("-inf"))).select(
            new_max, fx.Float32(0.0)
        )
        own = fx.Float32(fx.exp2(mine[0] - safe_max, fastmath="afn"))
        other = fx.Float32(fx.exp2(fx.Float32(partner[0]) - safe_max, fastmath="afn"))
        final = [new_max, mine[1] * own + fx.Float32(partner[1]) * other]
        for d in range_constexpr(t.head_dim // 16):
            final.append(
                mine[2 + d]
                * fx.Vector.from_elements([own], dtype=fx.Float32).broadcast_to(8)
                + self.mem.load(incoming + (d * t.WAVE + ctx.lane) * 32, fx.Float32, 8)
                * fx.Vector.from_elements([other], dtype=fx.Float32).broadcast_to(8)
            )
        final.append(vfactor)
        self._store(final)

    @flyc.jit
    def _store(self, final):
        """Store this wave's tile: final rows, or packed partials to merge."""
        ctx, t = self.ctx, self.t
        row = ctx.warp * 16 + ctx.lane16
        slot = fx.Int64(ctx.kv_h) * fx.Int64(ctx.capacity) + fx.Int64(ctx.task_slot)
        output_row = ctx.query_begin * t.query_group_size + row
        partial_row = slot * (t.rows * t.query_splits) + output_row
        denom = final[1]
        inv = fx.Float32(rcp_f32((denom > 0.0).select(denom, fx.Float32(1.0))))

        def store(direct):
            if const_expr(direct and t.quant_output):
                return _store_quantized(
                    ctx, self.mem, self.merge, final, scale=final[-1]
                )
            # Direct stores write final rows; other tasks store packed partials.
            pout = fx.recast_iter(
                t.q_dtype,
                ctx.output_ptr if t.merged_output and direct else ctx.pout_ptr,
            )
            pmax = fx.recast_iter(fx.Float32, ctx.pmax_ptr)
            psum = fx.recast_iter(fx.Float32, ctx.psum_ptr)
            if row < t.rows:
                for d in range_constexpr(t.head_dim // 16):
                    dim = d * 16 + ctx.half * 8
                    value = (
                        final[2 + d]
                        * fx.Vector.from_elements(
                            [fx.Float32(inv * final[-1])], dtype=fx.Float32
                        ).broadcast_to(8)
                    ).to(t.q_dtype)
                    target = fx.add_offset(
                        pout,
                        (
                            self.merge.output_offset(output_row, dim)
                            if direct
                            else partial_row * t.head_dim + dim
                        ),
                    )
                    if const_expr(t.merge_partitions and not direct):
                        self.merge.publish(target, value)
                    else:
                        fx.ptr_store(value, target)
                if const_expr(not direct):  # noqa: SIM102
                    if ctx.half == 0:
                        row_max = final[0] * fx.Float32(1.0 / LOG2E)
                        if const_expr(t.merge_partitions):
                            self.merge.publish(
                                fx.add_offset(pmax, partial_row), row_max
                            )
                            self.merge.publish(fx.add_offset(psum, partial_row), denom)
                        else:
                            pmax[partial_row] = row_max
                            psum[partial_row] = denom

        if const_expr(t.merged_output):
            if ctx.task_count == 1:
                store(True)
            else:
                store(False)
                if const_expr(t.merge_partitions):
                    self.merge.arrive()
        else:
            store(t.direct_output)


class Gfx1250Pipeline:
    def __init__(self, ctx):
        self.ctx, self.t = ctx, ctx.traits
        self.mem = Gfx1250Memory(ctx)
        self.merge = Gfx1250PartitionMerge(ctx, self.mem)

    @flyc.jit
    def _wait_stage(self, token_base, begin, end):
        """Wait for this step's stage.

        The prologue issues the second stage right after the first, so step 0
        leaves its copies in flight: same-wave TDM copies complete in order,
        and asynchronous scale copies only accompany whole stages.
        """
        t = self.t
        if const_expr(t.early_second_stage):
            if (token_base == begin) & (begin + t.TOKENS < end):
                tdm_ops.tensor_wait(t.stage_tdm_ops)
                if const_expr(t.async_page or t.page16_async_scales or t.page16_wide):
                    if begin + 2 * t.TOKENS <= self.ctx.planned_context:
                        fx.rocdl.s_wait_asynccnt(t.stage_async_ops)
                    else:
                        fx.rocdl.s_wait_asynccnt(0)
            else:
                tdm_ops.tensor_wait(0)
                if const_expr(t.async_page or t.page16_async_scales or t.page16_wide):
                    fx.rocdl.s_wait_asynccnt(0)
        elif const_expr(t.use_tdm):
            tdm_ops.tensor_wait(0)
            if const_expr(t.async_page or t.page16_async_scales):
                fx.rocdl.s_wait_asynccnt(0)
        else:
            fx.rocdl.s_wait_asynccnt(0)

    @flyc.jit
    def run(self):
        ctx, t = self.ctx, self.t
        ctx.tid = fx.Int32(gpu.thread_id("x"))
        ctx.warp, ctx.lane = ctx.tid // t.WAVE, ctx.tid % t.WAVE
        ctx.lane16, ctx.half = ctx.lane % 16, ctx.lane // 16
        ctx.kv_h = fx.Int32(gpu.block_id("y")) // t.query_splits
        ctx.query_begin = (fx.Int32(gpu.block_id("y")) % t.query_splits) * (
            t.query_length // t.query_splits
        )
        self.mem.allocate()
        begin, end = (
            ctx.planned_start * KV_COMPUTE_BLOCK,
            ctx.planned_end * KV_COMPUTE_BLOCK,
        )
        if const_expr(t.cluster_steps):
            begin, end = ctx.step_bounds
        # Q loads overlap the table lookup and the first page's DMA issue;
        # the LDS regions are disjoint. Wider heads keep fewer Q registers live.
        early_query = t.q_tiles == t.m_tiles and t.head_dim <= 256
        if const_expr(early_query):
            q_tiles = self.mem.load_query()
        self.mem.stage_kv(begin, fx.Int32(0))
        if const_expr(
            t.cluster_runs or (t.cluster_steps and t.cluster_merge < CLUSTER_PARTITIONS)
        ):
            # Preloaded page ids cover the first of several steps only.
            ctx.stage_pages = None
        if const_expr(t.early_second_stage):  # noqa: SIM102
            if begin + t.TOKENS < end:
                self.mem.stage_kv(begin + t.TOKENS, fx.Int32(1))
        if const_expr(early_query):
            self.mem.store_query(q_tiles)
        elif const_expr(t.q_tiles == t.m_tiles):
            self.mem.stage_query()
        # Per-M-tile state: maximum, denominator, then wave-owned D fragments.
        vh_count = t.head_dim // 64
        initial = []
        for m in range_constexpr(t.m_tiles):
            initial.extend([fx.Float32(float("-inf")), fx.Float32(0.0)])
            initial.extend(
                [
                    fx.Vector.filled(8, 0.0, fx.Float32)
                    for vh in range_constexpr(vh_count)
                ]
            )
        state_stride = 2 + vh_count
        if const_expr(t.packed_lds):
            initial.append(fx.Float32(1.0))
        resident_q = (
            not t.bf16
            and (t.head_dim == 128 or t.packed_lds)
            and (t.m_tiles == 1 or t.fp8_multi_tile)
        )
        if const_expr(resident_q):
            gpu.barrier()
            q_operands, q_scales = [], []
            for m in range_constexpr(t.m_tiles):
                q_operands.append(
                    [
                        self.mem.operand(
                            m * 16 * t.q_stride + d * 128,
                            t.q_stride,
                            128,
                            ctx.lane16,
                            ctx.half,
                        )
                        for d in range_constexpr(t.head_dim // 128)
                    ]
                )
                q_scales.append(
                    fx.Float32(
                        self.mem.load(
                            (m * 16 + ctx.lane16) * t.q_stride + t.head_dim,
                            fx.Float32,
                        )[0]
                    )
                )
        for token_i, state in range(begin, end, t.TOKENS, init=initial):
            token_base = fx.Int32(token_i)
            buffer = ((token_base - begin) // t.TOKENS) % t.buffers
            self._wait_stage(token_base, begin, end)
            gpu.barrier()
            kv_off = t.q_bytes + buffer * t.kv_stride
            if const_expr(t.buffers == 2):  # noqa: SIM102
                # The prologue staged the second step.
                if (token_base + t.TOKENS < end) & (
                    (token_base != begin) if t.early_second_stage else True
                ):
                    self.mem.stage_kv(token_base + t.TOKENS, 1 - buffer)
            vnorm = fx.Float32(1.0)
            vfactor = fx.Float32(1.0 if t.bf16 else 1.0 / t.FP8_MAX)
            # Two-page FP8 steps keep each half (waves 0-1, waves 2-3) a
            # one-page step: its own maximum and V scales quantize its P, and
            # the halves combine in FP32 with bounded weights.
            split = t.page128_pair or t.page16_wide
            half_vnorm = vnorm
            if const_expr(split and t.per_token_kv):
                scale_base = kv_off + t.k_bytes + t.v_bytes + t.TOKENS * 4
                half_tokens = t.TOKENS // 2
                factors = []
                for h in range_constexpr(2):
                    vmax = fx.Float32(
                        self.mem.load(
                            scale_base + (ctx.lane + half_tokens * h) * 4, fx.Float32
                        )[0]
                    )
                    for k in range_constexpr(1, half_tokens // 32):
                        vmax = fx.maxnumf(
                            vmax,
                            fx.Float32(
                                self.mem.load(
                                    scale_base
                                    + (ctx.lane + half_tokens * h + 32 * k) * 4,
                                    fx.Float32,
                                )[0]
                            ),
                        )
                    for shift in (16, 8, 4, 2, 1):
                        vmax = fx.maxnumf(vmax, vmax.shuffle_xor(shift, t.WAVE))
                    factor = vmax * fx.Float32(1.0 / t.FP8_MAX)
                    # Empty planned tails carry no new mass. Keep the prior
                    # scale so their zero V contribution preserves the output.
                    factor = (factor > 0.0).select(factor, fx.Float32(state[-1]))
                    # P normalization, the half merge and the epilogue share
                    # the floored factor.
                    factors.append(fx.maxnumf(factor, fx.Float32(1e-20)))
                # The accumulator factor is chosen once the halves' softmax
                # weights are known; see below.
                norms = [fx.Float32(rcp_f32(f)) for f in factors]
                half_vnorm = (ctx.warp < 2).select(norms[0], norms[1])
            elif const_expr(t.per_token_kv):
                # Every wave reduces the tile's scales, avoiding a CTA barrier.
                scale_base = kv_off + t.k_bytes + t.v_bytes + t.TOKENS * 4
                vmax = fx.Float32(
                    self.mem.load(scale_base + ctx.lane * 4, fx.Float32)[0]
                )
                for k in range_constexpr(1, t.TOKENS // 32):
                    vmax = fx.maxnumf(
                        vmax,
                        fx.Float32(
                            self.mem.load(
                                scale_base + (ctx.lane + 32 * k) * 4, fx.Float32
                            )[0]
                        ),
                    )
                for shift in (16, 8, 4, 2, 1):
                    vmax = fx.maxnumf(vmax, vmax.shuffle_xor(shift, t.WAVE))
                vfactor = vmax * fx.Float32(1.0 / t.FP8_MAX)
                if const_expr(t.packed_lds):
                    # Empty planned tails carry no new mass. Keep the prior
                    # scale so their zero V contribution preserves the output.
                    vfactor = (vfactor > 0.0).select(vfactor, fx.Float32(state[-1]))
                # P normalization and output restoration share the floored
                # factor.
                vfactor = fx.maxnumf(vfactor, fx.Float32(1e-20))
                vnorm = fx.Float32(rcp_f32(vfactor))
            elif const_expr(not t.bf16):
                vs = fx.recast_iter(fx.Float32, ctx.value_scale_ptr)
                vfactor = fx.Float32(vs[0]) * fx.Float32(1.0 / t.FP8_MAX)
                if const_expr(t.packed_lds):
                    # The fused accumulator carries unscaled V until epilogue.
                    # A zero scalar V scale must produce zero without 0 * inf.
                    vnorm = fx.Float32(
                        rcp_f32((vfactor != 0.0).select(vfactor, fx.Float32(1.0)))
                    )
            # All query tiles read the same chunk. Retain its WMMA
            # operands instead of reloading K/V from LDS for each tile.
            if const_expr(t.fp8_multi_tile):
                packed_k_operands = [
                    [
                        self.mem.packed_k_operand(kv_off, n, d)
                        for d in range_constexpr(t.head_dim // 128)
                    ]
                    for n in range_constexpr(t.TOKENS // 64)
                ]
                page_v_operands = self.mem.page_v_operands(kv_off)
            next_state = []
            for m in range_constexpr(t.m_tiles):
                if const_expr(t.q_tiles != t.m_tiles):
                    self.mem.stage_query(m)
                    gpu.barrier()
                q_tile = m if t.q_tiles == t.m_tiles else 0
                row = m * 16 + ctx.lane16
                qscale = fx.Float32(1.0)
                if const_expr(resident_q):
                    qscale = q_scales[m]
                elif const_expr(not t.bf16):
                    qscale = fx.Float32(
                        self.mem.load(
                            (q_tile * 16 + ctx.lane16) * t.q_stride + t.head_dim,
                            fx.Float32,
                        )[0]
                    )
                scale = qscale * fx.Float32(t.softmax_scale * LOG2E)
                if const_expr(not t.per_token_kv and not t.bf16):
                    ks = fx.recast_iter(fx.Float32, ctx.key_scale_ptr)
                    scale = scale * fx.Float32(ks[0])
                upper = ctx.planned_context
                if const_expr(t.causal_rows or t.sliding_window > 0):
                    # The row's causal bound; the window starts W keys before it.
                    causal_upper = (
                        upper
                        - t.query_length
                        + ctx.query_begin
                        + row // t.query_group_size
                        + 1
                    )
                    if const_expr(t.causal_rows):
                        upper = causal_upper
                    elif const_expr(t.sliding_window < t.query_length):
                        upper = causal_upper + fx.min(
                            upper - causal_upper, fx.Int32(t.sliding_window - 1)
                        )
                units, values = [], []
                qk_k = 32 if t.bf16 else (128 if t.head_dim % 128 == 0 else 64)
                for n in range_constexpr(t.TOKENS // 64):
                    scores = fx.Vector.filled(8, 0.0, fx.Float32)
                    for d in range_constexpr(t.head_dim // qk_k):
                        if const_expr(t.fp8_multi_tile):
                            a = packed_k_operands[n][d]
                        elif const_expr(t.packed_lds):
                            a = self.mem.packed_k_operand(kv_off, n, d)
                        elif const_expr(t.bf16_page16_packed):
                            # Token tile n of the wave is its page n.
                            a = self.mem.bf16_k_operand(
                                kv_off
                                + (ctx.warp * (t.TOKENS // 64) + n) * t.head_dim * 32,
                                0,
                                d * qk_k,
                                ctx.lane16,
                                ctx.half,
                            )
                        else:
                            a = self.mem.operand(
                                kv_off
                                + ctx.warp * 16 * t.q_stride
                                + d * qk_k * t.elem_bytes,
                                t.q_stride,
                                qk_k,
                                ctx.lane16,
                                ctx.half,
                            )
                        if const_expr(resident_q):
                            b = q_operands[m][d]
                        else:
                            b = self.mem.operand(
                                q_tile * 16 * t.q_stride + d * qk_k * t.elem_bytes,
                                t.q_stride,
                                qk_k,
                                ctx.lane16,
                                ctx.half,
                            )
                        scores = Gfx1250Gemm.mma(a, b, scores, qk_k, t.bf16)
                    if const_expr(t.per_token_kv):
                        scale_token = ctx.warp * (t.TOKENS // 4) + n * 16 + ctx.half * 8
                        ks = self.mem.load(
                            kv_off + t.k_bytes + t.v_bytes + scale_token * 4,
                            fx.Float32,
                            8,
                        )
                        vs = self.mem.load(
                            kv_off
                            + t.k_bytes
                            + t.v_bytes
                            + (t.TOKENS + scale_token) * 4,
                            fx.Float32,
                            8,
                        )
                        values.extend([vs[r] for r in range_constexpr(8)])
                    for r in range_constexpr(8):
                        token = ctx.warp * (t.TOKENS // 4) + n * 16 + ctx.half * 8 + r
                        value = scores[r] * scale
                        if const_expr(t.per_token_kv):
                            value = value * fx.Float32(ks[r])
                        visible = (token_base + token < upper) & (row < t.rows)
                        if const_expr(t.sliding_window > 0):
                            visible = visible & (
                                token_base + token >= causal_upper - t.sliding_window
                            )
                        units.append(visible.select(value, fx.Float32(float("-inf"))))
                scores = fx.Vector.from_elements(units, dtype=fx.Float32)
                if const_expr(t.per_token_kv):
                    vscales = fx.Vector.from_elements(values, dtype=fx.Float32)
                local_max = scores.reduce(ReductionOp.MAX)
                local_max = fx.maxnumf(local_max, local_max.shuffle_xor(16, t.WAVE))
                if ctx.half == 0:
                    self.mem.store(
                        t.stats_offset + (ctx.lane16 * t.NWARP + ctx.warp) * 4,
                        local_max,
                        fx.Float32,
                    )
                gpu.barrier()
                maxima = self.mem.load(
                    t.stats_offset + ctx.lane16 * t.NWARP * 4, fx.Float32, t.NWARP
                )
                tile_max = maxima.reduce(ReductionOp.MAX)
                old_max = state[m * state_stride]
                new_max = fx.maxnumf(old_max, tile_max)
                safe_max = (new_max > fx.Float32(float("-inf"))).select(
                    new_max, fx.Float32(0.0)
                )
                # Approximate exponentials avoid the library underflow fixup.
                # Keep infinity semantics for masked rows and empty history.
                corr = fx.Float32(fx.exp2(old_max - safe_max, fastmath="afn"))
                p_max = safe_max
                if const_expr(split):
                    half_max = [
                        fx.maxnumf(fx.Float32(maxima[0]), fx.Float32(maxima[1])),
                        fx.maxnumf(fx.Float32(maxima[2]), fx.Float32(maxima[3])),
                    ]
                    # A fully masked half has no mass: weight zero, not inf * 0.
                    half_weights = [
                        (hm > fx.Float32(float("-inf"))).select(
                            fx.Float32(fx.exp2(hm - safe_max, fastmath="afn")),
                            fx.Float32(0.0),
                        )
                        for hm in half_max
                    ]
                    safe_half = [
                        (hm > fx.Float32(float("-inf"))).select(hm, fx.Float32(0.0))
                        for hm in half_max
                    ]
                    p_max = (ctx.warp < 2).select(safe_half[0], safe_half[1])
                    if const_expr(t.per_token_kv):
                        # The accumulator takes the factor of the largest
                        # weighted factor among the two halves and the history
                        # (corr times its factor): that term keeps a ratio of
                        # one, every other coefficient, the history's included,
                        # is at most one, and only a negligible term can
                        # underflow.
                        weighted = [
                            half_weights[h] * factors[h] for h in range_constexpr(2)
                        ]
                        larger = weighted[1] > weighted[0]
                        vfactor = larger.select(factors[1], factors[0])
                        history = corr * fx.Float32(state[-1])
                        vfactor = (
                            history > larger.select(weighted[1], weighted[0])
                        ).select(fx.Float32(state[-1]), vfactor)
                        vnorm = fx.Float32(rcp_f32(vfactor))
                        half_coeffs = [weighted[h] * vnorm for h in range_constexpr(2)]
                    else:
                        half_coeffs = half_weights
                probs = fx.Vector(
                    fx.exp2(
                        scores
                        - fx.Vector.from_elements(
                            [fx.Float32(p_max)], dtype=fx.Float32
                        ).broadcast_to(t.TOKENS // 8),
                        fastmath="afn",
                    )
                )
                local_sum = probs.reduce(ReductionOp.ADD)
                local_sum = local_sum + local_sum.shuffle_xor(16, t.WAVE)
                pscale = []
                for r in range_constexpr(t.TOKENS // 8):
                    if const_expr(t.per_token_kv):
                        vs = fx.Float32(vscales[r])
                        pscale.append(probs[r] * vs * (half_vnorm if split else vnorm))
                    else:
                        pscale.append(
                            probs[r] * fx.Float32(1.0 if t.bf16 else t.FP8_MAX)
                        )
                for n in range_constexpr(t.TOKENS // 64):
                    pvalues = fx.Vector.from_elements(
                        [pscale[n * 8 + r] for r in range_constexpr(8)],
                        dtype=fx.Float32,
                    )
                    p = pvalues.to(fx.BFloat16) if t.bf16 else self.mem.fp8(pvalues)
                    self.mem.store(
                        t.p_offset
                        + ctx.lane16 * t.v_stride
                        + (ctx.warp * (t.TOKENS // 4) + n * 16 + ctx.half * 8)
                        * t.elem_bytes,
                        p,
                        fx.BFloat16 if t.bf16 else fx.Int32,
                    )
                if ctx.half == 0:
                    self.mem.store(
                        t.stats_offset + 256 + (ctx.lane16 * t.NWARP + ctx.warp) * 4,
                        local_sum,
                        fx.Float32,
                    )
                # Prefetch V operands before waiting for cross-wave P stores.
                pv_k = 32 if t.bf16 else min(t.TOKENS // (2 if split else 1), 128)
                if const_expr(t.fp8_multi_tile):
                    v_operands = page_v_operands
                elif const_expr(t.packed_lds):
                    v_operands = self.mem.page_v_operands(kv_off, pv_k)
                elif const_expr(t.bf16_page16_packed):
                    v_operands = [
                        [
                            self.mem.bf16_v_operand(
                                kv_off + t.k_bytes,
                                vh * 64 + ctx.warp * 16,
                                d * pv_k,
                                ctx.lane16,
                                ctx.half,
                            )
                            for d in range_constexpr(t.TOKENS // pv_k)
                        ]
                        for vh in range_constexpr(vh_count)
                    ]
                else:
                    v_operands = [
                        [
                            self.mem.operand(
                                kv_off
                                + t.k_bytes
                                + (vh * 64 + ctx.warp * 16) * t.v_stride
                                + d * pv_k * t.elem_bytes,
                                t.v_stride,
                                pv_k,
                                ctx.lane16,
                                ctx.half,
                            )
                            for d in range_constexpr(t.TOKENS // pv_k)
                        ]
                        for vh in range_constexpr(vh_count)
                    ]
                gpu.barrier()
                sums = self.mem.load(
                    t.stats_offset + 256 + ctx.lane16 * t.NWARP * 4, fx.Float32, t.NWARP
                )
                if const_expr(split):
                    denom = (
                        state[m * state_stride + 1] * corr
                        + (fx.Float32(sums[0]) + fx.Float32(sums[1])) * half_weights[0]
                        + (fx.Float32(sums[2]) + fx.Float32(sums[3])) * half_weights[1]
                    )
                else:
                    denom = state[m * state_stride + 1] * corr + sums.reduce(
                        ReductionOp.ADD
                    )
                next_state.extend([new_max, denom])
                p_operands = [
                    self.mem.operand(
                        t.p_offset + d * pv_k * t.elem_bytes,
                        t.v_stride,
                        pv_k,
                        ctx.lane16,
                        ctx.half,
                    )
                    for d in range_constexpr(t.TOKENS // pv_k)
                ]
                for vh in range_constexpr(vh_count):
                    # Packed outputs remain normalized by the previous V
                    # factor. Rescale before WMMA to fuse its accumulation.
                    out = (
                        state[m * state_stride + 2 + vh]
                        * fx.Vector.from_elements(
                            [corr * state[-1] * vnorm], dtype=fx.Float32
                        ).broadcast_to(8)
                        if t.packed_lds
                        else fx.Vector.filled(8, 0.0, fx.Float32)
                    )
                    if const_expr(split):
                        chunks = t.TOKENS // 2 // pv_k
                        for h in range_constexpr(2):
                            part = fx.Vector.filled(8, 0.0, fx.Float32)
                            for d in range_constexpr(chunks):
                                part = Gfx1250Gemm.mma(
                                    v_operands[vh][h * chunks + d],
                                    p_operands[h * chunks + d],
                                    part,
                                    pv_k,
                                    t.bf16,
                                )
                            out = out + part * fx.Vector.from_elements(
                                [half_coeffs[h]], dtype=fx.Float32
                            ).broadcast_to(8)
                    else:
                        for d in range_constexpr(t.TOKENS // pv_k):
                            out = Gfx1250Gemm.mma(
                                v_operands[vh][d], p_operands[d], out, pv_k, t.bf16
                            )
                    if const_expr(t.packed_lds):
                        next_state.append(out)
                    else:
                        next_state.append(
                            state[m * state_stride + 2 + vh]
                            * fx.Vector.from_elements(
                                [fx.Float32(corr)], dtype=fx.Float32
                            ).broadcast_to(8)
                            + out
                            * fx.Vector.from_elements(
                                [fx.Float32(vfactor)], dtype=fx.Float32
                            ).broadcast_to(8)
                        )
                # The next M-tile writes P and statistics only after its max
                # barrier, which every wave reaches after these reads. The next
                # iteration's barrier likewise retires them before a double
                # buffer is reused; single-buffer staging still needs one here.
                if const_expr(t.buffers == 1 and m + 1 == t.m_tiles):
                    gpu.barrier()
            if const_expr(t.buffers == 1):  # noqa: SIM102
                if token_base + t.TOKENS < end:
                    self.mem.stage_kv(token_base + t.TOKENS, fx.Int32(0))
            if const_expr(t.packed_lds):
                next_state.append(vfactor)
            final = yield next_state
        slot = fx.Int64(ctx.kv_h) * fx.Int64(ctx.capacity) + fx.Int64(ctx.task_slot)

        def store(direct):
            if const_expr(direct and t.quant_output):
                return _store_quantized(
                    ctx,
                    self.mem,
                    self.merge,
                    final,
                    state_stride,
                    final[-1] if t.packed_lds else None,
                )
            # Direct stores write final rows; other tasks store packed partials.
            pout = fx.recast_iter(
                t.q_dtype,
                ctx.output_ptr if t.merged_output and direct else ctx.pout_ptr,
            )
            pmax = fx.recast_iter(fx.Float32, ctx.pmax_ptr)
            psum = fx.recast_iter(fx.Float32, ctx.psum_ptr)
            for m in range_constexpr(t.m_tiles):
                row = m * 16 + ctx.lane16
                output_row = ctx.query_begin * t.query_group_size + row
                partial_row = slot * (t.rows * t.query_splits) + output_row
                denom = final[m * state_stride + 1]
                inv = fx.Float32(rcp_f32((denom > 0.0).select(denom, fx.Float32(1.0))))
                if row < t.rows:
                    for vh in range_constexpr(vh_count):
                        d = vh * 64 + ctx.warp * 16 + ctx.half * 8
                        value = (
                            final[m * state_stride + 2 + vh]
                            * fx.Vector.from_elements(
                                [fx.Float32(inv * final[-1] if t.packed_lds else inv)],
                                dtype=fx.Float32,
                            ).broadcast_to(8)
                        ).to(t.q_dtype)
                        target = fx.add_offset(
                            pout,
                            (
                                self.merge.output_offset(output_row, d)
                                if direct
                                else partial_row * t.head_dim + d
                            ),
                        )
                        if const_expr(t.merge_partitions and not direct):
                            self.merge.publish(target, value)
                        else:
                            fx.ptr_store(value, target)
                    if const_expr(not direct):  # noqa: SIM102
                        if ctx.warp == 0 and ctx.half == 0:
                            row_max = final[m * state_stride] * fx.Float32(1.0 / LOG2E)
                            if const_expr(t.merge_partitions):
                                self.merge.publish(
                                    fx.add_offset(pmax, partial_row), row_max
                                )
                                self.merge.publish(
                                    fx.add_offset(psum, partial_row), denom
                                )
                            else:
                                pmax[partial_row] = row_max
                                psum[partial_row] = denom

        if const_expr(t.merged_output):
            if ctx.task_count == 1:
                store(True)
            else:
                store(False)
                if const_expr(t.merge_partitions):
                    self.merge.arrive()
        else:
            store(t.direct_output)


class Gfx1250Mxfp4Pipeline:
    """MXFP4 K/V on gfx1250: head_dim 128, page 128.

    A CTA owns (query positions of its split) x (GQA heads) rows in 16-row
    M-tiles. Each wave owns 64 tokens of every 256-token tile, all 128 dims and
    all M-tiles, so the tile loop has no barrier; the waves merge once after
    it. Raw K/V rows load one tile ahead, page ids two tiles ahead. Rows mask
    their own causal (MTP) and sliding-window bounds.

    QK is one scaled WMMA per 16 tokens and M-tile: E2M1 K rows with their
    E8M0 scales against the E4M3 query, whose row scale's exponent rides on the
    WMMA's B scale (its mantissa scales the scores), so the accumulator holds
    the logit.

    PV is FP8, as on the FP8 KV path. V is dequantized by the same scaled WMMA
    against E2M1 identity blocks, which lands it transposed (lane = dim,
    registers = tokens), each block's scale taken relative to S_b, the wave's
    running largest scale of that 32-dim block: V'' = code * 2**(s_b - S_b +
    V_EXP) <= 384, exact in E4M3 within 2**11 of S_b (fainter tokens add less
    than 2**-11 of the block's largest V). P'' = P * 2**P_EXP <= 256. One
    16x16x64 FP8 WMMA per 16 dims and M-tile accumulates 2**(OUT_EXP - S_b) *
    sum(P V); a growing S_b rescales its dims as a growing maximum rescales its
    row. The v_cvt_scale_pk8_*_fp4 conversions would widen V on the VALU, but
    on gfx1250 (FlyDSL 0.5.0 LLVM, B0) they ignore their data operand:
    0x22222222 and 0x76543210 both convert to the nibbles of 0x7F7F7F7F.
    """

    TILE_TOKENS = 64  # per wave
    DIM_TILES = 8  # 16-dim PV output tiles of head_dim 128
    DEQUANT_GROUP = 1  # dim tiles whose V dequant WMMAs issue back to back
    STATE = 2 + 8  # per M-tile: running max, denominator, 8 output tiles
    UNIT_SCALES = 0x7F7F7F7F
    MIN_NORMAL_F32 = 1.17549435e-38
    BLOCKS = 4  # 32-dim E8M0 scale blocks of head_dim 128
    # FP8 PV: V'' = code * 2**(s_b - S_b + V_EXP) <= 6 * 64 and
    # P'' = P * 2**P_EXP <= 256 stay within E4M3's 448; dims of block b then
    # hold 2**(OUT_EXP - S_b) * sum(P V) (127: the E8M0 bias).
    V_EXP = 6
    P_EXP = 8
    OUT_EXP = 127 + V_EXP + P_EXP

    @staticmethod
    def pow2(k):
        """2**k as f32 for an Int32 k, flushed to 0 below the normal range."""
        bits = fx.max(k + fx.Int32(127), fx.Int32(0)) << fx.Int32(23)
        return fx.Float32(
            fx.Vector.from_elements([bits], dtype=fx.Int32).bitcast(fx.Float32)[0]
        )

    @staticmethod
    def scale_byte(scale, b):
        """Block ``b``'s E8M0 byte of a scale dword."""
        return (scale >> fx.Int32(8 * b)) & fx.Int32(0xFF)

    @classmethod
    def relative_scales(cls, scale, block_s):
        """A token's scale dword with block b's byte made s_b - S_b + 127 + V_EXP,
        floored at 0 (2**-127: those values flush to zero in E4M3)."""
        relative = fx.Int32(0)
        for b in range(cls.BLOCKS):
            byte = cls.scale_byte(scale, b) + (fx.Int32(127 + cls.V_EXP) - block_s[b])
            relative = relative | (fx.max(byte, fx.Int32(0)) << fx.Int32(8 * b))
        return relative

    def __init__(self, ctx):
        self.ctx, self.t = ctx, ctx.traits
        self.mem = Gfx1250Memory(ctx)

    def row(self, m, lane16):
        """(query position, query head) of this lane's row in M-tile ``m``.
        Padded rows repeat the CTA's last row; their outputs are dropped."""
        ctx, t = self.ctx, self.t
        row = fx.min(m * 16 + lane16, fx.Int32(t.rows - 1))
        return (
            ctx.query_begin + row // t.query_group_size,
            ctx.kv_h * t.query_group_size + row % t.query_group_size,
        )

    def query_load(self, m, lane16, half):
        """Issue this lane's loads of row lane16 of M-tile m (raw words)."""
        ctx, t = self.ctx, self.t
        position, head = self.row(m, lane16)
        offset = (
            ctx.planned_seq * t.query_length + position
        ) * ctx.stride_q_row + head * ctx.stride_q_head
        if const_expr(t.query_dtype == "fp8"):
            q = _gptr(ctx.query_ptr, fx.Int32, 16)
            return [
                fx.ptr_load(
                    fx.add_offset(q, fx.Uint32((offset + 16 * (half + 2 * j)) // 4)),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
                for j in range_constexpr(4)
            ]
        q = _gptr(ctx.query_ptr, fx.BFloat16, 16)
        return [
            fx.ptr_load(
                fx.add_offset(q, offset + 16 * (half + 2 * j) + 8 * u),
                result_type=fx.Vector.make_type(8, fx.BFloat16),
            )
            for j in range_constexpr(4)
            for u in range_constexpr(2)
        ]

    def query_operand(self, raw):
        """The E4M3 B operand of the QK WMMA from ``query_load`` words, the row's
        E8M0 scale word and the mantissa of its scale. A bf16 row is
        normalized by absmax / 448, floored at the smallest normal f32 so
        1 / scale stays finite and a bf16 subnormal row stays inside E4M3."""
        t = self.t
        if const_expr(t.query_dtype == "fp8"):
            words = []
            for chunk in raw:
                words.extend([chunk[i] for i in range_constexpr(4)])
            return (
                fx.Vector.from_elements(words, dtype=fx.Int32),
                fx.Int32(self.UNIT_SCALES),
                fx.Float32(1.0),
            )
        units = [fx.Vector(r).to(fx.Float32) for r in raw]
        absmax = fmath.absf(units[0]).reduce(ReductionOp.MAX)
        for u in range_constexpr(1, len(units)):
            absmax = fx.maxnumf(absmax, fmath.absf(units[u]).reduce(ReductionOp.MAX))
        absmax = fx.maxnumf(absmax, absmax.shuffle_xor(16, t.WAVE))
        q_scale = fx.maxnumf(
            absmax * fx.Float32(1.0 / t.FP8_MAX), fx.Float32(self.MIN_NORMAL_F32)
        )
        inv = fx.full(8, fx.Float32(rcp_f32(q_scale)), fx.Float32)
        words = []
        for u in range_constexpr(len(units)):
            packed = self.mem.fp8(units[u] * inv)
            words.extend([packed[0], packed[1]])
        bits = fx.Int32(
            fx.Vector.from_elements([q_scale], dtype=fx.Float32).bitcast(fx.Int32)[0]
        )
        mantissa = fx.Vector.from_elements(
            [(bits & fx.Int32(0x7FFFFF)) | fx.Int32(0x3F800000)], dtype=fx.Int32
        ).bitcast(fx.Float32)[0]
        return (
            fx.Vector.from_elements(words, dtype=fx.Int32),
            (bits >> 23) * fx.Int32(0x01010101),
            fx.Float32(mantissa),
        )

    @staticmethod
    def identity_rows(lane16, half):
        """Per owner half, 14 dwords [0 x 6, one, one', 0 x 6] whose 8-dword
        windows are the E2M1 identity blocks (see ``identity_operand``)."""
        zero = fx.Int32(0)
        upper = lane16 >= 8
        rows = []
        for owner in range_constexpr(2):
            one = (half == owner).select(fx.Int32(2) << ((lane16 % 8) * 4), zero)
            rows.append(
                fx.Vector.from_elements(
                    [zero] * 6
                    + [upper.select(zero, one), upper.select(one, zero)]
                    + [zero] * 6,
                    dtype=fx.Int32,
                )
            )
        return rows

    @staticmethod
    def identity_operand(rows, j):
        """E2M1 B operand I_j with I_j[k][n] = 1.0 iff k == 16 j + n: column n's
        one sits in dword 4 (j // 4) + 2 (j % 2) + n // 8, nibble n % 8, of the
        lanes of half (j // 2) % 2. Windows of one 14-dword row keep the eight
        operands within 28 registers."""
        row = rows[(j // 2) % 2]
        first = 6 - (4 * (j // 4) + 2 * (j % 2))
        return row.shuffle(row, list(range(first, first + 8)))

    def lds_store_operand(self, base, lane, op):
        """Store an 8-dword WMMA operand in a 1 KB slot as two 16-byte halves at
        a 16-byte lane stride: conflict-free b128 stores, where a 32-byte lane
        stride makes each one 2-way bank-conflicted."""
        for h in range_constexpr(2):
            self.mem.store(
                base + h * 512 + lane * 16,
                fx.Vector.from_elements(
                    [fx.Int32(op[4 * h + i]) for i in range_constexpr(4)],
                    dtype=fx.Int32,
                ),
                fx.Int32,
            )

    def lds_load_operand(self, base, lane):
        """Load an operand ``lds_store_operand`` stored."""
        halves = [
            self.mem.load(base + h * 512 + lane * 16, fx.Int32, 4)
            for h in range_constexpr(2)
        ]
        return fx.Vector.from_elements(
            [
                fx.Int32(halves[h][i])
                for h in range_constexpr(2)
                for i in range_constexpr(4)
            ],
            dtype=fx.Int32,
        )

    @flyc.jit
    def run(self):
        ctx, t = self.ctx, self.t
        tiles = t.m_tiles
        tid = fx.Int32(gpu.thread_id("x"))
        warp = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid // t.WAVE))
        lane = tid % t.WAVE
        lane16, half = lane % 16, lane // 16
        kv_query = fx.Int32(gpu.block_id("y"))
        ctx.kv_h = kv_query // t.query_splits
        positions = t.query_length // t.query_splits
        ctx.query_begin = (kv_query % t.query_splits) * positions
        self.mem.allocate()
        kv = Gfx1250Mxfp4Loader(ctx, warp, lane16, half)
        begin, end = ctx.planned_start, ctx.planned_end
        # Loads issue in dependency order: the query rows (they need no load),
        # the first page ids, then K and V. Loads retire in issue order, so
        # quantizing the query after K/V issue waits for the query alone.
        q_raw = [self.query_load(m, lane16, half) for m in range_constexpr(tiles)]
        base = kv.base(kv.first_page_id(begin))
        k_first = kv.load("k", base)
        v_first = kv.load("v", base)
        page_second = kv.page_id(fx.min(begin + 1, end - 1))
        fx.rocdl.sched_barrier(0)
        # Query position p sees tokens [upper - window, upper), upper =
        # context - query_length + p + 1; the CTA's first and last positions
        # bound which tiles need masks.
        first_upper = (
            ctx.planned_context - t.query_length + ctx.query_begin + fx.Int32(1)
        )
        last_upper = first_upper + (positions - 1)
        q_ops, q_scales, score_scales, uppers = [], [], [], []
        for m in range_constexpr(tiles):
            q_op, q_scale, q_mantissa = self.query_operand(q_raw[m])
            q_ops.append(q_op)
            q_scales.append(q_scale)
            score_scales.append(q_mantissa * fx.Float32(t.softmax_scale * LOG2E))
            position, _ = self.row(m, lane16)
            uppers.append(ctx.planned_context - t.query_length + position + 1)
        scale8 = [
            fx.full(8, score_scales[m], fx.Float32) for m in range_constexpr(tiles)
        ]
        identity_rows = self.identity_rows(lane16, half)
        # Lane offsets of the 8 scores of chunk c: tokens 16 c + 8 half + i.
        score_tokens = fx.Vector.from_elements(
            [float(i) for i in range_constexpr(8)], dtype=fx.Float32
        )
        neg_inf = fx.full(8, float("-inf"), fx.Float32)
        zero8 = fx.full(8, 0, fx.Int32)
        initial = []
        for m in range_constexpr(tiles):
            initial.extend([fx.Float32(float("-inf")), fx.Float32(0.0)])
            initial.extend(
                [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range_constexpr(8)]
            )
        # The wave's running largest scale S_b of each block (class docstring).
        initial.extend([fx.Int32(0)] * self.BLOCKS)
        initial.extend([k_first, v_first, page_second])
        loads = tiles * self.STATE + self.BLOCKS
        p_shift = fx.full(8, float(self.P_EXP), fx.Float32)
        p_unshift = fx.Float32(2.0**-self.P_EXP)
        for tt_i, state in range(begin, end, 1, init=initial):
            tt = fx.Int32(tt_i)
            s_prev = [
                fx.Int32(state[tiles * self.STATE + b]) for b in range_constexpr(4)
            ]
            k_cur, v_cur, page_next = state[loads], state[loads + 1], state[loads + 2]
            # Unconditional: the last tile re-reads itself rather than branch
            # around loads, which would make their wait counts conservative.
            page_after = kv.page_id(fx.min(tt + 2, end - 1))
            base_next = kv.base(page_next)
            k_rows = [kv.chunk(k_cur, c) for c in range_constexpr(kv.CHUNKS)]
            scores = [
                [
                    Gfx1250Gemm.mma_mx(
                        k_rows[c][1],
                        q_ops[m],
                        k_rows[c][0],
                        q_scales[m],
                        Gfx1250Gemm.FMT_E4M3,
                    )
                    for c in range_constexpr(kv.CHUNKS)
                ]
                for m in range_constexpr(tiles)
            ]
            # The next tile loads while this one computes; its K reuses this
            # tile's K registers.
            k_next = kv.load("k", base_next)
            v_next = kv.load("v", base_next)
            v_scales, v_rows = [], []
            for c in range_constexpr(kv.CHUNKS):
                v_scale, v_row = kv.chunk(v_cur, c)
                v_scales.append(v_scale)
                v_rows.append(v_row)
            first = tt * KV_COMPUTE_BLOCK
            masked = first + KV_COMPUTE_BLOCK > first_upper
            if const_expr(t.sliding_window > 0):
                masked = masked | (first < last_upper - t.sliding_window)
            if masked:
                # Tiles at the causal edge or a window's start: each row masks
                # its own bounds. V rows past the context become exact zeros
                # with the smallest scale, which no running S follows: E2M1 has
                # no NaN, but a scale byte of 255 does.
                lane_first = first + warp * self.TILE_TOKENS + half * 8
                for m in range_constexpr(tiles):
                    upper = fx.full(
                        8, (uppers[m] - lane_first).to(fx.Float32), fx.Float32
                    )
                    lower = fx.full(
                        8,
                        (uppers[m] - t.sliding_window - lane_first).to(fx.Float32),
                        fx.Float32,
                    )
                    for c in range_constexpr(kv.CHUNKS):
                        token = score_tokens + fx.full(8, float(16 * c), fx.Float32)
                        visible = token < upper
                        if const_expr(t.sliding_window > 0):
                            visible = visible & (token >= lower)
                        scores[m][c] = visible.select(scores[m][c], neg_inf)
                tile_valid = ctx.planned_context - first
                # Tokens before every row's window start count as past the
                # context: their scales would raise S_b for later tokens.
                tile_low = first_upper - t.sliding_window - first
                for c in range_constexpr(kv.CHUNKS):
                    v_token = warp * self.TILE_TOKENS + 16 * c + lane16
                    row_valid = v_token < tile_valid
                    if const_expr(t.sliding_window > 0):
                        row_valid = row_valid & (v_token >= tile_low)
                    v_rows[c] = row_valid.select(v_rows[c], zero8)
                    v_scales[c] = row_valid.select(v_scales[c], fx.Int32(0))
            # Each lane holds token 16 c + lane16's scales. S_b follows the
            # largest of the wave's tile; the dequant WMMA takes the scales
            # relative to it.
            s_new, s_rescale = [], []
            for b in range_constexpr(self.BLOCKS):
                tile_s = self.scale_byte(v_scales[0], b)
                for c in range_constexpr(1, kv.CHUNKS):
                    tile_s = fx.max(tile_s, self.scale_byte(v_scales[c], b))
                for offset in (1, 2, 4, 8):
                    tile_s = fx.max(tile_s, tile_s.shuffle_xor(offset, t.WAVE))
                block_s = fx.max(
                    s_prev[b],
                    fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.as_ir_value(tile_s))),
                )
                s_new.append(block_s)
                s_rescale.append(self.pow2(s_prev[b] - block_s))
            v_relative = [
                self.relative_scales(v_scales[c], s_new)
                for c in range_constexpr(kv.CHUNKS)
            ]
            next_state = []
            p_ops, outs = [], []
            for m in range_constexpr(tiles):
                m_prev = state[m * self.STATE]
                l_prev = state[m * self.STATE + 1]
                out = [
                    state[m * self.STATE + 2 + j]
                    for j in range_constexpr(self.DIM_TILES)
                ]
                # The running maximum stays in accumulator units (the scale is
                # positive and per row): the max token's difference is an exact
                # 0 even when the scaled logit is near the f32 limit.
                m_tile = scores[m][0].reduce(ReductionOp.MAX)
                for c in range_constexpr(1, kv.CHUNKS):
                    m_tile = fx.maxnumf(m_tile, scores[m][c].reduce(ReductionOp.MAX))
                m_tile = fx.maxnumf(m_tile, m_tile.shuffle_xor(16, t.WAVE))
                m_new = fx.maxnumf(m_prev, m_tile)
                # Relative to 0 while nothing is visible yet: no -inf - -inf.
                safe = fx.Float32(
                    (m_new > fx.Float32(float("-inf"))).select(m_new, fx.Float32(0.0))
                )
                alpha = fx.Float32(
                    fx.exp2((m_prev - safe) * score_scales[m], fastmath="afn")
                )
                safe8 = fx.full(8, safe, fx.Float32)
                # P'' = P * 2**P_EXP = exp2((s - max) * scale + P_EXP).
                probs = [
                    fx.Vector(
                        fx.exp2(
                            fmath.fma(scores[m][c] - safe8, scale8[m], p_shift),
                            fastmath="afn",
                        )
                    )
                    for c in range_constexpr(kv.CHUNKS)
                ]
                # Each lane sums its own tokens; the halves combine after the loop.
                tile_sum = probs[0].reduce(ReductionOp.ADD)
                for c in range_constexpr(1, kv.CHUNKS):
                    tile_sum = tile_sum + probs[c].reduce(ReductionOp.ADD)
                l_new = l_prev * alpha + tile_sum * p_unshift
                # P'' in the K64 B operand order: chunk c's 8 tokens per dword
                # pair, as the scores hold them.
                words = []
                for c in range_constexpr(kv.CHUNKS):
                    packed = self.mem.fp8(probs[c])
                    words.extend([packed[0], packed[1]])
                p_ops.append(fx.Vector.from_elements(words, dtype=fx.Int32))
                # Dims of block b rescale by alpha * 2**(S_b old - S_b new): 1 for
                # every row whose maximum held while S_b held. Skip the rescale
                # unless one grew. Raw ballot: FlyDSL has no wave-vote API.
                held = alpha == fx.Float32(1.0)
                for b in range_constexpr(self.BLOCKS):
                    held = held & (s_rescale[b] == fx.Float32(1.0))
                grew = fx.Int32(fx.rocdl.ballot(T.i32, fx.as_ir_value(~held)))
                if grew != 0:
                    out = [
                        out[j] * fx.full(8, alpha * s_rescale[j // 2], fx.Float32)
                        for j in range_constexpr(self.DIM_TILES)
                    ]
                outs.append(out)
                next_state.extend([m_new, l_new])
            group = self.DEQUANT_GROUP
            for j0 in range_constexpr(0, self.DIM_TILES, group):
                # Dequantize a group of dim tiles before converting any: one
                # dequant -> convert -> PV chain at a time leaves each WMMA
                # waiting on the last.
                raw = [
                    [
                        Gfx1250Gemm.mma_mx(
                            v_rows[c],
                            self.identity_operand(identity_rows, j),
                            v_relative[c],
                            fx.Int32(self.UNIT_SCALES),
                            Gfx1250Gemm.FMT_E2M1,
                        )
                        for c in range_constexpr(kv.CHUNKS)
                    ]
                    for j in range_constexpr(j0, j0 + group)
                ]
                for j in range_constexpr(j0, j0 + group):
                    # V''^T in the K64 A operand order (lane = dim): chunk c's 8
                    # tokens per dword pair, as the dequant lands them.
                    words = []
                    for c in range_constexpr(kv.CHUNKS):
                        packed = self.mem.fp8(raw[j - j0][c])
                        words.extend([packed[0], packed[1]])
                    v_op = fx.Vector.from_elements(words, dtype=fx.Int32)
                    # Every M-tile reuses the tile's dequantized V.
                    for m in range_constexpr(tiles):
                        outs[m][j] = Gfx1250Gemm.mma(v_op, p_ops[m], outs[m][j], 64)
            final_state = []
            for m in range_constexpr(tiles):
                final_state.extend(next_state[2 * m : 2 * m + 2])
                final_state.extend(outs[m])
            final = yield [*final_state, *s_new, k_next, v_next, page_after]
        if const_expr(t.wave_partials):
            self.store_wave(final, warp, lane16, half, score_scales)
        else:
            self.store(final, warp, lane16, half, tid, score_scales)

    @flyc.jit
    def run_dims(self):
        """Wave dims (one M-tile): wave w scores its own 64 tokens of each
        256-token tile as in ``run``, but dequantizes dim block w of all four
        waves' tokens (``Gfx1250Mxfp4Loader.load_dims``) and runs its 32 dims'
        PV against every wave's P'', exchanged through LDS once a tile. P''
        of wave p is relative to wave p's running maximum, so wave w keeps one
        accumulator per (source wave, dim tile) and rescales it by that wave's
        alpha; the end combines them in registers. Block w has one running S,
        and no wave merges another's outputs."""
        ctx, t = self.ctx, self.t
        tiles = t.m_tiles
        tid = fx.Int32(gpu.thread_id("x"))
        warp = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid // t.WAVE))
        lane = tid % t.WAVE
        lane16, half = lane % 16, lane // 16
        kv_query = fx.Int32(gpu.block_id("y"))
        ctx.kv_h = kv_query // t.query_splits
        positions = t.query_length // t.query_splits
        ctx.query_begin = (kv_query % t.query_splits) * positions
        self.mem.allocate()
        kv = Gfx1250Mxfp4Loader(ctx, warp, lane16, half)
        begin, end = ctx.planned_start, ctx.planned_end
        own_page = kv.page_slot == 0
        q_raw = [self.query_load(m, lane16, half) for m in range_constexpr(tiles)]
        pages = kv.first_tile_pages(begin)
        k_first = kv.load("k", kv.base(own_page.select(pages[0], pages[1])))
        v_first = kv.load_dims([kv.base(pages[0]), kv.base(pages[1])], warp)
        pages_second = kv.tile_pages(fx.min(begin + 1, end - 1))
        fx.rocdl.sched_barrier(0)
        first_upper = (
            ctx.planned_context - t.query_length + ctx.query_begin + fx.Int32(1)
        )
        last_upper = first_upper + (positions - 1)
        q_ops, q_scales, score_scales, uppers = [], [], [], []
        for m in range_constexpr(tiles):
            q_op, q_scale, q_mantissa = self.query_operand(q_raw[m])
            q_ops.append(q_op)
            q_scales.append(q_scale)
            score_scales.append(q_mantissa * fx.Float32(t.softmax_scale * LOG2E))
            position, _ = self.row(m, lane16)
            uppers.append(ctx.planned_context - t.query_length + position + 1)
        scale8 = [
            fx.full(8, score_scales[m], fx.Float32) for m in range_constexpr(tiles)
        ]
        identity_rows = self.identity_rows(lane16, half)
        score_tokens = fx.Vector.from_elements(
            [float(i) for i in range_constexpr(8)], dtype=fx.Float32
        )
        neg_inf = fx.full(8, float("-inf"), fx.Float32)
        block_shift = warp * fx.Int32(8)
        initial = []
        for m in range_constexpr(tiles):
            initial.extend([fx.Float32(float("-inf")), fx.Float32(0.0)])
            # Accumulator 2 p + d: source wave p, dim tile d of block w.
            initial.extend(
                [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range_constexpr(8)]
            )
        initial.append(fx.Int32(0))
        initial.extend([k_first, v_first, pages_second[0], pages_second[1]])
        loads = tiles * self.STATE + 1
        p_shift = fx.full(8, float(self.P_EXP), fx.Float32)
        p_unshift = fx.Float32(2.0**-self.P_EXP)
        for tt_i, state in range(begin, end, 1, init=initial):
            tt = fx.Int32(tt_i)
            buf = tt % 2
            s_prev = fx.Int32(state[tiles * self.STATE])
            k_cur, v_cur = state[loads], state[loads + 1]
            pages_next = [fx.Int32(state[loads + 2]), fx.Int32(state[loads + 3])]
            pages_after = kv.tile_pages(fx.min(tt + 2, end - 1))
            k_base_next = kv.base(own_page.select(pages_next[0], pages_next[1]))
            v_bases_next = [kv.base(pages_next[0]), kv.base(pages_next[1])]
            k_rows = [kv.chunk(k_cur, c) for c in range_constexpr(kv.CHUNKS)]
            scores = [
                [
                    Gfx1250Gemm.mma_mx(
                        k_rows[c][1],
                        q_ops[m],
                        k_rows[c][0],
                        q_scales[m],
                        Gfx1250Gemm.FMT_E4M3,
                    )
                    for c in range_constexpr(kv.CHUNKS)
                ]
                for m in range_constexpr(tiles)
            ]
            k_next = kv.load("k", k_base_next)
            v_next = kv.load_dims(v_bases_next, warp)
            v_lo, v_hi, v_data = [], [], []
            for p in range_constexpr(4):
                lo, hi, data = kv.dims_pack(v_cur, p)
                v_lo.append(lo)
                v_hi.append(hi)
                v_data.append(data)
            first = tt * KV_COMPUTE_BLOCK
            masked = first + KV_COMPUTE_BLOCK > first_upper
            if const_expr(t.sliding_window > 0):
                masked = masked | (first < last_upper - t.sliding_window)
            if masked:
                lane_first = first + warp * self.TILE_TOKENS + half * 8
                for m in range_constexpr(tiles):
                    upper = fx.full(
                        8, (uppers[m] - lane_first).to(fx.Float32), fx.Float32
                    )
                    lower = fx.full(
                        8,
                        (uppers[m] - t.sliding_window - lane_first).to(fx.Float32),
                        fx.Float32,
                    )
                    for c in range_constexpr(kv.CHUNKS):
                        token = score_tokens + fx.full(8, float(16 * c), fx.Float32)
                        visible = token < upper
                        if const_expr(t.sliding_window > 0):
                            visible = visible & (token >= lower)
                        scores[m][c] = visible.select(scores[m][c], neg_inf)
                # V rows past the context: exact zeros with the smallest scale.
                tile_valid = ctx.planned_context - first
                # Tokens before every row's window start count as past the
                # context: their scales would raise S_b for later tokens.
                tile_low = first_upper - t.sliding_window - first
                for p in range_constexpr(4):
                    lo_token = 64 * p + 16 * half + lane16
                    hi_token = lo_token + 32
                    lo_valid = lo_token < tile_valid
                    hi_valid = hi_token < tile_valid
                    if const_expr(t.sliding_window > 0):
                        lo_valid = lo_valid & (lo_token >= tile_low)
                        hi_valid = hi_valid & (hi_token >= tile_low)
                    v_data[p] = fx.Vector.from_elements(
                        [
                            lo_valid.select(fx.Int32(v_data[p][i]), fx.Int32(0))
                            for i in range_constexpr(4)
                        ]
                        + [
                            hi_valid.select(fx.Int32(v_data[p][i]), fx.Int32(0))
                            for i in range_constexpr(4, 8)
                        ],
                        dtype=fx.Int32,
                    )
                    v_lo[p] = lo_valid.select(v_lo[p], fx.Int32(0))
                    v_hi[p] = hi_valid.select(v_hi[p], fx.Int32(0))
            # Block w's scale bytes of the tile's 256 tokens: S follows their
            # largest, and each pack's dequant scale word holds them relative
            # to it (byte q of row r: pack row 16 q + r, see ``load_dims``).
            lo_bytes = [
                (v_lo[p] >> block_shift) & fx.Int32(0xFF) for p in range_constexpr(4)
            ]
            hi_bytes = [
                (v_hi[p] >> block_shift) & fx.Int32(0xFF) for p in range_constexpr(4)
            ]
            tile_s = fx.max(lo_bytes[0], hi_bytes[0])
            for p in range_constexpr(1, 4):
                tile_s = fx.max(tile_s, fx.max(lo_bytes[p], hi_bytes[p]))
            for offset in (1, 2, 4, 8, 16):
                tile_s = fx.max(tile_s, tile_s.shuffle_xor(offset, t.WAVE))
            s_new = fx.max(
                s_prev, fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.as_ir_value(tile_s)))
            )
            s_rescale = self.pow2(s_prev - s_new)
            bias = fx.Int32(127 + self.V_EXP) - s_new
            scale_a = []
            for p in range_constexpr(4):
                lo = fx.max(lo_bytes[p] + bias, fx.Int32(0))
                hi = fx.max(hi_bytes[p] + bias, fx.Int32(0))
                scale_a.append(
                    lo
                    | (lo.shuffle_xor(16, t.WAVE) << fx.Int32(8))
                    | (hi << fx.Int32(16))
                    | (hi.shuffle_xor(16, t.WAVE) << fx.Int32(24))
                )
            next_state = []
            for m in range_constexpr(tiles):
                m_prev = state[m * self.STATE]
                l_prev = state[m * self.STATE + 1]
                m_tile = scores[m][0].reduce(ReductionOp.MAX)
                for c in range_constexpr(1, kv.CHUNKS):
                    m_tile = fx.maxnumf(m_tile, scores[m][c].reduce(ReductionOp.MAX))
                m_tile = fx.maxnumf(m_tile, m_tile.shuffle_xor(16, t.WAVE))
                m_new = fx.maxnumf(m_prev, m_tile)
                safe = fx.Float32(
                    (m_new > fx.Float32(float("-inf"))).select(m_new, fx.Float32(0.0))
                )
                alpha = fx.Float32(
                    fx.exp2((m_prev - safe) * score_scales[m], fastmath="afn")
                )
                safe8 = fx.full(8, safe, fx.Float32)
                probs = [
                    fx.Vector(
                        fx.exp2(
                            fmath.fma(scores[m][c] - safe8, scale8[m], p_shift),
                            fastmath="afn",
                        )
                    )
                    for c in range_constexpr(kv.CHUNKS)
                ]
                tile_sum = probs[0].reduce(ReductionOp.ADD)
                for c in range_constexpr(1, kv.CHUNKS):
                    tile_sum = tile_sum + probs[c].reduce(ReductionOp.ADD)
                l_new = l_prev * alpha + tile_sum * p_unshift
                words = []
                for c in range_constexpr(kv.CHUNKS):
                    packed = self.mem.fp8(probs[c])
                    words.extend([packed[0], packed[1]])
                # Publish P'' and the rows' alpha (both halves hold it).
                self.lds_store_operand(
                    t.dims_p_offset(buf, warp, m),
                    lane,
                    fx.Vector.from_elements(words, dtype=fx.Int32),
                )
                self.mem.store(
                    t.dims_alpha_offset(buf, warp, m) + lane16 * 4, alpha, fx.Float32
                )
                next_state.extend([m_new, l_new])
            # Dequantize block w of the four packs while the other waves catch
            # up: window j of pack p gives its rows 16 (j // 2) + [0, 16) and
            # dim tile j % 2, in the K64 A operand order of chunk j // 2.
            v_ops = []
            for p in range_constexpr(4):
                raw = [
                    Gfx1250Gemm.mma_mx(
                        v_data[p],
                        self.identity_operand(identity_rows, j),
                        scale_a[p],
                        fx.Int32(self.UNIT_SCALES),
                        Gfx1250Gemm.FMT_E2M1,
                    )
                    for j in range_constexpr(8)
                ]
                for d in range_constexpr(2):
                    words = []
                    for q in range_constexpr(4):
                        packed = self.mem.fp8(raw[2 * q + d])
                        words.extend([packed[0], packed[1]])
                    v_ops.append(fx.Vector.from_elements(words, dtype=fx.Int32))
            gpu.barrier()
            final_state = []
            for m in range_constexpr(tiles):
                out = [state[m * self.STATE + 2 + i] for i in range_constexpr(8)]
                p_ops = [
                    self.lds_load_operand(t.dims_p_offset(buf, p, m), lane)
                    for p in range_constexpr(4)
                ]
                alphas = [
                    fx.Float32(
                        self.mem.load(
                            t.dims_alpha_offset(buf, p, m) + lane16 * 4, fx.Float32
                        )[0]
                    )
                    for p in range_constexpr(4)
                ]
                held = s_rescale == fx.Float32(1.0)
                for p in range_constexpr(4):
                    held = held & (alphas[p] == fx.Float32(1.0))
                grew = fx.Int32(fx.rocdl.ballot(T.i32, fx.as_ir_value(~held)))
                if grew != 0:
                    out = [
                        out[i] * fx.full(8, alphas[i // 2] * s_rescale, fx.Float32)
                        for i in range_constexpr(8)
                    ]
                for i in range_constexpr(8):
                    out[i] = Gfx1250Gemm.mma(v_ops[i], p_ops[i // 2], out[i], 64)
                final_state.extend(next_state[2 * m : 2 * m + 2])
                final_state.extend(out)
            final = yield [
                *final_state,
                s_new,
                k_next,
                v_next,
                pages_after[0],
                pages_after[1],
            ]
        self.store_dims(final, warp, lane16, half, score_scales)

    @flyc.jit
    def store_dims(self, final, warp, lane16, half, score_scales):
        """Combine the four source waves' accumulators of this wave's 32 dims
        and store them: final rows, or partials for the reducer or the
        cluster merge, as ``store_rows``."""
        ctx, t = self.ctx, self.t
        tiles = t.m_tiles
        stats = t.dims_stats_offset
        for m in range_constexpr(tiles):
            row_sum = fx.Float32(final[m * self.STATE + 1])
            row_sum = row_sum + row_sum.shuffle_xor(16, t.WAVE)
            stat = stats + ((warp * tiles + m) * 16 + lane16) * 8
            self.mem.store(
                stat, fx.Float32(final[m * self.STATE]) * score_scales[m], fx.Float32
            )
            self.mem.store(stat + 4, row_sum, fx.Float32)
        gpu.barrier()
        if const_expr(t.cluster_merge):
            direct = ctx.task_count == 1
        else:
            direct = fx.Int32(int(t.plan_free)) == 1
        restore = fx.Int32(final[tiles * self.STATE]) - fx.Int32(self.OUT_EXP)
        high = fx.max(restore, fx.Int32(-126))
        restore_lo, restore_hi = self.pow2(restore - high), self.pow2(high)
        for m in range_constexpr(tiles):
            maxima, sums = [], []
            for p in range_constexpr(4):
                stat = stats + ((p * tiles + m) * 16 + lane16) * 8
                pair = self.mem.load(stat, fx.Float32, 2)
                maxima.append(fx.Float32(pair[0]))
                sums.append(fx.Float32(pair[1]))
            row_max = fx.maxnumf(
                fx.maxnumf(maxima[0], maxima[1]), fx.maxnumf(maxima[2], maxima[3])
            )
            safe = fx.Float32(
                (row_max > fx.Float32(float("-inf"))).select(row_max, fx.Float32(0.0))
            )
            weights = [
                fx.Float32(fx.exp2(maxima[p] - safe, fastmath="afn"))
                for p in range_constexpr(4)
            ]
            denom = sums[0] * weights[0]
            for p in range_constexpr(1, 4):
                denom = denom + sums[p] * weights[p]
            inv = fx.Float32(
                (denom > fx.Float32(0.0)).select(
                    fx.Float32(rcp_f32(denom)), fx.Float32(0.0)
                )
            )
            values = []
            for d in range_constexpr(2):
                acc = fx.Vector(final[m * self.STATE + 2 + d]) * fx.full(
                    8, weights[0], fx.Float32
                )
                for p in range_constexpr(1, 4):
                    acc = acc + fx.Vector(
                        final[m * self.STATE + 2 + 2 * p + d]
                    ) * fx.full(8, weights[p], fx.Float32)
                values.append(
                    (
                        (acc * fx.full(8, inv * restore_lo, fx.Float32))
                        * fx.full(8, restore_hi, fx.Float32)
                    ).to(t.q_dtype)
                )
            row = m * 16 + lane16
            stored = (values, row_max, denom, warp * 32 + half * 8)
            if const_expr((m + 1) * 16 <= t.rows):
                self.store_dims_row(stored, row, direct)
            else:
                if row < t.rows:
                    self.store_dims_row(stored, row, direct)

    @flyc.jit
    def store_dims_row(self, stored, row, direct):
        t = self.t
        if const_expr(t.cluster_merge):
            if direct:
                self.store_dims_final(stored, row)
            else:
                self.store_dims_partial(stored, row)
        elif const_expr(t.plan_free):
            self.store_dims_final(stored, row)
        else:
            self.store_dims_partial(stored, row)

    def store_dims_final(self, stored, row):
        ctx, t = self.ctx, self.t
        values, _, _, dim = stored
        position = ctx.query_begin + row // t.query_group_size
        head = ctx.kv_h * t.query_group_size + row % t.query_group_size
        out = fx.add_offset(
            fx.recast_iter(t.q_dtype, ctx.output_ptr),
            (fx.Int64(ctx.planned_seq) * t.query_length + position) * ctx.stride_q_row
            + head * ctx.stride_q_head
            + dim,
        )
        for d in range_constexpr(2):
            fx.ptr_store(values[d], fx.add_offset(out, 16 * d))

    def store_dims_partial(self, stored, row):
        ctx, t = self.ctx, self.t
        values, row_max, denom, dim = stored
        partial = (
            fx.Int64(ctx.kv_h) * fx.Int64(ctx.capacity) + fx.Int64(ctx.task_slot)
        ) * (t.rows * t.query_splits) + (ctx.query_begin * t.query_group_size + row)
        out = fx.add_offset(
            fx.recast_iter(t.q_dtype, ctx.pout_ptr), partial * t.head_dim + dim
        )
        for d in range_constexpr(2):
            fx.ptr_store(values[d], fx.add_offset(out, 16 * d))
        # Every lane of the row stores its (equal) maximum and sum.
        pmax = fx.recast_iter(fx.Float32, ctx.pmax_ptr)
        psum = fx.recast_iter(fx.Float32, ctx.psum_ptr)
        pmax[partial] = row_max * fx.Float32(1.0 / LOG2E)
        psum[partial] = denom

    @flyc.jit
    def run_pairs(self):
        """Wave pairs (64-row CTAs): wave 2 pair + part owns M-tiles 2 pair and
        2 pair + 1 and tokens [64 part, +64) of each 128-token page. Partners
        (0, part) and (1, part) read the same rows: each dequantizes four of the
        eight dim tiles and they swap them through LDS every page."""
        ctx, t = self.ctx, self.t
        tid = fx.Int32(gpu.thread_id("x"))
        warp = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid // t.WAVE))
        lane = tid % t.WAVE
        lane16, half = lane % 16, lane // 16
        kv_query = fx.Int32(gpu.block_id("y"))
        ctx.kv_h = kv_query
        ctx.query_begin = fx.Int32(0)
        self.mem.allocate()
        pair, part = warp // 2, warp % 2
        kv = Gfx1250Mxfp4Loader(ctx, warp, lane16, half)
        kv.pair_rows(part)
        begin, end = ctx.planned_start * 2, ctx.planned_end * 2
        last = end - 1
        own = [pair * 2 + i for i in range_constexpr(2)]
        q_raw = [self.query_load(own[i], lane16, half) for i in range_constexpr(2)]
        base = kv.base(kv.step_page_id(begin))
        k_first = kv.load("k", base)
        v_first = kv.load("v", base)
        page_second = kv.step_page_id(fx.min(begin + 1, last))
        fx.rocdl.sched_barrier(0)
        first_upper = ctx.planned_context - t.query_length + fx.Int32(1)
        last_upper = first_upper + (t.query_length - 1)
        q_ops, q_scales, score_scales, uppers = [], [], [], []
        for i in range_constexpr(2):
            q_op, q_scale, q_mantissa = self.query_operand(q_raw[i])
            q_ops.append(q_op)
            q_scales.append(q_scale)
            score_scales.append(q_mantissa * fx.Float32(t.softmax_scale * LOG2E))
            position, _ = self.row(own[i], lane16)
            uppers.append(ctx.planned_context - t.query_length + position + 1)
        scale8 = [fx.full(8, score_scales[i], fx.Float32) for i in range_constexpr(2)]
        identity_rows = self.identity_rows(lane16, half)
        mine = pair == 0
        idents = [
            mine.select(
                self.identity_operand(identity_rows, jj),
                self.identity_operand(identity_rows, 4 + jj),
            )
            for jj in range_constexpr(4)
        ]
        score_tokens = fx.Vector.from_elements(
            [float(i) for i in range_constexpr(8)], dtype=fx.Float32
        )
        neg_inf = fx.full(8, float("-inf"), fx.Float32)
        zero8 = fx.full(8, 0, fx.Int32)
        initial = []
        for i in range_constexpr(2):
            initial.extend([fx.Float32(float("-inf")), fx.Float32(0.0)])
            initial.extend(
                [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range_constexpr(8)]
            )
        initial.extend([fx.Int32(0)] * self.BLOCKS)
        initial.extend([k_first, v_first, page_second])
        loads = 2 * self.STATE + self.BLOCKS
        p_shift = fx.full(8, float(self.P_EXP), fx.Float32)
        p_unshift = fx.Float32(2.0**-self.P_EXP)
        for st_i, state in range(begin, end, 1, init=initial):
            st = fx.Int32(st_i)
            s_prev = [fx.Int32(state[2 * self.STATE + b]) for b in range_constexpr(4)]
            k_cur, v_cur, page_next = state[loads], state[loads + 1], state[loads + 2]
            page_after = kv.step_page_id(fx.min(st + 2, last))
            base_next = kv.base(page_next)
            k_rows = [kv.chunk(k_cur, c) for c in range_constexpr(kv.CHUNKS)]
            scores = [
                [
                    Gfx1250Gemm.mma_mx(
                        k_rows[c][1],
                        q_ops[i],
                        k_rows[c][0],
                        q_scales[i],
                        Gfx1250Gemm.FMT_E4M3,
                    )
                    for c in range_constexpr(kv.CHUNKS)
                ]
                for i in range_constexpr(2)
            ]
            k_next = kv.load("k", base_next)
            v_next = kv.load("v", base_next)
            v_scales, v_rows = [], []
            for c in range_constexpr(kv.CHUNKS):
                v_scale, v_row = kv.chunk(v_cur, c)
                v_scales.append(v_scale)
                v_rows.append(v_row)
            first = st * 128
            masked = first + 128 > first_upper
            if const_expr(t.sliding_window > 0):
                masked = masked | (first < last_upper - t.sliding_window)
            if masked:
                lane_first = first + part * 64 + half * 8
                for i in range_constexpr(2):
                    upper = fx.full(
                        8, (uppers[i] - lane_first).to(fx.Float32), fx.Float32
                    )
                    lower = fx.full(
                        8,
                        (uppers[i] - t.sliding_window - lane_first).to(fx.Float32),
                        fx.Float32,
                    )
                    for c in range_constexpr(kv.CHUNKS):
                        token = score_tokens + fx.full(8, float(16 * c), fx.Float32)
                        visible = token < upper
                        if const_expr(t.sliding_window > 0):
                            visible = visible & (token >= lower)
                        scores[i][c] = visible.select(scores[i][c], neg_inf)
                tile_valid = ctx.planned_context - first
                # Tokens before every row's window start count as past the
                # context: their scales would raise S_b for later tokens.
                tile_low = first_upper - t.sliding_window - first
                for c in range_constexpr(kv.CHUNKS):
                    v_token = part * 64 + 16 * c + lane16
                    row_valid = v_token < tile_valid
                    if const_expr(t.sliding_window > 0):
                        row_valid = row_valid & (v_token >= tile_low)
                    v_rows[c] = row_valid.select(v_rows[c], zero8)
                    v_scales[c] = row_valid.select(v_scales[c], fx.Int32(0))
            s_new, s_rescale = [], []
            for b in range_constexpr(self.BLOCKS):
                tile_s = self.scale_byte(v_scales[0], b)
                for c in range_constexpr(1, kv.CHUNKS):
                    tile_s = fx.max(tile_s, self.scale_byte(v_scales[c], b))
                for offset in (1, 2, 4, 8):
                    tile_s = fx.max(tile_s, tile_s.shuffle_xor(offset, t.WAVE))
                block_s = fx.max(
                    s_prev[b],
                    fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.as_ir_value(tile_s))),
                )
                s_new.append(block_s)
                s_rescale.append(self.pow2(s_prev[b] - block_s))
            v_relative = [
                self.relative_scales(v_scales[c], s_new)
                for c in range_constexpr(kv.CHUNKS)
            ]
            # Output tiles 0-3 are this pair's dims, 4-7 the partner's.
            tile_rescale = [
                mine.select(s_rescale[k // 2], s_rescale[2 + k // 2])
                for k in range_constexpr(4)
            ] + [
                mine.select(s_rescale[2 + k // 2], s_rescale[k // 2])
                for k in range_constexpr(4)
            ]
            next_state = []
            p_ops, outs = [], []
            for i in range_constexpr(2):
                m_prev = state[i * self.STATE]
                l_prev = state[i * self.STATE + 1]
                out = [state[i * self.STATE + 2 + j] for j in range_constexpr(8)]
                m_tile = scores[i][0].reduce(ReductionOp.MAX)
                for c in range_constexpr(1, kv.CHUNKS):
                    m_tile = fx.maxnumf(m_tile, scores[i][c].reduce(ReductionOp.MAX))
                m_tile = fx.maxnumf(m_tile, m_tile.shuffle_xor(16, t.WAVE))
                m_new = fx.maxnumf(m_prev, m_tile)
                safe = fx.Float32(
                    (m_new > fx.Float32(float("-inf"))).select(m_new, fx.Float32(0.0))
                )
                alpha = fx.Float32(
                    fx.exp2((m_prev - safe) * score_scales[i], fastmath="afn")
                )
                safe8 = fx.full(8, safe, fx.Float32)
                probs = [
                    fx.Vector(
                        fx.exp2(
                            fmath.fma(scores[i][c] - safe8, scale8[i], p_shift),
                            fastmath="afn",
                        )
                    )
                    for c in range_constexpr(kv.CHUNKS)
                ]
                tile_sum = probs[0].reduce(ReductionOp.ADD)
                for c in range_constexpr(1, kv.CHUNKS):
                    tile_sum = tile_sum + probs[c].reduce(ReductionOp.ADD)
                l_new = l_prev * alpha + tile_sum * p_unshift
                words = []
                for c in range_constexpr(kv.CHUNKS):
                    packed = self.mem.fp8(probs[c])
                    words.extend([packed[0], packed[1]])
                p_ops.append(fx.Vector.from_elements(words, dtype=fx.Int32))
                held = alpha == fx.Float32(1.0)
                for b in range_constexpr(self.BLOCKS):
                    held = held & (s_rescale[b] == fx.Float32(1.0))
                grew = fx.Int32(fx.rocdl.ballot(T.i32, fx.as_ir_value(~held)))
                if grew != 0:
                    out = [
                        out[j] * fx.full(8, alpha * tile_rescale[j], fx.Float32)
                        for j in range_constexpr(8)
                    ]
                outs.append(out)
                next_state.extend([m_new, l_new])
            # This pair's four dim tiles of V'', swapped with the partner's.
            buf = st % 2
            own_ops = []
            for jj in range_constexpr(4):
                words = []
                for c in range_constexpr(kv.CHUNKS):
                    packed = self.mem.fp8(
                        Gfx1250Gemm.mma_mx(
                            v_rows[c],
                            idents[jj],
                            v_relative[c],
                            fx.Int32(self.UNIT_SCALES),
                            Gfx1250Gemm.FMT_E2M1,
                        )
                    )
                    words.extend([packed[0], packed[1]])
                own_ops.append(fx.Vector.from_elements(words, dtype=fx.Int32))
                self.lds_store_operand(
                    ((buf * 2 + part) * 8 + pair * 4 + jj) * 1024, lane, own_ops[jj]
                )
            gpu.barrier()
            other_ops = [
                self.lds_load_operand(
                    ((buf * 2 + part) * 8 + (1 - pair) * 4 + jj) * 1024, lane
                )
                for jj in range_constexpr(4)
            ]
            v_ops = own_ops + other_ops
            for j in range_constexpr(8):
                for i in range_constexpr(2):
                    outs[i][j] = Gfx1250Gemm.mma(v_ops[j], p_ops[i], outs[i][j], 64)
            final_state = []
            for i in range_constexpr(2):
                final_state.extend(next_state[2 * i : 2 * i + 2])
                final_state.extend(outs[i])
            final = yield [*final_state, *s_new, k_next, v_next, page_after]
        self.store_pairs(final, warp, lane16, half, tid, score_scales, pair)

    @flyc.jit
    def store_pairs(self, final, warp, lane16, half, tid, score_scales, pair):
        """Merge each pair's two waves (same rows, tokens of opposite page
        halves) through LDS and store the rows like ``store``."""
        ctx, t = self.ctx, self.t
        tiles = t.m_tiles
        stats = t.mxfp4_stats_offset
        mine = pair == 0
        # The swap area overlaps the merge scratch.
        gpu.barrier()
        for i in range_constexpr(2):
            o_row = (warp * 2 + i) * t.MXFP4_O_BYTES + lane16 * (t.MXFP4_O_STRIDE * 4)
            for k in range_constexpr(8):
                j_abs = mine.select(fx.Int32(k), fx.Int32((k + 4) % 8))
                self.mem.store(
                    o_row + (16 * j_abs + 8 * half) * 4,
                    final[i * self.STATE + 2 + k],
                    fx.Float32,
                )
            row_sum = fx.Float32(final[i * self.STATE + 1])
            row_sum = row_sum + row_sum.shuffle_xor(16, t.WAVE)
            m_abs = pair * 2 + i
            if half == 0:
                self.mem.store(
                    stats + ((m_abs * t.NWARP + warp) * 16 + lane16) * 4,
                    fx.Float32(final[i * self.STATE]) * score_scales[i],
                    fx.Float32,
                )
                self.mem.store(
                    stats + (((tiles + m_abs) * t.NWARP + warp) * 16 + lane16) * 4,
                    row_sum,
                    fx.Float32,
                )
        s_slot = stats + 2 * tiles * t.NWARP * 16 * 4
        if tid % t.WAVE == 0:
            self.mem.store(
                s_slot + warp * 16,
                fx.Vector.from_elements(
                    [
                        fx.Int32(final[2 * self.STATE + b])
                        for b in range_constexpr(self.BLOCKS)
                    ],
                    dtype=fx.Int32,
                ),
                fx.Int32,
            )
        gpu.barrier()
        if const_expr(t.cluster_merge):
            direct = ctx.task_count == 1
        else:
            direct = fx.Int32(int(t.plan_free)) == 1
        local, dim = tid // 8, (tid % 8) * 16
        merged = []
        for m in range_constexpr(tiles):
            waves = [2 * (m // 2), 2 * (m // 2) + 1]
            s_waves = [
                fx.Int32(self.mem.load(s_slot + w * 16 + (dim // 32) * 4, fx.Int32)[0])
                for w in waves
            ]
            merged.append(
                self.merge_rows(
                    m, [(w, w * 2 + m % 2) for w in waves], s_waves, local, dim
                )
            )
        self.store_rows(merged, local, dim, direct)

    @flyc.jit
    def store_wave(self, final, warp, lane16, half, score_scales):
        """Each wave's own rows as a partial of the cluster merge (slot NWARP *
        task slot + wave), instead of merging the waves through LDS: no
        workgroup barrier, and the cluster merge's one pass covers both."""
        ctx, t = self.ctx, self.t
        tiles = t.m_tiles
        slot = ctx.task_slot * t.NWARP + warp
        # Dims of block b hold 2**(OUT_EXP - S_b) * sum(P V): restore exactly,
        # the factor above -126 last (subnormal rows round once).
        restore_lo, restore_hi = [], []
        for b in range_constexpr(self.BLOCKS):
            restore = fx.Int32(final[tiles * self.STATE + b]) - fx.Int32(self.OUT_EXP)
            high = fx.max(restore, fx.Int32(-126))
            restore_lo.append(self.pow2(restore - high))
            restore_hi.append(self.pow2(high))
        pout = fx.recast_iter(t.q_dtype, ctx.pout_ptr)
        pmax = fx.recast_iter(fx.Float32, ctx.pmax_ptr)
        psum = fx.recast_iter(fx.Float32, ctx.psum_ptr)
        for m in range_constexpr(tiles):
            row_sum = fx.Float32(final[m * self.STATE + 1])
            row_sum = row_sum + row_sum.shuffle_xor(16, t.WAVE)
            # A row that sees no token stores zeros with no mass.
            inv = fx.Float32(
                (row_sum > fx.Float32(0.0)).select(
                    fx.Float32(rcp_f32(row_sum)), fx.Float32(0.0)
                )
            )
            row = m * 16 + lane16
            partial = (fx.Int64(ctx.kv_h) * fx.Int64(ctx.capacity) + fx.Int64(slot)) * (
                t.rows * t.query_splits
            ) + (ctx.query_begin * t.query_group_size + row)
            values = [
                (
                    (
                        fx.Vector(final[m * self.STATE + 2 + j])
                        * fx.full(8, inv * restore_lo[j // 2], fx.Float32)
                    )
                    * fx.full(8, restore_hi[j // 2], fx.Float32)
                ).to(t.q_dtype)
                for j in range_constexpr(self.DIM_TILES)
            ]
            # The shared reducer and cluster merge read natural-log maxima.
            row_max = (
                fx.Float32(final[m * self.STATE])
                * score_scales[m]
                * fx.Float32(1.0 / LOG2E)
            )
            stored = (values, row_max, row_sum, partial)
            if const_expr((m + 1) * 16 <= t.rows):
                self.store_wave_row(stored, half, pout, pmax, psum)
            else:
                if row < t.rows:
                    self.store_wave_row(stored, half, pout, pmax, psum)

    def store_wave_row(self, stored, half, pout, pmax, psum):
        # Both half-waves hold the row's maximum and sum, so both store them:
        # no exec-mask branch between the rows' stores.
        values, row_max, row_sum, partial = stored
        for j in range_constexpr(self.DIM_TILES):
            fx.ptr_store(
                values[j],
                fx.add_offset(pout, partial * self.t.head_dim + 16 * j + 8 * half),
            )
        pmax[partial] = row_max
        psum[partial] = row_sum

    @flyc.jit
    def store(self, final, warp, lane16, half, tid, score_scales):
        """Merge the four waves' (max, sum, O) through LDS and store the rows:
        final rows without a plan or for a cluster-merged sequence's only task,
        else packed partials for the reducer or the cluster merge."""
        ctx, t = self.ctx, self.t
        tiles = t.m_tiles
        stats = t.mxfp4_stats_offset
        for m in range_constexpr(tiles):
            o_row = (warp * tiles + m) * t.MXFP4_O_BYTES + lane16 * (
                t.MXFP4_O_STRIDE * 4
            )
            for j in range_constexpr(self.DIM_TILES):
                self.mem.store(
                    o_row + (16 * j + 8 * half) * 4,
                    final[m * self.STATE + 2 + j],
                    fx.Float32,
                )
            row_sum = fx.Float32(final[m * self.STATE + 1])
            row_sum = row_sum + row_sum.shuffle_xor(16, t.WAVE)
            if half == 0:
                # Maxima in log2 logit units: rows of the merge below may differ
                # in their score scale.
                self.mem.store(
                    stats + ((m * t.NWARP + warp) * 16 + lane16) * 4,
                    fx.Float32(final[m * self.STATE]) * score_scales[m],
                    fx.Float32,
                )
                self.mem.store(
                    stats + (((tiles + m) * t.NWARP + warp) * 16 + lane16) * 4,
                    row_sum,
                    fx.Float32,
                )
        # The wave's running S_b: dims of block b hold 2**(OUT_EXP - S_b) *
        # sum(P V).
        s_slot = stats + 2 * tiles * t.NWARP * 16 * 4
        if tid % t.WAVE == 0:
            self.mem.store(
                s_slot + warp * 16,
                fx.Vector.from_elements(
                    [
                        fx.Int32(final[tiles * self.STATE + b])
                        for b in range_constexpr(self.BLOCKS)
                    ],
                    dtype=fx.Int32,
                ),
                fx.Int32,
            )
        gpu.barrier()
        if const_expr(t.cluster_merge):
            # A sequence's only task stores its rows; others leave partials for
            # the cluster's merge.
            direct = ctx.task_count == 1
        else:
            direct = fx.Int32(int(t.plan_free)) == 1
        local, dim = tid // 8, (tid % 8) * 16
        # This thread's 16 dims lie in block dim // 32: each wave's S of it.
        s_waves = [
            fx.Int32(self.mem.load(s_slot + w * 16 + (dim // 32) * 4, fx.Int32)[0])
            for w in range_constexpr(t.NWARP)
        ]
        # Every M-tile merges before any stores: the stores' branches would
        # otherwise hold each tile's LDS loads behind the previous tile's
        # stores (G16 x MTP4 wave pairs: four serial ~500-cycle merges).
        merged = [
            self.merge_rows(
                m,
                [(w, w * tiles + m) for w in range_constexpr(t.NWARP)],
                s_waves,
                local,
                dim,
            )
            for m in range_constexpr(tiles)
        ]
        self.store_rows(merged, local, dim, direct)

    def merge_rows(self, m, sources, s_waves, local, dim):
        """Row ``m * 16 + local``, dims [dim, +16), of the (wave, O slot)
        ``sources`` through LDS, whose outputs carry 2**(OUT_EXP - s_waves[i]):
        the q-dtype values, the row's log2 maximum and its denominator."""
        t = self.t
        tiles = t.m_tiles
        stats = t.mxfp4_stats_offset
        s_all = s_waves[0]
        for s_wave in s_waves[1:]:
            s_all = fx.max(s_all, s_wave)
        maxima = [
            fx.Float32(
                self.mem.load(stats + ((m * t.NWARP + w) * 16 + local) * 4, fx.Float32)[
                    0
                ]
            )
            for w, _ in sources
        ]
        sums = [
            fx.Float32(
                self.mem.load(
                    stats + (((tiles + m) * t.NWARP + w) * 16 + local) * 4, fx.Float32
                )[0]
            )
            for w, _ in sources
        ]
        row_max = maxima[0]
        for maximum in maxima[1:]:
            row_max = fx.maxnumf(row_max, maximum)
        safe = fx.Float32(
            (row_max > fx.Float32(float("-inf"))).select(row_max, fx.Float32(0.0))
        )
        denom = fx.Float32(0.0)
        acc = fx.Vector.filled(16, 0.0, fx.Float32)
        for (_, slot), s_wave, maximum, row_sum in zip(sources, s_waves, maxima, sums):
            weight = fx.Float32(fx.exp2(maximum - safe, fastmath="afn"))
            denom = denom + row_sum * weight
            # Each wave's outputs carry its own S: align them to the largest.
            weight = weight * self.pow2(s_wave - s_all)
            acc = acc + self.mem.load(
                slot * t.MXFP4_O_BYTES + (local * t.MXFP4_O_STRIDE + dim) * 4,
                fx.Float32,
                16,
            ) * fx.full(16, weight, fx.Float32)
        # A row's max token has p = 1, so the denominator is a normal f32 when
        # nonzero. A row that sees no token (an MTP position before the
        # context) stores zeros. The 2**(S - OUT_EXP) restore is exact, down to
        # subnormal outputs.
        inv = fx.Float32(
            (denom > fx.Float32(0.0)).select(
                fx.Float32(rcp_f32(denom)), fx.Float32(0.0)
            )
        )
        restore = s_all - fx.Int32(self.OUT_EXP)
        high = fx.max(restore, fx.Int32(-126))
        values = (
            (acc * fx.full(16, inv, fx.Float32))
            * fx.full(16, self.pow2(restore - high), fx.Float32)
            * fx.full(16, self.pow2(high), fx.Float32)
        ).to(t.q_dtype)
        return values, row_max, denom

    @flyc.jit
    def store_rows(self, merged, local, dim, direct):
        """Store ``merge_rows`` results. Only a part-filled M-tile branches on
        its rows, so the stores of full tiles schedule as one block."""
        t = self.t
        for m in range_constexpr(t.m_tiles):
            if const_expr(m * 16 < t.rows):
                row = m * 16 + local
                if const_expr((m + 1) * 16 <= t.rows):
                    self.store_row(merged[m], row, dim, direct)
                else:
                    if row < t.rows:
                        self.store_row(merged[m], row, dim, direct)

    @flyc.jit
    def store_row(self, merged, row, dim, direct):
        """Final rows without a plan or for a cluster-merged sequence's only
        task, else packed partials [KV heads, capacity, query rows, D] with
        natural-log maxima for the reducer or the cluster merge."""
        t = self.t
        if const_expr(t.cluster_merge):
            if direct:
                self.store_final(merged, row, dim)
            else:
                self.store_partial(merged, row, dim)
        elif const_expr(t.plan_free):
            self.store_final(merged, row, dim)
        else:
            self.store_partial(merged, row, dim)

    def store_final(self, merged, row, dim):
        ctx, t = self.ctx, self.t
        position = ctx.query_begin + row // t.query_group_size
        head = ctx.kv_h * t.query_group_size + row % t.query_group_size
        fx.ptr_store(
            merged[0],
            fx.add_offset(
                fx.recast_iter(t.q_dtype, ctx.output_ptr),
                (fx.Int64(ctx.planned_seq) * t.query_length + position)
                * ctx.stride_q_row
                + head * ctx.stride_q_head
                + dim,
            ),
        )

    def store_partial(self, merged, row, dim):
        ctx, t = self.ctx, self.t
        values, row_max, denom = merged
        partial = (
            fx.Int64(ctx.kv_h) * fx.Int64(ctx.capacity) + fx.Int64(ctx.task_slot)
        ) * (t.rows * t.query_splits) + (ctx.query_begin * t.query_group_size + row)
        fx.ptr_store(
            values,
            fx.add_offset(
                fx.recast_iter(t.q_dtype, ctx.pout_ptr), partial * t.head_dim + dim
            ),
        )
        # The row's eight threads all store its (equal) maximum and sum: no
        # exec-mask branch between the rows' stores.
        pmax = fx.recast_iter(fx.Float32, ctx.pmax_ptr)
        psum = fx.recast_iter(fx.Float32, ctx.psum_ptr)
        pmax[partial] = row_max * fx.Float32(1.0 / LOG2E)
        psum[partial] = denom
