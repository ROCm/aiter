# SPDX-License-Identifier: MIT
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""Split-K combine pass and workspace sizing."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import as_ir_value as as_mlir_value
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.fmha_gfx950.pipeline import (
    _bn64_compact_grid,
    _cu_load,
    _make_ws_rsrc,
    _splitk_ws_row_dwords,
    _store_lse,
)


class DualwaveSplitKCombineContext:
    """Shared per-kernel state for the split-K combine pass."""

    def __init__(
        self,
        traits_or_ctx,
        O=None,
        WS=None,
        batch_size=None,
        seq_len=None,
        stride_o_n=None,
        CuSeqQ=None,
        LSE=None,
        lse_stride_h=None,
    ):
        if isinstance(traits_or_ctx, DualwaveSplitKCombineContext):
            self.__dict__.update(traits_or_ctx.__dict__)
            self.ctx_ref = getattr(traits_or_ctx, "ctx_ref", traits_or_ctx)
            return

        self.ctx_ref = self
        self.traits = traits_or_ctx
        self.O = O
        self.WS = WS
        self.CuSeqQ = CuSeqQ
        self.LSE = LSE
        self.lse_stride_h = lse_stride_h
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.stride_o_n = stride_o_n

    def init_types_and_constants(self):
        self.elem_dtype = fx.BFloat16  # fp8 in, bf16 out
        self.fm_fast = fx.arith.FastMathFlags.fast
        self.c_zero_f = fx.Float32(0.0)
        self.c_zero_v4f32 = fx.full(4, 0.0, fx.Float32)

    def init_runtime_indices(self):
        self.seq_len_v = fx.Index(self.seq_len)
        if const_expr(self.traits.RETURN_LSE):
            self.lse_stride_h_v = fx.Index(self.lse_stride_h)
        self.stride_o_n_v = fx.Index(self.stride_o_n)
        self.batch_size_v = fx.Index(self.batch_size)

    def init_thread_mapping(self, combine_rows_per_block, combine_lanes_per_row):
        """Rows are (token, head) with the head fastest: a token's heads are adjacent in the workspace and in O.

        Token mode (the compact grid) covers every packed token of the batch from grid x alone, so the grid
        depends on total_q only and a captured graph combines every row of a ragged replay; the sequence is
        never needed. Otherwise one sequence per grid y covers seq_len tokens.
        """
        traits = self.traits
        self.token_mode = _bn64_compact_grid(traits)
        self.rows_per_block = combine_rows_per_block
        self.tid = fx.Index(gpu.thread_idx.x)
        self.blk = fx.Int64(fx.block_idx.x)
        self.col = (self.tid % combine_lanes_per_row) * 4
        row_raw = self.blk * combine_rows_per_block + self.tid // combine_lanes_per_row
        threads_in_use = combine_rows_per_block * combine_lanes_per_row
        if const_expr(self.token_mode):
            self.batch_idx = None
            self.row = (self.tid < threads_in_use).select(row_raw, fx.Int64(0))
            self.row_valid = self.tid < threads_in_use
        else:
            self.batch_idx = fx.Int64(fx.block_idx.y)
            rows_per_batch = self.seq_len_v * traits.NUM_HEADS_Q
            self.row = (self.tid < threads_in_use).select(row_raw, rows_per_batch)
            self.row_valid = self.row < rows_per_batch
        self.q_head_idx = self.row % traits.NUM_HEADS_Q
        self.seq_idx = self.row // traits.NUM_HEADS_Q

    def init_workspace(self):
        """One descriptor over the workspace rows this block reads.

        Row (token, split, head) is [HEAD_DIM_V // 2 dwords of O, m, l, marker, spare up to SPLITK_WS_ML_PAD] at
        ((token * splits + split) * Hq + head), token = cu_seqlens_q[b] + r, so the layout depends on total_q only.
        The descriptor starts at the block's first token (ws_tok_rel is relative to it), which keeps byte offsets
        small however large the workspace. Needs init_descriptors first.
        """
        traits = self.traits
        self.ws_row_dwords = _splitk_ws_row_dwords(traits.HEAD_DIM_V)
        seq_row_bytes = (
            traits.NUM_KV_SPLITS * traits.NUM_HEADS_Q * self.ws_row_dwords * 4
        )
        if const_expr(self.token_mode):
            # The block's rows span at most rows_per_block // Hq + 2 tokens.
            span = self.rows_per_block // traits.NUM_HEADS_Q + 2
            self.ws_tok_rel = self.seq_idx - self.tok_base
            nrec_tokens = fx.Index(span)
        else:
            self.ws_tok_rel = self.seq_idx
            nrec_tokens = self.seqlen_q_b
        self.ws_rsrc = _make_ws_rsrc(
            fx.Int64(fx.ptrtoint(fx.get_iter(self.WS))),
            self.tok_base * seq_row_bytes,
            nrec_tokens * seq_row_bytes,
        )
        self.ws_ml_dword = traits.HEAD_DIM_V // 2

    def ws_row(self, split_i):
        traits = self.traits
        return (
            self.ws_tok_rel * traits.NUM_KV_SPLITS + split_i
        ) * traits.NUM_HEADS_Q + self.q_head_idx

    def init_descriptors(self):
        if const_expr(self.token_mode):
            _cuq_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(self.CuSeqQ), fx.make_layout(1, 1)
            )
            _cu_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
            _cu_v1i32 = Vec.make_type(1, fx.Int32)
            traits = self.traits
            # First token of this block's rows (wave-uniform); O and LSE are addressed by absolute token.
            self.tok_base = (self.blk * self.rows_per_block) // traits.NUM_HEADS_Q
            self.q_tok_base = fx.Index(0)
            # Only tokens inside [cu_q[0], cu_q[B]) belong to a sequence.
            tok_lo = _cu_load(_cuq_div, fx.Index(0), _cu_atom, _cu_v1i32)
            tok_hi = _cu_load(_cuq_div, self.batch_size_v, _cu_atom, _cu_v1i32)
            self.row_valid = (
                self.row_valid & (self.seq_idx >= tok_lo) & (self.seq_idx < tok_hi)
            )
            span = self.rows_per_block // traits.NUM_HEADS_Q + 2
            self.o_nrec_bytes = span * self.stride_o_n_v * 2
            self.o_rsrc = buffer_ops.create_buffer_resource_from_addr(
                as_mlir_value(
                    fx.Int64(fx.ptrtoint(fx.get_iter(self.O)))
                    + fx.Int64(self.tok_base * self.stride_o_n_v * 2)
                ),
                num_records_bytes=as_mlir_value(fx.Int64(self.o_nrec_bytes)),
            )
            self.load_atom_64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Int32)
            return
        if const_expr(self.traits.VARLEN):
            _cuq_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(self.CuSeqQ), fx.make_layout(1, 1)
            )
            _cu_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
            _cu_v1i32 = Vec.make_type(1, fx.Int32)
            q_tok_base = _cu_load(_cuq_div, self.batch_idx, _cu_atom, _cu_v1i32)
            q_tok_end = _cu_load(_cuq_div, self.batch_idx + 1, _cu_atom, _cu_v1i32)
            self.q_tok_base = q_tok_base
            self.tok_base = q_tok_base
            self.seqlen_q_b = q_tok_end - q_tok_base
            batch_byte_off = q_tok_base * self.stride_o_n_v * 2
            nrec_bytes = (q_tok_end - q_tok_base) * self.stride_o_n_v * 2
        else:
            self.q_tok_base = self.batch_idx * self.seq_len_v
            self.tok_base = self.q_tok_base
            self.seqlen_q_b = self.seq_len_v
            per_batch_elems = self.seq_len_v * self.stride_o_n_v
            batch_byte_off = self.batch_idx * per_batch_elems * 2
            nrec_bytes = per_batch_elems * 2
        self.o_nrec_bytes = nrec_bytes
        self.o_rsrc = buffer_ops.create_buffer_resource_from_addr(
            as_mlir_value(
                fx.Int64(fx.ptrtoint(fx.get_iter(self.O))) + fx.Int64(batch_byte_off)
            ),
            num_records_bytes=as_mlir_value(fx.Int64(nrec_bytes)),
        )
        self.load_atom_64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Int32)


class DualwaveSplitKCombineHelper(DualwaveSplitKCombineContext):
    def __init__(self, ctx):
        super().__init__(ctx)

    def load_marker(self):
        """Runtime split count of this row: every live split writes it into dword ml+2, and split 0 is always
        live. Rows outside the batch read nothing (masked load returns 0) and reduce nothing.
        """
        # The buffer_loads in this class are scalar runtime-offset loads into the split-KV workspace descriptor.
        # The marker load relies on the masked-load zero for rows outside the batch, so none of them has a
        # layout-tensor form.
        marker = buffer_ops.buffer_load(
            self.ws_rsrc,
            as_mlir_value(
                fx.Int32(self.ws_row(0) * self.ws_row_dwords + self.ws_ml_dword + 2)
            ),
            vec_width=1,
            dtype=T.i32,
            mask=as_mlir_value(self.row_valid),
        )
        return fx.Int32(marker)

    def load_ml(self, split_i):
        ml_idx = self.ws_row(split_i) * self.ws_row_dwords + self.ws_ml_dword
        m_f32 = buffer_ops.buffer_load(
            self.ws_rsrc, as_mlir_value(fx.Int32(ml_idx)), vec_width=1, dtype=T.f32
        )
        l_f32 = buffer_ops.buffer_load(
            self.ws_rsrc, as_mlir_value(fx.Int32(ml_idx + 1)), vec_width=1, dtype=T.f32
        )
        return m_f32, l_f32

    def combine_live_splits(self):
        """Token mode: one online pass over marker trips, so dead splits (>= marker, up to S_cap) cost no loads or math.

        Running max, denominator and accumulator are merged two splits per trip (online_split rescales by
        exp2(m_run - m_new)), so m, l and O are each loaded once. Split order matches the unrolled path, but the
        rescaled sums round differently from its two-pass max-then-accumulate, so results are not bit-identical to it.
        An odd marker's second slot repeats the last split with l = 0, which online_split skips.
        """
        marker = self.load_marker()
        acc0, den0 = self.init_accumulators()

        @flyc.jit
        def _reduce(marker, acc0, den0):
            # Same floor as an empty split's m (nsm_init() == +3e38): the first live split always wins the max.
            m_init = fx.Float32(-3e38)
            res = [m_init.ir_value(), acc0, den0]
            for i, carry in range(
                fx.Int32(0), marker, fx.Int32(2), init=[m_init.ir_value(), acc0, den0]
            ):
                i0 = fx.Int32(i)
                has1 = (i0 + fx.Int32(1)) < marker
                i1 = has1.select(i0 + fx.Int32(1), i0)
                s0 = fx.Int64(i0)
                s1 = fx.Int64(i1)
                m0, l0 = self.load_ml(s0)
                m1, l1 = self.load_ml(s1)
                l1 = has1.select(fx.Float32(l1), fx.Float32(0.0)).ir_value()
                r = self.online_split(carry[0], carry[1], carry[2], s0, m0, l0)
                res = yield list(self.online_split(r[0], r[1], r[2], s1, m1, l1))
            return res[0], res[1], res[2]

        return _reduce(marker, acc0, den0)

    def online_split(self, m_run, acc, den, split_i, m_i, l_i):
        local_o_idx_i = self.ws_row(split_i) * self.ws_row_dwords + self.col // 2

        @flyc.jit
        def _step(m_run, acc, den):
            m_new = fx.maxnumf(fx.Float32(m_run), fx.Float32(m_i))
            if (fx.Float32(l_i) > 0.0) & (fx.Float32(l_i) < float("inf")):
                a = fx.math.exp2(fx.Float32(m_run - m_new), fastmath="afn").ir_value()
                w = fx.math.exp2(fx.Float32(m_i - m_new), fastmath="afn").ir_value()
                wl = w * l_i
                den = den * a + wl
                o2_raw = buffer_ops.buffer_load(
                    self.ws_rsrc,
                    as_mlir_value(fx.Int32(local_o_idx_i)),
                    vec_width=2,
                    dtype=T.i32,
                )
                o4 = Vec(o2_raw, (2,), fx.Int32).bitcast(self.elem_dtype).to(fx.Float32)
                a4 = fx.full(4, fx.Float32(a), fx.Float32)
                w4 = fx.full(4, fx.Float32(wl), fx.Float32)
                acc = acc * a4 + w4 * o4
            return m_new.ir_value(), acc, den

        return _step(m_run, acc, den)

    def load_ml_rows(self):
        m_s = []
        l_s = []
        for i in range_constexpr(self.traits.NUM_KV_SPLITS):
            m_f32, l_f32 = self.load_ml(i)
            m_s.append(m_f32)
            l_s.append(l_f32)
        return m_s, l_s

    def reduce_m_max(self, m_s):
        # Empty splits carry m = -3e38 (nsm_init() == +3e38, see store_bn64_partial), so they never win this max.
        m_max = m_s[0]
        for i in range_constexpr(self.traits.NUM_KV_SPLITS - 1):
            m_max = fx.maxnumf(m_max, m_s[i + 1])
        return m_max

    def init_accumulators(self):
        return as_mlir_value(self.c_zero_v4f32), as_mlir_value(self.c_zero_f)

    def accumulate_split(self, acc, den, split_i, m_i, l_i, m_max):
        local_o_idx_i = self.ws_row(split_i) * self.ws_row_dwords + self.col // 2

        @flyc.jit
        def _accum_split(acc, den):
            # Reject non-finite l too: 0 * inf would turn the row into NaN.
            if (fx.Float32(l_i) > 0.0) & (fx.Float32(l_i) < float("inf")):
                w = fx.math.exp2(fx.Float32(m_i - m_max), fastmath="afn").ir_value()
                wl = w * l_i
                den = den + wl
                o2_raw = buffer_ops.buffer_load(
                    self.ws_rsrc,
                    as_mlir_value(fx.Int32(local_o_idx_i)),
                    vec_width=2,
                    dtype=T.i32,
                )
                o4 = Vec(o2_raw, (2,), fx.Int32).bitcast(self.elem_dtype).to(fx.Float32)
                w4 = fx.full(4, fx.Float32(wl), fx.Float32)
                acc = acc + w4 * o4
            return acc, den

        return _accum_split(acc, den)

    def accumulate_splits(self, m_s, l_s, m_max):
        acc, den = self.init_accumulators()
        for i in range_constexpr(self.traits.NUM_KV_SPLITS):
            acc, den = self.accumulate_split(acc, den, i, m_s[i], l_s[i], m_max)
        return acc, den

    def pack_output(self, acc, den):
        # No stable approximate-reciprocal API at FlyDSL 0.5.0: 1.0 / x lowers to arith.divf (IEEE).
        inv_rcp = rocdl.rcp(T.f32, den)
        inv = (fx.Float32(den) > self.c_zero_f).select(inv_rcp, self.c_zero_f)
        inv4 = fx.full(4, fx.Float32(inv), fx.Float32)
        out4 = Vec(acc * inv4, (4,), fx.Float32)
        lo = rocdl.cvt_pk_bf16_f32(out4[0], out4[1])
        hi = rocdl.cvt_pk_bf16_f32(out4[2], out4[3])
        return Vec.from_elements([lo, hi], fx.Int32)

    def store_lse(self, m_max, den):
        # Without token mode row_valid only bounds seq_idx by max_seqlen_q; varlen batches are shorter.
        in_range = self.row_valid
        if const_expr(self.traits.VARLEN and not self.token_mode):
            in_range = in_range & (self.seq_idx < self.seqlen_q_b)
        _store_lse(self, self.seq_idx, m_max, den, in_range, self.col == 0)

    def store_output(self, o_pack):
        o_tok = self.seq_idx - self.tok_base if self.token_mode else self.seq_idx
        o_global = (
            o_tok * self.stride_o_n_v
            + self.q_head_idx * self.traits.HEAD_DIM_V
            + self.col
        )
        # Out-of-range rows aim past num_records, which the buffer drops.
        o_off = self.row_valid.select(o_global * 2, self.o_nrec_bytes)
        buffer_ops.buffer_store(
            o_pack.ir_value(),
            self.o_rsrc,
            as_mlir_value(fx.Int32(o_off)),
            offset_is_bytes=True,
        )


def dualwave_splitk_workspace_elems(total_q, num_heads, num_kv_splits, head_dim=128):
    """fp32 elements needed for the split-K workspace: one row per (token, split, head).

    A row is the kernel-native 16-bit O partial (two columns per fp32 slot), then SPLITK_WS_ML_PAD elements (m, l, marker, spare)
    (pipeline._splitk_ws_row_dwords). total_q is the packed token count (q.shape[0], or
    batch * seq_len when dense); max_seqlen_q does not enter, so the size is fixed across a graph's replays.
    """
    return total_q * num_kv_splits * num_heads * _splitk_ws_row_dwords(head_dim)
