# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""Normalize PA output and store packed partition partials."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import ReductionOp

from ..tensor_shim import buf_base_i64, buf_copy_store, ptr_buf_tensor
from ..utils import rcp_f32
from .op_softmax import PaDecodeSoftmax
from .traits import (
    FP8_KV_DTYPES,
    LOG2E,
    MFMA_MNK,
    MXFP4_P_EXP_SHIFT,
    MXFP4_V_BF16_CHUNK_BYTES,
    WAVE,
)

CPOL_SC1 = 16  # raw buffer cache policy: device scope on gfx950


class PaDecodeEpilogue:
    def __init__(self, ctx, lds):
        self.ctx = ctx
        self.lds = lds
        self.traits = ctx.traits
        # store_lines: values a lane stores at once, two chunks' worth after a swap.
        self.line_elems = self.traits.OP_ELEMS * min(self.traits.VHE_CHUNKS, 2)

    def init_outputs(self):
        self.pmax = fx.recast_iter(fx.Float32, self.ctx.pmax_ptr)
        self.psum = fx.recast_iter(fx.Float32, self.ctx.psum_ptr)
        self.pout = fx.recast_iter(self.traits.OUT_DTYPE, self.ctx.pout_ptr)
        if const_expr(self.traits.buffer_plan_output):
            # Widen before multiplying: packed storage can exceed 2 GiB.
            pout_slot = fx.Int64(self.ctx.kv_h) * fx.Int64(gpu.grid_dim.x) + fx.Int64(
                self.ctx.part
            )
            pout_slot_bytes = self.traits.TOTAL_ROWS * self.traits.head_dim * 2
            pout_base = buf_base_i64(self.ctx.pout_ptr) + pout_slot * fx.Int64(
                pout_slot_bytes
            )
            self.pout_buffer = ptr_buf_tensor(
                pout_base,
                self.traits.OUT_DTYPE,
                n=self.traits.TOTAL_ROWS * self.traits.head_dim,
                unit_elems=self.traits.OP_ELEMS,
                # BF16 views may be only 2-byte aligned, even for 8-byte stores.
                unit_stride=1,
                num_records_bytes=pout_slot_bytes,
            )

    def partial_slot_buffer(self):
        """Buffer view of this CTA's O partial, for ``line_elems``-wide stores.

        Buffer stores take the scope as cache-policy bits; typed global stores
        take one only up to 64 bits. Call it in the epilogue: in the prologue its
        kernel arguments cost a round trip ahead of the first K load.
        """
        slot_elems = self.traits.TOTAL_ROWS * self.traits.head_dim
        return ptr_buf_tensor(
            buf_base_i64(self.ctx.pout_ptr)
            + fx.Int64(self.ctx.partial_slot) * fx.Int64(slot_elems * 2),
            self.traits.OUT_DTYPE,
            n=slot_elems,
            unit_elems=self.line_elems,
            unit_stride=1,
            num_records_bytes=slot_elems * 2,
        )

    @flyc.jit
    def store_lines(self, slot, o_acc, m, o_scale_b, first=0):
        """Store the wave's O partials of M-tile ``m`` (page 1).

        ``o_acc`` holds the wave's head chunks from chunk ``first`` on: whole pairs,
        or the only chunk.

        The wave holds adjacent chunks (``nhd_v_gather``): 128 bytes of each row,
        or less when head-dim splits share the row. Swapping lane rows between
        two chunks leaves a lane 16 contiguous bytes, so a store instruction
        fills 64 bytes of each row instead of 32.
        """
        t = self.traits
        row = m * MFMA_MNK + self.ctx.lane16
        o_norm = [
            (o_acc[i] * o_scale_b).to(t.OUT_DTYPE) for i in range_constexpr(len(o_acc))
        ]
        dim = self.ctx.warp * (t.VHE_CHUNKS * MFMA_MNK)
        if const_expr(t.DIM_SPLITS > 1):
            dim = dim + self.ctx.dim_split * (t.head_dim // t.DIM_SPLITS)
        if const_expr(t.VHE_CHUNKS == 1):
            lane_dim = self.ctx.rgroup * t.OP_ELEMS
            packs = o_norm
        else:
            lane_dim = (self.ctx.rgroup & 1) * MFMA_MNK
            lane_dim = lane_dim + (self.ctx.rgroup >> 1) * self.line_elems
            packs = []
            for k in range_constexpr(0, len(o_acc), 2):
                # Raw v_permlane16_swap: fx has no typed lane-row swap. It halves
                # the stores (4 to 2 an M-tile): one-tile MTP4 runs 1.02-1.04x.
                a = o_norm[k].bitcast(fx.Float32)
                b = o_norm[k + 1].bitcast(fx.Float32)
                pairs = [
                    PaDecodeSoftmax.lane_swap(a[d], b[d], 16)
                    for d in range_constexpr(2)
                ]
                packs.append(
                    fx.Vector.from_elements(
                        [pairs[d][half] for half in range(2) for d in range(2)],
                        dtype=fx.Float32,
                    ).bitcast(t.OUT_DTYPE)
                )
        global_row = self.ctx.query_begin * t.query_group_size + row
        for k, pack in enumerate(packs):
            pair_dim = (first + 2 * k) * MFMA_MNK
            offset = global_row * t.head_dim + dim + pair_dim + lane_dim
            if row < t.CTA_ROWS:
                buf_copy_store(
                    slot,
                    offset,
                    pack,
                    elem=t.OUT_DTYPE,
                    unit_elems=self.line_elems,
                    cache_modifier=CPOL_SC1 if t.DEVICE_SCOPE_PARTIALS else 0,
                )

    def _emit(self, o_norm, sub, global_row):
        if const_expr(self.traits.DIRECT and self.traits.query_length == 1):
            # One task per row: the output has the query's strides.
            head = self.ctx.kv_h * self.traits.query_group_size + global_row
            offset = (
                self.ctx.seq * self.ctx.stride_q_row
                + head * self.ctx.stride_q_head
                + sub * self.traits.OP_ELEMS
            )
            fx.ptr_store(o_norm, fx.add_offset(self.pout, offset))
        elif const_expr(self.traits.DIRECT):
            # Query positions are flattened into the CTA's rows.
            query_pos = global_row // self.traits.query_group_size
            head = self.ctx.kv_h * self.traits.query_group_size + (
                global_row - query_pos * self.traits.query_group_size
            )
            offset = (
                (self.ctx.seq * self.traits.query_length + query_pos)
                * self.ctx.stride_q_row
                + head * self.ctx.stride_q_head
                + sub * self.traits.OP_ELEMS
            )
            fx.ptr_store(o_norm, fx.add_offset(self.pout, offset))
        elif const_expr(self.traits.buffer_plan_output):
            # Row guards keep the full 8-byte store within this slot.
            pout_offset = global_row * self.traits.head_dim + sub * self.traits.OP_ELEMS
            buf_copy_store(
                self.pout_buffer,
                pout_offset,
                o_norm,
                elem=self.traits.OUT_DTYPE,
                unit_elems=self.traits.OP_ELEMS,
                cache_modifier=0,
            )
        else:
            base = self.ctx.partial_slot * self.traits.TOTAL_ROWS + global_row
            pout_offset = base * self.traits.head_dim + sub * self.traits.OP_ELEMS
            fx.ptr_store(o_norm, fx.add_offset(self.pout, pout_offset))

    def output_scale(self, l_row):
        """Factor from a query row's accumulated PV to its output, per element."""
        safe_l = (l_row > self.ctx.ZERO_F).select(l_row, fx.Float32(1.0))
        inv_l = fx.Float32(rcp_f32(safe_l))
        if const_expr(
            self.traits.per_token_kv or self.traits.kv_dtype not in FP8_KV_DTYPES
        ):
            o_scale = inv_l
        else:
            inv_fp8 = fx.Float32(1.0 / self.traits.FP8_MAX)
            o_scale = inv_l * (self.ctx.v_scale_f * inv_fp8)
        return fx.full(self.traits.OP_ELEMS, o_scale, fx.Float32)

    def row_state_pair(self, global_row):
        """Pointer to a query row's (sum, max) pair in this CTA's partial slot.

        ``psum`` holds the pairs of the first half of the rows and ``pmax`` those of
        the second, both with the shape and strides of their plain form. The reducer
        waits for these lines right after the tile wrote them; with one tensor per
        value it read twice as many.
        """
        half = self.traits.TOTAL_ROWS // 2
        first = global_row < half
        base = first.select(
            buf_base_i64(self.ctx.psum_ptr), buf_base_i64(self.ctx.pmax_ptr)
        )
        pair = self.ctx.partial_slot * self.traits.TOTAL_ROWS + 2 * first.select(
            global_row, global_row - half
        )
        # The tensors may be only four-byte aligned.
        pointer = fx.PointerType.get(
            fx.Float32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
        )
        return fx.inttoptr(pointer, base + fx.Int64(pair) * fx.Int64(4))

    @flyc.jit
    def store_row_state(self, m, m_row, l_row):
        """Store the running max and denominator of M-tile ``m`` for the reducer."""
        # Keep pointer writes as SSA operands of the row/warp guards.
        pmax = self.pmax
        psum = self.psum
        row = m * MFMA_MNK + self.ctx.lane16
        global_row = self.ctx.query_begin * self.traits.query_group_size + row
        state_row = row
        if const_expr(self.traits.DIM_SPLITS > 1):
            # Every dim split holds the same max and sum: split 0 stores them.
            state_row = (self.ctx.dim_split == 0).select(row, self.traits.CTA_ROWS)
        if self.ctx.warp == 0 and self.ctx.rgroup == 0:
            base = self.ctx.partial_slot * self.traits.TOTAL_ROWS + global_row
            if state_row < self.traits.CTA_ROWS:
                # The shared reducer expects maxima in natural-log units.
                row_max = m_row * fx.Float32(1.0 / LOG2E)
                scope = {}
                if const_expr(self.traits.DEVICE_SCOPE_PARTIALS):
                    # A monotonic store carries the scope and adds no wait.
                    scope = {
                        "memory_order": fx.AtomicOrdering.Monotonic,
                        "syncscope": fx.rocdl.SyncScope.Agent,
                    }
                if const_expr(self.traits.PAIRED_ROW_STATE):
                    pair = self.row_state_pair(global_row)
                    for i, value in enumerate((l_row, row_max)):
                        fx.generic_store(fx.add_offset(pair, i), value, **scope)
                elif const_expr(self.traits.DEVICE_SCOPE_PARTIALS):
                    for ptr, value in ((pmax, row_max), (psum, l_row)):
                        fx.generic_store(fx.add_offset(ptr, base), value, **scope)
                else:
                    pmax[base] = row_max
                    psum[base] = l_row

    @flyc.jit
    def store(self, o_final):
        slot = None
        if const_expr(self.traits.WHOLE_LINE_PARTIALS):
            slot = self.partial_slot_buffer()
        # Each lane stores four head-dim values for one query row.
        for m in range_constexpr(self.traits.M_TILES):
            # Flat (mtp, gqa) query-row for this lane.
            row = m * MFMA_MNK + self.ctx.lane16
            global_row = self.ctx.query_begin * self.traits.query_group_size + row
            l_row = o_final[self.traits.l_slot(m)]
            o_scale_b = self.output_scale(l_row)

            if const_expr(self.traits.WHOLE_LINE_PARTIALS):
                o_acc = [
                    o_final[self.traits.o_slot(m, vh)]
                    for vh in range_constexpr(self.traits.VHE_CHUNKS)
                ]
                self.store_lines(slot, o_acc, m, o_scale_b)
            for vh in range_constexpr(
                0 if self.traits.WHOLE_LINE_PARTIALS else self.traits.VHE_CHUNKS
            ):
                o_slot = self.traits.o_slot(m, vh)
                o_norm = (o_final[o_slot] * o_scale_b).to(self.traits.OUT_DTYPE)
                head_base = (
                    vh * (self.traits.NWARP * MFMA_MNK)
                    + self.ctx.warp * MFMA_MNK
                    + self.ctx.rgroup * self.traits.OP_ELEMS
                )
                if const_expr(self.traits.DIM_SPLITS > 1):
                    head_base = head_base + self.ctx.dim_split * (
                        self.traits.head_dim // self.traits.DIM_SPLITS
                    )
                sub = head_base // self.traits.OP_ELEMS
                if row < self.traits.CTA_ROWS:
                    self._emit(o_norm, sub, global_row)

            if const_expr(not self.traits.DIRECT):
                self.store_row_state(m, o_final[self.traits.m_slot(m)], l_row)

    @flyc.jit
    def store_mxfp4(self, o_final):
        """MXFP4: each wave holds (max, sum, O over all dims) of its own tokens. One
        barrier publishes them; each of the head x 8-dim threads merges its slice."""
        # Keep pointer writes as SSA operands of the guards (as in ``store``).
        pmax = self.pmax
        psum = self.psum
        l_w = o_final[self.traits.l_slot(0)]
        for sh in (16, 32):
            l_w = l_w + l_w.shuffle_xor(sh, WAVE)  # this lane's tokens -> the wave's
        # The wave's V staging is free: its O goes there, [head][dim] f32.
        o_off = self.traits.sMxfp4VBf16_off + self.ctx.warp * (
            self.traits.NCHUNK * MXFP4_V_BF16_CHUNK_BYTES
        )
        if self.ctx.rgroup == 0:
            self.lds.store_wave(
                self.traits.sLmax_off,
                self.ctx.lane16,
                self.ctx.warp,
                o_final[self.traits.m_slot(0)],
            )
            self.lds.store_wave(
                self.traits.sLsum_off, self.ctx.lane16, self.ctx.warp, l_w
            )
        if self.ctx.lane16 < self.traits.CTA_ROWS:
            for vh in range_constexpr(self.traits.VHE_CHUNKS):
                self.lds.store(
                    o_off
                    + (
                        self.ctx.lane16 * self.traits.head_dim
                        + vh * MFMA_MNK
                        + self.ctx.rgroup * 4
                    )
                    * 4,
                    fx.Float32,
                    o_final[self.traits.o_slot(0, vh)],
                )
        gpu.barrier()
        row = self.ctx.tid // (self.traits.head_dim // 8)
        if row < self.traits.CTA_ROWS:
            dim8 = self.ctx.tid % (self.traits.head_dim // 8)
            ms = self.lds.load_wave(self.traits.sLmax_off, row)
            ls = self.lds.load_wave(self.traits.sLsum_off, row)
            h_max = ms.reduce(ReductionOp.MAX)
            h_safe = (h_max > self.ctx.NEG_INF).select(h_max, self.ctx.ZERO_F)
            wts = [
                fx.Float32(fx.exp2(ms[w] - h_safe))
                for w in range_constexpr(self.traits.NWARP)
            ]
            h_sum = self.ctx.ZERO_F
            o = fx.full(8, 0.0, fx.Float32)
            for w in range_constexpr(self.traits.NWARP):
                h_sum = h_sum + ls[w] * wts[w]
                part = self.lds.load(
                    self.traits.sMxfp4VBf16_off
                    + w * (self.traits.NCHUNK * MXFP4_V_BF16_CHUNK_BYTES)
                    + (row * self.traits.head_dim + dim8 * 8) * 4,
                    fx.Float32,
                    8,
                )
                o = o + part * fx.full(8, wts[w], fx.Float32)
            inv = (h_sum > self.ctx.ZERO_F).select(
                fx.Float32(rcp_f32(h_sum)), self.ctx.ZERO_F
            )
            # O holds PV * 2**-MXFP4_P_EXP_SHIFT (``single_query_tile_mxfp4``): restore
            # it here, after the normalization (the row's max token has p = 1, so
            # h_sum >= 1).
            inv = inv * fx.Float32(2.0**MXFP4_P_EXP_SHIFT)
            o_norm = (o * fx.full(8, inv, fx.Float32)).to(self.traits.OUT_DTYPE)
            global_row = self.ctx.query_begin * self.traits.query_group_size + row
            for half in range_constexpr(2):
                self._emit(
                    fx.Vector.from_elements(
                        [o_norm[half * 4 + i] for i in range_constexpr(4)],
                        dtype=self.traits.OUT_DTYPE,
                    ),
                    dim8 * 2 + half,
                    global_row,
                )
            if const_expr(not self.traits.DIRECT) and dim8 == 0:
                base = self.ctx.partial_slot * self.traits.TOTAL_ROWS + global_row
                # The shared reducer expects maxima in natural-log units.
                pmax[base] = h_max * fx.Float32(1.0 / LOG2E)
                psum[base] = h_sum
