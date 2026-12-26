# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""Per-CTA operands, thread ownership and partition bounds for PA decode.

Initialization stays explicit so the pipeline controls the order of global loads.
Loop-carried softmax and output values are passed as SSA values, not stored here.
"""

import flydsl.expr as fx
from flydsl.expr import arith, const_expr, gpu, range_constexpr

from .traits import FP8_KV_DTYPES, LOG2E, MFMA_MNK, WAVE


def xcd_query_ids(traits):
    """This CTA's (slot, KV head * query split) under XCD_QUERY_REMAP, else None.

    The slot-major launch numbers CTA ``slot + kv_query * slots``; CTA ``L``
    runs on XCD ``L % X`` as that XCD's ``L // X``-th. Reading that rank as
    (task group, query split) runs the splits of task ``u`` back to back on
    XCD ``u % X``. It is a permutation of the grid only while X divides the
    task count (slots * KV heads); other grids keep their launch ids.
    """
    xcds = traits.XCD_QUERY_REMAP
    if const_expr(not xcds):
        return None
    qs = traits.query_splits
    slot = fx.Int32(gpu.block_id("x"))
    kv_query = fx.Int32(gpu.block_id("y"))
    slots = fx.Int32(gpu.grid_dim.x)
    linear = slot + kv_query * slots
    rank = linear // xcds
    task = rank // qs * xcds + linear % xcds
    remap = (slots * (fx.Int32(gpu.grid_dim.y) // qs)) % xcds == 0
    # The division by the slot count lowers to VALU: keep the uniform ids in
    # SGPRs, as the launch ids are, so they add no VGPR pressure.
    return tuple(
        fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, remap.select(a, b)))
        for a, b in (
            (task % slots, slot),
            (task // slots * qs + rank % qs, kv_query),
        )
    )


class PaDecodeContext:
    def __init__(
        self,
        traits,
        shared_storage,
        pmax_ptr,
        psum_ptr,
        pout_ptr,
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr,
        key_scale_ptr,
        value_scale_ptr,
        max_blocks_per_seq,
        stride_ks_block,
        stride_ks_head,
        stride_q_row,
        stride_q_head,
        num_sequences,
        planned_seq,
        planned_start,
        planned_end,
        planned_context,
        *,
        stride_k_block=None,
        stride_k_token=None,
        stride_k_head=None,
        stride_v_block=None,
        stride_v_token=None,
        stride_v_head=None,
    ):
        self.traits = traits
        self.shared_storage = shared_storage
        self.pmax_ptr = pmax_ptr
        self.psum_ptr = psum_ptr
        self.pout_ptr = pout_ptr
        self.query_ptr = query_ptr
        self.key_cache_ptr = key_cache_ptr
        self.value_cache_ptr = value_cache_ptr
        self.block_tables_ptr = block_tables_ptr
        self.key_scale_ptr = key_scale_ptr
        self.value_scale_ptr = value_scale_ptr
        self.max_blocks_per_seq = max_blocks_per_seq
        self.stride_ks_block = stride_ks_block
        self.stride_ks_head = stride_ks_head
        self.stride_q_row = stride_q_row
        self.stride_q_head = stride_q_head
        self.stride_k_block = stride_k_block
        self.stride_k_token = stride_k_token
        self.stride_k_head = stride_k_head
        self.stride_v_block = stride_v_block
        self.stride_v_token = stride_v_token
        self.stride_v_head = stride_v_head
        self.num_sequences = num_sequences
        self.planned_seq = planned_seq
        self.planned_start = planned_start
        self.planned_end = planned_end
        self.planned_context = planned_context

    def init_thread_mapping(self):
        """Resolve the physical grid to a sequence, KV head and partial slot."""
        self.tid = fx.Int32(gpu.thread_id("x"))
        self.group = None
        if const_expr(self.traits.DUAL_GROUP):
            # Two four-wave groups: everything below works on the group-local
            # thread id; ``group`` picks the tile parity and the LDS copy.
            self.group = self.tid // self.traits.BLOCK_THREADS
            self.tid = self.tid - self.group * self.traits.BLOCK_THREADS
        self.warp = self.tid // WAVE  # 0..NWARP-1
        self.lane = self.tid - self.warp * WAVE  # 0..63
        self.seq = self.planned_seq
        # A split-major grid puts (KV head, query split) on x, the slot on y.
        qx, px = ("x", "y") if self.traits.SPLIT_MAJOR else ("y", "x")
        remap = xcd_query_ids(self.traits)
        self.kv_query = fx.Int32(gpu.block_id(qx)) if remap is None else remap[1]
        self.kv_h = self.kv_query // self.traits.query_splits
        self.query_begin = (
            self.kv_query % self.traits.query_splits
        ) * self.traits.QUERIES_PER_CTA
        self.n_kv = fx.Int32(getattr(gpu.grid_dim, qx)) // self.traits.query_splits
        self.part = fx.Int32(gpu.block_id(px)) if remap is None else remap[0]
        self.partial_slot = self.kv_h * fx.Int32(getattr(gpu.grid_dim, px)) + self.part

    def init_query_mapping(self):
        self.rgroup = (
            self.lane // MFMA_MNK
        )  # 0..3: quarter-wave (paired with warp -> query row)
        self.lane16 = (
            self.lane - self.rgroup * MFMA_MNK
        )  # 0..15: this row's head-dim chunk index
        self.qh_local = (
            self.warp * 4 + self.rgroup
        )  # 0..15: this thread's query row within an M-tile

    def init_context_length(self):
        self.context_len = self.planned_context

    def init_partition_bounds(self):
        self.num_pages = (
            self.context_len + self.traits.block_size - 1
        ) // self.traits.block_size  # pages this sequence really owns
        self.part_start = self.planned_start
        self.part_end = self.planned_end
        if const_expr(self.traits.DUAL_GROUP):
            # Group g walks tiles planned_start + g, + 2, ...; both groups run
            # the same iteration count (group 1's last may lie past the task,
            # fully masked) so their CTA barriers pair up.
            self.dual_iters = (self.planned_end - self.planned_start + 1) // 2
            self.part_start = self.planned_start + self.group

    def init_scales(self, key_scale, value_scale):
        if const_expr(
            self.traits.per_token_kv or self.traits.kv_dtype not in FP8_KV_DTYPES
        ):
            self.scale_qk = fx.Float32(self.traits.softmax_scale * LOG2E)
        else:
            self.scale_qk = fx.Float32(self.traits.softmax_scale * LOG2E) * fx.Float32(
                key_scale
            )
            self.v_scale_f = fx.Float32(value_scale)
        self.NEG_INF = fx.Float32(float("-inf"))
        self.ZERO_F = fx.Float32(0.0)
        # Finite or -inf scores permit nnan's bare max instructions.
        # Do not set ninf: -inf is the mask sentinel.
        self.fm_nnan = arith.FastMathFlags.nnan

    def init_causal_offsets(self):
        # Distance to the newest query keeps causal bounds tile-relative.
        # It also places the window's left edge, which is the same for both modes.
        zero = [0 for _m in range_constexpr(self.traits.M_TILES)]
        if const_expr(not self.traits.causal and self.traits.sliding_window == 0):
            # Every query row of a non-causal block sees the whole context.
            self.causal_offset = zero
        elif const_expr(self.traits.QUERIES_PER_CTA == 1):
            self.causal_offset = [
                self.traits.query_length - 1 - self.query_begin
                for _m in range_constexpr(self.traits.M_TILES)
            ]
        else:
            self.causal_offset = [
                self.traits.query_length
                - 1
                - self.query_begin
                - (m * MFMA_MNK + self.lane16) // self.traits.query_group_size
                for m in range_constexpr(self.traits.M_TILES)
            ]
            if const_expr(self.traits.CTA_ROWS % MFMA_MNK != 0):
                # Padded rows still need nonnegative causal offsets.
                self.causal_offset = [
                    (offset > 0).select(offset, 0) for offset in self.causal_offset
                ]
        # A non-causal window reaches W - 1 keys past each row, so it ends at the
        # context unless the block is longer than the window.
        if const_expr(self.traits.causal):
            self.upper_offset = self.causal_offset
        elif const_expr(0 < self.traits.sliding_window < self.traits.query_length):
            reach = self.traits.sliding_window - 1
            self.upper_offset = [
                (offset > reach).select(offset - reach, 0)
                for offset in self.causal_offset
            ]
        else:
            self.upper_offset = zero
