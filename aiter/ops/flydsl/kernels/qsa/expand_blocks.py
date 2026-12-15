# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL block-to-token expand for the QSA indexer.

``build_qsa_expand_module`` turns each row's selected block ids into token
ids, then appends the causal tail. It writes the same tensor as the Triton
``qsa_expand_block_indices``, column for column, including the ``-1``
padding. Host dispatch lives in ``aiter.ops.flydsl.qsa_paged``.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import Int32, range_constexpr

from aiter.ops.flydsl.kernels.kernels_common import div_nonneg, kernel_signature

EXPAND_THREADS = 256
# Most steps one launch unrolls: rows up to EXPAND_THREADS * EXPAND_MAX_STEPS
# columns. The Flash-Next width, 2051, is 9 steps.
EXPAND_MAX_STEPS = 16


def build_qsa_expand_module(compress_ratio: int, steps: int):
    """Build the expand kernel, ``steps * 256`` columns per workgroup.

    The grid is (rows, column chunks of that width). A row of ``out_cols`` columns is ``history_end``
    history columns, ``-1`` where the selected block is missing or past the
    causal bound, then the incomplete tail block's tokens, then ``-1``. Step
    ``s`` of thread ``t`` writes column ``s * 256 + t``, so every store of a
    wave is one contiguous run. The block-id loads of every step are issued
    first: their index does not depend on the row's request and context, so
    they overlap that two-load chain, and the stores all follow.
    """
    if compress_ratio < 1:
        raise ValueError(f"compress_ratio must be positive, got {compress_ratio}")
    if not 1 <= steps <= EXPAND_MAX_STEPS:
        raise ValueError(f"steps must be 1..{EXPAND_MAX_STEPS}, got {steps}")
    ratio = Int32(compress_ratio)

    @flyc.kernel(
        name="qsa_expand_block_ids_"
        + kernel_signature(r=compress_ratio, blk=EXPAND_THREADS, s=steps),
        known_block_size=[EXPAND_THREADS, 1, 1],
    )
    def qsa_expand_block_ids_kernel(
        groups: fx.Tensor,
        context_lens: fx.Tensor,
        positions: fx.Tensor,
        requests: fx.Tensor,
        out: fx.Tensor,
        n_req: Int32,
        n_groups: Int32,
        out_cols: Int32,
    ):
        row = fx.block_idx.x
        chunk_col = fx.block_idx.y * Int32(steps * EXPAND_THREADS)
        tid = fx.thread_idx.x
        zero = Int32(0)
        one = Int32(1)
        neg_one = Int32(-1)
        cols = []
        loaded = []
        for step in range_constexpr(steps):
            col = chunk_col + Int32(step * EXPAND_THREADS) + tid
            # The index is clamped into the row; only a history column uses it.
            group_idx = fx.min(div_nonneg(col, ratio), n_groups - one)
            cols.append((col, group_idx))
            loaded.append(groups[row, group_idx])
        req = requests[row]
        valid_req = (req >= zero) & (req < n_req)
        context = valid_req.select(context_lens[valid_req.select(req, zero)], zero)
        pos = positions[row]
        length = (valid_req & (pos >= zero) & (pos < context)).select(pos + one, zero)
        full_groups = div_nonneg(length, ratio)
        tail_start = full_groups * ratio
        history_end = fx.min(full_groups, n_groups) * ratio
        tail_len = length - tail_start
        for step in range_constexpr(steps):
            col, group_idx = cols[step]
            group = loaded[step]
            token = group * ratio + (col - group_idx * ratio)
            history = ((group >= zero) & (group < full_groups)).select(token, neg_one)
            tail_off = col - history_end
            tail = ((tail_off >= zero) & (tail_off < tail_len)).select(
                tail_start + tail_off, neg_one
            )
            if col < out_cols:
                out[row, col] = (col < history_end).select(history, tail)

    @flyc.jit
    def launch_qsa_expand_block_ids(
        groups: fx.Tensor,
        context_lens: fx.Tensor,
        positions: fx.Tensor,
        requests: fx.Tensor,
        out: fx.Tensor,
        n_req: Int32,
        n_groups: Int32,
        out_cols: Int32,
        rows: Int32,
        chunks: Int32,
        stream: fx.Stream,
    ):
        qsa_expand_block_ids_kernel(
            groups,
            context_lens,
            positions,
            requests,
            out,
            n_req,
            n_groups,
            out_cols,
        ).launch(
            grid=(rows, chunks, 1),
            block=(EXPAND_THREADS, 1, 1),
            stream=stream,
        )

    return launch_qsa_expand_block_ids
