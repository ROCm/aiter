# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# DSV4 sparse-MLA training op: forward (with LSE) + backward (non-atomic).
# Optimised for MI308X (gfx942, 64 KB LDS).

import torch
import triton

from aiter.ops.triton._triton_kernels.attention.sparse_mla_dsv4_train import (
    _FWD_FALLBACK,
    _bwd_dkv_gather_kernel,
    _bwd_dkv_interm_kernel,
    _bwd_dq_store_dp_kernel,
    _bwd_sum_d_sink_kernel,
    _sparse_mla_fwd_kernel,
)
from aiter.ops.triton.utils.tuned_config_utils import get_tuned_kernel_config

_BWD_FALLBACK = triton.Config({"BLOCK_H": 16, "BLOCK_K": 32}, num_warps=4, num_stages=1)


# =====================================================================
# Host-side CSR inverted-topk builder
# =====================================================================


def _build_inverted_topk(indices, num_kv):
    """Build CSR index mapping KV tokens back to (token, rank) pairs.

    Args:
        indices: [N, topk] int32, -1 = invalid
        num_kv:  number of KV tokens

    Returns:
        inv_ptr:  [num_kv + 1] int32, CSR row pointers
        inv_data: [nnz] int32, flat positions (token * topk + rank)
    """
    N, topk = indices.shape
    flat = indices.reshape(-1).long()
    valid = (flat >= 0) & (flat < num_kv)

    positions = torch.arange(N * topk, device=indices.device, dtype=torch.int64)
    valid_pos = positions[valid]
    valid_kv = flat[valid]

    sort_idx = torch.argsort(valid_kv, stable=True)
    inv_data = valid_pos[sort_idx].to(torch.int32)
    sorted_kv = valid_kv[sort_idx]

    counts = torch.zeros(num_kv + 1, device=indices.device, dtype=torch.int32)
    if sorted_kv.numel() > 0:
        counts[1:].scatter_add_(
            0, sorted_kv.int(), torch.ones_like(sorted_kv, dtype=torch.int32)
        )
    inv_ptr = counts.cumsum(0).to(torch.int32)

    return inv_ptr, inv_data


# =====================================================================
# Forward wrapper
# =====================================================================


def sparse_mla_fwd(q, kv, attn_sink, indices, scale=None):
    N, H, D = q.shape
    N_kv = kv.shape[0]
    topk = indices.shape[1]

    if scale is None:
        scale = 1.0 / (D**0.5)

    BLOCK_D = triton.next_power_of_2(D)

    has_sink = attn_sink is not None
    if not has_sink:
        attn_sink = torch.empty(1, device=q.device, dtype=torch.float32)

    out = torch.empty(N, H, D, device=q.device, dtype=q.dtype)
    lse = torch.empty(N, H, device=q.device, dtype=torch.float32)

    fwd_cfg = get_tuned_kernel_config(
        "attention", "SPARSE_MLA_DSV4_TRAIN", "_sparse_mla_fwd_kernel", _FWD_FALLBACK
    )
    BLOCK_H_fwd = fwd_cfg.kwargs["BLOCK_H"]
    BLOCK_K_fwd = fwd_cfg.kwargs["BLOCK_K"]
    grid = (N, triton.cdiv(H, BLOCK_H_fwd))

    _sparse_mla_fwd_kernel[grid](
        q,
        kv,
        indices,
        attn_sink,
        out,
        lse,
        q.stride(0),
        q.stride(1),
        kv.stride(0),
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        indices.stride(0),
        H,
        D,
        N_kv,
        topk,
        scale,
        HAS_ATTN_SINK=has_sink,
        BLOCK_D=BLOCK_D,
        BLOCK_H=BLOCK_H_fwd,
        BLOCK_K=BLOCK_K_fwd,
        num_warps=fwd_cfg.num_warps,
        num_stages=fwd_cfg.num_stages,
    )

    return out, lse


# =====================================================================
# Backward wrapper
# =====================================================================


def sparse_mla_bwd(q, kv, o, do, indices, lse, attn_sink, scale=None, query_chunk=None):
    """Gradients of ``sparse_mla_fwd``, without atomics.

    Args:
        q, o, do: [N, H, D], the queries, the output and its gradient
        kv: [N_kv, D], same dtype as q
        indices: [N, topk] int32, -1 = empty slot
        lse: [N, H] fp32 from ``sparse_mla_fwd``
        attn_sink: [H] or None
        scale: score scale, default 1 / sqrt(D)
        query_chunk: queries per pass, default all N. A smaller value needs less
            memory for the [query_chunk, topk, D] fp32 kv gradients. It changes only
            the rounding of dkv.

    Returns:
        dq [N, H, D], dkv [N_kv, D] and d_sink [H] (None without a sink), all fp32
    """
    N, H, D = q.shape
    if query_chunk is None:
        query_chunk = max(N, 1)
    if query_chunk < 1:
        raise ValueError(f"query_chunk must be positive, got {query_chunk}")

    if scale is None:
        scale = 1.0 / (D**0.5)

    dq = torch.zeros(N, H, D, device=q.device, dtype=torch.float32)
    dkv = torch.zeros(kv.shape[0], D, device=q.device, dtype=torch.float32)
    d_sink_rows = torch.empty(N, H, device=q.device, dtype=torch.float32)

    for start in range(0, N, query_chunk):
        chunk = slice(start, start + query_chunk)
        _sparse_mla_bwd_chunk(
            q[chunk],
            kv,
            o[chunk],
            do[chunk],
            indices[chunk],
            lse[chunk],
            attn_sink,
            scale,
            dq[chunk],
            dkv,
            d_sink_rows[chunk],
        )

    if attn_sink is None:
        return dq, dkv, None
    d_sink = torch.empty(H, device=q.device, dtype=torch.float32)
    _bwd_sum_d_sink_kernel[(H,)](
        d_sink_rows, d_sink, d_sink_rows.stride(0), N, BLOCK_N=64
    )
    return dq, dkv, d_sink


def _sparse_mla_bwd_chunk(
    q, kv, o, do, indices, lse, attn_sink, scale, dq, dkv, d_sink
):
    """Write the dq and d_sink rows of these queries and add their share to dkv."""
    N, H, D = q.shape
    N_kv = kv.shape[0]
    topk = indices.shape[1]

    bwd_cfg = get_tuned_kernel_config(
        "attention", "SPARSE_MLA_DSV4_TRAIN", "_bwd_kernels", _BWD_FALLBACK
    )
    BLOCK_H = bwd_cfg.kwargs["BLOCK_H"]
    BLOCK_K = bwd_cfg.kwargs["BLOCK_K"]
    num_warps = bwd_cfg.num_warps
    BLOCK_D = triton.next_power_of_2(D)

    has_sink = attn_sink is not None
    if not has_sink:
        attn_sink = torch.empty(1, device=q.device, dtype=torch.float32)

    num_hg = triton.cdiv(H, BLOCK_H)

    # Pre-compute delta = sum_d(O * dO) — avoids loading O in the dQ kernel
    delta = (o.float() * do.float()).sum(dim=-1)  # [N, H] fp32

    # P/dP buffers for kernel 2  [N, H, topk]
    p_buf = torch.empty(N, H, topk, device=q.device, dtype=q.dtype)
    dp_buf = torch.empty(N, H, topk, device=q.device, dtype=q.dtype)

    # Kernel 1: dQ + store P/dP — grid (N, num_hg)
    _bwd_dq_store_dp_kernel[(N, num_hg)](
        q,
        kv,
        do,
        indices,
        lse,
        delta,
        attn_sink,
        dq,
        d_sink,
        p_buf,
        dp_buf,
        q.stride(0),
        q.stride(1),
        kv.stride(0),
        do.stride(0),
        do.stride(1),
        indices.stride(0),
        lse.stride(0),
        delta.stride(0),
        d_sink.stride(0),
        dq.stride(0),
        dq.stride(1),
        p_buf.stride(0),
        p_buf.stride(1),
        H,
        D,
        N_kv,
        topk,
        scale,
        HAS_ATTN_SINK=has_sink,
        BLOCK_H=BLOCK_H,
        BLOCK_D=BLOCK_D,
        BLOCK_K=BLOCK_K,
        num_warps=num_warps,
    )

    # Kernel 2: dKV intermediate — grid (N,)
    interm = torch.empty(N, topk, D, device=q.device, dtype=torch.float32)
    _bwd_dkv_interm_kernel[(N,)](
        q,
        do,
        p_buf,
        dp_buf,
        interm,
        q.stride(0),
        q.stride(1),
        do.stride(0),
        do.stride(1),
        p_buf.stride(0),
        p_buf.stride(1),
        interm.stride(0),
        interm.stride(1),
        H,
        D,
        topk,
        BLOCK_H=BLOCK_H,
        BLOCK_D=BLOCK_D,
        BLOCK_K=BLOCK_K,
        NUM_HG=num_hg,
        num_warps=num_warps,
    )

    # CSR gather into dkv
    inv_ptr, inv_data = _build_inverted_topk(indices, N_kv)

    BLOCK_G = 64
    _bwd_dkv_gather_kernel[(N_kv,)](
        interm,
        inv_ptr,
        inv_data,
        dkv,
        interm.stride(0),
        interm.stride(1),
        dkv.stride(0),
        D,
        topk,
        N,
        BLOCK_D=BLOCK_D,
        BLOCK_G=BLOCK_G,
        num_warps=num_warps,
    )


# =====================================================================
# Autograd Function
# =====================================================================


class SparseMLADSV4Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, attn_sink, indices, scale, query_chunk=None):
        out, lse = sparse_mla_fwd(q, kv, attn_sink, indices, scale)
        if attn_sink is None:
            attn_sink = torch.empty(0, device=q.device, dtype=torch.float32)
        ctx.save_for_backward(q, kv, out, indices, lse, attn_sink)
        ctx.scale = scale
        ctx.query_chunk = query_chunk
        return out

    @staticmethod
    def backward(ctx, do):
        q, kv, o, indices, lse, attn_sink = ctx.saved_tensors
        has_sink = attn_sink.numel() > 0

        dq, dkv, d_sink = sparse_mla_bwd(
            q,
            kv,
            o,
            do.contiguous(),
            indices,
            lse,
            attn_sink if has_sink else None,
            ctx.scale,
            ctx.query_chunk,
        )
        return dq.to(q.dtype), dkv.to(kv.dtype), d_sink, None, None, None


def sparse_mla_dsv4_train(q, kv, attn_sink, indices, scale=None, query_chunk=None):
    """DSV4 sparse attention with autograd.

    Each query attends to the kv rows that its row of ``indices`` names, and to the sink.

    Args:
        q: [N, H, D]
        kv: [N_kv, D], each row is both key and value
        attn_sink: [H] logits, not scaled, or None
        indices: [N, topk] int32, -1 = empty slot; a repeated row counts each time
        scale: score scale, default 1 / sqrt(D)
        query_chunk: queries per backward pass, default all N; see ``sparse_mla_bwd``

    Returns:
        [N, H, D] in the dtype of q, 0 for a query with no valid slot
    """
    if query_chunk is not None and query_chunk < 1:
        raise ValueError(f"query_chunk must be positive, got {query_chunk}")
    if scale is None:
        scale = 1.0 / (q.shape[-1] ** 0.5)
    return SparseMLADSV4Function.apply(q, kv, attn_sink, indices, scale, query_chunk)
