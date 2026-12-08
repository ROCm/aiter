# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sage attention quantization producing the inputs of the gfx11 FlyDSL kernel."""

import torch
import triton

from aiter.ops.triton._triton_kernels.quant.sage_quant_gfx11 import (
    _sage_k_colsum_kernel,
    _sage_ksum_kernel,
    _sage_quant_qk_gfx11_kernel,
    _sage_v_transpose_kernel,
)

_LOG2E = 1.4426950408889634
_COLSUM_ROWS = 256
_VT_ROWS = 256
_VT_DC = 64  # d columns per program of the V transpose
_V_DTYPES = (torch.float16, torch.bfloat16)


def sage_v_transposed_gfx11(v: torch.Tensor, block_n: int) -> torch.Tensor:
    """``[batch, kv_heads, head_dim, seq_pad]`` copy of a 16-bit BSHD V for
    ``flydsl_sage_attn_gfx11(..., v_transposed=True)``: ``seq_pad`` is the
    sequence rounded up to a multiple of ``block_n``, the padding is zero."""
    if v.dim() != 4 or v.dtype not in _V_DTYPES:
        raise ValueError("v must be a 4-D f16 / bf16 [batch, seq, kv_heads, head_dim]")
    batch, seq, kv_heads, head_dim = v.shape
    if head_dim & (head_dim - 1):
        raise ValueError(f"head_dim must be a power of two, got {head_dim}")
    seq_pad = (seq + block_n - 1) // block_n * block_n
    v_t = torch.empty(
        (batch, kv_heads, head_dim, seq_pad), dtype=v.dtype, device=v.device
    )
    dc = min(_VT_DC, head_dim)
    _sage_v_transpose_kernel[
        (batch * kv_heads, triton.cdiv(seq_pad, _VT_ROWS), head_dim // dc)
    ](
        v,
        v_t,
        v.stride(0),
        v.stride(2),
        v.stride(1),
        v.stride(3),
        seq,
        seq_pad,
        kv_heads,
        ROWS=_VT_ROWS,
        DC=dc,
        num_warps=8,
    )
    return v_t


def sage_quant_gfx11(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    BLKQ: int,
    BLKK: int,
    sm_scale: float | None = None,
    smooth_k: bool = True,
    v_dtype: torch.dtype | None = None,
    blocks_per_program: int = 4,
    return_lse: bool = False,
    v_transposed: bool = True,
):
    """Quantize Q and K for ``flydsl_sage_attn_gfx11``; V is kept at 16 bits.

    Same scheme as ``sage_quant`` with a 16-bit V (K smoothed by its per-channel
    mean over the sequence, one INT8 scale per ``BLKQ`` query rows and per
    ``BLKK`` key rows, ``sm_scale * log2(e)`` folded into Q), with the mean
    computed as a fixed-order sum and subtracted in fp32 inside the
    quantization kernel, so the outputs are the same on every run.

    Inputs are BSHD ``[batch, seq, heads, head_dim]``. Returns ``(q_int8,
    q_scale, k_int8, k_scale, v16)``: int8 Q and K, fp32 scales ``[batch,
    heads, blocks]``, and V in ``v_dtype`` (default: V's own type when it is
    f16 / bf16, else f16): with ``v_transposed`` as ``[batch, kv_heads,
    head_dim, seq_pad]``, ``seq_pad`` the sequence rounded up to ``BLKK`` and
    zeros in the padding (what the kernel reads with ``v_transposed=True``),
    otherwise as a contiguous BSHD copy. With ``return_lse`` a sixth tensor, fp32
    ``[batch, heads, seq_q]``: ``sm_scale * q . mean(K)`` per row, the term
    that K smoothing takes out of the attention kernel's log-sum-exp (as
    ``sage_quant`` returns it); zero without ``smooth_k``.
    """
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("q, k, v must be 4-D [batch, seq, heads, head_dim]")
    batch, seq_q, heads, head_dim = q.shape
    _, seq_k, kv_heads, head_dim_k = k.shape
    if head_dim_k != head_dim or tuple(v.shape) != (batch, seq_k, kv_heads, head_dim):
        raise ValueError("k and v must share head_dim with q and each other")
    if head_dim & (head_dim - 1):
        raise ValueError(f"head_dim must be a power of two, got {head_dim}")
    if heads % kv_heads:
        raise ValueError(
            f"q heads ({heads}) must be a multiple of kv heads ({kv_heads})"
        )
    if v_dtype is None:
        v_dtype = v.dtype if v.dtype in _V_DTYPES else torch.float16
    if v_dtype not in _V_DTYPES:
        raise ValueError(f"v_dtype must be f16 or bf16, got {v_dtype}")
    if sm_scale is None:
        sm_scale = head_dim**-0.5
    device = q.device
    q_int8 = torch.empty_like(
        q, dtype=torch.int8, memory_format=torch.contiguous_format
    )
    k_int8 = torch.empty_like(
        k, dtype=torch.int8, memory_format=torch.contiguous_format
    )
    num_q_blocks = (seq_q + BLKQ - 1) // BLKQ
    num_k_blocks = (seq_k + BLKK - 1) // BLKK
    q_scale = torch.empty(
        (batch, heads, num_q_blocks), dtype=torch.float32, device=device
    )
    k_scale = torch.empty(
        (batch, kv_heads, num_k_blocks), dtype=torch.float32, device=device
    )
    k_sum = torch.empty((batch, kv_heads, head_dim), dtype=torch.float32, device=device)
    delta_lse = (
        torch.empty((batch, heads, seq_q), dtype=torch.float32, device=device)
        if return_lse
        else q_scale  # not touched without RETURN_LSE
    )
    if smooth_k:
        num_s_blocks = triton.cdiv(seq_k, _COLSUM_ROWS)
        k_partial = torch.empty(
            (batch * kv_heads * num_s_blocks, head_dim),
            dtype=torch.float32,
            device=device,
        )
        _sage_k_colsum_kernel[(batch * kv_heads, num_s_blocks)](
            k,
            k_partial,
            k.stride(0),
            k.stride(2),
            k.stride(1),
            k.stride(3),
            seq_k,
            kv_heads,
            ROWS=_COLSUM_ROWS,
            D=head_dim,
            num_warps=8,
        )
        _sage_ksum_kernel[(batch * kv_heads,)](
            k_partial, k_sum, num_s_blocks, D=head_dim, num_warps=4
        )
    num_k_groups = triton.cdiv(num_k_blocks, blocks_per_program)
    q_tasks = batch * heads * num_q_blocks
    k_tasks = batch * kv_heads * num_k_groups
    _sage_quant_qk_gfx11_kernel[(q_tasks + k_tasks,)](
        q,
        k,
        q_int8,
        k_int8,
        q_scale,
        k_scale,
        delta_lse,
        k_sum,
        q.stride(0),
        q.stride(2),
        q.stride(1),
        q.stride(3),
        q_int8.stride(0),
        q_int8.stride(2),
        q_int8.stride(1),
        q_int8.stride(3),
        k.stride(0),
        k.stride(2),
        k.stride(1),
        k.stride(3),
        k_int8.stride(0),
        k_int8.stride(2),
        k_int8.stride(1),
        k_int8.stride(3),
        seq_q,
        seq_k,
        heads,
        kv_heads,
        heads // kv_heads,
        1.0 / seq_k,
        sm_scale,
        sm_scale * _LOG2E,
        num_q_blocks,
        num_k_groups,
        q_tasks,
        INT8_MAX=torch.iinfo(torch.int8).max,
        D=head_dim,
        BLK_Q=BLKQ,
        BLK_K=BLKK,
        KB=blocks_per_program,
        SMOOTH_K=smooth_k,
        RETURN_LSE=return_lse,
        num_warps=8,
    )
    # V last: its 16-bit copy is written after Q and K were read, so it does not
    # push them out of the cache in front of the quantization kernel.
    if v_transposed:
        v16 = sage_v_transposed_gfx11(v if v.dtype == v_dtype else v.to(v_dtype), BLKK)
    else:
        v16 = (
            v
            if v.dtype == v_dtype and v.is_contiguous()
            else v.to(v_dtype).contiguous()
        )
    if return_lse:
        return q_int8, q_scale, k_int8, k_scale, v16, delta_lse
    return q_int8, q_scale, k_int8, k_scale, v16
