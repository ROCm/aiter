# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sage attention quantization producing the inputs of the gfx1201 FlyDSL kernel."""

import torch
import triton

from aiter.ops.triton._triton_kernels.quant.sage_quant_gfx1201 import (
    _sage_colstats_kernel,
    _sage_ksum_kernel,
    _sage_quant_gfx1201_kernel,
)
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()
_LOG2E = 1.4426950408889634


def get_sage_quant_gfx1201_config():
    directory = resolve_config_dir("quant", "SAGE_QUANT_GFX1201", backend="triton")
    return load_config_json(f"{directory}/DEFAULT.json", required=True)


def _dims(t, layout):
    """(batch, seq, heads, head_dim) and the matching strides of ``t``."""
    if layout == "bshd":
        b, s, h, d = t.shape
        sb, ss, sh, sd = t.stride()
    else:
        b, h, s, d = t.shape
        sb, sh, ss, sd = t.stride()
    return (b, s, h, d), (sb, sh, ss, sd)


def sage_quant_gfx1201(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    BLKQ: int,
    BLKK: int,
    sm_scale: float | None = None,
    layout: str = "bshd",
    smooth_k: bool = True,
    v_dtype: torch.dtype = torch.float8_e4m3fn,
    return_lse: bool = False,
):
    """Quantize Q, K, V for ``flydsl_sage_attn_gfx1201``.

    Same scheme as ``sage_quant`` (K smoothed by its per-channel mean over the
    sequence, one INT8 scale per ``BLKQ`` query rows and per ``BLKK`` key
    rows, ``sm_scale * log2(e)`` folded into Q, V scaled per channel to FP8),
    with the smoothing mean and the V scale computed in one pass over K and V
    and the K subtraction done in fp32 inside the quantization kernel. The
    mean is a fixed-order sum, so the outputs are the same on every run.

    Returns ``(q_int8, q_scale, k_int8, k_scale, v_t, v_scale)``: int8 Q and K
    in the input layout, fp32 scales ``[batch, heads, blocks]``, V as fp8
    ``[batch, kv_heads, head_dim, seq_pad]`` with ``seq_pad`` the sequence
    rounded up to ``BLKK`` and zeros in the padding, ``v_scale`` fp32
    ``[batch, kv_heads, head_dim]``. With ``return_lse`` a seventh tensor, fp32
    ``[batch, heads, seq_q]``: ``sm_scale * q . mean(K)`` per row, the term
    that K smoothing takes out of the attention kernel's log-sum-exp (as
    ``sage_quant`` returns it); zero without ``smooth_k``.
    """
    if layout not in ("bshd", "bhsd"):
        raise ValueError(f"layout must be bshd or bhsd, got {layout}")
    if not q.is_cuda or k.device != q.device or v.device != q.device:
        raise ValueError("q, k and v must be on the same GPU")
    if any(
        t.ndim != 4 or min(t.shape) <= 0 or t.shape[0] != q.shape[0] for t in (q, k, v)
    ):
        raise ValueError(
            "q, k and v must be nonempty rank-4 tensors with equal batches"
        )
    if any(n <= 0 or n & (n - 1) for n in (BLKQ, BLKK)):
        raise ValueError("BLKQ and BLKK must be positive powers of two")
    if v_dtype != torch.float8_e4m3fn:
        raise ValueError("V output must use FP8 E4M3")
    _LOGGER.info("SAGE_QUANT_GFX1201: q=%s k=%s layout=%s", q.shape, k.shape, layout)
    config = get_sage_quant_gfx1201_config()
    blocks_per_program = config["quant"]["KB"]
    (batch, seq_q, heads, head_dim), q_strides = _dims(q, layout)
    (_, seq_k, kv_heads, head_dim_k), k_strides = _dims(k, layout)
    (_, seq_v, kv_heads_v, head_dim_v), v_strides = _dims(v, layout)
    if (head_dim_k, head_dim_v) != (head_dim, head_dim) or (kv_heads_v, seq_v) != (
        kv_heads,
        seq_k,
    ):
        raise ValueError("k and v must share head_dim with q and each other")
    if head_dim & (head_dim - 1):
        raise ValueError(f"head_dim must be a power of two, got {head_dim}")
    if heads % kv_heads:
        raise ValueError(
            f"q heads ({heads}) must be a multiple of kv heads ({kv_heads})"
        )
    if sm_scale is None:
        sm_scale = head_dim**-0.5
    device = q.device
    q_int8 = torch.empty_like(
        q, dtype=torch.int8, memory_format=torch.contiguous_format
    )
    k_int8 = torch.empty_like(
        k, dtype=torch.int8, memory_format=torch.contiguous_format
    )
    (_, _, _, _), qo_strides = _dims(q_int8, layout)
    (_, _, _, _), ko_strides = _dims(k_int8, layout)
    num_q_blocks = (seq_q + BLKQ - 1) // BLKQ
    num_k_blocks = (seq_k + BLKK - 1) // BLKK
    seq_pad = num_k_blocks * BLKK
    q_scale = torch.empty(
        (batch, heads, num_q_blocks), dtype=torch.float32, device=device
    )
    k_scale = torch.empty(
        (batch, kv_heads, num_k_blocks), dtype=torch.float32, device=device
    )
    v_t = torch.empty(
        (batch, kv_heads, head_dim, seq_pad), dtype=v_dtype, device=device
    )
    v_scale = torch.empty(
        (batch, kv_heads, head_dim), dtype=torch.float32, device=device
    )
    stats = torch.zeros(
        (2, batch, kv_heads, head_dim), dtype=torch.float32, device=device
    )
    k_sum, v_amax = stats[0], stats[1]
    num_s_blocks = triton.cdiv(seq_k, config["colstats"]["ROWS"])
    k_partial = (
        torch.empty(
            (batch * kv_heads * num_s_blocks, head_dim),
            dtype=torch.float32,
            device=device,
        )
        if smooth_k
        else k_sum  # not touched without SMOOTH_K
    )
    delta_lse = (
        torch.empty((batch, heads, seq_q), dtype=torch.float32, device=device)
        if return_lse
        else q_scale  # not touched without RETURN_LSE
    )

    _sage_colstats_kernel[(batch * kv_heads, num_s_blocks)](
        k,
        v,
        k_partial,
        v_amax,
        *k_strides,
        *v_strides,
        seq_k,
        kv_heads,
        SMOOTH_K=smooth_k,
        D=head_dim,
        **config["colstats"],
    )
    if smooth_k:
        _sage_ksum_kernel[(batch * kv_heads,)](
            k_partial, k_sum, num_s_blocks, D=head_dim, **config["ksum"]
        )
    num_k_groups = triton.cdiv(num_k_blocks, blocks_per_program)
    q_tasks = batch * heads * num_q_blocks
    k_tasks = batch * kv_heads * num_k_groups
    _sage_quant_gfx1201_kernel[(q_tasks + 2 * k_tasks,)](
        q,
        k,
        v,
        q_int8,
        k_int8,
        v_t,
        q_scale,
        k_scale,
        v_scale,
        delta_lse,
        k_sum,
        v_amax,
        *q_strides,
        *qo_strides,
        *k_strides,
        *ko_strides,
        *v_strides,
        seq_q,
        seq_k,
        seq_pad,
        heads,
        kv_heads,
        heads // kv_heads,
        1.0 / seq_k,
        sm_scale,
        sm_scale * _LOG2E,
        num_q_blocks,
        num_k_groups,
        q_tasks,
        k_tasks,
        INT8_MAX=torch.iinfo(torch.int8).max,
        FP8_MAX=torch.finfo(v_dtype).max,
        D=head_dim,
        BLK_Q=BLKQ,
        BLK_K=BLKK,
        SMOOTH_K=smooth_k,
        RETURN_LSE=return_lse,
        **config["quant"],
    )
    if return_lse:
        return q_int8, q_scale, k_int8, k_scale, v_t, v_scale, delta_lse
    return q_int8, q_scale, k_int8, k_scale, v_t, v_scale
