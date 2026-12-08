# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx11 (RDNA3 / RDNA3.5) Sage attention forward (FlyDSL): INT8 Q K^T, 16-bit P V.

``flydsl_sage_attn_gfx11`` runs on the tensors ``sage_quant`` returns for the
Triton ``fav3_sage`` path on these parts (int8 Q and K with block scales, V
passed through at 16 bits): ``q_scale`` holds one value per ``block_m`` query
rows and ``k_scale`` one per ``block_n`` key rows.
"""

from functools import lru_cache

import torch

from .kernels.sage_attn_gfx11 import (
    LDS_LIMIT_BYTES,
    build_sage_attn_module_gfx11,
    sage_lds_bytes,
)
from .kernels.tensor_shim import current_stream_arg

_V_DTYPES = {torch.float16: "f16", torch.bfloat16: "bf16"}
_MAX_SLICE_BYTES = 2**31  # 32-bit buffer offsets per batch slice


@lru_cache(maxsize=64)
def _get_kernel(
    device_index: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    causal: bool,
    dtype_str: str,
    out_dtype_str: str,
    kv_tail: bool,
    num_waves: int,
    q_block_rows: int,
    block_n: int,
    vt_rows: int,
    head_group: int | None,
    waves_per_eu: int | None,
    return_lse: bool,
    v_transposed: bool,
    double_buffer: bool,
):
    # device_index participates in the cache key: the builder observes the
    # active device.
    return build_sage_attn_module_gfx11(
        num_heads=num_heads,
        head_dim=head_dim,
        causal=causal,
        dtype_str=dtype_str,
        out_dtype_str=out_dtype_str,
        kv_tail=kv_tail,
        num_waves=num_waves,
        q_block_rows=q_block_rows,
        block_n=block_n,
        vt_rows=vt_rows,
        head_group=head_group,
        waves_per_eu=waves_per_eu,
        num_kv_heads=num_kv_heads,
        return_lse=return_lse,
        v_transposed=v_transposed,
        double_buffer=double_buffer,
    )


def flydsl_sage_attn_gfx11(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    block_m: int = 256,
    block_n: int = 32,
    num_waves: int | None = None,
    vt_rows: int | None = None,
    head_group: int | None = None,
    waves_per_eu: int | None = None,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    v_transposed: bool = False,
    double_buffer: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Sage attention forward on gfx11 for pre-quantized inputs.

    Args:
        q, k: int8 ``[batch, seq, heads, head_dim]`` from ``sage_quant`` (K
            smoothed, ``softmax_scale * log2(e)`` folded into Q). K may have
            fewer heads than Q (GQA / MQA).
        q_scale: fp32 ``[batch, heads, ceil(seq_q / block_m)]``.
        k_scale: fp32 ``[batch, kv_heads, ceil(seq_k / block_n)]``.
        v: f16 or bf16 ``[batch, seq_k, kv_heads, head_dim]``, or with
            ``v_transposed`` ``[batch, kv_heads, head_dim, seq_pad]`` where
            ``seq_pad`` is ``seq_k`` rounded up to a multiple of ``block_n``
            and the padding is zero (``sage_quant_gfx11`` builds it).
        causal: causal masking (self-attention only).
        block_m, block_n: the Q scale block and the K scale block (keys per
            tile); they must equal the ``BLKQ`` / ``BLKK`` the scales were
            produced with.
        num_waves: waves per workgroup, 16 query rows each (default
            ``block_m / 16``: one Q scale block per workgroup). ``16 * num_waves``
            and ``block_m`` must divide one another. gfx1151 runs 16 waves at
            head dim 64 with 48 K / V heads and more (see ``fav3_sage``).
        vt_rows: keys packed per LDS write of the V transpose (2, 4, 8;
            default 4 from ``block_n`` 64, else 2).
        head_group: heads walked together in the block order (``None`` = all).
        waves_per_eu: occupancy hint.
        return_lse: also return the fp32 ``[batch, heads, seq_q]`` log-sum-exp
            (natural log) of the scores the kernel saw, that is of the
            smoothed K; ``sage_quant`` returns the term that shifts it back.
        out, lse: optional contiguous output tensors.
        out_dtype: f16 or bf16 output (default: V's type).
        v_transposed: V is given as ``[batch, kv_heads, head_dim, seq_pad]``.
        double_buffer: ping-pong the K / V^T tiles in LDS (one barrier per tile,
            twice the LDS); False fits two workgroups per CU at ``block_n`` 64,
            which measured faster on gfx1100.

    Returns ``out``, or ``(out, lse)`` with ``return_lse``.
    """
    if q.dtype != torch.int8 or k.dtype != torch.int8:
        raise ValueError(f"q and k must be int8, got {q.dtype} / {k.dtype}")
    if v.dtype not in _V_DTYPES:
        raise ValueError(f"v must be f16 or bf16, got {v.dtype}")
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("q, k, v must be 4-D [batch, seq, heads, head_dim]")
    batch, seq_q, heads, head_dim = q.shape
    _, seq_k, heads_k, head_dim_k = k.shape
    if v_transposed:
        v_expected = (batch, heads_k, head_dim, v.shape[-1])
    else:
        v_expected = (batch, seq_k, heads_k, head_dim)
    if head_dim_k != head_dim or heads % heads_k != 0 or tuple(v.shape) != v_expected:
        raise ValueError(
            "k must share q's head_dim with a head count dividing q's, and v "
            f"must be {v_expected}: q={tuple(q.shape)} k={tuple(k.shape)} "
            f"v={tuple(v.shape)}"
        )
    if head_dim % 16 != 0 or head_dim < 16:
        raise ValueError(f"head_dim must be a multiple of 16, got {head_dim}")
    if seq_q < 1 or seq_k < 1:
        raise ValueError("seq_q and seq_k must be at least 1")
    if block_m % 16 != 0 or not 16 <= block_m <= 512 or block_n % 16 != 0:
        raise ValueError(
            f"block_m must be a multiple of 16 in [16, 512] and block_n a "
            f"multiple of 16, got {block_m} / {block_n}"
        )
    if num_waves is None:
        num_waves = block_m // 16
    rows = 16 * num_waves
    if not 16 <= rows <= 512 or (rows % block_m and block_m % rows):
        raise ValueError(
            f"num_waves must give a workgroup of 16 to 512 rows that divides or is "
            f"a multiple of block_m ({block_m}), got {num_waves}"
        )
    if vt_rows is None:
        vt_rows = 4 if block_n >= 64 else 2
    if vt_rows not in (2, 4, 8) or block_n % vt_rows != 0:
        raise ValueError(f"vt_rows must be 2, 4 or 8 and divide block_n, got {vt_rows}")
    num_q_blocks = (seq_q + block_m - 1) // block_m
    num_k_blocks = (seq_k + block_n - 1) // block_n
    expected = {
        "q_scale": (q_scale, (batch, heads, num_q_blocks)),
        "k_scale": (k_scale, (batch, heads_k, num_k_blocks)),
    }
    for name, (t, shape) in expected.items():
        if tuple(t.shape) != shape or t.dtype != torch.float32:
            raise ValueError(
                f"{name} must be fp32 {shape}, got {t.dtype} {tuple(t.shape)}"
            )
    for name, t in (
        ("q", q),
        ("k", k),
        ("v", v),
        ("q_scale", q_scale),
        ("k_scale", k_scale),
    ):
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if causal and seq_q != seq_k:
        raise ValueError("causal cross-attention is not supported")
    if v_transposed and (v.shape[-1] < seq_k or v.shape[-1] % block_n != 0):
        raise ValueError(
            f"transposed v rows must hold seq_k ({seq_k}) tokens padded to a "
            f"multiple of block_n ({block_n}), got {v.shape[-1]}"
        )
    if (
        max(seq_q * heads * head_dim, seq_k * heads_k * head_dim * 2)
        >= _MAX_SLICE_BYTES
    ):
        raise ValueError("a batch slice of q / k / v / out must stay below 2 GiB")
    if sage_lds_bytes(head_dim, block_n, False) > LDS_LIMIT_BYTES:
        raise ValueError(f"block_n {block_n} with head_dim {head_dim} exceeds the LDS")
    if out_dtype is None:
        out_dtype = v.dtype
    if out_dtype not in _V_DTYPES:
        raise ValueError(f"out_dtype must be f16 or bf16, got {out_dtype}")
    if out is None:
        out = torch.empty(q.shape, dtype=out_dtype, device=q.device)
    elif (
        tuple(out.shape) != tuple(q.shape)
        or out.dtype != out_dtype
        or not out.is_contiguous()
    ):
        raise ValueError("out must be a contiguous tensor of q's shape and out_dtype")
    if return_lse:
        lse_shape = (batch, heads, seq_q)
        if lse is None:
            lse = torch.empty(lse_shape, dtype=torch.float32, device=q.device)
        elif (
            tuple(lse.shape) != lse_shape
            or lse.dtype != torch.float32
            or not lse.is_contiguous()
        ):
            raise ValueError(f"lse must be a contiguous fp32 tensor of {lse_shape}")

    exe = _get_kernel(
        q.device.index if q.device.index is not None else torch.cuda.current_device(),
        heads,
        heads_k,
        head_dim,
        causal,
        _V_DTYPES[v.dtype],
        _V_DTYPES[out_dtype],
        seq_k % block_n != 0,
        num_waves,
        block_m,
        block_n,
        vt_rows,
        head_group,
        waves_per_eu,
        return_lse,
        v_transposed,
        double_buffer,
    )
    exe(
        q,
        k,
        v,
        out,
        q_scale,
        k_scale,
        batch,
        seq_q,
        seq_k,
        stream=current_stream_arg(q.device),
        lse=lse if return_lse else None,
        v_t_row_len=v.shape[-1] if v_transposed else None,
    )
    return (out, lse) if return_lse else out
