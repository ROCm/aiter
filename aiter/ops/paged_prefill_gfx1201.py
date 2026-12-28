# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Causal paged prefill attention for gfx1201 (RDNA4) as a HIP kernel."""

from __future__ import annotations

import functools
import math

import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_gfx_runtime_for_device
from .unified_attention import _hip_output_rows_disjoint

__all__ = ["paged_prefill_gfx1201", "paged_prefill_gfx1201_supported"]

HEAD_SIZE = 128
_KV_TILE_SIZE = 32


@compile_ops(
    "module_paged_prefill_gfx1201",
    fc_name="paged_prefill_gfx1201_fwd",
    develop=True,
)
def _paged_prefill_gfx1201_fwd(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    out: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    block_table: Tensor,
    softmax_scale: float,
    q_scale: float,
) -> None: ...


@compile_ops(
    "module_paged_prefill_gfx1201",
    fc_name="paged_prefill_gfx1201_dequant_kv",
    develop=True,
)
def _paged_prefill_gfx1201_dequant_kv(
    k_cache: Tensor,
    v_cache: Tensor,
    k_scale: Tensor,
    v_scale: Tensor,
    k_out: Tensor,
    v_out: Tensor,
) -> None: ...


@functools.cache
def _is_gfx1201(device: int) -> bool:
    return (
        torch.version.hip is not None
        and get_gfx_runtime_for_device(device) == "gfx1201"
    )


def _rows_aligned(tensor: Tensor) -> bool:
    return (
        tensor.data_ptr() % 16 == 0
        and tensor.stride(-3) % 8 == 0
        and tensor.stride(-2) % 8 == 0
    )


def _cache_layout_supported(cache: Tensor) -> bool:
    if cache.stride(-1) != 1:
        return False
    if cache.dtype == torch.int8:
        return True
    tile_span = (_KV_TILE_SIZE - 1) * cache.stride(1) + HEAD_SIZE
    return (
        _rows_aligned(cache)
        and cache.stride(0) % 8 == 0
        and tile_span * cache.element_size() < 1 << 31
    )


def paged_prefill_gfx1201_supported(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    *,
    out: Tensor | None = None,
    causal: bool = True,
    softmax_scale: float | None = None,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
) -> bool:
    """Return True if paged_prefill_gfx1201 accepts these tensors and options.

    Q is BF16 or INT8, K/V caches BF16 or INT8 [blocks, page, kv_heads, 128] views with
    a unit last stride and a power-of-two page of at least 32; causal only, no window
    or softcap; a positive finite softmax_scale (None selects the default). Q and both
    caches must be on the same gfx1201 GPU. A supplied BF16 ``out`` must match Q's
    shape and device and have non-overlapping rows. A nonempty Q requires at least
    one physical cache page. Q, out and BF16 caches must meet the HIP row alignment rules.
    """
    if not (
        q.is_cuda
        and q.device == k_cache.device == v_cache.device
        and torch.cuda.is_available()
        and _is_gfx1201(q.device.index or 0)
    ):
        return False
    page = k_cache.shape[1] if k_cache.dim() == 4 else 0
    return (
        causal
        and tuple(window_size) == (-1, -1)
        and not softcap
        and (softmax_scale is None or 0.0 < float(softmax_scale) < math.inf)
        and q.dim() == 3
        and q.shape[-1] == HEAD_SIZE
        and q.dtype in (torch.bfloat16, torch.int8)
        and q.stride(-1) == 1
        and _rows_aligned(q)
        and (
            out is None
            or (
                out.shape == q.shape
                and out.dtype == torch.bfloat16
                and out.device == q.device
                and out.stride(-1) == 1
                and _rows_aligned(out)
                and _hip_output_rows_disjoint(out)
            )
        )
        and k_cache.dim() == 4
        and (k_cache.size(0) > 0 or q.numel() == 0)
        and v_cache.shape == k_cache.shape
        and k_cache.shape[-1] == HEAD_SIZE
        and k_cache.dtype == v_cache.dtype
        and k_cache.dtype in (torch.bfloat16, torch.int8)
        and _cache_layout_supported(k_cache)
        and _cache_layout_supported(v_cache)
        and page >= _KV_TILE_SIZE
        and page & (page - 1) == 0
        and k_cache.shape[2] > 0
        and q.shape[1] % k_cache.shape[2] == 0
    )


def _metadata_error(
    q: Tensor, cu_seqlens_q: Tensor, seqused_k: Tensor, block_table: Tensor
) -> str | None:
    for name, tensor in (
        ("cu_seqlens_q", cu_seqlens_q),
        ("seqused_k", seqused_k),
        ("block_table", block_table),
    ):
        if not isinstance(tensor, Tensor) or tensor.device != q.device:
            return f"{name} must be a tensor on the same device as q"
    if cu_seqlens_q.dtype not in (torch.int32, torch.int64):
        return "cu_seqlens_q must be INT32 or INT64"
    if seqused_k.dtype != torch.int32 or block_table.dtype != torch.int32:
        return "seqused_k and block_table must be INT32"
    if seqused_k.dim() != 1 or not seqused_k.is_contiguous():
        return "seqused_k must be a contiguous one-dimensional tensor"
    if seqused_k.numel() == 0 and q.size(0) != 0:
        return "seqused_k must contain a sequence for nonempty query tokens"
    if (
        cu_seqlens_q.dim() != 1
        or not cu_seqlens_q.is_contiguous()
        or cu_seqlens_q.numel() != seqused_k.numel() + 1
    ):
        return "cu_seqlens_q must be a contiguous vector of length num_seqs + 1"
    if (
        block_table.dim() != 2
        or block_table.size(0) != seqused_k.numel()
        or block_table.stride(1) != 1
    ):
        return "block_table must be [num_seqs, pages] with unit last stride"
    return None


def _bf16_cache_buffer(cache: Tensor) -> Tensor:
    blocks, page, heads, dim = cache.shape
    if cache.stride(1) == dim:
        return torch.empty(
            (blocks, heads, page, dim), dtype=torch.bfloat16, device=cache.device
        ).transpose(1, 2)
    return torch.empty(cache.shape, dtype=torch.bfloat16, device=cache.device)


def paged_prefill_gfx1201(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    block_table: Tensor,
    out: Tensor | None = None,
    *,
    softmax_scale: float | None = None,
    q_scale: float | None = None,
    k_scale: Tensor | None = None,
    v_scale: Tensor | None = None,
) -> Tensor:
    """Causal paged prefill attention into a BF16 ``out`` [tokens, q_heads, 128].

    ``q`` is [tokens, q_heads, 128] BF16, or INT8 with a scalar ``q_scale``: the kernel
    uses bf16(float(q) * q_scale). Q and out require a 16-byte aligned base, unit last
    stride and token/head strides divisible by 8 elements. A supplied ``out`` must
    match Q's shape; when its axes are ordered by stride, each non-singleton axis must
    cover the span of the preceding axes so output rows cannot overlap. Zero query heads produce an
    empty output. A sequence with zero KV length produces zero output rows; a nonempty
    Q requires at least one physical cache page. ``k_cache``/``v_cache`` are [blocks, page, kv_heads, 128]
    views with independent block/token/head strides and unit last stride. BF16 caches
    require 16-byte aligned pages and rows. For INT8, FP32 ``k_scale``/``v_scale`` [kv_heads, 128]
    are applied as bf16(float(x) * scale[kv_head, dim]). Each entire cache view is
    converted once per call into a packed BF16 buffer, without copying input padding.
    ``cu_seqlens_q`` [num_seqs + 1] must be a contiguous INT32 or INT64 vector.
    ``seqused_k`` [num_seqs] (KV length, the queries are its last tokens) must be
    a contiguous INT32 vector.
    ``block_table`` [num_seqs, pages] is an INT32 tensor
    with unit last stride. All tensors, including metadata, scales and ``out``, must
    be on the same GPU as ``q``. The causal mask is aligned to the bottom right;
    ``softmax_scale`` must be positive and finite and defaults to 128 ** -0.5.
    """
    if not paged_prefill_gfx1201_supported(
        q, k_cache, v_cache, out=out, softmax_scale=softmax_scale
    ):
        raise ValueError(
            "paged_prefill_gfx1201: unsupported device, dtype, layout or scale"
        )
    error = _metadata_error(q, cu_seqlens_q, seqused_k, block_table)
    if error is not None:
        raise ValueError(error)
    if any(
        scale is not None and scale.device != q.device for scale in (k_scale, v_scale)
    ):
        raise ValueError("K/V scales must be on the same device as q")
    if softmax_scale is None:
        softmax_scale = HEAD_SIZE**-0.5
    if q.dtype == torch.int8:
        if q_scale is None:
            raise ValueError("an INT8 q needs q_scale")
    elif q_scale is not None:
        raise ValueError("q_scale only applies to an INT8 q")
    with torch.cuda.device(q.device):
        if k_cache.dtype == torch.int8:
            if k_scale is None or v_scale is None:
                raise ValueError("INT8 caches need k_scale and v_scale")
            kv_heads = k_cache.shape[2]
            k_scale = (
                k_scale.to(torch.float32).reshape(kv_heads, HEAD_SIZE).contiguous()
            )
            v_scale = (
                v_scale.to(torch.float32).reshape(kv_heads, HEAD_SIZE).contiguous()
            )
            k_bf16 = _bf16_cache_buffer(k_cache)
            v_bf16 = _bf16_cache_buffer(v_cache)
            _paged_prefill_gfx1201_dequant_kv(
                k_cache, v_cache, k_scale, v_scale, k_bf16, v_bf16
            )
            k_cache, v_cache = k_bf16, v_bf16
        elif k_scale is not None or v_scale is not None:
            raise ValueError("k_scale/v_scale only apply to INT8 caches")
        if out is None:
            out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
        _paged_prefill_gfx1201_fwd(
            q,
            k_cache,
            v_cache,
            out,
            cu_seqlens_q,
            seqused_k,
            block_table,
            float(softmax_scale),
            float(q_scale) if q_scale is not None else 0.0,
        )
    return out
