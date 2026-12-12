# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Causal paged prefill attention for gfx1201 (RDNA4) as a HIP kernel."""

from __future__ import annotations

import functools

import torch
from torch import Tensor

from ..jit.core import compile_ops

__all__ = ["paged_prefill_gfx1201", "paged_prefill_gfx1201_supported"]

HEAD_SIZE = 128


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
    arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
    return arch.split(":")[0] == "gfx1201"


def paged_prefill_gfx1201_supported(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    *,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
) -> bool:
    """Return True if paged_prefill_gfx1201 accepts these tensors and options.

    Q is BF16 or INT8, K/V caches BF16 or INT8 [blocks, page, kv_heads, 128] views with
    a unit last stride and a power-of-two page of at least 64; causal only, no window
    or softcap; the device must be gfx1201.
    """
    if not (
        q.is_cuda and torch.cuda.is_available() and _is_gfx1201(q.device.index or 0)
    ):
        return False
    page = k_cache.shape[1] if k_cache.dim() == 4 else 0
    return (
        causal
        and tuple(window_size) == (-1, -1)
        and not softcap
        and q.dim() == 3
        and q.shape[-1] == HEAD_SIZE
        and q.dtype in (torch.bfloat16, torch.int8)
        and k_cache.dim() == 4
        and v_cache.shape == k_cache.shape
        and k_cache.shape[-1] == HEAD_SIZE
        and k_cache.dtype == v_cache.dtype
        and k_cache.dtype in (torch.bfloat16, torch.int8)
        and k_cache.stride(-1) == 1
        and v_cache.stride(-1) == 1
        and page >= 64
        and page & (page - 1) == 0
        and q.shape[1] % k_cache.shape[2] == 0
    )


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
    uses bf16(float(q) * q_scale). ``k_cache``/``v_cache`` are [blocks, page, kv_heads, 128]
    views (any block/token/head strides, unit last stride), BF16 or INT8 with FP32
    ``k_scale``/``v_scale`` [kv_heads, 128]: INT8 caches are converted once per call to
    bf16(float(x) * scale[kv_head, dim]) before attention. ``cu_seqlens_q`` [num_seqs + 1],
    ``seqused_k`` [num_seqs] (KV length, the queries are its last tokens) and
    ``block_table`` [num_seqs, pages] are INT32 device tensors. The causal mask is aligned
    to the bottom right; ``softmax_scale`` defaults to 128 ** -0.5.
    """
    if not paged_prefill_gfx1201_supported(q, k_cache, v_cache):
        raise ValueError("paged_prefill_gfx1201: unsupported device, dtype or layout")
    if softmax_scale is None:
        softmax_scale = HEAD_SIZE**-0.5
    if q.dtype == torch.int8:
        if q_scale is None:
            raise ValueError("an INT8 q needs q_scale")
    elif q_scale is not None:
        raise ValueError("q_scale only applies to an INT8 q")
    if k_cache.dtype == torch.int8:
        if k_scale is None or v_scale is None:
            raise ValueError("INT8 caches need k_scale and v_scale")
        kv_heads = k_cache.shape[2]
        k_scale = k_scale.to(torch.float32).reshape(kv_heads, HEAD_SIZE).contiguous()
        v_scale = v_scale.to(torch.float32).reshape(kv_heads, HEAD_SIZE).contiguous()
        k_bf16 = torch.empty_strided(
            k_cache.shape, k_cache.stride(), dtype=torch.bfloat16, device=k_cache.device
        )
        v_bf16 = torch.empty_strided(
            v_cache.shape, v_cache.stride(), dtype=torch.bfloat16, device=v_cache.device
        )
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
