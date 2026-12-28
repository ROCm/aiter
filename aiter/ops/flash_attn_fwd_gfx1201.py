# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Dense flash-attention forward for gfx1201 (RDNA4) as a HIP kernel."""

from __future__ import annotations

import functools
import math

import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_gfx_runtime_for_device
from .unified_attention import _hip_output_rows_disjoint

__all__ = ["flash_attn_fwd_gfx1201", "flash_attn_fwd_gfx1201_supported"]

HEAD_SIZE = 128


@compile_ops(
    "module_flash_attn_fwd_gfx1201",
    fc_name="flash_attn_fwd_gfx1201",
    develop=True,
)
def _flash_attn_fwd_gfx1201(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    softmax_lse: Tensor,
    softmax_scale: float,
    causal: bool,
) -> None: ...


@functools.cache
def _is_gfx1201(device: int) -> bool:
    return (
        torch.version.hip is not None
        and get_gfx_runtime_for_device(device) == "gfx1201"
    )


def _rows_aligned(t: Tensor) -> bool:
    return t.data_ptr() % 16 == 0 and all(s % 8 == 0 for s in t.stride()[:3])


def _output_supported(q: Tensor, out: Tensor) -> bool:
    return (
        out.shape == q.shape
        and out.dtype == torch.bfloat16
        and out.device == q.device
        and out.stride(-1) == 1
        and _rows_aligned(out)
        and _hip_output_rows_disjoint(out)
    )


def flash_attn_fwd_gfx1201_supported(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    dropout_p: float = 0.0,
) -> bool:
    """Return True if flash_attn_fwd_gfx1201 accepts these tensors and options.

    BF16 q [batch, seqlen_q, heads_q, 128] and k/v [batch, seqlen_k, heads_kv, 128] with a
    unit last stride and 16-byte aligned rows, heads_q a multiple of heads_kv, seqlen_k > 0
    (and seqlen_q <= seqlen_k when causal), a positive finite softmax_scale (None selects
    the default); no window, softcap or dropout. Q, K and V must be on the same gfx1201 GPU.
    """
    if not (
        q.is_cuda
        and q.device == k.device == v.device
        and torch.cuda.is_available()
        and _is_gfx1201(q.device.index or 0)
    ):
        return False
    return (
        tuple(window_size) == (-1, -1)
        and not softcap
        and not dropout_p
        and (softmax_scale is None or 0.0 < float(softmax_scale) < math.inf)
        and q.dim() == 4
        and k.dim() == 4
        and v.shape == k.shape
        and q.shape[0] == k.shape[0]
        and q.shape[-1] == HEAD_SIZE
        and k.shape[-1] == HEAD_SIZE
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
        and k.shape[2] > 0
        and q.shape[2] % k.shape[2] == 0
        and k.shape[1] > 0
        and (not causal or q.shape[1] <= k.shape[1])
        and all(_rows_aligned(t) for t in (q, k, v))
    )


def flash_attn_fwd_gfx1201(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor | None = None,
    *,
    softmax_scale: float | None = None,
    causal: bool = False,
) -> tuple[Tensor, Tensor]:
    """Standalone HIP forward; returns ``(out, softmax_lse)``. No autograd backward is provided.

    ``q`` is [batch, seqlen_q, heads_q, 128] BF16, ``k``/``v`` [batch, seqlen_k, heads_kv, 128]
    BF16 views. Q/K/V require a 16-byte aligned base, batch/token/head strides divisible
    by 8 elements, and a unit last stride. All tensors must be
    on the same GPU as ``q``. A supplied ``out`` is written in place and must have the shape
    and dtype of ``q`` and the same stride/alignment constraints. Output rows may be padded
    or permuted: in increasing stride order each non-singleton axis must cover the span
    of the preceding axes. ``softmax_lse`` is FP32 [batch, heads_q, seqlen_q], the
    natural-log normalizer of each row. The causal mask is aligned to the bottom right.
    ``softmax_scale`` defaults to 128 ** -0.5.
    """
    if not flash_attn_fwd_gfx1201_supported(
        q, k, v, causal=causal, softmax_scale=softmax_scale
    ):
        raise ValueError(
            "flash_attn_fwd_gfx1201: unsupported device, dtype, layout or scale"
        )
    if softmax_scale is None:
        softmax_scale = HEAD_SIZE**-0.5
    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    elif not _output_supported(q, out):
        raise ValueError(
            "out must match q's shape, dtype and device and have a unit last stride "
            "and non-overlapping, 16-byte aligned rows"
        )
    batch, seqlen_q, heads_q, _ = q.shape
    softmax_lse = torch.empty(
        (batch, heads_q, seqlen_q), dtype=torch.float32, device=q.device
    )
    with torch.cuda.device(q.device):
        _flash_attn_fwd_gfx1201(
            q, k, v, out, softmax_lse, float(softmax_scale), bool(causal)
        )
    return out, softmax_lse
