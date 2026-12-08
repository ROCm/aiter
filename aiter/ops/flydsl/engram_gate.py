# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Engram post-wkv gate and residual update (DeepSeek-V4.1 Engram layers).

``engram_post_wkv(hidden, kv, weight, token_mask=None, eps=1e-20)`` has the
arguments and semantics of ATOM's
``atom/model_ops/engram/device/gate.py:engram_post_wkv``: ``hidden`` is the
residual ``[..., HC, D]``, ``kv`` the Engram wkv projection ``[..., (HC + 1) * D]``
(``HC`` branch keys, then the shared value), ``weight`` the fp32 gate weight
``[HC, D]`` (``q_weight * k_weight``) and ``token_mask`` an optional bool
``[...]``; it returns ``hidden + gate * value`` in ``hidden``'s dtype.

On gfx1250 contiguous bf16/fp16 inputs run the FlyDSL kernel
(``kernels/engram_gate_gfx1250.py``); anything else takes the torch reference.
"""

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.engram_gate_gfx1250 import (
    MAX_DIM,
    build_engram_post_wkv_gfx1250,
    default_threads,
)
from .kernels.tensor_shim import _run_compiled

_KERNEL_DTYPES = {torch.bfloat16: "bf16", torch.float16: "f16"}


def engram_post_wkv_reference(hidden, kv, weight, token_mask=None, eps=1e-20):
    """The torch operation sequence (ATOM ``engram_post_wkv_reference``)."""
    hc, dim = hidden.shape[-2:]
    key = kv[..., : hc * dim].reshape(*hidden.shape).float()
    value = kv[..., hc * dim :]
    residual = hidden.float()
    rstd = torch.rsqrt(residual.square().mean(-1) + eps) * torch.rsqrt(
        key.square().mean(-1) + eps
    )
    dot = (residual * weight * key).sum(-1) * rstd * dim**-0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    if token_mask is not None:
        gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
    return (residual + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(
        hidden.dtype
    )


def _check(hidden, kv, weight, token_mask):
    if hidden.dim() < 2:
        raise ValueError("Engram residual must be [..., hc, dim]")
    hc, dim = hidden.shape[-2:]
    if kv.shape != (*hidden.shape[:-2], (hc + 1) * dim):
        raise ValueError("Engram KV projection does not match residual shape")
    if weight.shape != (hc, dim):
        raise ValueError("Engram gate weight does not match residual branches")
    if token_mask is not None and token_mask.shape != hidden.shape[:-2]:
        raise ValueError("Engram token mask must match residual tokens")


def _flydsl_supported(hidden, kv, weight, token_mask) -> bool:
    return (
        hidden.is_cuda
        and hidden.dtype in _KERNEL_DTYPES
        and kv.dtype in _KERNEL_DTYPES
        and weight.dtype == torch.float32
        and kv.device == hidden.device == weight.device
        and 0 < hidden.shape[-1] <= MAX_DIM
        and hidden.shape[-1] % 8 == 0
        and all(t.data_ptr() % 16 == 0 for t in (hidden, kv, weight))
        and hidden.is_contiguous()
        and kv.is_contiguous()
        and weight.is_contiguous()
        and (
            token_mask is None
            or (
                token_mask.dtype == torch.bool
                and token_mask.is_contiguous()
                and token_mask.device == hidden.device
            )
        )
        and not (
            torch.is_grad_enabled()
            and any(t.requires_grad for t in (hidden, kv, weight))
        )
        and get_gfx_runtime() == "gfx1250"
    )


def engram_post_wkv_flydsl(
    hidden, kv, weight, token_mask=None, eps=1e-20, *, threads=0
):
    """The FlyDSL kernel, no fallback: inputs must pass ``_flydsl_supported``."""
    hc, dim = hidden.shape[-2:]
    output = torch.empty_like(hidden)
    if hidden.numel() == 0:
        return output
    rows = hidden.numel() // dim  # one block a (token, branch) row
    threads = threads or default_threads(dim, rows)
    if rows * threads >= 2**32:  # the dispatch packet's grid size is 32-bit
        raise ValueError(f"Engram gate: {rows} rows exceed the grid size")
    launch = build_engram_post_wkv_gfx1250(
        dim,
        hc,
        _KERNEL_DTYPES[hidden.dtype],
        _KERNEL_DTYPES[kv.dtype],
        token_mask is not None,
        threads,
    )
    with torch.cuda.device(hidden.device):
        _run_compiled(
            launch,
            hidden.data_ptr(),
            kv.data_ptr(),
            weight.data_ptr(),
            0 if token_mask is None else token_mask.data_ptr(),
            output.data_ptr(),
            rows,
            float(eps),
            fx.Stream(torch.cuda.current_stream(hidden.device)),
            specialization_key=hidden.device.index,
        )
    return output


def engram_post_wkv(hidden, kv, weight, token_mask=None, eps=1e-20):
    """Fused Engram gate (FlyDSL on gfx1250, torch reference otherwise)."""
    _check(hidden, kv, weight, token_mask)
    if not _flydsl_supported(hidden, kv, weight, token_mask):
        return engram_post_wkv_reference(hidden, kv, weight, token_mask, eps)
    return engram_post_wkv_flydsl(hidden, kv, weight, token_mask, eps)
