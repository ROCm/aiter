# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import math

import flydsl.expr as fx
import torch

from aiter.jit.utils.torch_guard import torch_compile_guard

from .kernels.muse_post_expert_combine import (
    _TOP_K,
    _launch_post_expert_combine,
    _launch_post_expert_combine_rows,
)
from .kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    device_arch,
    on_device,
    ptr_arg,
)

_WIDTH = 4096
# Heuristic gfx950 switch to the staged kernel, not from a recorded sweep.
_STAGED_MIN_TOKENS = 4096


def _post_expert_combine_fake(slots, scores, weight, eps=1e-8):
    return slots.new_empty((slots.shape[0], _WIDTH))


@torch_compile_guard(mutates_args=[], gen_fake=_post_expert_combine_fake)
def flydsl_muse_post_expert_combine(
    slots: torch.Tensor,
    scores: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Combine eight Muse Spark expert slots per token on gfx950 and gfx1250.

    Slots are contiguous BF16 [tokens, 8, 4096], scores are contiguous FP32
    [tokens, 8], and the effective BF16 input-scale weight has length 4096.
    The input-scale product rounds to BF16 before RMSNorm. Routing and
    the sum stay in FP32 until the BF16 output. Unowned slots may be zero.
    The gfx1250 TDM path needs a 128-byte-aligned slot buffer. Warm up before
    graph capture.
    """
    if slots.ndim != 3 or slots.shape[1:] != (_TOP_K, _WIDTH):
        raise ValueError("slots must have shape [tokens, 8, 4096]")
    tokens = slots.shape[0]
    if scores.shape != (tokens, _TOP_K) or weight.shape != (_WIDTH,):
        raise ValueError("scores must be [tokens, 8] and weight must be [4096]")
    if (
        slots.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or scores.dtype != torch.float32
    ):
        raise TypeError("slots and weight must be BF16 and scores must be FP32")
    if (
        not slots.is_cuda
        or scores.device != slots.device
        or weight.device != slots.device
    ):
        raise ValueError("all inputs must be on the same ROCm device")
    if not (
        slots.is_contiguous() and scores.is_contiguous() and weight.is_contiguous()
    ):
        raise ValueError("all inputs must be contiguous")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("RMSNorm epsilon must be finite and positive")
    if tokens > torch.iinfo(torch.int32).max:
        raise ValueError("too many tokens for the launch grid")

    out = _post_expert_combine_fake(slots, scores, weight, eps)
    if tokens == 0:
        return out
    arch = device_arch(slots.device)
    if arch not in ("gfx950", "gfx1250"):
        raise ValueError("the Muse expert combine requires gfx950 or gfx1250")
    use_tdm = arch == "gfx1250"
    wave_size = 32 if use_tdm else 64
    if use_tdm and slots.data_ptr() % 128:
        raise ValueError("TDM requires 128-byte-aligned slots")
    use_staged_vmem = (
        arch == "gfx950" and tokens >= _STAGED_MIN_TOKENS and slots.data_ptr() % 16 == 0
    )
    with on_device(slots.device):
        _run_compiled(
            _launch_post_expert_combine,
            slots.view(tokens, _TOP_K * _WIDTH),
            ptr_arg(scores, fx.Float32),
            ptr_arg(weight, fx.BFloat16),
            out,
            tokens,
            _WIDTH,
            eps,
            wave_size,
            use_tdm,
            current_stream_arg(slots.device),
            use_staged_vmem,
            # Token counts share a launcher within each dispatch configuration.
            specialization_key=(
                slots.device.index,
                eps,
                wave_size,
                use_tdm,
                use_staged_vmem,
            ),
        )
    return out


def _post_expert_combine_rows_fake(
    rows, row_map, scores, weight, eps=1e-8, num_valid_tokens=None
):
    return rows.new_empty((scores.shape[0], _WIDTH))


@torch_compile_guard(mutates_args=[], gen_fake=_post_expert_combine_rows_fake)
def flydsl_muse_post_expert_combine_rows(
    rows: torch.Tensor,
    row_map: torch.Tensor,
    scores: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-8,
    num_valid_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """The eight-slot combine, reading each slot from a grouped expert row.

    ``rows`` is a contiguous BF16 [rows, 4096] buffer of expert outputs and
    ``row_map`` a contiguous int32 [tokens * 8] map, token-major: entry
    ``t * 8 + k`` is the row holding slot k of token t, or negative for a zero
    slot. That is what a grouped MoE leaves before its slot gather, so the
    gather and its [tokens * 8, 4096] buffer are skipped. ``num_valid_tokens``,
    an optional int32 tensor whose first element bounds the tokens with a
    written map, makes the tokens past it zero. Otherwise this equals
    ``flydsl_muse_post_expert_combine`` on the gathered slots, bit for bit.
    """
    tokens = scores.shape[0]
    if rows.ndim != 2 or rows.shape[1] != _WIDTH:
        raise ValueError("rows must have shape [rows, 4096]")
    if scores.shape != (tokens, _TOP_K) or weight.shape != (_WIDTH,):
        raise ValueError("scores must be [tokens, 8] and weight must be [4096]")
    if row_map.numel() != tokens * _TOP_K or row_map.dtype != torch.int32:
        raise ValueError("row_map must hold tokens * 8 int32 entries")
    if (
        rows.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or scores.dtype != torch.float32
    ):
        raise TypeError("rows and weight must be BF16 and scores must be FP32")
    limit = num_valid_tokens
    if limit is not None and (limit.dtype != torch.int32 or limit.numel() < 1):
        raise ValueError("num_valid_tokens must be an int32 tensor")
    inputs = (rows, row_map, scores, weight) + (() if limit is None else (limit,))
    if not rows.is_cuda or any(t.device != rows.device for t in inputs):
        raise ValueError("all inputs must be on the same ROCm device")
    if not all(tensor.is_contiguous() for tensor in inputs):
        raise ValueError("all inputs must be contiguous")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("RMSNorm epsilon must be finite and positive")
    if tokens > torch.iinfo(torch.int32).max // _TOP_K:
        raise ValueError("too many tokens for the launch grid")

    out = _post_expert_combine_rows_fake(rows, row_map, scores, weight, eps)
    if tokens == 0:
        return out
    if device_arch(rows.device) != "gfx1250":
        raise ValueError("the Muse expert combine requires gfx1250")
    if rows.data_ptr() % 128:
        raise ValueError("TDM requires 128-byte-aligned rows")
    with torch.cuda.device(rows.device):
        _run_compiled(
            _launch_post_expert_combine_rows,
            rows,
            ptr_arg(row_map, fx.Int32),
            # An empty tensor's null pointer means every token is valid.
            ptr_arg(
                (
                    torch.empty(0, dtype=torch.int32, device=rows.device)
                    if limit is None
                    else limit
                ),
                fx.Int32,
            ),
            ptr_arg(scores, fx.Float32),
            ptr_arg(weight, fx.BFloat16),
            out,
            tokens,
            rows.shape[0],
            _WIDTH,
            eps,
            current_stream_arg(rows.device),
            specialization_key=(rows.device.index, eps),
        )
    return out
