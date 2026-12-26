# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared types and activation configuration for MoE FlyDSL modules."""

import math
import os
from enum import Enum

import torch

DEFAULT_SITUV2_BETA = 4.0
DEFAULT_SITUV2_LINEAR_BETA = 25.0


def _flydsl_stage2_fp8_enabled():
    return os.environ.get("AITER_FLYDSL_STAGE2_FP8", "0") == "1"


def _mxfp4_intermediate_enabled():
    # Lossy before-sum 4-bit quant of the scatter intermediate (ok for gsm8k, degrades other evals).
    return os.environ.get("AITER_MXFP4_INTERMEDIATE", "0") == "1"


def resolve_swiglu_limit(
    swiglu_limit: "object" = None,
) -> "tuple[float | None, str]":
    """Return the validated SiLU/SwiGLU clamp limit and the name it came from.

    ``None`` falls back to AITER_MXFP4_TUNE_SWIGLU_LIMIT; an unset or empty
    variable keeps the activation default (``None``).
    """
    source = "swiglu_limit"
    if swiglu_limit is None:
        swiglu_limit = os.environ.get("AITER_MXFP4_TUNE_SWIGLU_LIMIT") or None
        source = "AITER_MXFP4_TUNE_SWIGLU_LIMIT"
    if swiglu_limit is None:
        return None, source
    try:
        limit = float(swiglu_limit)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{source} must be a finite positive number") from error
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError(f"{source} must be a finite positive number")
    return limit, source


def get_flydsl_activation_name(activation) -> str:
    # ActivationType is backed by module_aiter_core. Keep this import lazy because
    # wheel AOT job discovery imports moe_common before that extension is importable.
    from aiter.ops.enum import ActivationType

    activation_names = {
        ActivationType.Silu: "silu",
        ActivationType.Swiglu: "swiglu",
        ActivationType.Situv2: "situv2",
    }
    try:
        return activation_names[activation]
    except KeyError as error:
        raise ValueError(
            f"Unsupported FlyDSL MoE activation: {activation!r}"
        ) from error


class GateMode(str, Enum):
    """Gate/Up computation strategy for stage1 GEMM.

    SEPARATED:      Two separate B-tile streams (gate + up), default mode.
    MOCK_GATE_ONLY: Single B-tile stream over full [0, 2*inter_dim), simulates
                    gate-only by doubling grid X on top of SEPARATED layout.
                    Requires split-K (k_batch>1).  NOT true gate-only.
    GATE_ONLY:      Reserved for future true gate-only implementation.
    INTERLEAVE:     Weight rows interleave gate/up (gate[0], up[0], gate[1], ...).
                    pack_N=2 routes even/odd N subtiles.  NOT tied to split-K.
    """

    SEPARATED = "separated"
    MOCK_GATE_ONLY = "mock_gate_only"
    GATE_ONLY = "gate_only"
    INTERLEAVE = "interleave"


def supports_gptoss_a16w4(arch, model_dim, inter_dim, experts, topk, kn1, kn2):
    """Paired GPT-OSS tiles validated with expert biases and both W1 layouts."""
    return (
        arch == "gfx950"
        and (model_dim, experts, topk) == (3072, 128, 4)
        and inter_dim in (512, 1536, 3072)
        and (kn1 or "").startswith("flydsl_moe1_abf16_wfp4_bf16_t16x")
        and (kn2 or "").startswith("flydsl_moe2_abf16_wfp4_bf16_t16x")
    )


def gptoss_a16w4_layout_ok(inter_dim, token, shuffled, gate_mode, gate_up_interleave):
    if not shuffled or gate_mode not in (GateMode.SEPARATED, GateMode.INTERLEAVE):
        return False
    interleaved = gate_mode == GateMode.INTERLEAVE
    if gate_up_interleave not in (None, interleaved):
        return False
    return not interleaved or gptoss_interleave_faster(inter_dim, token)


def gptoss_interleave_faster(inter_dim, token):
    """Keep the CK-Tile interleaved path outside the winning token buckets.

    The same CSV key serves both W1 layouts. Require parity with CK-Tile
    both with and without TP padding before reusing a separated row.
    """
    return (
        inter_dim == 512
        or (inter_dim == 1536 and (token <= 4 or token == 16))
        or (inter_dim == 3072 and token in (1, 8))
    )


def apply_gate_up(
    gate: torch.Tensor,
    up: torch.Tensor,
    act: str,
    swiglu_limit: float | None = None,
    situ_beta: float = 1.0,
    situ_linear_beta: float = 1.0,
) -> torch.Tensor:
    """Torch reference for the stage1 gate/up activation.

    ``situv2`` (Kimi-K3 ``hidden_act="situ"``) is the grouped TDM stage1
    epilogue's ``stage1_act=3``; this is what that kernel is checked against.
    """
    lim = 7.0 if swiglu_limit is None else float(swiglu_limit)
    if act == "swiglu":
        gate = gate.clamp(max=lim)
        up = up.clamp(min=-lim, max=lim)
        return gate * torch.sigmoid(1.702 * gate) * (up + 1.0)
    if act == "situv2":
        situ_gate = (
            float(situ_beta) * torch.tanh(gate / float(situ_beta)) * torch.sigmoid(gate)
        )
        up_scaled = float(situ_linear_beta) * torch.tanh(up / float(situ_linear_beta))
        return situ_gate * up_scaled
    if swiglu_limit is not None:
        gate = gate.clamp(max=lim)
        up = up.clamp(min=-lim, max=lim)
    return torch.nn.functional.silu(gate) * up
