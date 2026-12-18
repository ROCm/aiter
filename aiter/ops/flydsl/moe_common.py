# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Common types shared across MoE FlyDSL kernel modules."""

import os
from enum import Enum

import torch

DEFAULT_SITUV2_BETA = 4.0
DEFAULT_SITUV2_LINEAR_BETA = 25.0
PREFILL_S1_LDS_AB = "flydsl_moe1_afp8_wfp4_bf16_t64x256x128_w3_bnt0_gui_xcd1_ldsab"


def use_prefill_partial_m() -> bool:
    """Enable the 32-row body of the BM64 register-B prefill kernel."""
    value = os.getenv("AITER_MOE_PREFILL_S1_PARTIAL_M", "1")
    if value not in ("0", "1"):
        raise ValueError("AITER_MOE_PREFILL_S1_PARTIAL_M must be 0 or 1")
    return value == "1"


def use_exact_fp8_epilogue(tile_m, waves_per_eu, xcd_swizzle):
    """Whether fused stage 1 rounds like BF16 followed by MXFP8 quantization."""
    if os.getenv("AITER_DEVB_S1FP8_EXACT") != "1":
        return False
    if xcd_swizzle == 0:
        return True
    keys = os.getenv("AITER_DEVB_S1FP8_EXACT_KEYS", "").split(",")
    return f"{tile_m}/{waves_per_eu}/{xcd_swizzle}" in map(str.strip, keys)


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
