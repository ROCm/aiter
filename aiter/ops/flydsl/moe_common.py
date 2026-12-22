# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared types and activation configuration for MoE FlyDSL modules."""

import math
import os
from enum import Enum

import torch

DEFAULT_SITUV2_BETA = 4.0
DEFAULT_SITUV2_LINEAR_BETA = 25.0
PREFILL_S1_BM64 = "flydsl_moe1_afp8_wfp4_bf16_t64x128x256_w3_bnt0_gui_xcd1"
PREFILL_S1_LDS_AB = "flydsl_moe1_afp8_wfp4_bf16_t64x256x128_w3_bnt0_gui_xcd1_ldsab"


def use_prefill_partial_m() -> bool:
    """Enable the 32-row body of the BM64 register-B prefill kernel."""
    value = os.getenv("AITER_MOE_PREFILL_S1_PARTIAL_M", "1")
    if value not in ("0", "1"):
        raise ValueError("AITER_MOE_PREFILL_S1_PARTIAL_M must be 0 or 1")
    return value == "1"


def use_exact_fp8_epilogue(tile_m, waves_per_eu, xcd_swizzle, *, prefill=False):
    """Whether fused stage 1 rounds like BF16 followed by MXFP8 quantization."""
    if os.getenv("AITER_DEVB_S1FP8_EXACT", "1" if prefill else "0") != "1":
        return False
    if xcd_swizzle == 0:
        return True
    default_keys = "32/3/4,64/3/1" if prefill else ""
    keys = os.getenv("AITER_DEVB_S1FP8_EXACT_KEYS", default_keys).split(",")
    return f"{tile_m}/{waves_per_eu}/{xcd_swizzle}" in map(str.strip, keys)


def _flydsl_stage2_fp8_enabled(*, prefill=False):
    # Only the validated prefill pairs default to FP8 route output. Respect
    # explicit precision choices, including the alternative FP4 intermediate.
    flag = os.getenv("AITER_FLYDSL_STAGE2_FP8")
    if flag is None:
        return prefill and not _mxfp4_intermediate_enabled()
    return flag == "1"


# The streaming branch selects non-temporal loads by size for V2. Legacy
# FP8 reductions (including large DSv4.1 TP4) retain their original cache
# policy unless the production recipe explicitly requests streaming.
_STAGE2_FP8_REDUCE_STREAMING_MIN_MIB = int(
    os.environ.get("AITER_FLYDSL_STAGE2_FP8_REDUCE_STREAMING_MIN_MIB", "192")
)


def _use_streaming_reduce_loads(
    route_out_nbytes: int, is_fp8_route: bool, *, legacy: bool = False
) -> bool:
    if not is_fp8_route:
        return False
    if route_out_nbytes <= _STAGE2_FP8_REDUCE_STREAMING_MIN_MIB * 2**20:
        return False
    default = "0" if legacy else "1"
    return os.getenv("AITER_FLYDSL_STAGE2_FP8_REDUCE_STREAMING", default) == "1"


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
