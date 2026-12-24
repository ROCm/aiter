# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Activation quantization policy: the activation dtype fused_moe quantizes to.

Fixed before dispatch.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
This module moved here from aiter/fused_moe.py and is shared with the legacy MoE path:
aiter.fused_moe re-exports it and legacy MoE calls run it. Changes must keep legacy
behavior (`python tests/moe_dispatch/snapshot.py --check`) and should loop in the moev2
owners (@qli88). See aiter/moev2/README.md.
"""

import contextlib
import os
from dataclasses import dataclass, field

import torch

from aiter import ActivationType, QuantType
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import (
    DEFAULT_SITUV2_BETA,
    DEFAULT_SITUV2_LINEAR_BETA,
    GateMode,
)
from aiter.utility import dtypes

quant_remap = {QuantType.per_128x128: QuantType.per_1x128}


@dataclass(frozen=True)
class FmoeRuntimePolicy:
    """Runtime knobs that make fused_moe dispatch to a given tuned config.

    fused_moe derives the effective activation dtype -- and with it the tuned
    config it looks up -- from the quant type, weight dtype, activation and gate
    mode, plus a few env overrides. Callers that hand-build weights instead of
    going through a serving stack (the tuner's --run_config benchmark,
    op_tests/test_moe_2stage.py) have to reproduce that derivation exactly. Get
    it wrong and the lookup misses, fused_moe falls back to its default kernel,
    and the run reports a healthy number for a kernel nobody tuned.

    gate_mode and w1_gate_up are one decision, not two: w1_gate_up is the
    gate_up flag for shuffle_weight_a16w4 / shuffle_scale_a16w4, and the kernel
    only reads that layout correctly under the matching gate_mode.
    """

    gate_mode: str
    w1_gate_up: bool
    # env overrides the caller must apply for the dispatch above to be reached.
    env: dict = field(default_factory=dict)
    # SiTUv2 gate/linear scales. None for every other activation.
    situ_beta: float | None = None
    situ_linear_beta: float | None = None


def fmoe_runtime_policy(
    quant_type,
    q_dtype_a,
    q_dtype_w,
    activation=ActivationType.Silu,
) -> FmoeRuntimePolicy:
    """Return the runtime knobs for the (quant_type, dtypes, activation) config.

    Mirrors resolve_activation_dtype() on gfx950; other archs pick the
    activation dtype by arch rather than by these knobs.
    """
    activation = ActivationType(activation)
    gate_mode = GateMode.SEPARATED.value
    w1_gate_up = False
    env: dict = {}
    situ_beta = situ_linear_beta = None

    if quant_type == QuantType.per_1x32:
        if q_dtype_w == dtypes.fp8:
            # mxfp8 (a8w8): gate-up interleaved fp8 weight.
            gate_mode = GateMode.INTERLEAVE.value
            w1_gate_up = True
        elif q_dtype_w == dtypes.fp4x2:
            if q_dtype_a == dtypes.fp8:
                # a8w4 runs the GUGU layout, matching serving's ATOM_MOE_GU_ITLV=1.
                gate_mode = GateMode.INTERLEAVE.value
                w1_gate_up = True
            # a16w4 (16-bit activation) and a4w4 keep the standard GGUU layout.

            if activation == ActivationType.Situv2:
                # SiTUv2 is tested ahead of the gate-mode branches and defaults to
                # a bf16 activation; the fp8 / fp4 variants are opt-in. Write both
                # flags: A8W4 wins over A4W4, so an inherited A8W4=1 would
                # otherwise reroute a4w4 / a16w4 rows to fp8.
                env["AITER_SITUV2_A8W4"] = "1" if q_dtype_a == dtypes.fp8 else "0"
                env["AITER_SITUV2_A4W4"] = "1" if q_dtype_a == dtypes.fp4x2 else "0"
                # Match the SiTUv2 defaults fused_moe normalizes before calling
                # either the FlyDSL or Opus stage1 wrapper.
                situ_beta = DEFAULT_SITUV2_BETA
                situ_linear_beta = DEFAULT_SITUV2_LINEAR_BETA
            elif q_dtype_a == dtypes.fp8:
                # Under INTERLEAVE the picker only selects the fp8 activation once
                # token >= AITER_BF16_FP8_MOE_BOUND (256 by default), so small-token
                # rows would otherwise never reach the tuned a8w4 kernel.
                env["AITER_BF16_FP8_MOE_BOUND"] = "0"
            elif activation == ActivationType.Swiglu:
                # Under SEPARATED, Swiglu picks bf16 below
                # GPTOSS_SWIGLU_MXFP4_BF16_BOUND tokens and fp4 at or above it,
                # so with the default bound a4w4 rows under 256 tokens and a16w4
                # rows from 256 up would look up a config of the other dtype.
                if q_dtype_a == dtypes.fp4x2:
                    env["GPTOSS_SWIGLU_MXFP4_BF16_BOUND"] = "0"
                elif q_dtype_a in (dtypes.bf16, dtypes.fp16):
                    env["GPTOSS_SWIGLU_MXFP4_BF16_BOUND"] = str(1 << 31)

    return FmoeRuntimePolicy(
        gate_mode=gate_mode,
        w1_gate_up=w1_gate_up,
        env=env,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
    )


@contextlib.contextmanager
def fmoe_runtime_env(policy: FmoeRuntimePolicy):
    """Apply policy.env for the duration of the block, then restore it.

    Restoring matters when a process walks many configs in a row: a leaked
    override silently changes which kernel later configs dispatch to.
    """
    saved = {key: os.environ.get(key) for key in policy.env}
    os.environ.update(policy.env)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _bound_split(M, bound, below, at_or_above):
    """`below if M < bound else at_or_above`, deferring when M is unknown."""
    if M is not None:
        return below if M < bound else at_or_above
    # M >= 0, so a non-positive bound settles the branch without it.
    return at_or_above if bound <= 0 else None


def _bf16_fp8_bound() -> int:
    return int(os.environ.get("AITER_BF16_FP8_MOE_BOUND", "256"))


def _swiglu_mxfp4_bf16_bound() -> int:
    return int(os.environ.get("GPTOSS_SWIGLU_MXFP4_BF16_BOUND", "256"))


def activation_dtype_bounds() -> tuple:
    """The token counts where `resolve_activation_dtype` can change its answer: counts
    below a bound and counts at or above it may get different dtypes."""
    return (_bf16_fp8_bound(), _swiglu_mxfp4_bf16_bound())


def resolve_activation_dtype(
    quant_type: QuantType | int,
    q_dtype_w: torch.dtype,
    *,
    activation: ActivationType | int = ActivationType.Silu,
    gate_mode: GateMode | str = GateMode.SEPARATED,
    M: int | None = None,
    hidden_dtype: torch.dtype | None = None,
    has_a1_scale: bool = False,
    gfx: str | None = None,
    gate_up_interleave: bool | None = None,
) -> torch.dtype | None:
    """The activation dtype fused_moe() quantizes its input to.

    Lets a caller that produces the activations itself -- an all-to-all
    dispatch, a fused epilogue -- emit that dtype directly rather than one
    fused_moe() converts.

    `M` is the token count. Omit it when the dtype has to be chosen before any
    token exists: the result is then None wherever the answer would have needed
    M, and the caller should fall back to bf16, which fused_moe() accepts from
    any path.

    `q_dtype_w` is `w1.dtype`; `hidden_dtype` / `has_a1_scale` only matter for
    the per_1x128 fp8 passthrough.
    """
    quant_type = QuantType(quant_type)
    quant_type = quant_remap.get(quant_type, quant_type)
    activation = ActivationType(activation)
    gate_mode = GateMode(gate_mode)
    gfx = get_gfx_runtime() if gfx is None else gfx

    q_dtype_a = q_dtype_w if q_dtype_w != torch.uint32 else dtypes.fp8
    # If input is already FP8-quantized (e.g. from FP8 dispatch) with block scale,
    # use FP8 as activation dtype to skip redundant re-quantization
    if (
        quant_type == QuantType.per_1x128
        and hidden_dtype == dtypes.fp8
        and has_a1_scale
    ):
        q_dtype_a = dtypes.fp8
    bf16_fp8_bound = _bf16_fp8_bound()
    if quant_type == QuantType.per_1x32 and q_dtype_w == dtypes.i4x2:
        # a16wi4: bf16 activations, int4 weights with groupwise scale
        q_dtype_a = dtypes.bf16
    elif quant_type == QuantType.per_1x32 and q_dtype_w == dtypes.fp8:
        # mxfp8: both activation and weight are fp8 (per-1x32 e8m0 microscale).
        q_dtype_a = dtypes.fp8
    elif quant_type == QuantType.per_1x32:
        if activation == ActivationType.Situv2:
            # SiTUv2 defaults to a16w4 (bf16 activation x mxfp4 weight) on the
            # mixed_moe kernels. AITER_SITUV2_A8W4 / AITER_SITUV2_A4W4 select the
            # fp8 / fp4 activation instead; each has its own tuned config
            # (kimik3_{a8w4,a4w4}_tuned_fmoe.csv). Tested before the INTERLEAVE
            # branch below, which would otherwise claim SiTUv2 and pick the
            # activation dtype itself.
            if os.environ.get("AITER_SITUV2_A8W4", "0") == "1":
                q_dtype_a = dtypes.fp8
            elif os.environ.get("AITER_SITUV2_A4W4", "0") == "1":
                q_dtype_a = dtypes.fp4x2
            else:
                q_dtype_a = dtypes.bf16
        elif activation == ActivationType.Swiglu and gate_mode == GateMode.SEPARATED:
            q_dtype_a = _bound_split(
                M, _swiglu_mxfp4_bf16_bound(), dtypes.bf16, dtypes.fp4x2
            )
        elif activation == ActivationType.Relu2:
            q_dtype_a = dtypes.bf16
        elif activation == ActivationType.Swiglu or gate_mode == GateMode.INTERLEAVE:
            if gfx != "gfx950" or gate_up_interleave is False:
                q_dtype_a = dtypes.bf16
            else:
                q_dtype_a = _bound_split(M, bf16_fp8_bound, dtypes.bf16, dtypes.fp8)
        else:
            q_dtype_a = dtypes.fp4x2

    if gfx in ("gfx1250", "gfx1250-strict"):
        if os.environ.get("AITER_FORCE_A8W4", "0") in ("1"):
            q_dtype_a = dtypes.fp8
        else:
            q_dtype_a = dtypes.fp4x2

    return q_dtype_a


def _normalize_mxfp4_activation_params(
    activation,
    beta: float | None,
    linear_beta: float | None,
    swiglu_limit: float | None,
) -> tuple[float, float, float | None]:
    situ_beta = 1.0
    situ_linear_beta = 1.0
    if activation == ActivationType.Situv2:
        situ_beta = DEFAULT_SITUV2_BETA if beta is None else float(beta)
        situ_linear_beta = (
            DEFAULT_SITUV2_LINEAR_BETA if linear_beta is None else float(linear_beta)
        )
    normalized_swiglu_limit = (
        swiglu_limit
        if activation in (ActivationType.Silu, ActivationType.Swiglu)
        else None
    )
    return situ_beta, situ_linear_beta, normalized_swiglu_limit
