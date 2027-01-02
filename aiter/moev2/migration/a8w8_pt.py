# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `a8w8_pt`: 8-bit activations, per-tensor scales.

Claims `fused_moe_` calls with g1u1 per-tensor fp8 (the arch's fp8) or int8 weights
(without doweight_stage1, which no ASM stage 1 runs) or int4 weights packed in `uint32`
(with fp8 activations) on gfx942/gfx950 with Silu, Gelu, Swiglu or GeluTanh, or
gate-only fp8 weights on gfx950 with Relu2 and without doweight_stage1 (CK, #9185);
separated gate/up, padding (ignored: the padded weights are zero), beta and linear_beta
(ignored: no activation here reads them) and a `quant_dtype_a` equal to the activation
dtype legacy picks (fp8 for int4 weights, else the weight dtype); no bias, scatter,
other activation dtypes, HERD routing or deterministic mode; a registered presort is
consumed and ignored, as in legacy. Today fp8 resolves to CK 2-stage (default and most
tuned rows), ASM stage 1 + CK stage 2, or the gfx942 FlyDSL pipelines
(`segments.flydsl_gfx942`); int8 to ASM stage 1 + CK stage 2 (default and tuned) or CK
2-stage (tuned); int4 to CK 2-stage (default; no tuned row has `uint32` weights). Any
other tuned row is declined back to the legacy code, and so is a call whose second
lookup after the sort raises or is declined. The activation clamp
(`moe_limits.activation_clamp` of the caller's swiglu_limit): the CK and ASM kernels
apply Swiglu's 7.0 only, the gfx942 FlyDSL pipelines any Swiglu clamp; a SiLU clamp runs
on fp8 CK stage 1 (non-split SiLU instances, `inter_dim % 128 == 0`) and reads the
swiglu_limit table first (`tuned_table.limit_lookup`). A clamp no segment applies is
declined back to the legacy code.

On gfx1250 (and gfx1250-strict) legacy raises for g1u1 weights not gate/up interleaved;
it keys and quantizes the interleaved ones and g1u0 ones (read as gate and up halves,
todo 5.3) with MXFP4 activations (fp8 under
AITER_FORCE_A8W4) and runs CK 2-stage (fp8, int4) or ASM stage 1 + CK stage 2 (int8) on
them (no tuned row names the arch), as v2 does (not run on gfx1250 hardware, todo
5.164).

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import torch

from aiter import ActivationType, QuantType, dtypes

from .. import paths
from ..archs import GFX942, GFX950, GFX1250_FAMILY
from ..segments.asm import AsmStage1
from ..segments.ck import (
    CkGemm1,
    CkGemm2,
    per_tensor_fp8,
    per_tensor_int4,
    per_tensor_int8,
)
from ..segments.flydsl_gfx942 import SEGMENTS as GFX942_SEGMENTS
from ..segments.quant import QuantA1, QuantInter
from ..segments.sort import Sort
from ..shapes import get_inter_dim
from . import local

NAME = "a8w8_pt"
ARCHS = (GFX942, GFX950, *GFX1250_FAMILY)
ACTIVATIONS = local.CK_ACTIVATIONS + (ActivationType.Relu2,)
SEGMENTS = (
    Sort(),
    QuantA1(),
    CkGemm1(),
    AsmStage1(),
    QuantInter(),
    CkGemm2(),
    *GFX942_SEGMENTS,
)


def why_not(call):
    """Why this path does not claim the `fused_moe_` call, or None if it does."""
    reason = local.why_not(
        call,
        (QuantType.per_Tensor,),
        ARCHS,
        (dtypes.fp8, dtypes.i8, torch.uint32),
        activations=ACTIVATIONS,
        g1u0=True,
        pads=True,
    )
    if reason is not None:
        return reason
    relu2 = ActivationType(call["activation"]) == ActivationType.Relu2
    w1, w2 = call["w1"], call["w2"]
    g1u1 = w1.shape[1] == 2 * get_inter_dim(w1.shape, w2.shape)[2]
    if relu2 and g1u1:
        return f"Relu2 with g1u1 w1 {tuple(w1.shape)}"
    # On gfx1250 legacy runs its CK 2-stage branch on g1u0 weights too.
    if not (relu2 or g1u1 or local.get_gfx_runtime() in GFX1250_FAMILY):
        return f"w1 {tuple(w1.shape)} is g1u0 (no separate up projection)"
    if relu2 and (
        local.get_gfx_runtime() != GFX950
        or w1.dtype != dtypes.fp8
        or call["doweight_stage1"]
    ):
        return "Relu2 off gfx950, with int8 or int4 weights or with doweight_stage1"
    return None


def claims(call) -> bool:
    return why_not(call) is None


def takes(problem) -> bool:
    """The dispatch keys this path runs: the key-level counterpart of `claims`."""
    relu2 = problem.activation.activation == ActivationType.Relu2
    return (
        local.key_args_supported(
            problem,
            ARCHS,
            activations=tuple(a.name.lower() for a in ACTIVATIONS),
            g1u0=True,
            pads=True,
        )
        and problem.quant_type == QuantType.per_Tensor
        and problem.w1 in (per_tensor_fp8(), per_tensor_int8(), per_tensor_int4())
        and local.act_in_taken(
            problem,
            per_tensor_fp8() if problem.w1 == per_tensor_int4() else problem.w1,
        )
        and (
            problem.layout.g1u1 != relu2
            or (problem.arch in GFX1250_FAMILY and not relu2)
        )
        and not (
            relu2
            and (
                problem.arch != GFX950
                or problem.w1 != per_tensor_fp8()
                or "doweight_stage1" in problem.features
            )
        )
    )


LOCAL = local.LocalDispatch(SEGMENTS, takes)


# Not graduated: runs only when enabled with AITER_MOEV2=a8w8_pt (or `on`).
PATH = paths.Path(
    NAME,
    claims,
    LOCAL.run,
    why_not=why_not,
    dispatch_record=LOCAL.dispatch_record,
    entry="op",
    resolve=LOCAL.resolve_call,
    staged=LOCAL.run_staged,
    segments=SEGMENTS,
    supported_archs=frozenset(ARCHS),
    takes=takes,
)
paths.register(PATH)
