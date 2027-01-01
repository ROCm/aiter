# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `a16w4`: bf16 activations into MXFP4 weights (fp4 in 1x32 groups, e8m0 scales).

Claims `fused_moe_` calls with `QuantType.per_1x32` and fp4x2 weights on gfx942 and
gfx950 whose activations are bf16 (the `policy.py` choice or `quant_dtype_a`): Swiglu
and SiTUv2 (g1u1), GELU and SiLU (g1u1, gfx950 only: legacy runs CK's fp4 x fp4
instances for them, which have no gfx942 code, and SiLU on the FlyDSL a16w4 kernels)
and gate-only Relu2, separated or interleaved gate/up,
without global scales, scatter, HERD routing or deterministic mode, with
num_local_tokens and caller activation scales, which no kernel reads (ignored, as in
legacy; not the a1_scale of fp8 activations, which legacy casts to bf16 without it:
`local.per_1x32_scale_dropped`); a registered presort is consumed and ignored, as in
legacy. Today these resolve
to CK-Tile (Swiglu: interleaved, split-K, or
without a kernelName1; Relu2; SiLU interleaved at split-K sizes), the FlyDSL a16w4
heuristic (SiTUv2; Swiglu where CK-Tile is unsafe; SiLU where legacy's #9336 route
takes it, gate and up separated or interleaved), CK 2-stage (GELU, and SiLU off that
route with gate and up separated, whose activations `quant.a1` quantizes to MXFP4 as
legacy does), or a tuned FlyDSL a16w4 row or `swiglu_mxfp4_bf16_cktile` row. SiLU
with bias, which legacy's CK and CK-Tile branches drop and its a16w4 guard rejects on
the FlyDSL route, and interleaved SiLU off the FlyDSL and CK-Tile kernels that read it
are not taken. Calls with
`doweight_stage1` are declined (but for GELU on CK): legacy's CK-Tile faults on them
(todo 5.5) and its a16w-mix FlyDSL stages never apply the routing weights (todo 5.70).
The CK branch for the activations that stay bf16 (Relu2 outside the CK-Tile Relu2
branch, i.e. on gfx942, with fp16 output or weights not both preshuffled, and without
split-K; SiTUv2 outside FlyDSL and CK-Tile), where CK has no bf16 x fp4 instance (nor
any fp4-weight instance on gfx942) and legacy raises at launch or in its SiTUv2 guard;
GELU on CK-Tile split-K (legacy hands CK-Tile fp4 activations, which it has no instance
for); interleaved calls outside the CK-Tile interleaved branch (legacy runs FlyDSL
kernels for separated weights there, todo 5.8; for SiTUv2 legacy raises first, as the
executor's a16w4 guard does), Relu2 with g1u1, bias or `doweight_stage1` (legacy
raises), the alias rows outside the CK-Tile branches (ASM stage 1 + CK stage 2) and
any other tuned row are declined back to the legacy code.
Tuned Swiglu 1-stage rows (all FLAT) run 1-stage ASM `fmoe`; the SiTUv2 ones never run:
legacy discards them on preshuffled weights, as v2 does, and raises before the dispatch
on unshuffled ones, which v2 declines.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import GateMode

from .. import paths
from ..archs import GFX942, GFX950
from ..segments.asm import AsmFmoe1Stage
from ..segments.ck import CkGemm1, CkGemm2
from ..segments.ck_tile import (
    CktileGemm1,
    CktileGemm2,
    cktile_interleaved_swiglu,
    cktile_split_k,
    flydsl_a16w4_silu,
)
from ..segments.mxfp4 import FlydslGemm1, FlydslGemm2, a16w4, mxfp4
from ..segments.quant import QuantA1, QuantInter
from ..segments.sort import Sort, SortFlat
from ..shapes import get_inter_dim
from . import local

NAME = "a16w4"
ARCHS = (GFX942, GFX950)
SEGMENTS = (
    Sort(),
    SortFlat(),
    QuantA1(),
    CkGemm1(),
    CktileGemm1(),
    FlydslGemm1(),
    QuantInter(),
    CkGemm2(),
    CktileGemm2(),
    FlydslGemm2(),
    AsmFmoe1Stage(),
)

ACTIVATIONS = (
    ActivationType.Swiglu,
    ActivationType.Situv2,
    ActivationType.Gelu,
    ActivationType.Silu,
    ActivationType.Relu2,
)
GATE_MODES = (GateMode.SEPARATED, GateMode.INTERLEAVE)
# Taken on gfx950 only: CK's fp4-weight instances, which legacy runs them on, have no
# gfx942 code, and the FlyDSL a16w4 SiLU route is gfx950's.
GFX950_ONLY = {ActivationType.Gelu: "GELU", ActivationType.Silu: "SiLU"}


def why_not(call):
    """Why this path does not claim the `fused_moe_` call, or None if it does."""
    reason = local.why_not(
        call,
        (QuantType.per_1x32,),
        ARCHS,
        (dtypes.fp4x2,),
        act_dtypes=(dtypes.bf16,),
        act_dtype_arg=True,
        activations=ACTIVATIONS,
        gate_modes=GATE_MODES,
        bias=True,
        act_params=True,
        pads=True,
        g1u0=True,
    )
    if reason is not None:
        return reason
    activation = ActivationType(call["activation"])
    if activation in GFX950_ONLY and get_gfx_runtime() != GFX950:
        return (
            f"{GFX950_ONLY[activation]} on {get_gfx_runtime()}, where CK's fp4 "
            "instances have no code"
        )
    # Relu2 is gate-only, the others g1u1; legacy raises for Relu2 with g1u1, bias or
    # doweight_stage1.
    relu2 = activation == ActivationType.Relu2
    w1, w2 = call["w1"], call["w2"]
    if (w1.shape[1] == 2 * get_inter_dim(w1.shape, w2.shape)[2]) == relu2:
        if relu2:
            return f"Relu2 with g1u1 w1 {tuple(w1.shape)}"
        return f"w1 {tuple(w1.shape)} is not g1u1"
    if relu2 and (
        call["doweight_stage1"] or any(call[n] is not None for n in ("bias1", "bias2"))
    ):
        return "Relu2 with bias or doweight_stage1"
    return None


def claims(call) -> bool:
    return why_not(call) is None


def takes(problem) -> bool:
    """The dispatch keys this path runs: the key-level counterpart of `claims`."""
    relu2 = problem.activation.activation == ActivationType.Relu2
    silu = problem.activation.activation == ActivationType.Silu
    return (
        local.key_args_supported(
            problem,
            ARCHS,
            activations=tuple(a.name.lower() for a in ACTIVATIONS),
            gate_modes=GATE_MODES,
            act_params=True,
            bias=True,
            pads=True,
            g1u0=True,
        )
        and problem.quant_type == QuantType.per_1x32
        and problem.w1 == mxfp4()
        and problem.act_in == a16w4()
        # Relu2 is gate-only; legacy raises for g1u1, bias or doweight_stage1.
        and problem.layout.g1u1 != relu2
        and not (relu2 and {"bias1", "bias2", "doweight_stage1"} & problem.features)
        and (problem.activation.activation not in GFX950_ONLY or problem.arch == GFX950)
        and not (silu and {"bias1", "bias2"} & problem.features)
        and (
            problem.gate_mode == GateMode.SEPARATED
            or cktile_interleaved_swiglu(problem)
            or (silu and (flydsl_a16w4_silu(problem) or cktile_split_k(problem)))
        )
    )


LOCAL = local.LocalDispatch(SEGMENTS, takes)

# AITER_MOEV2=a16w4 until tests/moe_dispatch/gpu_differential.py passes on an arch.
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
