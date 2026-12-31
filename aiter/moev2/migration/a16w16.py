# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `a16w16`: bf16/fp16 activations and weights, unquantized (`QuantType.No`).

Claims `fused_moe_` calls with bf16/fp16 weights (g1u1 or g1u0) on gfx942, gfx950 and
gfx1201, Silu, Gelu, Swiglu or GeluTanh, separated gate/up, padding (ignored: the padded
weights are zero), no bias, scatter, caller-chosen activation dtypes, beta or
linear_beta, HERD routing, deterministic mode or registered presort. On gfx1201 only
the calls legacy runs on gfx1201's bf16 small-M kernel (`hip.small_m`) ahead of its
dispatch: aiter supports no CK MoE there. Today g1u1 resolves to CK 2-stage
(default and tuned rows), FlyDSL 2-stage (tuned rows, and its untuned kernels for the
clamps CK does not apply) or the FlyDSL gfx942 whole graph (tuned rows), g1u0 to the
1-stage ASM `fmoe` (gfx942, Silu, fewer than 256 tokens, or a tuned 1-stage row naming
an ASM kernel); other g1u0 calls (legacy's CK 2-stage, wrong for g1u0, todo 5.3), any
other tuned row and a 2-stage call whose second lookup after the sort raises or is
declined are declined back to the legacy code. The activation clamp
(`moe_limits.activation_clamp` of the caller's swiglu_limit): CK applies Swiglu's 7.0
and no SiLU clamp, so a SiLU clamp or another Swiglu one (inf: none) runs on FlyDSL, a
tuned FlyDSL row or its untuned kernels (bf16, preshuffled weights, `model_dim` and
`inter_dim` multiples of 128, no padding or doweight_stage1); elsewhere the call is
declined back to the legacy code.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

from aiter import QuantType, dtypes

from .. import paths
from ..segments.asm import AsmFmoe1Stage
from ..segments.ck import CkGemm1, CkGemm2
from ..segments.mxfp4 import FlydslGemm1, FlydslGemm2
from ..segments.quant import QuantA1, QuantInter
from ..segments.small_m import SmallMBf16, small_m_inputs
from ..segments.sort import Sort
from ..segments.whole_graph import WholeGraph
from . import local

NAME = "a16w16"
ARCHS = ("gfx942", "gfx950", "gfx1201")
GFX1201_CK = "CK MoE is not supported on gfx1201"
SEGMENTS = (
    Sort(),
    QuantA1(),
    CkGemm1(),
    QuantInter(),
    CkGemm2(),
    FlydslGemm1(),
    FlydslGemm2(),
    WholeGraph(),
    AsmFmoe1Stage(),
    SmallMBf16(),
)


def why_not(call):
    """Why this path does not claim the `fused_moe_` call, or None if it does."""
    reason = local.why_not(
        call,
        (QuantType.No,),
        ARCHS,
        (dtypes.bf16, dtypes.fp16),
        g1u0=True,
        pads=True,
    )
    gfx1201 = reason is None and local.get_gfx_runtime() == "gfx1201"
    if gfx1201 and not small_m_inputs(call):
        return GFX1201_CK
    return reason


def claims(call) -> bool:
    return why_not(call) is None


def takes(problem) -> bool:
    """The dispatch keys this path runs: the key-level counterpart of `claims`. On
    gfx1201 only problems with the call fact `bf16_small_m`, which no key alone has."""
    if problem.arch == "gfx1201" and not problem.call.bf16_small_m:
        return False
    return (
        local.key_args_supported(problem, ARCHS, g1u0=True, pads=True)
        and problem.quant_type == QuantType.No
        and problem.w1.dtype in (dtypes.bf16, dtypes.fp16)
        and problem.act_in == problem.w1
    )


LOCAL = local.LocalDispatch(SEGMENTS, takes)


def tuned_tables(call):
    """The legacy tuned tables the call reads (`paths.Path.tuned_tables`): none for
    the calls legacy runs on its small-M kernel before its dispatch reads one
    (`small_m_inputs`)."""
    return None if small_m_inputs(call) else paths.FMOE


# AITER_MOEV2=a16w16 until tests/moe_dispatch/gpu_differential.py passes on an arch.
PATH = paths.Path(
    NAME,
    claims,
    LOCAL.run,
    why_not=why_not,
    dispatch_record=LOCAL.dispatch_record,
    entry="op",
    resolve=LOCAL.resolve_call,
    segments=SEGMENTS,
    supported_archs=frozenset(ARCHS),
    takes=takes,
    tuned_tables=tuned_tables,
)
paths.register(PATH)
