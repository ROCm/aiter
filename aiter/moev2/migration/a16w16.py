# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `a16w16`: bf16/fp16 activations and weights, unquantized (`QuantType.No`).

Claims `fused_moe_` calls with bf16/fp16 weights (g1u1 or g1u0) on gfx942, gfx950 and
gfx1201, Silu, Gelu, Swiglu or GeluTanh, separated gate/up, padding (ignored: the padded
weights are zero), beta and linear_beta (ignored: no activation here reads them) and a
`quant_dtype_a` equal to the weight dtype; no bias, scatter, other activation dtypes or
HERD routing; a registered presort is consumed and ignored, as in legacy; and the
`deterministic=True` calls legacy runs on its gfx942 bf16 pipeline
(`impl.deterministic`, `deterministic_bf16_moe`, read without a tuned row). On gfx1201,
g1u1 runs gfx1201's bf16 small-M kernel (`hip.small_m`) for the calls legacy runs on
it ahead of its dispatch, and otherwise CK 2-stage, as legacy does: from a tuned row,
else with its defaults (entry `ck_gfx1201`), for any clamp (CK raises for a SiLU one
at launch and applies Swiglu's 7.0 whatever the limit); aiter tests no CK MoE there,
and only #4815's rows tuned there were measured working (todo 1b.2). Elsewhere g1u1
resolves to CK 2-stage (default and tuned rows), FlyDSL 2-stage (tuned rows, and its
untuned kernels for the clamps CK does not apply) or the gfx942 FlyDSL pipelines
(`segments.flydsl_gfx942`, tuned rows), g1u0 to the 1-stage ASM `fmoe` (gfx942, Silu,
fewer than 256 tokens, or a tuned 1-stage row naming an ASM kernel); other g1u0 calls
(legacy's CK 2-stage, wrong for g1u0, todo 5.3), any other tuned row and a 2-stage call
whose second lookup after the sort raises or is declined are declined back to the legacy
code. The activation clamp (`moe_limits.activation_clamp` of the caller's swiglu_limit):
CK applies Swiglu's 7.0 and no SiLU clamp, so a SiLU clamp or another Swiglu one (inf:
none) runs on FlyDSL, a tuned FlyDSL row or its untuned kernels (bf16, preshuffled
weights, `model_dim` and `inter_dim` multiples of 128, no padding or doweight_stage1;
not on gfx1201, where CK runs it as above); elsewhere the call is declined back to the
legacy code.

On gfx1250 (and gfx1250-strict) legacy raises for g1u1 weights not gate/up
interleaved; it keys the interleaved ones with MXFP4 activations (fp8 under
AITER_FORCE_A8W4), which `QuantType.No` leaves bf16, and runs CK 2-stage on them (no
tuned row names the arch), g1u0 too (no 1-stage key there: CK 2-stage reads w1 as
gate and up halves, todo 5.3), as v2 does (not run on gfx1250 hardware, todo 5.164).

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

from aiter import QuantType, dtypes

from .. import paths
from ..archs import GFX942, GFX950, GFX1201, GFX1250_FAMILY
from ..segments.asm import AsmFmoe1Stage
from ..segments.ck import CkGemm1, CkGemm2
from ..segments.deterministic import (
    BF16,
    DeterministicFlydslGemm1Bf16,
    DeterministicFlydslGemm2Bf16,
    DeterministicWholeGraph,
    whole_graph,
)
from ..segments.flydsl_gfx942 import SEGMENTS as GFX942_SEGMENTS
from ..segments.mxfp4 import FlydslGemm1, FlydslGemm2
from ..segments.quant import QuantA1, QuantInter
from ..segments.small_m import SmallMBf16, small_m_inputs
from ..segments.sort import Sort
from . import local

NAME = "a16w16"
ARCHS = (GFX942, GFX950, GFX1201, *GFX1250_FAMILY)
SEGMENTS = (
    Sort(),
    QuantA1(),
    CkGemm1(),
    QuantInter(),
    CkGemm2(),
    FlydslGemm1(),
    FlydslGemm2(),
    *GFX942_SEGMENTS,
    AsmFmoe1Stage(),
    SmallMBf16(),
    DeterministicWholeGraph(),
    DeterministicFlydslGemm1Bf16(),
    DeterministicFlydslGemm2Bf16(),
)


def why_not(call):
    """Why this path does not claim the `fused_moe_` call, or None if it does."""
    return local.why_not(
        call,
        (QuantType.No,),
        ARCHS,
        (dtypes.bf16, dtypes.fp16),
        g1u0=True,
        pads=True,
        deterministic=(BF16,),
    )


def claims(call) -> bool:
    return why_not(call) is None


def takes(problem) -> bool:
    """The dispatch keys this path runs: the key-level counterpart of `claims`."""
    return (
        local.key_args_supported(problem, ARCHS, g1u0=True, pads=True)
        and problem.quant_type == QuantType.No
        and problem.w1.dtype in (dtypes.bf16, dtypes.fp16)
        and local.act_in_taken(problem, problem.w1)
    )


LOCAL = local.LocalDispatch(SEGMENTS, takes)


def tuned_tables(call):
    """The legacy tuned tables the call reads (`paths.Path.tuned_tables`): none for
    the calls legacy runs on its small-M kernel or its deterministic whole graph before
    its dispatch reads one (`small_m_inputs`, `deterministic.whole_graph`)."""
    return None if small_m_inputs(call) or whole_graph(call) else paths.FMOE


# AITER_MOEV2=a16w16 until tests/moe_dispatch/gpu_differential.py passes on an arch.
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
    tuned_tables=tuned_tables,
)
paths.register(PATH)
