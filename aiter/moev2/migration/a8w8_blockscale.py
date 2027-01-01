# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `a8w8_blockscale`: fp8 activations in 1x128 groups, fp8 weights in 128x128 blocks.

Claims `fused_moe_` calls with `QuantType.per_1x128` or `per_128x128` (which the legacy
code remaps to `per_1x128`) and g1u1 fp8 weights (the arch's fp8) on gfx942, gfx950
and gfx1201, Silu, Gelu, Swiglu or GeluTanh, separated gate/up, padding (ignored: the
padded weights are zero), beta and linear_beta (ignored: no activation here reads them)
and a `quant_dtype_a` of fp8; no bias, scatter, other activation dtypes or HERD
routing; a registered presort is consumed and ignored, as in legacy; and the
`deterministic=True` calls legacy runs on its gfx942 FP8 pipeline (the gfx942 FlyDSL
prefill segments at the config of the call's tile, read without a tuned row). On
gfx1201 they run CK 2-stage, as legacy does: from a tuned row, else with its defaults
(entry `ck_gfx1201`); aiter tests no CK MoE there, and only #4815's rows tuned there
were measured working (todo 1b.2). Elsewhere the others resolve to
1-stage ASM `fmoe_fp8_blockscale_g1u1` (default, in its region), CK 2-stage (default
elsewhere, with the 1x128 block_m and split-K; most tuned rows), ASM stage 1 + CK stage
2, a tuned 1-stage row (FLAT too), the gfx942 FlyDSL pipelines
(`segments.flydsl_gfx942`, tuned rows, with legacy's fallback to the CK block-scale
pair) or the gfx942 FlyDSL FP8 block-scale pipeline
(`segments.flydsl_gfx942_blockscale`, tuned rows, with legacy's checks of the row and
of the call); any other tuned row is declined back to the legacy code, as is a 2-stage
call whose second lookup after the sort raises or is declined. As in legacy, Swiglu
raises (its CK module does not build, todo 5.62), and so does GeluTanh under split-K
(todo 5.63). The activation clamp (`moe_limits.activation_clamp` of the caller's
swiglu_limit): a SiLU clamp runs on CK stage 1 without split-K (non-split SiLU
instances, `inter_dim % 128 == 0`) or the gfx942 FlyDSL pipelines, never 1-stage ASM,
and reads the swiglu_limit table first (`tuned_table.limit_lookup`); a clamp no segment
applies is declined back to the legacy code.

On gfx1250 (and gfx1250-strict) legacy raises for g1u1 weights not gate/up interleaved;
it keys and quantizes the interleaved ones and g1u0 ones (read as gate and up halves,
todo 5.3) with MXFP4 activations (fp8 under
AITER_FORCE_A8W4) and runs CK 2-stage on them (no tuned row names the arch), as v2 does
(not run on gfx1250 hardware, todo 5.164).

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

from aiter import QuantType, dtypes

from .. import paths
from ..archs import GFX942, GFX950, GFX1201, GFX1250_FAMILY
from ..segments.asm import AsmFmoe1Stage, AsmStage1Blockscale
from ..segments.ck import CkGemm1, CkGemm2, blockscale_fp8
from ..segments.deterministic import FP8, whole_graph
from ..segments.flydsl_gfx942 import SEGMENTS as GFX942_SEGMENTS
from ..segments.flydsl_gfx942_blockscale import SEGMENTS as GFX942_BLOCKSCALE_SEGMENTS
from ..segments.quant import QuantA1, QuantA1Transposed, QuantInter
from ..segments.sort import Sort, SortFlat
from . import local

NAME = "a8w8_blockscale"
ARCHS = (GFX942, GFX950, GFX1201, *GFX1250_FAMILY)
SEGMENTS = (
    Sort(),
    SortFlat(),
    QuantA1(),
    QuantA1Transposed(),
    CkGemm1(),
    AsmStage1Blockscale(),
    QuantInter(),
    CkGemm2(),
    *GFX942_SEGMENTS,
    *GFX942_BLOCKSCALE_SEGMENTS,
    AsmFmoe1Stage(),
)


def why_not(call):
    """Why this path does not claim the `fused_moe_` call, or None if it does."""
    return local.why_not(
        call,
        (QuantType.per_1x128, QuantType.per_128x128),
        ARCHS,
        (dtypes.fp8,),
        pads=True,
        deterministic=(FP8,),
    )


def claims(call) -> bool:
    return why_not(call) is None


def takes(problem) -> bool:
    """The dispatch keys this path runs: the key-level counterpart of `claims`."""
    return (
        local.key_args_supported(problem, ARCHS, pads=True)
        and problem.quant_type == QuantType.per_1x128
        and problem.w1 == blockscale_fp8()
        and local.act_in_taken(problem, blockscale_fp8())
    )


LOCAL = local.LocalDispatch(SEGMENTS, takes)


def tuned_tables(call):
    """The legacy tuned tables the call reads (`paths.Path.tuned_tables`): none for
    the calls legacy runs on its deterministic whole graph before its dispatch reads
    one (`deterministic.whole_graph`)."""
    return None if whole_graph(call) else paths.FMOE


# AITER_MOEV2=a8w8_blockscale until tests/moe_dispatch/gpu_differential.py passes on an
# arch.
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
