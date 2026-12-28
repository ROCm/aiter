# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `a8w8_blockscale`: fp8 activations in 1x128 groups, fp8 weights in 128x128 blocks.

Claims `fused_moe_` calls with `QuantType.per_1x128` or `per_128x128` (which the legacy
code remaps to `per_1x128`) and g1u1 fp8 weights (the arch's fp8) on gfx942, gfx950 and
gfx1201, Silu, Gelu, Swiglu or GeluTanh, separated gate/up, padding (ignored: the padded
weights are zero), no bias, scatter, caller-chosen activation dtypes, beta or
linear_beta, HERD routing, deterministic mode or registered presort, outside
AITER_ONLINE_TUNE. Today these resolve to 1-stage ASM `fmoe_fp8_blockscale_g1u1`
(default, in its region), CK 2-stage (default elsewhere, with the 1x128 block_m and
split-K; most tuned rows), ASM stage 1 + CK stage 2, a tuned 1-stage row (FLAT too) or
the FlyDSL gfx942 whole graph (tuned rows, with legacy's fallback to the CK block-scale
pair); any other tuned row is declined back to the legacy code, as is a 2-stage call
whose second lookup after the sort raises or is declined. As in legacy, Swiglu raises
(its CK module does not build, todo 5.62), and so does GeluTanh under split-K (todo
5.63). The activation clamp (`moe_limits.activation_clamp` of the caller's
swiglu_limit): a SiLU clamp runs on CK stage 1 without split-K (non-split SiLU
instances, `inter_dim % 128 == 0`) or the whole graph, never 1-stage ASM, and reads the
swiglu_limit table first (`tuned_table.limit_lookup`); a clamp no segment applies is
declined back to the legacy code.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

from aiter import QuantType, dtypes

from .. import paths
from ..segments.asm import AsmFmoe1Stage, AsmStage1Blockscale
from ..segments.ck import CkGemm1, CkGemm2, blockscale_fp8
from ..segments.quant import QuantA1, QuantA1Transposed, QuantInter
from ..segments.sort import Sort, SortFlat
from ..segments.whole_graph import WholeGraph
from . import local

NAME = "a8w8_blockscale"
ARCHS = ("gfx942", "gfx950", "gfx1201")
SEGMENTS = (
    Sort(),
    SortFlat(),
    QuantA1(),
    QuantA1Transposed(),
    CkGemm1(),
    AsmStage1Blockscale(),
    QuantInter(),
    CkGemm2(),
    WholeGraph(),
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
    )


def claims(call) -> bool:
    return why_not(call) is None


def takes(problem) -> bool:
    """The dispatch keys this path runs: the key-level counterpart of `claims`."""
    return (
        local.key_args_supported(problem, ARCHS, pads=True)
        and problem.quant_type == QuantType.per_1x128
        and problem.w1 == blockscale_fp8()
        and problem.act_in == blockscale_fp8()
    )


LOCAL = local.LocalDispatch(SEGMENTS, takes)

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
    segments=SEGMENTS,
    supported_archs=frozenset(ARCHS),
    takes=takes,
)
paths.register(PATH)
