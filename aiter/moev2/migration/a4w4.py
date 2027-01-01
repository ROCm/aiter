# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `a4w4`: MXFP4 activations and weights (fp4 in 1x32 groups, e8m0 scales).

Claims `fused_moe_` calls with `QuantType.per_1x32` and g1u1 fp4x2 weights on gfx950
whose activations are fp4 (the `policy.py` choice or `quant_dtype_a`), Silu, Gelu,
Swiglu or SiTUv2, separated or interleaved gate/up, without global scales, scatter, HERD
routing or deterministic mode (a registered presort replaces the auxiliary sort where it
matches, as in legacy, `sort.presorted_routing`, and is consumed and ignored otherwise);
an fp8 `quant_dtype_a2` renames an fp4 FlyDSL layout stage 2 to its fp8 twin, with
num_local_tokens, and caller activation scales: fp4 activations with their a1_scale, and
the scales no kernel reads, an a2_scale or the a1_scale of bf16/fp16 activations
(ignored, as in legacy; not the a1_scale of fp8 activations, which legacy MX-quantizes
without it: `local.per_1x32_scale_dropped`). Today
these resolve to the FlyDSL heuristic (default on preshuffled weights), the MXMOE
heuristic (SiTUv2), CK-Tile (split-K on preshuffled weights; Swiglu without FlyDSL), CK
2-stage (Silu/Gelu default otherwise), or a tuned FlyDSL, FlyDSL layout-v2, MXMOE or CK
row (with a CK-Tile stage 2 or not). The SiTUv2 default without FlyDSL or MXMOE, tuned
CK rows on preshuffled weights (which the legacy code overrides with its defaults), bias
or padding on kernels that take none, interleaved gate/up off MXMOE (the other kernels
take no gate mode, todo 5.8) and any other tuned row are declined back to the legacy
code. Tuned 1-stage rows (FLAT or post-reduction) run 1-stage ASM `fmoe`; the ones
legacy discards, v2 discards too.

On gfx1250 (and gfx1250-strict) the path takes the calls legacy's grouped branch leaves
to its 2-stage dispatch (GELU, no weight scales, expert_mask with doweight_stage1,
AITER_DISABLE_GROUPED_A8W4=1, g1u0), gate and up interleaved (legacy raises for
separated ones there) or g1u0, not on weights placed for the grouped kernels: the
FlyDSL heuristic (separated-layout kernels, which read interleaved w1 as separated,
todo 5.8), CK-Tile (interleaved Swiglu, split-K, every other Swiglu, doweight_stage1
too, which faults on gfx950, 5.162) and CK (interleaved w1 read as separated, g1u0 as
gate and up halves, 5.3), as legacy picks them there (no tuned row names gfx1250), not
verified on gfx1250 hardware (todo 5.164).

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

from aiter import ActivationType, QuantType, dtypes
from aiter.ops.flydsl.moe_common import GateMode

from .. import paths
from ..archs import GFX950, GFX1250_FAMILY
from ..segments.asm import AsmFmoe1Stage
from ..segments.ck import CkGemm1, CkGemm2
from ..segments.ck_tile import CktileGemm1, CktileGemm2
from ..segments.mxfp4 import (
    FlydslGemm1,
    FlydslGemm1Layout,
    FlydslGemm1Quant,
    FlydslGemm2,
    FlydslLayoutGemm2,
    FlydslLayoutGemm2Scatter,
    MxmoeGemm1,
    MxmoeGemm1Raw,
    MxmoeGemm1Unsorted,
    MxmoeGemm2,
    mxfp4,
)
from ..segments.quant import QuantA1, QuantInter
from ..segments.sort import Sort, SortAux, SortFlat, SortPostReduce
from ..shapes import get_inter_dim
from . import local

NAME = "a4w4"
ARCHS = (GFX950, *GFX1250_FAMILY)
SEGMENTS = (
    Sort(),
    SortAux(),
    SortFlat(),
    SortPostReduce(),
    QuantA1(),
    CkGemm1(),
    CktileGemm1(),
    FlydslGemm1(),
    FlydslGemm1Quant(),
    FlydslGemm1Layout(),
    MxmoeGemm1(),
    MxmoeGemm1Raw(),
    MxmoeGemm1Unsorted(),
    QuantInter(),
    CkGemm2(),
    CktileGemm2(),
    FlydslGemm2(),
    FlydslLayoutGemm2(),
    FlydslLayoutGemm2Scatter(),
    MxmoeGemm2(),
    AsmFmoe1Stage(),
)


ACTIVATIONS = (
    ActivationType.Silu,
    ActivationType.Gelu,
    ActivationType.Swiglu,
    ActivationType.Situv2,
)
# Interleaved gate/up runs on MXMOE only (the other a4w4 kernels take no gate mode), but
# on gfx1250, where legacy runs those kernels on it.
GATE_MODES = (GateMode.SEPARATED, GateMode.INTERLEAVE)


# The activations `grouped_gemm_gfx1250_a8w4` runs; on gfx1250 it serves MXFP4
# activations too.
GROUPED_GFX1250_ACTIVATIONS = (
    ActivationType.Silu,
    ActivationType.Swiglu,
    ActivationType.Situv2,
)


def why_not(call):
    """Why this path does not claim the `fused_moe_` call, or None if it does."""
    reason = local.why_not(
        call,
        (QuantType.per_1x32,),
        ARCHS,
        (dtypes.fp4x2,),
        act_dtypes=(dtypes.fp4x2,),
        act_dtype_arg=True,
        activations=ACTIVATIONS,
        gate_modes=GATE_MODES,
        bias=True,
        act_params=True,
        pads=True,
    )
    if (
        reason is None
        and ActivationType(call["activation"]) in GROUPED_GFX1250_ACTIVATIONS
        and call["w1"].shape[1]
        == 2 * get_inter_dim(call["w1"].shape, call["w2"].shape)[2]
        and local.legacy_grouped_gfx1250(call)
    ):
        reason = "interleaved gate/up on legacy's grouped gfx1250 path"
    return reason


def claims(call) -> bool:
    return why_not(call) is None


def takes(problem) -> bool:
    """The dispatch keys this path runs: the key-level counterpart of `claims`."""
    return (
        local.key_args_supported(
            problem,
            ARCHS,
            activations=tuple(a.name.lower() for a in ACTIVATIONS),
            gate_modes=GATE_MODES,
            act_params=True,
            bias=True,
            pads=True,
        )
        and problem.quant_type == QuantType.per_1x32
        and problem.w1 == mxfp4()
        and problem.act_in == mxfp4()
    )


LOCAL = local.LocalDispatch(SEGMENTS, takes)

# AITER_MOEV2=a4w4 until tests/moe_dispatch/gpu_differential.py passes on an arch.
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
