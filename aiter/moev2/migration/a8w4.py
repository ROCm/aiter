# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `a8w4`: mxfp8 activations into MXFP4 weights (1x32 groups, e8m0 scales).

Claims `fused_moe_` calls with `QuantType.per_1x32` and g1u1 fp4x2 weights on gfx950,
gfx942 and gfx1250 (below, g1u0 too) whose activations are fp8 (the `policy.py` choice
or `quant_dtype_a`), Silu, Swiglu or SiTUv2, separated or interleaved gate/up
(separated only on gfx942), without global scales, scatter or HERD routing, with
num_local_tokens, and caller activation scales: fp8 activations with their a1_scale,
and the scales no kernel reads, an a2_scale or the a1_scale of bf16/fp16 activations
(ignored, as in legacy; `local.per_1x32_scale_dropped`); a registered presort replaces
the auxiliary sort where
it matches, as in legacy (`sort.presorted_routing`), and is consumed and ignored
otherwise. The
`deterministic=True` calls legacy runs on its gfx950 MXFP4 pipeline run it
(`flydsl.gemm1_deterministic`, `flydsl.gemm2_deterministic`) without the key's lookup;
the lookup legacy makes after the sort still logs. On gfx950 these resolve to the FlyDSL
heuristic (gate/up interleaved), CK-Tile (interleaved Swiglu), or a tuned FlyDSL, MXMOE
or Opus row (FlyDSL, layout-v2, Opus or CK-Tile stage 2); legacy discards Opus rows for
weights not both preshuffled, with expert_mask or a stage 2 bias, and MXMOE rows under
EP that are BM16, or without an atomic or reduce layout GEMM2. Interleaved keys outside
the FlyDSL heuristic and the CK-Tile interleaved Swiglu branch, the padded CK default
(legacy's CK ignores the padding), rows with a `cktile_*` kernelName1 (legacy passes
them to its default branches, past which it runs ASM stage 1 under that name, todo 5.17;
no shipped row wins a lookup with one), and any other tuned row are declined back to the
legacy code. Interleaved calls that legacy's grouped gfx1250 branch takes (a gfx1250
device, or AITER_USE_GROUPED_GEMM with gfx1250 named by the build variables or
AITER_FORCE_GFX1250; both weight scales set, not expert_mask with `doweight_stage1` on
tokens, and not AITER_DISABLE_GROUPED_A8W4=1; todo 5.26) are not claimed. Separated
gate/up that no tuned row covers is declined too: legacy raises for it on gfx950, as
FlyDSL's fp8 stage 1 reads interleaved gate/up only and CK has no kernel for it.

On gfx1250 (and gfx1250-strict) the path takes the calls of fp8 activations
(AITER_FORCE_A8W4, or `quant_dtype_a`) that legacy's grouped branch leaves to its
2-stage dispatch, gate and up interleaved (legacy raises for separated ones there) or
g1u0, not on weights placed for the grouped kernels (`local.iod_placed`, legacy
raises): the FlyDSL heuristic, CK-Tile (interleaved Swiglu, split-K, every other
Swiglu) and CK, as legacy picks them there (no tuned row names gfx1250), g1u0 and
doweight_stage1 included, which these kernels misread or fault on as on gfx950 (todo
5.3, 5.162). Those kernels are not verified on gfx1250 hardware (todo 5.164).

gfx942 has no scaled MFMA, so only its own kernels run there, from tuned rows: the
`_g942` FlyDSL stage 1 with the a16w4 stage 2, and the 1-stage SiTUv2 ASM kernel, both on
w1 relaid by `shuffle_weight_a8w4_gfx942` (tagged `a8w4_gfx942_layout`; the path claims
such weights on gfx942 only), also on fp8 activations the caller quantized, with their
a1_scale, which the `_g942` stage 1 reads as legacy hands them to it (its `_qi` names
raise for them, as in legacy). It takes separated gate/up there; the rest is declined,
where legacy runs CK or CK-Tile, which build no fp4 instance for gfx942.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import GateMode

from .. import paths
from ..archs import GFX942, GFX950, GFX1250_FAMILY
from ..segments.asm import AsmFmoe1Stage
from ..segments.ck import CkGemm1, CkGemm2
from ..segments.ck_tile import (
    CktileGemm1,
    CktileGemm2,
    cktile_interleaved_swiglu,
    flydsl_mxfp4,
)
from ..segments.deterministic import (
    MXFP4,
    DeterministicFlydslGemm1,
    DeterministicFlydslGemm2,
)
from ..segments.mxfp4 import (
    FlydslGemm1,
    FlydslGemm1Gfx942,
    FlydslGemm1Gfx942Raw,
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
    mxfp8,
)
from ..segments.opus import OpusGemm1, OpusGemm1Layout, OpusGemm2, OpusGemm2Mxmoe
from ..segments.quant import QuantA1, QuantInter
from ..segments.sort import Sort, SortAux
from . import local

NAME = "a8w4"
ARCHS = (GFX942, GFX950, *GFX1250_FAMILY)
SEGMENTS = (
    Sort(),
    SortAux(),
    QuantA1(),
    CkGemm1(),
    CktileGemm1(),
    FlydslGemm1(),
    FlydslGemm1Quant(),
    FlydslGemm1Layout(),
    FlydslGemm1Gfx942(),
    FlydslGemm1Gfx942Raw(),
    MxmoeGemm1(),
    MxmoeGemm1Raw(),
    MxmoeGemm1Unsorted(),
    OpusGemm1(),
    OpusGemm1Layout(),
    QuantInter(),
    CkGemm2(),
    CktileGemm2(),
    FlydslGemm2(),
    FlydslLayoutGemm2(),
    FlydslLayoutGemm2Scatter(),
    MxmoeGemm2(),
    OpusGemm2(),
    OpusGemm2Mxmoe(),
    AsmFmoe1Stage(),
    DeterministicFlydslGemm1(),
    DeterministicFlydslGemm2(),
)

ACTIVATIONS = (ActivationType.Silu, ActivationType.Swiglu, ActivationType.Situv2)
GATE_MODES = (GateMode.SEPARATED, GateMode.INTERLEAVE)


def why_not(call):
    """Why this path does not claim the `fused_moe_` call, or None if it does."""
    reason = local.why_not(
        call,
        (QuantType.per_1x32,),
        ARCHS,
        (dtypes.fp4x2,),
        act_dtypes=(dtypes.fp8,),
        act_dtype_arg=True,
        activations=ACTIVATIONS,
        gate_modes=GATE_MODES,
        bias=True,
        act_params=True,
        pads=True,
        gfx942_relaid=True,
        deterministic=(MXFP4,),
    )
    if (
        reason is None
        and GateMode(call["gate_mode"]) != GateMode.SEPARATED
        and get_gfx_runtime() == GFX942
    ):
        reason = "gate/up not separated on gfx942"
    if reason is None and local.legacy_grouped_gfx1250(call):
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
            tuned_table=True,
        )
        and problem.quant_type == QuantType.per_1x32
        and problem.w1 == mxfp4()
        and problem.act_in == mxfp8()
        and (
            problem.gate_mode == GateMode.SEPARATED
            or problem.arch in GFX1250_FAMILY
            or (
                problem.arch != GFX942
                and (flydsl_mxfp4(problem) or cktile_interleaved_swiglu(problem))
            )
        )
    )


LOCAL = local.LocalDispatch(SEGMENTS, takes)

# AITER_MOEV2=a8w4 until tests/moe_dispatch/gpu_differential.py passes on an arch.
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
