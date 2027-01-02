# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `a16wi4`: bf16 activations into int4 weights (`torch.int4` in 1x32 groups, bf16
scales).

Claims `fused_moe_` calls with `QuantType.per_1x32` and `dtypes.i4x2` weights on gfx942
and gfx950 whose activations stay bf16: Silu and SiTUv2, g1u1, separated gate/up,
without global scales, scatter, HERD routing or deterministic mode, with
num_local_tokens and caller activation scales, which no kernel reads (ignored, as in
legacy; not the a1_scale of fp8 activations, which legacy casts to bf16 without it:
`local.per_1x32_scale_dropped`); a registered presort is consumed and ignored, as in
legacy. These resolve
to the legacy untuned a16wi4 FlyDSL fallback or a tuned
FlyDSL `abf16_wint4` row; neither stage quantizes. Calls with `doweight_stage1` (the
a16w-mix stages never apply the routing weights: legacy's output is wrong, todo 5.70),
1-stage tuned rows legacy keeps (the ones it discards, v2 discards too) and any other
tuned row are declined back to the legacy code. Interleaved gate/up is not claimed
(legacy runs the same kernels, todo 5.8).

On gfx1250 (and gfx1250-strict) legacy raises for g1u1 weights not gate/up
interleaved; it keys the interleaved ones and g1u0 ones with MXFP4 activations (fp8
under AITER_FORCE_A8W4) and runs the untuned `abf16_wint4` fallback on the bf16
activations, as v2 does (not run on gfx1250 hardware, todo 5.164).

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

from aiter import ActivationType, QuantType, dtypes
from aiter.ops.flydsl.moe_common import GateMode

from .. import paths
from ..archs import GFX942, GFX950, GFX1250_FAMILY
from ..segments.mxfp4 import FlydslGemm1, FlydslGemm2, a16w4, wi4
from ..segments.quant import QuantA1, QuantInter
from ..segments.sort import Sort
from . import local

NAME = "a16wi4"
ARCHS = (GFX942, GFX950, *GFX1250_FAMILY)
SEGMENTS = (Sort(), QuantA1(), FlydslGemm1(), QuantInter(), FlydslGemm2())

ACTIVATIONS = (ActivationType.Silu, ActivationType.Situv2)
GATE_MODES = (GateMode.SEPARATED,)


def act_dtypes():
    """The activation dtypes legacy runs these kernels with: bf16, or on gfx1250 the
    MXFP4 or fp8 activations it quantizes to there (`policy.resolve_activation_dtype`).
    """
    if local.get_gfx_runtime() in GFX1250_FAMILY:
        return (dtypes.fp4x2, dtypes.fp8)
    return (dtypes.bf16,)


def why_not(call):
    """Why this path does not claim the `fused_moe_` call, or None if it does."""
    return local.why_not(
        call,
        (QuantType.per_1x32,),
        ARCHS,
        (dtypes.i4x2,),
        act_dtypes=act_dtypes(),
        act_dtype_arg=True,
        activations=ACTIVATIONS,
        gate_modes=GATE_MODES,
        bias=True,
        act_params=True,
        pads=True,
    )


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
        and problem.w1 == wi4()
        and local.act_in_taken(problem, a16w4())
    )


LOCAL = local.LocalDispatch(SEGMENTS, takes)

# AITER_MOEV2=a16wi4 until tests/moe_dispatch/gpu_differential.py passes on an arch.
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
