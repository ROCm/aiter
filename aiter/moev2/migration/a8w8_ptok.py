# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `a8w8_ptok`: 8-bit activations, per-token scales.

Claims `fused_moe_` calls with per-token weights on gfx942/gfx950: fp8 (the arch's fp8,
g1u1), int8 (g1u1 or g1u0, without doweight_stage1, which no ASM stage 1 runs), or int4
packed in `uint32` (g1u1, with fp8 activations); Silu, Gelu, Swiglu or GeluTanh,
separated gate/up, padding (ignored: the padded weights are zero), beta and linear_beta
(ignored: no activation here reads them) and a `quant_dtype_a` equal to the activation
dtype legacy picks (fp8 for int4 weights, else the weight dtype); no bias, scatter, other
activation dtypes or HERD routing; a registered presort is consumed and ignored, as in
legacy; and the `deterministic=True` fp8 calls legacy runs on its gfx942 FP8 pipeline
(the gfx942 FlyDSL prefill segments at the config of the call's tile, read without a
tuned row). Today fp8 otherwise resolves to 1-stage ASM `fmoe` or CK 2-stage (default;
most tuned rows), ASM stage 1 + CK stage 2, or the gfx942 FlyDSL pipelines
(`segments.flydsl_gfx942`); g1u1 int8 to 1-stage ASM
`fmoe` or ASM stage 1 + CK stage 2 (default) or CK 2-stage (tuned); int4 to CK 2-stage;
g1u0 int8 to 1-stage ASM `fmoe_int8_g1u0` (gfx942, more than 32 tokens). Tuned 1-stage
rows run 1-stage ASM `fmoe` (FLAT too). Other g1u0 int8 calls (legacy's ASM stage 1 + CK
stage 2, which has g1u1 kernels only, todo 5.3), any other tuned row and a 2-stage call
whose second lookup after the sort raises or is declined are declined back to the legacy
code. The activation clamp (`moe_limits.activation_clamp` of the caller's swiglu_limit):
the CK and ASM kernels apply Swiglu's 7.0 only, the gfx942 FlyDSL pipelines any Swiglu
clamp; a SiLU clamp runs on fp8 CK stage 1 (non-split SiLU instances, `inter_dim % 128
== 0`) or the gfx942 FlyDSL pipelines, and reads the swiglu_limit table first
(`tuned_table.limit_lookup`). A clamp no segment applies is declined back to the legacy
code.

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

from aiter import QuantType, dtypes

from .. import paths
from ..archs import GFX942, GFX950, GFX1250_FAMILY
from ..segments.asm import AsmFmoe1Stage, AsmStage1
from ..segments.ck import (
    CkGemm1,
    CkGemm2,
    per_token_fp8,
    per_token_int4,
    per_token_int8,
)
from ..segments.deterministic import FP8, whole_graph
from ..segments.flydsl_gfx942 import SEGMENTS as GFX942_SEGMENTS
from ..segments.quant import QuantA1, QuantInter
from ..segments.sort import Sort, SortFlat
from . import local

NAME = "a8w8_ptok"
ARCHS = (GFX942, GFX950, *GFX1250_FAMILY)
SEGMENTS = (
    Sort(),
    SortFlat(),
    QuantA1(),
    CkGemm1(),
    AsmStage1(),
    QuantInter(),
    CkGemm2(),
    AsmFmoe1Stage(),
    *GFX942_SEGMENTS,
)


def why_not(call):
    """Why this path does not claim the `fused_moe_` call, or None if it does."""
    return local.why_not(
        call,
        (QuantType.per_Token,),
        ARCHS,
        (dtypes.fp8, dtypes.i8, torch.uint32),
        g1u0=call["w1"].dtype == dtypes.i8,
        pads=True,
        deterministic=(FP8,),
    )


def claims(call) -> bool:
    return why_not(call) is None


def takes(problem) -> bool:
    """The dispatch keys this path runs: the key-level counterpart of `claims`."""
    return (
        local.key_args_supported(
            problem,
            ARCHS,
            g1u0=problem.w1 == per_token_int8(),
            pads=True,
        )
        and problem.quant_type == QuantType.per_Token
        and problem.w1 in (per_token_fp8(), per_token_int8(), per_token_int4())
        and local.act_in_taken(
            problem,
            per_token_fp8() if problem.w1 == per_token_int4() else problem.w1,
        )
    )


LOCAL = local.LocalDispatch(SEGMENTS, takes)


def tuned_tables(call):
    """The legacy tuned tables the call reads (`paths.Path.tuned_tables`): none for
    the calls legacy runs on its deterministic whole graph before its dispatch reads
    one (`deterministic.whole_graph`)."""
    return None if whole_graph(call) else paths.FMOE


# AITER_MOEV2=a8w8_ptok until tests/moe_dispatch/gpu_differential.py passes on an arch.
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
