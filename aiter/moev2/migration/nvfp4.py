# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `nvfp4`: NVFP4 weights (fp4x2 with E4M3 block scales and per-expert global
scales, `w1_global_scale` / `w2_global_scale`) on gfx950's NVFP4 MoE.

Claims `fused_moe_` calls with fp4x2 weights and a global scale on gfx950 (legacy's
`moe_nvfp4.prepare` raises on any other arch), whatever the quant type and
`quant_dtype_a` (legacy's NVFP4 branch reads neither: its kernels take the bf16 or fp16
activations), with SwiGLU and gate and up separated, g1u1, without bias, padding,
scatter, HERD routing or deterministic mode (legacy raises for the rest: its
deterministic pipelines take bf16 weights, or MXFP4 ones with gate and up interleaved).
They run on `nvfp4.moe`, the whole graph legacy's `get_2stage_cfgs` returns first for
them, without a tuned lookup or a log line (`segments/nvfp4.py`); a registered presort
is consumed and ignored with legacy's warning. Calls `_fused_moe_nvfp4` raises for are
declined back to legacy, which raises there: the keys its capabilities refuse, and a
Swiglu limit of 0, which legacy's NVFP4 MoE refuses though its key reads it as 7.0.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

from aiter import ActivationType, QuantType, dtypes

from .. import paths
from ..archs import GFX950
from ..segments.nvfp4 import Nvfp4Moe
from . import local

NAME = "nvfp4"
ARCHS = (GFX950,)
SEGMENTS = (Nvfp4Moe(),)

ACTIVATIONS = (ActivationType.Swiglu,)


def why_not(call):
    """Why this path does not claim the `fused_moe_` call, or None if it does."""
    if call["w1_global_scale"] is None and call["w2_global_scale"] is None:
        return "no w1_global_scale / w2_global_scale"
    return local.why_not(
        call,
        tuple(QuantType.__members__.values()),
        ARCHS,
        (dtypes.fp4x2,),
        act_dtype_arg=True,
        activations=ACTIVATIONS,
        global_scales=True,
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
            global_scale=True,
        )
        and "global_scale" in problem.features
        and problem.w1.dtype == dtypes.fp4x2
    )


LOCAL = local.LocalDispatch(SEGMENTS, takes)


def refused_limit(call) -> bool:
    """A Swiglu limit of 0: `_fused_moe_nvfp4` takes None or 7.0 only, though 0 means
    7.0 (`moe_limits.activation_clamp`) and the key reads it so."""
    limit = call["swiglu_limit"]
    return limit is not None and limit == 0


def run(call):
    """`LOCAL.run`; a call with a `refused_limit` goes back to legacy, which raises."""
    if refused_limit(call):
        return paths.DECLINED
    return LOCAL.run(call)


def resolve_call(call):
    """`LOCAL.resolve_call`; None for a call `run` declines."""
    if refused_limit(call):
        return None
    return LOCAL.resolve_call(call)


# AITER_MOEV2=nvfp4 until tests/moe_dispatch/gpu_differential.py passes on an arch.
PATH = paths.Path(
    NAME,
    claims,
    run,
    why_not=why_not,
    dispatch_record=LOCAL.dispatch_record,
    entry="op",
    resolve=resolve_call,
    segments=SEGMENTS,
    supported_archs=frozenset(ARCHS),
    takes=takes,
    tuned_tables=None,
)
paths.register(PATH)
