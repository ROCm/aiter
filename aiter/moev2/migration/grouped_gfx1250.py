# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `grouped_gfx1250`: the gfx1250 grouped MoE (segment `grouped_gfx1250`).

Runs the `fused_moe_` calls on a gfx1250 device that `_fused_moe_impl` hands to
`grouped_gemm_gfx1250_a8w4` and that it serves instead of returning None. `claims`:
interleaved gate/up, the grouped switches on, both weight scales, gfx1250 named
(`local.legacy_grouped_gfx1250`), no FlyDSL dispatch context (`MegaMoEGfx1250`, step
4.6b), no `quant_type_a` other than `quant_type` (legacy raises), no deterministic mode
or global scales (legacy checks them before the branch and may raise), and no HERD
routing, post-GEMM2 RMSNorm or `output` with the stage-2 scatter that legacy's checks
refuse. `run` follows `_fused_moe_impl` up to that call: it consumes a registered
presort, which this branch ignores, then the prologue checks and the activation format;
it
declines what the function would not serve (not g1u1 per_1x32, not Silu/Swiglu/SiTUv2,
not fp4 or fp8 activations into fp4x2/uint8 weights, EP with `doweight_stage1`), so
legacy falls through to its 2-stage dispatch as before; then the launch, with the
stage-2 scatter `fused_moe_` builds from its `ep_*` arguments, and the copy into
`output`. On other devices the build variables can name gfx1250 too (todo 5.26); those
calls stay legacy.
"""

from aiter import QuantType, dtypes, presorted_moe
from aiter.jit.utils.chip_info import get_gfx, get_gfx_runtime

from .. import paths
from ..archs import GFX1250, GFX1250_FAMILY
from ..execute import executor
from ..execute.output import _return_output
from ..policy import quant_remap
from ..segments.grouped_gfx1250 import (
    GROUPED,
    dispatch_context,
    stage2_scatter,
)
from ..shapes import get_inter_dim
from . import local

NAME = "grouped_gfx1250"
_UNSUPPORTED_ARGS = ("w1_global_scale", "w2_global_scale")


def _legacy_refuses(call) -> bool:
    """`_fused_moe_impl` raises for the call's HERD routing, post-GEMM2 RMSNorm or
    `output` with the stage-2 scatter (checks the prologue does not make)."""
    topk_ids, topk_weight = call["topk_ids"], call["topk_weight"]
    scatter = call["ep_source_token_map"] is not None
    if scatter and call["output"] is not None:
        return True
    if call["herd_topk"]:
        from aiter.ops.flydsl.kernels.moe_herd_route_psum import HERD_ROUTE_BLOCK

        if (
            get_gfx() != GFX1250
            or topk_ids.shape[1] != call["herd_topk"] + 1
            or topk_weight.shape != topk_ids.shape
            or call["expert_mask"] is not None
            or scatter
            or call["doweight_stage1"]
            or topk_ids.shape[0] > HERD_ROUTE_BLOCK
        ):
            return True
    weight = call["post_gemm2_rms_weight"]
    if weight is None:
        return False
    hidden_states = call["hidden_states"]
    dtype = hidden_states.dtype if call["dtype"] is None else call["dtype"]
    _, model_dim, _ = get_inter_dim(call["w1"].shape, call["w2"].shape)
    return (
        call["doweight_stage1"]
        or call["post_gemm2_rms_eps"] <= 0
        or weight.ndim != 1
        or weight.numel() != model_dim
        or dtype != dtypes.bf16
        or weight.dtype != dtype
        or weight.device != hidden_states.device
        or not weight.is_contiguous()
    )


def claims(call) -> bool:
    if get_gfx_runtime() not in GFX1250_FAMILY or not local.legacy_grouped_gfx1250(
        call
    ):
        return False
    if call["deterministic"] or _legacy_refuses(call):
        return False
    if any(call[name] is not None for name in _UNSUPPORTED_ARGS):
        return False
    if dispatch_context() is not None:
        return False
    quant_type_a = call["quant_type_a"]
    return quant_type_a is None or QuantType(quant_type_a) == QuantType(
        call["quant_type"]
    )


def run(call):
    presorted = presorted_moe.pop_presorted_moe()
    out = _run(call)
    if out is paths.DECLINED and presorted is not None:
        # The legacy code that runs the call consumes it.
        presorted_moe.register_presorted_moe(presorted)
    return out


def _run(call):
    # The route is cached per call signature, which the dispatch context is not in,
    # nor `output`, the post-norm eps, the norm weight's layout or topk_weight's shape.
    if dispatch_context() is not None or _legacy_refuses(call):
        return paths.DECLINED
    c = executor.prologue(call, quant_remap)
    q_dtype_a = local.activation_dtype(call)
    if GROUPED.unsupported(c, q_dtype_a) is not None:
        return paths.DECLINED
    out = GROUPED.launch(c, q_dtype_a, stage2_scatter=stage2_scatter(call))
    if out is None:
        # Before any launch: legacy reruns the checks and falls through.
        return paths.DECLINED
    return _return_output(out, c["output"])


# AITER_MOEV2=grouped_gfx1250 until its GPU differential passes on gfx1250.
PATH = paths.Path(
    NAME,
    claims,
    run,
    entry="op",
    supported_archs=frozenset(GFX1250_FAMILY),
    tuned_tables=None,
)
paths.register(PATH)
