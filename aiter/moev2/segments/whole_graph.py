# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Whole-graph implementations named `impl__<name>__<config>` in tuned tables.

The implementation is looked up in `aiter.fused_moe_registry` (e.g. `flydsl_gfx942`,
registered by aiter.ops.flydsl) and runs the whole MoE from a `FusedMoeRequest`.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import math

from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe_registry import FusedMoeImplResolutionError, resolve_fused_moe_impl
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.moe_limits import gfx942_row_keeps_row_count

from ..dispatch import kernel_names, tuned
from ..dispatch.buf import CALL_INPUT, Buf
from ..dispatch.ops import Op
from ..problem import ScaleSpec
from .base import RowRejection, Segment
from .ck import (
    a8w8_per_tensor_caps,
    a8w8_per_token_caps,
    a16w16_caps,
    int8_per_tensor_caps,
)

__all__ = ["FusedMoeImplResolutionError", "WholeGraph", "resolve_fused_moe_impl"]


def replaced_row(p, row):
    """The tuned CK / ASM row that the gfx942 FlyDSL `row` of this call replaced
    (`_tag` flydsl_fallback), looked up in the table as it was before the FlyDSL
    rows; None when it replaced none (as in fused_moe.get_2stage_cfgs)."""
    table = getattr(tuned.table_for(p), "replaced", None)
    replaced = tuned.lookup(p, table) if table else None
    if replaced is None or replaced.get("kernelName1") == row.get("kernelName1"):
        return None
    return replaced


def whole_graph_unsupported(p, row, kernel_name1):
    """What of the call a FlyDSL whole-MoE row cannot run, or None."""
    # As in fused_moe.get_2stage_cfgs: the gfx942 backend also runs
    # num_local_tokens and doweight_stage1, and GELU on a row tuned for it.
    gfx942_impl = kernel_name1.startswith("impl__flydsl_gfx942__")
    gfx942_gelu_row = (
        gfx942_impl
        and p.activation.activation == ActivationType.Gelu
        and tuned.lookup(p, (tuned.table_for(p)[0], {})) is row
    )
    s = p.shape
    if not p.fully_shuffled:
        return "both w1 and w2 must be marked is_shuffled=True"
    if "bias1" in p.features or "bias2" in p.features:
        return "per-expert bias"
    if "doweight_stage1" in p.features and not gfx942_impl:
        return "doweight_stage1=True"
    if p.in_dtype is not None and p.in_dtype != dtypes.bf16:
        return f"activation dtype {p.in_dtype}"
    if "scatter" in p.features:
        return "stage2_scatter"
    if "act_scales" in p.features:
        return "prequantized activations"
    if "num_local_tokens" in p.features and not (
        gfx942_impl
        and (
            (
                _swiglu_limit_is_active(p.activation.swiglu_limit)
                and p.activation.activation == ActivationType.Silu
            )
            or gfx942_row_keeps_row_count(
                kernel_name1,
                p.quant_type,
                p.activation.activation == ActivationType.Swiglu,
                s.m * s.topk,
                s.experts,
                replaced_row(p, row) is not None,
            )
        )
    ):
        return "num_local_tokens"
    if p.layout.hidden_pad or p.layout.intermediate_pad:
        return "hidden/intermediate padding"
    if p.gate_mode is not GateMode.SEPARATED:
        return f"gate mode {p.gate_mode.value!r}"
    if (
        p.activation.activation not in (ActivationType.Silu, ActivationType.Swiglu)
        and not gfx942_gelu_row
    ):
        return f"activation {p.activation.activation}"
    return None


def _swiglu_limit_is_active(swiglu_limit) -> bool:
    # fused_moe._swiglu_limit_is_active: a finite positive clamp bound.
    try:
        value = float(swiglu_limit)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and value > 0.0


def gfx942_row_cannot_run(p, row, kernel_name1):
    """What of the call a gfx942 FlyDSL row that replaced a tuned CK / ASM row does
    not run, or None (as in fused_moe.get_2stage_cfgs): such a call is looked up in
    the table as it was before the FlyDSL rows."""
    block_size_M = p.extras.get("block_size_M")
    swiglu_limit = p.activation.swiglu_limit
    if p.is_ep:
        return "expert_mask"
    if block_size_M is not None and int(block_size_M) != int(row["block_m"]):
        return f"block_size_M={block_size_M}"
    if (
        _swiglu_limit_is_active(swiglu_limit)
        and p.activation.activation == ActivationType.Silu
        and p.quant_type != QuantType.per_Token
    ):
        return f"swiglu_limit={swiglu_limit!r}"
    return whole_graph_unsupported(p, row, kernel_name1)


class WholeGraph(Segment):
    name = "impl.whole_graph"
    reach = "tuned"
    prefixes = (kernel_names.IMPL,)
    covers = (Op.SORT, Op.REDUCE)

    @property
    def capabilities(self):
        return (
            a8w8_per_tensor_caps()
            + a8w8_per_token_caps()
            + a16w16_caps()
            + int8_per_tensor_caps()
        )

    def reads(self, p):
        return (CALL_INPUT,)

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    def check_row(self, p, row, kernel_name1=""):
        if kernel_name1.startswith("impl__flydsl_"):
            unsupported = whole_graph_unsupported(p, row, kernel_name1)
            if unsupported is not None:
                return RowRejection(
                    f"[fused_moe] discarding FlyDSL whole-graph config for "
                    f"{p.log_keys()}: unsupported {unsupported}; using default heuristics"
                )
        if p.is_ep:
            return RowRejection(None)
        return None

    def build(self, p, params):
        return params.impl
