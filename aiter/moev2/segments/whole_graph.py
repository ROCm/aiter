# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Whole-graph implementations named `impl__<name>__<config>` in tuned tables.

The implementation is looked up in `aiter.fused_moe_registry` (e.g. `flydsl_gfx942`,
registered by aiter.ops.flydsl) and runs the whole MoE from a `FusedMoeRequest`.

Migration only: it runs the shipped `impl__flydsl_gfx942__*` rows as legacy does and is
deleted with the legacy code. A new kernel is a chain of segments, not a whole-graph
implementation.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import functools

from aiter import ActivationType, dtypes
from aiter.fused_moe_registry import (
    FusedMoeImplResolutionError,
    FusedMoeRequest,
    resolve_fused_moe_impl,
)
from aiter.ops.flydsl.moe_common import GateMode

from .. import hooks
from ..dispatch import kernel_names, tuned
from ..dispatch.buf import CALL_INPUT, Buf
from ..dispatch.ops import Op
from ..problem import ScaleSpec
from .base import RowRejection, Segment
from .ck import a8w8_per_tensor_caps, a8w8_per_token_caps, a16w16_caps

__all__ = ["FusedMoeImplResolutionError", "WholeGraph", "resolve_fused_moe_impl"]


class WholeGraph(Segment):
    """A tuned row's whole-graph implementation (`impl__<name>__<config>`): one
    segment for the whole chain, from the sort to the reduce."""

    name = "impl.whole_graph"
    reach = "tuned"
    prefixes = (kernel_names.IMPL,)
    covers = (Op.SORT, Op.REDUCE)

    @property
    def capabilities(self):
        return a8w8_per_tensor_caps() + a8w8_per_token_caps() + a16w16_caps()

    def reads(self, p):
        return (CALL_INPUT,)

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    def check_row(self, p, row, kernel_name1=""):
        if kernel_name1.startswith("impl__flydsl_"):
            # As in fused_moe.get_2stage_cfgs: the gfx942 backend also runs
            # num_local_tokens and doweight_stage1, and GELU on a row tuned for it.
            gfx942_impl = kernel_name1.startswith("impl__flydsl_gfx942__")
            gfx942_gelu_row = (
                gfx942_impl
                and p.activation.activation == ActivationType.Gelu
                and tuned.lookup(p, (tuned.table_for(p)[0], {})) is row
            )
            unsupported = None
            if not p.fully_shuffled:
                unsupported = "both w1 and w2 must be marked is_shuffled=True"
            elif "bias1" in p.features or "bias2" in p.features:
                unsupported = "per-expert bias"
            elif "doweight_stage1" in p.features and not gfx942_impl:
                unsupported = "doweight_stage1=True"
            elif p.in_dtype is not None and p.in_dtype != dtypes.bf16:
                unsupported = f"activation dtype {p.in_dtype}"
            elif "scatter" in p.features:
                unsupported = "stage2_scatter"
            elif "act_scales" in p.features:
                unsupported = "prequantized activations"
            elif "num_local_tokens" in p.features and not gfx942_impl:
                unsupported = "num_local_tokens"
            elif p.layout.hidden_pad or p.layout.intermediate_pad:
                unsupported = "hidden/intermediate padding"
            elif p.gate_mode is not GateMode.SEPARATED:
                unsupported = f"gate mode {p.gate_mode.value!r}"
            elif (
                p.activation.activation
                not in (ActivationType.Silu, ActivationType.Swiglu)
                and not gfx942_gelu_row
            ):
                unsupported = f"activation {p.activation.activation}"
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

    def execute(self, run, params):
        c = run.c
        metadata = run.metadata
        if metadata.full_impl is None:
            raise NotImplementedError(f"{self.name}: no whole-graph implementation")
        request = FusedMoeRequest(
            hidden_states=c["hidden_states"],
            w1=c["w1"],
            w2=c["w2"],
            topk_weight=c["topk_weight"],
            topk_ids=c["topk_ids"],
            expert_mask=c["expert_mask"],
            activation=c.activation,
            quant_type=c.quant_type,
            doweight_stage1=c["doweight_stage1"],
            w1_scale=c["w1_scale"],
            w2_scale=c["w2_scale"],
            a1_scale=c["a1_scale"],
            a2_scale=c["a2_scale"],
            block_size_m=run.block_size_M,
            ksplit=metadata.ksplit,
            num_local_tokens=c["num_local_tokens"],
            moe_sorting_dispatch_policy=c["moe_sorting_dispatch_policy"],
            dtype=c.dtype,
            hidden_pad=c["hidden_pad"],
            intermediate_pad=c["intermediate_pad"],
            bias1=c["bias1"],
            bias2=c["bias2"],
            swiglu_limit=c["swiglu_limit"],
            beta=c["beta"],
            linear_beta=c["linear_beta"],
            gate_mode=c.gate_mode,
            q_dtype_a=run.q_dtype_a,
            q_dtype_w=c["w1"].dtype,
            w1_global_scale=c["w1_global_scale"],
            w2_global_scale=c["w2_global_scale"],
        )
        full_call = functools.partial(metadata.full_impl, request)
        hooks.record_kernel("whole_graph", full_call)
        run.values["out"] = full_call()
