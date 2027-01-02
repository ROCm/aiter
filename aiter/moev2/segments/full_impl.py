# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Legacy whole-graph implementations (`MOEMetadata.full_impl`) as one segment.

`FullImpl` runs `params.impl` on a `FusedMoeRequest` as legacy `_fused_moe_impl` runs a
whole-graph implementation (`run_full_impl`): one segment from the sort to the
reduction, which the plan, the ranking and the tuner cannot see into. Migration only:
the whole graphs legacy runs ahead of its dispatch keep it (`nvfp4.moe`,
`impl.deterministic`) until their kernels run as segments; a new kernel is a chain of
segments.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import functools

import torch

from aiter.fused_moe_registry import FusedMoeRequest
from aiter.ops.moe_limits import caller_swiglu_limit

from .. import hooks
from ..dispatch.buf import CALL_INPUT, Buf
from ..dispatch.ops import Op
from ..problem import ScaleSpec
from .base import Segment


class FullImpl(Segment):
    """A whole-graph implementation, `params.impl`, run on the call's request."""

    covers = (Op.SORT, Op.REDUCE)

    def reads(self, p):
        return (CALL_INPUT,)

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    def build(self, p, params):
        return params.impl

    def execute(self, run, params):
        run_full_impl(run, self.name)


def run_full_impl(run, name):
    """Run `run.metadata.full_impl` on the call as legacy `_fused_moe_impl` runs a
    whole-graph implementation: the `FusedMoeRequest` it builds, or, without tokens,
    the caller's output or an empty one. `name`: the segment's, for the error."""
    c = run.c
    metadata = run.metadata
    if metadata.full_impl is None:
        raise NotImplementedError(f"{name}: no whole-graph implementation")
    hidden_states = c["hidden_states"]
    tokens = run.token_num if hidden_states is None else hidden_states.shape[0]
    if tokens == 0:
        # No tokens (an idle data-parallel rank's dummy step): the lookup
        # rounds 0 up to the 1-token row, whose whole-graph kernels plan for
        # at least one token, so answer here as legacy _fused_moe_impl does:
        # the caller's output when given, else an empty one.
        output = c["output"]
        if output is None:
            output = torch.empty((0, c.model_dim), dtype=run.dtype, device=run.device)
        run.values["out"] = output
        return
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
        # The caller's value, which legacy passes: a backend may key its compiles on
        # it (a Swiglu's None, not the 7.0 it means).
        swiglu_limit=caller_swiglu_limit(c.activation, c["swiglu_limit"]),
        beta=c["beta"],
        linear_beta=c["linear_beta"],
        gate_mode=c.gate_mode,
        q_dtype_a=run.q_dtype_a,
        q_dtype_w=c["w1"].dtype,
        w1_global_scale=c["w1_global_scale"],
        w2_global_scale=c["w2_global_scale"],
        output=c["output"],
    )
    full_call = functools.partial(hooks.run_on_v2, metadata.full_impl, request)
    hooks.record_kernel("whole_graph", full_call)
    run.values["out"] = full_call()
