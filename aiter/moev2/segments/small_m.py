# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Segment `hip.small_m`: gfx1201's bf16 small-M MoE kernel (`fmoe_g1u1_bf16_small_m`,
csrc/kernels/fmoe_g1u1_bf16_small_m.cu), one launch from the unsorted routes to the
output.

Legacy `_fused_moe_impl` runs it ahead of its dispatch, so ahead of any tuned row and
without the lines its lookup logs, for an unquantized bf16 g1u1 SiLU call of the
kernel's shapes on CUDA tensors, without the arguments the kernel does not take
(`_can_use_bf16_g1u1_small_m_direct`). `small_m_inputs` is that check, the call fact
`CallFacts.bf16_small_m`: the keys bucket the token count, so they cannot tell; without
the fact the segment is not feasible and a key resolves as legacy's `get_2stage_cfgs`
does. The segment is `ahead_of_dispatch`: where it is feasible the resolver reads no
tuned row, and `LocalDispatch` logs no lookup for the call.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import functools

import torch

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.moe_limits import normalize_swiglu_limit

from .. import hooks
from ..archs import GFX1201
from ..dispatch.buf import CALL_INPUT, Buf
from ..dispatch.ops import Op
from ..problem import FrozenMap, ScaleSpec, scale_spec
from .base import Cap, Params, Segment

KERNEL = "fmoe_g1u1_bf16_small_m"
# The kernel's shapes: token counts, model_dim, inter_dim, experts and topk.
TOKENS = (1, 2, 3, 4, 8, 16)
MODEL_DIM = 2048
INTER_DIMS = (128, 256)
EXPERTS = 256
TOPK = 8
_SCALES = ("w1_scale", "w2_scale", "a1_scale", "a2_scale")


def _arg(call, name, default=None):
    """`call[name]`, or `default` for an argument the entry does not have."""
    try:
        return call[name]
    except KeyError:
        return default


def _layout(weight) -> bool:
    """Unshuffled, or `shuffle_weight`'s (16, 16) layout with gate and up separated."""
    if not getattr(weight, "is_shuffled", False):
        return True
    return (
        getattr(weight, "aiter_shuffle_layout", None) == (16, 16)
        and not getattr(weight, "gate_up_interleave", False)
        and not getattr(weight, "aiter_shuffle_is_guinterleave", False)
    )


def small_m_inputs(call) -> bool:
    """`CallFacts.bf16_small_m`: legacy `_fused_moe_impl` runs the call (its arguments,
    or the prologue's `executor.Call`) on the kernel: gfx1201, an unquantized bf16 g1u1
    SiLU call without a clamp, of the kernel's shapes and exact token counts, int32 ids
    and fp32 weights, every tensor on one CUDA device, weights unshuffled or in the
    (16, 16) layout, and none of the arguments the kernel does not take. Without a clamp
    is a `swiglu_limit` of None, 0 or inf: legacy checks the limit
    `_normalize_moe_dispatch_contract` normalized for SiLU (0 and inf to None)."""
    if get_gfx_runtime() != GFX1201:
        return False
    hidden_states, w1, w2 = call["hidden_states"], call["w1"], call["w2"]
    topk_ids, topk_weight = call["topk_ids"], call["topk_weight"]
    if (
        QuantType(call["quant_type"]) != QuantType.No
        or ActivationType(call["activation"]) != ActivationType.Silu
        or topk_ids.dim() != 2
        or w2.dim() != 3
    ):
        return False
    token, topk = topk_ids.shape
    inter_dim = w2.shape[2]
    dtype = hidden_states.dtype if call["dtype"] is None else call["dtype"]
    tensors = (hidden_states, w1, w2, topk_ids, topk_weight)
    limit = call["swiglu_limit"]
    return (
        dtype == dtypes.bf16
        and token in TOKENS
        and topk == TOPK
        and inter_dim in INTER_DIMS
        and hidden_states.shape == (token, MODEL_DIM)
        and w1.shape == (EXPERTS, 2 * inter_dim, MODEL_DIM)
        and w2.shape == (EXPERTS, MODEL_DIM, inter_dim)
        and topk_weight.shape == topk_ids.shape
        and all(t.is_cuda and t.device == hidden_states.device for t in tensors)
        and hidden_states.dtype == w1.dtype == w2.dtype == dtypes.bf16
        and topk_ids.dtype == dtypes.i32
        and topk_weight.dtype == dtypes.fp32
        and call["expert_mask"] is None
        and _arg(call, "ep_source_token_map") is None
        and not call["doweight_stage1"]
        and all(call[name] is None for name in _SCALES)
        and call["num_local_tokens"] is None
        and call["moe_sorting_dispatch_policy"] == 0
        and not call["hidden_pad"]
        and not call["intermediate_pad"]
        and call["bias1"] is None
        and call["bias2"] is None
        and _arg(call, "splitk", 0) in (0, 1)
        and (limit is None or normalize_swiglu_limit(limit) is None)
        and _arg(call, "beta") is None
        and _arg(call, "linear_beta") is None
        and GateMode(call["gate_mode"]) == GateMode.SEPARATED
        and _layout(w1)
        and _layout(w2)
    )


class SmallMBf16(Segment):
    """`fmoe_g1u1_bf16_small_m`: routing, both GEMMs, SiLU and the weighted reduction in
    one launch, on the unsorted topk ids and weights."""

    name = "hip.small_m"
    covers = (Op.SORT, Op.REDUCE)
    reach = "ahead"
    ahead_of_dispatch = True
    skips_presort_warning = True

    @property
    def capabilities(self):
        bf16 = frozenset({scale_spec(QuantType.No, dtypes.bf16)})
        return (
            Cap(
                arch=frozenset({GFX1201}),
                act_in=bf16,
                w1=bf16,
                w2=bf16,
                out_dtype=frozenset({dtypes.bf16}),
                activation=frozenset({"silu"}),
                gate_mode=frozenset({"separated"}),
                g1u1=frozenset({True}),
                facts=FrozenMap({"bf16_small_m": True}),
            ),
        )

    def reject_reason(self, p):
        reason = super().reject_reason(p)
        if reason is not None:
            return reason
        s = p.shape
        if (
            s.model_dim != MODEL_DIM
            or s.experts != EXPERTS
            or s.topk != TOPK
            or s.inter_dim not in INTER_DIMS
            or s.m > max(TOKENS)
        ):
            return f"shape {s} is not one of {KERNEL}'s"
        return None

    def reads(self, p):
        return (CALL_INPUT,)

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    def default_params(self, p):
        return Params(kernel=KERNEL, impl=None, block_m=None, ksplit=0)

    def execute(self, run, params):
        c = run.c
        hidden_states, w1, w2 = c["hidden_states"], c["w1"], c["w2"]
        device = hidden_states.device
        output = c["output"]
        if output is None:
            output = torch.empty((c.M, c.model_dim), dtype=run.dtype, device=device)
        act_workspace = torch.empty(
            (c.M * c.topk, c.inter_dim), dtype=run.dtype, device=device
        )
        launch = functools.partial(
            aiter.fmoe_g1u1_bf16_small_m,
            output,
            hidden_states.contiguous(),
            w1.contiguous(),
            w2.contiguous(),
            c["topk_ids"].contiguous(),
            c["topk_weight"].contiguous(),
            act_workspace,
            c.topk,
            bool(getattr(w1, "is_shuffled", False)),
            bool(getattr(w2, "is_shuffled", False)),
        )
        hooks.record_kernel("whole_graph", launch)
        launch()
        run.values["out"] = output
