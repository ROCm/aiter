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
import logging

import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe_registry import (
    FusedMoeImplResolutionError,
    FusedMoeRequest,
    make_fused_moe_impl_kernel_name,
    resolve_fused_moe_impl,
)
from aiter.ops.flydsl.moe_common import GateMode

from .. import hooks
from ..dispatch import kernel_names, tuned
from ..dispatch.buf import CALL_INPUT, Buf
from ..dispatch.ops import Op
from ..problem import ScaleSpec
from .base import RowRejection, Segment
from .ck import (
    a8w8_blockscale_caps,
    a8w8_per_tensor_caps,
    a8w8_per_token_caps,
    a16w16_caps,
)

__all__ = [
    "FusedMoeImplResolutionError",
    "WholeGraph",
    "gfx942_blockscale",
    "resolve_fused_moe_impl",
]

_GFX942_IMPL = "impl__flydsl_gfx942__"


def _gfx942_blockscale_ck_cfg(cfg, model_dim, inter_dim, activation, doweight_stage1):
    """Legacy `fused_moe._gfx942_blockscale_ck_cfg`: the CK block-scale pair these
    shapes were tuned to before their rows named FlyDSL, as a tuned row, or None."""
    act = {ActivationType.Silu: "silu", ActivationType.Gelu: "gelu"}.get(activation)
    if act is None or model_dim % 128 != 0 or inter_dim % 128 != 0:
        return None
    if model_dim % 256 == 0 and inter_dim % 256 == 0:
        tile, block_m = "256x16x128x256_1x4_MulABScaleExpertWeightA8W8blkscale_v1", 16
    else:
        tile, block_m = "256x64x128x128_1x4_MulABScaleExpertWeightA8W8blkscale_v3", 64
    weight1 = int(bool(doweight_stage1))
    stem = f"{tile}_Nswizzle0_Quant4_MulRoutedWeight"
    return dict(
        cfg,
        kernelName1=f"moe_ck2stages_gemm1_{stem}{weight1}_{act}_F8_F8_B16",
        kernelName2=f"moe_ck2stages_gemm2_{stem}{1 - weight1}_F8_F8_B16",
        block_m=block_m,
        ksplit=0,
        run_1stage=False,
    )


def _tuned_for_its_activation(p) -> bool:
    """Whether the call's tuned row is keyed on the call's activation, at the token tier
    it was found at, rather than found through the activation-agnostic table."""
    keys = p.log_keys()
    tier = tuned.lookup_with_tier(p)[1]
    exact = keys[:2] + (tier,) + keys[3:7] + (str(p.activation.activation),) + keys[8:]
    return exact in tuned.table_for(p)[0]


def gfx942_blockscale(p, row, logs):
    """For a gfx942 per_1x128 call whose tuned row names a FlyDSL whole graph, as in
    legacy `get_2stage_cfgs`: `(row, pair)`, the row to run (None: the default
    heuristics, with the line legacy logs appended to `logs`) and the CK block-scale
    pair it falls back to where its kernels cannot run the call (None: the default
    heuristics). Other calls keep `(row, None)`."""
    if not (
        p.arch == "gfx942"
        and p.quant_type == QuantType.per_1x128
        and p.w1.dtype == dtypes.fp8
        and str(row.get("kernelName1", "")).startswith(_GFX942_IMPL)
    ):
        return row, None
    activation = p.activation.activation
    if not _tuned_for_its_activation(p):
        # The CK rows these rows replaced name their activation, so they were never in
        # the activation-agnostic table: such a call had no tuned row.
        line = (
            f"[fused_moe] FlyDSL block-scale config {row['kernelName1']!r} is tuned for "
            f"another activation than {p.log_keys()}; using default heuristics"
        )
        logs.append((logging.INFO, line))
        return None, None
    from aiter.ops.flydsl.fused_moe_gfx942 import BLOCK_SCALE_SORTED_CONFIG, row_config

    config = row_config(row["kernelName1"])
    replaced, replaced_tier = tuned.lookup_with_tier(p, tuned.flydsl_fallback_table())
    if (
        replaced is not None
        and replaced_tier == tuned.lookup_with_tier(p)[1]
        and str(replaced.get("kernelName1", "")).startswith("moe_ck2stages")
    ):
        pair = dict(replaced)
    else:
        pair = _gfx942_blockscale_ck_cfg(
            row,
            p.shape.model_dim,
            p.shape.inter_dim,
            activation,
            "doweight_stage1" in p.features,
        )
    if (
        "num_local_tokens" in p.features
        and config.use_prefill
        and pair is not None
        and config.BLOCK_M > pair["block_m"] == 16
        and p.shape.model_dim % 512 == 0
    ):
        # The live row count is a device value: with few rows a 32/64-row tile pads
        # every expert more than the pair's 16-row one, and the 16-row pipeline does not.
        name = make_fused_moe_impl_kernel_name(
            "flydsl_gfx942", BLOCK_SCALE_SORTED_CONFIG
        )
        row = dict(row, kernelName1=name, block_m=16)
    return row, pair


class WholeGraph(Segment):
    """A tuned row's whole-graph implementation (`impl__<name>__<config>`): one
    segment for the whole chain, from the sort to the reduce."""

    name = "impl.whole_graph"
    reach = "tuned"
    prefixes = (kernel_names.IMPL,)
    covers = (Op.SORT, Op.REDUCE)

    @property
    def capabilities(self):
        return (
            a8w8_per_tensor_caps()
            + a8w8_per_token_caps()
            + a8w8_blockscale_caps()
            + a16w16_caps()
        )

    def reads(self, p):
        return (CALL_INPUT,)

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    def check_row(self, p, row, kernel_name1="", fallback=None):
        """As `Segment.check_row`; `fallback` is the CK pair a rejected gfx942
        block-scale row runs instead (`gfx942_blockscale`), for the warning."""
        if kernel_name1.startswith("impl__flydsl_"):
            # As in fused_moe.get_2stage_cfgs: the gfx942 backend also runs
            # num_local_tokens and doweight_stage1, and GELU on a row tuned for it.
            gfx942_impl = kernel_name1.startswith("impl__flydsl_gfx942__")
            gfx942_gelu_row = (
                gfx942_impl
                and p.activation.activation == ActivationType.Gelu
                and _tuned_for_its_activation(p)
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
                using = (
                    "default heuristics"
                    if fallback is None
                    else f"the CK block-scale pair (block_m={fallback['block_m']})"
                )
                return RowRejection(
                    f"[fused_moe] discarding FlyDSL whole-graph config for "
                    f"{p.log_keys()}: unsupported {unsupported}; using {using}"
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
        if c["hidden_states"].shape[0] == 0:
            # No tokens (an idle data-parallel rank's dummy step): the lookup
            # rounds 0 up to the 1-token row, whose whole-graph kernels plan for
            # at least one token, so answer here as legacy _fused_moe_impl does:
            # the caller's output when given, else an empty one.
            output = c["output"]
            if output is None:
                output = torch.empty(
                    (0, c.model_dim), dtype=run.dtype, device=run.device
                )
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
            swiglu_limit=c["swiglu_limit"],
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
