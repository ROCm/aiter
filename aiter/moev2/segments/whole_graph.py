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

import dataclasses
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
from aiter.ops.moe_limits import SWIGLU_DEFAULT_LIMIT, caller_swiglu_limit

from .. import hooks
from ..dispatch import kernel_names
from ..dispatch.buf import CALL_INPUT, Buf
from ..dispatch.ops import Op
from ..problem import FrozenMap, ScaleSpec
from .base import RUNTIME, RUNTIME_CLAMPS, Params, RowRejection, Segment, with_clamps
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


# The quant type names of `run_flydsl_moe_gfx942`'s FP8 configs.
_FP8_QUANT_NAMES = {
    QuantType.per_Token: "ptpc",
    QuantType.per_Tensor: "per_tensor",
    QuantType.per_1x128: "per_1x128",
}


def _gfx942_default_layout(p) -> bool:
    """A gfx942 g1u1 call the default FlyDSL whole graph runs: preshuffled weights,
    gate and up separated (`gate_mode`, and w1 not tagged `gate_up_interleave=True`),
    bf16 input, and no bias, prequantized activations, scatter, padding or EP."""
    return (
        p.arch == "gfx942"
        and p.is_g1u1
        and p.fully_shuffled
        and p.gate_mode is GateMode.SEPARATED
        and p.layout.gate_up_interleave is not True
        and p.in_dtype in (None, dtypes.bf16)
        and not p.features & {"bias1", "bias2", "act_scales", "scatter"}
        and not (p.layout.hidden_pad or p.layout.intermediate_pad)
        and not p.is_ep
    )


def flydsl_clamps_by_default(p) -> bool:
    """Legacy `get_2stage_cfgs` runs a gfx942 per-token FP8 SiLU it clamps, where CK's
    clamping stage 1 cannot (`inter_dim` not a multiple of 128, or activations other
    than FP8), on the default FlyDSL whole graph (`fused_moe_gfx942.default_config`),
    which clamps."""
    ck_clamps = p.shape.inter_dim % 128 == 0 and p.act_in.dtype == dtypes.fp8
    return (
        _gfx942_default_layout(p)
        and p.activation.activation == ActivationType.Silu
        and p.activation.swiglu_limit is not None
        and not ck_clamps
        and p.quant_type == QuantType.per_Token
        and p.w1.dtype == dtypes.fp8
        and "doweight_stage1" not in p.features
    )


def flydsl_applies_swiglu(p) -> bool:
    """A gfx942 FP8 Swiglu with a clamp other than the 7.0 CK and ASM build in (legacy
    runs them at 7.0), which the FlyDSL whole graph applies: fnuz weights and
    activations, per-token, per-tensor or per_1x128, bf16 output (with stage-1
    routing weights too)."""
    return (
        _gfx942_default_layout(p)
        and p.activation.kind == "swiglu"
        and p.activation.swiglu_limit != SWIGLU_DEFAULT_LIMIT
        and p.quant_type in _FP8_QUANT_NAMES
        and {p.w1.dtype, p.w2.dtype, p.act_in.dtype} == {torch.float8_e4m3fnuz}
        and p.out_dtype == dtypes.bf16
    )


def _decode_cannot_run(shape) -> bool:
    """The decode and batch-1 kernels run up to 256 tokens, with `model_dim` a multiple
    of 256 and `inter_dim` of 64, as their split-K and batch-1 kernels assert."""
    return shape.m > 256 or shape.model_dim % 256 or shape.inter_dim % 64


def _default_config(p, prefill=False):
    """`fused_moe_gfx942.default_config` for the call's token count (the prefill
    pipeline at any with `prefill`); None where the backend would refuse the call: an
    output other than the bf16 input (it converts no dtype), activations or weights
    other than fnuz FP8 (the FP8 dtype it runs), a shape the config does not run, or a
    caller's `block_size_M` other than its BLOCK_M (but for per_1x128, whose row block
    is internal to the backend)."""
    from aiter.ops.flydsl.fused_moe_gfx942 import Config, config_runs, default_config

    if p.out_dtype != dtypes.bf16:
        return None
    if {p.act_in.dtype, p.w1.dtype} != {torch.float8_e4m3fnuz}:
        return None
    s = p.shape
    config = default_config(s.m, prefill=prefill)
    parsed = Config.from_string(config)
    if not parsed.use_prefill and _decode_cannot_run(s):
        return None
    block_size_M = p.extras.get("block_size_M")
    if (
        block_size_M is not None
        and block_size_M != parsed.BLOCK_M
        and p.quant_type != QuantType.per_1x128
    ):
        return None
    args = (s.m, s.model_dim, s.inter_dim, s.experts, s.topk, p.quant_type)
    return config if config_runs(config, *args) else None


def _flydsl_unsupported(p, gfx942_impl, gelu_row):
    """What of the call a FlyDSL whole-graph row cannot run, as `fused_moe.get_2stage_cfgs`
    discards it (None: nothing). The gfx942 backend (`gfx942_impl`) also runs
    num_local_tokens and doweight_stage1, and GELU on a row keyed on it (`gelu_row`)."""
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
    if "num_local_tokens" in p.features and not gfx942_impl:
        return "num_local_tokens"
    if p.layout.hidden_pad or p.layout.intermediate_pad:
        return "hidden/intermediate padding"
    if p.gate_mode is not GateMode.SEPARATED:
        return f"gate mode {p.gate_mode.value!r}"
    if (
        p.activation.activation not in (ActivationType.Silu, ActivationType.Swiglu)
        and not gelu_row
    ):
        return f"activation {p.activation.activation}"
    return None


def _gfx950_per_token_row(p, kernel_name1) -> bool:
    """A gfx950 per-token FP8 call whose tuned row names a gfx942 FlyDSL whole graph."""
    return (
        p.arch == "gfx950"
        and p.quant_type == QuantType.per_Token
        and p.w1.dtype == dtypes.fp8
        and str(kernel_name1).startswith(_GFX942_IMPL)
    )


def _gfx950_per_token_pair(p, found):
    """The CK / ASM pair a gfx950 per-token FlyDSL row replaced, as legacy
    `get_2stage_cfgs` falls back to it, or None (the default heuristics): none is kept,
    or the call clamps its SiLU and the pair's stage 1 is not a non-split CK SiLU one.
    """
    replaced, replaced_tier = found.replaced
    if replaced is None or replaced_tier != found.tier:
        return None
    return _clamping_pair(p, dict(replaced))


def _clamping_pair(p, pair):
    """`pair`, or None (the default heuristics) where the call clamps its SiLU and the
    pair's stage 1 is not a non-split CK SiLU one, as legacy `_limit_row_clamps_silu`
    decides for a gfx950 row."""
    if (
        pair is not None
        and p.arch == "gfx950"
        and p.activation.activation == ActivationType.Silu
        and p.activation.swiglu_limit is not None
        and (
            "_silu_" not in str(pair.get("kernelName1", ""))
            or int(pair.get("ksplit", 0) or 0) > 1
        )
    ):
        return None
    return pair


def gfx942_blockscale(p, row, logs, found):
    """For a gfx942 or gfx950 per_1x128 call whose tuned row names a FlyDSL whole graph, as in
    legacy `get_2stage_cfgs`: `(row, pair)`, the row to run (None: the default
    heuristics, with the line legacy logs appended to `logs`) and the CK block-scale
    pair it falls back to where its kernels cannot run the call (None: the default
    heuristics). A gfx950 per-token row falls back to the pair it replaced
    (`_gfx950_per_token_pair`); other calls keep `(row, None)`. `found`: the
    `tuned_table.Found` the row was selected from (whether it is keyed on the call's
    activation, and the CK row it replaced)."""
    if _gfx950_per_token_row(p, row.get("kernelName1", "")):
        return row, _gfx950_per_token_pair(p, found)
    if not (
        p.arch in ("gfx942", "gfx950")
        and p.quant_type == QuantType.per_1x128
        and p.w1.dtype == dtypes.fp8
        and str(row.get("kernelName1", "")).startswith(_GFX942_IMPL)
    ):
        return row, None
    activation = p.activation.activation
    if not found.exact:
        # The CK rows these rows replaced name their activation, so they were never in
        # the activation-agnostic table: such a call had no tuned row.
        line = (
            f"[fused_moe] FlyDSL block-scale config {row['kernelName1']!r} is tuned for "
            f"another activation than {p.log_keys()}; using default heuristics"
        )
        logs.append((logging.INFO, line))
        return None, None
    from aiter.ops.flydsl.fused_moe_gfx942 import (
        BLOCK_SCALE_LOCAL_CONFIG_GFX950,
        BLOCK_SCALE_SORTED_CONFIG,
        config_runs,
        row_config,
    )

    config = row_config(row["kernelName1"])
    replaced, replaced_tier = found.replaced
    if (
        replaced is not None
        and replaced_tier == found.tier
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
    # The live row count is a device value: with few rows a wide row block pads every
    # expert more than the pair's does, and a narrower pipeline loses less.
    local_config = None
    if "num_local_tokens" in p.features and config.use_prefill:
        if p.arch == "gfx950":
            if config.BLOCK_M >= 128:
                local_config = BLOCK_SCALE_LOCAL_CONFIG_GFX950
        elif (
            pair is not None
            and config.BLOCK_M > pair["block_m"] == 16
            and p.shape.model_dim % 512 == 0
        ):
            local_config = BLOCK_SCALE_SORTED_CONFIG
    # That pipeline has its own shape limits (inter_dim % 256, ...).
    if local_config is not None and config_runs(
        local_config,
        p.shape.m,
        p.shape.model_dim,
        p.shape.inter_dim,
        p.shape.experts,
        p.shape.topk,
        QuantType.per_1x128,
    ):
        name = make_fused_moe_impl_kernel_name("flydsl_gfx942", local_config)
        row = dict(row, kernelName1=name, block_m=row_config(name).BLOCK_M)
    return row, _clamping_pair(p, pair)


class WholeGraph(Segment):
    """A whole-graph implementation (`impl__<name>__<config>`): one segment for the
    whole chain, from the sort to the reduce. A tuned row names it; the ranking runs
    legacy's default one for a clamped SiLU (`flydsl_clamps_by_default`), and for a
    Swiglu clamp CK and ASM do not apply (`flydsl_applies_swiglu`)."""

    name = "impl.whole_graph"
    reach = "ranked"
    prefixes = (kernel_names.IMPL,)
    covers = (Op.SORT, Op.REDUCE)

    @property
    def capabilities(self):
        """Swiglu at the call's clamp; SiLU too for the per-token and 1x128 pipelines
        (`fused_moe_gfx942.runs_clamped_silu`)."""
        swiglu = FrozenMap({"swiglu": frozenset({RUNTIME})})
        return (
            with_clamps(a8w8_per_tensor_caps(), swiglu)
            + with_clamps(
                a8w8_per_token_caps() + a8w8_blockscale_caps(), RUNTIME_CLAMPS
            )
            + with_clamps(a16w16_caps(), swiglu)
        )

    def reads(self, p):
        return (CALL_INPUT,)

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    def check_row(self, p, row, kernel_name1="", fallback=None, exact=False):
        """As `Segment.check_row`; `fallback` is the CK pair a rejected gfx942
        block-scale row runs instead (`gfx942_blockscale`), for the warning; `exact`:
        the row is keyed on the call's activation (a GELU row runs only then)."""
        if kernel_name1.startswith("impl__flydsl_"):
            gfx942_impl = kernel_name1.startswith("impl__flydsl_gfx942__")
            per_token = _gfx950_per_token_row(p, kernel_name1)
            if per_token and not exact:
                # A row of another activation: the call keeps the pair where the
                # pair names no activation either, else the default heuristics.
                return RowRejection(None)
            unsupported = _flydsl_unsupported(
                p,
                gfx942_impl,
                gelu_row=gfx942_impl
                and p.activation.activation == ActivationType.Gelu
                and exact,
            )
            if unsupported is not None:
                using = "default heuristics"
                if fallback is not None:
                    block_scale = "blkscale" in str(fallback.get("kernelName1", ""))
                    pair = "CK block-scale pair" if block_scale else "pair it replaced"
                    using = f"the {pair} (block_m={fallback['block_m']})"
                return RowRejection(
                    f"[fused_moe] discarding FlyDSL whole-graph config for "
                    f"{p.log_keys()}: unsupported {unsupported}; using {using}"
                )
        if p.is_ep:
            return RowRejection(None)
        return None

    def param_space(self, p):
        """The configs legacy `FmoeTuner.e2e_tune` (`--e2e_tune`) times and keeps: those
        of `get_tune_space()` its shape probe (`Config.unsupported_reason` without the
        quant type) keeps where `run_flydsl_moe_gfx942` runs: bf16 output, g1u1, no
        doweight (the tuner refuses it); bf16 weights unquantized or fp8 fnuz weights
        per-token, per-tensor or per-1x128, or gfx950 OCP fp8 per-token or per-1x128;
        Silu, Swiglu or Gelu; the config valid for
        the call's quant type (per-1x128 Swiglu only on the prefill pipeline); the
        decode configs up to 256 tokens, with `model_dim` a multiple of 256 and
        `inter_dim` of 64, as their split-K and batch-1 kernels assert. None where
        dispatch discards a gfx942 row (`check_row`, the row keyed on the call's
        activation as a tuned one is), or EP."""
        if (
            not self.accepts(p)
            or not p.is_g1u1
            or p.out_dtype != dtypes.bf16
            or "doweight_stage1" in p.features
            or p.is_ep
        ):
            return ()
        operand_dtypes = {p.w1.dtype, p.w2.dtype, p.act_in.dtype}
        bf16 = p.quant_type == QuantType.No and operand_dtypes == {dtypes.bf16}
        fp8 = (
            p.arch == "gfx942"
            and p.quant_type in _FP8_QUANT_NAMES
            and operand_dtypes == {torch.float8_e4m3fnuz}
        ) or (
            p.arch == "gfx950"
            and p.quant_type in (QuantType.per_Token, QuantType.per_1x128)
            and operand_dtypes == {torch.float8_e4m3fn}
        )
        gelu = p.activation.activation == ActivationType.Gelu
        if not (bf16 or fp8) or _flydsl_unsupported(p, True, gelu) is not None:
            return ()
        from aiter.ops.flydsl.fused_moe_gfx942 import Config, _Problem, get_tune_space

        s = p.shape
        probe = _Problem(
            batch=s.m,
            experts=s.experts,
            gateup_dim=2 * s.inter_dim,
            hidden_dim=s.model_dim,
            model_dim=s.model_dim,
            inter_dim=s.inter_dim,
            topk=s.topk,
            quant_type="no" if bf16 else "",
        )
        problems = [probe]
        if fp8:
            problems.append(
                dataclasses.replace(probe, quant_type=_FP8_QUANT_NAMES[p.quant_type])
            )
        block_scale_swiglu = (
            p.quant_type == QuantType.per_1x128
            and p.activation.activation == ActivationType.Swiglu
        )
        out = []
        for config_string in get_tune_space():
            config = Config.from_string(config_string)
            if any(config.unsupported_reason(q) is not None for q in problems):
                continue
            if not config.use_prefill and (_decode_cannot_run(s) or block_scale_swiglu):
                continue
            name = make_fused_moe_impl_kernel_name("flydsl_gfx942", config_string)
            out.append(Params(kernel=name, block_m=config.BLOCK_M))
        return tuple(out)

    def default_params(self, p):
        """The FlyDSL whole graph of `fused_moe_gfx942.default_config` for the call's
        token count where legacy runs it (`flydsl_clamps_by_default`), or where it
        applies a Swiglu clamp CK and ASM do not (`flydsl_applies_swiglu`; the prefill
        pipeline for per_1x128, whose decode and batch-1 kernels run no Swiglu), if the
        backend runs the call (`_default_config`); None elsewhere."""
        from aiter.ops.flydsl.fused_moe_gfx942 import Config

        if flydsl_clamps_by_default(p):
            config = _default_config(p)
        elif flydsl_applies_swiglu(p):
            config = _default_config(p, prefill=p.quant_type == QuantType.per_1x128)
        else:
            config = None
        if config is None:
            return None
        name = make_fused_moe_impl_kernel_name("flydsl_gfx942", config)
        return Params(
            kernel=name,
            impl=resolve_fused_moe_impl(name),
            block_m=Config.from_string(config).BLOCK_M,
            ksplit=0,
        )

    def build(self, p, params):
        return params.impl

    def execute(self, run, params):
        c = run.c
        metadata = run.metadata
        if metadata.full_impl is None:
            raise NotImplementedError(f"{self.name}: no whole-graph implementation")
        hidden_states = c["hidden_states"]
        tokens = run.token_num if hidden_states is None else hidden_states.shape[0]
        if tokens == 0:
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
            # gfx942 keys its compiles on the value: AOT prebuilds a Swiglu's None,
            # not the 7.0 it means.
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
