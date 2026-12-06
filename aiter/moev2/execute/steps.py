# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The steps of the ported segments: what `Segment.execute` runs by default.

Statement for statement these are the legacy `_fused_moe_impl` and `fused_moe_2stages`
that the plan's segments reach, cut at the segment boundaries and run in plan order:
the same validation, buffers, kernel launches and benchmark hooks. A pipeline is chosen
per call (`for_run`): `TwoStage` (and a whole-graph implementation), `Mxfp4` for
`per_1x32`, `OneStage` for a 1-stage plan. Each runs its preamble when chosen, before
the first segment, and one method per segment role (`ROLES`, by `covers`). A step
reads and writes the boundary values in `run.values`, by `Buf` kind.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import functools
from dataclasses import replace
from typing import NamedTuple

import torch

from aiter import ActivationType, QuantType, dtypes, logger
from aiter.fused_moe_registry import FusedMoeRequest
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.flydsl.moe_common import (
    _flydsl_stage2_fp8_enabled,
    _mxfp4_intermediate_enabled,
)
from aiter.ops.flydsl.mxfp4_kname import _parse_mxfp4_g1_kname, parse_g2_kname_any
from aiter.ops.moe_limits import normalize_swiglu_limit
from aiter.ops.opus import moe_stage2_a8w4 as _opus_a8w4
from aiter.ops.opus.moe_stage1_a8w4 import (
    opus_a8w4_stage1_wrapper as _opus_a8w4_stage1_wrapper,
)

from .. import hooks
from ..dispatch.ops import Op
from ..policy import _normalize_mxfp4_activation_params
from ..segments.asm import asm_stage1
from ..segments.ck import ck_moe_stage1
from ..segments.ck_tile import cktile_moe_stage1, cktile_moe_stage2
from ..segments.flydsl import (
    _flydsl_route_output_nbytes,
    _flydsl_stage1_wrapper,
    _flydsl_stage2_wrapper,
    _flydsl_v2_stage2_wrapper,
    _is_flydsl_stage2,
    _needs_swiglu_bias_support,
    _normalize_bias_for_kernel,
    _stage2_runtime_uses_route_reduce,
    _validate_flydsl_route_output_nbytes,
)
from ..segments.mxmoe import (
    _is_mxfp4_inline_sort,
    _mxfp4_a4w4_stage1_fw,
    _mxfp4_a4w4_stage2_fw,
)
from ..segments.opus import _opus_stage2_fp8_enabled
from ..segments.quant import quant_a1_mxfp4, quant_inter_mxfp4
from ..segments.sort import (
    AUX_SORT_OPUS,
    _fused_decode_sort_quant,
    _is_fused_decode_sort_quant_enabled,
)
from .metadata import AsmMoeMode

# The step a segment runs by default, by its `covers`.
ROLES = {
    (Op.SORT, Op.SORT): "sort",
    (Op.QUANT_A1, Op.QUANT_A1): "quant_a1",
    (Op.GEMM1, Op.ACT): "stage1",
    (Op.GEMM1, Op.QUANT_INTER): "stage1",
    (Op.QUANT_A1, Op.QUANT_INTER): "stage1",
    (Op.QUANT_INTER, Op.QUANT_INTER): "quant_inter",
    (Op.GEMM2, Op.REDUCE): "stage2",
    (Op.QUANT_A1, Op.REDUCE): "one_stage",
    (Op.SORT, Op.REDUCE): "whole_graph",
}


class Sorted(NamedTuple):
    """`run.values["sorted"]`: the sort's routing."""

    ids: torch.Tensor
    weights: torch.Tensor
    expert_ids: torch.Tensor
    num_valid: torch.Tensor


def _e8m0_view(w, scale):
    # Only one-byte packed scales may be reinterpreted as E8M0.
    return (
        scale.view(dtypes.fp8_e8m0)
        if w.dtype in (dtypes.fp4x2, dtypes.fp8)
        and scale is not None
        and scale.element_size() == 1
        else scale
    )


def _contiguous(run):
    c = run.c
    if not c["hidden_states"].is_contiguous():
        run.c = replace(
            c, args={**c.args, "hidden_states": c["hidden_states"].contiguous()}
        )


def _block_size_M(run):
    # metadata.block_m from the CSV may be a float.
    block_size_M = (
        run.metadata.block_m if run.c.block_size_M is None else run.c.block_size_M
    )
    return None if block_size_M is None else int(block_size_M)


def _answer_empty(run, moe_out):
    """A zero-token call: `fused_moe_2stages` answers right after the sort, before
    its tuned lookup (`after_sort`) and any launch."""
    c = run.c
    if moe_out.numel() == 0:
        moe_out = (
            c["output"]
            if c["output"] is not None
            else torch.empty(
                (0, c.model_dim), dtype=moe_out.dtype, device=c["hidden_states"].device
            )
        )
    run.values["out"] = moe_out
    run.done = True


def for_run(run):
    """The pipeline that runs `run`'s plan, its preamble done."""
    if run.metadata.run_1stage:
        return OneStage(run)
    if run.c.quant_type == QuantType.per_1x32:
        return Mxfp4(run)
    return TwoStage(run)


class _Steps:
    # Takes `run` per step rather than keeping it: `run.steps` is this object, and the
    # cycle would keep the call's buffers alive past the call, where legacy frees them
    # on return.
    def step(self, run, segment, params):
        role = ROLES.get(tuple(segment.covers))
        step = getattr(self, role, None) if role is not None else None
        if step is None:
            raise NotImplementedError(
                f"{segment.name} (covers {segment.covers}) has no step in "
                f"{type(self).__name__}"
            )
        step(run, segment)


class TwoStage(_Steps):
    """Sort, quantize, GEMM1, quantize, GEMM2: `_fused_moe_impl` + `fused_moe_2stages`;
    or the whole-graph implementation `metadata.full_impl`.

    `run.after_sort()` runs where `fused_moe_2stages` starts, after the sort."""

    def __init__(self, run):
        _contiguous(run)
        self.block_size_M = _block_size_M(run)

    def whole_graph(self, run, segment):
        c = run.c
        metadata = run.metadata
        if metadata.full_impl is None:
            raise NotImplementedError(f"{segment.name}: no whole-graph implementation")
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
            block_size_m=self.block_size_M,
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

    def sort(self, run, segment):
        c = run.c
        output = c["output"]
        sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_out = (
            segment.run(
                c["topk_ids"],
                c["topk_weight"],
                c.global_E,
                c.model_dim,
                c.dtype,
                self.block_size_M,
                c["expert_mask"],
                c["num_local_tokens"],
                c["moe_sorting_dispatch_policy"],
                output,
            )
        )
        if c["hidden_states"].shape[0] == 0:
            return _answer_empty(run, moe_out)
        if run.after_sort is not None:
            run.after_sort()

        hidden_states = c["hidden_states"]
        self.token_num, _ = hidden_states.shape
        self.dtype = moe_out.dtype
        self.device = hidden_states.device
        if moe_out.numel() == 0:
            moe_out = (
                output
                if output is not None
                else torch.empty(
                    (self.token_num, c.model_dim), dtype=self.dtype, device=self.device
                )
            )
        run.values["sorted"] = Sorted(
            sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids
        )
        run.values["out"] = moe_out

    def quant_a1(self, run, segment):
        c = run.c
        gemm1 = run.plan.covering(Op.GEMM1).segment
        run.values["tokens"] = segment.run(
            c.quant_type,
            c["hidden_states"],
            c["a1_scale"],
            run.q_dtype_a,
            c["num_local_tokens"],
            transpose_scale=getattr(gemm1, "transpose_a1_scale", False),
        )

    def stage1(self, run, segment):
        c = run.c
        metadata, q_dtype_a = run.metadata, run.q_dtype_a
        w1, w2 = c["w1"], c["w2"]
        topk, inter_dim, token_num = c.topk, c.inter_dim, self.token_num
        routing = run.values["sorted"]
        a1, a1_scale = run.values["tokens"]
        # A stage 1 that also quantizes its output writes into its own buffer layout.
        fused_inter_quant = segment.covers[1] == Op.QUANT_INTER
        if fused_inter_quant:
            a2 = segment.out_buffer(a1, a1_scale, token_num, topk, inter_dim, q_dtype_a)
        else:
            # Stage1 does not write slots with topk_ids == -1 or masked out by
            # expert_mask, but dynamic per-tensor a2 quant reads the whole buffer,
            # so stale memory in those slots can set the scale.
            _a2_alloc = (
                torch.zeros
                if c.quant_type == QuantType.per_Tensor and c["a2_scale"] is None
                else torch.empty
            )
            a2 = _a2_alloc(
                (token_num, topk, inter_dim),
                dtype=self.dtype,
                device=self.device,
            )
        _stage1_call = functools.partial(
            metadata.stage1,
            a1,
            w1,
            w2,
            routing.ids,
            routing.expert_ids,
            routing.num_valid,
            None if metadata.fuse_quant else a2,
            topk,
            block_m=self.block_size_M,
            a1_scale=a1_scale,
            w1_scale=_e8m0_view(w1, c["w1_scale"]),
            sorted_weights=routing.weights if c["doweight_stage1"] else None,
        )
        hooks.record_kernel("stage1", _stage1_call)
        run.held.append(_stage1_call)
        a2 = _stage1_call()
        if fused_inter_quant:
            run.values["inter"] = segment.split_out(
                a2, a1, a1_scale, token_num, topk, inter_dim
            )
        else:
            run.values["inter"] = (a2, None)

    def quant_inter(self, run, segment):
        c = run.c
        a2, _ = run.values["inter"]
        run.values["inter"] = segment.run(
            c.quant_type,
            a2,
            c["a2_scale"],
            run.q_dtype_a,
            c["num_local_tokens"],
            self.token_num,
            c.topk,
            c.inter_dim,
        )

    def stage2(self, run, segment):
        c = run.c
        w1, w2 = c["w1"], c["w2"]
        routing = run.values["sorted"]
        a2, a2_scale = run.values["inter"]
        _stage2_call = functools.partial(
            run.metadata.stage2,
            a2,
            w1,
            w2,
            routing.ids,
            routing.expert_ids,
            routing.num_valid,
            run.values["out"],
            c.topk,
            w2_scale=_e8m0_view(w2, c["w2_scale"]),
            a2_scale=a2_scale,
            block_m=self.block_size_M,
            sorted_weights=routing.weights if not c["doweight_stage1"] else None,
        )
        hooks.record_kernel("stage2", _stage2_call)
        run.held.append(_stage2_call)
        _stage2_call()


class Mxfp4(_Steps):
    """`TwoStage` for `per_1x32`: the legacy `_fused_moe_impl` after the dispatch and
    `fused_moe_2stages`, branch for branch (route-reduce check, auxiliary or fused
    decode sort, local topk ids for split-K bias under EP, sorted quantization, the
    FlyDSL, MXMOE, Opus and CK-Tile stage arguments)."""

    def __init__(self, run):
        metadata = run.metadata
        if not _is_mxfp4_inline_sort(metadata):
            _contiguous(run)
        c = run.c
        hidden_states, w1 = c["hidden_states"], c["w1"]
        self.stage1_func = getattr(metadata.stage1, "func", metadata.stage1)
        self.stage2_func = getattr(metadata.stage2, "func", metadata.stage2)
        if (
            w1.dtype == dtypes.fp4x2
            and c.inter_dim % 256 != 0
            and self.stage2_func is cktile_moe_stage2
        ):
            raise NotImplementedError(
                "No safe MXFP4 MoE backend for this shape and layout: CK-Tile "
                f"stage2 mis-indexes scales at inter_dim={c.inter_dim}, and the "
                "FlyDSL fallback cannot accept this invocation."
            )
        self.block_size_M = _block_size_M(run)
        M, topk, model_dim, dtype = c.M, c.topk, c.model_dim, c.dtype
        self.need_bias_support = _needs_swiglu_bias_support(dtype, c.quant_type)
        self.need_local_topk_ids = (
            not metadata.run_1stage
            and self.need_bias_support
            and metadata.has_bias
            and metadata.ksplit > 1
            and self.stage1_func in (_flydsl_stage1_wrapper, cktile_moe_stage1)
            and c["expert_mask"] is not None
        )
        self.runtime_stage2_reduce = _stage2_runtime_uses_route_reduce(
            metadata.stage2, M, model_dim
        )
        if _is_flydsl_stage2(metadata.stage2) and self.runtime_stage2_reduce:
            output_element_size = torch.empty((), dtype=dtype).element_size()
            _validate_flydsl_route_output_nbytes(
                _flydsl_route_output_nbytes(
                    metadata.stage2, M, topk, model_dim, output_element_size
                )
            )
        self.fused_sort_quant = (
            not metadata.output_aux
            and _is_fused_decode_sort_quant_enabled(
                hidden_states,
                c["topk_ids"],
                c["topk_weight"],
                global_experts=c.global_E,
                block_m=self.block_size_M,
                quant_type=c.quant_type,
                q_dtype_a=run.q_dtype_a,
                q_dtype_w=w1.dtype,
                activation=c.activation,
                is_g1u1=c.isG1U1,
                expert_mask=c["expert_mask"],
                need_local_topk_ids=self.need_local_topk_ids,
                run_1stage=metadata.run_1stage,
                stage1_is_flydsl=self.stage1_func is _flydsl_stage1_wrapper,
                hidden_pad=c["hidden_pad"],
                ksplit=metadata.ksplit,
            )
        )

    def sort(self, run, segment):
        c = run.c
        metadata = run.metadata
        hidden_states = c["hidden_states"]
        topk_ids, topk_weight = c["topk_ids"], c["topk_weight"]
        expert_mask = c["expert_mask"]
        num_local_tokens = c["num_local_tokens"]
        output = c["output"]
        model_dim, dtype = c.model_dim, c.dtype
        block_size_M = self.block_size_M
        need_local_topk_ids = self.need_local_topk_ids
        runtime_stage2_reduce = self.runtime_stage2_reduce
        self.prequantized_a1 = None
        self.prequantized_a1_scale = None
        self.m_indices = None
        self.reverse_sorted = None
        local_topk_ids = None
        if metadata.output_aux:
            stage2_kwargs = metadata.stage2.keywords
            kernel_name2 = stage2_kwargs.get("kernelName2") or stage2_kwargs.get(
                "kernelName", ""
            )
            g2 = parse_g2_kname_any(kernel_name2)
            if expert_mask is not None and not g2["v2"]:
                raise NotImplementedError(
                    f"MXMOE GEMM2 {kernel_name2!r} does not support expert-parallel; "
                    "use a flydsl_moe2_layout_ GEMM2."
                )
            atomic = g2["atomic"]
            sorting_ret = segment.run(
                topk_ids,
                topk_weight,
                c.global_E,
                model_dim,
                dtype,
                block_size_M,
                expert_mask,
                num_local_tokens,
                output_aux=metadata.output_aux,
                accumulate=atomic and not runtime_stage2_reduce,
                output=output,
                return_local_topk_ids=need_local_topk_ids,
            )
            (
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                moe_buf,
                self.m_indices,
                self.reverse_sorted,
            ) = sorting_ret[:7]
            local_topk_ids = sorting_ret[7] if need_local_topk_ids else None
        elif self.fused_sort_quant:
            (
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                moe_buf,
                self.prequantized_a1,
                self.prequantized_a1_scale,
            ) = _fused_decode_sort_quant(
                hidden_states,
                topk_ids,
                topk_weight,
                model_dim=model_dim,
                global_experts=c.global_E,
                block_m=block_size_M,
                moebuf_dtype=dtype,
                accumulate=not runtime_stage2_reduce,
                compact_scale=False,
                num_local_tokens=num_local_tokens,
            )
        else:
            sorting_ret = segment.run(
                topk_ids,
                topk_weight,
                c.global_E,
                model_dim,
                dtype,
                block_size_M,
                expert_mask,
                num_local_tokens,
                c["moe_sorting_dispatch_policy"],
                output,
                accumulate=not runtime_stage2_reduce,
                return_local_topk_ids=need_local_topk_ids,
            )
            sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf = (
                sorting_ret[:5]
            )
            if need_local_topk_ids:
                local_topk_ids = sorting_ret[5]
        _opus_a8w4.check_route_bucket_metadata(metadata, sorted_expert_ids, logger)
        if hidden_states.shape[0] == 0:
            return _answer_empty(run, moe_buf)
        if run.after_sort is not None:
            run.after_sort()

        # fused_moe_2stages, with its `topk_ids` argument.
        self.topk_ids = local_topk_ids if local_topk_ids is not None else topk_ids
        self.token_num, _ = hidden_states.shape
        self.moe_buf = moe_buf
        moe_out = moe_buf
        self.dtype = moe_out.dtype
        self.device = hidden_states.device
        if moe_out.numel() == 0:
            moe_out = (
                output
                if output is not None
                else torch.empty(
                    (self.token_num, model_dim), dtype=self.dtype, device=self.device
                )
            )
        w1, w2 = c["w1"], c["w2"]
        self.is_shuffled = getattr(w1, "is_shuffled", False) or getattr(
            w2, "is_shuffled", False
        )
        run.values["sorted"] = Sorted(
            sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids
        )
        run.values["out"] = moe_out

    def quant_a1(self, run, segment):
        c = run.c
        metadata = run.metadata
        if (
            self.stage1_func is _mxfp4_a4w4_stage1_fw
            and metadata.output_aux == AUX_SORT_OPUS
            # block_m 16 is the only inline-quant a4w4 GEMM1: it reads raw bf16.
            and int(metadata.block_m) != 16
            and _parse_mxfp4_g1_kname(metadata.stage1.keywords["kernelName1"])[
                "a_dtype"
            ]
            == "fp4"
        ):
            run.metadata = metadata = replace(metadata, prequant=True)
        if self.prequantized_a1 is not None:
            run.values["tokens"] = (self.prequantized_a1, self.prequantized_a1_scale)
            return
        routing = run.values["sorted"]
        run.values["tokens"] = quant_a1_mxfp4(
            metadata,
            c["hidden_states"],
            c["a1_scale"],
            run.q_dtype_a,
            self.dtype,
            c["w1"].dtype,
            c.activation,
            c.gate_mode,
            self.is_shuffled,
            routing.ids,
            routing.num_valid,
            c.model_dim,
            c.topk,
            self.block_size_M,
            c["num_local_tokens"],
            routing.weights,
            c.global_E,
        )

    def stage1(self, run, segment):
        c = run.c
        metadata, q_dtype_a = run.metadata, run.q_dtype_a
        w1 = c["w1"]
        dtype, topk, inter_dim = self.dtype, c.topk, c.inter_dim
        activation, expert_mask = c.activation, c["expert_mask"]
        stage1_func, stage2_func = self.stage1_func, self.stage2_func
        topk_ids, topk_weight = self.topk_ids, c["topk_weight"]
        beta, linear_beta, swiglu_limit = c["beta"], c["linear_beta"], c["swiglu_limit"]
        config_situ_beta, config_situ_linear_beta, normalized_swiglu_limit = (
            _normalize_mxfp4_activation_params(
                activation, beta, linear_beta, swiglu_limit
            )
        )
        routing = run.values["sorted"]
        if segment.covers[0] == Op.QUANT_A1:
            # It quantizes the caller's activations itself.
            run.values["tokens"] = (c["hidden_states"], None)
        a1, a1_scale = run.values["tokens"]
        # The a16w4 FlyDSL stage 1 and the fused-quant stage 1 kernels allocate their
        # own output.
        is_a16w4_port = (
            dtype in (dtypes.bf16, dtypes.fp16)
            and w1.dtype == dtypes.fp4x2
            and q_dtype_a == dtypes.bf16
            and stage1_func is _flydsl_stage1_wrapper
        )
        a2 = (
            None
            if is_a16w4_port or metadata.fuse_quant
            else torch.empty(
                (self.token_num, topk, inter_dim), dtype=dtype, device=self.device
            )
        )
        # Both stages' arguments are taken here, before stage 1, as legacy does.
        extra_stage1_args = segment.call_args(c)
        extra_stage2_args = run.plan.starting(Op.GEMM2).segment.call_args(c)
        if not metadata.run_1stage and self.need_bias_support:
            if metadata.has_bias:
                extra_stage1_args["bias1"] = _normalize_bias_for_kernel(c["bias1"])
                if stage1_func in (_flydsl_stage1_wrapper, cktile_moe_stage1):
                    extra_stage1_args["topk_ids"] = topk_ids
            if metadata.stage2_has_bias:
                extra_stage2_args["bias2"] = _normalize_bias_for_kernel(c["bias2"])
        active_silu_limit = (
            normalize_swiglu_limit(swiglu_limit)
            if swiglu_limit and activation == ActivationType.Silu
            else None
        )
        if stage1_func in (_flydsl_stage1_wrapper, _opus_a8w4_stage1_wrapper):
            # These clamp silu whenever a finite limit is configured: the caller's
            # limit.
            extra_stage1_args["swiglu_limit"] = swiglu_limit
        elif stage1_func is _mxfp4_a4w4_stage1_fw:
            extra_stage1_args["swiglu_limit"] = normalized_swiglu_limit
        elif active_silu_limit is not None:
            if stage1_func in (ck_moe_stage1, asm_stage1):
                extra_stage1_args["swiglu_limit"] = active_silu_limit
            elif stage1_func is cktile_moe_stage1:
                raise NotImplementedError(
                    f"CK-Tile MoE stage1 cannot apply swiglu_limit={swiglu_limit!r}; "
                    "the selected kernel has no clamp."
                )
        if stage1_func is _flydsl_stage1_wrapper and metadata.skip_inter_quant:
            extra_stage1_args["v2_output_layout"] = True
        if stage1_func is _flydsl_stage1_wrapper:
            extra_stage1_args["situ_beta"] = config_situ_beta
            extra_stage1_args["situ_linear_beta"] = config_situ_linear_beta
        elif stage1_func is _mxfp4_a4w4_stage1_fw:
            # MXMOE's activation comes from its name and betas enter its compile key.
            extra_stage1_args["situ_beta"] = config_situ_beta
            extra_stage1_args["situ_linear_beta"] = config_situ_linear_beta
        elif stage1_func is _opus_a8w4_stage1_wrapper:
            if metadata.skip_inter_quant:
                extra_stage1_args["output_sorted"] = True
            extra_stage1_args["situ_beta"] = 4.0 if beta is None else float(beta)
            extra_stage1_args["situ_linear_beta"] = (
                25.0 if linear_beta is None else float(linear_beta)
            )
        if (
            stage2_func
            in (
                _flydsl_stage2_wrapper,
                _flydsl_v2_stage2_wrapper,
                _mxfp4_a4w4_stage2_fw,
            )
            and expert_mask is not None
        ):
            extra_stage2_args["expert_mask"] = expert_mask
            extra_stage2_args["topk_ids"] = topk_ids
        stage2_keywords = getattr(metadata.stage2, "keywords", None) or {}
        if stage2_keywords.get("skip_dropped_routes"):
            # The reduction reads topk_ids to leave out dropped routes.
            extra_stage2_args["topk_ids"] = topk_ids
        uses_flydsl_v2_stage2 = stage2_func is _flydsl_v2_stage2_wrapper or (
            stage2_func is _mxfp4_a4w4_stage2_fw
            and str(stage2_keywords.get("kernelName2", "")).startswith(
                "flydsl_moe2_layout_"
            )
        )
        if stage2_func in (
            _flydsl_stage2_wrapper,
            _flydsl_v2_stage2_wrapper,
            _mxfp4_a4w4_stage2_fw,
        ):
            extra_stage2_args["use_valid_token_count"] = (
                c["num_local_tokens"] is not None
            )
        if (
            uses_flydsl_v2_stage2
            and not c["doweight_stage1"]
            and (_flydsl_stage2_fp8_enabled() or _mxfp4_intermediate_enabled())
        ):
            # FP8/FP4 route-output reduction applies the route weights after GEMM2.
            extra_stage2_args["topk_weights"] = topk_weight
        if stage2_func is _opus_a8w4.opus_a8w4_stage2_wrapper:
            extra_stage2_args["stage2_fp8_enabled"] = _opus_stage2_fp8_enabled()
        if self.m_indices is not None:
            extra_stage1_args["m_indices"] = self.m_indices
            extra_stage1_args["moe_buf"] = self.moe_buf
            extra_stage2_args["reverse_sorted"] = self.reverse_sorted
        self.extra_stage2_args = extra_stage2_args
        _stage1_call = functools.partial(
            metadata.stage1,
            a1,
            w1,
            c["w2"],
            routing.ids,
            routing.expert_ids,
            routing.num_valid,
            a2,
            topk,
            block_m=self.block_size_M,
            a1_scale=a1_scale,
            w1_scale=_e8m0_view(w1, c["w1_scale"]),
            sorted_weights=routing.weights if c["doweight_stage1"] else None,
            **extra_stage1_args,
        )
        hooks.record_kernel("stage1", _stage1_call)
        run.held.append(_stage1_call)
        run.values["inter"] = (_stage1_call(), c["a2_scale"])
        if segment.covers[1] == Op.QUANT_INTER:
            self._inter(run)

    def quant_inter(self, run, segment):
        self._inter(run)

    def _inter(self, run):
        """GEMM2's input from stage 1's output: legacy's branches, whichever segment
        covers the intermediate quantization."""
        c = run.c
        metadata = run.metadata
        token_num, topk, inter_dim = self.token_num, c.topk, c.inter_dim
        routing = run.values["sorted"]
        _, a1_scale = run.values["tokens"]
        a2, a2_scale = run.values["inter"]
        if isinstance(a2, tuple) and (
            self.stage1_func is _mxfp4_a4w4_stage1_fw
            or metadata.skip_inter_quant
            or self.m_indices is not None
        ):
            a2, a2_scale = a2[0], a2[1]
        elif metadata.fuse_quant == "fp4" and isinstance(a2, tuple):
            a2_raw, a2_scale = a2[0], a2[1]
            _fp4_bytes = token_num * topk * (inter_dim // 2)
            a2 = (
                a2_raw.view(-1)
                .view(torch.uint8)[:_fp4_bytes]
                .view(dtypes.fp4x2)
                .reshape(token_num, topk, -1)
            )
        elif metadata.fuse_quant == "fp8" and isinstance(a2, tuple):
            a2, a2_scale = a2[0], a2[1]
            a2 = a2.view(token_num, topk, -1)
        else:
            a2, a2_scale = quant_inter_mxfp4(
                a2,
                a2_scale,
                a1_scale,
                metadata,
                run.q_dtype_a,
                self.dtype,
                c["w1"].dtype,
                c.activation,
                self.is_shuffled,
                routing.ids,
                routing.num_valid,
                token_num,
                topk,
                inter_dim,
                self.block_size_M,
                c["num_local_tokens"],
                routing.weights,
                c.global_E,
            )
        run.values["inter"] = (a2, a2_scale)

    def stage2(self, run, segment):
        c = run.c
        w1, w2 = c["w1"], c["w2"]
        routing = run.values["sorted"]
        a2, a2_scale = run.values["inter"]
        stage2_args = (
            a2,
            w1,
            w2,
            routing.ids,
            routing.expert_ids,
            routing.num_valid,
            run.values["out"],
            c.topk,
        )
        stage2_kwargs = dict(
            w2_scale=_e8m0_view(w2, c["w2_scale"]),
            a2_scale=a2_scale,
            block_m=self.block_size_M,
            sorted_weights=routing.weights if not c["doweight_stage1"] else None,
            **self.extra_stage2_args,
        )
        launch = segment.stage2_launch(c)
        if launch is None:
            _stage2_call = functools.partial(
                run.metadata.stage2, *stage2_args, **stage2_kwargs
            )
            hooks.record_kernel("stage2", _stage2_call)
            run.held.append(_stage2_call)
            _stage2_call()
            return
        _stage2_call = functools.partial(
            launch,
            ordinary_stage2=run.metadata.stage2,
            stage2_args=stage2_args,
            stage2_kwargs=stage2_kwargs,
        )
        hooks.record_kernel("stage2", _stage2_call)
        run.held.append(_stage2_call)
        run.values["out"] = _stage2_call()


class OneStage(_Steps):
    """Sort, then the 1-stage kernel: `_fused_moe_impl` with `metadata.run_1stage`."""

    def __init__(self, run):
        self.block_size_M = _block_size_M(run)
        self.asm_mode = AsmMoeMode(run.metadata.flat)
        assert self.asm_mode.requires_host_sort or get_gfx() in (
            "gfx942",
            "gfx950",
        ), f"FLAT fmoe asm kernels are gfx942/gfx950-only; refusing to launch on {get_gfx()}. "
        _contiguous(run)

    def sort(self, run, segment):
        c = run.c
        requires_host_sort = self.asm_mode.requires_host_sort
        flat = {} if requires_host_sort else {"flat": self.asm_mode}
        sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf = (
            segment.run(
                c["topk_ids"],
                c["topk_weight"],
                c.global_E,
                c.model_dim,
                c.dtype,
                self.block_size_M,
                c["expert_mask"],
                c["num_local_tokens"],
                c["moe_sorting_dispatch_policy"],
                c["output"] if requires_host_sort else None,
                **flat,
            )
        )
        run.values["sorted"] = Sorted(
            sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids
        )
        run.values["out"] = moe_buf

    def one_stage(self, run, segment):
        c = run.c
        w1 = c["w1"]
        routing = run.values["sorted"]
        _stage1_call = functools.partial(
            run.metadata.stage1,
            c["hidden_states"],
            w1,
            c["w2"],
            c.topk,
            routing.ids,
            routing.weights,
            routing.expert_ids,
            routing.num_valid,
            run.values["out"],
            c.isG1U1,
            self.block_size_M,
            q_dtype_a=run.q_dtype_a,
            q_dtype_w=w1.dtype,
            w1_scale=c["w1_scale"],
            w2_scale=c["w2_scale"],
            a1_scale=c["a1_scale"],
            a2_scale=c["a2_scale"],
            num_local_tokens=c["num_local_tokens"],
            M=c.M,
            device=c["topk_ids"].device,
            doweight_stage1=c["doweight_stage1"],
            expert_mask=c["expert_mask"],
        )
        hooks.record_kernel("stage1", _stage1_call)
        run.values["out"] = _stage1_call()
