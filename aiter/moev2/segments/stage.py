# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The two stages of a 2-stage plan: `Stage1` (GEMM1 through ACT or QUANT_INTER) and
`Stage2` (GEMM2 through REDUCE), the base classes of the stage segments.

Their `execute` launches the kernel `build` bound, with legacy `fused_moe_2stages`'
arguments. In `per_1x32` and FlyDSL plans each family adds its kernel's arguments
(`stage1_args`, `stage2_args`). Collect both sets before launching stage 1, as in
legacy, since either step may raise.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import functools
from typing import NamedTuple

import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.ops.moe_limits import normalize_swiglu_limit

from .. import hooks
from ..dispatch.ops import Op
from ..policy import _normalize_mxfp4_activation_params
from .base import Params, Segment
from .flydsl import (
    _flydsl_route_output_nbytes,
    _flydsl_stage1_wrapper,
    _flydsl_stage2_wrapper,
    _is_a8w4_gfx942_stage1,
    _is_flydsl_stage2,
    _needs_swiglu_bias_support,
    _normalize_bias_for_kernel,
    _validate_flydsl_route_output_nbytes,
)
from .quant import inter_from_stage1
from .sort import call_params


def _e8m0_view(w, scale):
    # Only one-byte packed scales may be reinterpreted as E8M0.
    return (
        scale.view(dtypes.fp8_e8m0)
        if w.dtype in (dtypes.fp4x2, dtypes.fp8)
        and scale is not None
        and scale.element_size() == 1
        else scale
    )


class ActivationArgs(NamedTuple):
    """The activation parameters of a call, for `Stage1.stage1_args`: `situ_beta`,
    `situ_linear_beta` and `swiglu_limit` as the MXFP4 kernels configure them
    (`_normalize_mxfp4_activation_params`); `silu_limit`: the finite SiLU limit of a
    Silu call, or None."""

    situ_beta: float | None
    situ_linear_beta: float | None
    swiglu_limit: float | None
    silu_limit: float | None


def _activation_args(c) -> ActivationArgs:
    activation, swiglu_limit = c.activation, c["swiglu_limit"]
    return ActivationArgs(
        *_normalize_mxfp4_activation_params(
            activation, c["beta"], c["linear_beta"], swiglu_limit
        ),
        (
            normalize_swiglu_limit(swiglu_limit)
            if swiglu_limit and activation == ActivationType.Silu
            else None
        ),
    )


class Stage1(Segment):
    """A stage 1. A `per_1x32` plan, or one with either FlyDSL stage, launches as
    legacy's FlyDSL and MXFP4 branches do (`_execute_mxfp4`). Otherwise it writes into a
    buffer of its own layout when it covers QUANT_INTER (`out_buffer`, `split_out`),
    else into a new one (zeroed for dynamic per-tensor quantization, which reads the
    whole buffer)."""

    def stage1_args(self, run, activation: ActivationArgs) -> dict:
        """The arguments this family's kernel takes beyond the standard ones (for
        `per_1x32`, beyond `call_args` and the bias too), passed last, as legacy
        `fused_moe_2stages` passes its `extra_stage1_args`."""
        return {}

    def raw_input(self, c):
        """For `per_1x32`, a stage 1 covering `QUANT_A1`: the caller's activations as it
        reads them."""
        return c["hidden_states"]

    def routing_args(self, run) -> dict:
        """For `per_1x32`: the arguments a stage 1 that writes the sort's outputs itself
        takes ahead of all others."""
        return {}

    def execute(self, run, params: Params) -> None:
        if (
            run.c.quant_type == QuantType.per_1x32
            or run.stage1_func is _flydsl_stage1_wrapper
            or run.stage2_func is _flydsl_stage2_wrapper
        ):
            self._execute_mxfp4(run)
            return
        c = run.c
        metadata, q_dtype_a = run.metadata, run.q_dtype_a
        w1, w2 = c["w1"], c["w2"]
        topk, inter_dim, token_num = c.topk, c.inter_dim, run.token_num
        routing = run.values["sorted"]
        a1, a1_scale = run.values["tokens"]
        fused_inter_quant = self.covers[1] == Op.QUANT_INTER
        if fused_inter_quant:
            a2 = self.out_buffer(a1, a1_scale, token_num, topk, inter_dim, q_dtype_a)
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
                dtype=run.dtype,
                device=run.device,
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
            block_m=run.block_size_M,
            a1_scale=a1_scale,
            w1_scale=_e8m0_view(w1, c["w1_scale"]),
            sorted_weights=routing.weights if c["doweight_stage1"] else None,
            **self.stage1_args(run, _activation_args(c)),
        )
        hooks.record_kernel("stage1", _stage1_call)
        run.held.append(_stage1_call)
        a2 = _stage1_call()
        if fused_inter_quant:
            run.values["inter"] = self.split_out(
                a2, a1, a1_scale, token_num, topk, inter_dim
            )
        else:
            run.values["inter"] = (a2, None)

    def _execute_mxfp4(self, run):
        c = run.c
        metadata, q_dtype_a = run.metadata, run.q_dtype_a
        w1 = c["w1"]
        dtype, topk, inter_dim = run.dtype, c.topk, c.inter_dim
        activation_args = _activation_args(c)
        routing = run.values["sorted"]
        if self.covers[0] <= Op.QUANT_A1:
            # It quantizes the caller's activations itself.
            a1, a1_scale = self.raw_input(c), None
        else:
            a1, a1_scale = run.values["tokens"]
        # The a16w4 and gfx942 a8w4 FlyDSL stage 1 and the fused-quant stage 1 kernels
        # allocate their own output.
        is_a16w4_port = (
            dtype in (dtypes.bf16, dtypes.fp16)
            and w1.dtype == dtypes.fp4x2
            and q_dtype_a == dtypes.bf16
            and run.stage1_func is _flydsl_stage1_wrapper
        )
        a2 = (
            None
            if is_a16w4_port
            or _is_a8w4_gfx942_stage1(metadata.stage1)
            or metadata.fuse_quant
            else torch.empty(
                (run.token_num, topk, inter_dim), dtype=dtype, device=run.device
            )
        )
        stage2 = run.plan.starting(Op.GEMM2)
        extra_stage1_args = {**self.routing_args(run), **self.call_args(c)}
        extra_stage2_args = stage2.segment.call_args(c)
        if routing.zeroed_routes is not None:
            extra_stage2_args["zeroed_routes"] = routing.zeroed_routes
        if _needs_swiglu_bias_support(dtype, c.quant_type):
            if metadata.has_bias:
                extra_stage1_args["bias1"] = _normalize_bias_for_kernel(c["bias1"])
            if metadata.stage2_has_bias:
                extra_stage2_args["bias2"] = _normalize_bias_for_kernel(c["bias2"])
        extra_stage1_args.update(self.stage1_args(run, activation_args))
        extra_stage2_args.update(stage2.segment.stage2_args(run, stage2.params))
        if routing.m_indices is not None:
            extra_stage1_args["m_indices"] = routing.m_indices
            extra_stage1_args["moe_buf"] = routing.moe_buf
            extra_stage2_args["reverse_sorted"] = routing.reverse_sorted
        run.stage2_args = extra_stage2_args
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
            block_m=run.block_size_M,
            a1_scale=a1_scale,
            w1_scale=_e8m0_view(w1, c["w1_scale"]),
            sorted_weights=routing.weights if c["doweight_stage1"] else None,
            **extra_stage1_args,
        )
        hooks.record_kernel("stage1", _stage1_call)
        run.held.append(_stage1_call)
        run.values["inter"] = (_stage1_call(), c["a2_scale"])
        if self.covers[1] == Op.QUANT_INTER:
            inter_from_stage1(run, a1_scale)


class Stage2(Segment):
    """A stage 2: hands on the output `launch` returns as `run.values["out"]`."""

    def stage2_args(self, run, params: Params) -> dict:
        """Extra launch arguments of a `per_1x32` or FlyDSL second stage.
        Stage 1 collects them alongside `call_args` and the bias."""
        return {}

    def check_call(self, run) -> None:
        """Legacy's check that a FlyDSL stage 2 reducing per route fits its output."""
        c = run.c
        if _is_flydsl_stage2(run.metadata.stage2) and call_params(run)[0]:
            _validate_flydsl_route_output_nbytes(
                _flydsl_route_output_nbytes(
                    run.metadata.stage2,
                    c.M,
                    c.topk,
                    c.model_dim,
                    torch.empty((), dtype=c.dtype).element_size(),
                    stage2_fp8=run.facts.stage2_fp8,
                )
            )

    def launch(self, run, params: Params, args: tuple, kwargs: dict):
        """Run the stage 2 kernel on `args` and `kwargs`; returns the output: the plan's
        output buffer (`Sorted.out`), which `args` passes."""
        _stage2_call = functools.partial(run.metadata.stage2, *args, **kwargs)
        hooks.record_kernel("stage2", _stage2_call)
        run.held.append(_stage2_call)
        _stage2_call()
        return run.values["sorted"].out

    def execute(self, run, params: Params) -> None:
        c = run.c
        w1, w2 = c["w1"], c["w2"]
        routing = run.values["sorted"]
        a2, a2_scale = run.values["inter"]
        run.values["out"] = self.launch(
            run,
            params,
            (
                a2,
                w1,
                w2,
                routing.ids,
                routing.expert_ids,
                routing.num_valid,
                routing.out,
                c.topk,
            ),
            dict(
                w2_scale=_e8m0_view(w2, c["w2_scale"]),
                a2_scale=a2_scale,
                block_m=run.block_size_M,
                sorted_weights=routing.weights if not c["doweight_stage1"] else None,
                **run.stage2_args,
            ),
        )
