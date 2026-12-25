# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL runtime support for fused heterogeneous MoE (FHMoE)."""

import functools
import math

import torch

from aiter.ops.flydsl.kernels.tensor_shim import ptr_arg

from .moe_kernels import (
    _flydsl_moe_stage1_impl,
    _flydsl_moe_stage2_impl,
    runtime_swiglu_limit,
)


def compile_flydsl_fhmoe_stage1(
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    doweight_stage1: bool,
    a_dtype: str,
    b_dtype: str,
    out_dtype: str,
    act: str = "silu",
    persist_m: int = 1,
    use_async_copy: bool = False,
    k_batch: int = 1,
    waves_per_eu: int = 3,
    b_nt: int = 2,
    gate_mode: str = "separated",
    model_dim_pad: int = 0,
    inter_dim_pad: int = 0,
    enable_bias: bool = False,
    a_scale_one: bool = False,
    xcd_swizzle: int = 0,
    num_xcds: int = 8,
    k_wave: int = 1,
    v2_output_layout: bool = False,
    shared_expert_id: int = -1,
    clamp_shared: bool = True,
):
    """Compile the heterogeneous stage1 kernel."""
    from .kernels.fhmoe import compile_mixed_fhmoe_gemm1
    from .moe_common import GateMode

    if b_dtype not in ("fp4", "fp8"):
        raise ValueError(
            f"FHMoE stage1 requires routed MXFP4 or MXFP8 weights, got {b_dtype}"
        )
    normalized_gate_mode = GateMode(gate_mode)
    if b_dtype == "fp8" and normalized_gate_mode != GateMode.INTERLEAVE:
        raise ValueError(
            "FHMoE MXFP8 routed weights require interleaved gate/up layout"
        )
    return compile_mixed_fhmoe_gemm1(
        model_dim=model_dim,
        inter_dim=inter_dim,
        experts=experts,
        topk=topk,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        doweight_stage1=doweight_stage1,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        out_dtype=out_dtype,
        act=act,
        persist_m=persist_m,
        use_async_copy=use_async_copy,
        k_batch=k_batch,
        waves_per_eu=waves_per_eu,
        b_nt=b_nt,
        gate_mode=normalized_gate_mode,
        model_dim_pad=model_dim_pad,
        inter_dim_pad=inter_dim_pad,
        enable_bias=enable_bias,
        a_scale_one=a_scale_one,
        xcd_swizzle=xcd_swizzle,
        num_xcds=num_xcds,
        k_wave=k_wave,
        v2_output_layout=v2_output_layout,
        shared_expert_id=shared_expert_id,
        clamp_shared=clamp_shared,
    )


def compile_flydsl_fhmoe_stage2(
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    doweight_stage2: bool,
    a_dtype: str,
    b_dtype: str,
    out_dtype: str,
    accumulate: bool = True,
    persist_m: int = 1,
    sort_block_m: int = 0,
    waves_per_eu: int | None = None,
    use_async_copy: bool = False,
    cu_num_mul: int = 1,
    b_nt: int = 0,
    model_dim_pad: int = 0,
    inter_dim_pad: int = 0,
    enable_bias: bool = False,
    xcd_swizzle: int = 0,
    num_xcds: int = 8,
    shared_expert_id: int = -1,
    use_global_a: bool = True,
):
    """Compile the heterogeneous stage2 kernel."""
    from .kernels.fhmoe import compile_mixed_fhmoe_gemm2

    if b_dtype not in ("fp4", "fp8"):
        raise ValueError(
            f"FHMoE stage2 requires routed MXFP4 or MXFP8 weights, got {b_dtype}"
        )
    return compile_mixed_fhmoe_gemm2(
        model_dim=model_dim,
        inter_dim=inter_dim,
        experts=experts,
        topk=topk,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        doweight_stage2=doweight_stage2,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        out_dtype=out_dtype,
        accumulate=accumulate,
        persist_m=persist_m,
        sort_block_m=sort_block_m,
        waves_per_eu=waves_per_eu,
        use_async_copy=use_async_copy,
        use_global_a=use_global_a,
        cu_num_mul=cu_num_mul,
        b_nt=b_nt,
        model_dim_pad=model_dim_pad,
        inter_dim_pad=inter_dim_pad,
        enable_bias=enable_bias,
        xcd_swizzle=xcd_swizzle,
        num_xcds=num_xcds,
        shared_expert_id=shared_expert_id,
    )


def _s1_args_fhmoe(
    out,
    a,
    w,
    a_scale,
    w_scale,
    sorted_ids,
    sorted_expert_ids,
    sorted_weights,
    num_valid_ids,
    out_scale_sorted,
    token_num,
    n_in,
    k_in,
    size_expert_ids_in,
    dev,
    bias=None,
    stream=None,
    swiglu_limit=float("inf"),
    situ_beta=1.0,
    situ_linear_beta=1.0,
    pass_swiglu_limit: bool = True,
    *,
    shared_w,
    shared_w_scale,
):
    """Build the expanded heterogeneous stage1 launch ABI."""
    empty_f32 = torch.empty(0, device=dev, dtype=torch.float32)
    kernel_bias = bias if bias is not None else empty_f32
    if stream is None:
        stream = torch.cuda.current_stream()
    args = (
        ptr_arg(out),
        ptr_arg(a),
        ptr_arg(w),
        ptr_arg(a_scale),
        ptr_arg(w_scale),
        ptr_arg(shared_w),
        ptr_arg(shared_w_scale),
        ptr_arg(sorted_ids),
        ptr_arg(sorted_expert_ids),
        ptr_arg(sorted_weights),
        ptr_arg(num_valid_ids),
        ptr_arg(kernel_bias),
        ptr_arg(out_scale_sorted),
        token_num,
        n_in,
        k_in,
        size_expert_ids_in,
    )
    if pass_swiglu_limit:
        beta = float(situ_beta)
        linear_beta = float(situ_linear_beta)
        return args + (
            beta,
            1.0 / beta,
            linear_beta,
            1.0 / linear_beta,
            float(swiglu_limit),
            stream,
        )
    return args + (stream,)


def _s2_args_fhmoe(
    target,
    a,
    w,
    a_scale,
    w_scale,
    sorted_ids,
    sorted_expert_ids,
    sorted_weights,
    num_valid_ids,
    token_num,
    x_rows,
    n_in,
    k_in,
    blocks,
    dev,
    bias=None,
    stream=None,
    *,
    shared_w,
    shared_w_scale,
):
    """Build the expanded heterogeneous stage2 launch ABI."""
    kernel_bias = (
        bias.view(-1)
        if bias is not None
        else torch.empty(0, device=dev, dtype=torch.float32)
    )
    if stream is None:
        stream = torch.cuda.current_stream()
    return (
        ptr_arg(target),
        ptr_arg(a),
        ptr_arg(w),
        ptr_arg(a_scale),
        ptr_arg(w_scale),
        ptr_arg(shared_w),
        ptr_arg(shared_w_scale),
        ptr_arg(sorted_ids),
        ptr_arg(sorted_expert_ids),
        ptr_arg(sorted_weights),
        ptr_arg(num_valid_ids),
        ptr_arg(kernel_bias),
        token_num,
        x_rows,
        n_in,
        k_in,
        blocks,
        stream,
    )


def flydsl_fhmoe_stage1(
    a: torch.Tensor,
    w1: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    out: torch.Tensor | None = None,
    topk: int = 1,
    *,
    tile_m: int = 32,
    tile_n: int = 256,
    tile_k: int = 256,
    a_dtype: str = "fp8",
    b_dtype: str = "fp4",
    out_dtype: str = "bf16",
    act: str = "silu",
    w1_scale: torch.Tensor | None = None,
    a1_scale: torch.Tensor | None = None,
    sorted_weights: torch.Tensor | None = None,
    persist_m: int = 0,
    use_async_copy: bool = False,
    k_batch: int = 1,
    waves_per_eu: int = 3,
    b_nt: int = 0,
    gate_mode: str = "separated",
    model_dim_pad: int = 0,
    inter_dim_pad: int = 0,
    bias: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    a_scale_one: bool = False,
    xcd_swizzle: int = 0,
    swiglu_limit: float | None = None,
    k_wave: int = 1,
    v2_output_layout: bool = False,
    shared_w1: torch.Tensor,
    shared_w1_scale: torch.Tensor,
    shared_expert_id: int,
    clamp_shared: bool = True,
):
    """Run stage1 with MXFP4/MXFP8 routed and separately stored FP8 shared weights."""
    if b_dtype == "fp8" and gate_mode != "interleave":
        raise ValueError(
            "FHMoE MXFP8 routed weights require interleaved gate/up layout"
        )
    if not clamp_shared and act != "silu":
        raise ValueError("clamp_shared=False is supported only with act='silu'")
    activation_limit = runtime_swiglu_limit(swiglu_limit, act)
    if (
        not clamp_shared
        and k_batch > 1
        and act == "silu"
        and math.isfinite(activation_limit)
    ):
        raise NotImplementedError(
            "Split-K FHMoE postprocessing cannot clamp routed SiLU while "
            "leaving the shared expert unclamped; use k_batch=1 when "
            "clamp_shared=False and swiglu_limit is finite"
        )
    compile_kernel = functools.partial(
        compile_flydsl_fhmoe_stage1,
        shared_expert_id=shared_expert_id,
        clamp_shared=clamp_shared,
    )
    build_mx_args = functools.partial(
        _s1_args_fhmoe,
        shared_w=shared_w1.view(-1),
        shared_w_scale=shared_w1_scale.view(-1),
    )
    return _flydsl_moe_stage1_impl(
        a=a,
        w1=w1,
        sorted_token_ids=sorted_token_ids,
        sorted_expert_ids=sorted_expert_ids,
        num_valid_ids=num_valid_ids,
        out=out,
        topk=topk,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        out_dtype=out_dtype,
        act=act,
        w1_scale=w1_scale,
        a1_scale=a1_scale,
        sorted_weights=sorted_weights,
        persist_m=persist_m,
        use_async_copy=use_async_copy,
        k_batch=k_batch,
        waves_per_eu=waves_per_eu,
        b_nt=b_nt,
        gate_mode=gate_mode,
        model_dim_pad=model_dim_pad,
        inter_dim_pad=inter_dim_pad,
        bias=bias,
        topk_ids=topk_ids,
        a_scale_one=a_scale_one,
        xcd_swizzle=xcd_swizzle,
        swiglu_limit=swiglu_limit,
        k_wave=k_wave,
        v2_output_layout=v2_output_layout,
        _compile_kernel=compile_kernel,
        _build_mx_args=build_mx_args,
    )


def flydsl_fhmoe_stage2(
    inter_states: torch.Tensor,
    w2: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    out: torch.Tensor | None = None,
    topk: int = 1,
    *,
    tile_m: int = 32,
    tile_n: int = 128,
    tile_k: int = 256,
    a_dtype: str = "fp8",
    b_dtype: str = "fp4",
    out_dtype: str = "bf16",
    mode: str = "atomic",
    w2_scale: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
    sorted_weights: torch.Tensor | None = None,
    sort_block_m: int = 0,
    persist: bool | None = None,
    waves_per_eu: int | None = None,
    use_async_copy: bool = False,
    cu_num_mul: int = 1,
    b_nt: int = 0,
    model_dim_pad: int = 0,
    inter_dim_pad: int = 0,
    xcd_swizzle: int = 0,
    bias: torch.Tensor | None = None,
    return_per_slot: bool = False,
    expert_mask: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    shared_w2: torch.Tensor,
    shared_w2_scale: torch.Tensor,
    shared_expert_id: int,
    force_reduce: bool | None = None,
    stage2_fp8: bool | None = None,
    requires_reduce: bool | None = None,
) -> torch.Tensor:
    """Run stage2 with MXFP4/MXFP8 routed and separately stored FP8 shared weights.

    force_reduce, stage2_fp8, requires_reduce: as `flydsl_moe_stage2` takes them."""
    compile_kernel = functools.partial(
        compile_flydsl_fhmoe_stage2,
        shared_expert_id=shared_expert_id,
    )
    build_mx_args = functools.partial(
        _s2_args_fhmoe,
        shared_w=shared_w2.view(-1),
        shared_w_scale=shared_w2_scale.view(-1),
    )
    return _flydsl_moe_stage2_impl(
        inter_states=inter_states,
        w2=w2,
        sorted_token_ids=sorted_token_ids,
        sorted_expert_ids=sorted_expert_ids,
        num_valid_ids=num_valid_ids,
        out=out,
        topk=topk,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        out_dtype=out_dtype,
        mode=mode,
        w2_scale=w2_scale,
        a2_scale=a2_scale,
        sorted_weights=sorted_weights,
        sort_block_m=sort_block_m,
        persist=persist,
        waves_per_eu=waves_per_eu,
        use_async_copy=use_async_copy,
        cu_num_mul=cu_num_mul,
        b_nt=b_nt,
        model_dim_pad=model_dim_pad,
        inter_dim_pad=inter_dim_pad,
        xcd_swizzle=xcd_swizzle,
        bias=bias,
        return_per_slot=return_per_slot,
        expert_mask=expert_mask,
        topk_ids=topk_ids,
        force_reduce=force_reduce,
        stage2_fp8=stage2_fp8,
        requires_reduce=requires_reduce,
        _compile_kernel=compile_kernel,
        _build_mx_args=build_mx_args,
    )
