# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Whole-MoE launch of fused_moe(deterministic=True) with bf16 weights (gfx942).

The kernels are the ones the two-stage path runs for the same names: sort,
a16w16 stage 1, a16w16 stage 2 with the per-route output, then the slot-order
reduction. The generic path resolves dtypes, layouts and options per launch,
which at a few tokens takes longer than the kernels. Here they are fixed by
``_check_deterministic_bf16_supported``, so they are resolved once per shape.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.runtime.device import get_rocm_arch

from aiter.jit.utils.chip_info import get_num_xcds
from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import (
    compile_gemm1_a16w4_port,
    compile_gemm2_a16w4_port,
    gemm1_a16w4_grid,
    gemm2_a16w4_grid,
)
from aiter.ops.flydsl.kernels.moe_reduce import compile_moe_reduction
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg
from aiter.ops.flydsl.moe_kernels import get_flydsl_kernel_params, runtime_swiglu_limit


@functools.lru_cache(maxsize=1024)
def _launchers(
    kernel1,
    kernel2,
    model_dim,
    inter_dim,
    experts,
    topk,
    act,
    has_local_count,
    device,
):
    """The stage-1, stage-2 and reduction launchers of one shape and device.

    The keyword arguments, in this order, are the ones flydsl_a16w4_gemm1,
    flydsl_a16w4_gemm2 and _run_moe_reduction pass, so both paths share one
    compiled kernel and one AOT entry.
    """
    p1 = get_flydsl_kernel_params(kernel1)
    p2 = get_flydsl_kernel_params(kernel2)
    rocm_arch = str(get_rocm_arch())
    num_xcds = get_num_xcds()
    gemm1 = compile_gemm1_a16w4_port(
        BM=p1["tile_m"],
        D_HIDDEN=model_dim,
        D_INTER=inter_dim,
        NE=experts,
        TOPK=topk,
        TILE_N=p1["tile_n"],
        TILE_K=p1["tile_k"],
        act=act,
        b_cache_mod=p1.get("b_nt", 2),
        xcd_swizzle=p1.get("xcd_swizzle", 0),
        num_xcds=num_xcds,
        waves_per_eu=p1.get("waves_per_eu"),
        w_dtype="bf16",
        w_layout="standard",
        k_wave=p1.get("k_wave", 1),
        activation_bf16=False,
        rocm_arch=rocm_arch,
        prefetch=1,
    )
    gemm2 = compile_gemm2_a16w4_port(
        BM=p2["tile_m"],
        NE=experts,
        N_OUT=model_dim,
        D_INTER=inter_dim,
        TILE_N=p2["tile_n"],
        TILE_K=p2["tile_k"],
        b_cache_mod=p2.get("b_nt", 0),
        xcd_swizzle=p2.get("xcd_swizzle", 0),
        num_xcds=num_xcds,
        waves_per_eu=p2.get("waves_per_eu"),
        w_dtype="bf16",
        persist=False,
        rocm_arch=rocm_arch,
        epilog="reduce",
        topk=topk,
        reuse_lds=None,
        use_valid_token_count=has_local_count,
    )
    reduction = compile_moe_reduction(
        topk=topk,
        model_dim=model_dim,
        dtype_str="bf16",
        use_mask=False,
        num_experts=experts,
        skip_dropped=True,
        out_dtype_str="bf16",
        use_weight=False,
        scale_blk=None,
        pitch_align=None,
        streaming_loads=True,
        device=device,
    )
    return gemm1, gemm2, reduction, p1["tile_n"], p2["tile_n"]


def _pointer(address):
    return flyc.from_c_void_p(fx.Uint8, address)


def deterministic_bf16_moe(request, *, kernel1, kernel2, act):
    """fused_moe(deterministic=True) for a FusedMoeRequest with bf16 weights."""
    from aiter.fused_moe import moe_sorting

    x, w1, w2 = request.hidden_states, request.w1, request.w2
    topk_ids = request.topk_ids
    if w2.dtype != w1.dtype:
        raise NotImplementedError(
            f"requires w2.dtype == w1.dtype; got {w1.dtype=}, {w2.dtype=}"
        )
    tokens, topk = topk_ids.shape
    experts, model_dim, inter_dim = w2.shape
    block_m = request.block_size_m
    local_count = request.num_local_tokens
    device = x.device

    sorted_ids, sorted_weights, sorted_experts, num_valid, _ = moe_sorting(
        topk_ids,
        request.topk_weight,
        experts,
        model_dim,
        request.dtype,
        block_m,
        None,
        local_count,
        request.moe_sorting_dispatch_policy,
        accumulate=False,
    )
    out = request.output
    if out is None:
        out = torch.empty((tokens, model_dim), dtype=torch.bfloat16, device=device)
    max_blocks = sorted_experts.shape[0]
    inter = torch.empty(
        (max_blocks * block_m, inter_dim), dtype=torch.bfloat16, device=device
    )
    routes = torch.empty(
        (tokens * topk, model_dim), dtype=torch.bfloat16, device=device
    )

    gemm1, gemm2, reduction, tile_n1, tile_n2 = _launchers(
        kernel1,
        kernel2,
        model_dim,
        inter_dim,
        experts,
        topk,
        act,
        local_count is not None,
        device,
    )
    stream = current_stream_arg(device)
    inter_ptr, routes_ptr = inter.data_ptr(), routes.data_ptr()
    experts_ptr, valid_ptr = sorted_experts.data_ptr(), num_valid.data_ptr()
    ids_ptr = sorted_ids.data_ptr()
    # Kept until the launches: contiguous() may return a new tensor.
    w1, w2 = w1.contiguous(), w2.contiguous()
    route_ids = topk_ids.to(torch.int32).contiguous()
    _run_compiled(
        gemm1,
        x.data_ptr(),
        w1.data_ptr(),
        0,  # weight scale: bf16 weights have none
        experts_ptr,
        valid_ptr,
        ids_ptr,
        tokens,
        gemm1_a16w4_grid(
            block_m, INTER=inter_dim, TILE_N=tile_n1, max_m_blocks=max_blocks
        ),
        1.0,  # SiTUv2 betas and their reciprocals: not read by SiLU and SwiGLU
        1.0,
        1.0,
        1.0,
        runtime_swiglu_limit(request.swiglu_limit, act),
        inter_ptr,
        stream,
    )
    _run_compiled(
        gemm2,
        inter_ptr,
        w2.data_ptr(),
        0,  # weight scale
        experts_ptr,
        valid_ptr,
        ids_ptr,
        sorted_weights.data_ptr(),
        tokens,
        max_blocks,
        gemm2_a16w4_grid(
            block_m, N_OUT=model_dim, TILE_N=tile_n2, max_m_blocks=max_blocks
        ),
        routes_ptr,
        stream,
    )
    _run_compiled(
        reduction,
        _pointer(routes_ptr),
        _pointer(out.data_ptr()),
        _pointer(0),  # expert mask: unused
        _pointer(route_ids.data_ptr()),
        _pointer(0),  # routing weights: stage 2 applied them
        tokens,
        stream,
    )
    if local_count is not None:
        # The sort leaves out the tokens past the local count (num_valid[1]), so
        # stage 2 writes none of their routes and the reduction summed unwritten
        # rows for them.
        rows = torch.arange(tokens, device=device)
        out.masked_fill_((rows >= num_valid[1])[:, None], 0)
    return out
