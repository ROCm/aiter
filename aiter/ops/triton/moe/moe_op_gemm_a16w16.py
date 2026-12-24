# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MoE GEMM with 16-bit activations and weights.

This module owns the existing public ``moe_gemm_a16w16`` wrapper and extends
it with a config-driven Triton backend surface. The validated public large-M
enablement still lives in the gfx1201-specific fused-MoE follow-up path.
"""

import torch
import triton

from aiter.ops.triton._triton_kernels.moe.moe_op_gemm_a16w16 import (
    _moe_gemm_a16w16 as _moe_gemm_a16w16_kernel_triton,
)
from aiter.ops.triton.moe.moe_routing.routing import ExptData, RoutingData
from aiter.ops.triton.moe.moe_routing.topk_align import (
    align_topk_ids,
    get_topk_align_config,
)
from aiter.ops.triton.moe.reduce import reduce_grouped, validate_reduce_out
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.logger import AiterTritonLogger
from aiter.ops.triton.utils.moe_config_utils import get_moe_dispatch

_LOGGER = AiterTritonLogger()

_GLUON_SUPPORTED_ARCHS = ("gfx1250",)


def is_gluon_available():
    """True when the gluon backend supports the current GPU architecture.

    The match is exact. A substring match would also accept gfx1250-strict,
    which this op does not tune, test or benchmark.
    """
    try:
        return get_arch() in _GLUON_SUPPORTED_ARCHS
    except Exception:  # noqa: BLE001
        return False


def is_triton_a16w16_available():
    """True when the current GPU arch ships Triton A16W16 MoE configs."""
    try:
        return bool(get_moe_dispatch("MOE-GEMM-A16W16", get_arch(), "triton"))
    except Exception:  # noqa: BLE001
        return False


def _load_gluon_backend():
    from aiter.ops.triton._gluon_kernels.gfx1250.moe.moe_op_gemm_a16w16 import (
        _moe_gemm_a16w16 as _moe_gemm_a16w16_gluon,
    )
    from aiter.ops.triton._gluon_kernels.gfx1250.moe.moe_op_gemm_a16w16 import (
        get_moe_a16w16_layouts,
    )

    return _moe_gemm_a16w16_gluon, get_moe_a16w16_layouts


def can_overflow_int32(tensor: torch.Tensor):
    max_int32 = (1 << 31) - 1
    offset = 0
    for i in range(tensor.ndim):
        offset += (tensor.shape[i] - 1) * tensor.stride(i)
    return offset > max_int32


def should_upcast_indices(*args):
    return any(tensor is not None and can_overflow_int32(tensor) for tensor in args)


def m2bucket(m):
    if m <= 8:
        return "tiny"
    if m <= 32:
        return "small"
    if m <= 128:
        return "medium"
    if m <= 256:
        return "medium2"
    if m <= 512:
        return "large"
    return "xlarge"


def allocate_output(
    M,
    N,
    out_dtype,
    reduction_n_matmul,
    reduction_n_reduction,
    routing_data,
    scatter_indx,
    split_k,
    device,
    output=None,
):
    if routing_data.n_expts_act == 1 or scatter_indx is None:
        y_rows = M
    else:
        # compressed number of rows
        y_rows = scatter_indx.shape[0] // routing_data.n_expts_act
    matmul_shape = (split_k, M, N // reduction_n_matmul)
    final_shape = (y_rows, N // reduction_n_matmul // reduction_n_reduction)
    matmul_output = torch.empty(matmul_shape, device=device, dtype=out_dtype)
    if scatter_indx is not None or split_k > 1:
        final_output = validate_reduce_out(output, final_shape, out_dtype, device)
    else:
        assert output is None, "output requires scatter or split-K reduction"
        final_output = None
    return matmul_output, final_output


def get_kernel_config_gluon(m, n, k, routing_data, apply_swiglu=False):
    """Tuned gfx1250 Gluon config for one call."""
    block_m = routing_data.block_m

    tuned = get_moe_dispatch("A16W16", get_arch(), "gluon")
    suffix = "_swiglu" if apply_swiglu else ""
    for key in (
        f"bm{block_m}{suffix}_n{n}_k{k}_{m2bucket(m)}",
        f"bm{block_m}{suffix}_any",
        f"bm{block_m}_any",
    ):
        if key in tuned:
            break
    cfg = tuned[key]

    block_k = cfg["block_k"]
    # The steady-state loop runs num_k_iter - (num_buffers - 1) times, so the
    # pipeline cannot be deeper than the number of K tiles.
    num_buffers = min(cfg["num_buffers"], triton.cdiv(k, block_k))

    config = dict(cfg)
    # block_m comes from routing, and the pipeline cannot be deeper than K.
    config["block_m"] = block_m
    config["num_buffers"] = num_buffers
    return config


def _get_kernel_config_triton(block_m: int, n: int, k: int):
    key = f"bm{block_m}_n{n}_k{k}"
    dispatch = get_moe_dispatch("MOE-GEMM-A16W16", get_arch(), "triton")
    if key not in dispatch:
        raise NotImplementedError(f"MOE-GEMM-A16W16 config is not available for {key}")
    config = dict(dispatch[key])
    w_cache_modifier = (
        config["w_cache_modifier"]
        if block_m <= config["w_cache_modifier_block_m_leq"]
        else None
    )
    return {
        "block_m": block_m,
        "block_n": config["block_n"],
        "block_k": config["block_k"],
        "group_m": config["group_m"],
        "xcd_swizzle": config["xcd_swizzle"],
        "w_cache_modifier": w_cache_modifier,
        "split_k": 1,
        "num_warps": config["num_warps"],
        "num_stages": config["num_stages"],
    }


def build_routing_from_topk(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    num_experts: int,
    block_m: int = 32,
):
    return align_topk_ids(
        topk_ids, topk_weights, num_experts=num_experts, block_m=block_m
    )


def _extract_expt_launch_metadata(expt_data: ExptData | None):
    if expt_data is None:
        return None, None, None, None
    return (
        expt_data.hist,
        expt_data.token_offs_pad[-1],
        expt_data.token_offs_raw,
        expt_data.block_pid_map,
    )


def _launch_moe_gemm_a16w16_triton(
    y: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    gammas,
    gather_indx,
    expt_hist,
    expt_token_offs_raw,
    expt_hist_sum,
    expt_block_pid_map,
    grid_m: int,
    grid_n: int,
    apply_swiglu: bool,
    n_expts_act: int,
    config: dict,
    k: int,
    n: int,
    upcast_indices: bool,
):
    grid = grid_m * grid_n

    _moe_gemm_a16w16_kernel_triton[(grid,)](
        y,
        y.stride(0),
        y.stride(1),
        y.stride(2),
        x,
        x.stride(0),
        x.stride(1),
        w,
        w.stride(0),
        w.stride(1),
        w.stride(2),
        gammas,
        n,
        k,
        gather_indx,
        expt_hist,
        expt_token_offs_raw,
        expt_hist_sum,
        expt_block_pid_map,
        grid_m,
        grid_n,
        apply_swiglu,
        n_expts_act,
        config["block_m"],
        config["block_n"],
        config["block_k"],
        config["group_m"],
        config["xcd_swizzle"],
        k % config["block_k"] == 0,
        k % config["block_k"],
        config["w_cache_modifier"],
        upcast_indices,
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
    )


def moe_gemm_a16w16(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scales=None,  # API compatibility with lower-precision MoE ops; must be None
    w_scales=None,  # API compatibility with lower-precision MoE ops; must be None
    x_static_scale=None,  # API compatibility; must be None
    quant_static_scale=None,  # API compatibility; must be None
    bias=None,
    routing_data: RoutingData | None = None,
    gather_indx=None,
    scatter_indx=None,
    gammas=None,
    out_dtype=torch.bfloat16,
    apply_swiglu=False,
    alpha=1.0,
    limit=1.0,
    swiglu_add_residual=True,
    unpadded_N=None,
    unpadded_K=None,
    backend: str | None = None,
    *,
    output: torch.Tensor | None = None,
):
    """Multiply routed 16-bit activation rows by their expert weights.

    Args:
        x: Activation matrix of shape ``[rows, K]``.
        w: Expert weights. Gluon uses ``[E, K, N]`` with a packed last
            dimension. Triton uses contiguous ``[E, N, K]``.
        x_scales: Must be None for 16-bit activations.
        w_scales: Must be None for 16-bit weights.
        x_static_scale: Must be None.
        quant_static_scale: Must be None.
        bias: Optional per-expert bias for Gluon.
        routing_data: Expert metadata and tile size from the routing wrapper.
        gather_indx: Optional indices that gather activation rows by expert.
        scatter_indx: Optional indices that group routed rows by output token.
        gammas: Optional weights in expert-grouped route order.
        out_dtype: 16-bit output dtype.
        apply_swiglu: Apply SwiGLU and halve the output width.
        alpha: SwiGLU multiplier.
        limit: SwiGLU clamp limit.
        swiglu_add_residual: Add the residual term in SwiGLU.
        unpadded_N: Logical Gluon output width when the M tile has 16 rows.
        unpadded_K: Logical Gluon input width when the M tile has 16 rows.
        backend: "gluon", "triton", or None to prefer Gluon when available.
        output: Optional destination for scatter or split-K reduction. It must
            match the result shape, dtype and device, and have a packed last
            dimension.

    Returns:
        The result with one row per grouped token when scattering, or one row
        per gathered route (input row if there is no gather). The width is N,
        or N // 2 with SwiGLU. Returns ``output`` when supplied.

    Limits:
        Gluon runs on gfx1250. Triton requires a matching config, contiguous
        BF16 or FP16 activations and weights, and no bias or unpadded dimensions.
        Triton SwiGLU requires alpha=1.0, limit=1.0 and swiglu_add_residual=True.
    """
    arch = get_arch()
    backend_name = None if backend is None else backend.lower()
    use_gluon = backend_name in (None, "gluon") and is_gluon_available()
    use_triton_a16w16 = (
        backend_name in (None, "triton") and is_triton_a16w16_available()
    )

    assert use_gluon or use_triton_a16w16, (
        "moe_gemm_a16w16 is implemented only for gfx1250/gluon or "
        f"config-backed Triton, got arch={arch!r}, backend={backend!r}"
    )

    assert x_scales is None, "x_scales must be none"
    assert w_scales is None, "w_scales must be none"
    assert x_static_scale is None, "x_static_scale must be none"
    assert quant_static_scale is None, "quant_static_scale must be none"
    assert x.dtype.itemsize == 2, f"x must be 16-bit, got {x.dtype}"
    assert w.dtype.itemsize == 2, f"w must be 16-bit, got {w.dtype}"
    assert out_dtype.itemsize == 2, f"out_dtype must be 16-bit, got {out_dtype}"
    assert w.stride(-1) == 1, "`w` must be contiguous along its last dim"

    _LOGGER.info(
        "MOE_GEMM_A16W16: x=%s w=%s bias=%s apply_swiglu=%s",
        x.shape,
        w.shape,
        None if bias is None else bias.shape,
        apply_swiglu,
    )

    M = x.shape[-2] if gather_indx is None else gather_indx.shape[0]
    block_m = routing_data.block_m
    if use_triton_a16w16:
        assert bias is None, "Triton moe_gemm_a16w16 does not support bias"
        assert unpadded_N is None, "Triton moe_gemm_a16w16 has no unpadded_N"
        assert unpadded_K is None, "Triton moe_gemm_a16w16 has no unpadded_K"
        if apply_swiglu:
            assert alpha == 1.0, "Triton a16w16 only supports alpha=1.0"
            assert limit == 1.0, "Triton a16w16 only supports limit=1.0"
            assert (
                swiglu_add_residual
            ), "Triton a16w16 requires swiglu_add_residual=True"

        assert x.dtype in (torch.bfloat16, torch.float16)
        assert w.dtype in (torch.bfloat16, torch.float16)
        assert x.is_contiguous()
        assert w.is_contiguous()

        num_experts, N, K = w.shape
        assert num_experts == routing_data.n_expts_tot
        assert x.shape[-1] == K
        config = _get_kernel_config_triton(block_m, N, K)
        _moe_gemm_a16w16_gluon = None
        get_moe_a16w16_layouts = None
    else:
        _moe_gemm_a16w16_gluon, get_moe_a16w16_layouts = _load_gluon_backend()
        K, N = x.shape[-1], w.shape[-1]
        if unpadded_N and block_m == 16:
            N = unpadded_N
        if unpadded_K and block_m == 16:
            K = unpadded_K
        config = get_kernel_config_gluon(M, N, K, routing_data, apply_swiglu)

    if apply_swiglu:
        apply_swiglu_matmul = True
        reduction_n_matmul = 2
        apply_swiglu_reduction = False
        reduction_n_reduction = 1
    else:
        apply_swiglu_matmul = False
        reduction_n_matmul = 1
        apply_swiglu_reduction = False
        reduction_n_reduction = 1

    y, y_final = allocate_output(
        M,
        N,
        out_dtype,
        reduction_n_matmul,
        reduction_n_reduction,
        routing_data,
        scatter_indx,
        config["split_k"],
        x.device,
        output,
    )
    stride_bias = None if bias is None else bias.stride(0)

    expt_hist, expt_hist_sum, expt_token_offs_raw, expt_block_pid_map = (
        _extract_expt_launch_metadata(routing_data.expt_data)
    )

    grid_m = routing_data.n_blocks(M, config["block_m"])
    if use_triton_a16w16:
        # Triton stage1 fusion reduces the logical output-N seen by the matmul grid.
        out_n = N // reduction_n_matmul
        grid_n = triton.cdiv(out_n, config["block_n"])
        _launch_moe_gemm_a16w16_triton(
            y,
            x,
            w,
            gammas=gammas,
            gather_indx=gather_indx,
            expt_hist=expt_hist,
            expt_token_offs_raw=expt_token_offs_raw,
            expt_hist_sum=expt_hist_sum,
            expt_block_pid_map=expt_block_pid_map,
            grid_m=grid_m,
            grid_n=grid_n,
            apply_swiglu=apply_swiglu_matmul,
            n_expts_act=routing_data.n_expts_act,
            config=config,
            k=K,
            n=N,
            upcast_indices=should_upcast_indices(x, w, y, gather_indx),
        )
    else:
        # Gluon keeps grid-N in the original output space even when activation fusion is enabled.
        grid_n = triton.cdiv(N, config["block_n"])
        grid = grid_m * grid_n * config["split_k"]

        _moe_gemm_a16w16_gluon[(grid,)](
            y,
            y.stride(0),
            y.stride(1),
            y.stride(2),
            x,
            x.stride(0),
            x.stride(1),
            w,
            w.stride(0),  # stride_w_e
            w.stride(1),  # stride_w_k
            w.stride(2),  # stride_w_n
            bias,
            stride_bias,
            gammas,
            M,
            N,
            K,
            gather_indx,
            expt_hist,
            expt_token_offs_raw,
            expt_hist_sum,
            expt_block_pid_map,
            grid_m,
            grid_n,
            apply_swiglu_matmul,
            alpha,
            limit,
            reduction_n_matmul,
            swiglu_add_residual,
            routing_data.n_expts_act,
            config["block_m"],
            config["block_n"],
            config["block_k"],
            config["group_m"],
            XCD_SWIZZLE=config["xcd_swizzle"],
            NUM_BUFFERS=config["num_buffers"],
            NUM_SUBTILES=config["num_subtiles"],
            EVEN_K=K % config["block_k"] == 0,
            **get_moe_a16w16_layouts(
                config["num_warps"],
                config["block_m"],
                config["block_n"],
                config["block_k"],
                config["block_n"] // reduction_n_matmul,
                config["num_ctas"],
                (
                    16
                    if (gather_indx is not None and gather_indx.dtype == torch.uint16)
                    else 8
                ),
                config["cluster_split"],
            ),
            num_warps=config["num_warps"],
            UPCAST_INDICES=should_upcast_indices(x, w, y),
            waves_per_eu=config["waves_per_eu"],
            num_ctas=config["num_ctas"],
        )

    group_indx = (
        None
        if scatter_indx is None
        else scatter_indx.view(-1, routing_data.n_expts_act)
    )
    y_final = reduce_grouped(
        y,
        group_indx,
        y_final,
        apply_swiglu_reduction,
        alpha,
        limit,
        reduction_n_reduction,
        out_dtype=out_dtype,
        swiglu_add_residual=swiglu_add_residual,
    )

    return y_final


def fused_moe_bf16_g1u1_gfx1201_large_m(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
):
    """Run two BF16 expert GEMMs with SwiGLU and weighted route reduction.

    Args:
        hidden_states: Contiguous activations with shape ``[tokens, model_dim]``.
        w1: Contiguous gate and up weights with shape ``[E, 2 * inter_dim, model_dim]``.
        w2: Contiguous down weights with shape ``[E, model_dim, inter_dim]``.
        topk_weight: Contiguous weights for each selected route.
        topk_ids: Contiguous int32 expert IDs with shape ``[tokens, topk]``.
        output: Optional BF16 result buffer on the activation device with shape
            ``[tokens, model_dim]`` and a packed last dimension.

    Returns:
        Reduced BF16 activations with shape ``[tokens, model_dim]``. Returns
        the caller's buffer when supplied.

    Limits:
        Requires matching configs for route alignment and both GEMMs.
    """
    assert hidden_states.is_contiguous()
    assert w1.is_contiguous()
    assert w2.is_contiguous()
    experts = w1.shape[0]
    route_cfg = get_topk_align_config()
    routing_data, gather_indx, scatter_indx, sorted_weights = build_routing_from_topk(
        topk_ids, topk_weight, num_experts=experts, block_m=route_cfg["block_m"]
    )
    stage1 = moe_gemm_a16w16(
        hidden_states,
        w1,
        routing_data=routing_data,
        gather_indx=gather_indx,
        apply_swiglu=True,
        out_dtype=torch.bfloat16,
        backend="triton",
    )
    return moe_gemm_a16w16(
        stage1,
        w2,
        routing_data=routing_data,
        scatter_indx=scatter_indx,
        gammas=sorted_weights,
        out_dtype=torch.bfloat16,
        backend="triton",
        output=output,
    )
