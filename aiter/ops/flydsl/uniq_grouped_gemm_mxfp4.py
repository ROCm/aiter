# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Count-aware APRE M256 routed GEMMs for the retained EP4 profiles."""

import flydsl.expr as fx
import torch

from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg
from .kernels.uniq_comm.mxfp4_preshuffle_gfx1250_tdm import launch_gemm_a8w4_tdm


# Keep count-aware tuning for H5120. H7168 uses the original end-padded,
# workers256 path: hot isolated timings did not capture its G1/G2 replay cost.
_ROUTED_GEMM_CONFIGS = {(False, 5120, 2304, 96): {4096: (2, 256), 6144: (2, 512), 8192: (2, 256), 16384: (2, 256)},
 (True, 4608, 5120, 96): {4096: (1, 256), 6144: (1, 256), 8192: (1, 512), 16384: (1, 512)}}

_GENERIC_ROUTED_GEMM_LIMITS = {(False, 5120, 2304, 96): 32768, (True, 4608, 5120, 96): 16384}


def _select_routed_gemm_config(N, K, n_experts, first, tokens_per_rank, expert_counts):
    if expert_counts is None or not isinstance(tokens_per_rank, int) or tokens_per_rank < 4096:
        return 0, 256
    key = (first, N, K, n_experts)
    config = _ROUTED_GEMM_CONFIGS.get(key)
    if config is None:
        return 0, 256
    if tokens_per_rank in config:
        return config[tokens_per_rank]
    if tokens_per_rank <= _GENERIC_ROUTED_GEMM_LIMITS.get(key, 0):
        return (1 if first else 2), 256
    return 0, 256


def flydsl_grouped_gemm_a8w4_masked(
    out,
    a,
    w,
    a_scales,
    w_scales,
    m_tile_map,
    *,
    contiguous_m,
    N,
    K,
    stage1_act,
    quant_scale,
    ep_row_map=None,
    expert_counts=None,
    tokens_per_rank=None,
):
    """Use independently retained WPT2 M256/N256/K256 routed tiles.

    GEMM1 produces the activated, quantized APRE input for GEMM2. GEMM2
    applies each routed weight before rounding its local output to BF16.
    Raw pointers avoid the signed 32-bit tensor-shape ABI for the workspace.
    """
    if stage1_act not in (0, 1) or contiguous_m <= 0 or contiguous_m % 256:
        raise ValueError("Routed GEMM requires a positive M256-aligned capacity")
    first = bool(stage1_act)
    profiles = {(4096, 7168): 64, (4608, 5120): 96} if first else {
        (7168, 2048): 64, (5120, 2304): 96
    }
    n_experts = profiles.get((N, K))
    if n_experts is None or m_tile_map.numel() != n_experts:
        raise ValueError("Unsupported routed GEMM geometry or expert map")
    if not first and ep_row_map is None:
        raise ValueError("GEMM2 requires its routed row/weight map")
    routed_opt, workers = _select_routed_gemm_config(N, K, n_experts, bool(first), tokens_per_rank, expert_counts)
    tile_m, tile_n, tile_k = 256, 256, 256
    inter = N // 2 if first else K
    m_warp, n_warp, num_buffers = 2, 2, 4
    out_is_f16, a_is_fp4 = 0, 1
    stage1_quant_out = int(first)
    out_dtype = fx.Uint8 if first else fx.BFloat16
    expected = (
        (
            out,
            torch.uint8 if first else torch.bfloat16,
            contiguous_m * N // (4 if first else 1),
        ),
        (a, torch.uint8, contiguous_m * K // 2),
        (w, torch.uint8, n_experts * N * K // 2),
        (a_scales, torch.uint8, contiguous_m * K // 32),
        (w_scales, torch.uint8, n_experts * N * K // 32),
        (m_tile_map, torch.int32, n_experts),
        (quant_scale, torch.uint8, contiguous_m * inter // 32),
    )
    if not first:
        expected += ((ep_row_map, torch.int32, contiguous_m * 2),)
    if expert_counts is not None:
        expected += ((expert_counts, torch.int32, n_experts),)
    if routed_opt and expert_counts is None:
        raise ValueError('Count-aware routed GEMM requires expert_counts')
    for tensor, dtype, elements in expected:
        if (
            tensor.device != out.device
            or not tensor.is_cuda
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
            or tensor.numel() != elements
            or tensor.data_ptr() % 16
        ):
            raise ValueError(
                "Routed GEMM pointer/device/layout differs from its validated ABI"
            )
    stream = current_stream_arg()
    bias_ptr = ptr_arg(a)
    quant_scale_tensor = quant_scale
    ep_row_map_tensor = ep_row_map if ep_row_map is not None else out
    swiglu_limit, situ_beta, situ_linear_beta = float("inf"), 1.0, 1.0
    gemm_spec = (
        K,
        tile_m,
        tile_n,
        tile_k,
        m_warp,
        n_warp,
        out_is_f16,
        num_buffers,
        a_is_fp4,
    )
    route_spec = (n_experts, stage1_act, 0)
    quant_spec = (stage1_quant_out, 8)
    # I2304 has eighteen N256 gate/up tiles (N4608). CN2 covers every
    # tile with complete multicast clusters, preserving the CM4 pipeline.
    cluster_n = 2 if first and inter == 2304 else 4
    cluster_m = 4
    tdm_spec = (cluster_n, cluster_m, 1, 2, 0, 0)
    ep_spec = (0, 0, 0, 0, 0, 0, 0)
    layout_spec = (0, 0, 0, 1, workers, 0, 1, 0, 1)
    launch_spec = (int(first), N, int(not first))
    _run_compiled(
        launch_gemm_a8w4_tdm,
        ptr_arg(out, out_dtype),
        ptr_arg(a),
        ptr_arg(w),
        ptr_arg(a_scales, fx.Int32),
        ptr_arg(w_scales, fx.Int32),
        contiguous_m,
        stream,
        N,
        *gemm_spec,
        ptr_arg(m_tile_map),
        *route_spec,
        bias_ptr,
        float(swiglu_limit),
        *quant_spec,
        ptr_arg(quant_scale_tensor),
        *tdm_spec,
        *ep_spec,
        ptr_arg(ep_row_map_tensor, fx.Int32),
        float(situ_beta),
        float(situ_linear_beta),
        *layout_spec,
        *launch_spec,
        ptr_arg(expert_counts if expert_counts is not None else a, fx.Int32),
        routed_opt,
        specialization_key=(
            gemm_spec,
            route_spec,
            quant_spec,
            tdm_spec,
            ep_spec,
            layout_spec,
            launch_spec,
            routed_opt,
            out.device,
        ),
    )
    return out
