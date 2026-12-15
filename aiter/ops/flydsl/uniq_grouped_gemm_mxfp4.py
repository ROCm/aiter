# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Validated APRE M256 routed GEMMs for the unique-comm EP4 profile."""

import flydsl.expr as fx
import torch

from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg
from .kernels.uniq_comm.mxfp4_preshuffle_gfx1250_tdm import launch_gemm_a8w4_tdm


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
    ep_row_map=None
):
    """Use the retained persistent CM4/CN4, WPT2 M256/N256/K256 tile.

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
    layout_spec = (0, 0, 0, 1, 256, 0, 1, 0, 1)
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
        specialization_key=(
            gemm_spec,
            route_spec,
            quant_spec,
            tdm_spec,
            ep_spec,
            layout_spec,
            launch_spec,
            out.device,
        ),
    )
    return out
