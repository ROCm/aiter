# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fixed-profile APRE routed GEMMs with runtime expert counts."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .uniq_compile import prewarm_compiled_runtime
from flydsl.utils import env

from .kernels.tensor_shim import _run_compiled, _compile_and_keep, current_stream_arg, ptr_arg
from .kernels.uniq_comm.mxfp4_preshuffle_gfx1250_tdm import launch_gemm_a8w4_tdm
from .iod_locality import lookup
from .uniq_execution import ExecutionConfiguration, EXECUTION_BUCKETS, LEGACY_ROUTED_BUCKETS


# Keep count-aware tuning for H5120. H7168 uses the original end-padded,
# workers256 path: hot isolated timings did not capture its G1/G2 replay cost.
_ROUTED_GEMM_CONFIGS = {(False, 5120, 2304, 96): {4096: (2, 256), 6144: (2, 512), 8192: (2, 256), 16384: (2, 256)},
 (True, 4608, 5120, 96): {4096: (1, 256), 6144: (1, 256), 8192: (1, 512), 16384: (1, 512)}}

def _select_routed_gemm_config(N, K, n_experts, first, configuration_bucket, expert_counts,
                             configuration_capacity=None):
    if configuration_bucket is None:
        return 0, 256
    if type(configuration_bucket) is not int or configuration_bucket not in EXECUTION_BUCKETS:
        raise ValueError("Routed GEMM requires a preselected configuration bucket, not live token counts")
    if expert_counts is None:
        return 0, 256
    key = (first, N, K, n_experts)
    config = _ROUTED_GEMM_CONFIGS.get(key)
    if config is None:
        return 0, 256
    bucket = configuration_bucket
    workers = None
    if configuration_capacity is not None:
        profile = ExecutionConfiguration.of(configuration_capacity, 5120, bucket=bucket).profile(5120)
        bucket, workers = profile.routed, profile.routed_workers
    bucket = next(point for point in reversed(LEGACY_ROUTED_BUCKETS) if bucket >= point)
    routed_opt, default_workers = config[bucket]
    return routed_opt, default_workers if workers is None else workers[0 if first else 1]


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
    configuration_bucket=None,
    configuration_capacity=None,
    swiglu_limit=0.0,
    precompile=False,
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
    # The caller preselects this bucket from immutable graph/allocation setup.
    # M, expert_counts and row maps remain runtime inputs to the compiled handle.
    routed_opt, workers = _select_routed_gemm_config(
        N, K, n_experts, bool(first), configuration_bucket, expert_counts, configuration_capacity)
    if (first and (N, K, n_experts) == (4608, 5120, 96)
            and configuration_capacity == 16384 and configuration_bucket == 4096):
        workers = 512
    ordinary_g2 = (not first and (N, K, n_experts) == (5120, 2304, 96)
                   and expert_counts is not None
                   and configuration_bucket is not None)
    if ordinary_g2:
        routed_opt = 0
    routed_input_policy = 2 if routed_opt else 0
    routed_prefetch_bytes = (65536 if ordinary_g2 and configuration_bucket in (4096, 4621, 5119)
                             else 65536 if routed_opt else 0)
    tile_m, tile_n, tile_k = 256, 256, 256
    if ordinary_g2:
        tile_m, tile_n, tile_k = (128, 512, 128)
    inter = N // 2 if first else K
    m_warp, n_warp, num_buffers = 2, 2, 4
    if ordinary_g2:
        m_warp, n_warp, num_buffers = 1, 4, 3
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
    if swiglu_limit < 0:
        raise ValueError("swiglu_limit must be non-negative")
    swiglu_limit = float(swiglu_limit) if swiglu_limit else float("inf")
    situ_beta, situ_linear_beta = 1.0, 1.0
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
    if ordinary_g2:
        cluster_n = 2
    cluster_m = 1 if ordinary_g2 else 4
    tdm_spec = (cluster_n, cluster_m, 1, 2, 0, 0)
    ep_spec = (0, 0, 0, 0, 0, 0, 0)
    layout_spec = (0, 0, 0, 1, workers, 0, 1, 0, 1)
    launch_spec = (int(first), N, int(not first))
    arguments = (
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
        routed_input_policy,
        routed_prefetch_bytes,
    )
    specialization = (
            gemm_spec,
            route_spec,
            quant_spec,
            tdm_spec,
            ep_spec,
            layout_spec,
            launch_spec,
            routed_opt,
            routed_input_policy,
            routed_prefetch_bytes,
            swiglu_limit,
            out.device,
        )
    # ATOM may re-lay model weights at load time. Reuse its placement registry
    # and phase table while retaining count-aware tiles and the weighted BF16
    # epilogue; S1F and the original model tensors remain unchanged.
    loc_phase, b_placed, loc_group = lookup(w, w_scales, N, K, tile_n, tile_k)
    arguments += (b_placed, ptr_arg(loc_phase if loc_phase is not None else a, fx.Int32),
                  loc_group or 1)
    specialization += (b_placed, loc_group or 1)
    if precompile:
        cache = getattr(launch_gemm_a8w4_tdm, "_cf_by_specialization", {})
        if cache.get(specialization) is None:
            # The pointer ABI is identical to the real launch, on out.device.
            # All pointers are null placeholders, so compile cannot execute.
            compile_args = list(arguments)
            pointer_types = {0: out_dtype, 1: fx.Uint8, 2: fx.Uint8, 3: fx.Int32,
                             4: fx.Int32, 17: fx.Uint8, 21: fx.Uint8, 25: fx.Uint8,
                             39: fx.Int32, 54: fx.Int32, 59: fx.Int32}
            assert len(compile_args) == 61, "Routed GEMM compiler ABI changed"
            for index, dtype in pointer_types.items():
                compile_args[index] = flyc.from_c_void_p(dtype, 0)
            compile_args[6] = fx.Stream(None)
            with torch.cuda.device(out.device):
                handle = _compile_and_keep(launch_gemm_a8w4_tdm, *compile_args)
                prewarm_compiled_runtime(handle)
            if handle is not None:
                cache[specialization] = handle
                launch_gemm_a8w4_tdm._cf_by_specialization = cache
            elif not env.compile.compile_only:
                raise RuntimeError("Routed GEMM precompile returned no executable handle")
        return out
    _run_compiled(launch_gemm_a8w4_tdm, *arguments, specialization_key=specialization)
    return out
