# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Grouped MXFP4 GEMM launchers."""

from __future__ import annotations

import os

import flydsl.expr as fx
import torch

from .kernels.mega_moe_gfx1250.types import Stage2ScatterContext
from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

_SUPPORTED_CLUSTER_M = (1, 2, 4)
_SUPPORTED_CLUSTER_N = (1, 2, 3, 4)


def _select_bool_env(name: str, csv_value: int) -> int:
    """Select a strict 0/1 environment override or the CSV setting."""
    value = os.environ.get(name)
    if value is None:
        return int(bool(csv_value))
    value = value.strip()
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return int(value)


def _select_tdm_b_th(csv_tdm_b_th: int) -> int:
    """Selects the B-only TDM temporal hint."""
    value = os.environ.get("AITER_TDM_B_TH")
    temporal_hint = int(csv_tdm_b_th) if value is None else int(value.strip())
    if not 0 <= temporal_hint <= 6:
        raise ValueError("AITER_TDM_B_TH must be between 0 and 6")
    return temporal_hint


def _select_cluster_n(n_tiles: int, csv_cluster_n: int) -> int:
    """Selects the environment override or CSV cluster degree."""
    env_cluster_n = os.environ.get("AITER_FLYDSL_MXFP4_CLUSTER_N")
    try:
        if env_cluster_n is not None:
            requested_cluster_n = int(env_cluster_n)
        else:
            requested_cluster_n = int(csv_cluster_n)
    except (TypeError, ValueError) as exc:
        raise ValueError("AITER_FLYDSL_MXFP4_CLUSTER_N must be an integer") from exc
    if requested_cluster_n <= 1:
        return 1
    if requested_cluster_n not in _SUPPORTED_CLUSTER_N:
        return 1
    return requested_cluster_n if n_tiles % requested_cluster_n == 0 else 1


def _select_cluster_m(csv_cluster_m: int, cluster_n: int, stage1_act: int) -> int:
    """Selects the M cluster degree, preserving the legacy automatic policy."""
    env_cluster_m = os.environ.get("AITER_FLYDSL_MXFP4_CLUSTER_M")
    try:
        requested_cluster_m = (
            int(env_cluster_m) if env_cluster_m is not None else int(csv_cluster_m)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("AITER_FLYDSL_MXFP4_CLUSTER_M must be an integer") from exc

    if requested_cluster_m < 1:
        requested_cluster_m = 4 if stage1_act and cluster_n == 4 else 1
    if requested_cluster_m not in _SUPPORTED_CLUSTER_M:
        raise ValueError(
            f"cluster_m must be one of {_SUPPORTED_CLUSTER_M}, got "
            f"{requested_cluster_m}"
        )
    if requested_cluster_m * cluster_n > 16:
        raise ValueError(
            "cluster_m * cluster_n must not exceed 16 workgroups, got "
            f"{requested_cluster_m}x{cluster_n}"
        )
    return requested_cluster_m


def _select_num_waves_per_tensor_tdm(csv_num_waves: int) -> int:
    """Selects the CSV value or falls back to the environment setting."""
    if csv_num_waves in (1, 2, 4):
        return csv_num_waves

    try:
        num_waves = int(os.environ.get("AITER_FLYDSL_NUM_WAVES_PER_TENSOR_TDM", "2"))
    except ValueError as exc:
        raise ValueError(
            "AITER_FLYDSL_NUM_WAVES_PER_TENSOR_TDM must be 1, 2, or 4"
        ) from exc
    if num_waves not in (1, 2, 4):
        raise ValueError(
            "AITER_FLYDSL_NUM_WAVES_PER_TENSOR_TDM must be 1, 2, or 4, got "
            f"{num_waves}"
        )
    return num_waves


def resolve_persistent_workers(stage: int, persistent_workers: int) -> int:
    """Worker count after the AITER_FLYDSL_PERSISTENT_WORKERS{stage} /
    AITER_FLYDSL_PERSISTENT_WORKERS env overrides, which are taken over CSV."""
    return int(
        os.environ.get(
            f"AITER_FLYDSL_PERSISTENT_WORKERS{stage}",
            os.environ.get("AITER_FLYDSL_PERSISTENT_WORKERS", persistent_workers),
        )
    )


_BIAS_MODE = {torch.bfloat16: 1, torch.float32: 2, torch.float16: 3}


def flydsl_grouped_gemm_a8w4_masked(
    out,
    a,
    w,
    a_scales,
    w_scales,
    m_tile_map,
    *,
    n_experts,
    contiguous_m,
    N,
    K,
    tile_m=64,
    tile_n=256,
    tile_k=256,
    m_warp=1,
    n_warp=4,
    num_buffers=3,
    out_is_f16=0,
    a_is_fp4=0,
    a_preshuffled=0,
    stage1_act=0,
    bias=None,
    swiglu_limit=7.0,
    stream=None,
    stage1_quant_out=0,
    quant_scale=None,
    quant_wmma_rep=1,
    cluster_m=-1,
    cluster_n=-1,
    waves_per_tensor_tdm=-1,
    next_stage_prefetch=0,
    tdm_as_in_prologue=0,
    tdm_b_th=0,
    lds_soa_load_interleave=0,
    stage2_scatter: Stage2ScatterContext | None = None,
    ep_destination_stride=0,
    ep_row_map=None,
    post_gemm2_rmsnorm=False,
    situ_beta=1.0,
    situ_linear_beta=1.0,
    row_major_ascale=0,
    a_row_stride_bytes=0,
    a_scale_row_stride_bytes=0,
    persistent_workers=0,
    rolled_drain=0,
    gemm_stage=None,
    m_align=0,
    k_waves=1,
    persistent_contiguous_chunks=0,
    reuse_resident_b=0,
    defer_output_store_wait=0,
    ds_first_n=-1,  # -1: kernel's per-shape IGLP default
    mma_prio=0,
    # moe-specific performance
    m_expert_tile_map=None,
    expert_tile_m=0,
    packed_expert_map=0,
):
    """Launch a contiguous-M grouped GEMM, optionally with persistent workers.

    A positive persistent_workers bounds the grid independently of the routing
    buffer capacity. Workers traverse the live device-side tile range.
    Preshuffled MXFP4 A uses logical (M/16, K/128, 4, 16, 32) tiles, with the
    innermost 32 FP4 values packed into 16 bytes.
    """
    if a_preshuffled and row_major_ascale:
        raise ValueError("A-preshuffled GEMM requires M16K4 activation scales")
    if a_preshuffled and not a_is_fp4:
        raise ValueError("preshuffled A requires MXFP4 activations")
    if a_preshuffled and (
        K % 128
        or contiguous_m % 16
        or tile_m % 16
        or tile_k % 128
        or a_row_stride_bytes
    ):
        raise ValueError(
            "preshuffled A requires M and tile_m divisible by 16, K and "
            "tile_k divisible by 128, and no padded A row stride"
        )
    if a_preshuffled and stage1_quant_out and (N % 256 or tile_n % 64):
        raise ValueError(
            "preshuffled MXFP4 quant output requires N divisible by 256 "
            "and tile_n divisible by 64"
        )
    from .kernels.mxfp4_preshuffle_gfx1250_tdm import (
        launch_gemm_a8w4_tdm,
        launch_gemm_a8w4_tdm_ep,
    )
    from .mega_iod_locality import placed_tile

    if placed_tile(w) is not None:
        raise ValueError(
            "MoE weights placed by moe_shuffle_weight_iod are readable only by "
            "the MegaMoE megakernels and the S1F stage-1 GEMM, not by the "
            "standalone grouped GEMM"
        )
    if stream is None:
        stream = current_stream_arg()
    if isinstance(stream, torch.cuda.Stream):
        # Not the launcher's last argument, where the AOT cache would convert
        # a torch stream itself.
        stream = fx.Stream(stream)
    if stage1_act == 3:
        if float(situ_beta) <= 0.0:
            raise ValueError(f"situ_beta must be > 0, got {situ_beta!r}")
        if float(situ_linear_beta) <= 0.0:
            raise ValueError(f"situ_linear_beta must be > 0, got {situ_linear_beta!r}")
    k_tiles = (K + tile_k - 1) // tile_k
    k_waves = int(k_waves)
    if k_waves < 1:
        raise ValueError(f"k_waves (CSV split_k1/split_k2) must be >= 1, got {k_waves}")
    if k_waves > 1:
        # Each wave group runs the full pipeline on its own K slice, so the
        # slices must be whole and equal; an EP scatter epilogue cannot be split.
        if K % tile_k or k_tiles % k_waves:
            raise ValueError(
                f"k_waves={k_waves} must evenly split the K tiles "
                f"(K={K}, tile_k={tile_k}, {k_tiles} tiles)"
            )
        if stage2_scatter is not None:
            raise ValueError(f"k_waves={k_waves} does not support the EP scatter")
    num_buffers = min(num_buffers, max(1, k_tiles // k_waves))
    if bias is None:
        has_bias = 0
    elif bias.dtype in _BIAS_MODE:
        has_bias = _BIAS_MODE[bias.dtype]
    else:
        raise TypeError(f"bias must be bf16, fp32 or fp16, got {bias.dtype}")
    bias_ptr = ptr_arg(bias) if bias is not None else ptr_arg(a)
    # These arguments only supply base addresses. Pass pointers below so large
    # buffers do not cross the C ABI with signed 32-bit tensor dimensions.
    quant_scale_tensor = out if quant_scale is None else quant_scale
    out_dtype = fx.Float16 if out_is_f16 else fx.BFloat16
    if stage1_quant_out:
        out_dtype = fx.Uint8
    n_tiles = (N + tile_n - 1) // tile_n
    cluster_n = _select_cluster_n(n_tiles, cluster_n)
    stage = (1 if stage1_act else 2) if gemm_stage is None else gemm_stage
    if stage not in (1, 2):
        raise ValueError("gemm_stage must be 1 or 2")
    # A weight placed by moe_shuffle_weight_scale at load time (iod_locality,
    # gfx1250 only) holds only the placed layout, so it is always read placed;
    # iod_locality.mode picks the schedule, which a cluster width its domain
    # runs do not hold whole leaves to the stock grid.
    from .iod_locality import lookup, phase_table, schedule_fits
    from .iod_locality import mode as iod_mode

    b_placed, loc_group = lookup(w, w_scales, N, K, tile_n, tile_k)
    shared = stage2_scatter.shared_experts if stage2_scatter is not None else None
    iod_loc = 0
    if b_placed and schedule_fits(tile_n, cluster_n, loc_group):
        iod_loc = iod_mode()
    cluster_m = _select_cluster_m(cluster_m, cluster_n, stage == 1)
    if m_align:
        # A tile skipped for starting in an expert's padding never reaches the
        # M-cluster barrier its peers wait in; cluster_m only buys B multicast.
        cluster_m = 1
    persistent_workers = resolve_persistent_workers(stage, persistent_workers)
    if shared is not None:
        # The FP8 down tasks are appended to the routed grid. Keep the
        # placed weight reader but use the non-persistent grid for both.
        iod_loc = persistent_workers = 0
        persistent_contiguous_chunks = reuse_resident_b = 0
        defer_output_store_wait = 0
    if persistent_workers < 0:
        raise ValueError("persistent_workers must be nonnegative")
    defer_output_store_wait = int(defer_output_store_wait)
    mma_prio = int(mma_prio)
    if any(
        value not in (0, 1)
        for value in (
            defer_output_store_wait,
            mma_prio,
        )
    ):
        raise ValueError("persistent and pipeline policies must be 0 or 1")
    if persistent_workers:
        if cluster_m != 1:
            raise ValueError("persistent workers require cluster_m=1")
        quant_wire = stage2_scatter is not None and stage2_scatter.combine_quant_bits
        if quant_wire and iod_loc not in (1, 2):
            raise ValueError(
                "a tuned persistent EP scatter grid is for an unquantized "
                "combine wire; the IOD schedule sets its own"
            )
        persistent_workers = (
            (persistent_workers + cluster_n - 1) // cluster_n * cluster_n
        )
    # k_waves owns the grid: no clusters, no persistent workers, no As prologue.
    # Reject a config that asks for them rather than dropping them.
    if k_waves > 1 and (
        cluster_n > 1 or cluster_m > 1 or persistent_workers or tdm_as_in_prologue
    ):
        raise ValueError(
            f"k_waves={k_waves} needs a plain grid, got cluster_n={cluster_n} "
            f"cluster_m={cluster_m} persistent_workers={persistent_workers} "
            f"tdm_as_in_prologue={tdm_as_in_prologue}"
        )
    waves_per_tensor_tdm = _select_num_waves_per_tensor_tdm(waves_per_tensor_tdm)
    if b_placed:
        # Placed B's unit boxes must keep every owner wave at the fences'
        # per-stage count; one wave per tensor always does.
        from .kernels.mxfp4_preshuffle_gfx1250_tdm import placed_tdm_counts_fit

        n_piece = max(1, tile_n // 256) * (tile_k // 128)
        as_pro = _select_bool_env("AITER_GROUPED_GEMM_AS_PROLOGUE", tdm_as_in_prologue)
        waves_per_tensor_tdm = next(
            nw
            for nw in (waves_per_tensor_tdm, 2, 1)
            if nw <= m_warp * n_warp
            and placed_tdm_counts_fit(m_warp * n_warp, nw, as_pro, n_piece)
        )
    loc_sched = 0
    # The schedule is persistent; the EP scatter serves it on every combine
    # wire (a quantized one retires each tile's gather-stores before the next).
    if iod_loc in (1, 2):
        loc_sched = iod_loc
        # The domain schedule walks its own task list, so a row's contiguous
        # chunks (and the resident B they carry) give way to it.
        persistent_contiguous_chunks = reuse_resident_b = 0
        # Workgroups in all, four per CU by default: fewer leave the tail
        # of the per-domain task list on too few CUs (measured on 256 CUs,
        # no cluster: 512 -> 73 us, 1024 -> 68.5 us, 2048 -> 68.5 us).
        pw = int(os.environ.get("AITER_MOE_LOC_PW", "0"))
        if not pw:
            from aiter.jit.utils.chip_info import get_cu_num

            pw = 4 * int(get_cu_num())
        # The grid's x extent, whole groups of 8 clusters.
        step = 8 * cluster_n
        persistent_workers = max(step, pw // cluster_m // step * step)
        if cluster_m > 1 and not os.environ.get("AITER_MOE_LOC_PW"):
            # An M x N cluster waits for cluster_m * cluster_n free CUs: give
            # each at most one task, enough clusters for the busier domain's
            # worst case, so the dispatcher balances them (persistent 4x4 ran
            # GEMM1 ~30 us behind the stock grid, DSR1 EP4 tpr 8192).
            from .iod_locality import domain_tile, schedule_run

            m_tiles = -(-int(contiguous_m) // tile_m)
            n_mu = -(-m_tiles // cluster_m)
            _, _, busiest = domain_tile(
                0,
                0,
                n_mu,
                n_tiles,
                schedule_run(tile_n, cluster_n, loc_group),
                cluster_n,
                lambda c, a, b: a if c else b,
            )
            persistent_workers = step * max(1, -(-busiest // 4))
    rolled_drain = int(rolled_drain)
    if rolled_drain not in (0, 1):
        raise ValueError("rolled_drain must be 0 or 1")
    if cluster_n > 1 and n_tiles % cluster_n:
        raise ValueError(
            f"[grouped-moe tdm] cluster_n={cluster_n} needs n_tiles={n_tiles} "
            f"(N={N}, tile_n={tile_n}) to be an exact multiple"
        )
    enable_ep_scatter = stage2_scatter is not None
    if post_gemm2_rmsnorm and not enable_ep_scatter:
        raise ValueError("post_gemm2_rmsnorm requires the MegaMoE stage2 scatter")
    if enable_ep_scatter and stage2_scatter.combine_quant_bits:
        # N is the payload plane's length and so the scale plane's base, which
        # has to land on a cache line; fp4 packs two elements to the byte and
        # needs twice the element alignment fp8 does. Checked here because N is
        # traced inside @flyc.jit, same as the cluster_n constraint above.
        n_align = 128 * (8 // stage2_scatter.combine_quant_bits)
        if N % n_align:
            raise ValueError(
                f"[grouped-moe tdm] combine_quant_bits="
                f"{stage2_scatter.combine_quant_bits} needs N % {n_align} == 0 to "
                f"keep the scale plane cache-line aligned, got N={N}"
            )
    ep_row_map_tensor = ep_row_map if ep_row_map is not None else out
    # On the EP path scatter bypasses C. Only an inline compact plan can
    # guarantee fresh markers, including on every graph replay. All other
    # launchers keep their ordinary tensor-counter barriers and output.
    kernel_c = out
    scatter_stripes = 0
    if (
        enable_ep_scatter
        and stage2_scatter.compact_markers is not None
        and stage2_scatter.compact_layout
        and stage2_scatter.stage1_gemm1 is not None
        and stage2_scatter.world_size == 4
        and not stage2_scatter.combine_quant_bits
        and (N, K, n_experts) == (5120, 2304, 128)
        and (tile_m, tile_n, tile_k) == (256, 256, 256)
        and (m_warp, n_warp, waves_per_tensor_tdm) == (4, 2, 2)
        and cluster_m == 1
        and cluster_n in (1, 2, 4)
        and persistent_workers == 256
        and num_buffers == 3
        and a_is_fp4
        and a_preshuffled
        and not out_is_f16
        and _select_bool_env("AITER_TDM_NEXT_STAGE_PREFETCH", next_stage_prefetch)
        and not _select_bool_env("AITER_GROUPED_GEMM_AS_PROLOGUE", tdm_as_in_prologue)
        and not (b_placed or loc_sched or shared is not None or post_gemm2_rmsnorm)
        and not (rolled_drain or persistent_contiguous_chunks or reuse_resident_b)
        and not (defer_output_store_wait or m_align or has_bias)
        and k_waves == 1
    ):
        from .kernels.mega_moe_gfx1250.types import (
            PLAN_MARKER_LINES,
            PLAN_MARKER_STRIDE,
        )

        markers = stage2_scatter.compact_markers
        if (
            markers.device != out.device
            or markers.dtype != torch.uint8
            or markers.shape != (PLAN_MARKER_LINES, PLAN_MARKER_STRIDE)
            or not markers.is_contiguous()
            or markers.data_ptr() % PLAN_MARKER_STRIDE
        ):
            raise ValueError("invalid compact-plan GEMM2 marker buffer")
        kernel_c = markers
        scatter_stripes = 16 if _select_bool_env("AITER_EP_GEMM2_MIX", 0) else 1
    # Constexpr launch arguments: the AOT cache compares them by value, where
    # True and 1 differ, so each has one type whatever the caller passed.
    gemm_spec = (
        int(K),
        int(tile_m),
        int(tile_n),
        int(tile_k),
        int(m_warp),
        int(n_warp),
        int(out_is_f16),
        int(num_buffers),
        int(a_is_fp4),
    )
    route_spec = (int(n_experts), int(stage1_act), int(has_bias))
    quant_spec = (int(stage1_quant_out), int(quant_wmma_rep))
    tdm_spec = (
        int(cluster_n),
        int(cluster_m),
        int(_select_bool_env("AITER_TDM_NEXT_STAGE_PREFETCH", next_stage_prefetch)),
        int(waves_per_tensor_tdm),
        int(_select_bool_env("AITER_GROUPED_GEMM_AS_PROLOGUE", tdm_as_in_prologue)),
        int(_select_tdm_b_th(tdm_b_th)),
    )
    ep_spec = (
        int(enable_ep_scatter),
        int(stage2_scatter.arena_handle) if enable_ep_scatter else 0,
        int(stage2_scatter.combine_input_offset) if enable_ep_scatter else 0,
        int(stage2_scatter.slot_stride_bytes) if enable_ep_scatter else 0,
        int(ep_destination_stride),
        int(stage2_scatter.world_size) if enable_ep_scatter else 0,
        int(stage2_scatter.combine_quant_bits) if enable_ep_scatter else 0,
    )
    layout_spec = (
        int(row_major_ascale),
        int(a_row_stride_bytes),
        int(a_scale_row_stride_bytes),
        int(lds_soa_load_interleave),
        int(persistent_workers),
        int(rolled_drain),
        int(a_preshuffled),
        int(m_align),
        int(k_waves),
        int(bool(post_gemm2_rmsnorm)),
        b_placed,
        loc_sched,
    )
    expert_tile_map_ptr = ptr_arg(
        m_expert_tile_map if m_expert_tile_map is not None else m_tile_map
    )
    moe_spec = (
        int(expert_tile_m or tile_m),
        int(m_expert_tile_map is not None),
        int(packed_expert_map),
        int(persistent_contiguous_chunks),
        int(reuse_resident_b),
        defer_output_store_wait,
        int(ds_first_n),
        _select_bool_env("AITER_FLYDSL_MMA_PRIO", mma_prio),
    )
    # Cached launchers need all runtime arguments, even for unused pointers.
    shared_spec = shared.spec(2) if shared is not None else ()
    shared_args = (
        tuple(map(ptr_arg, shared.buffers(2))) if shared_spec else (bias_ptr,) * 5
    )
    _run_compiled(
        launch_gemm_a8w4_tdm_ep() if enable_ep_scatter else launch_gemm_a8w4_tdm,
        ptr_arg(kernel_c, out_dtype),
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
        ptr_arg(phase_table(w) if b_placed == 2 else out, fx.Int32),
        loc_group or 1,
        expert_tile_map_ptr,
        *moe_spec,
        shared_spec,
        *shared_args,
        fx.Int32(shared.x.shape[0] if shared_spec else 0),
        scatter_stripes,
        specialization_key=(
            gemm_spec,
            route_spec,
            quant_spec,
            tdm_spec,
            ep_spec,
            layout_spec,
            loc_group,
            moe_spec,
            # Warmup passes meta tensors on the target device's current stream.
            shared_spec,
            scatter_stripes,
            torch.cuda.current_device() if out.is_meta else out.device.index,
        ),
    )
    return out
