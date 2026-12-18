# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Grouped MXFP4 GEMM launchers."""

from __future__ import annotations

import os

import flydsl.expr as fx
import torch
from aiter.utility.env_once import env_once

from .kernels.mega_moe_gfx1250.types import Stage2ScatterContext
from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

_SUPPORTED_CLUSTER_M = (1, 2, 4)
_SUPPORTED_CLUSTER_N = (1, 2, 3, 4)


def _select_bool_env(name: str, csv_value: int) -> int:
    """Select a strict 0/1 environment override or the CSV setting."""
    value = env_once(name)
    if value is None:
        return int(bool(csv_value))
    value = value.strip()
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return int(value)


def _select_tdm_b_th(csv_tdm_b_th: int) -> int:
    """Selects the B-only TDM temporal hint."""
    value = env_once("AITER_TDM_B_TH")
    temporal_hint = int(csv_tdm_b_th) if value is None else int(value.strip())
    if not 0 <= temporal_hint <= 6:
        raise ValueError("AITER_TDM_B_TH must be between 0 and 6")
    return temporal_hint


def _select_cluster_n(n_tiles: int, csv_cluster_n: int) -> int:
    """Selects the environment override or CSV cluster degree."""
    env_cluster_n = env_once("AITER_FLYDSL_MXFP4_CLUSTER_N")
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
    env_cluster_m = env_once("AITER_FLYDSL_MXFP4_CLUSTER_M")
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
        num_waves = int(env_once("AITER_FLYDSL_NUM_WAVES_PER_TENSOR_TDM", "2"))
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
        env_once(
            f"AITER_FLYDSL_PERSISTENT_WORKERS{stage}",
            env_once("AITER_FLYDSL_PERSISTENT_WORKERS", persistent_workers),
        )
    )


_BIAS_MODE = {torch.bfloat16: 1, torch.float32: 2, torch.float16: 3}


# Decode batches the tp_gather GEMM1 serves (8 route ids a lane, one wave).
_TP_GATHER_MAX_TOKENS = 64


def _tp_gather_args(tp_gather, block_threads: int):
    """``(spec, pointer args)`` of a ``tp_gather`` launch (GEMM1 re-derives the
    TP route and gathers token-major MXFP4 rows; see
    ``build_gemm_a8w4_tdm_task``); without one, the off spec and null
    pointers (the shared-fold launcher always takes them).

    ``tp_gather``: ``{"topk_ids": int32 [T, 4], "topids_to_rows": int32 [T, 4]
    (written), "masked_m": int32 [E] (written), "align": expert row alignment,
    "row_to_route": optional int32 [contiguous_m] (written), "lite": optional
    token bound (<= 16) for the wave-level route}``. ``psum`` is written to the
    GEMM's tile-map argument.
    """
    if tp_gather is None:
        null = ptr_arg(None)
        return (0, 1, 0, 0), (null, null, null, null, 0)
    ids = tp_gather["topk_ids"]
    rows = tp_gather["topids_to_rows"]
    tokens, topk = ids.shape
    assert topk == 4 and ids.dtype == torch.int32 and ids.is_contiguous()
    assert rows.dtype == torch.int32 and rows.is_contiguous() and rows.numel() == ids.numel()
    # Tokens per thread, rounded up to a power of two so a few builds serve
    # every decode batch (the ids past ``tokens`` read as dropped).
    slots = 1
    while slots * block_threads < tokens:
        slots *= 2
    row_route = tp_gather.get("row_to_route")
    spec = (1, slots, int(tp_gather["align"]), int(row_route is not None))  # gather, slots, align, row map
    ptrs = (
        ptr_arg(ids),
        ptr_arg(rows),
        ptr_arg(tp_gather["masked_m"]),
        ptr_arg(row_route),
        int(tokens),
    )
    return spec, ptrs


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
    shared_fold: "SharedFoldTiles | None" = None,
    tp_gather: dict | None = None,
    psum_one_trip: int = 0,
    tile_order=0,
    g2_prefetch: dict | None = None,
    tp_plan: torch.Tensor | None = None,
):
    """Launch a contiguous-M grouped GEMM, optionally with persistent workers.

    A positive persistent_workers bounds the grid independently of the routing
    buffer capacity. Workers traverse the live device-side tile range.
    Preshuffled MXFP4 A uses logical (M/16, K/128, 4, 16, 32) tiles, with the
    innermost 32 FP4 values packed into 16 bytes.

    ``shared_fold`` adds a dense FP8 x FP8 expert's tiles (same N, K, activation
    and output kind) to the launch, see ``SharedFoldTiles``.

    ``tp_gather`` (stage 1 only): ``a`` / ``a_scales`` are token-major MXFP4
    rows and their E8M0 rows, no route/quant launch ran, and the GEMM derives
    the TP route itself (``_tp_gather_args``); it runs unclustered and
    non-persistent. ``k_waves`` > 1 splits its K over wave groups inside the
    workgroup (K partials summed in group order: not bit-exact).

    ``tile_order`` 1 (plain grid, no cluster / persistent workers): m-major
    tile ids, so a decode step's populated tiles spread evenly over the XCDs.
    Same tile bodies, same bytes.

    ``g2_prefetch`` (tp_gather only): ``{"w": GEMM2 weights (uint8, the
    preshuffled [E, N2, K2/2]), "ws": their E8M0 (int32 view), "N": N2, "K":
    K2}``; each workgroup prefetches its share of its expert's GEMM2 bytes
    after its last TDM load. ``tp_plan`` (tp_gather only): the router's
    routing plan (int32, ``offline/interface_p1_p2.md``) read in place of the
    route derivation; the router then owns psum / masked_m / topids_to_rows.

    ``psum_one_trip``: read the tile map in one round trip (see
    ``build_gemm_a8w4_tdm_task``); taken only on the plain path (no
    persistent workers, M cluster, m_align, EP scatter or tp_gather).
    """
    if shared_fold is not None:
        return _grouped_gemm_shared_fold(
            out,
            a,
            w,
            a_scales,
            w_scales,
            m_tile_map,
            shared_fold,
            n_experts=n_experts,
            contiguous_m=contiguous_m,
            N=N,
            K=K,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            m_warp=m_warp,
            n_warp=n_warp,
            num_buffers=num_buffers,
            out_is_f16=out_is_f16,
            a_is_fp4=a_is_fp4,
            a_preshuffled=a_preshuffled,
            stage1_act=stage1_act,
            bias=bias,
            swiglu_limit=swiglu_limit,
            stream=stream,
            stage1_quant_out=stage1_quant_out,
            quant_scale=quant_scale,
            quant_wmma_rep=quant_wmma_rep,
            cluster_m=cluster_m,
            cluster_n=cluster_n,
            waves_per_tensor_tdm=waves_per_tensor_tdm,
            next_stage_prefetch=next_stage_prefetch,
            tdm_as_in_prologue=tdm_as_in_prologue,
            tdm_b_th=tdm_b_th,
            lds_soa_load_interleave=lds_soa_load_interleave,
            stage2_scatter=stage2_scatter,
            row_major_ascale=row_major_ascale,
            a_row_stride_bytes=a_row_stride_bytes,
            a_scale_row_stride_bytes=a_scale_row_stride_bytes,
            persistent_workers=persistent_workers,
            rolled_drain=rolled_drain,
            m_align=m_align,
            k_waves=k_waves,
            tp_gather=tp_gather,
        )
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
    cluster_m = _select_cluster_m(cluster_m, cluster_n, stage == 1)
    if m_align:
        # A tile skipped for starting in an expert's padding never reaches the
        # M-cluster barrier its peers wait in; cluster_m only buys B multicast.
        cluster_m = 1
    persistent_workers = resolve_persistent_workers(stage, persistent_workers)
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
    if tp_gather is not None:
        if not (stage1_act and a_is_fp4) or a_preshuffled or row_major_ascale:
            raise ValueError("tp_gather is the MXFP4 stage-1 GEMM on token-major rows")
        # One tile per workgroup: the route is re-derived per workgroup.
        persistent_workers = 0
        cluster_n = cluster_m = 1
    if persistent_workers:
        if cluster_m != 1:
            raise ValueError("persistent workers require cluster_m=1")
        if stage2_scatter is not None and stage2_scatter.combine_quant_bits:
            raise ValueError(
                "persistent EP scatter requires an unquantized combine wire"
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
    one_trip = int(
        bool(psum_one_trip)
        and not persistent_workers
        and cluster_m == 1
        and not m_align
        and not enable_ep_scatter
        and tp_gather is None
        and m_expert_tile_map is None
        and shared_fold is None
        and (stage2_scatter is None or stage2_scatter.shared_experts is None)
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
    if tp_gather is not None:
        from .kernels.mxfp4_preshuffle_gfx1250_tdm import launch_gemm_a8w4_tdm_tpg

        if tdm_spec[2] or tdm_spec[4] or out_is_f16 or bias is not None:
            raise ValueError("tp_gather: no next-stage prefetch, As prologue, f16 out or bias")
        if not stage1_quant_out or quant_scale is None:
            raise ValueError("tp_gather is the quantized stage-1 GEMM")
        if (
            g2_prefetch is not None
            or tp_plan is not None
            or tp_gather.get("row_to_route") is not None
        ):
            raise ValueError("tp_gather on the TDM GEMM1: no g2_prefetch, tp_plan or row map")
        ids = tp_gather["topk_ids"]
        rows = tp_gather["topids_to_rows"]
        masked_m = tp_gather["masked_m"]
        tokens, topk = ids.shape
        if topk != 4 or not 1 <= tokens <= _TP_GATHER_MAX_TOKENS:
            raise ValueError(f"tp_gather: top-4 and 1..{_TP_GATHER_MAX_TOKENS} tokens")
        assert ids.dtype == torch.int32 and ids.is_contiguous()
        assert rows.dtype == torch.int32 and rows.is_contiguous() and rows.numel() == ids.numel()
        assert masked_m.dtype == torch.int32 and masked_m.numel() == n_experts
        assert m_tile_map.dtype == torch.int32 and m_tile_map.numel() >= n_experts
        assert a.shape[-2] >= tokens and a.shape[-1] * 2 == K and a.is_contiguous()
        assert a_scales.shape[-2] >= tokens and a_scales.shape[-1] == K // 32
        assert a_scales.is_contiguous()
        tpg_spec = (
            N, K, tile_m, tile_n, tile_k, m_warp, n_warp, num_buffers, n_experts,
            stage1_act, quant_wmma_rep, tdm_spec[3], tdm_spec[5],
            int(lds_soa_load_interleave), rolled_drain, k_waves, moe_spec[0],
            moe_spec[6], moe_spec[7], _TP_GATHER_MAX_TOKENS, int(tp_gather["align"]),
        )
        _run_compiled(
            launch_gemm_a8w4_tdm_tpg,
            ptr_arg(out, out_dtype),
            ptr_arg(a),
            ptr_arg(w),
            ptr_arg(a_scales, fx.Int32),
            ptr_arg(w_scales, fx.Int32),
            contiguous_m,
            stream,
            *tpg_spec[:8],  # N .. num_buffers
            ptr_arg(m_tile_map),  # psum, written
            n_experts,
            stage1_act,
            float(swiglu_limit),
            quant_wmma_rep,
            ptr_arg(quant_scale_tensor),
            *tpg_spec[11:15],  # waves per tensor .. rolled_drain
            float(situ_beta),
            float(situ_linear_beta),
            *tpg_spec[15:],  # k_waves .. align
            ptr_arg(ids),
            ptr_arg(rows),
            ptr_arg(masked_m),
            int(tokens),
            specialization_key=("tpg", tpg_spec),
        )
        return out
    if g2_prefetch is not None or tp_plan is not None:
        raise ValueError("g2_prefetch / tp_plan ride the tp_gather GEMM1")
    shared = stage2_scatter.shared_experts if stage2_scatter is not None else None
    # GEMM2 knows its routed LDS budget only while building the kernel.
    shared_spec = (
        tuple(shared.spec(2, occupancy) for occupancy in (1, 2, 4))
        if shared is not None
        else ()
    )
    shared_args = tuple(
        ptr_arg(t) for t in (shared.buffers(2)[:5] if shared else (out,) * 5)
    )
    _run_compiled(
        launch_gemm_a8w4_tdm_ep() if enable_ep_scatter else launch_gemm_a8w4_tdm,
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
        expert_tile_map_ptr,
        *moe_spec,
        shared_spec,
        *shared_args,
        fx.Int32(shared.x.shape[0] if shared is not None else 0),
        # psum_one_trip rides a trailing constexpr only when on, so the default
        # launch keeps its arguments and AOT key.
        *((one_trip,) if one_trip else ()),
        specialization_key=(
            gemm_spec,
            route_spec,
            quant_spec,
            tdm_spec,
            ep_spec,
            layout_spec,
            moe_spec,
            shared_spec,
        )
        + ((("psum_one_trip", one_trip),) if one_trip else ()),
    )
    return out


class SharedFoldTiles:
    """A dense FP8 x FP8 expert's operands and tile for ``shared_fold``.

    ``a``: FP8 E4M3 rows ``[cap, K]`` in token order, ``rows`` of them live;
    ``a_scale``: their e8m0, row-major ``[cap, K/32]`` with ``row_major_ascale``,
    else the M16K4 layout a stage-1 quant epilogue with ``quant_wmma_rep ==
    tile_m // m_warp // 16`` writes; ``w``: FP8 E4M3 row-major ``[N, K]`` (gate
    and up rows interleaved for a stage-1 GEMM, as the routed GUGU weights);
    ``w_scale``: its e8m0 in the routed n32k4 layout (``shuffle_scale_n32k4``);
    ``out``: ``[cap, N/2]`` FP8 (stage 1, with ``quant_scale`` its e8m0) or
    ``[cap, N]`` BF16/FP16 (stage 2). ``cap`` is a multiple of ``tile_m`` and of
    the e8m0 tile ``16 * quant_wmma_rep``.
    """

    __slots__ = (
        "out",
        "a",
        "w",
        "a_scale",
        "w_scale",
        "quant_scale",
        "rows",
        "cap",
        "tile_m",
        "tile_n",
        "tile_k",
        "m_warp",
        "n_warp",
        "num_buffers",
        "quant_wmma_rep",
        "row_major_ascale",
    )

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.pop(k, None))
        if kw:
            raise TypeError(f"unknown SharedFoldTiles fields {sorted(kw)}")


def _grouped_gemm_shared_fold(
    out,
    a,
    w,
    a_scales,
    w_scales,
    m_tile_map,
    sh: SharedFoldTiles,
    *,
    n_experts,
    contiguous_m,
    N,
    K,
    tile_m,
    tile_n,
    tile_k,
    m_warp,
    n_warp,
    num_buffers,
    out_is_f16,
    a_is_fp4,
    a_preshuffled,
    stage1_act,
    bias,
    swiglu_limit,
    stream,
    stage1_quant_out,
    quant_scale,
    quant_wmma_rep,
    cluster_m,
    cluster_n,
    waves_per_tensor_tdm,
    next_stage_prefetch,
    tdm_as_in_prologue,
    tdm_b_th,
    lds_soa_load_interleave,
    stage2_scatter,
    row_major_ascale,
    a_row_stride_bytes,
    a_scale_row_stride_bytes,
    persistent_workers,
    rolled_drain,
    m_align,
    k_waves,
    tp_gather=None,
):
    from .kernels.mxfp4_preshuffle_gfx1250_tdm import launch_gemm_a8w4_tdm_shared_fold

    n_tiles = (N + tile_n - 1) // tile_n
    if (
        _select_cluster_n(n_tiles, cluster_n) != 1
        or _select_cluster_m(cluster_m, 1, stage1_act) != 1
        or int(k_waves) != 1
        or stage2_scatter is not None
        or bias is not None
        or a_row_stride_bytes
        or a_scale_row_stride_bytes
        or m_align
    ):
        raise ValueError(
            "shared fold takes a plain routed launch: no cluster, k_waves, EP "
            "scatter, bias, padded A rows or m_align"
        )
    if stage1_act and not stage1_quant_out:
        raise ValueError("shared fold stage 1 needs the quantized output")
    if N % sh.tile_n or K % sh.tile_k or sh.cap % sh.tile_m:
        raise ValueError("shared fold: the dense tile must divide N, K and cap")
    if stage1_quant_out and sh.cap % (16 * sh.quant_wmma_rep):
        raise ValueError("shared fold: cap must be whole e8m0 output tiles")
    k_tiles = (K + tile_k - 1) // tile_k
    num_buffers = min(num_buffers, max(1, k_tiles))
    sh_buffers = min(int(sh.num_buffers), max(1, K // sh.tile_k))
    if stream is None:
        stream = current_stream_arg()
    stage = 1 if stage1_act else 2
    persistent_workers = int(
        env_once(
            f"AITER_FLYDSL_PERSISTENT_WORKERS{stage}",
            env_once("AITER_FLYDSL_PERSISTENT_WORKERS", persistent_workers),
        )
    )
    if tp_gather is not None:
        if not (stage1_act and a_is_fp4) or a_preshuffled or row_major_ascale:
            raise ValueError("tp_gather is the MXFP4 stage-1 GEMM on token-major rows")
        persistent_workers = 0
    out_dtype = fx.Uint8 if stage1_quant_out else (fx.Float16 if out_is_f16 else fx.BFloat16)
    gemm_spec = (K, tile_m, tile_n, tile_k, m_warp, n_warp, out_is_f16, num_buffers, a_is_fp4)
    route_spec = (n_experts, stage1_act)
    quant_spec = (stage1_quant_out, quant_wmma_rep)
    tdm_spec = (
        _select_bool_env("AITER_TDM_NEXT_STAGE_PREFETCH", next_stage_prefetch),
        _select_num_waves_per_tensor_tdm(waves_per_tensor_tdm),
        _select_bool_env("AITER_GROUPED_GEMM_AS_PROLOGUE", tdm_as_in_prologue),
        _select_tdm_b_th(tdm_b_th),
        int(row_major_ascale),
        int(lds_soa_load_interleave),
        persistent_workers,
        int(rolled_drain),
        int(a_preshuffled),
    )
    sh_spec = (
        int(sh.tile_m),
        int(sh.tile_n),
        int(sh.tile_k),
        int(sh.m_warp),
        int(sh.n_warp),
        sh_buffers,
        int(sh.quant_wmma_rep or 1),
        int(bool(sh.row_major_ascale)),
    )
    tp_spec, tp_ptrs = _tp_gather_args(tp_gather, m_warp * n_warp * 32)
    if tp_gather is not None and (tdm_spec[0] or tdm_spec[2]):
        raise ValueError("tp_gather: no next-stage prefetch or As prologue")
    _run_compiled(
        launch_gemm_a8w4_tdm_shared_fold,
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
        float(swiglu_limit),
        *quant_spec,
        ptr_arg(out if quant_scale is None else quant_scale),
        *tdm_spec,
        ptr_arg(sh.out, out_dtype),
        ptr_arg(sh.a),
        ptr_arg(sh.w),
        ptr_arg(sh.a_scale, fx.Int32),
        ptr_arg(sh.w_scale, fx.Int32),
        ptr_arg(sh.out if sh.quant_scale is None else sh.quant_scale),
        int(sh.rows),
        int(sh.cap),
        *sh_spec,
        *tp_spec,
        *tp_ptrs,
        specialization_key=(gemm_spec, route_spec, quant_spec, tdm_spec, sh_spec, tp_spec),
    )
    return out
