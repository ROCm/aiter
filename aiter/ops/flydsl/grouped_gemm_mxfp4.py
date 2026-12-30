# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Grouped MXFP4 GEMM launchers."""

from __future__ import annotations

import logging
import os

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime_device

from .kernels.mega_moe_gfx1250.types import Stage2ScatterContext
from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

_SUPPORTED_CLUSTER_M = (1, 2, 4)
_SUPPORTED_CLUSTER_N = (1, 2, 3, 4)
_EPS_SEALED = False
_EPS_PREWARMED: set = set()
_EPS_HITS: dict[int, int] = {}
_EPS_FALLBACKS: dict[str, int] = {}


def seal_eps_direct(sealed: bool = True) -> None:
    """Forbid late mid-serving JIT compilation on uncaptured ragged steps."""
    global _EPS_SEALED
    _EPS_SEALED = bool(sealed)


def eps_direct_stats() -> dict:
    return {
        "sealed": _EPS_SEALED,
        "hits_by_tile_m": dict(sorted(_EPS_HITS.items())),
        "hits_total": sum(_EPS_HITS.values()),
        "fallbacks_by_reason": dict(sorted(_EPS_FALLBACKS.items())),
        "fallbacks_total": sum(_EPS_FALLBACKS.values()),
    }


def reset_eps_direct_stats() -> None:
    _EPS_HITS.clear()
    _EPS_FALLBACKS.clear()


def _in_dep4_decode_scope(w, scatter, n_experts, ep_destination_stride) -> bool:
    # The compact scatter stride is max_tokens_per_rank * topk. A shape
    # match alone cannot distinguish prefill or draft from decode.
    if (
        os.getenv("AITER_DSV41_PROFILE") != "dep4"
        or os.getenv("AITER_DEP4_PHASE2", "1") != "1"
        or scatter.world_size != 4
        or (n_experts, ep_destination_stride)
        not in (
            (96, 6 * scatter.max_tokens_per_rank),
            (32, 3 * scatter.max_tokens_per_rank),
        )
        or not w.is_cuda
        or torch.version.hip is None
        or get_gfx_runtime_device(w.device.index) != "gfx1250"
    ):
        return False
    from . import dep4

    return dep4.active()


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


# Compact recv bounds count source tokens across four ranks, not live routed rows.
# For recv <= 16 keep the CSV's 256x256; for recv >= 17 W2 placement pins 512x128.
# (tile_m, recv upper bound, buffers, A-scale prologue, B hint, workers, MMA priority)
_EPS_PROFILES = (
    (16, 4, 4, 0, 0, 1024, 0),
    (16, 8, 3, 0, 0, 1024, 0),
    (16, 16, 2, 0, 0, 1024, 0),
    (16, 24, 4, 0, 1, 1024, 0),
    (16, 512, 2, 0, 1, 1024, 0),
    (32, 2048, 2, 1, 1, 1024, 0),
    (64, 2048, 2, 1, 1, 1024, 0),
)


def _eps_tdm(tdm, prologue, hint):
    # Both EPS geometries issue two B units across four waves. A row
    # preloaded from an As-prologue row may need fewer B owners.
    as_pro = _select_bool_env("AITER_GROUPED_GEMM_AS_PROLOGUE", prologue)
    nw = tdm[3] if as_pro else min(tdm[3], 2)
    return (*tdm[:3], nw, as_pro, _select_tdm_b_th(hint))


def _eps_spec(base, profile):
    """Build the exact launch key for both dispatch and non-launch preload."""
    gemm, route, quant, tdm, ep, layout, group, moe = base
    tm, upper, buffers, prologue, hint, workers, prio = profile
    tn, tk = (256, 256) if upper <= 16 else (512, 128)
    if os.getenv("AITER_TDM_NUM_BUFFERS2") or os.getenv("AITER_TDM_NUM_BUFFERS"):
        buffers = gemm[7]
    pw_env = int(os.getenv("AITER_MOE_LOC_PW", "0") or "0")
    if os.getenv("AITER_EPS_PW_OVERRIDE"):
        workers = int(os.environ["AITER_EPS_PW_OVERRIDE"])
    elif (pw_env and pw_env != 1024) or layout[4] != 1024:
        workers = layout[4]
    return (
        (gemm[0], tm, tn, tk, *gemm[4:7], buffers, gemm[8]),
        route,
        quant,
        _eps_tdm(tdm, prologue, hint),
        ep,
        (*layout[:4], workers, *layout[5:]),
        group,
        (tm, *moe[1:-1], _select_bool_env("AITER_FLYDSL_MMA_PRIO", prio)),
    )


def _eps_stock_spec(base, profile):
    """Build the CSV-default stock fallback key when a profile fails preload."""
    gemm, route, quant, tdm, ep, layout, group, moe = base
    tm, upper, *_ = profile
    if upper <= 16:
        tn, tk = 256, 256
        csv_buf = 4 if upper <= 4 else 3 if upper <= 8 else 2
        csv_pro, csv_bth = 0, 0
    else:
        tn, tk = 512, 128
        csv_buf = 2
        csv_pro, csv_bth = int(tm == 64), int(tm != 16 or upper > 128)
    if os.getenv("AITER_TDM_NUM_BUFFERS2") or os.getenv("AITER_TDM_NUM_BUFFERS"):
        csv_buf = gemm[7]
    return (
        (gemm[0], tm, tn, tk, *gemm[4:7], csv_buf, gemm[8]),
        route,
        quant,
        _eps_tdm(tdm, csv_pro, csv_bth),
        ep,
        layout,
        group,
        (tm, *moe[1:]),
    )


def _preload_arg(v, ptr_classes):
    """Replace live device pointers and streams with null stand-ins."""
    if isinstance(v, torch.Tensor):
        if v.device.type == "cpu":
            return v
        from torch._subclasses.fake_tensor import unset_fake_temporarily

        with unset_fake_temporarily():
            return torch.empty_strided(
                tuple(v.shape), tuple(v.stride()), dtype=v.dtype, device="cpu"
            )
    if ptr_classes and isinstance(v, ptr_classes):
        return type(v)(v.element_type, None, v.address_space, v.alignment)
    if hasattr(v, "_is_stream_param"):
        return type(v)(None)
    return v


def _preload_eps(exe, args, key):
    """Populate the same callable cache as _run_compiled without a GPU launch."""
    from .kernels import tensor_shim as shim

    try:
        from flydsl.compiler.jit_argument import PointerJitArg as real_ptr_cls
    except ImportError:
        real_ptr_cls = None
    ptr_classes = tuple(
        c for c in (real_ptr_cls, getattr(shim, "PointerJitArg", None)) if c is not None
    )
    placeholders = tuple(_preload_arg(v, ptr_classes) for v in args)
    context = shim.ir.Context.current
    try:
        cf = None
        if callable(getattr(exe, "preload", None)):
            cf = shim._preload_compiled(exe, *placeholders, specialization_key=key)
        if not callable(cf):
            cf = shim.flyc.compile(exe, *placeholders, compile_only=True)
    except Exception:
        while (
            shim.ir.Context.current is not None
            and shim.ir.Context.current is not context
        ):
            shim.ir.Context.current.__exit__(None, None, None)
        raise
    if not callable(cf):
        raise TypeError("EPS preload did not return a callable")
    artifact = getattr(cf, "_keepalive", None)
    if artifact is not None and hasattr(artifact, "_get_func_exe"):
        artifact._get_func_exe()
    if not hasattr(exe, "_cf_by_specialization"):
        exe._cf_by_specialization = {}
    exe._cf_by_specialization[key] = cf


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
    tp4_compact=False,
    c16_direct=False,
    c16_slot=None,
    eps_tile_src=None,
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
    # The compact layout is admitted with fixed, unclustered tuning. Empty
    # overrides mean unset here; do not relax the generic CSV parsers.
    if tp4_compact:
        if os.getenv("AITER_GROUPED_GEMM_MXFP4_EXT") == "0":
            raise ValueError("compact TP4 requires the grouped GEMM extension")
        cluster_n = 1
    else:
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
    cluster_m = (
        1 if tp4_compact else _select_cluster_m(cluster_m, cluster_n, stage == 1)
    )
    if m_align:
        # A tile skipped for starting in an expert's padding never reaches the
        # M-cluster barrier its peers wait in; cluster_m only buys B multicast.
        cluster_m = 1
    persistent_workers = (
        0 if tp4_compact else resolve_persistent_workers(stage, persistent_workers)
    )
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
    waves_per_tensor_tdm = (
        2 if tp4_compact else _select_num_waves_per_tensor_tdm(waves_per_tensor_tdm)
    )
    if b_placed:
        requested_waves = waves_per_tensor_tdm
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
    # C16 uses a private int32 map, not the generic expert/end map or
    # the persistent IOD scheduler. The bias slot is idle in both C16 stages.
    c16_placed = c16_slot is not None
    if c16_placed and not c16_direct:
        raise ValueError("C16 placement requires the direct route map")
    if (tp4_compact or c16_direct) and not (
        os.getenv("AITER_DSV41_PROFILE") == "tp4_c16"
        and w.is_cuda
        and torch.version.hip is not None
        and get_gfx_runtime_device(w.device.index) == "gfx1250"
        and all(t.device == w.device for t in (a, out, a_scales, w_scales, m_tile_map))
        and n_experts == 384
        and not (enable_ep_scatter or out_is_f16 or a_is_fp4)
        and (stage, N, K) in ((1, 1152, 5120), (2, 5120, 576))
    ):
        raise ValueError("invalid compact TP4 GEMM dispatch")
    if c16_direct:
        if not (
            n_experts == 384
            and tile_m == 16
            and 0 < contiguous_m <= 8192
            and cluster_m == cluster_n == k_waves == 1
            and not (
                m_align
                or persistent_workers
                or b_placed
                or enable_ep_scatter
                or has_bias
                or a_is_fp4
                or packed_expert_map
                or reuse_resident_b
            )
            and m_expert_tile_map is None
            and m_tile_map.dtype == torch.int32
            and m_tile_map.is_contiguous()
            and m_tile_map.device == w.device
            and m_tile_map.numel() == (3072 if c16_placed else 896)
            and (N, K, tile_n, tile_k)
            in ((1152, 5120, 128, 128), (5120, 576, 256, 128))
            and m_warp == 1
            and n_warp == waves_per_tensor_tdm == 2
        ):
            raise ValueError("invalid C16 direct GEMM geometry")
        if c16_placed:
            if not (
                c16_slot.shape == (1,)
                and c16_slot.dtype == torch.int32
                and c16_slot.device == w.device
                and c16_slot.is_contiguous()
            ):
                raise ValueError("invalid C16 stream phase slot")
            bias_ptr = ptr_arg(c16_slot, fx.Int32)
    route_spec = (int(n_experts), int(stage1_act), int(has_bias))
    quant_spec = (int(stage1_quant_out), int(quant_wmma_rep))
    if tp4_compact:
        tdm_spec = (1, 1, 0, 2, 0, 0)
    else:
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
    # S1F packs one descriptor per flag tile. Reuse the dormant GEMM2
    # quantization pointer only for a one-to-one physical tile mapping.
    eps_mode = 0
    decode = False
    if (
        enable_ep_scatter
        and shared is None
        and b_placed
        and loc_sched in (1, 2)
        and not stage2_scatter.combine_quant_bits
        and not (
            c16_direct or packed_expert_map or reuse_resident_b or post_gemm2_rmsnorm
        )
        and m_expert_tile_map is None
        and os.getenv("AITER_EPS_DIRECT") == "1"
        and stage == 2
        and (K, N) == (2304, 5120)
        and tile_m in (16, 32, 64)
        and not m_align
        and (cluster_m, cluster_n, k_waves) == (1, 1, 1)
        and persistent_workers in (512, 768, 1024, 1536, 2048)
        and not (stage1_act or stage1_quant_out)
        and quant_scale is None
        and stage2_scatter.compact_layout
        and stage2_scatter.compact_align_m == tile_m
        and isinstance(eps_tile_src, torch.Tensor)
        and eps_tile_src.dtype == torch.int32
        and eps_tile_src.is_contiguous()
        and eps_tile_src.device == m_tile_map.device == w.device
        and all(
            t.device == w.device
            for t in (a, out, a_scales, w_scales, ep_row_map_tensor)
        )
        and eps_tile_src.numel() * tile_m >= contiguous_m
        and _in_dep4_decode_scope(w, stage2_scatter, n_experts, ep_destination_stride)
    ):
        from .kernels.mega_moe_gfx1250.s1f_stage1 import s1f_flag_m

        if s1f_flag_m(stage2_scatter.compact_align_m) == tile_m:
            recv = int(getattr(stage2_scatter, "compact_recv_bound", 0) or 0)
            decode = (
                n_experts == 96
                and not (
                    out_is_f16
                    or a_preshuffled
                    or row_major_ascale
                    or has_bias
                    or expert_tile_m
                )
                and (m_warp, n_warp) == (1, 4)
                and b_placed in (1, 2)
                and loc_group in (2, 4)
                and (tile_n, tile_k) == ((256, 256) if recv <= 16 else (512, 128))
                and 0 < recv <= 2048
            )
            if decode or (
                loc_sched == 1 and persistent_workers == 1024 and n_experts != 32
            ):
                eps_mode = 8
                quant_scale_tensor = eps_tile_src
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
        0 if tp4_compact else _select_bool_env("AITER_FLYDSL_MMA_PRIO", mma_prio),
    )

    def _pack_base_args(spec, q_scale_t):
        gemm_s, route_s, quant_s, tdm_s, ep_s, layout_s, group, moe_s = spec
        return (
            ptr_arg(out, out_dtype),
            ptr_arg(a),
            ptr_arg(w),
            ptr_arg(a_scales, fx.Int32),
            ptr_arg(w_scales, fx.Int32),
            contiguous_m,
            stream,
            N,
            *gemm_s,
            ptr_arg(m_tile_map),
            *route_s,
            bias_ptr,
            float(swiglu_limit),
            *quant_s,
            ptr_arg(q_scale_t),
            *tdm_s,
            *ep_s,
            ptr_arg(ep_row_map_tensor, fx.Int32),
            float(situ_beta),
            float(situ_linear_beta),
            *layout_s,
            ptr_arg(phase_table(w) if b_placed == 2 else out, fx.Int32),
            group or 1,
            expert_tile_map_ptr,
            *moe_s,
        )

    base_spec_key = (
        gemm_spec,
        route_spec,
        quant_spec,
        tdm_spec,
        ep_spec,
        layout_spec,
        loc_group,
        moe_spec,
    )
    # Only stock has the shared-down ABI. EPS fallback must warm and look up
    # that exact signature, including the device used for meta warmup.
    shared_spec = shared.spec(2) if shared is not None else ()
    device = torch.cuda.current_device() if out.is_meta else out.device.index
    stock_suffix = (shared_spec, device)
    stock_key = (*base_spec_key, *stock_suffix)

    def _pack_stock_args(spec, q_scale_t):
        shared_args = (
            tuple(map(ptr_arg, shared.buffers(2))) if shared_spec else (bias_ptr,) * 5
        )
        return (
            *_pack_base_args(spec, q_scale_t),
            shared_spec,
            *shared_args,
            fx.Int32(shared.x.shape[0] if shared_spec else 0),
        )

    # K % 128 is also true of unrelated models. Only this explicit TP4
    # route owns the compact 576-wide tail; stock retains its original ABI.
    compact_tail = tp4_compact and stage == 2 and tile_k == 128
    if c16_direct or eps_mode or compact_tail:
        from .kernels.mxfp4_preshuffle_gfx1250_tdm_ext import (
            launch_gemm_a8w4_tdm as _launch_gemm_a8w4_tdm_ext,
        )
        from .kernels.mxfp4_preshuffle_gfx1250_tdm_ext import (
            launch_gemm_a8w4_tdm_ep as _launch_gemm_a8w4_tdm_ep_ext,
        )

        exe_ext = (
            _launch_gemm_a8w4_tdm_ep_ext()
            if enable_ep_scatter
            else _launch_gemm_a8w4_tdm_ext
        )
        ext_tail = (int(c16_direct), int(c16_placed), eps_mode)
        spec = base_spec_key
        # Bound AOT keys retain the device in memory but not its ordinal on disk.
        suffix = (w.device.index if enable_ep_scatter else w.device, *ext_tail)
        if eps_mode == 8:
            from .kernels.tensor_shim import _launcher_on

            exe_ext = _launcher_on(exe_ext, device)
            if decode:
                # The source row may already have reduced its owner count. Each
                # target profile applies its own fence constraint to the request.
                eps_tdm = (*tdm_spec[:3], int(requested_waves), *tdm_spec[4:])
                eps_base = (*base_spec_key[:3], eps_tdm, *base_spec_key[4:])
                for profile in _EPS_PROFILES:
                    if profile[0] == tile_m and recv <= profile[1]:
                        spec = _eps_spec(eps_base, profile)
                        break
            handles = getattr(exe_ext, "_cf_by_specialization", None)
            try:
                is_capturing = bool(torch.cuda.is_current_stream_capturing())
            except RuntimeError:
                is_capturing = False
            if not is_capturing:
                from .kernels.tensor_shim import torch_stream

                try:
                    with torch.cuda.stream(torch_stream(stream)):
                        is_capturing = bool(torch.cuda.is_current_stream_capturing())
                except RuntimeError:
                    is_capturing = False
            frozen = _EPS_SEALED or is_capturing
            if not frozen:
                from . import dep4

                frozen = not dep4.preparing()
            if decode and not frozen:
                if handles is None:
                    handles = {}
                    exe_ext._cf_by_specialization = handles
                for profile in _EPS_PROFILES:
                    cand = _eps_spec(eps_base, profile)
                    key = (*cand, *suffix)
                    if cand != spec and handles.get(key) is None:
                        args = _pack_base_args(cand, quant_scale_tensor)
                        try:
                            _preload_eps(exe_ext, (*args, *ext_tail), key)
                        except Exception:
                            logging.getLogger("aiter").debug(
                                "EPS preload failed for %s", profile, exc_info=True
                            )
                            err_key = (
                                f"preload_err_tm{int(profile[0])}_u{int(profile[1])}"
                            )
                            _EPS_FALLBACKS[err_key] = _EPS_FALLBACKS.get(err_key, 0) + 1
                            stock_cand = _eps_stock_spec(eps_base, profile)
                            stock_exe = _launcher_on(launch_gemm_a8w4_tdm_ep(), device)
                            cand_key = (*stock_cand, *stock_suffix)
                            if callable(stock_exe) and (
                                getattr(stock_exe, "_cf_by_specialization", {}).get(
                                    cand_key
                                )
                                is None
                            ):
                                try:
                                    _preload_eps(
                                        stock_exe,
                                        _pack_stock_args(stock_cand, out),
                                        cand_key,
                                    )
                                except Exception:
                                    logging.getLogger("aiter").debug(
                                        "Stock preload failed for %s",
                                        profile,
                                        exc_info=True,
                                    )
            # A missing table is a cold miss too, including wider DEP4 buckets.
            missing = handles is None or handles.get((*spec, *suffix)) is None
            if missing and frozen:
                state = (
                    "sealed"
                    if _EPS_SEALED
                    else ("capture" if is_capturing else "unprepared")
                )
                reason = f"{state}_miss_tm{int(tile_m)}"
                _EPS_FALLBACKS[reason] = _EPS_FALLBACKS.get(reason, 0) + 1
                stock = (
                    launch_gemm_a8w4_tdm_ep()
                    if enable_ep_scatter
                    else launch_gemm_a8w4_tdm
                )
                if callable(stock):
                    stock = _launcher_on(stock, device)
                    stock_handles = getattr(stock, "_cf_by_specialization", None)
                    if stock_handles is None or stock_handles.get(stock_key) is None:
                        cold_key = f"{state}_stock_cold_tm{int(tile_m)}"
                        _EPS_FALLBACKS[cold_key] = _EPS_FALLBACKS.get(cold_key, 0) + 1
                        if is_capturing:
                            raise RuntimeError(
                                f"EPS capture miss with cold stock handle for tile_m={int(tile_m)}"
                            )
                _run_compiled(
                    stock,
                    *_pack_stock_args(base_spec_key, out),
                    specialization_key=stock_key,
                )
                return out
            if not decode and not frozen and handles is not None:
                pw_group = (
                    w.device.index,
                    ep_spec,
                    route_spec,
                    quant_spec,
                    tdm_spec,
                    layout_spec,
                    loc_group,
                )
                if pw_group not in _EPS_PREWARMED:
                    _EPS_PREWARMED.add(pw_group)
                    for tm_cand in (16, 32, 64):
                        if tm_cand == int(tile_m):
                            continue
                        cand = (
                            (gemm_spec[0], tm_cand, *gemm_spec[2:]),
                            route_spec,
                            quant_spec,
                            tdm_spec,
                            ep_spec,
                            layout_spec,
                            loc_group,
                            (tm_cand, *moe_spec[1:]),
                        )
                        key = (*cand, *suffix)
                        if handles.get(key) is None:
                            try:
                                _preload_eps(
                                    exe_ext,
                                    (
                                        *_pack_base_args(cand, quant_scale_tensor),
                                        *ext_tail,
                                    ),
                                    key,
                                )
                            except Exception:
                                logging.getLogger("aiter").debug(
                                    "EPS preload failed for tile_m=%d",
                                    tm_cand,
                                    exc_info=True,
                                )
        _run_compiled(
            exe_ext,
            *_pack_base_args(spec, quant_scale_tensor),
            *ext_tail,
            specialization_key=(*spec, *suffix),
        )
        if eps_mode == 8:
            _EPS_HITS[int(tile_m)] = _EPS_HITS.get(int(tile_m), 0) + 1
    else:
        _run_compiled(
            launch_gemm_a8w4_tdm_ep() if enable_ep_scatter else launch_gemm_a8w4_tdm,
            *_pack_stock_args(base_spec_key, quant_scale_tensor),
            specialization_key=stock_key,
        )
    return out
