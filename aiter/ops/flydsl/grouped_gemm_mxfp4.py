# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Grouped MXFP4 GEMM launchers."""

from __future__ import annotations

import functools
import os

import torch

from .kernels.mega_moe_gfx1250.types import Stage2ScatterContext
from .kernels.tensor_shim import fast_jit, ptr_arg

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


def _grid_m_cap(max_routes, contiguous_m, tile_m):
    """m tiles to launch (a multiple of the swizzle's 16-tile group) when that trims the worst-case grid, else 0."""
    if max_routes is None:
        return 0
    all_tiles = (int(contiguous_m) + int(tile_m) - 1) // int(tile_m)
    cap = (int(max_routes) + 15) // 16 * 16
    return cap if cap < all_tiles else 0


_KTRACE = {}


def _ktrace_buffer(device, stage1):
    """AITER_MOE_KTRACE debug buffer per (device, stage): 65536 blocks x 8 i32; returns its address."""
    key = (str(device), int(stage1))
    if key not in _KTRACE:
        _KTRACE[key] = torch.zeros(65536 * 8, dtype=torch.int32, device=device)
    return int(_KTRACE[key].data_ptr())


@functools.cache
def _launch_gemm_a8w4_tdm():
    from .kernels.mxfp4_preshuffle_gfx1250_tdm import launch_gemm_a8w4_tdm

    return fast_jit(launch_gemm_a8w4_tdm)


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
    situ_beta=1.0,
    situ_linear_beta=1.0,
    row_major_ascale=0,
    a_row_stride_bytes=0,
    a_scale_row_stride_bytes=0,
    persistent_workers=0,
    rolled_drain=0,
    shared_w=None,
    shared_w_scales=None,
    shared_rows=0,
    shared_a=None,
    shared_c=None,
    a_row_map=None,
    gather_scale_prologue=None,
    max_routes=None,
):
    """Launch a contiguous-M grouped GEMM, optionally with persistent workers.

    ``a_row_map`` (gemm1): ``a`` is token-major [tokens, K bytes] and this int32
    (contiguous_m,) map gives each grouped row's token; the kernel gathers its
    A rows by TDM gather (``gather_a``). Tokens must stay below 0xFFFF.
    ``gather_scale_prologue`` (0..3, with ``a_row_map``): the gather's scale
    prologue (see ``_gather_scale_prologue``); None reads the environment.

    A positive persistent_workers bounds the grid independently of the routing
    buffer capacity. Workers traverse the live device-side tile range.

    ``shared_w`` / ``shared_w_scales`` (FHMoE): the last of ``n_experts`` is a
    shared expert with fp8 weights in the routed weight preshuffle and e8m0
    scales in the routed B-scale layout (see
    ``grouped_moe_gfx1250.fhmoe_shared_weights``). ``shared_rows``: its row
    count (the token count), which sizes the grid for its second N halves.
    ``shared_a`` (bf16 [rows, K]) makes the shared tiles read bf16 activations
    in the shared segment's row order; ``shared_c`` (bf16 [rows, N / 2]) takes
    their stage-1 activation (see the kernel's ``shared_a16``).
    """
    launch_gemm_a8w4_tdm = _launch_gemm_a8w4_tdm()

    if stream is None:
        stream = torch.cuda.current_stream()
    if stage1_act == 3:
        if float(situ_beta) <= 0.0:
            raise ValueError(f"situ_beta must be > 0, got {situ_beta!r}")
        if float(situ_linear_beta) <= 0.0:
            raise ValueError(f"situ_linear_beta must be > 0, got {situ_linear_beta!r}")
    k_tiles = (K + tile_k - 1) // tile_k
    num_buffers = min(num_buffers, max(1, k_tiles))
    has_bias = 1 if bias is not None else 0
    bias_ptr = ptr_arg(bias) if bias is not None else ptr_arg(a)
    quant_scale_tensor = out if quant_scale is None else quant_scale.view(torch.uint8)
    n_tiles = (N + tile_n - 1) // tile_n
    cluster_n = _select_cluster_n(n_tiles, cluster_n)
    cluster_m = _select_cluster_m(cluster_m, cluster_n, stage1_act)
    stage = 1 if stage1_act else 2
    persistent_workers = int(
        os.environ.get(
            f"AITER_FLYDSL_PERSISTENT_WORKERS{stage}",
            os.environ.get("AITER_FLYDSL_PERSISTENT_WORKERS", persistent_workers),
        )
    )
    if persistent_workers < 0:
        raise ValueError("persistent_workers must be nonnegative")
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
    if a_row_map is not None:
        if enable_ep_scatter or shared_w is not None:
            raise ValueError("a_row_map: no EP scatter or shared expert")
        if a.reshape(-1, a.shape[-1]).shape[0] >= 0xFFFF:
            raise ValueError("a_row_map: token rows must stay below 0xFFFF")
        ep_row_map_tensor = a_row_map
    launch_gemm_a8w4_tdm(
        out,
        ptr_arg(a),
        ptr_arg(w),
        a_scales.view(torch.int32),
        w_scales.view(torch.int32),
        contiguous_m,
        stream,
        N,
        K,
        tile_m,
        tile_n,
        tile_k,
        m_warp,
        n_warp,
        out_is_f16,
        num_buffers,
        a_is_fp4,
        ptr_arg(m_tile_map),
        n_experts,
        stage1_act,
        has_bias,
        bias_ptr,
        float(swiglu_limit),
        stage1_quant_out,
        quant_wmma_rep,
        quant_scale_tensor,
        cluster_n,
        cluster_m,
        _select_bool_env("AITER_TDM_NEXT_STAGE_PREFETCH", next_stage_prefetch),
        waves_per_tensor_tdm,
        _select_bool_env("AITER_GROUPED_GEMM_AS_PROLOGUE", tdm_as_in_prologue),
        _select_tdm_b_th(tdm_b_th),
        enable_ep_scatter=int(enable_ep_scatter),
        ep_arena_handle=(int(stage2_scatter.arena_handle) if enable_ep_scatter else 0),
        ep_combine_input_offset=(
            int(stage2_scatter.combine_input_offset) if enable_ep_scatter else 0
        ),
        ep_slot_stride_bytes=(
            int(stage2_scatter.slot_stride_bytes) if enable_ep_scatter else 0
        ),
        ep_destination_stride=int(ep_destination_stride),
        ep_world_size=int(stage2_scatter.world_size) if enable_ep_scatter else 0,
        ep_quant_bits=(
            int(stage2_scatter.combine_quant_bits) if enable_ep_scatter else 0
        ),
        arg_ep_row_map=ep_row_map_tensor,
        f32_situ_beta=float(situ_beta),
        f32_situ_linear_beta=float(situ_linear_beta),
        row_major_ascale=int(row_major_ascale),
        a_row_stride_bytes=int(a_row_stride_bytes),
        a_scale_row_stride_bytes=int(a_scale_row_stride_bytes),
        lds_soa_load_interleave=int(lds_soa_load_interleave),
        persistent_workers=persistent_workers,
        rolled_drain=rolled_drain,
        # Without a shared expert the kernel ignores these: pass the routed B.
        shared_b=int(shared_w is not None),
        arg_shared_b=ptr_arg(w if shared_w is None else shared_w),
        arg_shared_scale_b=(
            w_scales if shared_w_scales is None else shared_w_scales
        ).view(torch.int32),
        shared_mode=int(os.environ.get("AITER_FHMOE_SHARED_MODE", "2")),
        shared_rows=int(shared_rows),
        shared_a16=int(shared_a is not None),
        arg_shared_a=ptr_arg(a if shared_a is None else shared_a),
        arg_shared_c=ptr_arg(a if shared_c is None else shared_c),
        gather_a=int(a_row_map is not None),
        scale_prologue=(
            _gather_scale_prologue(gather_scale_prologue)
            if a_row_map is not None
            else 0
        ),
        # AITER_MOE_EXPERT_VEC=1 (default off): one-round-trip expert lookup instead of the scalar bisect (same expert)
        **({"expert_vec": 1} if os.environ.get("AITER_MOE_EXPERT_VEC", "0") == "1" else {}),
        # AITER_MOE_B_L2PF=D (default off): L2-prefetch the weight k tile D ahead of the TDM pipeline
        **({"b_l2pf": int(os.environ["AITER_MOE_B_L2PF"])} if int(os.environ.get("AITER_MOE_B_L2PF", "0") or 0) else {}),
        # AITER_MOE_MT_PAIR=1 (default off): consecutive m tiles of a 16-tile group on one XCD (task order only)
        **({"mt_pair": 1} if os.environ.get("AITER_MOE_MT_PAIR", "0") == "1" else {}),
        # AITER_MOE_GRID_TRIM (via max_routes from grouped_moe): grid covers the first ceil16(routes) m tiles only
        **(
            {"grid_m_cap": _grid_m_cap(max_routes, contiguous_m, tile_m)}
            if max_routes is not None and _grid_m_cap(max_routes, contiguous_m, tile_m)
            and not persistent_workers
            else {}
        ),
        # AITER_MOE_KTRACE=1 (debug): per-block timeline into a persistent buffer (_ktrace_buffer), stage-tagged
        **({"ktrace_addr": _ktrace_buffer(out.device, int(stage1_act))} if os.environ.get("AITER_MOE_KTRACE", "0") == "1" else {}),
    )
    return out


def _gather_scale_prologue(value=None) -> int:
    """AITER_TDM_GATHER_SCALE_PROLOGUE (gather_a): 1 A scales, 2 B scales, 3 both
    loaded once a tile instead of each stage. A ``value`` given (not None) wins
    over the environment."""
    if value is None:
        value = os.environ.get("AITER_TDM_GATHER_SCALE_PROLOGUE", "0")
    value = int(value)
    if value not in (0, 1, 2, 3):
        raise ValueError("the gather scale prologue must be 0..3")
    return value


def gather_a_supported(tile_m, m_warp, n_warp, scale_prologue=None) -> bool:
    """Whether the TDM GEMM can gather its A rows at this tile / wave grid
    (``scale_prologue``: as for ``_gather_scale_prologue``)."""
    from .kernels.mxfp4_preshuffle_gfx1250_tdm import _gather_owners_if

    sp = _gather_scale_prologue(scale_prologue)
    try:
        _gather_owners_if(
            True, int(m_warp) * int(n_warp), int(tile_m), bool(sp & 1), bool(sp & 2)
        )
    except ValueError:
        return False
    return True
