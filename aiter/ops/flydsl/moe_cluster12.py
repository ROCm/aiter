# SPDX-License-Identifier: MIT
"""Hardware cluster=(8,1,1) in-place fused grouped MoE stage 1 + stage 2 on gfx1250.

Opt-in: AITER_MOE_CLUSTER12=1 (default off). 100% bitwise with the two-launch path,
zero global L2 atomics, zero counter buffer (CUDA-graph-capture-safe on first call).
"""
from __future__ import annotations

import functools
import os

import torch

from .grouped_gemm_mxfp4 import (
    _select_bool_env,
    _select_cluster_m,
    _select_cluster_n,
    _select_tdm_b_th,
)
from .kernels.tensor_shim import fast_jit, ptr_arg


def cluster12_enabled() -> bool:
    return os.environ.get("AITER_MOE_CLUSTER12", "0") == "1"


def cluster12_max_tokens() -> int:
    return int(os.environ.get("AITER_MOE_CLUSTER12_MAX_TOKENS", "16"))


@functools.cache
def _launcher():
    from .kernels.moe_cluster12_gfx1250_tdm import launch_moe_cluster12_a8w4_tdm

    return fast_jit(launch_moe_cluster12_a8w4_tdm)


@functools.cache
def _launcher_v1c():
    from .kernels.moe_cluster12_v2_tdm import launch_moe_cluster12_v2_a8w4_tdm

    return fast_jit(launch_moe_cluster12_v2_a8w4_tdm)


def cluster12_config(
    *,
    token_num: int,
    N1: int,
    K1: int,
    N2: int,
    K2: int,
    tile_m: int,
    tile_m2: int,
    m_warp: int,
    m_warp2: int,
    wmma_rep2: int,
    cluster_m: int,
    cluster_n: int,
    cluster_m2: int,
    cluster_n2: int,
    persistent_workers: int,
    persistent_workers2: int,
    a_row_map,
    row_major_ascale: int,
    tdm_as_in_prologue: int,
    a_is_fp4: int,
    disallowed: bool,
) -> dict | None:
    if not cluster12_enabled() or disallowed:
        return None
    if int(token_num) <= 0 or int(token_num) > cluster12_max_tokens():
        return None
    if int(a_is_fp4) != 0:
        return None
    if int(tile_m) != 16 or int(tile_m2) != 16 or int(m_warp) != 1 or int(m_warp2) != 1:
        return None
    if int(tile_m2) // int(m_warp2) // 16 != int(wmma_rep2):
        return None
    if a_row_map is not None or int(row_major_ascale) != 0 or int(tdm_as_in_prologue) != 0:
        return None
    if int(N1) != 1024 or int(K1) != 2048 or int(N2) != 2048 or int(K2) != 512:
        return None
    for stage, pw in ((1, persistent_workers), (2, persistent_workers2)):
        v = int(
            os.environ.get(
                f"AITER_FLYDSL_PERSISTENT_WORKERS{stage}",
                os.environ.get("AITER_FLYDSL_PERSISTENT_WORKERS", pw),
            )
        )
        if v:
            return None
    # Reject explicit cluster overrides from env/CSV if non-1
    if _select_cluster_n(8, cluster_n) != 1 or _select_cluster_n(8, cluster_n2) != 1:
        return None
    if _select_cluster_m(cluster_m, 1, 1) != 1 or _select_cluster_m(cluster_m2, 1, 0) != 1:
        return None

    # Empirically optimal 100% bitwise tiles on MI455X (gfx1250):
    #   V1C-drain (M 1..4) : tk1=512, nb1=3, mode=2 (-54.5..-77.4 us/step vs unfused)
    #   V1C-epi   (M 5..8) : tk1=512, nb1=3, mode=1 (-77.3 us/step vs unfused)
    #   V1C-epi   (M 9..16): tk1=256, nb1=3, mode=1 (-146.3 us/step vs unfused)
    if int(token_num) <= 8:
        tk1 = int(os.environ.get("AITER_MOE_CLUSTER12_TK1", "512"))
        nb1 = int(os.environ.get("AITER_MOE_CLUSTER12_NB1", "3"))
    else:
        tk1 = int(os.environ.get("AITER_MOE_CLUSTER12_TK1_M16", "256"))
        nb1 = int(os.environ.get("AITER_MOE_CLUSTER12_NB1_M16", "3"))
    use_v1c = os.environ.get("AITER_MOE_CLUSTER12_V1C", "1") == "1"
    v1c_mode = (2 if int(token_num) <= 4 else 1) if use_v1c else 0

    return dict(
        cluster_n=8,
        tile_m=16,
        tile_n=128,
        tile_k=tk1,
        m_warp=1,
        n_warp=2,
        num_buffers=nb1,
        tile_n2=256,
        tile_k2=256,
        m_warp2=1,
        n_warp2=2,
        num_buffers2=2,
        wpt1=int(os.environ.get("AITER_MOE_CLUSTER12_WPT1", "2")),
        wpt2=int(os.environ.get("AITER_MOE_CLUSTER12_WPT2", "2")),
        sa_mcast=int(os.environ.get("AITER_MOE_CLUSTER12_SA_MCAST", "1")),
        use_fence=int(os.environ.get("AITER_MOE_CLUSTER12_FENCE", "0")),
        prefetch_w2=int(os.environ.get("AITER_MOE_CLUSTER12_PW_M1", "1")) if int(token_num) == 1 else 0,
        v1c_mode=v1c_mode,
    )


def flydsl_moe_cluster12_a8w4(
    out2,
    a1,
    w1,
    a1_scale,
    w1_scale,
    a2,
    a2_scale,
    w2,
    w2_scale,
    m_tile_map,
    *,
    n_experts,
    contiguous_m,
    N1,
    K1,
    N2,
    K2,
    cluster_n,
    tile_m,
    tile_n,
    tile_k,
    m_warp,
    n_warp,
    num_buffers,
    tile_n2,
    tile_k2,
    m_warp2,
    n_warp2,
    num_buffers2,
    wpt1,
    wpt2,
    sa_mcast=1,
    use_fence=0,
    prefetch_w2=0,
    v1c_mode=0,
    out_is_f16=0,
    a_is_fp4=0,
    stage1_act=1,
    swiglu_limit=7.0,
    quant_wmma_rep=1,
    next_stage_prefetch=0,
    tdm_b_th=0,
    lds_soa_load_interleave=0,
    rolled_drain=0,
    situ_beta=1.0,
    situ_linear_beta=1.0,
    max_routes=None,
    stream=None,
):
    from .kernels.moe_fused12_gfx1250_tdm import FUSED12_EXPERT_VEC

    if stream is None:
        stream = torch.cuda.current_stream()
    k_tiles1 = (K1 + tile_k - 1) // tile_k
    k_tiles2 = (K2 + tile_k2 - 1) // tile_k2
    num_buffers = min(num_buffers, max(1, k_tiles1))
    num_buffers2 = min(num_buffers2, max(1, k_tiles2))
    sched_m = int(contiguous_m)
    if max_routes is not None and int(max_routes) > 0:
        cap = int(max_routes) * int(tile_m)
        if cap < sched_m:
            sched_m = cap

    if int(v1c_mode) in (1, 2):
        _launcher_v1c()(
            out2,
            ptr_arg(a1),
            ptr_arg(w1),
            a1_scale.view(torch.int32),
            w1_scale.view(torch.int32),
            a2.view(torch.uint8),
            a2_scale.view(torch.uint8),
            a2_scale.reshape(-1).view(torch.int32),
            ptr_arg(w2),
            w2_scale.view(torch.int32),
            ptr_arg(m_tile_map),
            int(contiguous_m),
            int(sched_m),
            stream,
            int(N1),
            int(N2),
            int(K1),
            int(K2),
            int(cluster_n),
            int(tile_m),
            int(tile_n),
            int(tile_k),
            int(num_buffers),
            int(tile_n2),
            int(out_is_f16),
            int(a_is_fp4),
            int(n_experts),
            int(stage1_act),
            float(swiglu_limit),
            int(quant_wmma_rep),
            int(wpt1),
            int(wpt2),
            f32_situ_beta=float(situ_beta),
            f32_situ_linear_beta=float(situ_linear_beta),
            mode=int(v1c_mode),
            w2_delay_bar=0,
            sa_mcast=int(sa_mcast),
            ev=int(FUSED12_EXPERT_VEC),
        )
        return out2

    _launcher()(
        out2,
        ptr_arg(a1),
        ptr_arg(w1),
        a1_scale.view(torch.int32),
        w1_scale.view(torch.int32),
        a2.view(torch.uint8),
        a2_scale.view(torch.uint8),
        a2_scale.reshape(-1).view(torch.int32),
        ptr_arg(w2),
        w2_scale.view(torch.int32),
        ptr_arg(m_tile_map),
        int(contiguous_m),
        int(sched_m),
        stream,
        int(N1),
        int(N2),
        int(K1),
        int(K2),
        int(cluster_n),
        int(tile_m),
        int(tile_n),
        int(tile_k),
        int(m_warp),
        int(n_warp),
        int(num_buffers),
        int(tile_n2),
        int(tile_k2),
        int(m_warp2),
        int(n_warp2),
        int(num_buffers2),
        int(out_is_f16),
        int(a_is_fp4),
        int(n_experts),
        int(stage1_act),
        float(swiglu_limit),
        int(quant_wmma_rep),
        int(wpt1),
        int(wpt2),
        next_stage_prefetch=_select_bool_env("AITER_TDM_NEXT_STAGE_PREFETCH", next_stage_prefetch),
        tdm_b_th=_select_tdm_b_th(tdm_b_th),
        lds_soa_load_interleave=int(lds_soa_load_interleave),
        rolled_drain=int(rolled_drain),
        f32_situ_beta=float(situ_beta),
        f32_situ_linear_beta=float(situ_linear_beta),
        sa_mcast=int(sa_mcast),
        use_fence=int(use_fence),
        prefetch_w2=int(prefetch_w2),
        ev=int(FUSED12_EXPERT_VEC),
    )
    return out2
