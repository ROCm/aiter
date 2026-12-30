# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FP8xFP8 preshuffle GEMM kernels for gfx1250."""

import dataclasses
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import numpy as np
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import cluster
from flydsl.expr.typing import Constexpr, T
from flydsl.expr.typing import Vector as Vec
from flydsl.runtime.device import get_rocm_arch

from aiter.jit.utils.lds_capacity import get_lds_capacity_bytes
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import (
    DS_WAIT_LIMIT,
    INST_PREFETCH,
    NextTilePrefetch,
    fclamp_f32,
    flush_lds_store,
    fmin_f32,
    gemm_a8w8_k_pipe_valid,
    gemm_a8w8_use_quadrant,
    get_flush_lds_size,
    lds_load_b128_raw,
    make_lds_copy_ops,
    pipeline_fence,
    pipeline_fence_signal,
    pipeline_fence_wait,
    prefetch_kernel_code,
    workgroup_barrier,
)
from aiter.ops.flydsl.kernels.gfx1250_cluster import compute_mcast_masks
from aiter.ops.flydsl.kernels.kernels_common import format_kernel_name
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)
from aiter.ops.flydsl.kernels.tensor_shim import _to_raw as _raw_f32

# Largest TDM pad interval the gfx1250 descriptor can encode for 1-byte
# elements: log2(interval/4) - 1 must fit 3 bits, so interval <= 1024 B.
_TDM_MAX_PAD_INTERVAL_BYTES = 1024
# Callers that do not fuse the output quant omit arg_scale_out. A None default
# is not a JitArgument, so AOT cannot derive a cache signature for those
# kernels. This null pointer is only a signature placeholder; the bf16 path
# launches with arg_c and never loads it.
_NULL_SCALE_PTR = flyc.from_c_void_p(fx.Uint8, 0)


@dataclasses.dataclass(frozen=True)
class BarrierWmmaInfo:
    """Half-open WMMA range and TDM wait count for one split barrier."""

    start: int
    stop: int
    outstanding: int


def _validate_act_limit(act_limit) -> tuple[np.float32, bool]:
    with np.errstate(over="ignore"):
        limit_f32 = np.float32(act_limit)
    if not (np.isfinite(limit_f32) and limit_f32 >= 0):
        raise ValueError(
            "[FlyDSL gfx1250] act_limit must be finite and >= 0 as f32 "
            f"(0 = no clamp), got {act_limit!r}"
        )
    return limit_f32, bool(limit_f32 > 0)


def build_gemm_a8w8_task(
    *,
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    out_is_f16: Constexpr[int],
    num_buffers: Constexpr[int],
    cluster_m: Constexpr[int],
    cluster_n: Constexpr[int],
    is_mxscale: Constexpr[bool],
    block_size: Constexpr[int],
    split_k: Constexpr[int] = 1,
    batched: Constexpr[bool] = False,
    preload_ks: Constexpr[int] = 0,
    a_preshuffle: Constexpr[bool] = False,
    a_scale_preshuffled: Constexpr[bool] = False,
    b_scale_32x32: Constexpr[bool] = False,
    k_tail: Constexpr[bool] = False,
    fuse_quant_out: Constexpr[bool] = False,
    k_pipe: Constexpr[int] = 0,
    b_nt: Constexpr[bool] = False,
    inline_task=False,
    lds_base=None,
    gate_up: Constexpr[bool] = False,
    swiglu_limit: Constexpr[float] = 0.0,
    swiglu_oai: Constexpr[bool] = False,
    c_cache_modifier: Constexpr[int] = 0,
    fuse_act_mul: Constexpr[bool] = False,
    act_limit: Constexpr[float] = 0.0,
    next_tile_prefetch: Constexpr[int] = None,
    wmma_in_barrier: Constexpr[int] = 0,
    n_major: Constexpr[bool] = False,
):
    """Build the existing FP8 GEMM as a kernel or an inlinable tile task.

    With ``inline_task``, the caller supplies M/N tile indices and the
    batch/split-K index, and may lend its LDS arena through ``lds_base[0]``.
    All workgroup threads must call the task. It retires output stores and
    ends in a workgroup barrier before the caller can reuse that arena.

    ``c_cache_modifier``: the output (and fused e8m0) stores' cache policy, so
    a task inlined in a persistent kernel can hand its tile to CTAs on other
    XCCs (e.g. SCOPE_DEV) without a kernel boundary.

    Returns (task, block_threads, kernel_name, layout), where layout contains
    the required LDS ``arena`` size. Arithmetic and tensor layouts are shared
    with the standalone launcher, including the split-K partial outputs.
    """
    if lds_base is not None and not inline_task:
        raise ValueError("An external LDS arena requires inline_task=True")
    # Group-32 MXFP8 output: arg_c holds e4m3 values and arg_scale_out
    # holds one row-major e8m0 scale per 32 output columns. Gate/up pairs
    # produce a single activated value, halving both output widths.
    if fuse_quant_out and not (is_mxscale and block_size == 32 and split_k == 1):
        raise ValueError("[FlyDSL gfx1250] fuse_quant_out needs mxfp8_32, split_k==1")
    if gate_up and (not fuse_quant_out or batched or tile_n % 64):
        raise ValueError("gate_up needs non-batched MXFP8 output and tile_n % 64 == 0")
    if swiglu_oai and not (gate_up and swiglu_limit > 0):
        raise ValueError("swiglu_oai needs gate_up and a positive swiglu_limit")
    # fuse_act_mul: B is a gate_up weight [2*I, K] laid out [gate; up]. Each
    # CTA's tile_n B rows are gathered as tile_n/64 blocks of [32 gate rows,
    # the 32 matching up rows] (one nested TDM view, no weight reorder).
    _act_limit_f32, act_clamp = (
        _validate_act_limit(act_limit) if fuse_act_mul else (np.float32(0.0), False)
    )
    if fuse_act_mul and not (
        fuse_quant_out and b_scale_32x32 and not k_tail and tile_n % 64 == 0
    ):
        raise ValueError(
            "[FlyDSL gfx1250] fuse_act_mul needs fuse_quant_out, a 32x32 B scale, "
            "no K tail and 64-column multiples per tile"
        )
    mx32 = is_mxscale and block_size == 32
    mx128 = is_mxscale and block_size == 128
    if a_scale_preshuffled and not mx32:
        raise ValueError("a_scale_preshuffled is supported only for mxfp8_32")
    # b_scale_32x32: B scale is the raw row-major [N/32, K/32] 32x32 block
    # scale (one e8m0 per 32x32 weight block) instead of the n32k4-shuffled
    # [N, K/32] 1x32 one. A 32x32 block is a 1x32 scale repeated over its 32
    # rows, so every lane of a 32-column group reads the same word.
    if b_scale_32x32 and not mx32:
        raise ValueError("b_scale_32x32 is supported only for mxfp8_32")
    preload = preload_ks > 0
    # k_tail: K is a multiple of 32 but not of tile_k. The k-tile count rounds
    # up and the last tile's K-advancing TDM loads clamp their inner extent to
    # the valid K, so the hardware zero-fills the rest and those products add
    # nothing. Only the row-major layouts are covered: a shuffled A or n32k4
    # scale does not keep its leading K bytes contiguous.
    if k_tail and not (
        mx32
        and b_scale_32x32
        and not a_preshuffle
        and not a_scale_preshuffled
        and split_k == 1
        and not preload
    ):
        raise ValueError(
            "[FlyDSL gfx1250] k_tail needs mxfp8_32 with a 32x32 B scale, a "
            "row-major A and A scale, split_k 1 and no scale preload"
        )
    # A-preshuffle: A is shuffle_mxfp8fp4_a-tiled, [M, K] -> [M/2, K/128, 2, 128]
    A_PAIR = 2 if a_preshuffle else 1
    if a_preshuffle and batched:
        raise ValueError(
            "[FlyDSL gfx1250] a_preshuffle is 2-D only: the batched A layout is "
            "[M, B, K], which shuffle_mxfp8fp4_a does not describe"
        )
    if a_preshuffle and tile_m % 2 != 0:
        raise ValueError(
            f"[FlyDSL gfx1250] a_preshuffle needs an even tile_m, got {tile_m}"
        )
    if batched and not (is_mxscale and split_k == 1):
        raise ValueError(
            "[FlyDSL gfx1250] the batched path needs mxscale and split_k==1, got "
            f"is_mxscale={is_mxscale}, block_size={block_size}, split_k={split_k}"
        )
    if batched and mx32 and a_scale_preshuffled:
        raise ValueError(
            "[FlyDSL gfx1250] the batched mxfp8_32 path reads a row-major "
            "[M, B, K/32] A scale; a_scale_preshuffled is 2-D only"
        )
    if preload and not (
        batched
        and mx128
        and cluster_m == 1
        and cluster_n == 1
        and preload_ks % (tile_k // 128) == 0
    ):
        raise ValueError(
            f"[FlyDSL gfx1250] preload_ks={preload_ks} needs batched mx128, no cluster "
            f"and a multiple of tile_k/128={tile_k // 128}; got batched={batched}, "
            f"cluster={cluster_m}x{cluster_n}"
        )
    use_cluster = cluster_m > 1 or cluster_n > 1
    if n_major and (inline_task or use_cluster):
        raise ValueError("n_major needs a standalone grid without multicast")
    WMMA_M = WMMA_N = 16
    WMMA_K = 128
    WAVE = 32
    K_WS = tile_k // WMMA_K
    warp_tile_m = tile_m // m_warp
    warp_tile_n = tile_n // n_warp
    wmma_m_rep = warp_tile_m // WMMA_M
    wmma_n_rep = warp_tile_n // WMMA_N
    sa_opsel = mx32 and not a_scale_preshuffled and wmma_m_rep % 2 == 0
    sb_opsel = False  # B-scale is always n32k4 shuffled on gfx1250.
    sa_loads = wmma_m_rep // 2 if sa_opsel else wmma_m_rep
    n_acc = wmma_m_rep * wmma_n_rep
    max_wmma = min(n_acc, 8)
    if not isinstance(wmma_in_barrier, int) or not 0 <= wmma_in_barrier <= max_wmma:
        raise ValueError(f"wmma_in_barrier must be an integer in [0, {max_wmma}]")
    use_quadrant = gemm_a8w8_use_quadrant(wmma_m_rep, wmma_n_rep)
    # An omitted mode keeps the original row-prefetch heuristic. A split
    # barrier changes only the placement of WMMAs at the tile boundary.
    explicit_prefetch = next_tile_prefetch is not None
    if next_tile_prefetch is None:
        use_partial_prefetch = (
            not use_quadrant
            and not k_pipe
            and K_WS % 2 == 0
            and n_acc <= 20
            and (
                (wmma_m_rep >= 2 and n_acc >= 6)
                if mx32
                else (mx128 or n_acc >= 2 or K_WS > 2)
            )
        )
        next_tile_prefetch = (
            NextTilePrefetch.PARTIAL
            if use_partial_prefetch
            else NextTilePrefetch.DISABLED
        )
    else:
        next_tile_prefetch = NextTilePrefetch(next_tile_prefetch)
    if k_pipe and next_tile_prefetch != NextTilePrefetch.DISABLED:
        raise ValueError("k_pipe already schedules the K substeps")
    if num_buffers < 2 and (next_tile_prefetch or wmma_in_barrier):
        raise ValueError("Overlapping K tiles needs at least two LDS buffers")
    if use_cluster and next_tile_prefetch == NextTilePrefetch.NEXT_K_STEP:
        # A full ring reuses a multicast slot after a workgroup-only fence.
        raise ValueError("Immediate LDS reuse needs a non-clustered grid")

    # Adjacent 16-column WMMAs share a 32x32 scale. Count its LDS read once.
    shared_sb = (
        next_tile_prefetch == NextTilePrefetch.NEXT_K_STEP
        and b_scale_32x32
        and wmma_n_rep % 2 == 0
    )
    sb_loads = wmma_n_rep // 2 if sb_opsel or shared_sb else wmma_n_rep
    num_waves = m_warp * n_warp
    block = num_waves * WAVE

    LDS_PAD_A = 16
    A_LDS_ROWS = tile_m // A_PAIR
    A_TDM_ROW = A_PAIR * tile_k
    A_PAD_SPLIT = max(1, -(-A_TDM_ROW // _TDM_MAX_PAD_INTERVAL_BYTES))
    A_PAD_INTERVAL = A_TDM_ROW // A_PAD_SPLIT
    A_LDS_ROW = A_TDM_ROW + A_PAD_SPLIT * LDS_PAD_A
    B_LDS_ROW = tile_k * 16
    STAGE_A = ((A_LDS_ROWS * A_LDS_ROW + 15) // 16) * 16
    STAGE_B = (((tile_n // 16) * B_LDS_ROW + 15) // 16) * 16
    ALIGNED_N = tile_n % 128 == 0 or 128 % tile_n == 0
    _period = math.lcm(tile_n, 128)
    N_BLOCKS = (
        max(1, tile_n // 128)
        if ALIGNED_N
        else max(
            (bn + tile_n - 1) // 128 - bn // 128 + 1 for bn in range(0, _period, tile_n)
        )
    )
    SC_WORDS = tile_k // 4  # shuffled 32x4 scale words per 32-row K tile
    sa_m_major = batched  # batched A-scale is [M, B, K//128]
    SA_SHAPE = (
        (
            (max(1, tile_m // 32), tile_k)
            if a_scale_preshuffled
            else (tile_m, tile_k // 32)
        )
        if mx32
        else ((tile_m, K_WS) if sa_m_major else (K_WS, tile_m))
    )
    SB_SHAPE = (
        ((tile_n // 32, tile_k // 32) if b_scale_32x32 else (tile_n // 32, tile_k))
        if mx32
        # A one-element TDM tile has no contiguous run to describe, so a lone N
        # block at tile_k == 128 also loads the row past it, which nothing reads.
        else (max(N_BLOCKS, 2 // K_WS), K_WS)
    )
    SB_TDM_TILE = (
        ((2, SB_SHAPE[1]) if tile_n == 64 else ((2, tile_n // 64), SB_SHAPE[1]))
        if fuse_act_mul
        else SB_SHAPE
    )
    SB_BOX_STRIDE = (
        ((SB_SHAPE[1], 1) if tile_n == 64 else ((SB_SHAPE[1], 2 * SB_SHAPE[1]), 1))
        if fuse_act_mul
        else (SB_SHAPE[1], 1)
    )
    STAGE_SA = ((SA_SHAPE[0] * SA_SHAPE[1] + 15) // 16) * 16
    STAGE_SB = ((SB_SHAPE[0] * SB_SHAPE[1] + 15) // 16) * 16
    SA_OFF = STAGE_A + STAGE_B
    SB_OFF = SA_OFF + STAGE_SA
    AB_PITCH = ((STAGE_A + STAGE_B + 1023) // 1024) * 1024
    SCALE_PITCH = ((SB_OFF + STAGE_SB + 1023) // 1024) * 1024
    PITCH = AB_PITCH if preload else (SCALE_PITCH if is_mxscale else AB_PITCH)
    PANEL_A = ((tile_m * preload_ks + 15) // 16) * 16 if preload else 0
    PANEL_B = ((N_BLOCKS * preload_ks + 15) // 16) * 16 if preload else 0
    PANEL_OFF = num_buffers * PITCH
    SA_LDS_OFF, SB_LDS_OFF = (0, PANEL_A) if preload else (SA_OFF, SB_OFF)
    SA_LDS_ROW = SB_LDS_ROW = preload_ks if preload else K_WS
    SA_TDM_SHAPE = (tile_m, preload_ks) if preload else SA_SHAPE
    SB_TDM_SHAPE = (N_BLOCKS, preload_ks) if preload else SB_SHAPE
    out_cls = fx.Float32 if split_k > 1 else (fx.Float16 if out_is_f16 else fx.BFloat16)
    c_bytes = 4 if split_k > 1 else 2
    C_PAD = 8 if tile_n >= 128 else 0
    C_LDS_ROW = tile_n + C_PAD
    C_STORE_B = (tile_m * C_LDS_ROW * c_bytes + 127) // 128 * 128
    # The batched fast path pairs 16-column WMMA tiles. Gate/up needs
    # activation before quantization, and only the LDS path honors a custom
    # cache policy for both the values and their scales.
    acc_quant = (
        fuse_quant_out and batched and not c_cache_modifier and wmma_n_rep % 2 == 0
    )
    acc_act_mul = fuse_act_mul and not c_cache_modifier and wmma_n_rep % 4 == 0
    # After the input fence, stage C at the tail and reuse the head for flush.
    # The fused quant from the accumulators (and the accumulator SwiGLU one)
    # also hands its staged e4m3 and e8m0 bytes to a TDM store, so it uses the
    # same tail slot; the LDS-staged fused quant (and LDS-staged SwiGLU for
    # small warp tiles like tile_n=64 or n_warp=4) reads C back with DS loads
    # and keeps it at the head.
    tdm_c_out = not fuse_quant_out or (acc_act_mul if fuse_act_mul else acc_quant)
    FLUSH_BYTES = get_flush_lds_size(num_waves) if tdm_c_out else 0
    ARENA_B = (
        (max(PANEL_OFF + PANEL_A + PANEL_B, FLUSH_BYTES + C_STORE_B) + 127) // 128 * 128
    )
    C_OFF = ARENA_B - C_STORE_B if tdm_c_out else 0
    assert C_OFF >= FLUSH_BYTES
    # The accumulator quant's e4m3 rows (tile_n + 16 bytes) and e8m0 bytes fit
    # in the bf16 C slot.
    assert not fuse_quant_out or tile_m * (tile_n + 16 + tile_n // 32) <= C_STORE_B
    # The compile target, not the host: AOT cross-compiles these gfx1250
    # kernels under FLYDSL_GPU_ARCH, which get_rocm_arch() honours.
    arch = get_rocm_arch().split(":", 1)[0]
    lds_cap = get_lds_capacity_bytes(arch)
    if ARENA_B > lds_cap:
        raise RuntimeError(
            f"Shared Memory Overflow: requested {ARENA_B} bytes on {arch}, "
            f"limit is {lds_cap} bytes"
        )
    if not gemm_a8w8_k_pipe_valid(
        tile_m, tile_n, tile_k, m_warp, n_warp, k_pipe, is_mxscale
    ):
        raise ValueError(
            f"[FlyDSL gfx1250] k_pipe={k_pipe} needs the mxscale row path, "
            f"tile_k divisible by 128, and at most tile_k/128={K_WS} K steps"
        )
    use_ipf = INST_PREFETCH and use_cluster
    scale_tag = "mx32" if mx32 else ("mx128" if mx128 else "ptpc")
    kernel_name = format_kernel_name(
        f"{'batched_' if batched else ''}gemm_a8w8_{scale_tag}"
        f"_t{tile_m}x{tile_n}x{tile_k}"
        f"_mw{m_warp}_nw{n_warp}_nb{num_buffers}_sk{split_k}"
        f"_cm{cluster_m}_cn{cluster_n}"
        + ("_mbn" if batched else "")
        + (f"_pre{preload_ks}" if preload else "")
        + ("_apre" if a_preshuffle else "")
        + ("_aspre" if a_scale_preshuffled else "")
        + ("_bs32x32" if b_scale_32x32 else "")
        + ("_ktail" if k_tail else "")
        + (f"_pd{k_pipe}" if k_pipe else "")
        + ("_bnt" if b_nt else "")
        + ("_ipf" if use_ipf else "")
        + (
            f"_pf{int(next_tile_prefetch)}_fm{wmma_in_barrier}"
            if explicit_prefetch or wmma_in_barrier
            else ""
        )
        + ("_nm" if n_major else "")
        + (("_gateup_oai" if swiglu_oai else "_gateup") if gate_up else "")
        + (f"_cp{c_cache_modifier}" if c_cache_modifier else "")
        + (
            f"_silu{float(act_limit)!r}q".replace(".", "p").replace("+", "")
            if fuse_act_mul
            else ""
        )
    )

    task_decorator = (
        flyc.jit
        if inline_task
        else flyc.kernel(name=kernel_name, known_block_size=[block, 1, 1])
    )
    tile_index_type = fx.Int32 if inline_task else Constexpr[int]

    @task_decorator
    def kernel_gemm_a8w8(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_scale_a: fx.Pointer,
        arg_scale_b: fx.Pointer,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        i32_k: fx.Int32,
        i32_stride_ascale_k: fx.Int32,
        i32_lda: fx.Int32,
        i32_ldc: fx.Int32,
        arg_scale_out_k: fx.Pointer,
        tile_id_m: tile_index_type,
        tile_id_n: tile_index_type,
        tile_id_z: tile_index_type,
    ):
        if const_expr(use_ipf):
            prefetch_kernel_code(num_waves)
        if const_expr(k_tail):
            # The ragged last tile needs no separate extent: every view spans
            # the whole K and boundary_check drops what lies past it.
            K_TILES = (i32_k + tile_k - 1) // tile_k
        else:
            K_TILES = i32_k // (tile_k * split_k)
        k64 = fx.Int64(i32_k)
        lda64 = fx.Int64(i32_lda)
        ldc64 = fx.Int64(i32_ldc)

        tid = fx.Int32(fx.thread_idx.x)
        if const_expr(inline_task):
            bid_x, bid_y, bid_z = tile_id_m, tile_id_n, tile_id_z
        else:
            bid_x, bid_y, bid_z = fx.block_idx
            if const_expr(n_major):
                bid_x, bid_y = bid_y, bid_x
        kt_base = fx.Int64(bid_z) * fx.Int64(K_TILES) if split_k > 1 else None
        kt_base_i32 = fx.Int32(bid_z) * fx.Int32(K_TILES) if split_k > 1 else None
        bz64 = fx.Int64(bid_z) if const_expr(batched) else None
        wave = rocdl.readfirstlane(T.i32, tid // WAVE)
        lane = tid % WAVE
        lane16 = lane % 16
        kgrp = lane // 16
        wave_m = wave // n_warp
        wave_n = wave % n_warp
        if const_expr(use_cluster):
            local_x, local_y = cluster.compute_cluster_position()
            a_mask, b_mask = compute_mcast_masks(local_x, local_y, cluster_m, cluster_n)
        else:
            a_mask, b_mask = 0, 0
        blk_m = bid_x * tile_m
        blk_n = bid_y * tile_n
        blk_m64 = fx.Int64(blk_m)
        blk_n64 = fx.Int64(blk_n)
        mn_oob = i32_m - blk_m  # valid M rows (A / C, and mx128's per-row A-scale)
        a_oob = (mn_oob + 1) >> 1 if const_expr(a_preshuffle) else mn_oob
        nb_oob = stride_ask64 = sa_oob = None
        if const_expr(mx32):
            sa_oob = (
                (i32_m + 31) // 32 - blk_m // 32
                if const_expr(a_scale_preshuffled)
                else mn_oob
            )
            # Batched A scale is [M, B, K//32]: its row stride is B * K//32.
            stride_ask64 = (
                fx.Int64(i32_stride_ascale_k) if const_expr(batched) else k64 // 32
            )
        elif const_expr(mx128):
            nb_oob = (i32_n // 128 - blk_n // 128) if not ALIGNED_N else None
            stride_ask64 = fx.Int64(i32_stride_ascale_k)

        if const_expr(lds_base is not None):
            base_ptr = lds_base[0]
        else:
            arena = fx.SharedAllocator(static=False)
            arena.allocate(ARENA_B)
            base_ptr = arena.base_ptr

        def _bidx(p):
            return fx.Int64(fx.ptrtoint(p))

        def _buf_ptr(s):
            return fx.add_offset(base_ptr, s * PITCH)

        def _gv(base, off, shape, stride):
            return fx.Tensor(
                fx.make_view(fx.add_offset(base, off), fx.make_layout(shape, stride))
            )

        def _lv(ptr, shape, stride):
            return fx.Tensor(fx.make_view(ptr, fx.make_layout(shape, stride)))

        lds_load_b128, _ = make_lds_copy_ops(128)
        lds_load_b32 = make_lds_copy_ops(32)[0] if const_expr(mx32) else None

        gA_base = fx.recast_iter(fx.Int8, arg_a)
        gB_base = fx.recast_iter(fx.Int8, arg_b)
        gC_base = fx.recast_iter(
            fx.PointerType.get(out_cls.ir_type, arg_c.address_space), arg_c
        )
        a_off0 = blk_m64 * lda64
        if const_expr(fuse_act_mul):
            b_off0 = blk_n64 // 32 * (k64 * 16)
        else:
            b_off0 = blk_n64 // 16 * (k64 * 16)
        if const_expr(batched):
            a_off0 = a_off0 + bz64 * k64
            b_off0 = b_off0 + bz64 * fx.Int64(i32_n) * k64

        W_A, W_B = 0, 1
        # A spans the whole K like the scales do. Its LDS row pads once per
        # A_PAD_INTERVAL, and a flat (row, stride) box can only state a single
        # skip at the end, so a row needing more than one pad splits its K axis
        # on the view and the box alike; A_PAD_SPLIT == 1 keeps the flat form.
        A_K_CHUNKS = (i32_k * A_PAIR) // A_PAD_INTERVAL
        if const_expr(A_PAD_SPLIT == 1):
            A_TILE = (A_LDS_ROWS, A_TDM_ROW)
            A_BOX_STRIDE = (A_LDS_ROW, 1)
            A_BOX = fx.make_layout(A_TILE, A_BOX_STRIDE)
            gA = _gv(gA_base, a_off0, (a_oob, i32_k * A_PAIR), (lda64 * A_PAIR, 1))
        else:
            A_TILE = (A_LDS_ROWS, (A_PAD_SPLIT, A_PAD_INTERVAL))
            A_BOX_STRIDE = (A_LDS_ROW, (A_PAD_INTERVAL + LDS_PAD_A, 1))
            A_BOX = fx.make_layout(A_TILE, A_BOX_STRIDE)
            gA = _gv(
                gA_base,
                a_off0,
                (a_oob, (A_K_CHUNKS, A_PAD_INTERVAL)),
                (lda64 * A_PAIR, (A_PAD_INTERVAL, 1)),
            )
        atomA, coordA = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorLoad(), gA, A_BOX, A_TILE, num_warps=1
        )
        atomA = fx.atom_set_value(atomA, "workgroup_mask", a_mask)
        blkA = fx.zipped_divide(coordA, A_TILE)[None, (0, None)]
        if const_expr(fuse_act_mul):
            # LDS 16-row group r = sub + 2*gu + 4*blk <- global B rows
            # blk_n/2 + 32*blk + 16*sub (+ I if up): [g, g, u, u] per 64 rows.
            row16 = k64 * 16
            if const_expr(tile_n == 64):
                B_TILE = ((2, 2), tile_k * 16)
                B_BOX_STRIDE = ((B_LDS_ROW, 2 * B_LDS_ROW), 1)
                gB = _gv(
                    gB_base,
                    b_off0,
                    ((2, 2), i32_k * 16),
                    ((row16, fx.Int64(i32_n) // 32 * row16), 1),
                )
            else:
                B_TILE = ((2, 2, tile_n // 64), tile_k * 16)
                B_BOX_STRIDE = ((B_LDS_ROW, 2 * B_LDS_ROW, 4 * B_LDS_ROW), 1)
                gB = _gv(
                    gB_base,
                    b_off0,
                    ((2, 2, tile_n // 64), i32_k * 16),
                    ((row16, fx.Int64(i32_n) // 32 * row16, 2 * row16), 1),
                )
        else:
            B_TILE = (tile_n // 16, tile_k * 16)
            B_BOX_STRIDE = (B_LDS_ROW, 1)
            gB = _gv(gB_base, b_off0, (tile_n // 16, i32_k * 16), (k64 * 16, 1))
        atomB, coordB = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorLoad(cache_modifier=1 if b_nt else 0),
            gB,
            fx.make_layout(B_TILE, B_BOX_STRIDE),
            B_TILE,
            num_warps=1,
        )
        atomB = fx.atom_set_value(atomB, "workgroup_mask", b_mask)
        blkB = fx.zipped_divide(coordB, B_TILE)[None, (0, None)]
        W_SA = W_SB = gSA = atomSA = gSB = atomSB = blkSA = blkSB = None
        if const_expr(is_mxscale):

            def _tdm1(gt, tile, lds_row, mask=0, k_outer=False):
                """Single-warp 2-D scale atom, clamped by its own view.

                ``gt`` spans the whole K, not one k-tile: the rest index the
                copy uses carries the split-k base, so a one-split extent
                would put the later tiles out of bounds, where boundary_check
                returns zeros instead of failing. The ragged last tile is
                clamped by that same extent, which is why no caller writes an
                extent per iteration any more.

                ``k_outer`` is the non-m-major mx128 A scale, whose K is the
                outer axis; its rest has to come from that axis instead.
                """
                atom, coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
                    fx.rocdl.TensorLoad(),
                    gt,
                    fx.make_layout(tile, (lds_row, 1)),
                    tile,
                    num_warps=1,
                )
                atom = fx.atom_set_value(atom, "workgroup_mask", mask)
                keep = (None, 0) if k_outer else (0, None)
                return atom, fx.zipped_divide(coord, tile)[None, keep]

            W_SA, W_SB = 2 % num_waves, 3 % num_waves
            # Every scale view below spans the whole K (see _tdm1): the K-tile
            # count the rest index walks is i32_k // tile_k for mx32 and
            # i32_k // 128 for mx128, split-k base included.
            if const_expr(mx32):
                if const_expr(a_scale_preshuffled):
                    sa_off0 = blk_m64 // 32 * k64
                    gSA = _gv(arg_scale_a, sa_off0, (sa_oob, i32_k), (k64, 1))
                else:
                    sa_off0 = blk_m64 * stride_ask64
                    if const_expr(batched):
                        sa_off0 = sa_off0 + bz64 * (k64 // 32)
                    gSA = _gv(
                        arg_scale_a, sa_off0, (sa_oob, i32_k // 32), (stride_ask64, 1)
                    )
                atomSA, blkSA = _tdm1(gSA, SA_SHAPE, SA_SHAPE[1], a_mask)

                # Both B scale layouts hold N*K/1024 (32x32) or N*K/32 (n32k4)
                # bytes per batch, one 32-row super-row after another.
                sb_row = k64 // 32 if const_expr(b_scale_32x32) else k64
                if const_expr(fuse_act_mul):
                    sb_off0 = blk_n64 // 64 * sb_row
                else:
                    sb_off0 = blk_n64 // 32 * sb_row
                if const_expr(batched):
                    sb_off0 = sb_off0 + bz64 * (fx.Int64(i32_n) // 32) * sb_row
                sb_k = i32_k // 32 if const_expr(b_scale_32x32) else i32_k
                if const_expr(fuse_act_mul):
                    # 32-row scale rows in LDS: [gate blk, up blk] per 64 rows
                    if const_expr(tile_n == 64):
                        gSB = _gv(
                            arg_scale_b,
                            sb_off0,
                            (2, sb_k),
                            (fx.Int64(i32_n) // 64 * sb_row, 1),
                        )
                    else:
                        gSB = _gv(
                            arg_scale_b,
                            sb_off0,
                            ((2, tile_n // 64), sb_k),
                            ((fx.Int64(i32_n) // 64 * sb_row, sb_row), 1),
                        )
                    atomSB, coordSB = fx.rocdl.cdna5.make_tiled_tdm_atom(
                        fx.rocdl.TensorLoad(),
                        gSB,
                        fx.make_layout(SB_TDM_TILE, SB_BOX_STRIDE),
                        SB_TDM_TILE,
                        num_warps=1,
                    )
                    atomSB = fx.atom_set_value(atomSB, "workgroup_mask", b_mask)
                    blkSB = fx.zipped_divide(coordSB, SB_TDM_TILE)[None, (0, None)]
                else:
                    gSB = _gv(arg_scale_b, sb_off0, (SB_SHAPE[0], sb_k), (sb_row, 1))
                    atomSB, blkSB = _tdm1(gSB, SB_SHAPE, SB_SHAPE[1], b_mask)
            else:
                sb_off0 = blk_n64 // 128 * (k64 // 128)
                if const_expr(batched):
                    sb_off0 = sb_off0 + bz64 * (fx.Int64(i32_n) // 128) * (k64 // 128)
                if const_expr(sa_m_major):
                    sa_off0 = blk_m64 * stride_ask64 + bz64 * (k64 // 128)
                    gSA = _gv(
                        arg_scale_a, sa_off0, (mn_oob, i32_k // 128), (stride_ask64, 1)
                    )
                    atomSA, blkSA = _tdm1(gSA, SA_TDM_SHAPE, SA_LDS_ROW, a_mask)
                else:
                    # K is this layout's outer axis, so the rest comes from it
                    # and the tile's inner width (tile_m) overhangs mn_oob,
                    # which boundary_check drops.
                    sa_off0 = blk_m64
                    gSA = _gv(
                        arg_scale_a, sa_off0, (i32_k // 128, mn_oob), (stride_ask64, 1)
                    )
                    atomSA, blkSA = _tdm1(
                        gSA, SA_SHAPE, SA_SHAPE[1], a_mask, k_outer=True
                    )

                # nb_oob is None exactly when every N tile is whole, and then
                # N_BLOCKS is already the real row count.
                sb_rows = N_BLOCKS if nb_oob is None else nb_oob
                gSB = _gv(
                    arg_scale_b, sb_off0, (sb_rows, i32_k // 128), (k64 // 128, 1)
                )
                atomSB, blkSB = _tdm1(gSB, SB_TDM_SHAPE, SB_LDS_ROW, b_mask)

        def _tcopy(w, atom, blk, ptr, tile, box_stride, stage, kt_i32):
            """Wave ``w`` loads k-tile ``kt_i32`` of ``atom`` into ``ptr``.

            The LDS view carries the size-1 rest tdm_partition needs; the
            k-tile number replaces the old imm_offset, so nothing here scales
            by a row width any more.
            """
            ts, tg = fx.rocdl.cdna5.tdm_partition(
                atom,
                0,
                fx.make_layout(1, 1),
                _lv(ptr, (tile, 1), (box_stride, stage)),
                blk,
            )
            if wave == w:
                fx.copy(atom, tg[None, kt_i32], ts[None, 0])

        def _tcopy_2d(w, atom, blk, ptr, shape, kt_i32):
            _tcopy(w, atom, blk, ptr, shape, (shape[1], 1), shape[0] * shape[1], kt_i32)

        def issue(s, kt):
            pa = _buf_ptr(s)
            ktb = fx.Int32(kt) if kt_base is None else fx.Int32(kt) + kt_base_i32
            _tcopy(W_A, atomA, blkA, pa, A_TILE, A_BOX_STRIDE, STAGE_A, ktb)
            _tcopy(
                W_B,
                atomB,
                blkB,
                fx.add_offset(pa, STAGE_A),
                B_TILE,
                B_BOX_STRIDE,
                STAGE_B,
                ktb,
            )
            if const_expr(is_mxscale and not preload):
                _tcopy_2d(W_SA, atomSA, blkSA, fx.add_offset(pa, SA_OFF), SA_SHAPE, ktb)
                _tcopy(
                    W_SB,
                    atomSB,
                    blkSB,
                    fx.add_offset(pa, SB_OFF),
                    SB_TDM_TILE,
                    SB_BOX_STRIDE,
                    STAGE_SB,
                    ktb,
                )

        panel_ptr = fx.add_offset(base_ptr, PANEL_OFF) if const_expr(preload) else None

        def preload_scales():
            # The panel holds the first preload_ks worth, i.e. rest tile 0.
            zero = fx.Int32(0)
            _tcopy_2d(W_SA, atomSA, blkSA, panel_ptr, SA_TDM_SHAPE, zero)
            _tcopy_2d(
                W_SB,
                atomSB,
                blkSB,
                fx.add_offset(panel_ptr, PANEL_A),
                SB_TDM_SHAPE,
                zero,
            )
            rocdl.s_wait_tensorcnt(0)
            workgroup_barrier(use_cluster=False)

        def _scale_buf(pbuf, cur_kt):
            if const_expr(not preload):
                return pbuf
            return fx.add_offset(panel_ptr, cur_kt * K_WS)

        wmb = wave_m * warp_tile_m
        wnb = wave_n * warp_tile_n

        a_pair_base = (
            fx.Int64(
                (wave_m * (warp_tile_m // 2) + (lane16 >> 1)) * A_LDS_ROW
                + (lane16 & 1) * WMMA_K
                + kgrp * 16
            )
            if const_expr(a_preshuffle)
            else None
        )

        def _load_frag16(buf, b0, stride, off0=0):
            v = [
                Vec(lds_load_b128(buf, b0 + (off0 + stride * j)))
                for j in range_constexpr(4)
            ]
            v01 = v[0].shuffle(v[1], list(range(8)))
            v23 = v[2].shuffle(v[3], list(range(8)))
            return v01.shuffle(v23, list(range(16)))

        # Reuse the per-lane LDS bases across a tile. Each fragment then
        # uses a constant DS offset from its A or B base.
        precompute_ab_lds_bases = (
            next_tile_prefetch == NextTilePrefetch.NEXT_K_STEP and not a_preshuffle
        )
        if const_expr(precompute_ab_lds_bases):
            a_lane_offset = fx.Int32((wmb + lane16) * A_LDS_ROW + kgrp * 16)
            b_lane_offset = fx.Int32(STAGE_A + wnb * tile_k + kgrp * 256 + lane16 * 16)
            ab_lds_bases = fx.make_rmem_tensor(2, fx.Int32)

        def load_a(buf, wm, ks):
            if const_expr(precompute_ab_lds_bases):
                return _load_frag16(buf, wm * 16 * A_LDS_ROW + ks * WMMA_K, 32)
            if const_expr(a_preshuffle):
                b0 = a_pair_base
                off0 = (
                    wm * ((WMMA_M // 2) * A_LDS_ROW)
                    + ks * (2 * WMMA_K)
                    + (ks * (2 * WMMA_K) // A_PAD_INTERVAL) * LDS_PAD_A
                )
            else:
                row = wmb + wm * 16 + lane16
                b0 = fx.Int64(row * A_LDS_ROW + ks * WMMA_K + kgrp * 16)
                off0 = 0
            return _load_frag16(buf, b0, 32, off0)

        def load_b(buf, wn, ks):
            if const_expr(precompute_ab_lds_bases):
                return _load_frag16(buf, wn * B_LDS_ROW + ks * 2048, 512)
            nbl = wnb // 16 + wn
            b0 = fx.Int64(
                STAGE_A + nbl * B_LDS_ROW + ks * 2048 + kgrp * 256 + lane16 * 16
            )
            return _load_frag16(buf, b0, 512)

        def _scale_ready(w):
            return w if const_expr(mx32) else fx.Int32(rocdl.perm_b32(w, w, 0))

        def load_sa_raw(buf, sbuf, wm, ks):
            row = wmb + wm * 16 + lane16
            if const_expr(not mx32):
                off = (
                    (SA_LDS_OFF + row * SA_LDS_ROW + ks)
                    if const_expr(sa_m_major)
                    else (SA_OFF + ks * tile_m + row)
                )
                return fx.Uint8(fx.ptr_load(sbuf + off)).to(fx.Int32)
            if const_expr(sa_opsel):
                # One i32 per lane holds four K scales. The two 16-row WMMA
                # blocks occupy the low/high lane halves of the same VGPR.
                row = wmb + wm * 32 + lane
            if const_expr(a_scale_preshuffled):
                if const_expr(tile_m < 32):
                    row = row + blk_m % 32
                word = (row // 32) * SC_WORDS + ks * 32 + (row % 32)
            else:
                word = row * (tile_k // 128) + ks
            return lds_load_b32(buf, SA_OFF + word * 4)[0]

        def load_sa(buf, sbuf, wm, ks):
            return _scale_ready(load_sa_raw(buf, sbuf, wm, ks))

        def load_sb_raw(buf, sbuf, wn, ks):
            if const_expr(mx32):
                col = wnb + wn * 16 + lane16
                if const_expr(b_scale_32x32):
                    word = (col // 32) * (tile_k // 128) + ks
                else:
                    word = (col // 32) * SC_WORDS + ks * 32 + (col % 32)
                return lds_load_b32(buf, SB_OFF + word * 4)[0]
            if const_expr(ALIGNED_N):
                n_block = (
                    wnb + wn * 16
                ) // 128  # local offset alone folds to a constant here
            else:
                n_block = (
                    blk_n + wnb + wn * 16
                ) // 128 - blk_n // 128  # needs tile's runtime base
            return fx.Uint8(
                fx.ptr_load(sbuf + (SB_LDS_OFF + n_block * SB_LDS_ROW + ks))
            ).to(fx.Int32)

        def load_sb(buf, sbuf, wn, ks):
            return _scale_ready(load_sb_raw(buf, sbuf, wn, ks))

        wmma_atom = None
        wmma_atoms = None
        if const_expr(is_mxscale):
            if const_expr(mx32):
                wmma_atoms = [
                    [
                        fx.make_mma_atom(
                            fx.rocdl.WMMAScale(
                                WMMA_M,
                                WMMA_N,
                                WMMA_K,
                                fx.Float8E4M3FN,
                                fx.Float8E4M3FN,
                                fx.Float32,
                                opsel_a=sb_sel,
                                opsel_b=sa_sel,
                            )
                        )
                        for sa_sel in range_constexpr(2 if sa_opsel else 1)
                    ]
                    for sb_sel in range_constexpr(2 if sb_opsel else 1)
                ]
            else:
                wmma_atom = fx.make_mma_atom(
                    fx.rocdl.WMMAScale(
                        WMMA_M,
                        WMMA_N,
                        WMMA_K,
                        fx.Float8E4M3FN,
                        fx.Float8E4M3FN,
                        fx.Float32,
                    )
                )
        else:
            wmma_atom = fx.make_mma_atom(
                fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, fx.Float8E4M3FN, fx.Float32)
            )
        c_frags = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(n_acc)]
        for cf in c_frags:
            cf.store(fx.full(8, 0.0, fx.Float32))

        def _rmem(n, v):
            t = fx.make_rmem_tensor(n, fx.Int32)
            t.store(v)
            return t

        def _mma(idx, wm, wn, wt, act, sa_k, sb_k):
            if const_expr(is_mxscale):
                fx.gemm(
                    (
                        wmma_atoms[wn % 2 if sb_opsel else 0][wm % 2 if sa_opsel else 0]
                        if const_expr(mx32)
                        else wmma_atom
                    ),
                    c_frags[idx],
                    wt,
                    act,
                    c_frags[idx],
                    scale_a=sb_k,
                    scale_b=sa_k,
                )
            else:
                fx.gemm(wmma_atom, c_frags[idx], wt, act, c_frags[idx])

        LDS_LOAD_B128 = 4  # ds_load_b128 ops per 16-dword WMMA fragment
        front_wm = (wmma_m_rep + 1) // 2
        _FRONT = list(range(front_wm))
        _BACK = list(range(front_wm, wmma_m_rep))

        def _scale_pair(wm, wn, sa_k, sb_k):
            if const_expr(not is_mxscale):
                return None, None
            return (
                sa_k[wm // 2 if sa_opsel else wm],
                sb_k[wn // 2 if sb_opsel or shared_sb else wn],
            )

        def _serpentine_wn(wm, wn_raw):
            # Odd WMMA rows walk their N tiles backwards.
            return (wmma_n_rep - 1 - wn_raw) if (wm % 2 == 1) else wn_raw

        def _mma_rows(wm_list, act, wt, sa_k, sb_k, start=0, stop=None):
            # The split barrier can end partway through a serpentine row.
            if const_expr(stop is None):
                stop = len(wm_list) * wmma_n_rep
            for idx in range_constexpr(start, stop):
                i = idx // wmma_n_rep
                wm = wm_list[i]
                wn = _serpentine_wn(wm, idx % wmma_n_rep)
                sa_w, sb_w = _scale_pair(wm, wn, sa_k, sb_k)
                _mma(wm * wmma_n_rep + wn, wm, wn, wt[wn], act[i], sa_w, sb_w)

        def _load_scales(buf, sbuf, ks):
            if const_expr(is_mxscale):
                return (
                    [load_sb(buf, sbuf, wn, ks) for wn in range_constexpr(sb_loads)],
                    [load_sa(buf, sbuf, wm, ks) for wm in range_constexpr(sa_loads)],
                )
            return None, None

        _BS_DS = (
            wmma_n_rep * 4 + sb_loads + sa_loads
            if is_mxscale
            else wmma_n_rep * LDS_LOAD_B128
        )

        def _load_state(buf, sbuf, ks):
            if const_expr(ks is None):
                return None
            wt = [_rmem(16, load_b(buf, wn, ks)) for wn in range_constexpr(wmma_n_rep)]
            sb_k, sa_k = _load_scales(buf, sbuf, ks)
            return wt, sb_k, sa_k

        def _issue_prefetch(prefetch_kt):
            rocdl.sched_barrier(0)
            issue(prefetch_kt % num_buffers, prefetch_kt)
            rocdl.sched_barrier(0)

        # Includes 2-D GEMM with batch one.
        bmm_32x32 = batched and b_scale_32x32 and not out_is_f16
        # Single rows have no back half to hide the refill.
        ROW_PREFETCH_EARLY = bmm_32x32 and wmma_m_rep == 1 and n_acc <= 2
        # Short K with two accumulators favors an explicit LDS wait.
        ROW_OVERLAP_LDS = ROW_PREFETCH_EARLY and (n_acc == 1 or K_WS >= 8)

        def _step_mma_stop(ks, barrier_wmma_info):
            # Only the last K-step contributes WMMAs to the tile boundary.
            if const_expr(ks == K_WS - 1 and barrier_wmma_info is not None):
                return barrier_wmma_info.start
            return n_acc

        def _kstep(
            buf, sbuf, ks, state, nxt_ks, prefetch_kt=None, barrier_wmma_info=None
        ):
            wt, sb_k, sa_k = state
            act_f = [_rmem(16, load_a(buf, wm, ks)) for wm in _FRONT]
            if const_expr(ROW_PREFETCH_EARLY and prefetch_kt is not None):
                _issue_prefetch(prefetch_kt)
            act_b = []
            if const_expr(len(_BACK) > 0):
                act_b = [_rmem(16, load_a(buf, wm, ks)) for wm in _BACK]
                rocdl.s_wait_dscnt(len(_BACK) * LDS_LOAD_B128)
            elif const_expr(not ROW_OVERLAP_LDS):
                rocdl.s_wait_dscnt(0)
            if const_expr(ROW_PREFETCH_EARLY):
                next_state = _load_state(buf, sbuf, nxt_ks)
            stop = _step_mma_stop(ks, barrier_wmma_info)
            front_count = front_wm * wmma_n_rep
            _mma_rows(_FRONT, act_f, wt, sa_k, sb_k, stop=min(stop, front_count))
            if const_expr(ROW_PREFETCH_EARLY):
                return next_state, act_f
            if const_expr(prefetch_kt is not None):
                _issue_prefetch(prefetch_kt)
            if const_expr(len(_BACK) > 0):
                rocdl.s_wait_dscnt(0)
                _mma_rows(_BACK, act_b, wt, sa_k, sb_k, stop=max(0, stop - front_count))
            return _load_state(buf, sbuf, nxt_ks), act_f + act_b

        L_STEP = _BS_DS + wmma_m_rep * LDS_LOAD_B128

        def _load_step_all(buf, sbuf, ks):
            act = [_rmem(16, load_a(buf, wm, ks)) for wm in range_constexpr(wmma_m_rep)]
            wt, sb_k, sa_k = _load_state(buf, sbuf, ks)
            return act, wt, sb_k, sa_k

        def compute_ktile_row_pipelined(buf, sbuf, prefetch_kt, barrier_wmma_info):
            q = []
            for j in range_constexpr(k_pipe):
                q.append(_load_step_all(buf, sbuf, j))
                rocdl.sched_barrier(0)
            for ks in range_constexpr(K_WS):
                n_after = min(ks + k_pipe, K_WS) - (ks + 1)
                rocdl.s_wait_dscnt(min(n_after * L_STEP, DS_WAIT_LIMIT))
                rocdl.sched_barrier(0)
                act, wt, sb_k, sa_k = q.pop(0)
                step_stop = _step_mma_stop(ks, barrier_wmma_info)
                _mma_rows(_FRONT + _BACK, act, wt, sa_k, sb_k, stop=step_stop)
                rocdl.sched_barrier(0)
                if const_expr(ks == 0 and prefetch_kt is not None):
                    _issue_prefetch(prefetch_kt)
                    rocdl.sched_barrier(0)
                if const_expr(ks + k_pipe < K_WS):
                    q.append(_load_step_all(buf, sbuf, ks + k_pipe))
                    rocdl.sched_barrier(0)

            return act, wt, sa_k, sb_k

        def compute_ktile_row(buf, sbuf, prefetch_kt, barrier_wmma_info):
            if const_expr(k_pipe):
                return compute_ktile_row_pipelined(
                    buf, sbuf, prefetch_kt, barrier_wmma_info
                )

            state = _load_state(buf, sbuf, 0)
            for ks in range_constexpr(K_WS):
                nxt_ks = ks + 1 if const_expr(ks + 1 < K_WS) else None
                pk = prefetch_kt if const_expr(ks == 0) else None
                wt, sb_k, sa_k = state
                state, act = _kstep(
                    buf,
                    sbuf,
                    ks,
                    state,
                    nxt_ks,
                    prefetch_kt=pk,
                    barrier_wmma_info=barrier_wmma_info,
                )
            _fr, _bk = front_wm * wmma_n_rep, len(_BACK) * wmma_n_rep
            for _ks in range_constexpr(K_WS):
                rocdl.sched_dsrd((_BS_DS if _ks == 0 else 0) + front_wm * LDS_LOAD_B128)
                # The split barrier accounts for the last step's remaining WMMAs.
                remaining = _step_mma_stop(_ks, barrier_wmma_info)
                if const_expr(remaining):
                    rocdl.sched_mfma(min(_fr, remaining))
                if const_expr(_bk or barrier_wmma_info is None):
                    rocdl.sched_dsrd(len(_BACK) * LDS_LOAD_B128)
                if const_expr(remaining > _fr or barrier_wmma_info is None):
                    rocdl.sched_mfma(remaining - _fr)
                if const_expr(_ks < K_WS - 1):
                    rocdl.sched_dsrd(_BS_DS)
            rocdl.sched_barrier(0)
            return act, wt, sa_k, sb_k

        HALF_M, HALF_N = wmma_m_rep // 2, wmma_n_rep // 2
        _NXT_DS = HALF_N * LDS_LOAD_B128 + (sb_loads + sa_loads if is_mxscale else 0)

        def _emit_block(wm0, wn0, a_frags, b_frags, sa_k, sb_k, start=0, stop=n_acc):
            for i in range_constexpr(len(a_frags)):
                wm = wm0 + i
                for j in range_constexpr(len(b_frags)):
                    wn = wn0 + j
                    idx = wm * wmma_n_rep + wn
                    if const_expr(start <= idx < stop):
                        sa_w, sb_w = _scale_pair(wm, wn, sa_k, sb_k)
                        _mma(idx, wm, wn, b_frags[j], a_frags[i], sa_w, sb_w)

        def _load_b_half(buf, wn0, ks):
            return [
                _rmem(16, load_b(buf, wn0 + wn, ks)) for wn in range_constexpr(HALF_N)
            ]

        def _make_register_bank(count, width, enabled=True):
            if const_expr(
                next_tile_prefetch == NextTilePrefetch.DISABLED or not enabled
            ):
                return None
            return [
                [fx.make_rmem_tensor(width, fx.Int32) for _ in range_constexpr(count)]
                for _ in range_constexpr(2)
            ]

        prefetch_rows = (
            front_wm if next_tile_prefetch == NextTilePrefetch.PARTIAL else wmma_m_rep
        )
        row_seed_a = _make_register_bank(prefetch_rows, 16)
        row_seed_b = _make_register_bank(wmma_n_rep, 16)
        row_seed_sb = _make_register_bank(sb_loads, 1, is_mxscale)
        row_seed_sa = _make_register_bank(sa_loads, 1, is_mxscale)

        # A four-stage ring can start the small B fragment reads before
        # refilling the retired slot without delaying the next tile.
        read_b_before_refill = (
            next_tile_prefetch == NextTilePrefetch.NEXT_K_STEP
            and num_buffers == 4
            and n_acc <= 8
        )

        def _seed_row(buf, sbuf, ks, bank, refill_tile_index=None):
            if const_expr(precompute_ab_lds_bases):
                if const_expr(ks == 0):
                    stage = fx.Int32(buf)
                    ab_lds_bases.store(
                        Vec.from_elements(
                            [stage + a_lane_offset, stage + b_lane_offset]
                        )
                    )
                bases = ab_lds_bases.load()
                a_buf, b_buf = bases[0], bases[1]
            else:
                a_buf = b_buf = buf
            for wn in range_constexpr(wmma_n_rep):
                row_seed_b[bank][wn].store(load_b(b_buf, wn, ks))
            if const_expr(refill_tile_index is not None):
                issue(refill_tile_index % num_buffers, refill_tile_index)
            if const_expr(is_mxscale):
                for wn in range_constexpr(sb_loads):
                    col = wn * 2 if shared_sb else wn
                    row_seed_sb[bank][wn].store(
                        Vec.from_elements([load_sb_raw(buf, sbuf, col, ks)], fx.Int32)
                    )
                for wm in range_constexpr(sa_loads):
                    row_seed_sa[bank][wm].store(
                        Vec.from_elements([load_sa_raw(buf, sbuf, wm, ks)], fx.Int32)
                    )
            for wm in range_constexpr(prefetch_rows):
                row_seed_a[bank][wm].store(load_a(a_buf, wm, ks))

        def _mma_range(operands, start, stop):
            if const_expr(
                use_quadrant and next_tile_prefetch == NextTilePrefetch.DISABLED
            ):
                # Keep the original left-to-right quadrant traversal across the fence.
                act, wt, sa_k, sb_k = operands
                for wn in (0, HALF_N):
                    for wm in (0, HALF_M):
                        _emit_block(
                            wm,
                            wn,
                            act[wm : wm + HALF_M],
                            wt[wn : wn + HALF_N],
                            sa_k,
                            sb_k,
                            start,
                            stop,
                        )
            else:
                _mma_rows(_FRONT + _BACK, *operands, start, stop)

        def _split_fence(barrier_wmma_info, operands):
            pipeline_fence_signal(outstanding=barrier_wmma_info.outstanding)
            # fx.gemm alone does not pin WMMA between signal and wait.
            rocdl.sched_barrier(0)
            _mma_range(operands, barrier_wmma_info.start, barrier_wmma_info.stop)
            rocdl.sched_barrier(0)
            pipeline_fence_wait()

        def compute_ktile_row_piped(
            buf,
            sbuf,
            prefetch_kt,
            barrier_wmma_info,
            nxt_buf=None,
            nxt_sbuf=None,
            nxt_cluster_sync=False,
        ):
            for ks in range_constexpr(K_WS):
                b_in = ks % 2
                b_out = (ks + 1) % 2
                has_intra = const_expr(ks + 1 < K_WS)
                has_inter = const_expr(not has_intra and nxt_buf is not None)
                act, wt = row_seed_a[b_in], row_seed_b[b_in]
                if const_expr(has_inter and b_in == 0):
                    # With odd K_WS, the next tile overwrites the current bank.
                    act = [_rmem(16, value.load()) for value in act]
                    wt = [_rmem(16, value.load()) for value in wt]
                if const_expr(next_tile_prefetch == NextTilePrefetch.PARTIAL):
                    act = act + [_rmem(16, load_a(buf, wm, ks)) for wm in _BACK]
                    rocdl.s_wait_dscnt(len(_BACK) * LDS_LOAD_B128)
                elif const_expr(has_intra):
                    rocdl.sched_barrier(0)
                    _seed_row(buf, sbuf, ks + 1, b_out)
                    rocdl.s_wait_dscnt(min(L_STEP, DS_WAIT_LIMIT))
                if const_expr(is_mxscale):
                    sb_k = [
                        _scale_ready(row_seed_sb[b_in][wn].load()[0])
                        for wn in range_constexpr(sb_loads)
                    ]
                    sa_k = [
                        _scale_ready(row_seed_sa[b_in][wm].load()[0])
                        for wm in range_constexpr(sa_loads)
                    ]
                else:
                    sb_k, sa_k = None, None

                operands = act, wt, sa_k, sb_k
                wmma_issued = 0
                if const_expr(
                    next_tile_prefetch == NextTilePrefetch.PARTIAL
                    and not (has_inter and wmma_in_barrier)
                ):
                    wmma_issued = front_wm * wmma_n_rep
                    rocdl.sched_barrier(0)
                    _mma_range(operands, 0, wmma_issued)
                if const_expr(
                    next_tile_prefetch == NextTilePrefetch.PARTIAL
                    and ks == 0
                    and prefetch_kt is not None
                ):
                    _issue_prefetch(prefetch_kt)
                if const_expr(
                    (next_tile_prefetch == NextTilePrefetch.PARTIAL and len(_BACK))
                    or (
                        next_tile_prefetch == NextTilePrefetch.NEXT_K_STEP
                        and not has_intra
                    )
                ):
                    # A wave must retire its LDS reads before signalling reuse.
                    rocdl.s_wait_dscnt(0)
                if const_expr(
                    has_intra and next_tile_prefetch == NextTilePrefetch.PARTIAL
                ):
                    _seed_row(buf, sbuf, ks + 1, b_out)
                elif const_expr(has_inter):
                    rocdl.sched_barrier(0)
                    if const_expr(use_cluster):  # noqa: SIM102
                        if nxt_cluster_sync:
                            cluster.cluster_barrier()
                    if const_expr(wmma_in_barrier):
                        if const_expr(barrier_wmma_info.start):
                            _mma_range(operands, 0, barrier_wmma_info.start)
                            rocdl.sched_barrier(0)
                        _split_fence(barrier_wmma_info, operands)
                        wmma_issued = barrier_wmma_info.stop
                    else:
                        pipeline_fence(outstanding=barrier_wmma_info.outstanding)
                        rocdl.sched_barrier(0)
                    if const_expr(
                        prefetch_kt is not None
                        and next_tile_prefetch == NextTilePrefetch.NEXT_K_STEP
                        and not read_b_before_refill
                    ):
                        issue(prefetch_kt % num_buffers, prefetch_kt)
                    refill_tile_index = (
                        prefetch_kt if const_expr(read_b_before_refill) else None
                    )
                    _seed_row(nxt_buf, nxt_sbuf, 0, 0, refill_tile_index)
                rocdl.sched_barrier(0)
                if const_expr(wmma_issued < n_acc):
                    _mma_range(operands, wmma_issued, n_acc)
                    rocdl.sched_barrier(0)

        # Quadrants completed before issuing the refill.
        QUAD_PREFETCH_AFTER = 1 if not is_mxscale and K_WS >= 2 else 2
        if const_expr(
            bmm_32x32
            and not fuse_quant_out
            and (
                (num_buffers == 2 and wmma_m_rep >= K_WS)
                or (num_buffers == 3 and n_acc == 64 and m_warp == n_warp == 2)
            )
        ):
            QUAD_PREFETCH_AFTER = 0

        def compute_ktile_quad(buf, sbuf, prefetch_kt, barrier_wmma_info):
            b_left = _load_b_half(buf, 0, 0)
            sb_k, sa_k = _load_scales(buf, sbuf, 0)
            for ks in range_constexpr(K_WS):
                nxt_ks = ks + 1 if const_expr(ks + 1 < K_WS) else None
                pf = ks == 0 and prefetch_kt is not None
                step_stop = _step_mma_stop(ks, barrier_wmma_info)
                a_top = [
                    _rmem(16, load_a(buf, wm, ks)) for wm in range_constexpr(HALF_M)
                ]

                if const_expr(is_mxscale):
                    rocdl.s_wait_dscnt(LDS_LOAD_B128 * (HALF_M + 2 * HALF_N))
                rocdl.sched_barrier(0)
                if const_expr(pf and QUAD_PREFETCH_AFTER == 0):
                    _issue_prefetch(prefetch_kt)
                _emit_block(0, 0, a_top, b_left, sa_k, sb_k, stop=step_stop)
                if const_expr(pf and QUAD_PREFETCH_AFTER == 1):
                    _issue_prefetch(prefetch_kt)
                a_bot = [
                    _rmem(16, load_a(buf, HALF_M + wm, ks))
                    for wm in range_constexpr(HALF_M)
                ]
                b_right = _load_b_half(buf, HALF_N, ks)
                if const_expr(is_mxscale):
                    rocdl.s_wait_dscnt(LDS_LOAD_B128 * (HALF_M + HALF_N))
                _emit_block(HALF_M, 0, a_bot, b_left, sa_k, sb_k, stop=step_stop)
                if const_expr(pf and QUAD_PREFETCH_AFTER == 2):
                    _issue_prefetch(prefetch_kt)
                if const_expr(nxt_ks is not None):
                    nxt_b_left = _load_b_half(buf, 0, nxt_ks)
                    nxt_sb_k, nxt_sa_k = _load_scales(buf, sbuf, nxt_ks)
                if const_expr(is_mxscale):
                    rocdl.s_wait_dscnt(
                        LDS_LOAD_B128 * HALF_N if const_expr(nxt_ks is None) else _BS_DS
                    )
                _emit_block(0, HALF_N, a_top, b_right, sa_k, sb_k, stop=step_stop)
                if const_expr(is_mxscale):
                    rocdl.s_wait_dscnt(0 if const_expr(nxt_ks is None) else _NXT_DS)
                _emit_block(HALF_M, HALF_N, a_bot, b_right, sa_k, sb_k, stop=step_stop)
                rocdl.sched_barrier(0)
                if const_expr(nxt_ks is not None):
                    b_left, sb_k, sa_k = nxt_b_left, nxt_sb_k, nxt_sa_k

            return a_top + a_bot, b_left + b_right, sa_k, sb_k

        def compute_ktile(buf, sbuf, prefetch_kt, barrier_wmma_info):
            if const_expr(use_quadrant):
                operands = compute_ktile_quad(buf, sbuf, prefetch_kt, barrier_wmma_info)
            else:
                operands = compute_ktile_row(buf, sbuf, prefetch_kt, barrier_wmma_info)
            if const_expr(barrier_wmma_info is not None):
                rocdl.s_wait_dscnt(0)
                rocdl.sched_barrier(0)
                _split_fence(barrier_wmma_info, operands)

        def issue_ptpc_scale_loads():
            def _make_scale_tiles(ptr, n_elems, lay):
                base = fx.recast_iter(
                    fx.PointerType.get(fx.Float32.ir_type, ptr.address_space), ptr
                )
                view = fx.Tensor(fx.make_view(base, fx.make_layout(n_elems, 1)))
                buf = fx.rocdl.make_buffer_tensor(
                    view, max_size=False, num_records_bytes=n_elems * 4
                )
                return fx.logical_divide(buf, lay)

            sa_lay, sb_lay = fx.make_layout(1, 1), fx.make_layout(4, 1)
            sa_tiles = _make_scale_tiles(arg_scale_a, i32_m, sa_lay)
            sb_tiles = _make_scale_tiles(arg_scale_b, i32_n, sb_lay)
            sa_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
            sb_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)

            def _issue(atom, tiles, lay, tile_idx):
                r = fx.make_rmem_tensor(lay, fx.Float32)
                fx.copy(atom, fx.slice(tiles, (None, tile_idx)), r)
                return r

            sa_r = [
                _issue(sa_atom, sa_tiles, sa_lay, blk_m + wmb + wm * 16 + lane16)
                for wm in range_constexpr(wmma_m_rep)
            ]
            col4 = bid_y * (tile_n // 4) + wave_n * (warp_tile_n // 4) + kgrp * 2
            sb_r = [
                (
                    _issue(sb_atom, sb_tiles, sb_lay, col4 + wn * 4),
                    _issue(sb_atom, sb_tiles, sb_lay, col4 + wn * 4 + 1),
                )
                for wn in range_constexpr(wmma_n_rep)
            ]
            return sa_r, sb_r

        def epilogue_apply_ptpc_scale(scale_regs):
            sa_r, sb_r = scale_regs
            accs = [c_frags[idx].load() for idx in range_constexpr(n_acc)]
            sa = [
                Vec.from_elements([sa_r[wm].load()[0]] * 8)
                for wm in range_constexpr(wmma_m_rep)
            ]
            sb = [
                sb_r[wn][0].load().shuffle(sb_r[wn][1].load(), list(range(8)))
                for wn in range_constexpr(wmma_n_rep)
            ]
            for wm in range_constexpr(wmma_m_rep):
                for wn in range_constexpr(wmma_n_rep):
                    idx = wm * wmma_n_rep + wn
                    accs[idx] = accs[idx] * sb[wn] * sa[wm]
            return accs

        def _make_barrier_wmma_info(outstanding):
            # Without prefetch, the fence covers the last WMMAs of this tile.
            # With prefetch, the remaining WMMAs overlap the next LDS reads.
            if const_expr(next_tile_prefetch == NextTilePrefetch.DISABLED):
                if const_expr(not wmma_in_barrier):
                    return None
                start = n_acc - wmma_in_barrier
            elif const_expr(
                next_tile_prefetch == NextTilePrefetch.NEXT_K_STEP
                and n_acc >= 32
                and wmma_in_barrier > wmma_n_rep
            ):
                # On tall wave tiles, retire one A row before the multi-row
                # split. The remaining rows still overlap the next LDS reads.
                start = wmma_n_rep
            else:
                start = 0
            return BarrierWmmaInfo(
                start=start, stop=start + wmma_in_barrier, outstanding=outstanding
            )

        if const_expr(next_tile_prefetch == NextTilePrefetch.PARTIAL or n_acc >= 24):
            rocdl.disable_xdl_arb_stall()
        if const_expr(preload):
            preload_scales()
        if const_expr(use_cluster):
            cluster.cluster_barrier()
        # NEXT_K_STEP refills the retired slot after its reuse fence. The
        # other modes issue earlier and need one free slot at tile entry.
        lead = (
            num_buffers
            if next_tile_prefetch == NextTilePrefetch.NEXT_K_STEP
            else num_buffers - 1
        )
        for i in range_constexpr(lead):
            issue(i, i)
        n_steady = K_TILES - lead
        scale_regs = None
        steady_barrier_wmma_info = _make_barrier_wmma_info(num_buffers - 2)

        if const_expr(next_tile_prefetch != NextTilePrefetch.DISABLED):
            first_tile_ptr = _buf_ptr(0)
            pipeline_fence(outstanding=lead - 1)
            _seed_row(
                _bidx(first_tile_ptr), _scale_buf(first_tile_ptr, fx.Int32(0)), 0, 0
            )
            for kt in range(n_steady):
                s = kt % num_buffers
                pbuf = _buf_ptr(s)
                nxt_kt = kt + 1
                nxt_pbuf = _buf_ptr(nxt_kt % num_buffers)
                compute_ktile_row_piped(
                    _bidx(pbuf),
                    _scale_buf(pbuf, kt),
                    kt + lead,
                    steady_barrier_wmma_info,
                    nxt_buf=_bidx(nxt_pbuf),
                    nxt_sbuf=_scale_buf(nxt_pbuf, nxt_kt),
                    nxt_cluster_sync=(kt % num_buffers) == (num_buffers - 1),
                )
            for j in range_constexpr(lead):
                kt = n_steady + j
                s = kt % num_buffers
                pbuf = _buf_ptr(s)
                has_more = const_expr(j + 1 < lead)
                nxt_kt = kt + 1
                nxt_pbuf = _buf_ptr(nxt_kt % num_buffers) if has_more else None
                if const_expr(not is_mxscale and not has_more):
                    scale_regs = issue_ptpc_scale_loads()
                compute_ktile_row_piped(
                    _bidx(pbuf),
                    _scale_buf(pbuf, kt),
                    None,
                    _make_barrier_wmma_info(lead - 2 - j) if has_more else None,
                    nxt_buf=_bidx(nxt_pbuf) if has_more else None,
                    nxt_sbuf=_scale_buf(nxt_pbuf, nxt_kt) if has_more else None,
                    nxt_cluster_sync=False,
                )
        else:
            # With no cross-tile reads, move only the next tile's fence to
            # the end of this one. The first tile has no preceding WMMA.
            if const_expr(wmma_in_barrier):
                pipeline_fence(outstanding=lead - 1)
            for kt in range(n_steady):
                pbuf = _buf_ptr(kt % num_buffers)
                buf = _bidx(pbuf)
                if const_expr(not wmma_in_barrier):
                    pipeline_fence(outstanding=lead - 1)
                compute_ktile(
                    buf, _scale_buf(pbuf, kt), kt + lead, steady_barrier_wmma_info
                )
                if const_expr(use_cluster) and kt % num_buffers == num_buffers - 1:
                    cluster.cluster_barrier()
            for j in range_constexpr(lead):
                kt = n_steady + j
                pbuf = _buf_ptr(kt % num_buffers)
                buf = _bidx(pbuf)
                if const_expr(not wmma_in_barrier):
                    pipeline_fence(outstanding=lead - 1 - j)
                if const_expr(not is_mxscale and j == lead - 1):
                    scale_regs = issue_ptpc_scale_loads()
                barrier_wmma_info = (
                    _make_barrier_wmma_info(lead - 2 - j)
                    if const_expr(j + 1 < lead)
                    else None
                )
                compute_ktile(buf, _scale_buf(pbuf, kt), None, barrier_wmma_info)

        accs = None
        if const_expr(is_mxscale):
            accs = [c_frags[idx].load() for idx in range_constexpr(n_acc)]
        pipeline_fence(outstanding=0, use_cluster=use_cluster)
        if const_expr(not is_mxscale):
            accs = epilogue_apply_ptpc_scale(scale_regs)
        c_base_ptr = base_ptr + C_OFF

        def _hand_lds_to_tdm():
            # Barrier that hands the staged epilogue bytes on. When a TDM store
            # reads them (tdm_c_out), flush the DS stores first; DS-load
            # readers need only the barrier.
            if const_expr(tdm_c_out):
                flush_lds_store(fx.Int32(_bidx(base_ptr)) + fx.Int32(wave) * 4)
            workgroup_barrier(use_cluster=False)

        def _stage_c_tile():
            # Write the [tile_m, tile_n] C tile to LDS as out_cls.
            for wm in range_constexpr(wmma_m_rep):
                row_rel = wmb + wm * 16 + lane16
                for wn in range_constexpr(wmma_n_rep):
                    col_rel = wnb + wn * 16 + kgrp * 8
                    h = accs[wm * wmma_n_rep + wn].to(out_cls)
                    fx.ptr_store(
                        h.bitcast(fx.Int8),
                        c_base_ptr + (row_rel * C_LDS_ROW + col_rel) * c_bytes,
                    )
            _hand_lds_to_tdm()

        if const_expr(fuse_quant_out):
            # Shared by the two group-32 MXFP8 quant epilogues below; both
            # emit e4m3 + the e8m0 ceil scale, bit-matching ATOM `quantize_fp8`
            # (amax floored at 1e-10, ceil_pow2(amax/448)).
            from aiter.ops.flydsl.kernels.quant_utils import (
                emit_cvt_scalef32_pk8_fp8_f32,
                emit_mxfp8_acc_pair_to_lds,
                emit_mxfp8_group32_scale,
                emit_mxfp8_scale_rows_store,
            )

            s8 = fx.recast_iter(fx.Int8, arg_scale_out_k)
            v2i32_ty = T.vec(2, T.i32)
            srow = ldc64 // 32  # scale row stride: output row width / 32

            def _store_e4m3_tile(lds8, gc8_base, c8_off, out_cols, c8_row):
                c8_tile = (tile_m, c8_row)
                gtC8 = _gv(gc8_base, c8_off, (mn_oob, out_cols), (ldc64, 1))
                atomC8, coordC8 = fx.rocdl.cdna5.make_tiled_tdm_atom(
                    fx.rocdl.TensorStore(),
                    gtC8,
                    fx.make_layout(c8_tile, (c8_row, 1)),
                    c8_tile,
                    num_warps=num_waves,
                )
                blkC8 = fx.zipped_divide(coordC8, c8_tile)[None, (0, None)]
                sC8 = _lv(lds8, (c8_tile, 1), ((c8_row, 1), tile_m * c8_row))
                tC8s, tC8g = fx.rocdl.cdna5.tdm_partition(
                    atomC8, wave, fx.make_layout(num_waves, 1), sC8, blkC8
                )
                fx.copy(atomC8, tC8s[None, 0], tC8g[None, 0])
                rocdl.s_wait_tensorcnt(0)

        if const_expr(fuse_quant_out and not fuse_act_mul):
            width_divisor = 2 if gate_up else 1
            GN = tile_n // (32 * width_divisor)
            n32_64 = fx.Int64(i32_n) // 32
            sbase_blk = (
                bz64 * n32_64 if const_expr(batched) else fx.Int64(0)
            ) + blk_n64 // (32 * width_divisor)

        if const_expr(fuse_act_mul):
            OUT_TN = tile_n // 2
            lds8 = fx.recast_iter(fx.Int8, c_base_ptr)
            gC8_base = fx.recast_iter(
                fx.PointerType.get(fx.Int8.ir_type, arg_c.address_space), arg_c
            )
            C8_ROW = OUT_TN + 16
            GN = OUT_TN // 32
            S8_OFF = tile_m * C8_ROW
            one = fx.Float32(1.0)
            neg_log2e = fx.Float32(-1.4426950408889634)
            if const_expr(act_clamp):
                lim = fx.Float32(act_limit)
                nlim = fx.Float32(-act_limit)

            def _act(g, u):
                if const_expr(act_clamp):
                    g = fx.Float32(fmin_f32(g, lim)).to(out_cls).to(fx.Float32)
                    u = fclamp_f32(u, nlim, lim)
                e = fx.Float32(rocdl.exp2(T.f32, _raw_f32(g * neg_log2e)))
                sig = fx.Float32(rocdl.rcp(T.f32, _raw_f32(one + e)))
                return fx.Float32(g * sig * u).to(out_cls).to(fx.Float32)

            if const_expr(acc_act_mul):
                for wm in range_constexpr(wmma_m_rep):
                    row_rel = wmb + wm * 16 + lane16
                    for blk in range_constexpr(wmma_n_rep // 4):
                        base_i = wm * wmma_n_rep + 4 * blk
                        hs = []
                        for j in range_constexpr(2):
                            g8 = accs[base_i + j].to(out_cls).to(fx.Float32)
                            u8 = accs[base_i + 2 + j].to(out_cls).to(fx.Float32)
                            hs.append(
                                Vec.from_elements(
                                    [_act(g8[t], u8[t]) for t in range_constexpr(8)],
                                    fx.Float32,
                                )
                            )
                        emit_mxfp8_acc_pair_to_lds(
                            hs[0],
                            hs[1],
                            out_cls,
                            lds8,
                            row_rel,
                            fx.Int64(wnb // 2 + blk * 32),
                            kgrp,
                            c8_row=C8_ROW,
                            s8_off=S8_OFF,
                            gn=GN,
                            wave=WAVE,
                        )
                _hand_lds_to_tdm()
                emit_mxfp8_scale_rows_store(
                    lds8,
                    s8,
                    tid,
                    mn_oob,
                    blk_m64,
                    srow,
                    blk_n64 // 64,
                    s8_off=S8_OFF,
                    gn=GN,
                    tile_m=tile_m,
                    block=block,
                )
                _store_e4m3_tile(
                    lds8, gC8_base, blk_m64 * ldc64 + blk_n64 // 2, OUT_TN, C8_ROW
                )
            else:
                _stage_c_tile()
                c8 = fx.recast_iter(fx.Int8, arg_c)
                lds_base_i32 = fx.Int32(_bidx(c_base_ptr))
                TOT_G = tile_m * GN
                G_STEP = block // 4
                sub = tid & 3
                g0 = tid >> 2
                for gi in range_constexpr((TOT_G + G_STEP - 1) // G_STEP):
                    gidx = g0 + gi * G_STEP
                    r = gidx // GN
                    blk = gidx % GN
                    in_tile = (
                        (gidx < TOT_G) if const_expr(TOT_G % G_STEP != 0) else True
                    )
                    if (r < mn_oob) and in_tile:
                        g_off = (r * C_LDS_ROW + blk * 64 + sub * 8) * c_bytes
                        u_off = g_off + 32 * c_bytes
                        g8 = (
                            fx.Vector(lds_load_b128_raw(lds_base_i32, g_off))
                            .bitcast(out_cls)
                            .to(fx.Float32)
                        )
                        u8 = (
                            fx.Vector(lds_load_b128_raw(lds_base_i32, u_off))
                            .bitcast(out_cls)
                            .to(fx.Float32)
                        )
                        hs = [_act(g8[t], u8[t]) for t in range_constexpr(8)]
                        amax = abs(hs[0])
                        for t in range_constexpr(1, 8):
                            amax = fx.maxnumf(amax, abs(hs[t]))
                        amax = fx.maxnumf(amax, fx.Float32(amax).shuffle_xor(1, WAVE))
                        amax = fx.maxnumf(amax, fx.Float32(amax).shuffle_xor(2, WAVE))
                        e8, scale_f32 = emit_mxfp8_group32_scale(amax)
                        src8 = Vec.from_elements(hs, fx.Float32)
                        packed = emit_cvt_scalef32_pk8_fp8_f32(
                            src8.ir_value(),
                            scale_f32,
                            v2i32_ty=v2i32_ty,
                            rocdl=rocdl,
                        )
                        row64 = blk_m64 + fx.Int64(r)
                        c_off = (
                            row64 * ldc64 + blk_n64 // 2 + fx.Int64(blk * 32 + sub * 8)
                        )
                        fx.ptr_store(
                            fx.Vector(packed).bitcast(fx.Int8),
                            fx.add_offset(c8, c_off),
                        )
                        if sub == 0:
                            s_off = row64 * srow + blk_n64 // 64 + fx.Int64(blk)
                            fx.ptr_store(
                                Vec.from_elements([fx.Uint8(e8)], fx.Int8),
                                fx.add_offset(s8, s_off),
                            )
        elif const_expr(not fuse_quant_out):
            _stage_c_tile()
            c_off_rt = blk_m64 * ldc64 + blk_n64
            if const_expr(batched):
                c_off_rt = c_off_rt + bz64 * fx.Int64(i32_n)
            if const_expr(split_k > 1):
                c_off_rt = c_off_rt + fx.Int64(bid_z) * fx.Int64(i32_m) * ldc64
            C_TILE = (tile_m, C_LDS_ROW)
            gtC = _gv(gC_base, c_off_rt, (mn_oob, tile_n), (ldc64, 1))
            atomC, coordC = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorStore(cache_modifier=c_cache_modifier),
                gtC,
                fx.make_layout(C_TILE, (C_LDS_ROW, 1)),
                C_TILE,
                num_warps=num_waves,
            )
            blkC = fx.zipped_divide(coordC, C_TILE)[None, (0, None)]
            sC = _lv(
                fx.recast_iter(out_cls, c_base_ptr),
                (C_TILE, 1),
                ((C_LDS_ROW, 1), tile_m * C_LDS_ROW),
            )
            tCs, tCg = fx.rocdl.cdna5.tdm_partition(
                atomC, wave, fx.make_layout(num_waves, 1), sC, blkC
            )
            fx.copy(atomC, tCs[None, 0], tCg[None, 0])
            rocdl.s_wait_tensorcnt(0)
        elif const_expr(acc_quant):
            # Quantize from the accumulators. A lane holds 8 consecutive
            # columns of one row per 16x16 tile (kgrp*8), so a 32-column group
            # is two adjacent tiles across lanes l and l^16 and its amax needs
            # only one shuffle_xor(16); the bf16 tile is not staged in LDS.
            # The values are rounded to the output dtype first, exactly as the
            # bf16 path stores them, so the codes match quantize_fp8 of that
            # output. The e4m3 and scale bytes still go through LDS (one
            # barrier) so the global writes are the tile's TDM store and one
            # small store per scale row. The per-group step and the scale-row
            # store are shared with the 256x256 compute kernel's epilogue.
            lds8 = fx.recast_iter(fx.Int8, c_base_ptr)
            gC8_base = fx.recast_iter(
                fx.PointerType.get(fx.Int8.ir_type, arg_c.address_space), arg_c
            )
            C8_ROW = tile_n + 16
            S8_OFF = tile_m * C8_ROW
            for wm in range_constexpr(wmma_m_rep):
                row_rel = wmb + wm * 16 + lane16
                for wp in range_constexpr(wmma_n_rep // 2):
                    emit_mxfp8_acc_pair_to_lds(
                        accs[wm * wmma_n_rep + 2 * wp],
                        accs[wm * wmma_n_rep + 2 * wp + 1],
                        out_cls,
                        lds8,
                        row_rel,
                        fx.Int64(wnb + wp * 32),
                        kgrp,
                        c8_row=C8_ROW,
                        s8_off=S8_OFF,
                        gn=GN,
                        wave=WAVE,
                    )
            _hand_lds_to_tdm()
            # Each thread copies whole scale rows (rows tid, tid + block, ...);
            # a row's GN bytes are contiguous in the row-major [M, (B*N)//32]
            # scale, so each row is one small store.
            emit_mxfp8_scale_rows_store(
                lds8,
                s8,
                tid,
                mn_oob,
                blk_m64,
                srow,
                sbase_blk,
                s8_off=S8_OFF,
                gn=GN,
                tile_m=tile_m,
                block=block,
            )
            c8_off = blk_m64 * ldc64 + blk_n64
            if const_expr(batched):
                c8_off = c8_off + bz64 * fx.Int64(i32_n)
            _store_e4m3_tile(lds8, gC8_base, c8_off, tile_n, C8_ROW)
        else:
            _stage_c_tile()
            # Group-32 MXFP8 quant epilogue. The whole [tile_m, tile_n] C tile
            # is already staged in LDS as bf16 (out_cls). One thread reads
            # 32 values or 32 interleaved gate/up pairs per output group.
            lds_bf = fx.recast_iter(out_cls, c_base_ptr)
            c8 = fx.recast_iter(fx.Int8, arg_c)
            if const_expr(c_cache_modifier):
                from aiter.ops.flydsl.kernels.buffer_ops import (
                    buffer_store,
                    create_buffer_resource_from_addr,
                )

                rsrc_c8 = create_buffer_resource_from_addr(fx.Int64(fx.ptrtoint(c8)))
                rsrc_s8 = create_buffer_resource_from_addr(fx.Int64(fx.ptrtoint(s8)))
            v2i32_ty = T.vec(2, T.i32)
            TOT = tile_m * GN
            GPT = (TOT + block - 1) // block
            cbase_blk = (
                bz64 * fx.Int64(i32_n) if const_expr(batched) else fx.Int64(0)
            ) + blk_n64 // width_divisor
            for gi in range_constexpr(GPT):
                gidx = fx.Int32(tid) + gi * block
                r = gidx // GN
                j = gidx % GN
                in_tile = (gidx < TOT) if const_expr(TOT % block != 0) else True
                if (r < mn_oob) and in_tile:
                    lrow = fx.Int64(r) * C_LDS_ROW + fx.Int64(j) * 32 * width_divisor
                    if const_expr(gate_up):
                        from aiter.ops.flydsl.kernels.act import (
                            silu_clamped_mul_batch,
                            silu_mul_batch,
                            swiglu_mul_batch,
                        )

                        gates = [
                            fx.Float32(fx.ptr_load(lds_bf + lrow + 2 * e))
                            for e in range_constexpr(32)
                        ]
                        ups = [
                            fx.Float32(fx.ptr_load(lds_bf + lrow + 2 * e + 1))
                            for e in range_constexpr(32)
                        ]
                        if const_expr(swiglu_oai):
                            # SwiGLU-OAI (MiniMax-M3.1, gpt-oss): gate upper-
                            # clamped, up clamped to +-limit, then
                            # gate * sigmoid(1.702 * gate) * (up + 1).
                            activated = swiglu_mul_batch(
                                gates, ups, fx.Float32(-swiglu_limit)
                            )
                        elif const_expr(swiglu_limit > 0):
                            activated = silu_clamped_mul_batch(
                                gates, ups, fx.Float32(-swiglu_limit)
                            )
                        else:
                            activated = silu_mul_batch(gates, ups)
                        # Match separate BF16 gate/up, SiLU, then MXFP8 quant.
                        vals = [v.to(fx.BFloat16).to(fx.Float32) for v in activated]
                    else:
                        vals = [
                            fx.Float32(fx.ptr_load(lds_bf + lrow + e))
                            for e in range_constexpr(32)
                        ]
                    amax = abs(vals[0])
                    for e in range_constexpr(1, 32):
                        amax = fx.maxnumf(amax, abs(vals[e]))
                    e8, scale_f32 = emit_mxfp8_group32_scale(amax)
                    row64 = blk_m64 + fx.Int64(r)
                    c_off = row64 * ldc64 + cbase_blk + fx.Int64(j) * 32
                    for q in range_constexpr(4):
                        src8 = Vec.from_elements(
                            [vals[q * 8 + t] for t in range_constexpr(8)],
                            fx.Float32,
                        )
                        packed = emit_cvt_scalef32_pk8_fp8_f32(
                            src8.ir_value(),
                            scale_f32,
                            v2i32_ty=v2i32_ty,
                            rocdl=rocdl,
                        )
                        if const_expr(c_cache_modifier):
                            buffer_store(
                                packed,
                                rsrc_c8,
                                fx.Int32(c_off + q * 8),
                                cache_modifier=c_cache_modifier,
                                offset_is_bytes=True,
                            )
                        else:
                            fx.ptr_store(
                                fx.Vector(packed).bitcast(fx.Int8),
                                fx.add_offset(c8, c_off + q * 8),
                            )
                    s_off = row64 * srow + sbase_blk + fx.Int64(j)
                    if const_expr(c_cache_modifier):
                        buffer_store(
                            fx.Int8(fx.Int32(e8)),
                            rsrc_s8,
                            fx.Int32(s_off),
                            cache_modifier=c_cache_modifier,
                            offset_is_bytes=True,
                        )
                    else:
                        fx.ptr_store(
                            Vec.from_elements([fx.Uint8(e8)], fx.Int8),
                            fx.add_offset(s8, s_off),
                        )

        if const_expr(inline_task):
            workgroup_barrier(use_cluster=False)

    return kernel_gemm_a8w8, block, kernel_name, {"arena": ARENA_B}


@flyc.jit
def launch_gemm_a8w8(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_scale_a: fx.Pointer,
    arg_scale_b: fx.Pointer,
    i32_m: fx.Int32,
    stream: fx.Stream,
    N: fx.Int32,
    K: fx.Int32,
    stride_ascale_k: fx.Int32,
    i32_lda: fx.Int32,
    i32_ldc: fx.Int32,
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    out_is_f16: Constexpr[int],
    num_buffers: Constexpr[int],
    cluster_m: Constexpr[int],
    cluster_n: Constexpr[int],
    is_mxscale: Constexpr[bool],
    block_size: Constexpr[int],
    split_k: Constexpr[int] = 1,
    batched: Constexpr[bool] = False,
    preload_ks: Constexpr[int] = 0,
    batch: fx.Int32 = 1,
    a_preshuffle: Constexpr[bool] = False,
    a_scale_preshuffled: Constexpr[bool] = False,
    b_scale_32x32: Constexpr[bool] = False,
    k_tail: Constexpr[bool] = False,
    arg_scale_out: fx.Pointer = _NULL_SCALE_PTR,
    fuse_quant_out: Constexpr[bool] = False,
    k_pipe: Constexpr[int] = 0,
    b_nt: Constexpr[bool] = False,
    gate_up: Constexpr[bool] = False,
    swiglu_limit: Constexpr[float] = 0.0,
    swiglu_oai: Constexpr[bool] = False,
    fuse_act_mul: Constexpr[bool] = False,
    act_limit: Constexpr[float] = 0.0,
    next_tile_prefetch: Constexpr[int] = None,
    wmma_in_barrier: Constexpr[int] = 0,
    n_major: Constexpr[bool] = False,
):
    kernel_gemm_a8w8, block, _, _ = build_gemm_a8w8_task(
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        m_warp=m_warp,
        n_warp=n_warp,
        out_is_f16=out_is_f16,
        num_buffers=num_buffers,
        cluster_m=cluster_m,
        cluster_n=cluster_n,
        is_mxscale=is_mxscale,
        block_size=block_size,
        split_k=split_k,
        batched=batched,
        preload_ks=preload_ks,
        a_preshuffle=a_preshuffle,
        a_scale_preshuffled=a_scale_preshuffled,
        b_scale_32x32=b_scale_32x32,
        k_tail=k_tail,
        fuse_quant_out=fuse_quant_out,
        k_pipe=k_pipe,
        b_nt=b_nt,
        gate_up=gate_up,
        swiglu_limit=swiglu_limit,
        swiglu_oai=swiglu_oai,
        fuse_act_mul=fuse_act_mul,
        act_limit=act_limit,
        next_tile_prefetch=next_tile_prefetch,
        wmma_in_barrier=wmma_in_barrier,
        n_major=n_major,
    )
    use_cluster = cluster_m > 1 or cluster_n > 1
    gx = (i32_m + (tile_m - 1)) // tile_m
    gy = (N + (tile_n - 1)) // tile_n
    if use_cluster:
        gx = ((gx + (cluster_m - 1)) // cluster_m) * cluster_m
    if n_major:
        gx, gy = gy, gx
    cluster_arg = (cluster_m, cluster_n, 1) if use_cluster else None
    kernel_gemm_a8w8(
        arg_c,
        arg_a,
        arg_b,
        arg_scale_a,
        arg_scale_b,
        i32_m,
        N,
        K,
        stride_ascale_k,
        i32_lda,
        i32_ldc,
        arg_scale_out if fuse_quant_out else arg_c,
        0,
        0,
        0,
        value_attrs={
            "rocdl.cluster_dims": f"{cluster_m},{cluster_n},1" if use_cluster else None
        },
    ).launch(
        grid=(gx, gy, batch if batched else split_k),  # batched pins split_k==1
        block=(block, 1, 1),
        stream=stream,
        cluster=cluster_arg,
    )


launch_gemm_a8w8.compile_hints["llvm_options"] = {
    "amdgpu-expert-scheduling-mode": True,
    "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
    "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
}
