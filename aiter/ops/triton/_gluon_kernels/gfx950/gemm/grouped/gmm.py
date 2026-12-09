# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gluon grouped GEMM kernels for gfx950 (CDNA4).

Three kernels for grouped GEMM with ragged M dimension:

* **fprop**: Y = X @ W^T per group.  Persistent, split-M double-buffered.
* **dgrad**: dX = dY @ W per group.  Persistent, split-M double-buffered.
* **wgrad**: dW[g] = dY[g]^T @ X[g] per group.  Persistent, triple-buffered.

Ported from TLX kernels to Gluon primitives.
"""

from __future__ import annotations

from functools import cache

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async_copy

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir
from aiter.ops.triton.utils.device_info import get_num_xcds

# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


@cache
def _get_gmm_config(config_name: str) -> dict:
    cfg_dir = resolve_config_dir("gmm", config_name, backend="gluon")
    cfg = load_config_json(f"{cfg_dir}/DEFAULT.json")
    return cfg["any"]


def _fprop_config() -> dict:
    return _get_gmm_config("GMM-FPROP")


def _dgrad_config() -> dict:
    return _get_gmm_config("GMM-DGRAD")


def _wgrad_config() -> dict:
    return _get_gmm_config("GMM-WGRAD")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


@cache
def _num_cus() -> int:
    return torch.cuda.get_device_properties("cuda").multi_processor_count


@gluon.jit
def _l2_tile_swizzle(
    tile_in_group,
    n_rows,
    n_cols,
    num_tiles,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    L2_WINDOW: gl.constexpr,
    XCD_CHUNK: gl.constexpr,
):
    """Map a flat tile index to (tile_m, tile_n)."""
    if L2_WINDOW > 0:
        blocks_per_cycle = NUM_XCDS * XCD_CHUNK
        limit = (num_tiles // blocks_per_cycle) * blocks_per_cycle
        if tile_in_group < limit:
            xcd = tile_in_group % NUM_XCDS
            local = tile_in_group // NUM_XCDS
            chunk_idx = local // XCD_CHUNK
            pos = local % XCD_CHUNK
            xy = chunk_idx * blocks_per_cycle + xcd * XCD_CHUNK + pos
        else:
            xy = tile_in_group
        tid_per_win = L2_WINDOW * n_cols
        win_group = xy // tid_per_win
        first_m = win_group * L2_WINDOW
        win_h = min(n_rows - first_m, L2_WINDOW)
        l_in = xy % tid_per_win
        tile_m = first_m + (l_in % win_h)
        tile_n = l_in // win_h
    elif GROUP_SIZE_M == 1:
        tile_m = tile_in_group // n_cols
        tile_n = tile_in_group % n_cols
    else:
        num_pid_in_group = GROUP_SIZE_M * n_cols
        group_id = tile_in_group // num_pid_in_group
        first_m = group_id * GROUP_SIZE_M
        gsize = min(n_rows - first_m, GROUP_SIZE_M)
        tile_m = first_m + (tile_in_group % num_pid_in_group) % gsize
        tile_n = (tile_in_group % num_pid_in_group) // gsize
    return tile_m, tile_n


# ===========================================================================
# Fprop: Y = X @ W^T per group
# ===========================================================================

_gmm_fprop_kernel_repr = make_kernel_repr(
    "_gmm_fprop_gfx950_kernel",
    [
        "G",
        "N",
        "K",
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "BLOCK_SIZE_K",
        "NBUF",
        "num_warps",
    ],
)


@gluon.jit(repr=_gmm_fprop_kernel_repr)
def _gmm_fprop_gfx950_kernel(
    x_ptr,  # [GM, K]  bf16
    w_ptr,  # [G, N, K] bf16
    y_ptr,  # [GM, N]  bf16
    group_sizes_ptr,  # [G] int32
    G: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    NUM_CUS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    BLOCK_SIZE_M: gl.constexpr,
    BLOCK_SIZE_N: gl.constexpr,
    BLOCK_SIZE_K: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    NBUF: gl.constexpr,
):
    pid = gl.program_id(axis=0)
    Mg = gl.load(group_sizes_ptr).to(gl.int32)

    if NUM_XCDS != 1 and NUM_CUS % NUM_XCDS == 0:
        pids_per_xcd = NUM_CUS // NUM_XCDS
        pid = (pid % NUM_XCDS) * pids_per_xcd + (pid // NUM_XCDS)

    stride_xm: gl.constexpr = K
    stride_xk: gl.constexpr = 1
    stride_wg: gl.constexpr = N * K
    stride_wn: gl.constexpr = K
    stride_wk: gl.constexpr = 1
    stride_ym: gl.constexpr = N
    stride_yn: gl.constexpr = 1

    HALF_M: gl.constexpr = BLOCK_SIZE_M // 2
    num_n_tiles = gl.cdiv(N, BLOCK_SIZE_N)
    num_k_tiles = gl.cdiv(K, BLOCK_SIZE_K)

    # ---- MFMA + operand layouts ----
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[2, 4],
    )
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0,
        parent=mfma_layout,
        k_width=8,
    )
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1,
        parent=mfma_layout,
        k_width=8,
    )

    # Global-load layouts (from reference TTGIR).
    # A (X): [HALF_M, BK], #blocked from TTGIR
    gload_a: gl.constexpr = gl.BlockedLayout(
        [1, 8],
        [8, 8],
        [8, 1],
        [1, 0],
    )
    # B (W transposed): [BK, BN], #linear from TTGIR
    gload_b: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [0, 8], [0, 128]],
        lane_bases=[[8, 0], [16, 0], [32, 0], [0, 16], [0, 32], [0, 64]],
        warp_bases=[[0, 1], [0, 2], [0, 4]],
        block_bases=[],
        shape=[BLOCK_SIZE_K, BLOCK_SIZE_N],
    )

    # Padded shared memory layouts (from reference TTGIR).
    # #shared: identity padded for A (minimal padding to fit LDS budget)
    shared_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[16384, 16]],
        [HALF_M, BLOCK_SIZE_K],
        [1, 0],
    )
    # #shared1: custom padded for B (offset bases from TTGIR)
    shared_b: gl.constexpr = gl.PaddedSharedLayout(
        [[512, 16]],
        [
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
            [16, 0],
            [32, 0],
            [0, 16],
            [0, 32],
            [0, 64],
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 128],
        ],
        [],
        [BLOCK_SIZE_K, BLOCK_SIZE_N],
    )

    # Pre-compute offset templates for async copies.
    # A: [HALF_M, BK] from X
    am_layout: gl.constexpr = gl.SliceLayout(1, gload_a)
    ak_layout: gl.constexpr = gl.SliceLayout(0, gload_a)
    offs_m_top = gl.arange(0, HALF_M, layout=am_layout)
    offs_k = gl.arange(0, BLOCK_SIZE_K, layout=ak_layout)
    at_off = (offs_m_top[:, None] * stride_xm + offs_k[None, :] * stride_xk).to(
        gl.int32
    )

    # B: [BK, BN] from W (read transposed for Y = X @ W^T).
    # SliceLayout(1) keeps dim 0 (BK=64), SliceLayout(0) keeps dim 1 (BN=256).
    bk_layout: gl.constexpr = gl.SliceLayout(1, gload_b)
    bn_layout: gl.constexpr = gl.SliceLayout(0, gload_b)
    offs_bk = gl.arange(0, BLOCK_SIZE_K, layout=bk_layout)
    offs_bn = gl.arange(0, BLOCK_SIZE_N, layout=bn_layout)
    b_off = (offs_bk[:, None] * stride_wk + offs_bn[None, :] * stride_wn).to(gl.int32)

    # Store layout for [64, BN] slices (#linear1 from TTGIR).
    store_layout: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 64], [0, 128], [32, 0]],
        lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 8], [64, 0]],
        warp_bases=[[0, 16], [0, 32], [16, 0]],
        block_bases=[],
        shape=[64, BLOCK_SIZE_N],
    )

    tile_idx = pid
    last_problem_end = 0
    row_start = 0

    for g in range(G):
        Mg_next = gl.load(group_sizes_ptr + min(g + 1, G - 1)).to(gl.int32)
        num_m_tiles = gl.cdiv(Mg, BLOCK_SIZE_M)
        num_tiles = num_m_tiles * num_n_tiles

        while tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
            tile_in_group = tile_idx - last_problem_end
            tile_m, tile_n = _l2_tile_swizzle(
                tile_in_group,
                num_m_tiles,
                num_n_tiles,
                num_tiles,
                NUM_XCDS,
                GROUP_SIZE_M,
                0,  # L2_WINDOW=0 for fprop
                1,  # XCD_CHUNK=1
            )

            # Allocate LDS inside the loop to scope lifetime.
            smemA_top = gl.allocate_shared_memory(
                x_ptr.type.element_ty,
                [NBUF, HALF_M, BLOCK_SIZE_K],
                shared_a,
            )
            smemA_bot = gl.allocate_shared_memory(
                x_ptr.type.element_ty,
                [NBUF, HALF_M, BLOCK_SIZE_K],
                shared_a,
            )
            smemB = gl.allocate_shared_memory(
                w_ptr.type.element_ty,
                [NBUF, BLOCK_SIZE_K, BLOCK_SIZE_N],
                shared_b,
            )

            m_block = row_start + tile_m * BLOCK_SIZE_M
            at_base = x_ptr + m_block.to(gl.int64) * stride_xm
            ab_base = x_ptr + (m_block + HALF_M).to(gl.int64) * stride_xm
            w_g = w_ptr + g.to(gl.int64) * stride_wg
            b_base = w_g + (tile_n * BLOCK_SIZE_N).to(gl.int64) * stride_wn

            at_mask = (tile_m * BLOCK_SIZE_M + offs_m_top)[:, None] < Mg
            ab_mask = (tile_m * BLOCK_SIZE_M + HALF_M + offs_m_top)[:, None] < Mg

            acc_top = gl.zeros((HALF_M, BLOCK_SIZE_N), gl.float32, mfma_layout)
            acc_bot = gl.zeros((HALF_M, BLOCK_SIZE_N), gl.float32, mfma_layout)

            # ---- Prologue: load buffers 0 and 1 ----
            # Group 0: B[0]
            cdna4_async_copy.buffer_load_to_shared(
                smemB.index(0),
                b_base,
                b_off,
            )
            cdna4_async_copy.commit_group()
            # Group 1: A_top[0]
            cdna4_async_copy.buffer_load_to_shared(
                smemA_top.index(0),
                at_base,
                at_off,
                mask=at_mask,
            )
            cdna4_async_copy.commit_group()
            # Group 2: A_bot[0]
            cdna4_async_copy.buffer_load_to_shared(
                smemA_bot.index(0),
                ab_base,
                at_off,
                mask=ab_mask,
            )
            cdna4_async_copy.commit_group()
            b_base += BLOCK_SIZE_K * stride_wk
            at_base += BLOCK_SIZE_K * stride_xk
            ab_base += BLOCK_SIZE_K * stride_xk

            # Group 3: B[1]
            cdna4_async_copy.buffer_load_to_shared(
                smemB.index(1),
                b_base,
                b_off,
            )
            cdna4_async_copy.commit_group()
            # Group 4: A_top[1]
            cdna4_async_copy.buffer_load_to_shared(
                smemA_top.index(1),
                at_base,
                at_off,
                mask=at_mask,
            )
            cdna4_async_copy.commit_group()
            b_base += BLOCK_SIZE_K * stride_wk
            at_base += BLOCK_SIZE_K * stride_xk

            cdna4_async_copy.wait_group(3)

            # ---- Main loop: double-buffered split-M pipeline ----
            for ki in range(0, num_k_tiles - 2):
                cur = ki % 2
                oth = 1 - cur

                # Phase 1: prefetch A_bot[oth], consume A_top[cur] + B[cur]
                with gl.amd.warp_pipeline_stage("mem_top", priority=3):
                    cdna4_async_copy.buffer_load_to_shared(
                        smemA_bot.index(oth),
                        ab_base,
                        at_off,
                        mask=ab_mask,
                    )
                    cdna4_async_copy.commit_group()
                    ab_base += BLOCK_SIZE_K * stride_xk

                cdna4_async_copy.wait_group(3)
                with gl.amd.warp_pipeline_stage("prep_top", priority=0):
                    at_cur = smemA_top.index(cur).load(dot_a_layout)
                    b_cur = smemB.index(cur).load(dot_b_layout)

                gl.barrier()
                with gl.amd.warp_pipeline_stage("dot_top"):
                    acc_top = gl.amd.cdna4.mfma(at_cur, b_cur, acc_top)
                gl.barrier()

                # Phase 2: prefetch A_top[cur] + B[cur], consume A_bot[cur]
                with gl.amd.warp_pipeline_stage("mem_bot", priority=3):
                    cdna4_async_copy.buffer_load_to_shared(
                        smemA_top.index(cur),
                        at_base,
                        at_off,
                        mask=at_mask,
                    )
                    cdna4_async_copy.commit_group()
                    cdna4_async_copy.buffer_load_to_shared(
                        smemB.index(cur),
                        b_base,
                        b_off,
                    )
                    cdna4_async_copy.commit_group()
                    b_base += BLOCK_SIZE_K * stride_wk
                    at_base += BLOCK_SIZE_K * stride_xk

                cdna4_async_copy.wait_group(3)
                with gl.amd.warp_pipeline_stage("prep_bot", priority=0):
                    ab_cur = smemA_bot.index(cur).load(dot_a_layout)

                gl.barrier()
                with gl.amd.warp_pipeline_stage("dot_bot"):
                    acc_bot = gl.amd.cdna4.mfma(ab_cur, b_cur, acc_bot)
                gl.barrier()

            # ---- Epilogue: drain last 2 tiles ----
            ce = (num_k_tiles - 2) % 2
            oe = 1 - ce
            c_dtype = y_ptr.type.element_ty

            # Epilogue tile num_k_tiles-2
            with gl.amd.warp_pipeline_stage("ep0_load"):
                cdna4_async_copy.buffer_load_to_shared(
                    smemA_bot.index(oe),
                    ab_base,
                    at_off,
                    mask=ab_mask,
                )
                cdna4_async_copy.commit_group()

            at_cur = smemA_top.index(ce).load(dot_a_layout)
            b_cur = smemB.index(ce).load(dot_b_layout)
            cdna4_async_copy.wait_group(3)

            gl.barrier()
            acc_top = gl.amd.cdna4.mfma(at_cur, b_cur, acc_top)
            gl.barrier()

            ab_cur = smemA_bot.index(ce).load(dot_a_layout)
            cdna4_async_copy.wait_group(1)

            gl.barrier()
            acc_bot = gl.amd.cdna4.mfma(ab_cur, b_cur, acc_bot)
            gl.barrier()

            # Epilogue tile num_k_tiles-1
            at_cur = smemA_top.index(oe).load(dot_a_layout)
            b_cur = smemB.index(oe).load(dot_b_layout)
            cdna4_async_copy.wait_group(0)

            gl.barrier()
            acc_top = gl.amd.cdna4.mfma(at_cur, b_cur, acc_top)
            gl.barrier()

            ab_cur = smemA_bot.index(oe).load(dot_a_layout)

            gl.barrier()
            acc_bot = gl.amd.cdna4.mfma(ab_cur, b_cur, acc_bot)
            gl.barrier()

            # ---- Store Y ----
            # Use the wgrad store layout (compatible with SliceLayout) for
            # the offset and mask aranges.
            wgrad_store: gl.constexpr = gl.DistributedLinearLayout(
                reg_bases=[[0, 1], [0, 2], [8, 0], [16, 0], [32, 0]],
                lane_bases=[[0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [0, 128]],
                warp_bases=[[1, 0], [2, 0], [4, 0]],
                block_bases=[],
                shape=[64, BLOCK_SIZE_N],
            )
            ws_n: gl.constexpr = gl.SliceLayout(1, wgrad_store)
            ws_k: gl.constexpr = gl.SliceLayout(0, wgrad_store)
            rn = gl.arange(0, 64, layout=ws_n)
            rk = gl.arange(0, BLOCK_SIZE_N, layout=ws_k)
            part_off = (rn[:, None] * stride_ym + rk[None, :] * stride_yn).to(gl.int32)

            # Top half
            y_base_t = (
                y_ptr
                + m_block.to(gl.int64) * stride_ym
                + (tile_n * BLOCK_SIZE_N).to(gl.int64) * stride_yn
            )
            for part_i in gl.static_range(0, HALF_M, 64):
                part_c = gl.amd.slice(acc_top, [64, BLOCK_SIZE_N], [part_i, 0])
                part_c = gl.convert_layout(part_c.to(c_dtype), wgrad_store)
                m_valid = (tile_m * BLOCK_SIZE_M + part_i + rn) < Mg
                gl.amd.cdna4.buffer_store(
                    part_c,
                    y_base_t,
                    offsets=part_off,
                    mask=m_valid[:, None],
                )
                y_base_t = y_base_t + 64 * stride_ym

            # Bottom half
            y_base_b = (
                y_ptr
                + (m_block + HALF_M).to(gl.int64) * stride_ym
                + (tile_n * BLOCK_SIZE_N).to(gl.int64) * stride_yn
            )
            for part_i in gl.static_range(0, HALF_M, 64):
                part_c = gl.amd.slice(acc_bot, [64, BLOCK_SIZE_N], [part_i, 0])
                part_c = gl.convert_layout(part_c.to(c_dtype), wgrad_store)
                m_valid = (tile_m * BLOCK_SIZE_M + HALF_M + part_i + rn) < Mg
                gl.amd.cdna4.buffer_store(
                    part_c,
                    y_base_b,
                    offsets=part_off,
                    mask=m_valid[:, None],
                )
                y_base_b = y_base_b + 64 * stride_ym

            tile_idx += NUM_CUS

        last_problem_end = last_problem_end + num_tiles
        row_start = row_start + Mg
        Mg = Mg_next


def gmm_fprop(
    x: torch.Tensor,  # [GM, K]  bf16
    w: torch.Tensor,  # [G, N, K] bf16
    group_sizes: torch.Tensor,  # [G] int32
    *,
    y: torch.Tensor | None = None,  # [GM, N]
    num_cus: int | None = None,
) -> torch.Tensor:
    """Forward grouped GEMM: Y = X @ W^T per group.

    Args:
        x: input activations, shape [GM, K], bf16, contiguous.
        w: weight tensor, shape [G, N, K], bf16, contiguous.
        group_sizes: rows per group, shape [G], int32. Sum equals GM.
        y: output tensor, shape [GM, N]. Allocated if None.
        num_cus: number of CUs (auto-detected if None).

    Returns:
        y [GM, N] bf16.

    Limits:
        N must be a multiple of 256. K must be a multiple of 64.
        K // 64 must be at least 2.
    """
    cfg = _fprop_config()
    bm = cfg["BLOCK_SIZE_M"]
    bn = cfg["BLOCK_SIZE_N"]
    bk = cfg["BLOCK_SIZE_K"]

    assert x.ndim == 2 and w.ndim == 3, "x must be [GM, K], w must be [G, N, K]"
    GM, K = x.shape
    G, N, K_w = w.shape
    assert K == K_w, f"K mismatch: x K={K} vs w K={K_w}"
    assert group_sizes.shape == (G,), f"group_sizes must be [G={G}]"
    assert x.stride(0) == K and x.stride(1) == 1, "x must be contiguous [GM, K]"
    assert (
        w.stride(0) == N * K and w.stride(1) == K and w.stride(2) == 1
    ), "w must be contiguous [G, N, K]"
    assert N % bn == 0, f"N={N} must be a multiple of {bn}"
    assert K % bk == 0, f"K={K} must be a multiple of {bk}"
    assert K // bk >= 2, f"need >= 2 K-tiles for the split-M epilogue (K={K}, BK={bk})"

    if y is None:
        y = torch.empty((GM, N), device=x.device, dtype=x.dtype)
    assert y.shape == (GM, N)
    assert y.stride(0) == N and y.stride(1) == 1, "y must be contiguous [GM, N]"

    if num_cus is None:
        num_cus = _num_cus()
    grid = (num_cus,)

    _gmm_fprop_gfx950_kernel[grid](
        x_ptr=x,
        w_ptr=w,
        y_ptr=y,
        group_sizes_ptr=group_sizes,
        G=G,
        N=N,
        K=K,
        NUM_CUS=num_cus,
        GROUP_SIZE_M=cfg["GROUP_SIZE_M"],
        BLOCK_SIZE_M=bm,
        BLOCK_SIZE_N=bn,
        BLOCK_SIZE_K=bk,
        NUM_XCDS=get_num_xcds(),
        NBUF=cfg["NBUF"],
        num_warps=cfg["num_warps"],
        llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"),),
    )
    return y


# ===========================================================================
# Dgrad: dX = dY @ W per group
# ===========================================================================

_gmm_dgrad_kernel_repr = make_kernel_repr(
    "_gmm_dgrad_gfx950_kernel",
    [
        "G",
        "N",
        "K",
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "BLOCK_SIZE_K",
        "NBUF",
        "num_warps",
    ],
)


@gluon.jit(repr=_gmm_dgrad_kernel_repr)
def _gmm_dgrad_gfx950_kernel(
    dy_ptr,  # [GM, N]  bf16
    w_ptr,  # [G, N, K] bf16
    dx_ptr,  # [GM, K]  bf16
    group_sizes_ptr,  # [G] int32
    G: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    NUM_CUS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    BLOCK_SIZE_M: gl.constexpr,
    BLOCK_SIZE_N: gl.constexpr,
    BLOCK_SIZE_K: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    NBUF: gl.constexpr,
):
    pid = gl.program_id(axis=0)
    Mg = gl.load(group_sizes_ptr).to(gl.int32)

    if NUM_XCDS != 1 and NUM_CUS % NUM_XCDS == 0:
        pids_per_xcd = NUM_CUS // NUM_XCDS
        pid = (pid % NUM_XCDS) * pids_per_xcd + (pid // NUM_XCDS)

    stride_dym: gl.constexpr = N
    stride_dyn: gl.constexpr = 1
    stride_wg: gl.constexpr = N * K
    stride_wn: gl.constexpr = K
    stride_wk: gl.constexpr = 1
    stride_dxm: gl.constexpr = K
    stride_dxk: gl.constexpr = 1

    HALF_M: gl.constexpr = BLOCK_SIZE_M // 2
    # Output tiles cover K, contraction is over N.
    num_n_tiles = gl.cdiv(K, BLOCK_SIZE_N)
    num_k_tiles = gl.cdiv(N, BLOCK_SIZE_K)

    # ---- MFMA + operand layouts ----
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[2, 4],
    )
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0,
        parent=mfma_layout,
        k_width=8,
    )
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1,
        parent=mfma_layout,
        k_width=8,
    )

    # Global-load layouts (from reference TTGIR).
    # A (dY): [HALF_M, BK], #blocked
    gload_a: gl.constexpr = gl.BlockedLayout(
        [1, 8],
        [8, 8],
        [8, 1],
        [1, 0],
    )
    # B (W natural): [BK, BN], DistributedLinearLayout equivalent to #blocked1
    # with surjective coverage of [64, 256].
    # dim0=64 (N contraction): 2 reg + 1 lane + 3 warp = 6 bits
    # dim1=256 (K output): 3 reg + 5 lane = 8 bits
    gload_b: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [16, 0], [32, 0]],
        lane_bases=[[0, 8], [0, 16], [0, 32], [0, 64], [0, 128], [1, 0]],
        warp_bases=[[2, 0], [4, 0], [8, 0]],
        block_bases=[],
        shape=[BLOCK_SIZE_K, BLOCK_SIZE_N],
    )

    # Padded shared memory layouts (from reference TTGIR).
    shared_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]],
        [HALF_M, BLOCK_SIZE_K],
        [1, 0],
    )
    # #shared1 from TTGIR: identity padded order=[1,0] shape=[64,256]
    shared_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]],
        [BLOCK_SIZE_K, BLOCK_SIZE_N],
        [1, 0],
    )

    # Pre-compute offset templates for async copies.
    # A (dY): [HALF_M, BK], contraction along N (dim 1).
    am_layout: gl.constexpr = gl.SliceLayout(1, gload_a)
    ak_layout: gl.constexpr = gl.SliceLayout(0, gload_a)
    offs_m_top = gl.arange(0, HALF_M, layout=am_layout)
    offs_k = gl.arange(0, BLOCK_SIZE_K, layout=ak_layout)
    at_off = (offs_m_top[:, None] * stride_dym + offs_k[None, :] * stride_dyn).to(
        gl.int32
    )

    # B (W): [BK, BN], contraction over N (dim 0), output K (dim 1).
    # offs_bn (dim 0, BK=64): expand_dims(axis=1) → needs SliceLayout(1)
    # offs_bk (dim 1, BN=256): expand_dims(axis=0) → needs SliceLayout(0)
    bn_layout: gl.constexpr = gl.SliceLayout(1, gload_b)
    bk_layout: gl.constexpr = gl.SliceLayout(0, gload_b)
    offs_bn = gl.arange(0, BLOCK_SIZE_K, layout=bn_layout)
    offs_bk = gl.arange(0, BLOCK_SIZE_N, layout=bk_layout)
    b_off = (offs_bn[:, None] * stride_wn + offs_bk[None, :] * stride_wk).to(gl.int32)

    # Store layout for [64, BN] slices (#linear from TTGIR).
    tile_idx = pid
    last_problem_end = 0
    row_start = 0

    for g in range(G):
        Mg_next = gl.load(group_sizes_ptr + min(g + 1, G - 1)).to(gl.int32)
        num_m_tiles = gl.cdiv(Mg, BLOCK_SIZE_M)
        num_tiles = num_m_tiles * num_n_tiles

        while tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
            tile_in_group = tile_idx - last_problem_end
            tile_m, tile_n = _l2_tile_swizzle(
                tile_in_group,
                num_m_tiles,
                num_n_tiles,
                num_tiles,
                NUM_XCDS,
                GROUP_SIZE_M,
                0,  # L2_WINDOW=0 for dgrad
                1,  # XCD_CHUNK=1
            )

            # Allocate LDS inside the loop to scope lifetime.
            smemA_top = gl.allocate_shared_memory(
                dy_ptr.type.element_ty,
                [NBUF, HALF_M, BLOCK_SIZE_K],
                shared_a,
            )
            smemA_bot = gl.allocate_shared_memory(
                dy_ptr.type.element_ty,
                [NBUF, HALF_M, BLOCK_SIZE_K],
                shared_a,
            )
            smemB = gl.allocate_shared_memory(
                w_ptr.type.element_ty,
                [NBUF, BLOCK_SIZE_K, BLOCK_SIZE_N],
                shared_b,
            )

            m_block = row_start + tile_m * BLOCK_SIZE_M
            # A (dY): base pointer, contraction advances along N (dim 1)
            at_base = dy_ptr + m_block.to(gl.int64) * stride_dym
            ab_base = dy_ptr + (m_block + HALF_M).to(gl.int64) * stride_dym
            # B (W): base pointer at K output offset
            w_g = w_ptr + g.to(gl.int64) * stride_wg
            b_base = w_g + (tile_n * BLOCK_SIZE_N).to(gl.int64) * stride_wk

            at_mask = (tile_m * BLOCK_SIZE_M + offs_m_top)[:, None] < Mg
            ab_mask = (tile_m * BLOCK_SIZE_M + HALF_M + offs_m_top)[:, None] < Mg

            acc_top = gl.zeros((HALF_M, BLOCK_SIZE_N), gl.float32, mfma_layout)
            acc_bot = gl.zeros((HALF_M, BLOCK_SIZE_N), gl.float32, mfma_layout)

            # ---- Prologue: load buffers 0 and 1 ----
            cdna4_async_copy.buffer_load_to_shared(
                smemB.index(0),
                b_base,
                b_off,
            )
            cdna4_async_copy.commit_group()
            cdna4_async_copy.buffer_load_to_shared(
                smemA_top.index(0),
                at_base,
                at_off,
                mask=at_mask,
            )
            cdna4_async_copy.commit_group()
            cdna4_async_copy.buffer_load_to_shared(
                smemA_bot.index(0),
                ab_base,
                at_off,
                mask=ab_mask,
            )
            cdna4_async_copy.commit_group()
            # Advance along N contraction
            b_base += BLOCK_SIZE_K * stride_wn
            at_base += BLOCK_SIZE_K * stride_dyn
            ab_base += BLOCK_SIZE_K * stride_dyn

            cdna4_async_copy.buffer_load_to_shared(
                smemB.index(1),
                b_base,
                b_off,
            )
            cdna4_async_copy.commit_group()
            cdna4_async_copy.buffer_load_to_shared(
                smemA_top.index(1),
                at_base,
                at_off,
                mask=at_mask,
            )
            cdna4_async_copy.commit_group()
            b_base += BLOCK_SIZE_K * stride_wn
            at_base += BLOCK_SIZE_K * stride_dyn

            cdna4_async_copy.wait_group(3)

            # ---- Main loop: double-buffered split-M pipeline ----
            for ki in range(0, num_k_tiles - 2):
                cur = ki % 2
                oth = 1 - cur

                with gl.amd.warp_pipeline_stage("mem_top", priority=3):
                    cdna4_async_copy.buffer_load_to_shared(
                        smemA_bot.index(oth),
                        ab_base,
                        at_off,
                        mask=ab_mask,
                    )
                    cdna4_async_copy.commit_group()
                    ab_base += BLOCK_SIZE_K * stride_dyn

                cdna4_async_copy.wait_group(3)
                with gl.amd.warp_pipeline_stage("prep_top", priority=0):
                    at_cur = smemA_top.index(cur).load(dot_a_layout)
                    b_cur = smemB.index(cur).load(dot_b_layout)

                gl.barrier()
                with gl.amd.warp_pipeline_stage("dot_top"):
                    acc_top = gl.amd.cdna4.mfma(at_cur, b_cur, acc_top)
                gl.barrier()

                with gl.amd.warp_pipeline_stage("mem_bot", priority=3):
                    cdna4_async_copy.buffer_load_to_shared(
                        smemA_top.index(cur),
                        at_base,
                        at_off,
                        mask=at_mask,
                    )
                    cdna4_async_copy.commit_group()
                    cdna4_async_copy.buffer_load_to_shared(
                        smemB.index(cur),
                        b_base,
                        b_off,
                    )
                    cdna4_async_copy.commit_group()
                    b_base += BLOCK_SIZE_K * stride_wn
                    at_base += BLOCK_SIZE_K * stride_dyn

                cdna4_async_copy.wait_group(3)
                with gl.amd.warp_pipeline_stage("prep_bot", priority=0):
                    ab_cur = smemA_bot.index(cur).load(dot_a_layout)

                gl.barrier()
                with gl.amd.warp_pipeline_stage("dot_bot"):
                    acc_bot = gl.amd.cdna4.mfma(ab_cur, b_cur, acc_bot)
                gl.barrier()

            # ---- Epilogue: drain last 2 tiles ----
            ce = (num_k_tiles - 2) % 2
            oe = 1 - ce
            c_dtype = dx_ptr.type.element_ty

            with gl.amd.warp_pipeline_stage("ep0_load"):
                cdna4_async_copy.buffer_load_to_shared(
                    smemA_bot.index(oe),
                    ab_base,
                    at_off,
                    mask=ab_mask,
                )
                cdna4_async_copy.commit_group()

            at_cur = smemA_top.index(ce).load(dot_a_layout)
            b_cur = smemB.index(ce).load(dot_b_layout)
            cdna4_async_copy.wait_group(3)

            gl.barrier()
            acc_top = gl.amd.cdna4.mfma(at_cur, b_cur, acc_top)
            gl.barrier()

            ab_cur = smemA_bot.index(ce).load(dot_a_layout)
            cdna4_async_copy.wait_group(1)

            gl.barrier()
            acc_bot = gl.amd.cdna4.mfma(ab_cur, b_cur, acc_bot)
            gl.barrier()

            at_cur = smemA_top.index(oe).load(dot_a_layout)
            b_cur = smemB.index(oe).load(dot_b_layout)
            cdna4_async_copy.wait_group(0)

            gl.barrier()
            acc_top = gl.amd.cdna4.mfma(at_cur, b_cur, acc_top)
            gl.barrier()

            ab_cur = smemA_bot.index(oe).load(dot_a_layout)

            gl.barrier()
            acc_bot = gl.amd.cdna4.mfma(ab_cur, b_cur, acc_bot)
            gl.barrier()

            # ---- Store dX ----
            wgrad_store: gl.constexpr = gl.DistributedLinearLayout(
                reg_bases=[[0, 1], [0, 2], [8, 0], [16, 0], [32, 0]],
                lane_bases=[[0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [0, 128]],
                warp_bases=[[1, 0], [2, 0], [4, 0]],
                block_bases=[],
                shape=[64, BLOCK_SIZE_N],
            )
            ws_n: gl.constexpr = gl.SliceLayout(1, wgrad_store)
            ws_k: gl.constexpr = gl.SliceLayout(0, wgrad_store)
            rn = gl.arange(0, 64, layout=ws_n)
            rk = gl.arange(0, BLOCK_SIZE_N, layout=ws_k)
            part_off = (rn[:, None] * stride_dxm + rk[None, :] * stride_dxk).to(
                gl.int32
            )

            dx_base_t = (
                dx_ptr
                + m_block.to(gl.int64) * stride_dxm
                + (tile_n * BLOCK_SIZE_N).to(gl.int64) * stride_dxk
            )
            for part_i in gl.static_range(0, HALF_M, 64):
                part_c = gl.amd.slice(acc_top, [64, BLOCK_SIZE_N], [part_i, 0])
                part_c = gl.convert_layout(part_c.to(c_dtype), wgrad_store)
                m_valid = (tile_m * BLOCK_SIZE_M + part_i + rn) < Mg
                gl.amd.cdna4.buffer_store(
                    part_c,
                    dx_base_t,
                    offsets=part_off,
                    mask=m_valid[:, None],
                )
                dx_base_t = dx_base_t + 64 * stride_dxm

            dx_base_b = (
                dx_ptr
                + (m_block + HALF_M).to(gl.int64) * stride_dxm
                + (tile_n * BLOCK_SIZE_N).to(gl.int64) * stride_dxk
            )
            for part_i in gl.static_range(0, HALF_M, 64):
                part_c = gl.amd.slice(acc_bot, [64, BLOCK_SIZE_N], [part_i, 0])
                part_c = gl.convert_layout(part_c.to(c_dtype), wgrad_store)
                m_valid = (tile_m * BLOCK_SIZE_M + HALF_M + part_i + rn) < Mg
                gl.amd.cdna4.buffer_store(
                    part_c,
                    dx_base_b,
                    offsets=part_off,
                    mask=m_valid[:, None],
                )
                dx_base_b = dx_base_b + 64 * stride_dxm

            tile_idx += NUM_CUS

        last_problem_end = last_problem_end + num_tiles
        row_start = row_start + Mg
        Mg = Mg_next


def gmm_dgrad(
    dy: torch.Tensor,  # [GM, N]  bf16
    w: torch.Tensor,  # [G, N, K] bf16
    group_sizes: torch.Tensor,  # [G] int32
    *,
    dx: torch.Tensor | None = None,  # [GM, K]
    num_cus: int | None = None,
) -> torch.Tensor:
    """Dgrad grouped GEMM: dX = dY @ W per group.

    Args:
        dy: gradient output, shape [GM, N], bf16, contiguous.
        w: weight tensor, shape [G, N, K], bf16, contiguous.
        group_sizes: rows per group, shape [G], int32. Sum equals GM.
        dx: output gradient, shape [GM, K]. Allocated if None.
        num_cus: number of CUs (auto-detected if None).

    Returns:
        dx [GM, K] bf16.

    Limits:
        K must be a multiple of 256. N must be a multiple of 64.
        N // 64 must be at least 2.
    """
    cfg = _dgrad_config()
    bm = cfg["BLOCK_SIZE_M"]
    bn = cfg["BLOCK_SIZE_N"]
    bk = cfg["BLOCK_SIZE_K"]

    assert dy.ndim == 2 and w.ndim == 3, "dy must be [GM, N], w must be [G, N, K]"
    GM, N = dy.shape
    G, N_w, K = w.shape
    assert N == N_w, f"N mismatch: dy N={N} vs w N={N_w}"
    assert group_sizes.shape == (G,), f"group_sizes must be [G={G}]"
    assert dy.stride(0) == N and dy.stride(1) == 1, "dy must be contiguous [GM, N]"
    assert (
        w.stride(0) == N * K and w.stride(1) == K and w.stride(2) == 1
    ), "w must be contiguous [G, N, K]"
    assert K % bn == 0, f"K={K} must be a multiple of {bn}"
    assert N % bk == 0, f"N={N} must be a multiple of {bk}"
    assert (
        N // bk >= 2
    ), f"need >= 2 contraction tiles for the split-M epilogue (N={N}, BK={bk})"

    if dx is None:
        dx = torch.empty((GM, K), device=dy.device, dtype=dy.dtype)
    assert dx.shape == (GM, K)
    assert dx.stride(0) == K and dx.stride(1) == 1, "dx must be contiguous [GM, K]"

    if num_cus is None:
        num_cus = _num_cus()
    grid = (num_cus,)

    _gmm_dgrad_gfx950_kernel[grid](
        dy_ptr=dy,
        w_ptr=w,
        dx_ptr=dx,
        group_sizes_ptr=group_sizes,
        G=G,
        N=N,
        K=K,
        NUM_CUS=num_cus,
        GROUP_SIZE_M=cfg["GROUP_SIZE_M"],
        BLOCK_SIZE_M=bm,
        BLOCK_SIZE_N=bn,
        BLOCK_SIZE_K=bk,
        NUM_XCDS=get_num_xcds(),
        NBUF=cfg["NBUF"],
        num_warps=cfg["num_warps"],
        llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"),),
    )
    return dx


# ===========================================================================
# Wgrad: dW[g] = dY[g]^T @ X[g] per group
# ===========================================================================

_gmm_wgrad_kernel_repr = make_kernel_repr(
    "_gmm_wgrad_gfx950_kernel",
    [
        "G",
        "N",
        "K",
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "BLOCK_SIZE_K",
        "NBUF",
        "ACCUM",
        "num_warps",
    ],
)


def _wgrad_swizzle_params(N: int, K: int, num_cus: int) -> tuple[int, int]:
    """XCD swizzle parameters for wgrad."""
    cfg = _wgrad_config()
    tpg = (N // cfg["BLOCK_SIZE_M"]) * (K // cfg["BLOCK_SIZE_N"])
    if num_cus == _num_cus() and 0.9 <= tpg / num_cus <= 1.5:
        return 4, 2
    return 0, 1


@gluon.jit(repr=_gmm_wgrad_kernel_repr)
def _gmm_wgrad_gfx950_kernel(
    dy_ptr,  # [GM, N]  bf16
    x_ptr,  # [GM, K]  bf16
    dw_ptr,  # [G, N, K] fp32
    group_sizes_ptr,  # [G] int32
    G: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    NUM_CUS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    BLOCK_SIZE_M: gl.constexpr,
    BLOCK_SIZE_N: gl.constexpr,
    BLOCK_SIZE_K: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    NBUF: gl.constexpr,
    ACCUM: gl.constexpr,
    L2_WINDOW: gl.constexpr,
    XCD_CHUNK: gl.constexpr,
):
    pid = gl.program_id(axis=0)
    Mg = gl.load(group_sizes_ptr).to(gl.int32)

    if L2_WINDOW == 0 and NUM_XCDS != 1 and NUM_CUS % NUM_XCDS == 0:
        pids_per_xcd = NUM_CUS // NUM_XCDS
        pid = (pid % NUM_XCDS) * pids_per_xcd + (pid // NUM_XCDS)

    stride_dym: gl.constexpr = N
    stride_dyn: gl.constexpr = 1
    stride_xm: gl.constexpr = K
    stride_xk: gl.constexpr = 1
    stride_dwg: gl.constexpr = N * K
    stride_dwn: gl.constexpr = K
    stride_dwk: gl.constexpr = 1

    num_n_tiles = gl.cdiv(N, BLOCK_SIZE_M)
    num_k_tiles = gl.cdiv(K, BLOCK_SIZE_N)
    num_tiles = num_n_tiles * num_k_tiles

    # ---- MFMA + operand layouts ----
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[2, 4],
    )
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0,
        parent=mfma_layout,
        k_width=8,
    )
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1,
        parent=mfma_layout,
        k_width=8,
    )

    # Global-load blocked layouts: fast dimension must match memory
    # contiguity. A (dY^T) has stride 1 in dim 0, B (X) in dim 1.
    gload_a: gl.constexpr = gl.BlockedLayout(
        [8, 1],
        [32, 2],
        [1, 8],
        [0, 1],
    )
    gload_b: gl.constexpr = gl.BlockedLayout(
        [1, 8],
        [2, 32],
        [8, 1],
        [1, 0],
    )

    # Padded shared memory layouts (from reference TTGIR)
    shared_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]],
        [BLOCK_SIZE_M, BLOCK_SIZE_K],
        [0, 1],
    )
    shared_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]],
        [BLOCK_SIZE_K, BLOCK_SIZE_N],
        [1, 0],
    )

    # Allocate LDS for double-buffered pipeline
    smemA = gl.allocate_shared_memory(
        dy_ptr.type.element_ty,
        [NBUF, BLOCK_SIZE_M, BLOCK_SIZE_K],
        shared_a,
    )
    smemB = gl.allocate_shared_memory(
        x_ptr.type.element_ty,
        [NBUF, BLOCK_SIZE_K, BLOCK_SIZE_N],
        shared_b,
    )

    # Pre-compute offset templates for async copies
    # A (dY^T): gload_a shape [BLOCK_SIZE_M, BLOCK_SIZE_K]
    # SliceLayout(dim, parent) removes dim
    an_layout: gl.constexpr = gl.SliceLayout(1, gload_a)  # keep dim 0 (BLOCK_SIZE_M)
    am_layout: gl.constexpr = gl.SliceLayout(0, gload_a)  # keep dim 1 (BLOCK_SIZE_K)
    offs_n = gl.arange(0, BLOCK_SIZE_M, layout=an_layout)
    offs_m = gl.arange(0, BLOCK_SIZE_K, layout=am_layout)
    at_off = (offs_n[:, None] * stride_dyn + offs_m[None, :] * stride_dym).to(gl.int32)

    # B (X): gload_b shape [BLOCK_SIZE_K, BLOCK_SIZE_N]
    bm_layout: gl.constexpr = gl.SliceLayout(1, gload_b)  # keep dim 0 (BLOCK_SIZE_K)
    bk_layout: gl.constexpr = gl.SliceLayout(0, gload_b)  # keep dim 1 (BLOCK_SIZE_N)
    offs_bm = gl.arange(0, BLOCK_SIZE_K, layout=bm_layout)
    offs_bk = gl.arange(0, BLOCK_SIZE_N, layout=bk_layout)
    bx_off = (offs_bm[:, None] * stride_xm + offs_bk[None, :] * stride_xk).to(gl.int32)

    # Store layout (from reference TTGIR #linear)
    store_layout: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [8, 0], [16, 0], [32, 0]],
        lane_bases=[[0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [0, 128]],
        warp_bases=[[1, 0], [2, 0], [4, 0]],
        block_bases=[],
        shape=[64, BLOCK_SIZE_N],
    )
    store_n_layout: gl.constexpr = gl.SliceLayout(1, store_layout)
    store_k_layout: gl.constexpr = gl.SliceLayout(0, store_layout)

    tile_idx = pid
    last_problem_end = 0
    row_start = 0

    for g in range(G):
        Mg_next = gl.load(group_sizes_ptr + min(g + 1, G - 1)).to(gl.int32)

        while tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
            tile_in_group = tile_idx - last_problem_end
            tile_m, tile_n = _l2_tile_swizzle(
                tile_in_group,
                num_n_tiles,
                num_k_tiles,
                num_tiles,
                NUM_XCDS,
                GROUP_SIZE_M,
                L2_WINDOW,
                XCD_CHUNK,
            )

            n_block = tile_m * BLOCK_SIZE_M
            k_block = tile_n * BLOCK_SIZE_N
            acc = gl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), gl.float32, mfma_layout)
            num_kt = gl.cdiv(Mg, BLOCK_SIZE_K)

            if num_kt < NBUF:
                # Short/empty groups: masked loads, no async pipeline.
                offs_sn = gl.arange(0, BLOCK_SIZE_M, layout=an_layout)
                offs_sk = gl.arange(0, BLOCK_SIZE_N, layout=bk_layout)
                offs_sm_a = gl.arange(0, BLOCK_SIZE_K, layout=am_layout)
                offs_sm_b = gl.arange(0, BLOCK_SIZE_K, layout=bm_layout)
                for m_start in range(0, Mg, BLOCK_SIZE_K):
                    m_idx_a = m_start + offs_sm_a
                    m_mask_a = m_idx_a < Mg
                    gm_a = row_start + m_idx_a
                    a_ptrs = (
                        dy_ptr
                        + gm_a[None, :].to(gl.int64) * stride_dym
                        + (n_block + offs_sn)[:, None] * stride_dyn
                    )
                    a = gl.load(a_ptrs, mask=m_mask_a[None, :], other=0.0)
                    m_idx_b = m_start + offs_sm_b
                    m_mask_b = m_idx_b < Mg
                    gm_b = row_start + m_idx_b
                    b_ptrs = (
                        x_ptr
                        + gm_b[:, None].to(gl.int64) * stride_xm
                        + (k_block + offs_sk)[None, :] * stride_xk
                    )
                    b = gl.load(b_ptrs, mask=m_mask_b[:, None], other=0.0)
                    a = gl.convert_layout(a, dot_a_layout)
                    b = gl.convert_layout(b, dot_b_layout)
                    acc = gl.amd.cdna4.mfma(a, b, acc)
            else:
                # 3-stage triple-buffered async pipeline
                at_base = (
                    dy_ptr
                    + row_start.to(gl.int64) * stride_dym
                    + n_block.to(gl.int64) * stride_dyn
                )
                bx_base = (
                    x_ptr
                    + row_start.to(gl.int64) * stride_xm
                    + k_block.to(gl.int64) * stride_xk
                )

                # Prologue: prefetch tiles 0 and 1
                cdna4_async_copy.buffer_load_to_shared(
                    smemA.index(0),
                    at_base,
                    at_off,
                )
                cdna4_async_copy.buffer_load_to_shared(
                    smemB.index(0),
                    bx_base,
                    bx_off,
                )
                cdna4_async_copy.commit_group()
                at_base += BLOCK_SIZE_K * stride_dym
                bx_base += BLOCK_SIZE_K * stride_xm

                cdna4_async_copy.buffer_load_to_shared(
                    smemA.index(1),
                    at_base,
                    at_off,
                )
                cdna4_async_copy.buffer_load_to_shared(
                    smemB.index(1),
                    bx_base,
                    bx_off,
                )
                cdna4_async_copy.commit_group()
                at_base += BLOCK_SIZE_K * stride_dym
                bx_base += BLOCK_SIZE_K * stride_xm

                cdna4_async_copy.wait_group(1)

                # Steady state: prefetch k+2 while consuming k.
                for ki in range(0, num_kt - 2):
                    l_idx = ki % 3
                    g_idx = (ki + 2) % 3

                    with gl.amd.warp_pipeline_stage("load", priority=3):
                        if ki == num_kt - 3:
                            last_m_a = (num_kt - 1) * BLOCK_SIZE_K + offs_m
                            m_mask_a = last_m_a < Mg
                            last_m_b = (num_kt - 1) * BLOCK_SIZE_K + offs_bm
                            m_mask_b = last_m_b < Mg
                            cdna4_async_copy.buffer_load_to_shared(
                                smemA.index(g_idx),
                                at_base,
                                at_off,
                                mask=m_mask_a[None, :],
                            )
                            cdna4_async_copy.buffer_load_to_shared(
                                smemB.index(g_idx),
                                bx_base,
                                bx_off,
                                mask=m_mask_b[:, None],
                            )
                        else:
                            cdna4_async_copy.buffer_load_to_shared(
                                smemA.index(g_idx),
                                at_base,
                                at_off,
                            )
                            cdna4_async_copy.buffer_load_to_shared(
                                smemB.index(g_idx),
                                bx_base,
                                bx_off,
                            )
                        cdna4_async_copy.commit_group()
                        at_base += BLOCK_SIZE_K * stride_dym
                        bx_base += BLOCK_SIZE_K * stride_xm

                    cdna4_async_copy.wait_group(1)
                    with gl.amd.warp_pipeline_stage("prep", priority=0):
                        b = smemB.index(l_idx).load(dot_b_layout)
                        a = smemA.index(l_idx).load(dot_a_layout)

                    gl.barrier()
                    with gl.amd.warp_pipeline_stage("dot"):
                        acc = gl.amd.cdna4.mfma(a, b, acc)

                # Epilogue: drain last 2 buffers
                gl.barrier()
                with gl.amd.warp_pipeline_stage("ep0"):
                    pen_idx = (num_kt - 2) % 3
                    a = smemA.index(pen_idx).load(dot_a_layout)
                    b = smemB.index(pen_idx).load(dot_b_layout)
                    acc = gl.amd.cdna4.mfma(a, b, acc)

                cdna4_async_copy.wait_group(0)
                with gl.amd.warp_pipeline_stage("ep1"):
                    last_idx = (num_kt - 1) % 3
                    a = smemA.index(last_idx).load(dot_a_layout)
                    b = smemB.index(last_idx).load(dot_b_layout)
                    acc = gl.amd.cdna4.mfma(a, b, acc)
                gl.barrier()

            # Store dW[g] block via extract_slice (4 x [64, 256])
            dw_base = (
                dw_ptr
                + g.to(gl.int64) * stride_dwg
                + n_block.to(gl.int64) * stride_dwn
                + k_block.to(gl.int64) * stride_dwk
            )
            rn = gl.arange(0, 64, layout=store_n_layout)
            rk = gl.arange(0, BLOCK_SIZE_N, layout=store_k_layout)
            part_off = (rn[:, None] * stride_dwn + rk[None, :] * stride_dwk).to(
                gl.int32
            )
            for part_i in gl.static_range(0, BLOCK_SIZE_M, 64):
                if ACCUM:
                    old = gl.amd.cdna4.buffer_load(
                        dw_base,
                        offsets=part_off,
                    )
                part_c = gl.amd.slice(acc, [64, BLOCK_SIZE_N], [part_i, 0])
                part_c = gl.convert_layout(part_c, store_layout)
                if ACCUM:
                    part_c = (part_c.to(gl.float32) + old.to(gl.float32)).to(
                        dw_ptr.type.element_ty
                    )
                gl.amd.cdna4.buffer_store(part_c, dw_base, offsets=part_off)
                dw_base = dw_base + 64 * stride_dwn

            tile_idx += NUM_CUS

        last_problem_end = last_problem_end + num_tiles
        row_start = row_start + Mg
        Mg = Mg_next


def gmm_wgrad(
    dy: torch.Tensor,  # [GM, N]  bf16
    x: torch.Tensor,  # [GM, K]  bf16
    group_sizes: torch.Tensor,  # [G] int32
    *,
    dw: torch.Tensor | None = None,  # [G, N, K]
    accum: bool = False,
    num_cus: int | None = None,
) -> torch.Tensor:
    """Wgrad grouped GEMM: dW[g] = dY[g]^T @ X[g] per group.

    Args:
        dy: gradient output, shape [GM, N], bf16, contiguous.
        x: input activations, shape [GM, K], bf16, contiguous.
        group_sizes: rows per group, shape [G], int32. Sum equals GM.
        dw: output weight gradient, shape [G, N, K], fp32. Allocated if None.
        accum: when True, accumulates into the existing dw values.
        num_cus: number of CUs (auto-detected if None).

    Returns:
        dw [G, N, K] fp32.

    Limits:
        N must be a multiple of 256. K must be a multiple of 256.
    """
    cfg = _wgrad_config()
    bm = cfg["BLOCK_SIZE_M"]
    bn = cfg["BLOCK_SIZE_N"]
    bk = cfg["BLOCK_SIZE_K"]

    assert dy.ndim == 2 and x.ndim == 2, "dy must be [GM, N], x must be [GM, K]"
    GM, N = dy.shape
    GM_x, K = x.shape
    assert GM == GM_x, f"row mismatch: dy GM={GM} vs x GM={GM_x}"
    (G,) = group_sizes.shape
    assert dy.stride(0) == N and dy.stride(1) == 1, "dy must be contiguous [GM, N]"
    assert x.stride(0) == K and x.stride(1) == 1, "x must be contiguous [GM, K]"
    assert N % bm == 0, f"N={N} must be a multiple of {bm}"
    assert K % bn == 0, f"K={K} must be a multiple of {bn}"

    if dw is None:
        dw = torch.empty((G, N, K), device=dy.device, dtype=torch.float32)
    assert dw.shape == (G, N, K)
    assert (
        dw.stride(0) == N * K and dw.stride(1) == K and dw.stride(2) == 1
    ), "dw must be contiguous [G, N, K]"

    if num_cus is None:
        num_cus = _num_cus()
    l2_window, xcd_chunk = _wgrad_swizzle_params(N, K, num_cus)
    grid = (num_cus,)

    _base_kwargs = dict(
        dy_ptr=dy,
        x_ptr=x,
        dw_ptr=dw,
        group_sizes_ptr=group_sizes,
        G=G,
        N=N,
        K=K,
        NUM_CUS=num_cus,
        GROUP_SIZE_M=cfg["GROUP_SIZE_M"],
        BLOCK_SIZE_M=bm,
        BLOCK_SIZE_N=bn,
        BLOCK_SIZE_K=bk,
        NUM_XCDS=get_num_xcds(),
        NBUF=cfg["NBUF"],
        ACCUM=accum,
        L2_WINDOW=l2_window,
        XCD_CHUNK=xcd_chunk,
        num_warps=cfg["num_warps"],
    )
    _gmm_wgrad_gfx950_kernel[grid](
        **_base_kwargs,
        llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"),),
    )
    return dw
