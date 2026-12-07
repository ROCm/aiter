# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gluon dgrad grouped GEMM kernel for gfx950 (CDNA4).

Computes dX = dY @ W per group, where the M dimension is ragged across
groups. Persistent kernel with a split-M double-buffered warp pipeline.

Ported from the TLX kernel ``_tlx_grouped_gemm_dgrad_kernel`` to Gluon
primitives. This is the fprop fork with N/K swapped: contraction over N,
K-wide output.
"""

from __future__ import annotations

from functools import cache

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async_copy

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_BLOCK_SIZE_M = 256
_BLOCK_SIZE_N = 256
_BLOCK_SIZE_K = 64
_NUM_WARPS = 8
_NUM_XCDS = 8
_GROUP_SIZE_M = 4
_NBUF = 2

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


@gluon.jit(repr=_gmm_dgrad_kernel_repr)
def _gmm_dgrad_gfx950_kernel(
    dy_ptr,  # [GM, N]  bf16
    w_ptr,  # [G, N, K] bf16
    dx_ptr,  # [GM, K]  bf16
    split_sizes_ptr,  # [G] int32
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
    Mg = gl.load(split_sizes_ptr).to(gl.int32)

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

    # Global-load blocked layouts.
    # A (dY): [HALF_M, BK], N contiguous (dim 1 fast).
    gload_a: gl.constexpr = gl.BlockedLayout(
        [2, 8],
        [8, 8],
        [8, 1],
        [1, 0],
    )
    # B (W natural read): [BK, BN], K contiguous (dim 1 fast).
    gload_b: gl.constexpr = gl.BlockedLayout(
        [2, 16],
        [4, 16],
        [8, 1],
        [1, 0],
    )

    # Padded shared memory layouts.
    shared_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]],
        [HALF_M, BLOCK_SIZE_K],
        [1, 0],
    )
    shared_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]],
        [BLOCK_SIZE_K, BLOCK_SIZE_N],
        [1, 0],
    )

    # Allocate LDS for double-buffered pipeline.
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
    # Access: offs_k[:, None] * stride_wn + offs_n[None, :] * stride_wk
    bn_layout: gl.constexpr = gl.SliceLayout(1, gload_b)
    bk_layout: gl.constexpr = gl.SliceLayout(0, gload_b)
    offs_bn = gl.arange(0, BLOCK_SIZE_K, layout=bk_layout)
    offs_bk = gl.arange(0, BLOCK_SIZE_N, layout=bn_layout)
    b_off = (offs_bn[:, None] * stride_wn + offs_bk[None, :] * stride_wk).to(gl.int32)

    # Store layout for [64, BN] slices.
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
        Mg_next = gl.load(split_sizes_ptr + min(g + 1, G - 1)).to(gl.int32)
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
            rn = gl.arange(0, 64, layout=store_n_layout)
            rk = gl.arange(0, BLOCK_SIZE_N, layout=store_k_layout)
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
                part_c = gl.convert_layout(part_c.to(c_dtype), store_layout)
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
                part_c = gl.convert_layout(part_c.to(c_dtype), store_layout)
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
    split_sizes: torch.Tensor,  # [G] int32
    *,
    dx: torch.Tensor | None = None,  # [GM, K]
    num_cus: int | None = None,
) -> torch.Tensor:
    """Dgrad grouped GEMM: dX = dY @ W per group.

    Args:
        dy: gradient output, shape [GM, N], bf16, contiguous.
        w: weight tensor, shape [G, N, K], bf16, contiguous.
        split_sizes: rows per group, shape [G], int32. Sum equals GM.
        dx: output gradient, shape [GM, K]. Allocated if None.
        num_cus: number of CUs (auto-detected if None).

    Returns:
        dx [GM, K] bf16.

    Limits:
        K must be a multiple of 256. N must be a multiple of 64.
        N // 64 must be at least 2.
    """
    assert dy.ndim == 2 and w.ndim == 3, "dy must be [GM, N], w must be [G, N, K]"
    GM, N = dy.shape
    G, N_w, K = w.shape
    assert N == N_w, f"N mismatch: dy N={N} vs w N={N_w}"
    assert split_sizes.shape == (G,), f"split_sizes must be [G={G}]"
    assert dy.stride(0) == N and dy.stride(1) == 1, "dy must be contiguous [GM, N]"
    assert (
        w.stride(0) == N * K and w.stride(1) == K and w.stride(2) == 1
    ), "w must be contiguous [G, N, K]"
    assert K % _BLOCK_SIZE_N == 0, f"K={K} must be a multiple of {_BLOCK_SIZE_N}"
    assert N % _BLOCK_SIZE_K == 0, f"N={N} must be a multiple of {_BLOCK_SIZE_K}"
    assert (
        N // _BLOCK_SIZE_K >= 2
    ), f"need >= 2 contraction tiles for the split-M epilogue (N={N}, BK={_BLOCK_SIZE_K})"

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
        split_sizes_ptr=split_sizes,
        G=G,
        N=N,
        K=K,
        NUM_CUS=num_cus,
        GROUP_SIZE_M=_GROUP_SIZE_M,
        BLOCK_SIZE_M=_BLOCK_SIZE_M,
        BLOCK_SIZE_N=_BLOCK_SIZE_N,
        BLOCK_SIZE_K=_BLOCK_SIZE_K,
        NUM_XCDS=_NUM_XCDS,
        NBUF=_NBUF,
        num_warps=_NUM_WARPS,
        llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"),),
    )
    return dx
