# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gluon wgrad grouped GEMM kernel for gfx950 (CDNA4).

Computes dW[g] = dY[g]^T @ X[g] per group, where the M dimension is
ragged across groups. Persistent kernel with a 2-stage double-buffered
async pipeline and XCD-aware tile swizzle.

Ported from the TLX kernel in ``amd_grouped_gemm_wgrad.py`` to Gluon
primitives.
"""

from __future__ import annotations

from functools import cache

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async_copy

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_BLOCK_SIZE_M = 256  # output-N tile (dW rows)
_BLOCK_SIZE_N = 256  # output-K tile (dW cols)
_BLOCK_SIZE_K = 32   # M-contraction tile
_NUM_WARPS = 8
_NUM_XCDS = 8
_GROUP_SIZE_M = 4
_NBUF = 3            # triple-buffer pipeline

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


@cache
def _num_cus() -> int:
    return torch.cuda.get_device_properties("cuda").multi_processor_count


def _wgrad_swizzle_params(N: int, K: int, num_cus: int) -> tuple[int, int]:
    """XCD swizzle parameters for wgrad."""
    tpg = (N // _BLOCK_SIZE_M) * (K // _BLOCK_SIZE_N)
    if num_cus == _num_cus() and 0.9 <= tpg / num_cus <= 1.5:
        return 4, 2
    return 0, 1


# ---- Tile swizzle (ported from TLX _l2_tile_swizzle) ----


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


# ---- Main kernel ----


@gluon.jit(repr=_gmm_wgrad_kernel_repr)
def _gmm_wgrad_gfx950_kernel(
    dy_ptr,              # [GM, N]  bf16
    x_ptr,               # [GM, K]  bf16
    dw_ptr,              # [G, N, K] fp32
    split_sizes_ptr,     # [G] int32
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
    Mg = gl.load(split_sizes_ptr).to(gl.int32)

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
        version=4, instr_shape=[16, 16, 32], transposed=True,
        warps_per_cta=[2, 4],
    )
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=8,
    )
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=8,
    )

    # Global-load blocked layouts: fast dimension must match memory
    # contiguity. A (dY^T) has stride 1 in dim 0, B (X) in dim 1.
    gload_a: gl.constexpr = gl.BlockedLayout(
        [8, 1], [32, 2], [1, 8], [0, 1],
    )
    gload_b: gl.constexpr = gl.BlockedLayout(
        [1, 8], [2, 32], [8, 1], [1, 0],
    )

    # Padded shared memory layouts (from reference TTGIR)
    shared_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]], [BLOCK_SIZE_M, BLOCK_SIZE_K], [0, 1],
    )
    shared_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]], [BLOCK_SIZE_K, BLOCK_SIZE_N], [1, 0],
    )

    # Allocate LDS for double-buffered pipeline
    smemA = gl.allocate_shared_memory(
        dy_ptr.type.element_ty, [NBUF, BLOCK_SIZE_M, BLOCK_SIZE_K], shared_a,
    )
    smemB = gl.allocate_shared_memory(
        x_ptr.type.element_ty, [NBUF, BLOCK_SIZE_K, BLOCK_SIZE_N], shared_b,
    )

    # Pre-compute offset templates for async copies
    # A (dY^T): gload_a shape [BLOCK_SIZE_M, BLOCK_SIZE_K]
    # SliceLayout(dim, parent) removes dim
    an_layout: gl.constexpr = gl.SliceLayout(1, gload_a)   # keep dim 0 (BLOCK_SIZE_M)
    am_layout: gl.constexpr = gl.SliceLayout(0, gload_a)   # keep dim 1 (BLOCK_SIZE_K)
    offs_n = gl.arange(0, BLOCK_SIZE_M, layout=an_layout)
    offs_m = gl.arange(0, BLOCK_SIZE_K, layout=am_layout)
    at_off = (offs_n[:, None] * stride_dyn + offs_m[None, :] * stride_dym).to(gl.int32)

    # B (X): gload_b shape [BLOCK_SIZE_K, BLOCK_SIZE_N]
    bm_layout: gl.constexpr = gl.SliceLayout(1, gload_b)   # keep dim 0 (BLOCK_SIZE_K)
    bk_layout: gl.constexpr = gl.SliceLayout(0, gload_b)   # keep dim 1 (BLOCK_SIZE_N)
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
        Mg_next = gl.load(split_sizes_ptr + min(g + 1, G - 1)).to(gl.int32)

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
                    smemA.index(0), at_base, at_off,
                )
                cdna4_async_copy.buffer_load_to_shared(
                    smemB.index(0), bx_base, bx_off,
                )
                cdna4_async_copy.commit_group()
                at_base += BLOCK_SIZE_K * stride_dym
                bx_base += BLOCK_SIZE_K * stride_xm

                cdna4_async_copy.buffer_load_to_shared(
                    smemA.index(1), at_base, at_off,
                )
                cdna4_async_copy.buffer_load_to_shared(
                    smemB.index(1), bx_base, bx_off,
                )
                cdna4_async_copy.commit_group()
                at_base += BLOCK_SIZE_K * stride_dym
                bx_base += BLOCK_SIZE_K * stride_xm

                cdna4_async_copy.wait_group(1)

                # Steady state: prefetch k+2 while consuming k.
                # Pattern per iteration:
                #   load(prio=3) → wait → prep(prio=0) → barrier → dot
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
                                smemA.index(g_idx), at_base, at_off,
                                mask=m_mask_a[None, :],
                            )
                            cdna4_async_copy.buffer_load_to_shared(
                                smemB.index(g_idx), bx_base, bx_off,
                                mask=m_mask_b[:, None],
                            )
                        else:
                            cdna4_async_copy.buffer_load_to_shared(
                                smemA.index(g_idx), at_base, at_off,
                            )
                            cdna4_async_copy.buffer_load_to_shared(
                                smemB.index(g_idx), bx_base, bx_off,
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
            part_off = (
                rn[:, None] * stride_dwn + rk[None, :] * stride_dwk
            ).to(gl.int32)
            for part_i in gl.static_range(0, BLOCK_SIZE_M, 64):
                if ACCUM:
                    old = gl.amd.cdna4.buffer_load(
                        dw_base, offsets=part_off,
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


# ---- Python launcher ----


def gmm_wgrad(
    dy: torch.Tensor,       # [GM, N]  bf16
    x: torch.Tensor,        # [GM, K]  bf16
    split_sizes: torch.Tensor,  # [G] int32
    *,
    dw: torch.Tensor | None = None,  # [G, N, K]
    accum: bool = False,
    num_cus: int | None = None,
) -> torch.Tensor:
    """Wgrad grouped GEMM: dW[g] = dY[g]^T @ X[g] per group.

    Args:
        dy: gradient output, shape [GM, N], bf16, contiguous.
        x: input activations, shape [GM, K], bf16, contiguous.
        split_sizes: rows per group, shape [G], int32. Sum equals GM.
        dw: output weight gradient, shape [G, N, K], fp32. Allocated if None.
        accum: when True, accumulates into the existing dw values.
        num_cus: number of CUs (auto-detected if None).

    Returns:
        dw [G, N, K] fp32.

    Limits:
        N must be a multiple of 256. K must be a multiple of 256.
    """
    assert dy.ndim == 2 and x.ndim == 2, "dy must be [GM, N], x must be [GM, K]"
    GM, N = dy.shape
    GM_x, K = x.shape
    assert GM == GM_x, f"row mismatch: dy GM={GM} vs x GM={GM_x}"
    (G,) = split_sizes.shape
    assert dy.stride(0) == N and dy.stride(1) == 1, "dy must be contiguous [GM, N]"
    assert x.stride(0) == K and x.stride(1) == 1, "x must be contiguous [GM, K]"
    assert N % _BLOCK_SIZE_M == 0, f"N={N} must be a multiple of {_BLOCK_SIZE_M}"
    assert K % _BLOCK_SIZE_N == 0, f"K={K} must be a multiple of {_BLOCK_SIZE_N}"

    if dw is None:
        dw = torch.empty((G, N, K), device=dy.device, dtype=torch.float32)
    assert dw.shape == (G, N, K)
    assert dw.stride(0) == N * K and dw.stride(1) == K and dw.stride(2) == 1, (
        "dw must be contiguous [G, N, K]"
    )

    if num_cus is None:
        num_cus = _num_cus()
    l2_window, xcd_chunk = _wgrad_swizzle_params(N, K, num_cus)
    grid = (num_cus,)

    _base_kwargs = dict(
        dy_ptr=dy,
        x_ptr=x,
        dw_ptr=dw,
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
        ACCUM=accum,
        L2_WINDOW=l2_window,
        XCD_CHUNK=xcd_chunk,
        num_warps=_NUM_WARPS,
    )
    _gmm_wgrad_gfx950_kernel[grid](
        **_base_kwargs,
        llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"),),
    )
    return dw
