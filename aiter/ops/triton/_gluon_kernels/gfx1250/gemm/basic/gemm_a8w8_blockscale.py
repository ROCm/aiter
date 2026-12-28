# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.common.utils import cluster_shape
from aiter.ops.triton._gluon_kernels.gfx1250.gemm.common import (
    cga_bases,
    cga_drop_k,
    cga_slice,
    cga_swap,
    create_tdm_store_layout,
    depreshuffle_b,
    enable_b2b_wmma,
    make_wmma_layout,
    store_c_tile,
    tdm_load_pair,
    wait_tiles,
)
from aiter.ops.triton._triton_kernels.common.pid_preprocessing import pid_grid
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_gemm_a8w8_blockscale_repr = make_kernel_repr(
    "gemm_a8w8_blockscale_gfx1250",
    [
        "B_PRESHUFFLED",
        "GROUP_K",
        "GROUP_N",
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "BLOCK_SIZE_K",
        "GROUP_SIZE_M",
        "NUM_KSPLIT",
        "SPLITK_BLOCK_SIZE",
        "EVEN_K",
        "EVEN_SPLITS",
        "num_warps",
        "cache_modifier",
        "NUM_BUFFERS",
        "waves_per_eu",
        "num_ctas",
        "TDM_FUSION",
        "REGISTER_STORE",
        "B2B_WMMA",
    ],
)


@gluon.jit
def _issue_tile_loads(
    a_desc,
    b_desc,
    smem_a,
    smem_b,
    k_tile,
    off_am,
    off_bn,
    BLOCK_SIZE_K: gl.constexpr,
    B_K_ELEMS: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    num_warps: gl.constexpr,
    TDM_FUSION: gl.constexpr,
):
    """Copy K tile k_tile of A and B into LDS slot k_tile % NUM_BUFFERS.

    B_K_ELEMS is the B row length of one K element: 16 for preshuffled B, else 1.
    """
    slot = k_tile % NUM_BUFFERS
    a_offsets = [off_am, k_tile * BLOCK_SIZE_K]
    b_offsets = [off_bn, k_tile * BLOCK_SIZE_K * B_K_ELEMS]
    if TDM_FUSION:
        # Put the offsets in the descriptors: the two copies then go out as one fused TDM op.
        # clamp_bounds moves the bounds too, so edge tiles are zero-filled.
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, add_offsets=a_offsets, clamp_bounds=True
        )
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, add_offsets=b_offsets, clamp_bounds=True
        )
        tdm_load_pair(a_desc, smem_a.index(slot), b_desc, smem_b.index(slot), num_warps)
    else:
        gl.amd.gfx1250.tdm.async_load(a_desc, a_offsets, smem_a.index(slot))
        gl.amd.gfx1250.tdm.async_load(b_desc, b_offsets, smem_b.index(slot))


@gluon.jit
def _read_tile(
    smem_a,
    smem_b,
    slot,
    BLOCK_SIZE_N: gl.constexpr,
    BLOCK_SIZE_K: gl.constexpr,
    B_PRESHUFFLED: gl.constexpr,
    dot_a_layout: gl.constexpr,
    dot_b_layout: gl.constexpr,
):
    """Read the A and B tiles of LDS slot slot into the WMMA operand layouts."""
    a = smem_a.index(slot).load(layout=dot_a_layout)
    if B_PRESHUFFLED:
        b_view = depreshuffle_b(smem_b.index(slot), BLOCK_SIZE_N, BLOCK_SIZE_K)
    else:
        b_view = smem_b.index(slot).permute((1, 0))
    return a, b_view.load(layout=dot_b_layout)


@gluon.jit
def _load_scales(
    a_scale_ptr,
    b_scale_ptr,
    offs_a_scale,
    offs_b_scale,
    b_scale_scalar_off,
    SCALAR_B_SCALE: gl.constexpr,
    B_FIRST: gl.constexpr,
    cache_modifier: gl.constexpr,
):
    """Load the A scales of the tile rows and the B scales of its columns (one value with SCALAR_B_SCALE)."""
    if not B_FIRST:
        a_scale = gl.amd.cdna4.buffer_load(
            ptr=a_scale_ptr, offsets=offs_a_scale, cache=cache_modifier
        )
    if SCALAR_B_SCALE:
        b_scale = gl.load(
            b_scale_ptr + b_scale_scalar_off, cache_modifier=cache_modifier
        )
    else:
        b_scale = gl.amd.cdna4.buffer_load(
            ptr=b_scale_ptr, offsets=offs_b_scale, cache=cache_modifier
        )
    if B_FIRST:
        a_scale = gl.amd.cdna4.buffer_load(
            ptr=a_scale_ptr, offsets=offs_a_scale, cache=cache_modifier
        )
    return a_scale, b_scale


@gluon.jit
def _clamped_scale_ptrs(
    a_scale_base, b_scale_base, k_group, last_group, stride_ascale_k, stride_bscale_k
):
    """Scale pointers of K group min(k_group, last_group): a group past the split has
    zero-filled TDM tiles, so the scales of the last group serve it."""
    k_group = gl.minimum(k_group, last_group)
    return (
        a_scale_base + k_group * stride_ascale_k,
        b_scale_base + k_group * stride_bscale_k,
    )


@gluon.jit
def _scaled_wmma(
    acc,
    zeros,
    a,
    b,
    a_scale,
    b_scale,
    SCALAR_B_SCALE: gl.constexpr,
    SCALE_TILE: gl.constexpr,
):
    """acc += (a @ b) * a_scale[:, None] * b_scale[None, :].

    SCALE_TILE multiplies by one a_scale x b_scale tile, made before the WMMA, else by
    the two broadcast vectors.
    """
    if SCALAR_B_SCALE:
        b_scale_row = b_scale
    else:
        b_scale_row = b_scale[None, :]
    if SCALE_TILE:
        ab_scale = a_scale[:, None] * b_scale_row
        acc = acc + gl.amd.gfx1250.wmma(a, b, zeros) * ab_scale
    else:
        acc = acc + gl.amd.gfx1250.wmma(a, b, zeros) * a_scale[:, None] * b_scale_row
    return acc


@gluon.jit
def _k_loop_preshuffled(
    acc,
    zeros,
    a_desc,
    b_desc,
    smem_a,
    smem_b,
    smem_b_scale,
    a_scale_ptr,
    b_scale_ptr,
    offs_a_scale,
    offs_b_scale,
    b_scale_scalar_off,
    stride_ascale_k,
    stride_bscale_k,
    off_am,
    off_bn,
    NUM_K_ITER,
    BLOCK_SIZE_N: gl.constexpr,
    BLOCK_SIZE_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    TDM_OPS_PER_STAGE: gl.constexpr,
    SCALAR_B_SCALE: gl.constexpr,
    EVEN_SPLITS: gl.constexpr,
    TDM_FUSION: gl.constexpr,
    num_warps: gl.constexpr,
    num_ctas: gl.constexpr,
    cache_modifier: gl.constexpr,
    wmma_layout: gl.constexpr,
    dot_a_layout: gl.constexpr,
    dot_b_layout: gl.constexpr,
):
    """K loop for preshuffled B: the A scales stay in registers, the scales of the next tile
    load before its TDM copy, and one a_scale x b_scale tile scales each WMMA."""
    a_scale_base = a_scale_ptr
    b_scale_base = b_scale_ptr
    a_scale, b_scale = _load_scales(
        a_scale_ptr,
        b_scale_ptr,
        offs_a_scale,
        offs_b_scale,
        b_scale_scalar_off,
        SCALAR_B_SCALE,
        True,
        cache_modifier,
    )
    num_loads = 0
    num_computes = 0
    for _ in gl.static_range(NUM_BUFFERS - 1):
        _issue_tile_loads(
            a_desc,
            b_desc,
            smem_a,
            smem_b,
            num_loads,
            off_am,
            off_bn,
            BLOCK_SIZE_K,
            16,
            NUM_BUFFERS,
            num_warps,
            TDM_FUSION,
        )
        num_loads += 1
    wait_tiles((NUM_BUFFERS - 2) * TDM_OPS_PER_STAGE, num_ctas)
    cur_a, cur_b = _read_tile(
        smem_a, smem_b, 0, BLOCK_SIZE_N, BLOCK_SIZE_K, True, dot_a_layout, dot_b_layout
    )
    if SCALAR_B_SCALE:
        cur_b_scale = b_scale
    else:
        smem_b_scale.store(b_scale)
    cur_a_scale = a_scale

    for _ in range(NUM_K_ITER - (NUM_BUFFERS - 1)):
        a_scale_ptr += stride_ascale_k
        b_scale_ptr += stride_bscale_k
        if not SCALAR_B_SCALE:
            cur_b_scale = smem_b_scale.load(layout=gl.SliceLayout(0, wmma_layout))
        acc = _scaled_wmma(
            acc, zeros, cur_a, cur_b, cur_a_scale, cur_b_scale, SCALAR_B_SCALE, True
        )
        a_scale, b_scale = _load_scales(
            a_scale_ptr,
            b_scale_ptr,
            offs_a_scale,
            offs_b_scale,
            b_scale_scalar_off,
            SCALAR_B_SCALE,
            True,
            cache_modifier,
        )
        _issue_tile_loads(
            a_desc,
            b_desc,
            smem_a,
            smem_b,
            num_loads,
            off_am,
            off_bn,
            BLOCK_SIZE_K,
            16,
            NUM_BUFFERS,
            num_warps,
            TDM_FUSION,
        )
        wait_tiles((NUM_BUFFERS - 2) * TDM_OPS_PER_STAGE, num_ctas)
        num_loads += 1
        num_computes += 1
        cur_a, cur_b = _read_tile(
            smem_a,
            smem_b,
            num_computes % NUM_BUFFERS,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            True,
            dot_a_layout,
            dot_b_layout,
        )
        if SCALAR_B_SCALE:
            cur_b_scale = b_scale
        else:
            smem_b_scale.store(b_scale)
        cur_a_scale = a_scale

    # Drain the tiles in flight.
    for i in gl.static_range(NUM_BUFFERS - 2):
        if EVEN_SPLITS:
            a_scale_ptr += stride_ascale_k
            b_scale_ptr += stride_bscale_k
            a_ptr, b_ptr = a_scale_ptr, b_scale_ptr
        else:
            # A split shorter than the pipeline has no scales past its last group.
            a_ptr, b_ptr = _clamped_scale_ptrs(
                a_scale_base,
                b_scale_base,
                gl.maximum(NUM_K_ITER - (NUM_BUFFERS - 1), 0) + i + 1,
                NUM_K_ITER - 1,
                stride_ascale_k,
                stride_bscale_k,
            )
        if not SCALAR_B_SCALE:
            cur_b_scale = smem_b_scale.load(layout=gl.SliceLayout(0, wmma_layout))
        acc = _scaled_wmma(
            acc, zeros, cur_a, cur_b, cur_a_scale, cur_b_scale, SCALAR_B_SCALE, True
        )
        a_scale, b_scale = _load_scales(
            a_ptr,
            b_ptr,
            offs_a_scale,
            offs_b_scale,
            b_scale_scalar_off,
            SCALAR_B_SCALE,
            True,
            cache_modifier,
        )
        wait_tiles((NUM_BUFFERS - 3 - i) * TDM_OPS_PER_STAGE, num_ctas)
        num_computes += 1
        cur_a, cur_b = _read_tile(
            smem_a,
            smem_b,
            num_computes % NUM_BUFFERS,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            True,
            dot_a_layout,
            dot_b_layout,
        )
        if SCALAR_B_SCALE:
            cur_b_scale = b_scale
        else:
            smem_b_scale.store(b_scale)
        cur_a_scale = a_scale

    if not SCALAR_B_SCALE:
        cur_b_scale = smem_b_scale.load(layout=gl.SliceLayout(0, wmma_layout))
    return _scaled_wmma(
        acc, zeros, cur_a, cur_b, cur_a_scale, cur_b_scale, SCALAR_B_SCALE, True
    )


@gluon.jit
def _k_loop_plain(
    acc,
    zeros,
    a_desc,
    b_desc,
    smem_a,
    smem_b,
    smem_a_scale,
    smem_b_scale,
    a_scale_ptr,
    b_scale_ptr,
    offs_a_scale,
    offs_b_scale,
    b_scale_scalar_off,
    stride_ascale_k,
    stride_bscale_k,
    off_am,
    off_bn,
    NUM_K_ITER,
    BLOCK_SIZE_N: gl.constexpr,
    BLOCK_SIZE_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    B_PRESHUFFLED: gl.constexpr,
    B_K_ELEMS: gl.constexpr,
    TDM_OPS_PER_STAGE: gl.constexpr,
    SCALAR_B_SCALE: gl.constexpr,
    EVEN_SPLITS: gl.constexpr,
    TDM_FUSION: gl.constexpr,
    num_warps: gl.constexpr,
    num_ctas: gl.constexpr,
    cache_modifier: gl.constexpr,
    wmma_layout: gl.constexpr,
    dot_a_layout: gl.constexpr,
    dot_b_layout: gl.constexpr,
):
    """K loop that keeps both scales in LDS: the scales of the next tile load after its LDS
    read, and each WMMA is scaled by the two broadcast scale vectors. It runs B as (N, K),
    and preshuffled B in a cluster (B_K_ELEMS, B_PRESHUFFLED give the B layout)."""
    a_scale_base = a_scale_ptr
    b_scale_base = b_scale_ptr
    a_scale, b_scale = _load_scales(
        a_scale_ptr,
        b_scale_ptr,
        offs_a_scale,
        offs_b_scale,
        b_scale_scalar_off,
        SCALAR_B_SCALE,
        False,
        cache_modifier,
    )
    num_loads = 0
    num_computes = 0
    for _ in gl.static_range(NUM_BUFFERS - 1):
        _issue_tile_loads(
            a_desc,
            b_desc,
            smem_a,
            smem_b,
            num_loads,
            off_am,
            off_bn,
            BLOCK_SIZE_K,
            B_K_ELEMS,
            NUM_BUFFERS,
            num_warps,
            TDM_FUSION,
        )
        num_loads += 1
    wait_tiles((NUM_BUFFERS - 2) * TDM_OPS_PER_STAGE, num_ctas)
    cur_a, cur_b = _read_tile(
        smem_a,
        smem_b,
        0,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        B_PRESHUFFLED,
        dot_a_layout,
        dot_b_layout,
    )
    smem_a_scale.store(a_scale)
    if not SCALAR_B_SCALE:
        smem_b_scale.store(b_scale)
    cur_b_scale = b_scale

    for _ in range(NUM_K_ITER - (NUM_BUFFERS - 1)):
        cur_a_scale = smem_a_scale.load(layout=gl.SliceLayout(1, wmma_layout))
        if not SCALAR_B_SCALE:
            cur_b_scale = smem_b_scale.load(layout=gl.SliceLayout(0, wmma_layout))
        acc = _scaled_wmma(
            acc, zeros, cur_a, cur_b, cur_a_scale, cur_b_scale, SCALAR_B_SCALE, False
        )
        _issue_tile_loads(
            a_desc,
            b_desc,
            smem_a,
            smem_b,
            num_loads,
            off_am,
            off_bn,
            BLOCK_SIZE_K,
            B_K_ELEMS,
            NUM_BUFFERS,
            num_warps,
            TDM_FUSION,
        )
        wait_tiles((NUM_BUFFERS - 2) * TDM_OPS_PER_STAGE, num_ctas)
        num_loads += 1
        num_computes += 1
        cur_a, cur_b = _read_tile(
            smem_a,
            smem_b,
            num_computes % NUM_BUFFERS,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            B_PRESHUFFLED,
            dot_a_layout,
            dot_b_layout,
        )
        a_scale_ptr += stride_ascale_k
        b_scale_ptr += stride_bscale_k
        a_scale, b_scale = _load_scales(
            a_scale_ptr,
            b_scale_ptr,
            offs_a_scale,
            offs_b_scale,
            b_scale_scalar_off,
            SCALAR_B_SCALE,
            False,
            cache_modifier,
        )
        smem_a_scale.store(a_scale)
        if not SCALAR_B_SCALE:
            smem_b_scale.store(b_scale)
        cur_b_scale = b_scale

    # Drain the tiles in flight.
    cur_a_scale = smem_a_scale.load(layout=gl.SliceLayout(1, wmma_layout))
    if not SCALAR_B_SCALE:
        cur_b_scale = smem_b_scale.load(layout=gl.SliceLayout(0, wmma_layout))
    for i in gl.static_range(NUM_BUFFERS - 2):
        wait_tiles((NUM_BUFFERS - 3 - i) * TDM_OPS_PER_STAGE, num_ctas)
        if EVEN_SPLITS:
            a_scale_ptr += stride_ascale_k
            b_scale_ptr += stride_bscale_k
            a_ptr, b_ptr = a_scale_ptr, b_scale_ptr
        else:
            # A split shorter than the pipeline has no scales past its last group.
            a_ptr, b_ptr = _clamped_scale_ptrs(
                a_scale_base,
                b_scale_base,
                gl.maximum(NUM_K_ITER - (NUM_BUFFERS - 1), 0) + i + 1,
                NUM_K_ITER - 1,
                stride_ascale_k,
                stride_bscale_k,
            )
        a_scale, b_scale = _load_scales(
            a_ptr,
            b_ptr,
            offs_a_scale,
            offs_b_scale,
            b_scale_scalar_off,
            SCALAR_B_SCALE,
            False,
            cache_modifier,
        )
        next_a, next_b = _read_tile(
            smem_a,
            smem_b,
            (num_computes + 1) % NUM_BUFFERS,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            B_PRESHUFFLED,
            dot_a_layout,
            dot_b_layout,
        )
        acc = _scaled_wmma(
            acc, zeros, cur_a, cur_b, cur_a_scale, cur_b_scale, SCALAR_B_SCALE, False
        )
        cur_a = next_a
        cur_b = next_b
        num_computes += 1
        smem_a_scale.store(a_scale)
        if not SCALAR_B_SCALE:
            smem_b_scale.store(b_scale)
        cur_b_scale = b_scale
        cur_a_scale = smem_a_scale.load(layout=gl.SliceLayout(1, wmma_layout))
        if not SCALAR_B_SCALE:
            cur_b_scale = smem_b_scale.load(layout=gl.SliceLayout(0, wmma_layout))

    return _scaled_wmma(
        acc, zeros, cur_a, cur_b, cur_a_scale, cur_b_scale, SCALAR_B_SCALE, False
    )


@triton.heuristics(
    {
        "EVEN_K": lambda args: args["K"] % args["BLOCK_SIZE_K"] == 0,
    }
)
@gluon.jit(repr=_gemm_a8w8_blockscale_repr)
def gemm_a8w8_blockscale_gfx1250(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_ck,
    stride_cm,
    stride_cn,
    stride_ascale_m,
    stride_ascale_k,
    stride_bscale_n,
    stride_bscale_k,
    B_PRESHUFFLED: gl.constexpr,
    GROUP_K: gl.constexpr,
    GROUP_N: gl.constexpr,
    BLOCK_SIZE_M: gl.constexpr,
    BLOCK_SIZE_N: gl.constexpr,
    BLOCK_SIZE_K: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    NUM_KSPLIT: gl.constexpr,
    SPLITK_BLOCK_SIZE: gl.constexpr,
    EVEN_K: gl.constexpr,
    EVEN_SPLITS: gl.constexpr,
    num_warps: gl.constexpr,
    warp_bases: gl.constexpr,
    cache_modifier: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    waves_per_eu: gl.constexpr,
    num_ctas: gl.constexpr,
    TDM_FUSION: gl.constexpr,
    REGISTER_STORE: gl.constexpr,
    B2B_WMMA: gl.constexpr,
    coalesced_store_layout: gl.constexpr,
):
    """FP8 x FP8 GEMM with block scales: C = (A * a_scale) @ (B * b_scale).T.

    A is (M, K). B is (N, K), or with B_PRESHUFFLED preshuffled on the host into
    (N // 16, K * 16). a_scale has one value per row and GROUP_K elements of K;
    b_scale one per GROUP_N x GROUP_K block. A K tile is one scale group
    (BLOCK_SIZE_K == GROUP_K), so each WMMA result is scaled before it is added.
    Each B layout has its own K-loop schedule of the scales: _k_loop_preshuffled for
    preshuffled B in one CTA, _k_loop_plain otherwise.

    BLOCK_SIZE_M x BLOCK_SIZE_N is the tile of a cluster of num_ctas CTAs. TDM streams
    the K tiles NUM_BUFFERS - 1 deep. With split-K, c_ptr is the fp32 (NUM_KSPLIT, M, N)
    slab of the partial tiles. EVEN_SPLITS: every split has SPLITK_BLOCK_SIZE elements of K
    (the host knows K); else the last split is shorter. The body does not read
    waves_per_eu: Triton gives it to the compiler as the amdgpu-waves-per-eu hint.
    """
    CTAS_M: gl.constexpr = cluster_shape(num_ctas, BLOCK_SIZE_M, BLOCK_SIZE_N)[0]
    CTAS_N: gl.constexpr = num_ctas // CTAS_M
    # One element of K is 16 bytes along a preshuffled B row.
    B_K_ELEMS: gl.constexpr = 16 if B_PRESHUFFLED else 1
    # async_wait counts TDM ops in flight: two copies per stage, or one fused op.
    TDM_OPS_PER_STAGE: gl.constexpr = 1 if TDM_FUSION else 2
    # When one scale group covers the whole tile, all columns share one B scale.
    SCALAR_B_SCALE: gl.constexpr = (GROUP_N >= BLOCK_SIZE_N) and (
        GROUP_K >= BLOCK_SIZE_K
    )

    gl.static_assert(NUM_BUFFERS >= 2)
    gl.static_assert(BLOCK_SIZE_K == GROUP_K)
    gl.static_assert(REGISTER_STORE >= 0 and REGISTER_STORE <= 2)
    gl.static_assert(REGISTER_STORE != 2 or num_ctas == 1)

    if B2B_WMMA:
        enable_b2b_wmma()

    # ---- program -> (output tile, K split) ----
    pid_unified = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = gl.cdiv(N, BLOCK_SIZE_N)
    GRID_MN = num_pid_m * num_pid_n
    pid_k = pid_unified // GRID_MN
    pid = pid_unified % GRID_MN
    if NUM_KSPLIT == 1:
        pid_m, pid_n = pid_grid(pid, num_pid_m, num_pid_n, GROUP_SIZE_M=GROUP_SIZE_M)
    else:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

    k_split_offset = pid_k * SPLITK_BLOCK_SIZE
    K_local = K - k_split_offset
    if NUM_KSPLIT > 1:
        if EVEN_SPLITS:
            K_local = SPLITK_BLOCK_SIZE
        else:
            # The last split is shorter than SPLITK_BLOCK_SIZE.
            K_local = gl.minimum(K_local, SPLITK_BLOCK_SIZE)
    NUM_K_ITER = gl.cdiv(K_local, BLOCK_SIZE_K)

    # ---- layouts. The CGA bases are [] for one CTA. ----
    cga_c: gl.constexpr = cga_bases(CTAS_M, CTAS_N)
    CGA_A: gl.constexpr = cga_drop_k(cga_c, 0)  # A is (M, K)
    CGA_B_NK: gl.constexpr = cga_swap(cga_drop_k(cga_c, 1))  # B is stored N-major
    wmma_layout: gl.constexpr = make_wmma_layout(warp_bases, cga_c, 128)
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )
    tdm_shared_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_SIZE_K, 8]], [BLOCK_SIZE_M, BLOCK_SIZE_K], [1, 0], CGA_A
    )
    if B_PRESHUFFLED:
        tdm_shared_b: gl.constexpr = gl.SwizzledSharedLayout(
            vec=1, per_phase=1, max_phase=1, order=[1, 0], cga_layout=CGA_B_NK
        )
    else:
        tdm_shared_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[BLOCK_SIZE_K, 8]], [BLOCK_SIZE_N, BLOCK_SIZE_K], [1, 0], CGA_B_NK
        )

    # ---- scale addressing: one scale per row of A, one per GROUP_N columns of B ----
    offs_am = (
        pid_m * BLOCK_SIZE_M
        + gl.arange(0, BLOCK_SIZE_M, layout=gl.SliceLayout(1, wmma_layout))
    ) % M
    offs_bn = (
        pid_n * BLOCK_SIZE_N
        + gl.arange(0, BLOCK_SIZE_N, layout=gl.SliceLayout(0, wmma_layout))
    ) % N
    offs_a_scale = offs_am * stride_ascale_m
    offs_b_scale = (offs_bn // GROUP_N) * stride_bscale_n
    b_scale_scalar_off = ((pid_n * BLOCK_SIZE_N) // GROUP_N) * stride_bscale_n
    a_scale_ptr += (k_split_offset // GROUP_K) * stride_ascale_k
    b_scale_ptr += (k_split_offset // GROUP_K) * stride_bscale_k

    # ---- TDM descriptors and LDS ----
    off_am = pid_m * BLOCK_SIZE_M
    off_bn = pid_n * (BLOCK_SIZE_N // B_K_ELEMS)
    a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=a_ptr + k_split_offset * stride_ak,
        shape=(M, K_local),
        strides=(stride_am, stride_ak),
        block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_K),
        layout=tdm_shared_a,
    )
    b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=b_ptr + k_split_offset * B_K_ELEMS * stride_bk,
        shape=(gl.cdiv(N, B_K_ELEMS), K_local * B_K_ELEMS),
        strides=(stride_bn, stride_bk),
        block_shape=(BLOCK_SIZE_N // B_K_ELEMS, BLOCK_SIZE_K * B_K_ELEMS),
        layout=tdm_shared_b,
    )
    smem_a = gl.allocate_shared_memory(
        a_desc.dtype, shape=[NUM_BUFFERS] + a_desc.block_shape, layout=tdm_shared_a
    )
    smem_b = gl.allocate_shared_memory(
        b_desc.dtype, shape=[NUM_BUFFERS] + b_desc.block_shape, layout=tdm_shared_b
    )
    # Scale vectors in LDS: the store waits for their load off the WMMA path.
    shared_scale_m: gl.constexpr = gl.SwizzledSharedLayout(
        vec=16, per_phase=2, max_phase=8, order=[0], cga_layout=cga_slice(cga_c, 0)
    )
    shared_scale_n: gl.constexpr = gl.SwizzledSharedLayout(
        vec=16, per_phase=2, max_phase=8, order=[0], cga_layout=cga_slice(cga_c, 1)
    )
    smem_b_scale = None
    if not SCALAR_B_SCALE:
        smem_b_scale = gl.allocate_shared_memory(
            gl.float32, [BLOCK_SIZE_N], layout=shared_scale_n
        )

    acc_dtype = gl.float32 if c_ptr.type.element_ty != gl.int8 else gl.int32
    acc = gl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype, layout=wmma_layout)
    zeros = gl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype, layout=wmma_layout)

    # With a cluster, the preshuffled schedule deadlocks on large grids: both B layouts
    # then take the plain schedule.
    if B_PRESHUFFLED and num_ctas == 1:
        acc = _k_loop_preshuffled(
            acc,
            zeros,
            a_desc,
            b_desc,
            smem_a,
            smem_b,
            smem_b_scale,
            a_scale_ptr,
            b_scale_ptr,
            offs_a_scale,
            offs_b_scale,
            b_scale_scalar_off,
            stride_ascale_k,
            stride_bscale_k,
            off_am,
            off_bn,
            NUM_K_ITER,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            NUM_BUFFERS,
            TDM_OPS_PER_STAGE,
            SCALAR_B_SCALE,
            EVEN_SPLITS,
            TDM_FUSION,
            num_warps,
            num_ctas,
            cache_modifier,
            wmma_layout,
            dot_a_layout,
            dot_b_layout,
        )
    else:
        smem_a_scale = gl.allocate_shared_memory(
            gl.float32, [BLOCK_SIZE_M], layout=shared_scale_m
        )
        acc = _k_loop_plain(
            acc,
            zeros,
            a_desc,
            b_desc,
            smem_a,
            smem_b,
            smem_a_scale,
            smem_b_scale,
            a_scale_ptr,
            b_scale_ptr,
            offs_a_scale,
            offs_b_scale,
            b_scale_scalar_off,
            stride_ascale_k,
            stride_bscale_k,
            off_am,
            off_bn,
            NUM_K_ITER,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            NUM_BUFFERS,
            B_PRESHUFFLED,
            B_K_ELEMS,
            TDM_OPS_PER_STAGE,
            SCALAR_B_SCALE,
            EVEN_SPLITS,
            TDM_FUSION,
            num_warps,
            num_ctas,
            cache_modifier,
            wmma_layout,
            dot_a_layout,
            dot_b_layout,
        )

    c_elem_bits: gl.constexpr = c_ptr.type.element_ty.primitive_bitwidth
    tdm_shared_c: gl.constexpr = create_tdm_store_layout(
        BLOCK_SIZE_M, BLOCK_SIZE_N, CTAS_N, cga_c, c_elem_bits
    )
    store_c_tile(
        acc,
        c_ptr + pid_k * stride_ck,
        M,
        N,
        stride_cm,
        stride_cn,
        pid_m,
        pid_n,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        REGISTER_STORE,
        tdm_shared_c,
        coalesced_store_layout,
    )
