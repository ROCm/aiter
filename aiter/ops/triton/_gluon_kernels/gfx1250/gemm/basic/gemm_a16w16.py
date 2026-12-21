# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math

import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from aiter.ops.triton._gluon_kernels.common.utils import cluster_shape
from aiter.ops.triton._gluon_kernels.gfx1250.gemm.common import (
    cga_bases,
    cga_drop_k,
    cga_swap,
    enable_b2b_wmma,
    store_c_tile,
    tdm_load_pair,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_gemm_a16w16_repr = make_kernel_repr(
    "gemm_a16w16_gfx1250",
    [
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_K",
        "NUM_BUFFERS",
        "LAYOUT",
        "num_warps",
        "num_ctas",
        "TDM_FUSION",
        "REGISTER_STORE",
        "B2B_WMMA",
        "READ_AHEAD",
        "USE_ACTIVATION",
        "ADD_BIAS",
    ],
)


# TDM encodes log2(pad interval in dwords) - 1 in a 3-bit field, so the
# interval cannot exceed 2^8 = 256 dwords (TDMUtility.cpp createTDMDescriptor
# asserts log2PadIntervalDwords <= 8).
_MAX_PAD_INTERVAL_DWORDS = 256


def _pad_interval(extent, elem_bits):
    """Largest encodable pad interval, in elements, not exceeding `extent`."""
    return min(extent, _MAX_PAD_INTERVAL_DWORDS * 32 // elem_bits)


def create_shared_layouts(
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    LAYOUT: gl.constexpr,
    elem_bits: int = 16,
    elem_bits_b: int | None = None,
):
    """elem_bits sizes A's pad interval; elem_bits_b sizes B's (defaults to elem_bits)."""
    if elem_bits_b is None:
        elem_bits_b = elem_bits
    if LAYOUT[0] == "T":
        SHARED_LAYOUT_A: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[_pad_interval(BLOCK_K, elem_bits), 8]], [BLOCK_M, BLOCK_K], [1, 0]
        )
    else:
        SHARED_LAYOUT_A: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[_pad_interval(BLOCK_M, elem_bits), 8]], [BLOCK_K, BLOCK_M], [1, 0]
        )

    if LAYOUT[1] == "T":
        SHARED_LAYOUT_B: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[_pad_interval(BLOCK_N, elem_bits_b), 16]], [BLOCK_K, BLOCK_N], [1, 0]
        )
    else:
        SHARED_LAYOUT_B: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[_pad_interval(BLOCK_K, elem_bits_b), 8]], [BLOCK_N, BLOCK_K], [1, 0]
        )

    return (SHARED_LAYOUT_A, SHARED_LAYOUT_B)


def create_wmma_layouts(num_warps, warp_bases=None):
    if warp_bases is None:
        warp_bases = []
        for i in range(int(math.log2(num_warps))):
            if i == 0:
                warp_bases.append((0, 1))
            else:
                warp_bases.append((1 << (i - 1), 0))
    warp_bases = tuple(tuple(base) for base in warp_bases)

    wmma_layout = gl.amd.AMDWMMALayout(
        version=3, transposed=True, warp_bases=warp_bases, instr_shape=[16, 16, 32]
    )
    operand_a = gl.DotOperandLayout(operand_index=0, parent=wmma_layout, k_width=8)
    operand_b = gl.DotOperandLayout(operand_index=1, parent=wmma_layout, k_width=8)
    return (wmma_layout, operand_a, operand_b)


@gluon.jit
def _advance_descriptors(a_desc, b_desc, LAYOUT: gl.constexpr, BLOCK_K: gl.constexpr):
    """Move the A and B descriptors one K tile on. The bounds do not move: only the last
    tile needs them (_set_last_tile_bounds)."""
    if LAYOUT[0] == "T":
        a_step: gl.constexpr = [0, BLOCK_K]  # A is (M, K)
    else:
        a_step: gl.constexpr = [BLOCK_K, 0]  # A is (K, M)
    if LAYOUT[1] == "T":
        b_step: gl.constexpr = [BLOCK_K, 0]  # B is (K, N)
    else:
        b_step: gl.constexpr = [0, BLOCK_K]  # B is (N, K)
    a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(a_desc, add_offsets=a_step)
    b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(b_desc, add_offsets=b_step)
    return a_desc, b_desc


@gluon.jit
def _set_last_tile_bounds(
    a_desc,
    b_desc,
    rows_m,
    cols_n,
    k_left,
    LAYOUT: gl.constexpr,
):
    """Give the descriptors at the last K tile its true extent (k_left elements of K, the
    rows_m x cols_n rest of the output tile), so TDM zero-fills past K."""
    if LAYOUT[0] == "T":
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, set_bounds=[rows_m, k_left]
        )
    else:
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, set_bounds=[k_left, rows_m]
        )
    if LAYOUT[1] == "T":
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, set_bounds=[k_left, cols_n]
        )
    else:
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, set_bounds=[cols_n, k_left]
        )
    return a_desc, b_desc


@gluon.jit
def _issue_tile_loads(
    a_desc,
    b_desc,
    smem_a,
    smem_b,
    slot,
    num_warps: gl.constexpr,
    TDM_FUSION: gl.constexpr,
):
    """Copy the A and B tiles at the descriptor positions into LDS slot slot."""
    if TDM_FUSION:
        tdm_load_pair(a_desc, smem_a.index(slot), b_desc, smem_b.index(slot), num_warps)  # fmt: skip
    else:
        gl.amd.gfx1250.tdm.async_load(a_desc, [0, 0], smem_a.index(slot))
        gl.amd.gfx1250.tdm.async_load(b_desc, [0, 0], smem_b.index(slot))


@gluon.jit
def _read_tile(
    smem_a,
    smem_b,
    slot,
    LAYOUT: gl.constexpr,
    dot_a_layout: gl.constexpr,
    dot_b_layout: gl.constexpr,
):
    """Read the A (M, K) and B (K, N) tiles of LDS slot slot into the WMMA operand layouts."""
    a_view = smem_a.index(slot)
    if LAYOUT[0] != "T":
        a_view = a_view.permute([1, 0])
    b_view = smem_b.index(slot)
    if LAYOUT[1] != "T":
        b_view = b_view.permute([1, 0])
    a = gl.amd.cdna4.async_copy.load_shared_relaxed(a_view, dot_a_layout)
    b = gl.amd.cdna4.async_copy.load_shared_relaxed(b_view, dot_b_layout)
    return a, b


@gluon.jit
def _wait_tiles(PENDING: gl.constexpr, num_ctas: gl.constexpr):
    """Wait until at most PENDING TDM ops are in flight, in step with the CTAs of the cluster."""
    # cluster.arrive/wait keep the CTAs of a cluster in step, so their fetches multicast.
    if num_ctas > 1:
        gl.amd.gfx1250.cluster.arrive()
    gl.amd.gfx1250.tdm.async_wait(PENDING)
    if num_ctas > 1:
        gl.amd.gfx1250.cluster.wait()


@gluon.jit(repr=_gemm_a16w16_repr)
def gemm_a16w16_gfx1250(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    LAYOUT: gl.constexpr,
    warp_bases: gl.constexpr,
    num_warps: gl.constexpr,
    num_ctas: gl.constexpr,
    TDM_FUSION: gl.constexpr,
    REGISTER_STORE: gl.constexpr,
    B2B_WMMA: gl.constexpr,
    READ_AHEAD: gl.constexpr,
    coalesced_store_layout: gl.constexpr,
    activation: gl.constexpr,
    USE_ACTIVATION: gl.constexpr,
    ADD_BIAS: gl.constexpr,
):
    """16-bit GEMM: C = activation(A @ B + bias).

    A is (M, K) and B is (K, N) as logical shapes. LAYOUT gives their storage: "T" for A
    stored (M, K) or B stored (K, N), "N" for the transposed storage.
    BLOCK_M x BLOCK_N is the tile of a cluster of num_ctas CTAs. TDM streams the K tiles
    into NUM_BUFFERS LDS slots. READ_AHEAD 1 reads the next tile from LDS while the WMMA
    of the current tile runs (NUM_BUFFERS - 1 tiles in flight, K tiles >= NUM_BUFFERS + 2);
    READ_AHEAD 0 reads each tile just before its WMMA (NUM_BUFFERS tiles in flight, one
    tile in registers, K tiles >= NUM_BUFFERS). The host clamps NUM_BUFFERS to fit.
    """
    CTAS_M: gl.constexpr = cluster_shape(num_ctas, BLOCK_M, BLOCK_N)[0]
    CTAS_N: gl.constexpr = num_ctas // CTAS_M
    # async_wait counts TDM ops in flight: two copies per stage, or one fused op.
    TDM_OPS_PER_STAGE: gl.constexpr = 1 if TDM_FUSION else 2
    # The TDM pad interval is at most 256 dwords: 512 16-bit elements.
    MAX_PAD: gl.constexpr = 512

    gl.static_assert(NUM_BUFFERS >= 2 or not READ_AHEAD)
    gl.static_assert(REGISTER_STORE >= 0 and REGISTER_STORE <= 2)
    gl.static_assert(REGISTER_STORE != 2 or num_ctas == 1)

    if B2B_WMMA:
        enable_b2b_wmma()

    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m
    NUM_K_ITER = gl.cdiv(K, BLOCK_K)

    # ---- layouts. The CGA bases are [] for one CTA. ----
    cga_c: gl.constexpr = cga_bases(CTAS_M, CTAS_N)
    CGA_A: gl.constexpr = cga_drop_k(cga_c, 0)  # A as (M, K)
    CGA_B: gl.constexpr = cga_drop_k(cga_c, 1)  # B as (K, N)
    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        3, True, warp_bases, [], [16, 16, 32], cga_layout=cga_c
    )
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )
    # The pad interval is one row of a CTA's tile in LDS.
    if LAYOUT[0] == "T":
        A_SHAPE: gl.constexpr = [BLOCK_M, BLOCK_K]
        shared_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[min(BLOCK_K, MAX_PAD), 8]], A_SHAPE, [1, 0], CGA_A
        )
    else:
        A_SHAPE: gl.constexpr = [BLOCK_K, BLOCK_M]
        shared_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[min(BLOCK_M // CTAS_M, MAX_PAD), 8]], A_SHAPE, [1, 0], cga_swap(CGA_A)
        )
    if LAYOUT[1] == "T":
        B_SHAPE: gl.constexpr = [BLOCK_K, BLOCK_N]
        shared_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[min(BLOCK_N // CTAS_N, MAX_PAD), 16]], B_SHAPE, [1, 0], CGA_B
        )
    else:
        B_SHAPE: gl.constexpr = [BLOCK_N, BLOCK_K]
        shared_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[min(BLOCK_K, MAX_PAD), 8]], B_SHAPE, [1, 0], cga_swap(CGA_B)
        )

    # ---- TDM descriptors from this tile's (M, N) offset; they step only along K ----
    a_base = a_ptr + pid_m * BLOCK_M * stride_am
    b_base = b_ptr + pid_n * BLOCK_N * stride_bn
    if LAYOUT[0] == "T":
        a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=a_base,
            shape=(M - pid_m * BLOCK_M, K),
            strides=(stride_am, stride_ak),
            block_shape=A_SHAPE,
            layout=shared_a,
        )
    else:
        a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=a_base,
            shape=(K, M - pid_m * BLOCK_M),
            strides=(stride_ak, stride_am),
            block_shape=A_SHAPE,
            layout=shared_a,
        )
    if LAYOUT[1] == "T":
        b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=b_base,
            shape=(K, N - pid_n * BLOCK_N),
            strides=(stride_bk, stride_bn),
            block_shape=B_SHAPE,
            layout=shared_b,
        )
    else:
        b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=b_base,
            shape=(N - pid_n * BLOCK_N, K),
            strides=(stride_bn, stride_bk),
            block_shape=B_SHAPE,
            layout=shared_b,
        )
    smem_a = gl.allocate_shared_memory(
        a_ptr.type.element_ty, shape=[NUM_BUFFERS] + A_SHAPE, layout=shared_a
    )
    smem_b = gl.allocate_shared_memory(
        b_ptr.type.element_ty, shape=[NUM_BUFFERS] + B_SHAPE, layout=shared_b
    )

    acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=wmma_layout)

    # ---------------- Prologue: NUM_BUFFERS - 1 tiles in flight ----------------
    for i in gl.static_range(NUM_BUFFERS - 1):
        _issue_tile_loads(a_desc, b_desc, smem_a, smem_b, i, num_warps, TDM_FUSION)
        a_desc, b_desc = _advance_descriptors(a_desc, b_desc, LAYOUT, BLOCK_K)
    load_idx = NUM_BUFFERS - 1
    compute_idx = 0
    # The last K tile is peeled off: its load gets the true K extent.
    rows_m = M - pid_m * BLOCK_M
    cols_n = N - pid_n * BLOCK_N
    k_left = K - (NUM_K_ITER - 1) * BLOCK_K

    if READ_AHEAD:
        # Each step: the WMMA of the current tile, the TDM copy of a later tile, then the
        # next tile from LDS, so the LDS reads run with the matrix op (two tiles in
        # registers). The host keeps NUM_K_ITER >= NUM_BUFFERS + 2.
        _wait_tiles((NUM_BUFFERS - 2) * TDM_OPS_PER_STAGE, num_ctas)
        cur_a, cur_b = _read_tile(smem_a, smem_b, 0, LAYOUT, dot_a_layout, dot_b_layout)  # fmt: skip
        # The first step is peeled off: the loop starts on operands already read.
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
        _issue_tile_loads(a_desc, b_desc, smem_a, smem_b, load_idx % NUM_BUFFERS, num_warps, TDM_FUSION)  # fmt: skip
        a_desc, b_desc = _advance_descriptors(a_desc, b_desc, LAYOUT, BLOCK_K)
        _wait_tiles((NUM_BUFFERS - 2) * TDM_OPS_PER_STAGE, num_ctas)
        load_idx += 1
        next_a, next_b = _read_tile(smem_a, smem_b, (compute_idx + 1) % NUM_BUFFERS, LAYOUT, dot_a_layout, dot_b_layout)  # fmt: skip
        cur_a = next_a
        cur_b = next_b
        compute_idx += 1
        for _ in range(NUM_K_ITER - NUM_BUFFERS - 1):
            acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
            _issue_tile_loads(a_desc, b_desc, smem_a, smem_b, load_idx % NUM_BUFFERS, num_warps, TDM_FUSION)  # fmt: skip
            a_desc, b_desc = _advance_descriptors(a_desc, b_desc, LAYOUT, BLOCK_K)
            _wait_tiles((NUM_BUFFERS - 2) * TDM_OPS_PER_STAGE, num_ctas)
            load_idx += 1
            next_a, next_b = _read_tile(smem_a, smem_b, (compute_idx + 1) % NUM_BUFFERS, LAYOUT, dot_a_layout, dot_b_layout)  # fmt: skip
            cur_a = next_a
            cur_b = next_b
            compute_idx += 1
        # The last tile's load.
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
        a_desc, b_desc = _set_last_tile_bounds(a_desc, b_desc, rows_m, cols_n, k_left, LAYOUT)  # fmt: skip
        _issue_tile_loads(a_desc, b_desc, smem_a, smem_b, load_idx % NUM_BUFFERS, num_warps, TDM_FUSION)  # fmt: skip
        _wait_tiles((NUM_BUFFERS - 2) * TDM_OPS_PER_STAGE, num_ctas)
        load_idx += 1
        next_a, next_b = _read_tile(smem_a, smem_b, (compute_idx + 1) % NUM_BUFFERS, LAYOUT, dot_a_layout, dot_b_layout)  # fmt: skip
        cur_a = next_a
        cur_b = next_b
        compute_idx += 1
        # Drain the tiles in flight.
        for i in gl.static_range(NUM_BUFFERS - 2):
            _wait_tiles((NUM_BUFFERS - 3 - i) * TDM_OPS_PER_STAGE, num_ctas)
            next_a, next_b = _read_tile(smem_a, smem_b, (compute_idx + 1) % NUM_BUFFERS, LAYOUT, dot_a_layout, dot_b_layout)  # fmt: skip
            acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
            cur_a = next_a
            cur_b = next_b
            compute_idx += 1
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
    else:
        # Each step: the TDM copy of a later tile, then the current tile from LDS just
        # before its WMMA (one tile in registers, NUM_BUFFERS tiles in flight).
        # The host keeps NUM_K_ITER >= NUM_BUFFERS.
        for _ in range(NUM_K_ITER - NUM_BUFFERS):
            _issue_tile_loads(a_desc, b_desc, smem_a, smem_b, load_idx % NUM_BUFFERS, num_warps, TDM_FUSION)  # fmt: skip
            _wait_tiles((NUM_BUFFERS - 1) * TDM_OPS_PER_STAGE, num_ctas)
            a_desc, b_desc = _advance_descriptors(a_desc, b_desc, LAYOUT, BLOCK_K)
            load_idx += 1
            cur_a, cur_b = _read_tile(smem_a, smem_b, compute_idx % NUM_BUFFERS, LAYOUT, dot_a_layout, dot_b_layout)  # fmt: skip
            acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
            compute_idx += 1
        # The last tile's load.
        a_desc, b_desc = _set_last_tile_bounds(a_desc, b_desc, rows_m, cols_n, k_left, LAYOUT)  # fmt: skip
        _issue_tile_loads(a_desc, b_desc, smem_a, smem_b, load_idx % NUM_BUFFERS, num_warps, TDM_FUSION)  # fmt: skip
        _wait_tiles((NUM_BUFFERS - 1) * TDM_OPS_PER_STAGE, num_ctas)
        load_idx += 1
        cur_a, cur_b = _read_tile(smem_a, smem_b, compute_idx % NUM_BUFFERS, LAYOUT, dot_a_layout, dot_b_layout)  # fmt: skip
        acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
        compute_idx += 1
        # Drain the tiles in flight.
        for i in gl.static_range(NUM_BUFFERS - 1):
            _wait_tiles((NUM_BUFFERS - 2 - i) * TDM_OPS_PER_STAGE, num_ctas)
            cur_a, cur_b = _read_tile(smem_a, smem_b, compute_idx % NUM_BUFFERS, LAYOUT, dot_a_layout, dot_b_layout)  # fmt: skip
            acc = gl.amd.gfx1250.wmma(cur_a, cur_b, acc)
            compute_idx += 1

    if ADD_BIAS:
        offs_bias = pid_n * BLOCK_N + gl.arange(
            0, BLOCK_N, layout=gl.SliceLayout(0, wmma_layout)
        )
        bias_vals = gl.load(bias_ptr + offs_bias, mask=offs_bias < N, other=0.0)
        acc = acc + bias_vals[None, :]
    if USE_ACTIVATION:
        acc = activation(acc)

    # The padding interval of the TDM store is the row of the per-CTA tile.
    shared_c: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_N // CTAS_N, 8]], [BLOCK_M, BLOCK_N], [1, 0], cga_c
    )
    store_c_tile(acc, c_ptr, M, N, stride_cm, stride_cn, pid_m, pid_n, BLOCK_M, BLOCK_N, REGISTER_STORE, shared_c, coalesced_store_layout)  # fmt: skip
