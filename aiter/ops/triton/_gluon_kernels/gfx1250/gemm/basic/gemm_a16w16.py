# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math

import triton.experimental.gluon.language as gl
from triton._C.libtriton.gluon_ir import make_cga_layout
from triton.experimental import gluon

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_GLUON_REPR_KEYS = [
    "BLOCK_M",
    "BLOCK_N",
    "BLOCK_K",
    "NUM_BUFFERS",
    "LAYOUT",
    "USE_ACTIVATION",
    "ADD_BIAS",
]

_gemm_a16w16_bandwidth_bound_repr = make_kernel_repr(
    "_gemm_a16w16_gfx1250_bandwidth_bound_kernel",
    _GLUON_REPR_KEYS + ["NUM_CTAS", "GROUP_SIZE_M", "B2B_WMMA", "TDM_STORE"],
)

_gemm_a16w16_compute_bound_repr = make_kernel_repr(
    "_gemm_a16w16_gfx1250_compute_bound_kernel",
    _GLUON_REPR_KEYS
    + ["REGISTER_STORE", "NUM_CTAS", "GROUP_SIZE_M", "B2B_WMMA", "SLICED_K"],
)


def create_store_layout(BLOCK_N, num_warps, elem_bits=16):
    """Blocked layout for the compute_bound kernel's coalesced register store: 16-byte vectors along N."""
    vec = min(128 // elem_bits, BLOCK_N)
    tpw_n = min(32, BLOCK_N // vec)
    tpw_m = 32 // tpw_n
    return gl.BlockedLayout([1, vec], [tpw_m, tpw_n], [num_warps, 1], [1, 0])


# TDM encodes log2(pad interval in dwords) - 1 in a 3-bit field, so the
# interval cannot exceed 2^8 = 256 dwords (TDMUtility.cpp createTDMDescriptor
# asserts log2PadIntervalDwords <= 8).
_MAX_PAD_INTERVAL_DWORDS = 256

# An M-major A tile is read with ds_load_tr16_b128 down its rows. A pad at least
# every LDS line (256 B) keeps those reads conflict-free; when a row is shorter
# than a line, padding every row only costs LDS.
_LDS_LINE_BYTES = 256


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
    ctas_per_cga=(1, 1),
    cga_a=(),
    cga_b=(),
):
    """elem_bits sizes A's pad interval; elem_bits_b sizes B's (defaults to elem_bits).

    For a workgroup cluster, BLOCK_M/BLOCK_N are cluster-wide, cga_a/cga_b are the CTA bases of
    the A ([M, K]) and B ([K, N]) operand layouts, and each pad interval is bounded by the
    per-CTA extent of the inner dimension, except that an M-major A pads at most once per
    LDS line (see _LDS_LINE_BYTES).
    """
    if elem_bits_b is None:
        elem_bits_b = elem_bits
    cta_m = BLOCK_M // ctas_per_cga[0]
    cta_n = BLOCK_N // ctas_per_cga[1]
    swap = lambda bases: [[y, x] for x, y in bases]
    if LAYOUT[0] == "T":
        SHARED_LAYOUT_A: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[_pad_interval(BLOCK_K, elem_bits), 8]],
            [BLOCK_M, BLOCK_K],
            [1, 0],
            list(cga_a),
        )
    else:
        SHARED_LAYOUT_A: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [
                [
                    _pad_interval(
                        max(cta_m, _LDS_LINE_BYTES * 8 // elem_bits), elem_bits
                    ),
                    8,
                ]
            ],
            [BLOCK_K, BLOCK_M],
            [1, 0],
            swap(cga_a),
        )

    if LAYOUT[1] == "T":
        SHARED_LAYOUT_B: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[_pad_interval(cta_n, elem_bits_b), 16]],
            [BLOCK_K, BLOCK_N],
            [1, 0],
            list(cga_b),
        )
    else:
        SHARED_LAYOUT_B: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[_pad_interval(BLOCK_K, elem_bits_b), 8]],
            [BLOCK_N, BLOCK_K],
            [1, 0],
            swap(cga_b),
        )

    return (SHARED_LAYOUT_A, SHARED_LAYOUT_B)


def create_shared_layout_c(BLOCK_M, BLOCK_N, ctas_per_cga=(1, 1), cga_layout=()):
    """LDS staging layout of C for the TDM store (acc -> LDS -> HBM)."""
    return gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_N // ctas_per_cga[1], 8]], [BLOCK_M, BLOCK_N], [1, 0], list(cga_layout)
    )


def create_wmma_layouts(num_warps, warp_bases=None, ctas_per_cga=(1, 1)):
    if warp_bases is None:
        warp_bases = []
        for i in range(int(math.log2(num_warps))):
            if i == 0:
                warp_bases.append((0, 1))
            else:
                warp_bases.append((1 << (i - 1), 0))
    warp_bases = tuple(tuple(base) for base in warp_bases)

    # A workgroup cluster of CTAS_M x CTAS_N CTAs shares one cluster-wide tile. The operand
    # layouts derived from this have zero CTA bases on the axis they do not split, so their
    # TDM loads multicast to the peers.
    cga_layout = []
    if tuple(ctas_per_cga) != (1, 1):
        cga_layout = make_cga_layout(list(ctas_per_cga), list(ctas_per_cga), [0, 1])
    wmma_layout = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=warp_bases,
        instr_shape=[16, 16, 32],
        cga_layout=cga_layout,
    )
    operand_a = gl.DotOperandLayout(operand_index=0, parent=wmma_layout, k_width=8)
    operand_b = gl.DotOperandLayout(operand_index=1, parent=wmma_layout, k_width=8)
    return (wmma_layout, operand_a, operand_b)


def create_sliced_k_layouts(num_warps, BLOCK_M, BLOCK_N, ctas_per_cga=(1, 1)):
    """Layouts of the compute_bound kernel with SLICED_K: wave w computes K slice w of every
    BLOCK_K stage for the whole CTA tile (a rank-3 [num_warps, BLOCK_M, BLOCK_N] WMMA layout), so
    each A and B element is read from LDS once per CTA. Also returns the fp32 LDS scratch layout
    and the register layout of the final sum over the slices."""

    cga = []
    if tuple(ctas_per_cga) != (1, 1):
        cga = make_cga_layout(list(ctas_per_cga), list(ctas_per_cga), [0, 1])
    cga_3d = [[0, m, n] for m, n in cga]
    wmma_layout = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=[[1 << i, 0, 0] for i in range(int(math.log2(num_warps)))],
        reg_bases=[],
        instr_shape=[16, 16, 32],
        cga_layout=cga_3d,
        rank=3,
    )
    operand_a = gl.DotOperandLayout(operand_index=0, parent=wmma_layout, k_width=8)
    operand_b = gl.DotOperandLayout(operand_index=1, parent=wmma_layout, k_width=8)
    cta_n = BLOCK_N // ctas_per_cga[1]
    red_smem = gl.PaddedSharedLayout.with_identity_for(
        [[cta_n, 4]], [num_warps, BLOCK_M, BLOCK_N], [2, 1, 0], cga_3d
    )
    tn = min(32, cta_n // 4)
    red_reg = gl.BlockedLayout(
        [num_warps, 1, 4], [1, 32 // tn, tn], [1, num_warps, 1], [2, 1, 0], cga_3d
    )
    return (wmma_layout, operand_a, operand_b, red_smem, red_reg)


@gluon.jit(repr=_gemm_a16w16_bandwidth_bound_repr)
def _gemm_a16w16_bandwidth_bound_kernel(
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
    SHARED_LAYOUT_A: gl.constexpr,
    SHARED_LAYOUT_B: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    OPERAND_LAYOUT_A: gl.constexpr,
    OPERAND_LAYOUT_B: gl.constexpr,
    activation: gl.constexpr,
    USE_ACTIVATION: gl.constexpr,
    ADD_BIAS: gl.constexpr,
    NUM_CTAS: gl.constexpr = 1,
    GROUP_SIZE_M: gl.constexpr = 0,
    B2B_WMMA: gl.constexpr = 0,
    TDM_STORE: gl.constexpr = 0,
    SHARED_LAYOUT_C: gl.constexpr = None,
):
    """NUM_CTAS > 1 runs one cluster-wide BLOCK_M x BLOCK_N tile per workgroup cluster (the
    layouts carry the CTA split). GROUP_SIZE_M > 0 orders the tiles in groups of that many tile
    rows. B2B_WMMA issues WMMAs back to back. TDM_STORE writes C through LDS with one TDM store.
    """
    # A cluster with a single LDS slot hangs under repeated launches.
    gl.static_assert(
        NUM_CTAS == 1 or NUM_BUFFERS >= 2, "a cluster needs NUM_BUFFERS >= 2"
    )
    if B2B_WMMA:
        # back-to-back WMMA issue: HW_REG_WAVE_SCHED_MODE bit 2
        gl.inline_asm_elementwise(
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1; v_mov_b32 $0, 0;",
            constraints="=v",
            args=[],
            dtype=gl.int32,
            is_pure=False,
            pack=1,
        )

    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    if GROUP_SIZE_M == 0:
        pid_m = pid % num_pid_m
        pid_n = pid // num_pid_m
    else:
        num_pid_n = gl.cdiv(N, BLOCK_N)
        group_size = GROUP_SIZE_M * num_pid_n
        first_m = (pid // group_size) * GROUP_SIZE_M
        group_m = min(num_pid_m - first_m, GROUP_SIZE_M)
        pid_m = first_m + (pid % group_size) % group_m
        pid_n = (pid % group_size) // group_m

    # Descriptors start at this block's (M, N) offset by biasing the base
    # pointer — subsequent async_loads use [0, 0] and step only along K.
    a_base = a_ptr + pid_m * BLOCK_M * stride_am
    b_base = b_ptr + pid_n * BLOCK_N * stride_bn

    if LAYOUT[0] == "T":
        a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=a_base,
            shape=(M - pid_m * BLOCK_M, K),
            strides=(stride_am, stride_ak),
            block_shape=(BLOCK_M, BLOCK_K),
            layout=SHARED_LAYOUT_A,
        )
    else:
        a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=a_base,
            shape=(K, M - pid_m * BLOCK_M),
            strides=(stride_ak, stride_am),
            block_shape=(BLOCK_K, BLOCK_M),
            layout=SHARED_LAYOUT_A,
        )

    if LAYOUT[1] == "T":
        b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=b_base,
            shape=(K, N - pid_n * BLOCK_N),
            strides=(stride_bk, stride_bn),
            block_shape=(BLOCK_K, BLOCK_N),
            layout=SHARED_LAYOUT_B,
        )
    else:
        b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=b_base,
            shape=(N - pid_n * BLOCK_N, K),
            strides=(stride_bn, stride_bk),
            block_shape=(BLOCK_N, BLOCK_K),
            layout=SHARED_LAYOUT_B,
        )

    if LAYOUT[0] == "T":
        a_buffer = gl.allocate_shared_memory(
            a_ptr.type.element_ty,
            shape=[NUM_BUFFERS, BLOCK_M, BLOCK_K],
            layout=SHARED_LAYOUT_A,
        )
    else:
        a_buffer = gl.allocate_shared_memory(
            a_ptr.type.element_ty,
            shape=[NUM_BUFFERS, BLOCK_K, BLOCK_M],
            layout=SHARED_LAYOUT_A,
        )

    if LAYOUT[1] == "T":
        b_buffer = gl.allocate_shared_memory(
            b_ptr.type.element_ty,
            shape=[NUM_BUFFERS, BLOCK_K, BLOCK_N],
            layout=SHARED_LAYOUT_B,
        )
    else:
        b_buffer = gl.allocate_shared_memory(
            b_ptr.type.element_ty,
            shape=[NUM_BUFFERS, BLOCK_N, BLOCK_K],
            layout=SHARED_LAYOUT_B,
        )

    load_idx = 0
    compute_idx = 0

    accumulator = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)

    # Fill the pipeline
    for _ in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_load(
            a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_load(
            b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
        )

        # Walk the descriptors forward one K tile.
        if LAYOUT[0] == "T":
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[0, BLOCK_K]
            )
        else:
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[BLOCK_K, 0]
            )

        if LAYOUT[1] == "T":
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[BLOCK_K, 0]
            )
        else:
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[0, BLOCK_K]
            )

        load_idx += 1

    # In a cluster, the TDM load that refills a slot writes the slot in every peer. Each CTA
    # arrives after its last LDS read of a slot and waits before the load that refills it, so no
    # TDM wait sits between an arrive and the next wait.
    if NUM_CTAS > 1:
        gl.amd.gfx1250.cluster.arrive()

    # Main pipeline loop
    num_k_tiles = gl.cdiv(K, BLOCK_K)

    # The interior iterations step K with update_tensor_descriptor(add_offsets=...),
    # which moves the tile position only and leaves the descriptor's OOB bound
    # untouched.  That is fine for every full K tile, but the final tile may be
    # partial (K need not be a multiple of BLOCK_K).  Peel that last load out of
    # the loop and install the true remaining extent with set_bounds so the TDM
    # engine zero-fills past K instead of reading out of bounds.
    for _ in range(num_k_tiles - (NUM_BUFFERS - 1) - 1):
        if NUM_CTAS > 1:
            gl.amd.gfx1250.cluster.wait()
        gl.amd.gfx1250.tdm.async_load(
            a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_load(
            b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
        )

        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * 2)

        # Walk the descriptors forward one K tile.
        if LAYOUT[0] == "T":
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[0, BLOCK_K]
            )
        else:
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[BLOCK_K, 0]
            )

        if LAYOUT[1] == "T":
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[BLOCK_K, 0]
            )
        else:
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[0, BLOCK_K]
            )

        load_idx += 1

        if LAYOUT[0] == "T":
            cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
                a_buffer.index(compute_idx % NUM_BUFFERS), OPERAND_LAYOUT_A
            )
        else:
            cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
                a_buffer.index(compute_idx % NUM_BUFFERS).permute([1, 0]),
                OPERAND_LAYOUT_A,
            )

        if LAYOUT[1] == "T":
            cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
                b_buffer.index(compute_idx % NUM_BUFFERS), OPERAND_LAYOUT_B
            )
        else:
            cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
                b_buffer.index(compute_idx % NUM_BUFFERS).permute([1, 0]),
                OPERAND_LAYOUT_B,
            )

        accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)
        if NUM_CTAS > 1:
            gl.amd.gfx1250.cluster.arrive()

        compute_idx += 1

    # ---- Peeled final K tile (bounds-checked) ----
    # The descriptors are already positioned at the last tile by the interior
    # loop's add_offsets.  Rewrite the OOB extent to the real remaining size so
    # a partial tail tile is clamped (the M/N extents are unchanged from make).
    k_main = (num_k_tiles - 1) * BLOCK_K
    if LAYOUT[0] == "T":
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, set_bounds=[M - pid_m * BLOCK_M, K - k_main]
        )
    else:
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, set_bounds=[K - k_main, M - pid_m * BLOCK_M]
        )

    if LAYOUT[1] == "T":
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, set_bounds=[K - k_main, N - pid_n * BLOCK_N]
        )
    else:
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, set_bounds=[N - pid_n * BLOCK_N, K - k_main]
        )

    if NUM_CTAS > 1:
        gl.amd.gfx1250.cluster.wait()
    gl.amd.gfx1250.tdm.async_load(
        a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
    )
    gl.amd.gfx1250.tdm.async_load(
        b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
    )

    gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * 2)

    load_idx += 1

    if LAYOUT[0] == "T":
        cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
            a_buffer.index(compute_idx % NUM_BUFFERS), OPERAND_LAYOUT_A
        )
    else:
        cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
            a_buffer.index(compute_idx % NUM_BUFFERS).permute([1, 0]),
            OPERAND_LAYOUT_A,
        )

    if LAYOUT[1] == "T":
        cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
            b_buffer.index(compute_idx % NUM_BUFFERS), OPERAND_LAYOUT_B
        )
    else:
        cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
            b_buffer.index(compute_idx % NUM_BUFFERS).permute([1, 0]),
            OPERAND_LAYOUT_B,
        )

    accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)
    if NUM_CTAS > 1:
        gl.amd.gfx1250.cluster.arrive()
        gl.amd.gfx1250.cluster.wait()

    compute_idx += 1

    # Epilogue: no more loads
    for i in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2 - i) * 2)

        if LAYOUT[0] == "T":
            cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
                a_buffer.index(compute_idx % NUM_BUFFERS), OPERAND_LAYOUT_A
            )
        else:
            cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
                a_buffer.index(compute_idx % NUM_BUFFERS).permute([1, 0]),
                OPERAND_LAYOUT_A,
            )

        if LAYOUT[1] == "T":
            cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
                b_buffer.index(compute_idx % NUM_BUFFERS), OPERAND_LAYOUT_B
            )
        else:
            cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
                b_buffer.index(compute_idx % NUM_BUFFERS).permute([1, 0]),
                OPERAND_LAYOUT_B,
            )

        accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)
        compute_idx += 1

    if NUM_CTAS > 1:
        # keep every CTA resident until all peers are done with its LDS
        gl.amd.gfx1250.cluster.arrive()
        gl.amd.gfx1250.cluster.wait()

    # Bias
    if ADD_BIAS:
        offs_bias = pid_n * BLOCK_N + gl.arange(
            0, BLOCK_N, layout=gl.SliceLayout(0, WMMA_LAYOUT)
        )
        bias_vals = gl.load(bias_ptr + offs_bias, mask=offs_bias < N, other=0.0)
        accumulator = accumulator + bias_vals[None, :]

    # Activation
    if USE_ACTIVATION:
        accumulator = activation(accumulator)

    if TDM_STORE:
        # C through LDS and one TDM store; the descriptor bounds clip a partial M/N tile
        c_buffer = gl.allocate_shared_memory(
            c_ptr.type.element_ty, shape=[BLOCK_M, BLOCK_N], layout=SHARED_LAYOUT_C
        )
        c_buffer.store(accumulator.to(c_ptr.type.element_ty))
        gl.barrier()
        if NUM_CTAS > 1:
            # Every CTA of the cluster must be past its K loop before any CTA issues the TDM
            # store of C; without this barrier C is intermittently corrupted (~2.5% of runs).
            gl.amd.gfx1250.cluster.arrive()
            gl.amd.gfx1250.cluster.wait()
        c_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=c_ptr,
            shape=(M, N),
            strides=(stride_cm, stride_cn),
            block_shape=(BLOCK_M, BLOCK_N),
            layout=SHARED_LAYOUT_C,
        )
        gl.amd.gfx1250.tdm.async_store(
            c_desc, [pid_m * BLOCK_M, pid_n * BLOCK_N], c_buffer
        )
        gl.amd.gfx1250.tdm.async_wait(0)
    else:
        offs_cm = pid_m * BLOCK_M + gl.arange(
            0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT)
        )
        offs_cn = pid_n * BLOCK_N + gl.arange(
            0, BLOCK_N, layout=gl.SliceLayout(0, WMMA_LAYOUT)
        )

        # buffer_store offsets are 32-bit, so offsets from c_ptr itself drop every
        # store past 2**31 bytes of C; rebase C to this block in int64 instead.
        c_base = (
            c_ptr
            + (pid_m * BLOCK_M).to(gl.int64) * stride_cm
            + (pid_n * BLOCK_N).to(gl.int64) * stride_cn
        )
        offs_c = stride_cm * (offs_cm[:, None] - pid_m * BLOCK_M) + stride_cn * (
            offs_cn[None, :] - pid_n * BLOCK_N
        )

        mask_c = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)

        # Store
        gl.amd.gfx1250.buffer_store(
            accumulator.to(c_ptr.type.element_ty), c_base, offs_c, mask=mask_c
        )


@gluon.jit
def _store_tile_from_registers(
    c_ptr,
    c_vals,
    pid_m,
    pid_n,
    M,
    N,
    stride_cm,
    stride_cn,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    LAYOUT: gl.constexpr,
):
    """Store a (BLOCK_M, BLOCK_N) tile held in registers with layout LAYOUT, masked to (M, N)."""
    offs_cm = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, LAYOUT))
    offs_cn = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, LAYOUT))
    # buffer_store offsets are 32-bit: rebase C to this block in int64.
    c_base = (
        c_ptr
        + (pid_m * BLOCK_M).to(gl.int64) * stride_cm
        + (pid_n * BLOCK_N).to(gl.int64) * stride_cn
    )
    offs_c = stride_cm * (offs_cm[:, None] - pid_m * BLOCK_M) + stride_cn * (
        offs_cn[None, :] - pid_n * BLOCK_N
    )
    mask_c = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    gl.amd.gfx1250.buffer_store(c_vals, c_base, offs_c, mask=mask_c)


@gluon.jit
def _load_operand_a(
    a, LAYOUT: gl.constexpr, A_LAYOUT: gl.constexpr, SLICED_K: gl.constexpr
):
    """LDS -> registers for A of one stage ([BLOCK_M, BLOCK_K] for LAYOUT[0] == "T", else
    [BLOCK_K, BLOCK_M]). With SLICED_K the stage is viewed as num_warps K slices
    [KS, BLOCK_M, BLOCK_K / KS] and wave w reads slice w."""
    KS: gl.constexpr = gl.num_warps()
    if SLICED_K:
        if LAYOUT[0] == "T":
            a = a.reshape([a.shape[0], KS, a.shape[1] // KS]).permute([1, 0, 2])
        else:
            a = a.reshape([KS, a.shape[0] // KS, a.shape[1]]).permute([0, 2, 1])
    elif LAYOUT[0] != "T":
        a = a.permute([1, 0])
    return gl.amd.cdna4.async_copy.load_shared_relaxed(a, A_LAYOUT)


@gluon.jit
def _load_operand_b(
    b, LAYOUT: gl.constexpr, B_LAYOUT: gl.constexpr, SLICED_K: gl.constexpr
):
    """LDS -> registers for B of one stage ([BLOCK_K, BLOCK_N] for LAYOUT[1] == "T", else
    [BLOCK_N, BLOCK_K]); with SLICED_K viewed as [KS, BLOCK_K / KS, BLOCK_N]."""
    KS: gl.constexpr = gl.num_warps()
    if SLICED_K:
        if LAYOUT[1] == "T":
            b = b.reshape([KS, b.shape[0] // KS, b.shape[1]])
        else:
            b = b.reshape([b.shape[0], KS, b.shape[1] // KS]).permute([1, 2, 0])
    elif LAYOUT[1] != "T":
        b = b.permute([1, 0])
    return gl.amd.cdna4.async_copy.load_shared_relaxed(b, B_LAYOUT)


@gluon.jit(repr=_gemm_a16w16_compute_bound_repr)
def _gemm_a16w16_compute_bound_kernel(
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
    SHARED_LAYOUT_A: gl.constexpr,
    SHARED_LAYOUT_B: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    OPERAND_LAYOUT_A: gl.constexpr,
    OPERAND_LAYOUT_B: gl.constexpr,
    activation: gl.constexpr,
    USE_ACTIVATION: gl.constexpr,
    ADD_BIAS: gl.constexpr,
    SHARED_LAYOUT_C: gl.constexpr,
    NUM_CTAS: gl.constexpr = 1,
    GROUP_SIZE_M: gl.constexpr = 0,
    B2B_WMMA: gl.constexpr = 0,
    SLICED_K: gl.constexpr = 0,
    RED_SMEM: gl.constexpr = None,
    RED_REG: gl.constexpr = None,
    REGISTER_STORE: gl.constexpr = 0,
    STORE_LAYOUT: gl.constexpr = None,
):
    """Local-load pipelining across K-tiles.

    Manually places load_shared_relaxed for tile i+1 *before* the wmma for
    tile i so the hardware LDS unit and matrix unit can run in parallel.
    LLVM fails to schedule this reordering on its own in the bandwidth_bound kernel.

    Requires NUM_BUFFERS >= 2.  With NUM_BUFFERS == 2 the TDM must complete
    fully before each ds_read batch (async_wait(0)), but the ds_read/wmma
    overlap is still preserved.  NUM_BUFFERS >= 3 is recommended.

    NUM_CTAS, GROUP_SIZE_M and B2B_WMMA work as in the bandwidth_bound kernel.
    SHARED_LAYOUT_C is the LDS staging layout of C for the TDM store.

    SLICED_K splits each BLOCK_K stage into num_warps K slices, one per wave, for the whole CTA
    tile (layouts from create_sliced_k_layouts), so A and B are read from LDS once per CTA; the
    slice partials are summed through LDS (RED_SMEM, RED_REG) after the K loop.
    """
    gl.static_assert(NUM_BUFFERS >= 2, "compute_bound kernel requires NUM_BUFFERS >= 2")
    if B2B_WMMA:
        # back-to-back WMMA issue: HW_REG_WAVE_SCHED_MODE bit 2
        gl.inline_asm_elementwise(
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1; v_mov_b32 $0, 0;",
            constraints="=v",
            args=[],
            dtype=gl.int32,
            is_pure=False,
            pack=1,
        )

    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    if GROUP_SIZE_M == 0:
        pid_m = pid % num_pid_m
        pid_n = pid // num_pid_m
    else:
        num_pid_n = gl.cdiv(N, BLOCK_N)
        group_size = GROUP_SIZE_M * num_pid_n
        first_m = (pid // group_size) * GROUP_SIZE_M
        group_m = min(num_pid_m - first_m, GROUP_SIZE_M)
        pid_m = first_m + (pid % group_size) % group_m
        pid_n = (pid % group_size) // group_m

    # Descriptors start at this block's (M, N) offset by biasing the base
    # pointer — subsequent async_loads use [0, 0] and step only along K.
    a_base = a_ptr + pid_m * BLOCK_M * stride_am
    b_base = b_ptr + pid_n * BLOCK_N * stride_bn

    if LAYOUT[0] == "T":
        a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=a_base,
            shape=(M - pid_m * BLOCK_M, K),
            strides=(stride_am, stride_ak),
            block_shape=(BLOCK_M, BLOCK_K),
            layout=SHARED_LAYOUT_A,
        )
    else:
        a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=a_base,
            shape=(K, M - pid_m * BLOCK_M),
            strides=(stride_ak, stride_am),
            block_shape=(BLOCK_K, BLOCK_M),
            layout=SHARED_LAYOUT_A,
        )

    if LAYOUT[1] == "T":
        b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=b_base,
            shape=(K, N - pid_n * BLOCK_N),
            strides=(stride_bk, stride_bn),
            block_shape=(BLOCK_K, BLOCK_N),
            layout=SHARED_LAYOUT_B,
        )
    else:
        b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=b_base,
            shape=(N - pid_n * BLOCK_N, K),
            strides=(stride_bn, stride_bk),
            block_shape=(BLOCK_N, BLOCK_K),
            layout=SHARED_LAYOUT_B,
        )

    if LAYOUT[0] == "T":
        a_buffer = gl.allocate_shared_memory(
            a_ptr.type.element_ty,
            shape=[NUM_BUFFERS, BLOCK_M, BLOCK_K],
            layout=SHARED_LAYOUT_A,
        )
    else:
        a_buffer = gl.allocate_shared_memory(
            a_ptr.type.element_ty,
            shape=[NUM_BUFFERS, BLOCK_K, BLOCK_M],
            layout=SHARED_LAYOUT_A,
        )

    if LAYOUT[1] == "T":
        b_buffer = gl.allocate_shared_memory(
            b_ptr.type.element_ty,
            shape=[NUM_BUFFERS, BLOCK_K, BLOCK_N],
            layout=SHARED_LAYOUT_B,
        )
    else:
        b_buffer = gl.allocate_shared_memory(
            b_ptr.type.element_ty,
            shape=[NUM_BUFFERS, BLOCK_N, BLOCK_K],
            layout=SHARED_LAYOUT_B,
        )

    load_idx = 0
    compute_idx = 0

    if SLICED_K:
        accumulator = gl.zeros(
            (gl.num_warps(), BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT
        )
    else:
        accumulator = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)

    # TDM prologue: fill the pipeline with NUM_BUFFERS-1 tiles
    for _ in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_load(
            a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_load(
            b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
        )

        # Walk the descriptors forward one K tile.
        if LAYOUT[0] == "T":
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[0, BLOCK_K]
            )
        else:
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[BLOCK_K, 0]
            )

        if LAYOUT[1] == "T":
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[BLOCK_K, 0]
            )
        else:
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[0, BLOCK_K]
            )

        load_idx += 1

    num_k_tiles = gl.cdiv(K, BLOCK_K)

    # Register pre-load prologue: wait for tile 0 then read it into cur_a/cur_b.
    # After TDM prologue there are (NUM_BUFFERS-1)*2 ops in-flight; waiting for
    # (NUM_BUFFERS-2)*2 lets exactly one tile (tile 0) complete.
    gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * 2)

    cur_a = _load_operand_a(
        a_buffer.index(compute_idx % NUM_BUFFERS), LAYOUT, OPERAND_LAYOUT_A, SLICED_K
    )

    cur_b = _load_operand_b(
        b_buffer.index(compute_idx % NUM_BUFFERS), LAYOUT, OPERAND_LAYOUT_B, SLICED_K
    )

    # Main pipeline loop — first iteration peeled out below, then loop runs
    # for (num_k_tiles - (NUM_BUFFERS - 1) - 1) remaining iterations.

    # ---- Peeled first iteration ----
    # WMMA for the current tile — uses operands pre-loaded in the
    # *previous* iteration so no ds_read stall before the matrix op.
    accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)

    # Issue TDM for the tile that is (NUM_BUFFERS-1) steps ahead
    gl.amd.gfx1250.tdm.async_load(
        a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
    )
    gl.amd.gfx1250.tdm.async_load(
        b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
    )

    # Walk the descriptors forward one K tile.
    if LAYOUT[0] == "T":
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, add_offsets=[0, BLOCK_K]
        )
    else:
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, add_offsets=[BLOCK_K, 0]
        )

    if LAYOUT[1] == "T":
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, add_offsets=[BLOCK_K, 0]
        )
    else:
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, add_offsets=[0, BLOCK_K]
        )

    # Tighter wait: after issuing the new TDM there are (NUM_BUFFERS-1)*2
    # ops in-flight.  Waiting for (NUM_BUFFERS-2)*2 guarantees that tile
    # compute_idx+1 has landed in LDS.
    gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * 2)

    load_idx += 1

    # Pre-load the NEXT tile's operands into registers *before* the WMMA
    # below.  The hardware can run LDS reads and the matrix unit in
    # parallel, hiding the ds_read latency inside the WMMA execution.
    next_a = _load_operand_a(
        a_buffer.index((compute_idx + 1) % NUM_BUFFERS),
        LAYOUT,
        OPERAND_LAYOUT_A,
        SLICED_K,
    )

    next_b = _load_operand_b(
        b_buffer.index((compute_idx + 1) % NUM_BUFFERS),
        LAYOUT,
        OPERAND_LAYOUT_B,
        SLICED_K,
    )

    cur_a = next_a
    cur_b = next_b
    compute_idx += 1

    # ---- Remaining main-loop iterations ----
    # The final K tile is peeled out after this loop so its (possibly partial)
    # TDM load can be bounds-checked with set_bounds; the interior iterations
    # use the fast add_offsets path that leaves the OOB bound untouched.
    for _ in range(num_k_tiles - NUM_BUFFERS - 1):

        # WMMA for the current tile — uses operands pre-loaded in the
        # *previous* iteration so no ds_read stall before the matrix op.
        accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)

        # Issue TDM for the tile that is (NUM_BUFFERS-1) steps ahead
        gl.amd.gfx1250.tdm.async_load(
            a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_load(
            b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
        )

        # Walk the descriptors forward one K tile.
        if LAYOUT[0] == "T":
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[0, BLOCK_K]
            )
        else:
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[BLOCK_K, 0]
            )

        if LAYOUT[1] == "T":
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[BLOCK_K, 0]
            )
        else:
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[0, BLOCK_K]
            )

        # Tighter wait: after issuing the new TDM there are (NUM_BUFFERS-1)*2
        # ops in-flight.  Waiting for (NUM_BUFFERS-2)*2 guarantees that tile
        # compute_idx+1 has landed in LDS.
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * 2)

        load_idx += 1

        # Pre-load the NEXT tile's operands into registers *before* the WMMA
        # below.  The hardware can run LDS reads and the matrix unit in
        # parallel, hiding the ds_read latency inside the WMMA execution.
        next_a = _load_operand_a(
            a_buffer.index((compute_idx + 1) % NUM_BUFFERS),
            LAYOUT,
            OPERAND_LAYOUT_A,
            SLICED_K,
        )

        next_b = _load_operand_b(
            b_buffer.index((compute_idx + 1) % NUM_BUFFERS),
            LAYOUT,
            OPERAND_LAYOUT_B,
            SLICED_K,
        )

        cur_a = next_a
        cur_b = next_b
        compute_idx += 1

    # ---- Peeled final K tile (bounds-checked) ----
    # Identical to a main-loop iteration except the TDM load is bounds-checked:
    # the descriptors are already positioned at the last tile, so rewrite the
    # OOB extent to the real remaining size (the M/N extents are unchanged from
    # make) and skip the trailing add_offsets since there is no next load.
    accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)

    k_main = (num_k_tiles - 1) * BLOCK_K
    if LAYOUT[0] == "T":
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, set_bounds=[M - pid_m * BLOCK_M, K - k_main]
        )
    else:
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, set_bounds=[K - k_main, M - pid_m * BLOCK_M]
        )

    if LAYOUT[1] == "T":
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, set_bounds=[K - k_main, N - pid_n * BLOCK_N]
        )
    else:
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, set_bounds=[N - pid_n * BLOCK_N, K - k_main]
        )

    gl.amd.gfx1250.tdm.async_load(
        a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
    )
    gl.amd.gfx1250.tdm.async_load(
        b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
    )

    gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2) * 2)

    load_idx += 1

    next_a = _load_operand_a(
        a_buffer.index((compute_idx + 1) % NUM_BUFFERS),
        LAYOUT,
        OPERAND_LAYOUT_A,
        SLICED_K,
    )

    next_b = _load_operand_b(
        b_buffer.index((compute_idx + 1) % NUM_BUFFERS),
        LAYOUT,
        OPERAND_LAYOUT_B,
        SLICED_K,
    )

    cur_a = next_a
    cur_b = next_b
    compute_idx += 1

    # Epilogue: no more TDM loads; drain the remaining NUM_BUFFERS-1 tiles.
    # The first NUM_BUFFERS-2 iterations still use the pre-load / WMMA pattern.
    for i in gl.static_range(NUM_BUFFERS - 2):
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 3 - i) * 2)

        next_a = _load_operand_a(
            a_buffer.index((compute_idx + 1) % NUM_BUFFERS),
            LAYOUT,
            OPERAND_LAYOUT_A,
            SLICED_K,
        )

        next_b = _load_operand_b(
            b_buffer.index((compute_idx + 1) % NUM_BUFFERS),
            LAYOUT,
            OPERAND_LAYOUT_B,
            SLICED_K,
        )
        accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)

        cur_a = next_a
        cur_b = next_b
        compute_idx += 1

    # Final WMMA for the last pre-loaded tile
    accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)

    # if NUM_BUFFERS > 2:
    #     gl.amd.sched_barrier(0)

    # In a cluster the K loop has no cluster barrier: a multicast load returns data only to
    # the CTAs that issued it (CDNA5 ISA 10.7), and each CTA's own TDM waits cover its LDS.
    # As in the bandwidth_bound kernel, all CTAs leave the K loop together.
    if NUM_CTAS > 1:
        gl.amd.gfx1250.cluster.arrive()
        gl.amd.gfx1250.cluster.wait()

    if SLICED_K:
        # Sum the K-slice partials through LDS; the rings are dead, so the scratch can reuse them.
        gl.barrier()
        red = gl.allocate_shared_memory(
            gl.float32, [gl.num_warps(), BLOCK_M, BLOCK_N], RED_SMEM
        )
        red.store(accumulator)
        gl.barrier()
        accumulator = gl.sum(red.load(RED_REG), axis=0)

    # Bias
    if ADD_BIAS:
        offs_bias = pid_n * BLOCK_N + gl.arange(
            0, BLOCK_N, layout=gl.SliceLayout(0, accumulator.type.layout)
        )
        bias_vals = gl.load(bias_ptr + offs_bias, mask=offs_bias < N, other=0.0)
        accumulator = accumulator + bias_vals[None, :]

    # Activation
    if USE_ACTIVATION:
        accumulator = activation(accumulator)

    gl.static_assert(
        (REGISTER_STORE >= 0) & (REGISTER_STORE <= 2),
        "REGISTER_STORE must be 0, 1 or 2",
    )
    if REGISTER_STORE == 2:
        # Register store, coalesced: convert the tile to STORE_LAYOUT (16-byte vectors along N), then buffer stores.
        _store_tile_from_registers(
            c_ptr,
            gl.convert_layout(accumulator.to(c_ptr.type.element_ty), STORE_LAYOUT),
            pid_m,
            pid_n,
            M,
            N,
            stride_cm,
            stride_cn,
            BLOCK_M,
            BLOCK_N,
            STORE_LAYOUT,
        )
    elif REGISTER_STORE == 1:
        # Register store straight from the accumulator's layout (as the bandwidth_bound kernel
        # does): the WMMA layout, or with SLICED_K the layout of the K-slice sum.
        _store_tile_from_registers(
            c_ptr,
            accumulator.to(c_ptr.type.element_ty),
            pid_m,
            pid_n,
            M,
            N,
            stride_cm,
            stride_cn,
            BLOCK_M,
            BLOCK_N,
            accumulator.type.layout,
        )
    else:
        # TDM Store: accumulator → shared memory → global memory
        c_buffer = gl.allocate_shared_memory(
            c_ptr.type.element_ty,
            shape=[BLOCK_M, BLOCK_N],
            layout=SHARED_LAYOUT_C,
        )
        c_buffer.store(accumulator.to(c_ptr.type.element_ty))

        # Ensure all wavefronts have finished writing to LDS before TDM reads it.
        gl.barrier()
        if NUM_CTAS > 1:
            # as in the bandwidth_bound kernel's TDM store of C
            gl.amd.gfx1250.cluster.arrive()
            gl.amd.gfx1250.cluster.wait()

        c_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=c_ptr,
            shape=(M, N),
            strides=(stride_cm, stride_cn),
            block_shape=(BLOCK_M, BLOCK_N),
            layout=SHARED_LAYOUT_C,
        )
        gl.amd.gfx1250.tdm.async_store(
            c_desc, [pid_m * BLOCK_M, pid_n * BLOCK_N], c_buffer
        )
        gl.amd.gfx1250.tdm.async_wait(0)


_KERNEL_MAP = {
    "bandwidth_bound": _gemm_a16w16_bandwidth_bound_kernel,
    "compute_bound": _gemm_a16w16_compute_bound_kernel,
}
