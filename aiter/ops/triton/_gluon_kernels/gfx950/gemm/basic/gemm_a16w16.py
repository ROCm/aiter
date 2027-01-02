# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compute-bound Gluon BF16/FP16 GEMM for gfx950, from ROCm/gfx950-gluon-tutorials (a16w16 v9,
with the epilogue, the tile mapping and the start halves of ROCm/gfx950-gluon-tutorials#71).

The wrapper launches it with the MFMA scheduler of Triton (``schedule_hint``).
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import cdna4 as ttgl_cdna4

from aiter.ops.triton._gluon_kernels.common.utils import offset_bases_to_blocked
from aiter.ops.triton._triton_kernels.common.pid_preprocessing import (
    pid_grid,
    pid_grid_magic,
    remap_xcd,
    tile_half_starts,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

# The tile sides that the wrapper allows. It does not allow BLOCK_N = 64, because no tuned shape selected it.
BLOCK_M_SIDES = (64, 128, 256)
BLOCK_N_SIDES = (128, 256)

_gemm_a16w16_compute_bound_repr = make_kernel_repr(
    "_gemm_a16w16_gfx950_compute_bound_kernel",
    [
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_K",
        "GROUP_SIZE_M",
        "ADD_BIAS",
        "EVEN_M",
        "EVEN_N",
        "EVEN_K",
        "USE_MAGIC",
        "WRITE_THROUGH",
    ],
)


@gluon.constexpr_function
def _tau_shape(QM, QN):
    """[QM, 2, 2, ...]: the column index split into its bits, the most significant first."""
    return [QM] + [2] * (QN.bit_length() - 1)


@gluon.constexpr_function
def _tau_perm(QN):
    """The permute that undoes tau: C column bits (c64) c32 c16 c8 c4 c2 c1 come from
    accumulator column bits (p64) p16 p8 p4 p32 p2 p1."""
    nbits = QN.bit_length() - 1
    src = {0: 0, 1: 1, 2: 5, 3: 2, 4: 3, 5: 4, 6: 6}
    return [0] + [nbits - src[b] for b in reversed(range(nbits))]


@gluon.constexpr_function
def _c_store_layout(QM, QN):
    """The MFMA accumulator layout of a (QM, QN) quadrant, with its N bits relabeled by tau.
    The first three register bits are C columns 1, 2 and 4, so each lane stores 16 bytes.
    """
    reg_bases = [[0, 1], [0, 2], [0, 4]] + ([[0, 64]] if QN == 128 else [])
    reg_bases += [[32 << i, 0] for i in range(QM.bit_length() - 6)]
    return gl.DistributedLinearLayout(
        reg_bases=reg_bases,
        lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 8], [0, 16]],
        warp_bases=[[0, 32], [16, 0]],
        block_bases=[],
        shape=[QM, QN],
    )


@gluon.jit
def _unpermute_n(x, layout: gl.constexpr):
    """T[m, n] -> T[m, tau(n)] on an accumulator quadrant. The bit permute only renames
    registers, so with ``layout`` from _c_store_layout it compiles to no instructions.
    """
    QM: gl.constexpr = x.shape[0]
    QN: gl.constexpr = x.shape[1]
    y = gl.reshape(x, _tau_shape(QM, QN))
    y = gl.permute(y, _tau_perm(QN))
    y = gl.reshape(y, [QM, QN])
    return gl.convert_layout(y, layout)


@gluon.constexpr_function
def _last_step_regclass(BLOCK_M, BLOCK_N, K_MAIN, BLOCK_K):
    """The register class of the last K step's results. VGPR results need no AGPR copies
    before the stores. The 256x256 tile with one main-loop iteration keeps AGPR results,
    because there VGPR results spill more registers and are slower."""
    if BLOCK_M * BLOCK_N == 256 * 256 and K_MAIN <= 4 * BLOCK_K:
        return "a"
    return "v"


@gluon.jit
def _store_quadrant(
    acc, bias, c_base, offsets, mask, layout: gl.constexpr, WRITE_THROUGH: gl.constexpr
):
    """Adds the bias in fp32, converts to the C dtype and stores. Write-through stores
    ('.wt') leave no dirty C lines in L2 after the kernel."""
    c = _unpermute_n(acc, layout)
    if bias is not None:
        c = c + bias[None, :]
    c = c.to(c_base.dtype.element_ty)
    if WRITE_THROUGH:
        gl.amd.cdna3.buffer_store(
            ptr=c_base, offsets=offsets, stored_value=c, mask=mask, cache=".wt"
        )
    else:
        gl.amd.cdna3.buffer_store(
            ptr=c_base, offsets=offsets, stored_value=c, mask=mask
        )


@gluon.jit(repr=_gemm_a16w16_compute_bound_repr, do_not_specialize=["MAGIC"])
def _gemm_a16w16_compute_bound_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    M,
    N,
    K: gl.constexpr,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bias,
    MAGIC,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GRID_MN: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    ADD_BIAS: gl.constexpr,
    EVEN_M: gl.constexpr,
    EVEN_N: gl.constexpr,
    EVEN_K: gl.constexpr,
    USE_MAGIC: gl.constexpr,
    WRITE_THROUGH: gl.constexpr,
):
    """C = A @ B (+ bias) for one BLOCK_M x BLOCK_N tile, in four quadrant
    accumulators. EVEN_M, EVEN_N and EVEN_K select the paths for ragged shapes.
    With USE_MAGIC, the tile mapping uses the magic number MAGIC and no runtime division.
    WRITE_THROUGH stores C write-through.
    """

    pid = remap_xcd(gl.program_id(axis=0), GRID_MN, NUM_XCDS=NUM_XCDS)
    if USE_MAGIC:
        pid_m, pid_n = pid_grid_magic(
            pid, gl.cdiv(N, BLOCK_N), MAGIC, GROUP_SIZE_M=GROUP_SIZE_M
        )
    else:
        pid_m, pid_n = pid_grid(
            pid, gl.cdiv(M, BLOCK_M), gl.cdiv(N, BLOCK_N), GROUP_SIZE_M=GROUP_SIZE_M
        )
    # The half of A and of B that this workgroup loads first. Below, "top" and "left"
    # mean that half, which is the second half of the tile for some workgroups.
    m_top, m_bot, n_left, n_right = tile_half_starts(
        gl.program_id(axis=0) % NUM_XCDS, pid_m, pid_n, BLOCK_M, BLOCK_N
    )

    # The shared layouts come from the dot-operand layouts, and the global-load
    # layouts come from the shared layouts.
    mfmaLayout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[2, 2]
    )
    dotOpLayoutA: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfmaLayout, k_width=8
    )
    dotOpLayoutB: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfmaLayout, k_width=8
    )
    sharedLayoutA: gl.constexpr = ttgl_cdna4.compute_efficient_padded_shared_layout(
        dotOpLayoutA, [BLOCK_M // 2, BLOCK_K], a_ptr.dtype.element_ty
    )
    sharedLayoutB: gl.constexpr = ttgl_cdna4.compute_efficient_padded_shared_layout(
        dotOpLayoutB, [BLOCK_K, BLOCK_N // 2], b_ptr.dtype.element_ty
    )
    gLoadLayoutA: gl.constexpr = offset_bases_to_blocked(
        sharedLayoutA.offset_bases, 8, gl.num_warps(), 64, [BLOCK_M // 2, BLOCK_K]
    )
    gLoadLayoutB: gl.constexpr = offset_bases_to_blocked(
        sharedLayoutB.offset_bases, 8, gl.num_warps(), 64, [BLOCK_K, BLOCK_N // 2]
    )

    nBuffers: gl.constexpr = 2
    smemA_top = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [nBuffers, BLOCK_M // 2, BLOCK_K], sharedLayoutA
    )
    smemA_bot = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [nBuffers, BLOCK_M // 2, BLOCK_K], sharedLayoutA
    )
    smemB_left = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [nBuffers, BLOCK_K, BLOCK_N // 2], sharedLayoutB
    )
    smemB_right = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [nBuffers, BLOCK_K, BLOCK_N // 2], sharedLayoutB
    )

    offs_am = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, gLoadLayoutA))
    offs_ak = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gLoadLayoutA))

    offs_bn = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, gLoadLayoutB))
    # Load the B columns in the order tau(n): bits (n64) n16 n8 n4 n32 n2 n1 of n. Then the
    # register bits n1, n2 and n32 of the accumulator are C columns 1, 2 and 4 (_unpermute_n).
    offs_bn = (
        (offs_bn & 0b1000011)
        | ((offs_bn & 0b0011100) << 1)
        | ((offs_bn & 0b0100000) >> 3)
    )
    offs_bk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, gLoadLayoutB))

    # The tile bases are 64-bit because a tile can start after element 2^31.
    # The offsets in a tile stay 32-bit.
    a_base = a_ptr + (pid_m * BLOCK_M).to(gl.int64) * stride_am
    b_base = b_ptr + (pid_n * BLOCK_N).to(gl.int64) * stride_bn

    # On a ragged last tile, clamp the rows and columns to the matrix edge.
    # The masked stores drop the duplicate rows and columns.
    rows_top = offs_am + m_top
    rows_bot = offs_am + m_bot
    if not EVEN_M:
        rows_top = gl.minimum(rows_top, M - 1 - pid_m * BLOCK_M)
        rows_bot = gl.minimum(rows_bot, M - 1 - pid_m * BLOCK_M)
    cols_left = offs_bn + n_left
    cols_right = offs_bn + n_right
    if not EVEN_N:
        cols_left = gl.minimum(cols_left, N - 1 - pid_n * BLOCK_N)
        cols_right = gl.minimum(cols_right, N - 1 - pid_n * BLOCK_N)

    # The wrapper checks that the row strides are multiples of 8. The hints keep
    # the 16-byte loads, because Triton records only strides that are multiples of 16.
    a_rows_top = gl.multiple_of(rows_top * stride_am, 8)
    a_rows_bot = gl.multiple_of(rows_bot * stride_am, 8)
    b_cols_left = gl.multiple_of(cols_left * stride_bn, 8)
    b_cols_right = gl.multiple_of(cols_right * stride_bn, 8)

    # Two sets of offsets: base (even K-steps) and _next (odd K-steps).
    a_top_offsets = a_rows_top[:, None] + offs_ak[None, :] * stride_ak
    a_bot_offsets = a_rows_bot[:, None] + offs_ak[None, :] * stride_ak
    b_left_offsets = offs_bk[:, None] * stride_bk + b_cols_left[None, :]
    b_right_offsets = offs_bk[:, None] * stride_bk + b_cols_right[None, :]

    a_top_offsets_next = a_top_offsets + BLOCK_K * stride_ak
    a_bot_offsets_next = a_bot_offsets + BLOCK_K * stride_ak
    b_left_offsets_next = b_left_offsets + BLOCK_K * stride_bk
    b_right_offsets_next = b_right_offsets + BLOCK_K * stride_bk

    acc_tl = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfmaLayout)
    acc_bl = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfmaLayout)
    acc_tr = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfmaLayout)
    acc_br = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfmaLayout)

    # A ragged K: the K % (2 * BLOCK_K) tail goes first, through buffer 0 with
    # masked loads. The pipelined loop then runs over K_MAIN as for an even K.
    if EVEN_K:
        K_MAIN: gl.constexpr = K
    else:
        K_MAIN: gl.constexpr = K - K % (2 * BLOCK_K)
        K_TAIL: gl.constexpr = K - K_MAIN
        a_tail = a_base + K_MAIN * stride_ak
        b_tail = b_base + K_MAIN * stride_bk
        k_of_a = gl.zeros_like(a_top_offsets) + offs_ak[None, :]
        k_of_b = gl.zeros_like(b_left_offsets) + offs_bk[:, None]
        for t in gl.static_range(gl.cdiv(K_TAIL, BLOCK_K)):
            mask_a = k_of_a + t * BLOCK_K < K_TAIL
            mask_b = k_of_b + t * BLOCK_K < K_TAIL
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                smemB_left.index(0),
                b_tail,
                b_left_offsets + t * BLOCK_K * stride_bk,
                mask=mask_b,
            )
            gl.amd.cdna4.async_copy.commit_group()
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                smemA_top.index(0),
                a_tail,
                a_top_offsets + t * BLOCK_K * stride_ak,
                mask=mask_a,
            )
            gl.amd.cdna4.async_copy.commit_group()
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                smemA_bot.index(0),
                a_tail,
                a_bot_offsets + t * BLOCK_K * stride_ak,
                mask=mask_a,
            )
            gl.amd.cdna4.async_copy.commit_group()
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                smemB_right.index(0),
                b_tail,
                b_right_offsets + t * BLOCK_K * stride_bk,
                mask=mask_b,
            )
            gl.amd.cdna4.async_copy.commit_group()
            gl.amd.cdna4.async_copy.wait_group(0)
            b_left = smemB_left.index(0).load(dotOpLayoutB)
            a_top = smemA_top.index(0).load(dotOpLayoutA)
            a_bot = smemA_bot.index(0).load(dotOpLayoutA)
            b_right = smemB_right.index(0).load(dotOpLayoutB)
            acc_tl = gl.amd.cdna3.mfma(a_top, b_left, acc_tl, cd_regclass="a")
            acc_bl = gl.amd.cdna3.mfma(a_bot, b_left, acc_bl, cd_regclass="a")
            acc_tr = gl.amd.cdna3.mfma(a_top, b_right, acc_tr, cd_regclass="a")
            acc_br = gl.amd.cdna3.mfma(a_bot, b_right, acc_br, cd_regclass="a")

    iterMax = gl.cdiv(K_MAIN, BLOCK_K)

    # Prologue: load the first two K steps.
    g_idx = 0
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smemB_left.index(g_idx), b_base, b_left_offsets
    )
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smemA_top.index(g_idx), a_base, a_top_offsets
    )
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smemA_bot.index(g_idx), a_base, a_bot_offsets
    )
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smemB_right.index(g_idx), b_base, b_right_offsets
    )
    gl.amd.cdna4.async_copy.commit_group()

    g_idx = 1
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smemB_left.index(g_idx), b_base, b_left_offsets_next
    )
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smemA_top.index(g_idx), a_base, a_top_offsets_next
    )
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smemA_bot.index(g_idx), a_base, a_bot_offsets_next
    )
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smemB_right.index(g_idx), b_base, b_right_offsets_next
    )
    gl.amd.cdna4.async_copy.commit_group()

    a_base += BLOCK_K * stride_ak * 2
    b_base += BLOCK_K * stride_bk * 2

    gl.amd.cdna4.async_copy.wait_group(6)
    b_left = smemB_left.index(0).load(dotOpLayoutB)
    a_top = smemA_top.index(0).load(dotOpLayoutA)

    gl.assume(iterMax > 3)

    # Main loop: two K steps in each iteration.
    for k in range(0, iterMax - 2, 2):

        # Sub-iteration 0: consume buffer 0, prefetch into buffer 0.

        # Region 0: C_tl = DOT(a_top, b_left)
        acc_tl = gl.amd.cdna3.mfma(a_top, b_left, acc_tl, cd_regclass="a")

        gl.amd.cdna4.async_copy.wait_group(5)
        a_bot = smemA_bot.index(0).load(dotOpLayoutA)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smemB_left.index(0), b_base, b_left_offsets
        )
        gl.amd.cdna4.async_copy.commit_group()

        # Region 1: C_bl = DOT(a_bot, b_left)
        acc_bl = gl.amd.cdna3.mfma(a_bot, b_left, acc_bl, cd_regclass="a")

        gl.amd.cdna4.async_copy.wait_group(5)
        b_right = smemB_right.index(0).load(dotOpLayoutB)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smemA_top.index(0), a_base, a_top_offsets
        )
        gl.amd.cdna4.async_copy.commit_group()

        # Region 2: C_tr = DOT(a_top, b_right)
        acc_tr = gl.amd.cdna3.mfma(a_top, b_right, acc_tr, cd_regclass="a")

        gl.amd.cdna4.async_copy.wait_group(5)
        b_left = smemB_left.index(1).load(dotOpLayoutB)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smemA_bot.index(0), a_base, a_bot_offsets
        )
        gl.amd.cdna4.async_copy.commit_group()

        # Region 3: C_br = DOT(a_bot, b_right)
        acc_br = gl.amd.cdna3.mfma(a_bot, b_right, acc_br, cd_regclass="a")

        gl.amd.cdna4.async_copy.wait_group(5)
        a_top = smemA_top.index(1).load(dotOpLayoutA)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smemB_right.index(0), b_base, b_right_offsets
        )
        gl.amd.cdna4.async_copy.commit_group()

        # Sub-iteration 1: consume buffer 1, prefetch into buffer 1 with the
        # _next offsets (odd K-step).

        # Region 0: C_tl = DOT(a_top, b_left)
        acc_tl = gl.amd.cdna3.mfma(a_top, b_left, acc_tl, cd_regclass="a")

        gl.amd.cdna4.async_copy.wait_group(5)
        a_bot = smemA_bot.index(1).load(dotOpLayoutA)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smemB_left.index(1), b_base, b_left_offsets_next
        )
        gl.amd.cdna4.async_copy.commit_group()

        # Region 1: C_bl = DOT(a_bot, b_left)
        acc_bl = gl.amd.cdna3.mfma(a_bot, b_left, acc_bl, cd_regclass="a")

        gl.amd.cdna4.async_copy.wait_group(5)
        b_right = smemB_right.index(1).load(dotOpLayoutB)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smemA_top.index(1), a_base, a_top_offsets_next
        )
        gl.amd.cdna4.async_copy.commit_group()

        # Region 2: C_tr = DOT(a_top, b_right)
        acc_tr = gl.amd.cdna3.mfma(a_top, b_right, acc_tr, cd_regclass="a")

        gl.amd.cdna4.async_copy.wait_group(5)
        b_left = smemB_left.index(0).load(dotOpLayoutB)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smemA_bot.index(1), a_base, a_bot_offsets_next
        )
        gl.amd.cdna4.async_copy.commit_group()

        # Region 3: C_br = DOT(a_bot, b_right)
        acc_br = gl.amd.cdna3.mfma(a_bot, b_right, acc_br, cd_regclass="a")

        gl.amd.cdna4.async_copy.wait_group(5)
        a_top = smemA_top.index(0).load(dotOpLayoutA)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smemB_right.index(1), b_base, b_right_offsets_next
        )
        gl.amd.cdna4.async_copy.commit_group()

        a_base += BLOCK_K * stride_ak * 2
        b_base += BLOCK_K * stride_bk * 2

    # Epilogue: the store layout is the accumulator layout with its N bits relabeled
    # by tau, so each lane stores 8 consecutive C columns without an LDS round trip.
    gStoreLayoutC: gl.constexpr = _c_store_layout(BLOCK_M // 2, BLOCK_N // 2)

    offs_cm = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, gStoreLayoutC))
    offs_cn = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, gStoreLayoutC))
    c_base = (
        c_ptr
        + (pid_m * BLOCK_M).to(gl.int64) * stride_cm
        + (pid_n * BLOCK_N).to(gl.int64) * stride_cn
    )
    # One offset tensor in a quadrant. Each quadrant pointer is computed just before
    # its store: four offset tensors here compile to more register copies.
    c_rows = gl.multiple_of(offs_cm * stride_cm, 8)  # same alignment hint as the loads
    c_offsets = c_rows[:, None] + stride_cn * offs_cn[None, :]
    if not EVEN_N:
        # The columns left in C are a multiple of 8. The hint keeps one 16-byte
        # store per thread; it cannot go on N, because Triton drops argument hints.
        n_in_c = gl.multiple_of(N - pid_n * BLOCK_N, 8)
    mask_tl = None
    mask_tr = None
    mask_bl = None
    mask_br = None
    if not (EVEN_M and EVEN_N):
        # The ragged last tile stores only the rows and columns inside C.
        m_in_c = M - pid_m * BLOCK_M
        in_top = offs_cm[:, None] + m_top < m_in_c
        in_bot = offs_cm[:, None] + m_bot < m_in_c
        if EVEN_N:
            in_left = (
                offs_cn[None, :] < BLOCK_N
            )  # no column limit; gives the mask its shape
            in_right = in_left
        else:
            in_left = offs_cn[None, :] + n_left < n_in_c
            in_right = offs_cn[None, :] + n_right < n_in_c
        mask_tl = in_top & in_left
        mask_tr = in_top & in_right
        mask_bl = in_bot & in_left
        mask_br = in_bot & in_right

    bias_l = None
    bias_r = None
    if ADD_BIAS:
        # The kernel adds bias[N] in fp32 before the downcast. It loads the bias
        # here, so that the load latency overlaps the last MFMAs.
        # 64-bit column offsets: a strided bias can span more than 2**31 elements in a tile.
        bias_base = bias_ptr + (pid_n * BLOCK_N).to(gl.int64) * stride_bias
        bias_l_ptrs = bias_base + (offs_cn + n_left).to(gl.int64) * stride_bias
        bias_r_ptrs = bias_base + (offs_cn + n_right).to(gl.int64) * stride_bias
        if EVEN_N:
            bias_l = gl.load(bias_l_ptrs).to(gl.float32)
            bias_r = gl.load(bias_r_ptrs).to(gl.float32)
        else:
            mask_l = offs_cn + n_left < n_in_c
            mask_r = offs_cn + n_right < n_in_c
            bias_l = gl.load(bias_l_ptrs, mask=mask_l, other=0).to(gl.float32)
            bias_r = gl.load(bias_r_ptrs, mask=mask_r, other=0).to(gl.float32)

    # Iterations iterMax - 2 and iterMax - 1, one quadrant at a time (tl, tr, bl, br).
    # Each quadrant is stored before the next one starts, so the stores overlap the
    # remaining MFMAs. The last K step writes VGPRs, so the stores need no AGPR copies.
    LAST_CD: gl.constexpr = _last_step_regclass(BLOCK_M, BLOCK_N, K_MAIN, BLOCK_K)
    l_idx = (iterMax - 2) % 2
    g_idx = 1 - l_idx

    acc_tl = gl.amd.cdna3.mfma(a_top, b_left, acc_tl, cd_regclass="a")
    gl.amd.cdna4.async_copy.wait_group(2)
    a_top_g = smemA_top.index(g_idx).load(dotOpLayoutA)
    b_left_g = smemB_left.index(g_idx).load(dotOpLayoutB)
    acc_tl = gl.amd.cdna3.mfma(a_top_g, b_left_g, acc_tl, cd_regclass=LAST_CD)
    b_right = smemB_right.index(l_idx).load(dotOpLayoutB)
    c_tl = c_base + (m_top * stride_cm + n_left * stride_cn)
    _store_quadrant(
        acc_tl, bias_l, c_tl, c_offsets, mask_tl, gStoreLayoutC, WRITE_THROUGH
    )

    acc_tr = gl.amd.cdna3.mfma(a_top, b_right, acc_tr, cd_regclass="a")
    gl.amd.cdna4.async_copy.wait_group(0)
    b_right_g = smemB_right.index(g_idx).load(dotOpLayoutB)
    acc_tr = gl.amd.cdna3.mfma(a_top_g, b_right_g, acc_tr, cd_regclass=LAST_CD)
    a_bot = smemA_bot.index(l_idx).load(dotOpLayoutA)
    c_tr = c_base + (m_top * stride_cm + n_right * stride_cn)
    _store_quadrant(
        acc_tr, bias_r, c_tr, c_offsets, mask_tr, gStoreLayoutC, WRITE_THROUGH
    )

    acc_bl = gl.amd.cdna3.mfma(a_bot, b_left, acc_bl, cd_regclass="a")
    a_bot_g = smemA_bot.index(g_idx).load(dotOpLayoutA)
    acc_bl = gl.amd.cdna3.mfma(a_bot_g, b_left_g, acc_bl, cd_regclass=LAST_CD)
    c_bl = c_base + (m_bot * stride_cm + n_left * stride_cn)
    _store_quadrant(
        acc_bl, bias_l, c_bl, c_offsets, mask_bl, gStoreLayoutC, WRITE_THROUGH
    )

    acc_br = gl.amd.cdna3.mfma(a_bot, b_right, acc_br, cd_regclass="a")
    acc_br = gl.amd.cdna3.mfma(a_bot_g, b_right_g, acc_br, cd_regclass=LAST_CD)
    c_br = c_base + (m_bot * stride_cm + n_right * stride_cn)
    _store_quadrant(
        acc_br, bias_r, c_br, c_offsets, mask_br, gStoreLayoutC, WRITE_THROUGH
    )


_KERNEL_MAP = {"compute_bound": _gemm_a16w16_compute_bound_kernel}
