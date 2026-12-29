# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Adapted, through ROCm/ATOM#4728, from TokenSpeed's gfx950 hyper-connection
# prefill kernel (tokenspeed_kernel_amd/ops/gfx950/hyperconnection.py,
# gluon_hyperconnection_mix_up_prefill_gfx950),
# Copyright (c) 2026 LightSeek Foundation, MIT licensed:
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Gluon kernel of the hyper-connection up projection with the gated branch
mean as its epilogue, for gfx950.

The wrapper is ``aiter.ops.triton.fusions.hc_mix_up.hc_mix_up``. The kernel
computes ``mean_b(sigmoid(round(act @ up_b.T)) * normed_b)`` in one launch.
The ``[rows, hc * hidden]`` result of the up GEMM does not go to memory.
``round`` rounds the GEMM result to the output dtype before the sigmoid, as a
stored up GEMM result is rounded.

Each program owns a ``BLOCK_M``-row tile and one ``BLOCK_H``-column slice of
each branch. It streams the activation and the branch slices of the weight
through ``STAGES`` LDS buffers into MFMA, and adds the branches in registers.
When the hidden tiles divide over the XCDs, each XCD reads one contiguous range
of weight slices.

Changes from TokenSpeed and ATOM: the XCD count comes from the device, and
the XCD layout is off when the hidden tiles do not divide over the XCDs. The
tile sizes come from the config file.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

cdna4 = gl.amd.cdna4

# The kernel needs the Gluon CDNA4 buffer and async-copy API of Triton 3.9.
GLUON_RUNTIME_OK = (
    hasattr(cdna4, "buffer_load")
    and hasattr(cdna4, "buffer_store")
    and hasattr(getattr(cdna4, "async_copy", None), "buffer_load_to_shared")
    and hasattr(gl, "PaddedSharedLayout")
)


@gluon.constexpr_function
def _a_layout(block_m, block_k, num_warps):
    """16-byte lanes along K. Each warp copies whole contiguous K rows."""
    lanes_k = min(64, block_k // 8)
    return gl.BlockedLayout([1, 8], [64 // lanes_k, lanes_k], [num_warps, 1], [1, 0])


@gluon.constexpr_function
def _b_layout(block_k, block_n, num_warps):
    """16-byte lanes along K of each weight row."""
    lanes_k = min(64, block_k // 8)
    return gl.BlockedLayout([8, 1], [lanes_k, 64 // lanes_k], [1, num_warps], [0, 1])


@gluon.constexpr_function
def _shared_a(block_m, block_k):
    """K-contiguous rows, with 16 elements of padding for each 512 elements
    against bank conflicts."""
    bases = [[0, 1 << i] for i in range(block_k.bit_length() - 1)]
    bases += [[1 << i, 0] for i in range(block_m.bit_length() - 1)]
    return gl.PaddedSharedLayout([[512, 16]], bases, [], [block_m, block_k])


@gluon.constexpr_function
def _shared_b(block_k, block_n):
    bases = [[1 << i, 0] for i in range(block_k.bit_length() - 1)]
    bases += [[0, 1 << i] for i in range(block_n.bit_length() - 1)]
    return gl.PaddedSharedLayout([[512, 16]], bases, [], [block_k, block_n])


@gluon.constexpr_function
def _branch_layout(hc, block_h, num_warps):
    """``[rows, branch, hidden]``: each lane holds 8 hidden columns of every
    branch."""
    lanes_h = min(64, block_h // 8)
    return gl.BlockedLayout(
        [1, hc, 8], [64 // lanes_h, 1, lanes_h], [num_warps, 1, 1], [2, 1, 0]
    )


_hc_mix_up_repr = make_kernel_repr(
    "_hc_mix_up_kernel",
    [
        "R",
        "H",
        "HC",
        "BLOCK_M",
        "BLOCK_H",
        "BLOCK_K",
        "STAGES",
        "WARPS_M",
        "WARPS_N",
        "NUM_XCDS",
    ],
)


@gluon.jit(repr=_hc_mix_up_repr, do_not_specialize=("M",))
def _hc_mix_up_kernel(
    act_ptr,
    up_ptr,
    normed_ptr,
    out_ptr,
    M,
    stride_act_m,
    stride_normed_m,
    stride_out_m,
    R: gl.constexpr,
    H: gl.constexpr,
    HC: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_H: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    H_TILES: gl.constexpr = H // BLOCK_H
    gl.static_assert(H_TILES * BLOCK_H == H, "hidden must be a multiple of BLOCK_H")
    gl.static_assert(H_TILES % NUM_XCDS == 0, "hidden tiles must divide over XCDs")
    # Each XCD (program id % NUM_XCDS) gets a contiguous range of hidden tiles, so it
    # reads its weight slices once. Constexpr divisions only: remap_xcd was 2-3% slower.
    pid = gl.program_id(0)
    PER_XCD: gl.constexpr = H_TILES // NUM_XCDS
    local = pid // NUM_XCDS
    h_tile = (pid % NUM_XCDS) * PER_XCD + local % PER_XCD
    m_tile = local // PER_XCD
    BLOCK_N: gl.constexpr = HC * BLOCK_H
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    K_ITERS: gl.constexpr = R // BLOCK_K
    gl.static_assert(K_ITERS * BLOCK_K == R, "rank must be a multiple of BLOCK_K")
    gl.static_assert(K_ITERS >= STAGES, "rank must fill every LDS stage")

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    a_layout: gl.constexpr = _a_layout(BLOCK_M, BLOCK_K, NUM_WARPS)
    b_layout: gl.constexpr = _b_layout(BLOCK_K, BLOCK_N, NUM_WARPS)
    smem_a = gl.allocate_shared_memory(
        act_ptr.dtype.element_ty,
        [STAGES, BLOCK_M, BLOCK_K],
        _shared_a(BLOCK_M, BLOCK_K),
    )
    smem_b = gl.allocate_shared_memory(
        up_ptr.dtype.element_ty,
        [STAGES, BLOCK_K, BLOCK_N],
        _shared_b(BLOCK_K, BLOCK_N),
    )

    # 64-bit row offset of the tile; the buffer offsets inside it are 32-bit.
    row_base = m_tile * BLOCK_M
    tile_rows = M - row_base
    act_ptr += row_base.to(gl.int64) * stride_act_m
    normed_ptr += row_base.to(gl.int64) * stride_normed_m
    out_ptr += row_base.to(gl.int64) * stride_out_m

    a_r = gl.arange(0, BLOCK_M, gl.SliceLayout(1, a_layout))
    a_mask = gl.expand_dims(a_r < tile_rows, 1)
    a_offs = gl.expand_dims(a_r * stride_act_m, 1) + gl.expand_dims(
        gl.arange(0, BLOCK_K, gl.SliceLayout(0, a_layout)), 0
    )
    # Tile column c is hidden column h_tile * BLOCK_H + c % BLOCK_H of branch
    # c // BLOCK_H.
    b_c = gl.arange(0, BLOCK_N, gl.SliceLayout(0, b_layout))
    b_rows = (b_c // BLOCK_H) * H + h_tile * BLOCK_H + b_c % BLOCK_H
    b_offs = gl.expand_dims(
        gl.arange(0, BLOCK_K, gl.SliceLayout(1, b_layout)), 1
    ) + gl.expand_dims(b_rows * R, 0)
    for t in gl.static_range(STAGES):
        cdna4.async_copy.buffer_load_to_shared(
            smem_a.index(t), act_ptr, a_offs + t * BLOCK_K, mask=a_mask
        )
        cdna4.async_copy.buffer_load_to_shared(
            smem_b.index(t), up_ptr, b_offs + t * BLOCK_K
        )
        cdna4.async_copy.commit_group()

    branch: gl.constexpr = _branch_layout(HC, BLOCK_H, NUM_WARPS)
    e_r = gl.arange(0, BLOCK_M, gl.SliceLayout(1, gl.SliceLayout(2, branch)))
    e_b = gl.arange(0, HC, gl.SliceLayout(0, gl.SliceLayout(2, branch)))
    e_h = h_tile * BLOCK_H + gl.arange(
        0, BLOCK_H, gl.SliceLayout(0, gl.SliceLayout(1, branch))
    )
    rows3 = gl.expand_dims(gl.expand_dims(e_r, 1), 2)
    normed = cdna4.buffer_load(
        normed_ptr,
        rows3 * stride_normed_m
        + gl.expand_dims(gl.expand_dims(e_b * H, 0), 2)
        + gl.expand_dims(gl.expand_dims(e_h, 0), 1),
        mask=rows3 < tile_rows,
        other=0.0,
    )

    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mfma)
    for t in gl.static_range(K_ITERS):
        if K_ITERS - 1 - t < STAGES - 1:
            cdna4.async_copy.wait_group(K_ITERS - 1 - t)
        else:
            cdna4.async_copy.wait_group(STAGES - 1)
        a = smem_a.index(t % STAGES).load(dot_a)
        b = smem_b.index(t % STAGES).load(dot_b)
        if t + STAGES < K_ITERS:
            cdna4.async_copy.buffer_load_to_shared(
                smem_a.index(t % STAGES),
                act_ptr,
                a_offs + (t + STAGES) * BLOCK_K,
                mask=a_mask,
            )
            cdna4.async_copy.buffer_load_to_shared(
                smem_b.index(t % STAGES), up_ptr, b_offs + (t + STAGES) * BLOCK_K
            )
            cdna4.async_copy.commit_group()
        acc = cdna4.mfma(a, b, acc)

    gate = gl.convert_layout(
        gl.reshape(acc.to(out_ptr.dtype.element_ty), [BLOCK_M, HC, BLOCK_H]), branch
    ).to(gl.float32)
    gated = normed.to(gl.float32) / (1.0 + gl.exp(-gate))
    mixed = gl.sum(gated, axis=1) / HC
    out_layout: gl.constexpr = gl.SliceLayout(1, branch)
    o_r = gl.arange(0, BLOCK_M, gl.SliceLayout(1, out_layout))
    o_h = h_tile * BLOCK_H + gl.arange(0, BLOCK_H, gl.SliceLayout(0, out_layout))
    cdna4.buffer_store(
        mixed.to(out_ptr.dtype.element_ty),
        out_ptr,
        gl.expand_dims(o_r * stride_out_m, 1) + gl.expand_dims(o_h, 0),
        mask=gl.expand_dims(o_r < tile_rows, 1),
    )
