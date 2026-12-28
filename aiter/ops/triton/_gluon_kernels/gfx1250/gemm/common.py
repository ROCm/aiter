"""Gluon helpers shared by the gfx1250 GEMM kernels."""

import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from aiter.ops.triton.utils._triton.arch_info import get_arch


def fp4_wmma_rows():
    """M rows of the FP4 WMMA: gfx1250-strict has no 32x16x128 one, so it runs the 16x16x128 f8f6f4 one."""
    return 16 if get_arch() == "gfx1250-strict" else 32


def create_store_layout(BLOCK_N, num_warps, elem_bits=16):
    """Blocked layout for a coalesced register store: 16-byte vectors along N."""
    vec = min(128 // elem_bits, BLOCK_N)
    tpw_n = min(32, BLOCK_N // vec)
    tpw_m = 32 // tpw_n
    return gl.BlockedLayout([1, vec], [tpw_m, tpw_n], [num_warps, 1], [1, 0])


@gluon.constexpr_function
def create_tdm_store_layout(BLOCK_M, BLOCK_N, CTAS_N, cga_layout, elem_bits):
    """LDS layout of a (BLOCK_M, BLOCK_N) tile for the TDM store, padded after each row.

    The TDM store pads at the row of the per-CTA tile only, and the TDM encodes a padding
    interval of 1 KB at most: longer rows have no padding.
    """
    row = BLOCK_N // CTAS_N
    if row * elem_bits > 1024 * 8:
        return gl.SwizzledSharedLayout(
            vec=1, per_phase=1, max_phase=1, order=[1, 0], cga_layout=cga_layout
        )
    return gl.PaddedSharedLayout.with_identity_for(
        [[row, 8]], [BLOCK_M, BLOCK_N], [1, 0], cga_layout
    )


@gluon.jit
def depreshuffle_b(
    smem_b_raw,
    BLOCK_SIZE_N: gl.constexpr,
    BLOCK_SIZE_K: gl.constexpr,
):
    """Unshuffle preshuffled weight tile in shared memory.

    Host shuffle: (N//16, 16, K//32, 2, 16) -> permute(0, 2, 3, 1, 4)
                  -> stored as (N//16, K*16)
    Inverse:      (N//16, K//32, 2, 16, 16)
                  -> permute(0, 3, 1, 2, 4)
                  -> (N, K) then transpose to (K, N)
    """
    return (
        smem_b_raw.reshape((BLOCK_SIZE_N // 16, BLOCK_SIZE_K // 32, 2, 16, 16))
        .permute((0, 3, 1, 2, 4))
        .reshape((BLOCK_SIZE_N, BLOCK_SIZE_K))
        .permute((1, 0))
    )


@gluon.jit
def store_tile_from_registers(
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
