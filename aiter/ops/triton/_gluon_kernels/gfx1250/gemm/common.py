"""Gluon helpers shared by the gfx1250 GEMM kernels."""

import triton.experimental.gluon.language as gl
from triton.experimental import gluon

# TDM encodes log2(pad interval in dwords) - 1 in a 3-bit field, so the
# interval cannot exceed 2^8 = 256 dwords (TDMUtility.cpp createTDMDescriptor
# asserts log2PadIntervalDwords <= 8).
MAX_PAD_INTERVAL_DWORDS = 256


def create_store_layout(BLOCK_N, num_warps, elem_bits=16):
    """Blocked layout for a coalesced register store: 16-byte vectors along N."""
    vec = min(128 // elem_bits, BLOCK_N)
    tpw_n = min(32, BLOCK_N // vec)
    tpw_m = 32 // tpw_n
    return gl.BlockedLayout([1, vec], [tpw_m, tpw_n], [num_warps, 1], [1, 0])


@gluon.constexpr_function
def create_tdm_store_layout(BLOCK_M, BLOCK_N, CTAS_N, cga_layout, elem_bits):
    """LDS layout of a (BLOCK_M, BLOCK_N) tile for the TDM store, padded after each row.

    The TDM store pads at the row of the per-CTA tile only: a row above
    MAX_PAD_INTERVAL_DWORDS has no padding.
    """
    row = BLOCK_N // CTAS_N
    if row * elem_bits > MAX_PAD_INTERVAL_DWORDS * 32:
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


# Preshuffled e8m0 scale layouts: (rows in one stripe, scale groups in one K chunk).
#   "n8k0":   aiter.ops.shuffle.shuffle_scale
#   "n32k4":  aiter.ops.shuffle.shuffle_mxfp8fp4_scale
#   "128row": aiter.ops.triton.utils.shuffle.shuffle_scale_gemm_128row
SCALE_LAYOUTS = {"n8k0": (32, 8), "n32k4": (32, 4), "128row": (128, 4)}


@gluon.constexpr_function
def scale_layout_shape(SCALE_MODE):
    return SCALE_LAYOUTS[SCALE_MODE]


@gluon.constexpr_function
def scale_shared_layout(SCALE_MODE, shape, cga_layout):
    """LDS layout of one (stripes, K_GROUPS * stripe rows) scale tile."""
    if SCALE_MODE == "128row":
        # 8 bytes of padding every 256 bytes: the 128-row stripes read without bank conflicts.
        return gl.PaddedSharedLayout.with_identity_for(
            [[256, 8]], shape, [1, 0], cga_layout
        )
    return gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[1, 0], cga_layout=cga_layout
    )


@gluon.jit
def depreshuffle_scales(
    smem_scales,
    BLOCK_M: gl.constexpr,
    K_GROUPS: gl.constexpr,
    STRIPE_ROWS: gl.constexpr,
    CHUNK_GROUPS: gl.constexpr,
):
    """View a preshuffled scale tile in LDS as (BLOCK_M, K_GROUPS). STRIPE_ROWS 1: not shuffled."""
    if STRIPE_ROWS == 1:
        return smem_scales
    elif STRIPE_ROWS == 128:
        # shuffle_scale_gemm_128row: [stripe][k-chunk][32 rows][4 row quarters][4 groups]
        return (
            smem_scales.reshape((BLOCK_M // 128, K_GROUPS // 4, 32, 4, 4))
            .permute((0, 3, 2, 1, 4))
            .reshape((BLOCK_M, K_GROUPS))
        )
    elif CHUNK_GROUPS == 4:
        # shuffle_mxfp8fp4_scale: [stripe][k-chunk][32 rows][4 groups]
        return (
            smem_scales.reshape((BLOCK_M // 32, K_GROUPS // 4, 32, 4))
            .permute((0, 2, 1, 3))
            .reshape((BLOCK_M, K_GROUPS))
        )
    else:
        # shuffle_scale: [stripe][k-chunk][4 group pairs][16 rows][2 groups][2 row halves]
        return (
            smem_scales.reshape((BLOCK_M // 32, K_GROUPS // 8, 4, 16, 2, 2))
            .permute((0, 5, 3, 1, 4, 2))
            .reshape((BLOCK_M, K_GROUPS))
        )


@gluon.jit
def tdm_load_pair(desc_0, slot_0, desc_1, slot_1, NUM_WARPS: gl.constexpr):
    """Issue two TDM copies as one fused TDM op, each on half of the warps."""
    WARPS: gl.constexpr = ((1 << NUM_WARPS) - 1) // 0b11
    gl.amd.gfx1250.tdm.async_load_fused(
        [(desc_0, slot_0, WARPS), (desc_1, slot_1, WARPS << 1)]
    )


@gluon.jit
def tdm_load_quad(
    desc_0,
    slot_0,
    desc_1,
    slot_1,
    desc_2,
    slot_2,
    desc_3,
    slot_3,
    NUM_WARPS: gl.constexpr,
):
    """Issue four TDM copies as fused TDM ops: one op, or two pairs with 2 warps."""
    if NUM_WARPS == 2:
        tdm_load_pair(desc_0, slot_0, desc_1, slot_1, NUM_WARPS)
        tdm_load_pair(desc_2, slot_2, desc_3, slot_3, NUM_WARPS)
    else:
        # One warp group per copy.
        WARPS: gl.constexpr = ((1 << NUM_WARPS) - 1) // 0b1111
        gl.amd.gfx1250.tdm.async_load_fused(
            [
                (desc_0, slot_0, WARPS),
                (desc_1, slot_1, WARPS << 1),
                (desc_2, slot_2, WARPS << 2),
                (desc_3, slot_3, WARPS << 3),
            ]
        )


@gluon.jit
def enable_b2b_wmma():
    """Let a wave issue WMMAs back to back (HW_REG_WAVE_SCHED_MODE bit 2)."""
    gl.inline_asm_elementwise(
        "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1; v_mov_b32 $0, 0;",
        constraints="=v",
        args=[],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def store_c_tile(
    acc,
    c_ptr,
    M,
    N,
    stride_c_m,
    stride_c_n,
    tile_m,
    tile_n,
    BLOCK_SIZE_M: gl.constexpr,
    BLOCK_SIZE_N: gl.constexpr,
    REGISTER_STORE: gl.constexpr,
    shared_C: gl.constexpr,
    coalesced_store_layout: gl.constexpr,
):
    """Store the accumulator tile (tile_m, tile_n) of C in the dtype of c_ptr.

    REGISTER_STORE 0: TDM store through LDS. 1: buffer store from the WMMA layout.
    2: buffer store from coalesced_store_layout (16-byte vectors along N).
    """
    c = acc.to(c_ptr.type.element_ty)
    if REGISTER_STORE == 0:
        c_smem = gl.allocate_shared_memory(
            c_ptr.type.element_ty, shape=[BLOCK_SIZE_M, BLOCK_SIZE_N], layout=shared_C
        )
        c_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=c_ptr,
            shape=(M, N),
            strides=(stride_c_m, stride_c_n),
            block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_N),
            layout=shared_C,
        )
        c_smem.store(c)
        # Every wave must finish writing the tile to LDS before the TDM store reads it.
        gl.barrier()
        gl.amd.gfx1250.tdm.async_store(
            c_desc, [tile_m * BLOCK_SIZE_M, tile_n * BLOCK_SIZE_N], c_smem
        )
        gl.amd.gfx1250.tdm.async_wait(0)
    elif REGISTER_STORE == 1:
        store_tile_from_registers(
            c_ptr,
            c,
            tile_m,
            tile_n,
            M,
            N,
            stride_c_m,
            stride_c_n,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            acc.type.layout,
        )
    else:
        c = gl.convert_layout(c, coalesced_store_layout)
        store_tile_from_registers(
            c_ptr,
            c,
            tile_m,
            tile_n,
            M,
            N,
            stride_c_m,
            stride_c_n,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            coalesced_store_layout,
        )
