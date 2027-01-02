import functools

import triton.experimental.gluon.language as gl
from triton._C.libtriton.gluon_ir import make_cga_layout
from triton.experimental import gluon

from aiter.ops.triton._gluon_kernels.common.utils import fp4_wmma_rows
from aiter.ops.triton._gluon_kernels.gfx1250.gemm.common import (
    create_store_layout,
    create_tdm_store_layout,
    depreshuffle_b,
    store_tile_from_registers,
)
from aiter.ops.triton._triton_kernels.common.pid_preprocessing import pid_grid
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

SCALE_GROUP_ELEMS = 32

# Layouts of x_scales and w_scales: (rows in one stripe, scale groups in one k-chunk).
#   "n8k0":   aiter.ops.shuffle.shuffle_scale
#   "n32k4":  aiter.ops.shuffle.shuffle_mxfp8fp4_scale
#   "128row": aiter.ops.triton.utils.shuffle.shuffle_scale_gemm_128row
SCALE_LAYOUTS = {"n8k0": (32, 8), "n32k4": (32, 4), "128row": (128, 4)}


@gluon.constexpr_function
def cluster_shape(num_ctas, BLOCK_M, BLOCK_N):
    if num_ctas < 1 or num_ctas & (num_ctas - 1):
        raise ValueError(f"num_ctas must be a power of 2, got {num_ctas}")
    ctas_m, ctas_n = 1, 1
    while ctas_m * ctas_n < num_ctas:
        if BLOCK_N // ctas_n > BLOCK_M // ctas_m:
            ctas_n *= 2
        else:
            ctas_m *= 2
    return ctas_m, ctas_n


@gluon.constexpr_function
def scale_layout_shape(SCALE_MODE):
    return SCALE_LAYOUTS[SCALE_MODE]


def get_gemm_afp4wfp4_preshuffle_layouts(
    num_warps, BLOCK_M, BLOCK_N, BLOCK_K, num_ctas, SCALE_MODE, C_ELEM_BITS
):
    # Building the layouts costs ~1 ms of Python per call and depends only on
    # these values: build once per config, return a copy (callers may mutate it).
    return dict(
        _build_gemm_afp4wfp4_preshuffle_layouts(
            num_warps, BLOCK_M, BLOCK_N, BLOCK_K, num_ctas, SCALE_MODE, C_ELEM_BITS
        )
    )


@functools.cache
def _build_gemm_afp4wfp4_preshuffle_layouts(
    num_warps, BLOCK_M, BLOCK_N, BLOCK_K, num_ctas, SCALE_MODE, C_ELEM_BITS
):
    # each CTA computes BLOCK_M // CTAS_M x BLOCK_N // CTAS_N of it.
    CTAS_M, CTAS_N = cluster_shape(num_ctas, BLOCK_M, BLOCK_N)
    K_GROUPS = BLOCK_K // SCALE_GROUP_ELEMS
    BLOCK_K_BYTES = BLOCK_K // 2
    cga_layout = make_cga_layout([CTAS_M, CTAS_N], [CTAS_M, CTAS_N], [0, 1])

    # Warp/register layout bases depend on warp count
    if SCALE_MODE == "128row":
        # Each of the 4 warps owns 2x2 WMMA tiles, so the 128-row scales of a lane are contiguous.
        warp_bases = [[0, 2], [2, 0]]
        reg_bases = [[0, 1], [1, 0]]
    elif num_warps == 2:
        warp_bases = [[1, 0]]
        reg_bases = []
    elif num_warps == 4:
        warp_bases = [[0, 1], [2, 0]]
        reg_bases = [[1, 0]]
    else:
        warp_bases = [[1, 0], [0, 1], [2, 0]]
        reg_bases = []

    wmma_m = fp4_wmma_rows()

    # e2m1 uses instr_shape [16,16,64] for operands
    wmma_layout = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=warp_bases,
        reg_bases=reg_bases,
        instr_shape=[wmma_m, 16, 64],
        cga_layout=cga_layout,
    )

    wmma_acc_layout = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=warp_bases,
        reg_bases=reg_bases,
        instr_shape=[wmma_m, 16, 128],
        cga_layout=cga_layout,
    )

    # Register layouts for WMMA operands
    dot_a = gl.DotOperandLayout(operand_index=0, parent=wmma_layout, k_width=16)
    dot_b = gl.DotOperandLayout(operand_index=1, parent=wmma_layout, k_width=16)

    cga_a = dot_a.cga_layout
    cga_b = [[n, k] for k, n in dot_b.cga_layout]

    # Shared memory layouts
    PAD_INTERVAL_A = max(256, BLOCK_K_BYTES)
    shared_A = gl.PaddedSharedLayout.with_identity_for(
        [[PAD_INTERVAL_A, 16]], [BLOCK_M, BLOCK_K_BYTES], [1, 0], cga_a
    )
    shared_B = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[1, 0], cga_layout=cga_b
    )
    if SCALE_MODE == "128row":
        # 8 bytes of padding every 256 bytes: the 128-row stripes read without bank conflicts.
        shared_AS = gl.PaddedSharedLayout.with_identity_for(
            [[256, 8]], [BLOCK_M // 128, K_GROUPS * 128], [1, 0], cga_a
        )
        shared_BS = gl.PaddedSharedLayout.with_identity_for(
            [[256, 8]], [BLOCK_N // 128, K_GROUPS * 128], [1, 0], cga_b
        )
    else:
        shared_AS = gl.SwizzledSharedLayout(
            vec=1, per_phase=1, max_phase=1, order=[1, 0], cga_layout=cga_a
        )
        shared_BS = gl.SwizzledSharedLayout(
            vec=1, per_phase=1, max_phase=1, order=[1, 0], cga_layout=cga_b
        )

    # Output staging layout for the TDM store (acc -> LDS -> HBM).
    shared_C = create_tdm_store_layout(
        BLOCK_M, BLOCK_N, CTAS_N, cga_layout, C_ELEM_BITS
    )

    # Register layouts for WMMA scale operands
    scale_a = gl.amd.gfx1250.get_wmma_scale_layout(
        dot_a, [BLOCK_M, K_GROUPS], scale_factor=SCALE_GROUP_ELEMS
    )
    scale_b = gl.amd.gfx1250.get_wmma_scale_layout(
        dot_b, [BLOCK_N, K_GROUPS], scale_factor=SCALE_GROUP_ELEMS
    )

    return {
        "wmma_layout": wmma_layout,
        "wmma_acc_layout": wmma_acc_layout,
        "shared_A": shared_A,
        "shared_B": shared_B,
        "shared_AS": shared_AS,
        "shared_BS": shared_BS,
        "shared_C": shared_C,
        "coalesced_store_layout": create_store_layout(
            BLOCK_N, num_warps, elem_bits=C_ELEM_BITS
        ),
        "dot_a_layout": dot_a,
        "dot_b_layout": dot_b,
        "a_scale_layout": scale_a,
        "b_scale_layout": scale_b,
    }


# ---------------------------------------------------------------------------
# View transforms for preshuffled data in LDS
# These are zero-cost (no data movement) — they just reindex the LDS view
# so load_shared_relaxed reads bytes in the order WMMA expects.
# ---------------------------------------------------------------------------


@gluon.jit
def depreshuffle_scales(
    smem_scales,
    BLOCK_M: gl.constexpr,
    K_GROUPS: gl.constexpr,
    STRIPE_ROWS: gl.constexpr,
    CHUNK_GROUPS: gl.constexpr,
):
    # Inverse of the host scale shuffle. STRIPE_ROWS == 1: un-shuffled (BLOCK_M, K_GROUPS).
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
def _issue_tdm_loads(
    a_desc,
    b_desc,
    a_scale_desc,
    b_scale_desc,
    smem_A,
    smem_B,
    smem_AS,
    smem_BS,
    k_tile,
    BLOCK_K_BYTES: gl.constexpr,
    K_GROUPS: gl.constexpr,
    A_SCALE_STRIPE_ROWS: gl.constexpr,
    B_SCALE_STRIPE_ROWS: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    TDM_FUSION: gl.constexpr,
):
    # Copy K tile k_tile of A, B and their scales into LDS slot k_tile % NUM_BUFFERS.
    slot = k_tile % NUM_BUFFERS
    # Slot math first, so the four copies are issued back to back.
    a_slot = smem_A.index(slot)
    b_slot = smem_B.index(slot)
    a_scale_slot = smem_AS.index(slot)
    b_scale_slot = smem_BS.index(slot)
    a_offset = k_tile * BLOCK_K_BYTES
    b_offset = k_tile * BLOCK_K_BYTES * 16
    a_scale_offset = k_tile * K_GROUPS * A_SCALE_STRIPE_ROWS
    b_scale_offset = k_tile * K_GROUPS * B_SCALE_STRIPE_ROWS
    if TDM_FUSION:
        # Move all descriptors first: then the compiler fuses the copies into one TDM op.
        # clamp_bounds moves the bounds too, so tiles past the end of K are zero-filled.
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, add_offsets=[0, a_offset], clamp_bounds=True
        )
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, add_offsets=[0, b_offset], clamp_bounds=True
        )
        a_scale_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_scale_desc, add_offsets=[0, a_scale_offset], clamp_bounds=True
        )
        b_scale_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_scale_desc, add_offsets=[0, b_scale_offset], clamp_bounds=True
        )
        if NUM_WARPS == 2:
            gl.amd.gfx1250.tdm.async_load_fused(
                [(a_desc, a_slot, 0b01), (b_desc, b_slot, 0b10)]
            )
            gl.amd.gfx1250.tdm.async_load_fused(
                [(a_scale_desc, a_scale_slot, 0b01), (b_scale_desc, b_scale_slot, 0b10)]
            )
        else:
            # One warp group per copy.
            WARPS: gl.constexpr = ((1 << NUM_WARPS) - 1) // 0b1111
            gl.amd.gfx1250.tdm.async_load_fused(
                [
                    (a_desc, a_slot, WARPS),
                    (b_desc, b_slot, WARPS << 1),
                    (a_scale_desc, a_scale_slot, WARPS << 2),
                    (b_scale_desc, b_scale_slot, WARPS << 3),
                ]
            )
    else:
        gl.amd.gfx1250.tdm.async_load(a_desc, [0, a_offset], a_slot)
        gl.amd.gfx1250.tdm.async_load(b_desc, [0, b_offset], b_slot)
        gl.amd.gfx1250.tdm.async_load(a_scale_desc, [0, a_scale_offset], a_scale_slot)
        gl.amd.gfx1250.tdm.async_load(b_scale_desc, [0, b_scale_offset], b_scale_slot)


@gluon.jit
def _load_operands(
    smem_A,
    smem_B,
    smem_AS,
    smem_BS,
    slot,
    BLOCK_SIZE_M: gl.constexpr,
    BLOCK_SIZE_N: gl.constexpr,
    BLOCK_K_BYTES: gl.constexpr,
    K_GROUPS: gl.constexpr,
    A_SCALE_STRIPE_ROWS: gl.constexpr,
    B_SCALE_STRIPE_ROWS: gl.constexpr,
    SCALE_CHUNK_GROUPS: gl.constexpr,
    dot_a_layout: gl.constexpr,
    dot_b_layout: gl.constexpr,
    a_scale_layout: gl.constexpr,
    b_scale_layout: gl.constexpr,
):
    # Read LDS slot `slot` into the WMMA operand registers.
    a_regs = smem_A.index(slot).load(layout=dot_a_layout)
    b_regs = depreshuffle_b(smem_B.index(slot), BLOCK_SIZE_N, BLOCK_K_BYTES).load(
        layout=dot_b_layout
    )
    a_scale_regs = depreshuffle_scales(
        smem_AS.index(slot),
        BLOCK_SIZE_M,
        K_GROUPS,
        A_SCALE_STRIPE_ROWS,
        SCALE_CHUNK_GROUPS,
    ).load(layout=a_scale_layout)
    b_scale_regs = depreshuffle_scales(
        smem_BS.index(slot),
        BLOCK_SIZE_N,
        K_GROUPS,
        B_SCALE_STRIPE_ROWS,
        SCALE_CHUNK_GROUPS,
    ).load(layout=b_scale_layout)
    return a_regs, b_regs, a_scale_regs, b_scale_regs


@gluon.jit
def _store_c(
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
    # 0: TDM store through LDS. 1: buffer store from the WMMA layout.
    # 2: buffer store from coalesced_store_layout (16-byte vectors along N).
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


_gemm_mxfp4_preshuffle_gfx1250_repr = make_kernel_repr(
    "_gemm_mxfp4_preshuffle_gfx1250_kernel",
    [
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "BLOCK_SIZE_K",
        "GROUP_SIZE_M",
        "num_warps",
        "NUM_BUFFERS",
        "num_ctas",
        "NUM_KSPLIT",
        "TDM_FUSION",
        "REGISTER_STORE",
        "SCALE_MODE",
        "A_SCALE_SHUFFLED",
        "B2B_WMMA",
    ],
)


@gluon.jit(repr=_gemm_mxfp4_preshuffle_gfx1250_repr)
def gemm_mxfp4_preshuffle_gfx1250(
    a_fp4_ptr,
    b_preshuf_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    M,
    N,
    K_elems,
    SPLITK_BLOCK_SIZE,
    stride_a_m,
    stride_a_kbytes,
    stride_b_n16,
    stride_b_kshuf,
    stride_c_k,
    stride_c_m,
    stride_c_n,
    stride_as_m,
    stride_as_k,
    stride_bs_n,
    stride_bs_k,
    BLOCK_SIZE_M: gl.constexpr,
    BLOCK_SIZE_N: gl.constexpr,
    BLOCK_SIZE_K: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    num_warps: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    num_ctas: gl.constexpr,
    NUM_KSPLIT: gl.constexpr,
    TDM_FUSION: gl.constexpr,
    REGISTER_STORE: gl.constexpr,
    SCALE_MODE: gl.constexpr,
    A_SCALE_SHUFFLED: gl.constexpr,
    B2B_WMMA: gl.constexpr,
    wmma_layout: gl.constexpr,
    wmma_acc_layout: gl.constexpr,
    shared_A: gl.constexpr,
    shared_B: gl.constexpr,
    shared_AS: gl.constexpr,
    shared_BS: gl.constexpr,
    shared_C: gl.constexpr,
    coalesced_store_layout: gl.constexpr,
    dot_a_layout: gl.constexpr,
    dot_b_layout: gl.constexpr,
    a_scale_layout: gl.constexpr,
    b_scale_layout: gl.constexpr,
):
    # async_wait counts TDM ops in flight. Fused, a stage's four copies are one op (two with
    # 2 warps, which fuse in pairs). Unfused, a stage is four ops.
    if not TDM_FUSION:
        TDM_OPS_PER_STAGE: gl.constexpr = 4
    elif num_warps == 2:
        TDM_OPS_PER_STAGE: gl.constexpr = 2
    else:
        TDM_OPS_PER_STAGE: gl.constexpr = 1

    FP4_ELEMS_PER_BYTE: gl.constexpr = 2
    SCALE_GROUP_ELEMS: gl.constexpr = 32
    BLOCK_K_BYTES: gl.constexpr = BLOCK_SIZE_K // FP4_ELEMS_PER_BYTE
    K_GROUPS: gl.constexpr = BLOCK_SIZE_K // SCALE_GROUP_ELEMS
    SCALE_STRIPE_ROWS: gl.constexpr = scale_layout_shape(SCALE_MODE)[0]
    SCALE_CHUNK_GROUPS: gl.constexpr = scale_layout_shape(SCALE_MODE)[1]

    # Each CTA computes BLOCK_SIZE_M // CTAS_M x BLOCK_SIZE_N // CTAS_N of the cluster tile.
    CTAS_M: gl.constexpr = cluster_shape(num_ctas, BLOCK_SIZE_M, BLOCK_SIZE_N)[0]
    CTAS_N: gl.constexpr = num_ctas // CTAS_M

    # The host shuffles the A scales only for M >= 32; else they are (M, K_elems // 32).
    if A_SCALE_SHUFFLED:
        A_SCALE_STRIPE_ROWS: gl.constexpr = SCALE_STRIPE_ROWS
    else:
        A_SCALE_STRIPE_ROWS: gl.constexpr = 1

    gl.static_assert(BLOCK_SIZE_K % 256 == 0)
    gl.static_assert(K_GROUPS % SCALE_CHUNK_GROUPS == 0)
    gl.static_assert((BLOCK_SIZE_M // CTAS_M) % A_SCALE_STRIPE_ROWS == 0)
    gl.static_assert((BLOCK_SIZE_N // CTAS_N) % SCALE_STRIPE_ROWS == 0)
    gl.static_assert(SCALE_MODE != "128row" or num_warps == 4)
    gl.static_assert(REGISTER_STORE >= 0 and REGISTER_STORE <= 2)
    gl.static_assert(REGISTER_STORE != 2 or num_ctas == 1)

    if B2B_WMMA:
        # Back-to-back WMMA issue (HW_REG_WAVE_SCHED_MODE bit 2)
        gl.inline_asm_elementwise(
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1; v_mov_b32 $0, 0;",
            constraints="=v",
            args=[],
            dtype=gl.int32,
            is_pure=False,
            pack=1,
        )

    # Program -> (output tile, K split). The splits of a tile are adjacent programs.
    pid = gl.program_id(axis=0)
    split_idx = pid % NUM_KSPLIT
    tile = pid // NUM_KSPLIT
    # GROUP_SIZE_M tile rows walk N together, so their B tiles stay in L2.
    tile_m, tile_n = pid_grid(
        tile, gl.cdiv(M, BLOCK_SIZE_M), gl.cdiv(N, BLOCK_SIZE_N), GROUP_SIZE_M
    )

    # This split's K range starts at split_k_start, a multiple of BLOCK_SIZE_K.
    split_k_start = split_idx * SPLITK_BLOCK_SIZE
    split_k_bytes = split_k_start // FP4_ELEMS_PER_BYTE
    split_k_groups = split_k_start // SCALE_GROUP_ELEMS
    K_bytes = K_elems // FP4_ELEMS_PER_BYTE
    k_groups = K_elems // SCALE_GROUP_ELEMS
    if NUM_KSPLIT == 1:
        # Without split-K, keep the plain trip count: the min() of the split form slows the K loop.
        k_tiles = gl.cdiv(K_bytes, BLOCK_K_BYTES)
    else:
        k_tiles = gl.cdiv(min(SPLITK_BLOCK_SIZE, K_elems - split_k_start), BLOCK_SIZE_K)

    # =====================================================================
    # TDM descriptors from this tile and split. Reads past the end of K give zeros.
    # =====================================================================
    a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=a_fp4_ptr + tile_m * BLOCK_SIZE_M * stride_a_m + split_k_bytes,
        shape=(M - tile_m * BLOCK_SIZE_M, K_bytes - split_k_bytes),
        strides=(stride_a_m, stride_a_kbytes),
        block_shape=(BLOCK_SIZE_M, BLOCK_K_BYTES),
        layout=shared_A,
    )
    b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=b_preshuf_ptr
        + tile_n * (BLOCK_SIZE_N // 16) * stride_b_n16
        + split_k_bytes * 16,
        shape=(
            gl.cdiv(N, 16) - tile_n * (BLOCK_SIZE_N // 16),
            (K_bytes - split_k_bytes) * 16,
        ),
        strides=(stride_b_n16, stride_b_kshuf),
        block_shape=(BLOCK_SIZE_N // 16, BLOCK_K_BYTES * 16),
        layout=shared_B,
    )
    a_scale_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=a_scale_ptr
        + tile_m * (BLOCK_SIZE_M // A_SCALE_STRIPE_ROWS) * stride_as_m
        + split_k_groups * A_SCALE_STRIPE_ROWS * stride_as_k,
        shape=(
            gl.cdiv(M, A_SCALE_STRIPE_ROWS)
            - tile_m * (BLOCK_SIZE_M // A_SCALE_STRIPE_ROWS),
            (k_groups - split_k_groups) * A_SCALE_STRIPE_ROWS,
        ),
        strides=(stride_as_m, stride_as_k),
        block_shape=(
            BLOCK_SIZE_M // A_SCALE_STRIPE_ROWS,
            K_GROUPS * A_SCALE_STRIPE_ROWS,
        ),
        layout=shared_AS,
    )
    b_scale_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=b_scale_ptr
        + tile_n * (BLOCK_SIZE_N // SCALE_STRIPE_ROWS) * stride_bs_n
        + split_k_groups * SCALE_STRIPE_ROWS * stride_bs_k,
        shape=(
            gl.cdiv(N, SCALE_STRIPE_ROWS)
            - tile_n * (BLOCK_SIZE_N // SCALE_STRIPE_ROWS),
            (k_groups - split_k_groups) * SCALE_STRIPE_ROWS,
        ),
        strides=(stride_bs_n, stride_bs_k),
        block_shape=(BLOCK_SIZE_N // SCALE_STRIPE_ROWS, K_GROUPS * SCALE_STRIPE_ROWS),
        layout=shared_BS,
    )

    # =====================================================================
    # Allocate shared memory
    # =====================================================================
    smem_A = gl.allocate_shared_memory(
        a_fp4_ptr.type.element_ty,
        [NUM_BUFFERS, BLOCK_SIZE_M, BLOCK_K_BYTES],
        layout=shared_A,
    )
    smem_B = gl.allocate_shared_memory(
        b_preshuf_ptr.type.element_ty,
        [NUM_BUFFERS, BLOCK_SIZE_N // 16, BLOCK_K_BYTES * 16],
        layout=shared_B,
    )
    smem_AS = gl.allocate_shared_memory(
        a_scale_ptr.type.element_ty,
        [
            NUM_BUFFERS,
            BLOCK_SIZE_M // A_SCALE_STRIPE_ROWS,
            K_GROUPS * A_SCALE_STRIPE_ROWS,
        ],
        layout=shared_AS,
    )
    smem_BS = gl.allocate_shared_memory(
        b_scale_ptr.type.element_ty,
        [NUM_BUFFERS, BLOCK_SIZE_N // SCALE_STRIPE_ROWS, K_GROUPS * SCALE_STRIPE_ROWS],
        layout=shared_BS,
    )

    acc = gl.zeros(
        (BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=gl.float32, layout=wmma_acc_layout
    )

    # --- 1. Prologue: fill the NUM_BUFFERS LDS slots ---
    for k_tile in gl.static_range(NUM_BUFFERS):
        _issue_tdm_loads(
            a_desc,
            b_desc,
            a_scale_desc,
            b_scale_desc,
            smem_A,
            smem_B,
            smem_AS,
            smem_BS,
            k_tile,
            BLOCK_K_BYTES,
            K_GROUPS,
            A_SCALE_STRIPE_ROWS,
            SCALE_STRIPE_ROWS,
            NUM_BUFFERS,
            num_warps,
            TDM_FUSION,
        )
    next_load_tile = NUM_BUFFERS
    compute_tile = 0

    # --- 2. Read tile 0 from LDS into registers ---
    gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * TDM_OPS_PER_STAGE)
    a_regs, b_regs, a_scale_regs, b_scale_regs = _load_operands(
        smem_A,
        smem_B,
        smem_AS,
        smem_BS,
        0,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_K_BYTES,
        K_GROUPS,
        A_SCALE_STRIPE_ROWS,
        SCALE_STRIPE_ROWS,
        SCALE_CHUNK_GROUPS,
        dot_a_layout,
        dot_b_layout,
        a_scale_layout,
        b_scale_layout,
    )
    if num_ctas > 1:
        gl.amd.gfx1250.cluster.arrive()

    # --- 3. Main loop: WMMA(current) -> TDM(future tile) -> wait -> read(next) ---
    for _ in range(k_tiles - NUM_BUFFERS):
        acc = gl.amd.gfx1250.wmma_scaled(
            a_regs, a_scale_regs, "e2m1", b_regs, b_scale_regs, "e2m1", acc
        )
        if num_ctas > 1:
            gl.amd.gfx1250.cluster.wait()
        _issue_tdm_loads(
            a_desc,
            b_desc,
            a_scale_desc,
            b_scale_desc,
            smem_A,
            smem_B,
            smem_AS,
            smem_BS,
            next_load_tile,
            BLOCK_K_BYTES,
            K_GROUPS,
            A_SCALE_STRIPE_ROWS,
            SCALE_STRIPE_ROWS,
            NUM_BUFFERS,
            num_warps,
            TDM_FUSION,
        )
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * TDM_OPS_PER_STAGE)
        next_load_tile += 1
        compute_tile += 1
        a_regs, b_regs, a_scale_regs, b_scale_regs = _load_operands(
            smem_A,
            smem_B,
            smem_AS,
            smem_BS,
            compute_tile % NUM_BUFFERS,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            BLOCK_K_BYTES,
            K_GROUPS,
            A_SCALE_STRIPE_ROWS,
            SCALE_STRIPE_ROWS,
            SCALE_CHUNK_GROUPS,
            dot_a_layout,
            dot_b_layout,
            a_scale_layout,
            b_scale_layout,
        )
        if num_ctas > 1:
            gl.amd.gfx1250.cluster.arrive()

    if num_ctas > 1 and NUM_BUFFERS > 1:
        gl.amd.gfx1250.cluster.wait()

    # --- 4. Drain the loaded tiles (no new TDM loads) ---
    for i in gl.static_range(NUM_BUFFERS - 1):
        acc = gl.amd.gfx1250.wmma_scaled(
            a_regs, a_scale_regs, "e2m1", b_regs, b_scale_regs, "e2m1", acc
        )
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2 - i) * TDM_OPS_PER_STAGE)
        compute_tile += 1
        a_regs, b_regs, a_scale_regs, b_scale_regs = _load_operands(
            smem_A,
            smem_B,
            smem_AS,
            smem_BS,
            compute_tile % NUM_BUFFERS,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            BLOCK_K_BYTES,
            K_GROUPS,
            A_SCALE_STRIPE_ROWS,
            SCALE_STRIPE_ROWS,
            SCALE_CHUNK_GROUPS,
            dot_a_layout,
            dot_b_layout,
            a_scale_layout,
            b_scale_layout,
        )

    if num_ctas > 1 and NUM_BUFFERS > 1:
        gl.amd.gfx1250.cluster.arrive()

    # --- 5. Final WMMA ---
    acc = gl.amd.gfx1250.wmma_scaled(
        a_regs, a_scale_regs, "e2m1", b_regs, b_scale_regs, "e2m1", acc
    )
    if num_ctas > 1:
        gl.amd.gfx1250.cluster.wait()

    # --- 6. Epilogue. With split-K, c_ptr is the fp32 (NUM_KSPLIT, M, N) slab of the partial tiles. ---
    if NUM_KSPLIT > 1:
        c_ptr += split_idx.to(gl.int64) * stride_c_k
    _store_c(
        acc,
        c_ptr,
        M,
        N,
        stride_c_m,
        stride_c_n,
        tile_m,
        tile_n,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        REGISTER_STORE,
        shared_C,
        coalesced_store_layout,
    )
