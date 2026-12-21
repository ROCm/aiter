# SPDX-License-Identifier: MIT
"""The GEMM of the naive MegaMoE kernel (gfx950). naive_mega_moe's GEMM1 and
GEMM2 both call gemm(): one 64-row M tile of MXFP8 activations times a few
16-row blocks of MXFP4 weight rows per wave, over all of K::

    acc[j][m] = W[block j, :] @ A[a_rows[16m .. 16m + 15], :]^T     (fp32)

Each wave computes four 16-row blocks in small_m's a16w4 layout. GEMM1
pairs gate with up. GEMM2 pairs adjacent blocks of hidden columns.

Three LDS stages hold activation tiles and E8M0 scales. The prologue issues
two tiles, the main loop refills the released stage, and the epilogue drains
the ring. VGPR slots alternate between 128-K steps within a tile.

MFMA: v_mfma_scale_f32_16x16x128_f8f6f4 with the weights as operand A (FP4) and
the activations as operand B (FP8), so one instruction is a 16 (weight rows) x
16 (activation rows) block. Lane l, g = l // 16 (check_mfma_layout.py tests
this)::

    weights      row l % 16, K bytes [16g, 16g + 16)                   (32 FP4)
    activations  row l % 16, K bytes [16g, +16) and [64 + 16g, +16)    (32 FP8)
    scales       the E8M0 of 32-element K block g of that row
    acc value i  activation row l % 16, weight row 4g + i
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl

from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import make_lds_copy_ops
from aiter.ops.flydsl.kernels.mega_moe.gemm_ring import _dma
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, ptr_buf_tensor

WAVE = 64
WAVES = 4
BLOCK = WAVES * WAVE
TILE_M = 64  # rows of one M tile
MFMA_K = 128  # K of one MFMA = 4 E8M0 blocks of 32
LDS_STAGES = 3
WAVE_COPY_BYTES = WAVE * 16
W_CACHE = 3  # gfx950 sc0 nt for W1, W2 and the W1 scales


def packed_scale_cols(k):
    """shuffle_scale_a16w4 pads E8M0 rows to pairs of 128-K steps."""
    return (k + 255) // 256 * 8


def stage_bytes(tile_k):
    """LDS bytes for the activation and scale ring."""
    return LDS_STAGES * TILE_M * (tile_k + tile_k // 32)


def cat8(lo, hi):
    """Two Vecs of 4 -> one Vec of 8 (lo first)."""
    return fx.Vector(lo).shuffle(fx.Vector(hi), list(range(8)))


@flyc.jit
def gemm(stage, a, a_scale, a_rows, w, w_scale, w_rows, *, k, tile_k):
    """One M tile x this wave's weight rows, over all of K.

    stage          LDS byte address of stage_bytes(tile_k) free bytes
    a, a_scale     FP8 rows [*, k] and their E8M0 bytes [*, k / 32] (i64 addresses)
    a_rows         LDS table: a_rows[r] is the row of ``a`` that is tile row r
                   (an empty tile row may name any row; the caller drops its output)
    w, w_scale     this expert's FP4 weights [N, k / 2] and E8M0 [N, k / 32]
    w_rows         first rows of two gate/up pairs (GEMM1) or four independent blocks (GEMM2)

    Returns acc[j][m], 4 fp32 per lane in the layout of the module docstring.
    """
    assert tile_k % MFMA_K == 0 and k % tile_k == 0, f"k={k}, tile_k={tile_k}"
    K_TILES = k // tile_k
    K_STEPS = tile_k // MFMA_K
    M_BLOCKS = TILE_M // 16
    gate_up = len(w_rows) == 2  # two paired blocks in GEMM1, four independent blocks in GEMM2
    N_BLOCKS = 2 * len(w_rows) if gate_up else len(w_rows)
    ws_cache = W_CACHE if gate_up else 0  # keep W2 scales cacheable across adjacent K steps
    pair_dwords = 32 * packed_scale_cols(k) // 4
    STEP_BYTES = TILE_M * (MFMA_K + 4)
    STAGE_BYTES = K_STEPS * STEP_BYTES
    SCALE_OFFSET = TILE_M * MFMA_K
    AHEAD = min(K_TILES, LDS_STAGES - 1)
    STEADY = K_TILES - AHEAD

    tid = fx.Int32(fx.thread_idx.x)
    lane = tid % WAVE
    wave = tid // WAVE
    row16 = lane % 16
    g = lane // 16
    ld32, _ = make_lds_copy_ops(32)
    ld128, _ = make_lds_copy_ops(128)
    lds = fx.inttoptr(
        fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16), fx.Int32(stage)
    )
    a_t = fx.logical_divide(ptr_buf_tensor(a, fx.Int8), fx.make_layout(1, 1))
    as_t = fx.logical_divide(ptr_buf_tensor(a_scale, fx.Int8), fx.make_layout(1, 1))
    a_copy = fx.make_copy_atom(rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
    scale_copy = fx.make_copy_atom(rocdl.cdna4.BufferLoadAsyncLDS32b(), 32)
    w_t = ptr_buf_tensor(w, fx.Int32, unit_elems=4)
    ws_t = ptr_buf_tensor(w_scale)
    mma = fx.make_mma_atom(
        rocdl.cdna4.MFMA_Scale(16, 16, MFMA_K, fx.Float4E2M1FN, fx.Float8E4M3FN, opsel_a=0, opsel_b=0)
    )
    acc = [[fx.make_rmem_tensor(4, fx.Float32) for _ in range_constexpr(M_BLOCKS)] for _ in range_constexpr(N_BLOCKS)]
    for acc_j in acc:
        for acc_jm in acc_j:
            acc_jm.store(fx.Vector.filled(4, 0.0, fx.Float32))

    def new_slot():
        return (
            [fx.make_rmem_tensor(8, fx.Int32) for _ in range_constexpr(M_BLOCKS)],
            [fx.make_rmem_tensor(1, fx.Int32) for _ in range_constexpr(M_BLOCKS)],
            [fx.make_rmem_tensor(4, fx.Int32) for _ in range_constexpr(N_BLOCKS)],
            [fx.make_rmem_tensor(1, fx.Int32) for _ in range_constexpr(N_BLOCKS)],
        )

    slots = [new_slot(), new_slot()]

    # A DMA writes one contiguous 1 KiB wave chunk. Each 16-row block has
    # two chunks, one for each 64-K half of the lane's FP8 operand.
    chunks = [wave + WAVES * i for i in range_constexpr(M_BLOCKS * 2 // WAVES)]
    a_offsets = [a_rows[(chunk // 2) * 16 + row16] * k + (chunk % 2) * 64 + g * 16 for chunk in chunks]
    scale_offset = a_rows[lane] * (k // 32)

    def issue(kt, lds_slot):
        for ks in range_constexpr(K_STEPS):
            base = lds_slot * STAGE_BYTES + ks * STEP_BYTES
            for chunk, offset in zip(chunks, a_offsets):
                _dma(a_copy, a_t, offset, lds, base + chunk * WAVE_COPY_BYTES, kt * tile_k + ks * MFMA_K)
            if wave == 0:
                _dma(scale_copy, as_t, scale_offset, lds, base + SCALE_OFFSET, kt * (tile_k // 32) + ks * 4)
        rocdl.asyncmark()

    def wait_oldest(newer_tiles):
        rocdl.wait_asyncmark(newer_tiles)
        rocdl.s_waitcnt(lgkmcnt=0)
        fx.barrier()

    def load_step(slot, kt, ks, newer_tiles=None):
        """Load one MFMA step into VGPRs from GMEM (W) and the LDS ring (A)."""
        a_frag, a_scales, w_frag, w_scales = slot
        step = kt * K_STEPS + ks
        for j in range_constexpr(N_BLOCKS // 2):
            # A dword packs the two blocks' scales for the even then odd K step.
            pair = w_rows[j] // 16 if const_expr(gate_up) else w_rows[2 * j] // 32
            dword = buf_copy_load(ws_t, pair * pair_dwords + (step // 2) * WAVE + lane, cache_modifier=ws_cache)
            for side in range_constexpr(2):
                # Keep gate blocks first in GEMM1 and natural column order in GEMM2.
                idx = j + side * len(w_rows) if const_expr(gate_up) else 2 * j + side
                w_idx = (pair * 2 + side) * (k // 2) + step * WAVE + lane
                w_frag[idx].store(buf_copy_load(w_t, w_idx, unit_elems=4, cache_modifier=W_CACHE))
                scale = (dword >> (((step % 2) * 2 + side) * 8)) & 0xFF
                w_scales[idx].store(fx.Vector.from_elements([scale], fx.Int32))

        # Issue the independent GMEM weight loads before waiting on the tile's A DMA.
        if const_expr(newer_tiles is not None):
            wait_oldest(newer_tiles)
        base = (kt % LDS_STAGES) * STAGE_BYTES + ks * STEP_BYTES
        for m in range_constexpr(M_BLOCKS):
            off = base + 2 * m * WAVE_COPY_BYTES + lane * 16
            a_frag[m].store(cat8(ld128(stage, off), ld128(stage, off + WAVE_COPY_BYTES)))
            row = m * 16 + row16
            a_scales[m].store(ld32(stage, base + SCALE_OFFSET + row * 4))

    def scale_of(fragment):
        return (fx.Vector(fragment.load())[0] >> (g * 8)) & 0xFF

    def mma_step(slot):
        a_frag, a_scales, w_frag, w_scales = slot
        for m in range_constexpr(M_BLOCKS):
            for j in range_constexpr(N_BLOCKS):
                sw = fx.Vector(w_scales[j].load())[0]
                fx.gemm(
                    mma, acc[j][m], w_frag[j], a_frag[m], acc[j][m],
                    scale_a=sw, scale_b=scale_of(a_scales[m]),
                )  # fmt: skip

    def compute(kt, next_newer):
        """Consume tile kt and prime slot 0 for the next tile, if any."""
        for ks in range_constexpr(K_STEPS):
            last = ks + 1 == K_STEPS
            mma_step(slots[ks % 2])
            if const_expr(not last):
                load_step(slots[(ks + 1) % 2], kt, ks + 1)
            if const_expr(last and next_newer is not None):
                load_step(slots[0], kt + 1, 0, next_newer)

    # Prologue: fill the first LDS stages and prepare the first MFMA operands.
    for t in range_constexpr(AHEAD):
        issue(t, t)
    load_step(slots[0], 0, 0, AHEAD - 1)

    # Steady state: refill the released LDS stage and compute one K tile.
    for kt in range(STEADY):
        nxt = fx.Int32(kt) + AHEAD
        issue(nxt, nxt % LDS_STAGES)
        compute(fx.Int32(kt), AHEAD - 1)

    # Epilogue: drain the remaining tiles without issuing new DMA.
    for j in range_constexpr(AHEAD):
        kt = STEADY + j
        newer = AHEAD - 2 - j if j + 1 < AHEAD else None
        compute(kt, newer)
    fx.barrier()  # the caller will reuse the ring's LDS for the output tile
    return acc
