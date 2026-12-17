# SPDX-License-Identifier: MIT
"""The GEMM of the naive MegaMoE kernel (gfx950). naive_mega_moe's GEMM1 and
GEMM2 both call gemm(): one 64-row M tile of MXFP8 activations times a few
16-row blocks of MXFP4 weight rows per wave, over all of K::

    acc[j][m] = W[w_rows[j] + 0..15, :] @ A[a_rows[16m .. 16m + 15], :]^T     (fp32)

The two GEMMs differ only in where the tile's A rows are (the ``a_rows`` table)
and which weight rows each wave owns (``w_rows``).

Every K tile (tile_k K elements):

  1. the workgroup copies the 64 A rows' K tile (FP8) and their E8M0 scales
     global -> LDS, then a barrier,
  2. each wave loads its weight rows' K tile (FP4) and their E8M0 scales,
     reads the A rows from LDS and runs len(w_rows) x 4 MFMAs per 128 K,
     then a barrier (the next K tile overwrites the LDS stage).

Nothing overlaps (no prefetch, one LDS stage). Weights are the plain row-major
reference layout: [N, K/2] FP4 bytes and [N, K/32] E8M0 bytes.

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
from flydsl.expr import range_constexpr

from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import make_lds_copy_ops
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, ptr_buf_tensor

WAVE = 64
WAVES = 4
BLOCK = WAVES * WAVE
TILE_M = 64  # rows of one M tile
MFMA_K = 128  # K of one MFMA = 4 E8M0 blocks of 32


def stage_bytes(tile_k):
    """LDS bytes gemm() needs: one K tile of the 64 A rows, then their scales."""
    return TILE_M * (tile_k + 16) + TILE_M * (tile_k // 32)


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
    w_rows         first rows of this wave's 16-row weight blocks (wave-uniform)

    Returns acc[j][m], 4 fp32 per lane in the layout of the module docstring.
    """
    assert tile_k % MFMA_K == 0 and k % tile_k == 0, f"k={k}, tile_k={tile_k}"
    A_PITCH = tile_k + 16  # LDS bytes of one A row; +16 spreads the ds_read_b128 banks
    AS_LDS = TILE_M * A_PITCH  # then the rows' scales, tile_k / 128 dwords each
    SC_WORDS = tile_k // MFMA_K
    UNITS = tile_k // 16  # 16-byte pieces of one A row's K tile

    tid = fx.Int32(fx.thread_idx.x)
    lane = tid % WAVE
    row16 = lane % 16
    g = lane // 16
    ld32, st32 = make_lds_copy_ops(32)
    ld128, st128 = make_lds_copy_ops(128)
    a_t = ptr_buf_tensor(a, fx.Int32, unit_elems=4)  # 16-byte units
    as_t = ptr_buf_tensor(a_scale)
    w_t = ptr_buf_tensor(w, fx.Int32, unit_elems=4)
    ws_t = ptr_buf_tensor(w_scale)
    mma = fx.make_mma_atom(
        fx.rocdl.cdna4.MFMA_Scale(16, 16, MFMA_K, fx.Float4E2M1FN, fx.Float8E4M3FN, opsel_a=0, opsel_b=0)
    )
    acc = [[fx.make_rmem_tensor(4, fx.Float32) for _ in range_constexpr(TILE_M // 16)] for _ in w_rows]
    for acc_j in acc:
        for acc_jm in acc_j:
            acc_jm.store(fx.Vector.filled(4, 0.0, fx.Float32))

    def scale_of(dword):  # this lane's E8M0 (block g) out of a row's 4 scales for one MFMA
        return (dword >> (g * 8)) & 0xFF

    for kt_i in range(k // tile_k):
        kt = fx.Int32(kt_i)

        # ---- 1. the 64 A rows' K tile and scales -> LDS ----------------------------
        for i in range_constexpr(TILE_M * UNITS // BLOCK):
            r = (tid + i * BLOCK) // UNITS
            q = (tid + i * BLOCK) % UNITS
            st128(stage, r * A_PITCH + q * 16, buf_copy_load(a_t, a_rows[r] * (k // 16) + kt * UNITS + q, unit_elems=4))
        if tid < TILE_M * SC_WORDS:
            dword = as_t[a_rows[tid // SC_WORDS] * (k // MFMA_K) + kt * SC_WORDS + tid % SC_WORDS]
            st32(stage, AS_LDS + tid * 4, fx.Vector.from_elements([dword], fx.Int32))
        fx.barrier()

        # ---- 2. per 128 K: this wave's weights, the A rows from LDS, MFMAs ---------
        for ks in range_constexpr(SC_WORDS):
            w_frag, w_sc = [], []
            for w_row in w_rows:
                row = w_row + row16
                frag = fx.make_rmem_tensor(4, fx.Int32)
                frag.store(buf_copy_load(w_t, row * (k // 32) + (kt * SC_WORDS + ks) * 4 + g, unit_elems=4))
                w_frag.append(frag)
                w_sc.append(scale_of(ws_t[row * (k // MFMA_K) + kt * SC_WORDS + ks]))
            for m in range_constexpr(TILE_M // 16):
                r = m * 16 + row16
                at = r * A_PITCH + ks * MFMA_K + g * 16
                x_frag = fx.make_rmem_tensor(8, fx.Int32)
                x_frag.store(cat8(ld128(stage, at), ld128(stage, at + 64)))
                x_sc = scale_of(fx.Vector(ld32(stage, AS_LDS + (r * SC_WORDS + ks) * 4))[0])
                for j in range_constexpr(len(w_rows)):
                    fx.gemm(mma, acc[j][m], w_frag[j], x_frag, acc[j][m], scale_a=w_sc[j], scale_b=x_sc)
        fx.barrier()  # every wave is done with the stage
    return acc
