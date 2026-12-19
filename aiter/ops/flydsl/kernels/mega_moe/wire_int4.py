# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 FlyDSL Project Contributors
"""INT4 combine wire codec (``int4_blockwise_1x16``) for CDNA4 (gfx950) MegaMoE.

Row layout for ``model_dim`` elements (``nb = model_dim // 512`` blocks of 512 columns, ``1 <= nb <= 16``,
so ``model_dim`` is a multiple of 512 up to 8192):
  - ``[0, model_dim // 2)``: packed offset-8 uint4 nibbles (256 B per 512-col block, 8 nibbles / i32).
  - ``[model_dim // 2, model_dim // 2 + model_dim // 16)``: per-16 group bytes ``gb`` (32 B per 512-col block):
    bit 7 encodes the extreme-value sign (maps the largest magnitude onto signed -8 for 8/7 extra range),
    bits 6..0 encode a 7-bit log-mantissa ``em`` in [0, 127].
  - ``[model_dim // 2 + model_dim // 16, ...)``: per-512 wave-shared exponents ``ew`` in [19, 254]
    (1 byte per 512-col block, padded to 16 B).

At ``row_align=128`` this occupies ~0.57 B/elem (2048 B at D=3584, 2944 B at D=5120, 4096 B at D=7168).

Dynamic-range and non-finite contract:
  - ``decode_step16d_f32`` clamps the reconstructed exponent/mantissa word ``pk`` to ``0x7F7``, capping
    decoded magnitudes at ``~1.595e38`` (values with ``|x| >= 2^127`` clip).
  - Because ``ew`` is clamped to ``[19, 254]`` and CDNA4 ``v_med3_f32(NaN, 0.0, 15.0) = 0.0``, an
    upstream ``NaN`` or ``Inf`` pins the 512-column block's ``ew = 254`` (zeroing sibling elements
    with ``|x| < 2^109``) and saturates to finite ``±1.595e38`` rather than propagating ``NaN``/``Inf``.
"""

import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from ..dpp_utils import swap_max_f32, update_dpp_i32
from ..kernels_common import ceildiv
from ..mxfp4_gemm_common import _fabs_f32 as fabs_f32

INT4_EW_MIN = 19
INT4_EW_MAX = 254
INT4_BLOCK_COLS = 512
INT4_MAX_BLOCKS = 16
INT4_MAX_MODEL_DIM = INT4_BLOCK_COLS * INT4_MAX_BLOCKS
# Rank-local scale-stage bytes per (m_block, n_block, row): 32 B gb (dwords 0..7) + 4 B ew (dword 8),
# padded to 48 B (3 x 16 B groups) so p2p_scatter_epilog writes both in one dword store and
# _send_staged_scales reads both in one dwordx4 load (disjoint cache lines per n_block).
INT4_STAGE_GB_BYTES = 32
INT4_STAGE_UNIT_BYTES = 48
INT4_STAGE_UNIT_I32 = INT4_STAGE_UNIT_BYTES // 4
INT4_STAGE_UNIT_GROUPS = INT4_STAGE_UNIT_BYTES // 16


def validate_int4_model_dim(model_dim: int, bn: int = INT4_BLOCK_COLS) -> int:
    """Validate ``model_dim`` and ``bn`` for ``int4_blockwise_1x16`` and return ``nb = model_dim // 512``."""
    n = int(model_dim)
    bn_i = int(bn)
    if bn_i != INT4_BLOCK_COLS:
        raise ValueError(
            f"int4_blockwise_1x16 requires BN={INT4_BLOCK_COLS}, got {bn_i}"
        )
    if n <= 0 or n % INT4_BLOCK_COLS != 0:
        raise ValueError(
            f"int4_blockwise_1x16 requires positive model_dim divisible by {INT4_BLOCK_COLS}, got {n}"
        )
    nb = n // INT4_BLOCK_COLS
    if nb > INT4_MAX_BLOCKS:
        raise ValueError(
            f"int4_blockwise_1x16 supports at most {INT4_MAX_BLOCKS} blocks "
            f"(model_dim <= {INT4_MAX_MODEL_DIM}), got model_dim={n} ({nb} blocks)"
        )
    return nb


def int4_payload_nbytes(model_dim: int) -> int:
    """Byte length of the packed INT4 nibble payload for one row."""
    validate_int4_model_dim(model_dim)
    return int(model_dim) // 2


def int4_gb_nbytes(model_dim: int) -> int:
    """Byte length of the per-16 group-scale bytes for one row."""
    validate_int4_model_dim(model_dim)
    return int(model_dim) // 16


def int4_ew_nbytes(model_dim: int, bn: int = INT4_BLOCK_COLS) -> int:
    """16-byte-padded byte length of the per-block wave-shared exponents for one row."""
    nb = validate_int4_model_dim(model_dim, bn)
    return ceildiv(nb, 16) * 16


def int4_row_nbytes(model_dim: int) -> int:
    """Unaligned receiver row stride in bytes for one ``int4_blockwise_1x16`` combine row."""
    n = int(model_dim)
    return int4_payload_nbytes(n) + int4_gb_nbytes(n) + int4_ew_nbytes(n)


def _clamp_i32(x: fx.Int32, lo: int, hi: int) -> fx.Int32:
    lo_v = fx.Int32(lo)
    hi_v = fx.Int32(hi)
    return (x < lo_v).select(lo_v, (x > hi_v).select(hi_v, x))


def quant_int4_1x16(vals, *, c15_f32=None):
    """Quantize 8 float32 values per lane (512 values across 64 lanes = 32 groups of 16).

    Adjacent lane pairs ``(2g, 2g+1)`` form one 16-element group sharing signed 7-bit log-step ``gb``;
    all 64 lanes share one wave-uniform 8-bit exponent ``ew`` in [19, 254].

    Returns ``(nib_word, gb_quad, ew)``:
      - ``nib_word`` (i32): 8 packed offset-8 uint4 nibbles for this lane's 8 elements.
      - ``gb_quad`` (i32): on lanes ``(lane & 7) == 0``, 4 consecutive ``gb`` bytes ``gb[4q..4q+3]``.
      - ``ew`` (i32): wave-uniform shared exponent in [19, 254].
    """
    assert len(vals) == 8
    # Balanced reduction tree enables v_max3_f32 / v_min3_f32.
    mx01 = vals[0].maximumf(vals[1])
    mx23 = vals[2].maximumf(vals[3])
    mx45 = vals[4].maximumf(vals[5])
    mx67 = vals[6].maximumf(vals[7])
    mx8 = mx01.maximumf(mx23).maximumf(mx45.maximumf(mx67))

    mn01 = vals[0].minimumf(vals[1])
    mn23 = vals[2].minimumf(vals[3])
    mn45 = vals[4].minimumf(vals[5])
    mn67 = vals[6].minimumf(vals[7])
    mn8 = mn01.minimumf(mn23).minimumf(mn45.minimumf(mn67))

    # 2-lane group reduction (lanes 2g <-> 2g+1) via quad_perm [1,0,3,2] (0xB1).
    mx_p = fx.Int32(
        update_dpp_i32(fx.Int32(0), mx8.bitcast(fx.Int32), 0xB1, 0xF, 0xF, True)
    ).bitcast(fx.Float32)
    mn_p = fx.Int32(
        update_dpp_i32(fx.Int32(0), mn8.bitcast(fx.Int32), 0xB1, 0xF, 0xF, True)
    ).bitcast(fx.Float32)
    mx = mx8.maximumf(mx_p)
    mn = mn8.minimumf(mn_p)

    abs_mx = fabs_f32(mx)
    abs_mn = fabs_f32(mn)
    ext = (abs_mx >= abs_mn).select(mx, mn)
    agrp = abs_mx.maximumf(abs_mn)

    # Wave-64 absmax without ds_bpermute: agrp >= 0, so unsigned u32 max folds DPP moves
    # into v_max_u32_dpp (1 inst/step instead of v_mov_b32_dpp + v_maximum3_f32 + s_nop).
    w_u = agrp.bitcast(fx.Uint32)
    for ctrl in (0x4E, 0x141, 0x140):
        peer = fx.Uint32(update_dpp_i32(fx.Int32(0), w_u, ctrl, 0xF, 0xF, True))
        w_u = (w_u > peer).select(w_u, peer)
    w_amax = swap_max_f32(w_u.bitcast(fx.Float32))

    # Raw readfirstlane: hoist wave-uniform exponent into SGPRs for scalar ew math.
    w_bits = fx.Int32(
        fx.rocdl.readfirstlane(T.i32, w_amax.bitcast(fx.Int32).ir_value())
    )
    # +0x080000 rounds mantissas >= 1.9375 up to ew+1 so peak groups avoid 1.875 clipping.
    ew_raw = ((w_bits + fx.Int32(0x080000)).shrui(fx.Int32(23))) & fx.Int32(0xFF)
    # Keep ew in an SGPR so f_scale and (ew << 3) - 144 stay on SALU without burning VALU/VGPRs.
    ew = fx.Int32(
        fx.rocdl.readfirstlane(
            T.i32, _clamp_i32(ew_raw, INT4_EW_MIN, INT4_EW_MAX).ir_value()
        )
    )

    # Per-16 log-scale em in [0, 127]: f_val = agrp * 2^(142 - ew), round top 3 mantissa bits.
    f_scale = ((fx.Int32(269) - ew) << fx.Int32(23)).bitcast(fx.Float32)
    f_val = agrp * f_scale
    em_raw = (
        (f_val.bitcast(fx.Int32) + fx.Int32(0x80000)).shrui(fx.Int32(20))
    ) - fx.Int32(127 << 3)
    em = _clamp_i32(em_raw, 0, 127)

    # Bit 7 of gb encodes sign(ext) < 0; d takes the opposite sign so ext / d == -8 (nibble 0).
    sign_gb = (ext < fx.Float32(0.0)).select(fx.Int32(0x80), fx.Int32(0))
    gb = sign_gb | em

    # Reconstruct exact step d = (-1)^(sign_gb == 0) * (1 + (em&7)/8) * 2^(ew - 18 + (em>>3) - 127).
    ew_base = (ew << fx.Int32(3)) - fx.Int32(144)
    d_exp = ew_base + em
    d_bits = ((sign_gb ^ fx.Int32(0x80)) << fx.Int32(24)) | (d_exp << fx.Int32(20))
    d_f32 = d_bits.bitcast(fx.Float32)
    # Raw v_rcp_f32: fx has no fast reciprocal; 1 ULP (~1e-7) is 5e5x finer than 4-bit quantization.
    inv_d = fx.Float32(fx.rocdl.rcp(T.f32, d_f32.ir_value()))

    # Quantize 8 floats -> 8 offset-8 uint4 nibbles via FMA + v_med3_f32 clamp + RNE magic add.
    q_raw = fx.Vector(
        fx.math.fma(
            fx.Vector.from_elements(vals, fx.Float32),
            fx.Vector.from_elements([inv_d] * 8, fx.Float32),
            fx.Vector.filled(8, 8.0, fx.Float32),
        )
    )
    c0 = fx.Float32(0.0).ir_value()
    c15 = (fx.Float32(15.0) if c15_f32 is None else fx.Float32(c15_f32)).ir_value()
    # Raw fmed3: single-instruction v_med3_f32 clamp to [0.0, 15.0] per element.
    clamped = fx.Vector.from_elements(
        [
            fx.Float32(fx.rocdl.fmed3(T.f32, fx.Float32(q_raw[i]).ir_value(), c0, c15))
            for i in range_constexpr(8)
        ],
        fx.Float32,
    )
    q_bits = (clamped + fx.Float32(12582912.0)).bitcast(fx.Int32)
    # q_bits[i] = 0x4B400000 | q_i; (q_bits[2p+1] << 4) has low byte q_hi << 4, and perm_b32 reads only byte 0.
    bytes4 = [
        (fx.Int32(q_bits[2 * p]) & fx.Int32(0xF))
        | (fx.Int32(q_bits[2 * p + 1]) << fx.Int32(4))
        for p in range_constexpr(4)
    ]
    # Raw perm_b32: pack 4 low bytes into 1 i32 in 3 instructions (as _pack_offset_u8).
    lo = fx.Int32(fx.rocdl.perm_b32(bytes4[1], bytes4[0], fx.Int32(0x0C0C0400)))
    hi = fx.Int32(fx.rocdl.perm_b32(bytes4[3], bytes4[2], fx.Int32(0x0C0C0400)))
    nib_word = (hi << fx.Int32(16)) | lo

    # Pack 4 group bytes across each 8-lane chunk onto lanes (lane & 7) == 0 via 2 DPP moves:
    # quad_perm [2,3,0,1] (0x4E) gathers lane+2 into lane; row_shl:4 (0x104) gathers lane+4 into lane.
    gb_x2 = fx.Int32(update_dpp_i32(fx.Int32(0), gb, 0x4E, 0xF, 0xF, True))
    gb_pair = gb | (gb_x2 << fx.Int32(8))
    gb_hi = fx.Int32(update_dpp_i32(fx.Int32(0), gb_pair, 0x104, 0xF, 0xF, True))
    gb_quad = gb_pair | (gb_hi << fx.Int32(16))
    return nib_word, gb_quad, ew


def pack_ew_to_vec4(ew_lane: fx.Int32, base_lane: int = 0) -> fx.Vector:
    """Pack up to 16 per-block ``ew`` bytes held in lanes ``base_lane..base_lane+15`` into a wave-uniform ``vec<4, i32>``."""
    ew1 = fx.Int32(update_dpp_i32(fx.Int32(0), ew_lane, 0xB1, 0xF, 0xF, True))
    ew_pair = ew_lane | (ew1 << fx.Int32(8))
    ew_hi = fx.Int32(update_dpp_i32(fx.Int32(0), ew_pair, 0x4E, 0xF, 0xF, True))
    ew_quad = ew_pair | (ew_hi << fx.Int32(16))
    # Raw readlane: gather lanes base_lane+{0, 4, 8, 12} into wave-uniform SGPRs without LDS or ds_bpermute.
    words = [
        fx.Int32(fx.rocdl.readlane(T.i32, ew_quad, base_lane + lane_idx))
        for lane_idx in range_constexpr(0, 16, 4)
    ]
    return fx.Vector.from_elements(words, fx.Int32)


def bcast_gb_even_to_pair(gb_even: fx.Int32) -> fx.Int32:
    """Broadcast ``gb`` loaded on even lanes ``2g`` to both ``2g`` and ``2g+1`` in 1 DPP move."""
    # quad_perm [0,0,2,2] (0xA0): lane 0,1 read lane 0; lane 2,3 read lane 2 (zero ds_bpermute).
    return fx.Int32(update_dpp_i32(fx.Int32(0), gb_even, 0xA0, 0xF, 0xF, True))


def decode_step16d_f32(gb_i32: fx.Int32, ew_i32: fx.Int32) -> fx.Float32:
    """NaN-safe group step ``16 * d`` from unsigned ``gb`` byte and wave ``ew``."""
    mant = gb_i32 & fx.Int32(0x7F)
    pk = _clamp_i32((ew_i32 << fx.Int32(3)) + mant - fx.Int32(112), 0, 0x7F7)
    sign_shifted = ((gb_i32 & fx.Int32(0x80)) ^ fx.Int32(0x80)) << fx.Int32(24)
    return (sign_shifted | (pk << fx.Int32(20))).bitcast(fx.Float32)


def decode_int4_x8_raw(raw_i32: fx.Int32) -> fx.Vector:
    """Decode 8 offset-8 uint4 nibbles into ``vec<8, f32>`` in ``[-0.5, 0.4375]`` via ``v_cvt_off_f32_i4``."""
    # XOR 0x88888888 converts offset-8 uint4 [0..15] to signed two's-complement int4 [-8..+7].
    even = fx.Int32(raw_i32) ^ fx.Int32(-0x77777778)
    odd = even.shrui(fx.Int32(4))
    elems = []
    for j in range_constexpr(4):
        # Raw cvt_off_f32_i4: CDNA4 hardware int4->f32 (/16) in 1 instruction per nibble (no fx wrapper).
        elems.append(fx.Float32(fx.rocdl.cvt_off_f32_i4(even.ir_value(), byte_sel=j)))
        elems.append(fx.Float32(fx.rocdl.cvt_off_f32_i4(odd.ir_value(), byte_sel=j)))
    return fx.Vector.from_elements(elems, fx.Float32)
