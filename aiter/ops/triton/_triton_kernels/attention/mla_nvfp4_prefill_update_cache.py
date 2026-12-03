# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import struct

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr


def _rcp32(gain: float) -> float:
    """RN(1 / fp32(gain)) in FP32. The FP64 quotient rounds to the FP32 one
    without a double-rounding error, because FP64 has more than 2 * 24 + 2
    bits."""
    (g,) = struct.unpack("<f", struct.pack("<f", gain))
    return struct.unpack("<f", struct.pack("<f", 1.0 / g))[0]


# G_KV of aiter.ops.mla_nvfp4.
KV_GAIN = tl.constexpr(89.6)
KV_RCP = tl.constexpr(_rcp32(89.6))


@triton.jit
def _e4m3(v):
    """Round FP32 ``v`` in [2**-9, 448] to E4M3, nearest even. Returns the
    value and its code. The result is exact because the step is a power of
    two."""
    bits = v.to(tl.int32, bitcast=True)
    e = tl.maximum(((bits >> 23) & 0xFF) - 127, -6)
    step = ((e - 3 + 127) << 23).to(tl.float32, bitcast=True)
    x = v * ((3 - e + 127) << 23).to(tl.float32, bitcast=True)
    f = tl.floor(x)
    d = x - f
    odd = (f.to(tl.int32) & 1) == 1
    m = f + tl.where((d > 0.5) | ((d == 0.5) & odd), 1.0, 0.0)
    # Subnormals (e == -6, m < 8) get code m. m == 16 carries into e + 1.
    code = (e + 7) * 8 + (m.to(tl.int32) - 8)
    return m * step, code


@triton.jit
def _e2m1(v):
    """E2M1 of finite ``v >= 0``, nearest even, saturated at 6. Returns the
    value and its code. Below 1 it rounds to multiples of 0.5 (2**22 has an
    ulp of 0.5). From 1 up it rounds to one mantissa bit."""
    small = (v + 4194304.0) - 4194304.0
    bits = v.to(tl.int32, bitcast=True)
    big = ((bits + 0x1FFFFF + ((bits >> 22) & 1)) & -4194304).to(
        tl.float32, bitcast=True
    )
    q = tl.minimum(tl.where(v < 1.0, small, big), 6.0)
    qb = q.to(tl.int32, bitcast=True)
    # q >= 1: 2 * exponent + mantissa bit + 2 (1 -> 2, 1.5 -> 3, ..., 6 -> 7).
    code = tl.where(
        q >= 1.0, ((qb >> 23) - 127) * 2 + ((qb >> 22) & 1) + 2, (q != 0).to(tl.int32)
    )
    return q, code


@triton.jit
def _div_rn_by(a, b, recip):
    """``a / b`` correctly rounded, with ``recip = RN(1 / b)``: one FMA
    corrects ``a * recip`` (Markstein). There is no overflow or underflow
    here."""
    q = a * recip
    return tl.fma(tl.fma(-b, q, a), recip, q)


@triton.jit
def _ftz(v):
    """FP32 subnormals to a zero of the same sign, as the HIP producers'
    flush-to-zero build does."""
    sign = (v.to(tl.int32, bitcast=True) & -2147483648).to(tl.float32, bitcast=True)
    return tl.where(tl.abs(v) < 1.1754943508222875e-38, sign, v)


@triton.jit
def _fp4(x, amax, ideal: tl.constexpr, gain: tl.constexpr, rcp_gain: tl.constexpr):
    """Quantize ``x`` (flushed, see `_ftz`) to its block ``amax`` at
    ``gain``. Returns the signed dequantized value, the 4-bit codes and the
    E4M3 scale code. With ``ideal``, the codes are over amax / 6, else over the
    rounded scale. The sign goes on last, so a negative zero gets code 8."""
    div = tl.where(amax == 0, 1.0, _ftz(tl.math.div_rn(amax, 6.0)))
    scale, scale_code = _e4m3(tl.clamp(div * gain, 1.0 / 512, 448.0))
    if not ideal:
        div = _div_rn_by(scale, gain, rcp_gain)
    # A flushed ideal divisor is 0. The producer then gets Inf (code 6) or
    # NaN (code 8) from its nearest-code search.
    safe = tl.where(div == 0, 1.0, div)
    q, code = _e2m1(_div_rn_by(tl.abs(x), safe, tl.math.div_rn(1.0, safe)))
    neg = (x.to(tl.int32, bitcast=True) >> 31) & 1
    code = code | (neg << 3)
    code = tl.where(div == 0, tl.where(tl.abs(x) > 0, 6 | (neg << 3), 8), code)
    mag = _div_rn_by(q * scale, gain, rcp_gain)
    return tl.where(neg == 1, -mag, mag), code, scale_code


@triton.jit
def _pack(codes, ROWS: tl.constexpr, COLS: tl.constexpr):
    """[ROWS, COLS] 4-bit codes to [ROWS, COLS // 2] bytes, low nibble first."""
    lo, hi = tl.split(tl.reshape(codes, (ROWS, COLS // 2, 2)))
    return (lo | (hi << 4)).to(tl.uint8)


@triton.jit
def _k_nope_block(
    c0,
    x,
    rows,
    valid,
    tile,
    nope_page,
    aux_page,
    TILE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """NoPE channels ``c0 + [0, BLOCK_C)`` of one tile, ``x [TILE, BLOCK_C]``
    (zero past ``valid``). Each 16-token x 16-channel block gets one scale, and
    its codes are over amax / 6."""
    blocks = _ftz(tl.reshape(x.to(tl.float32), (TILE, BLOCK_C // 16, 16)))
    amax = tl.max(tl.max(tl.abs(blocks), axis=2), axis=0)
    _, codes, scale_code = _fp4(blocks, amax[None, :, None], True, KV_GAIN, KV_RCP)
    # Rows past valid get zero codes, also when a flushed divisor gives 0 / 0.
    codes = tl.where((rows < valid)[:, None, None], codes, 0)
    # 16-token x 32-channel bricks: tile, channel group, token, byte.
    b = c0 // 2 + tl.arange(0, BLOCK_C // 2)
    off = (
        tile * 4096 + (b // 16)[None, :] * 256 + rows[:, None] * 16 + (b % 16)[None, :]
    )
    tl.store(nope_page + off, _pack(tl.reshape(codes, (TILE, BLOCK_C)), TILE, BLOCK_C))
    # The scale of block k * 16 + s is at k * 256 + row * 16 + s, 0x7F past valid.
    sc = c0 // 16 + tl.arange(0, BLOCK_C // 16)
    scale_code = tl.reshape(scale_code, (BLOCK_C // 16,))
    scales = tl.where((rows < valid)[:, None], scale_code[None, :], 127).to(tl.uint8)
    soff = 1024 + (sc // 16)[None, :] * 256 + rows[:, None] * 16 + (sc % 16)[None, :]
    tl.store(aux_page + tile * 2048 + soff, scales)


@triton.jit
def _k_rope_tile(
    rope,
    rows,
    valid,
    tile,
    aux_page,
    TILE: tl.constexpr,
    ROPE: tl.constexpr,
):
    """The RoPE part of one tile, ``rope [TILE, ROPE]``: a base and a residual
    per token, each with block16 scales. Past ``valid``, zero codes and scale
    0x7F. The padding bytes of the tile get 0x7F."""
    rb = _ftz(tl.reshape(rope.to(tl.float32), (TILE, ROPE // 16, 16)))
    base, base_codes, base_scale = _fp4(
        rb, tl.max(tl.abs(rb), axis=2)[:, :, None], False, KV_GAIN, KV_RCP
    )
    res = _ftz(rb - base)
    _, res_codes, res_scale = _fp4(
        res, tl.max(tl.abs(res), axis=2)[:, :, None], False, KV_GAIN, KV_RCP
    )
    live = (rows < valid)[:, None]
    rbytes = tl.arange(0, ROPE // 2)
    brick = (rbytes // 16)[None, :] * 256 + rows[:, None] * 16 + (rbytes % 16)[None, :]
    zero_codes = tl.zeros((TILE, ROPE // 2), tl.uint8)
    base_bytes = _pack(tl.reshape(base_codes, (TILE, ROPE)), TILE, ROPE)
    res_bytes = _pack(tl.reshape(res_codes, (TILE, ROPE)), TILE, ROPE)
    aux_tile = aux_page + tile * 2048
    tl.store(aux_tile + brick, tl.where(live, base_bytes, zero_codes))
    tl.store(aux_tile + 512 + brick, tl.where(live, res_bytes, zero_codes))
    blk = tl.arange(0, ROPE // 16)
    base_sf = tl.reshape(base_scale, (TILE, ROPE // 16)).to(tl.uint8)
    res_sf = tl.reshape(res_scale, (TILE, ROPE // 16)).to(tl.uint8)
    unset_sf = tl.full((TILE, ROPE // 16), 127, tl.uint8)
    rs_off = 1536 + rows[:, None] * 16 + blk[None, :]
    tl.store(aux_tile + rs_off, tl.where(live, base_sf, unset_sf))
    tl.store(aux_tile + rs_off + 4, tl.where(live, res_sf, unset_sf))
    pad = tl.arange(0, 512)
    poff = tl.where(pad < 128, 1536 + (pad // 8) * 16 + 8 + pad % 8, 1792 + pad - 128)
    tl.store(aux_tile + poff, tl.full((512,), 127, tl.uint8), mask=pad < 384)


_mla_nvfp4_prefill_update_cache_repr = make_kernel_repr(
    "_mla_nvfp4_prefill_update_cache_kernel", ["BLOCK_C"]
)


@triton.jit(repr=_mla_nvfp4_prefill_update_cache_repr)
def _mla_nvfp4_prefill_update_cache_kernel(
    k_nope_ptr,
    k_rope_ptr,
    gather_ptr,
    page_ids_ptr,
    tile_ids_ptr,
    valid_ptr,
    kv_nope_ptr,
    kv_aux_ptr,
    stride_k_nope,
    stride_k_rope,
    TILE: tl.constexpr,
    NOPE: tl.constexpr,
    ROPE: tl.constexpr,
    NOPE_PAGE_BYTES: tl.constexpr,
    AUX_PAGE_BYTES: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """One tile: gather its rows from the latent, quantize them and write them
    into its page, BLOCK_C NoPE channels at a time."""
    t = tl.program_id(0)
    page = tl.load(page_ids_ptr + t).to(tl.int64)
    if page >= 0:
        tile = tl.load(tile_ids_ptr + t).to(tl.int64)
        valid = tl.load(valid_ptr + t).to(tl.int64)
        rows = tl.arange(0, TILE)
        live = (rows < valid)[:, None]
        tokens = tl.load(gather_ptr + t * TILE + rows, mask=rows < valid, other=0)
        tokens = tokens.to(tl.int64)
        nope_page = kv_nope_ptr + page * NOPE_PAGE_BYTES
        aux_page = kv_aux_ptr + page * AUX_PAGE_BYTES
        for c0 in tl.static_range(0, NOPE, BLOCK_C):
            cc = c0 + tl.arange(0, BLOCK_C)
            x = tl.load(
                k_nope_ptr + tokens[:, None] * stride_k_nope + cc[None, :],
                mask=live,
                other=0.0,
            )
            _k_nope_block(c0, x, rows, valid, tile, nope_page, aux_page, TILE, BLOCK_C)
        rc = tl.arange(0, ROPE)
        rope = tl.load(
            k_rope_ptr + tokens[:, None] * stride_k_rope + rc[None, :],
            mask=live,
            other=0.0,
        )
        _k_rope_tile(rope, rows, valid, tile, aux_page, TILE, ROPE)
