# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Complete MI308X seam gates and normalize the collapsed activation in one launch."""

import functools

import torch
import triton
import triton.language as tl

_LOG2E = tl.constexpr(1.4426950408889634)


# ----------------------------------------------------------------------- asm


@triton.jit
def _vop(x, OP: tl.constexpr):
    """One VALU transcendental (v_rcp_f32, v_rcp_iflag_f32, v_rsq_f32,
    v_exp_f32), as the aiter kernels use it."""
    return tl.inline_asm_elementwise(
        OP + " $0, $1\ns_nop 1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _dpp_add(x, CTRL: tl.constexpr):
    """x[lane'] + x[lane] over a full-row DPP pattern (every lane written)."""
    return tl.inline_asm_elementwise(
        "s_nop 1\nv_add_f32_dpp $0, $1, $1 " + CTRL + " row_mask:0xf bank_mask:0xf",
        "=v,v",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dpp_add_rows(x, CTRL: tl.constexpr, MASK: tl.constexpr):
    """row_bcast add on the rows of MASK; other rows keep x (dst tied to src)."""
    return tl.inline_asm_elementwise(
        "s_nop 1\nv_add_f32_dpp $0, $1, $1 "
        + CTRL
        + " row_mask:"
        + MASK
        + " bank_mask:0xf",
        "=v,0",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dpp_max(x, CTRL: tl.constexpr):
    return tl.inline_asm_elementwise(
        "s_nop 1\nv_max_f32_dpp $0, $1, $1 " + CTRL + " row_mask:0xf bank_mask:0xf",
        "=v,v",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _wave_sum(x):
    """A 64-lane DPP butterfly whose lane 63 holds the balanced tree's total
    over the lanes in order -- the value of aiter's wave reduction."""
    x = _dpp_add(x, "quad_perm:[1,0,3,2]")
    x = _dpp_add(x, "quad_perm:[2,3,0,1]")
    x = _dpp_add(x, "row_ror:4")
    x = _dpp_add(x, "row_ror:8")
    x = _dpp_add_rows(x, "row_bcast:15", "0xa")
    x = _dpp_add_rows(x, "row_bcast:31", "0xc")
    return x


@triton.jit
def _bcast63(x):
    """Lane 63's value in every lane (its sum with zeros: exact)."""
    lane = tl.arange(0, 64)
    return tl.zeros_like(x) + tl.sum(tl.where(lane == 63, x, 0.0), 0)


# ------------------------------------------------------------------ bits


@triton.jit
def _lo(w):
    """The BF16 in the low half of a dword, as FP32."""
    return (w << 16).to(tl.float32, bitcast=True)


@triton.jit
def _hi(w):
    """The BF16 in the high half of a dword, as FP32."""
    return (w & -65536).to(tl.float32, bitcast=True)


@triton.jit
def _lo32(q):
    """The low dword of a qword."""
    return q.to(tl.int32)


@triton.jit
def _hi32(q):
    """The high dword of a qword."""
    return (q >> 32).to(tl.int32)


@triton.jit
def _rne_bits(x):
    """FP32 -> BF16 bits (low 16 bits of an int32), nearest even."""
    return (x.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32)) & 65535


@triton.jit
def _q8b(x):
    """rmsnorm_quant's FP8 code of x (v_med3 clamp to +-240, v_cvt_pk_fp8_f32,
    gfx942 e4m3fnuz) in the low byte of an int64."""
    return (
        tl.clamp(x, -240.0, 240.0)
        .to(tl.float8e4b8)
        .to(tl.int8, bitcast=True)
        .to(tl.int64)
        & 255
    )


# ------------------------------------------------------------ norm, gates


@triton.jit
def _norm_exact(
    t,
    lane,
    x32_ptr,  # (T, H/2) int32 view of the BF16 collapse
    w32_ptr,  # (H/2,) int32 view of the norm weight
    norm_ptr,  # (T, H) FP8                               [TOKEN_QUANT]
    norm32_ptr,  # (T, H/2) int32 view of the BF16 norm   [not TOKEN_QUANT]
    qscale_ptr,  # (T,) fp32                              [TOKEN_QUANT]
    inv_fp8_max,
    H: tl.constexpr,
    NORM_EPS: tl.constexpr,
    TOKEN_QUANT: tl.constexpr,
):
    """Row t's aiter rms_norm (or rmsnorm_quant per-token FP8) in one wave:
    lane l plays threads (vw, l) of its 256 x 24 layout, thread by thread."""
    # fmt: off
    # --- BEGIN GENERATED norm
    xq = x32_ptr.to(tl.pointer_type(tl.int64)) + t * (H // 4) + lane * 2
    wq = w32_ptr.to(tl.pointer_type(tl.int64)) + lane * 2
    xq000 = tl.load(xq + 0)
    wq000 = tl.load(wq + 0)
    xq001 = tl.load(xq + 1)
    wq001 = tl.load(wq + 1)
    xq010 = tl.load(xq + 128)
    wq010 = tl.load(wq + 128)
    xq011 = tl.load(xq + 129)
    wq011 = tl.load(wq + 129)
    xq020 = tl.load(xq + 256)
    wq020 = tl.load(wq + 256)
    xq021 = tl.load(xq + 257)
    wq021 = tl.load(wq + 257)
    xq100 = tl.load(xq + 384)
    wq100 = tl.load(wq + 384)
    xq101 = tl.load(xq + 385)
    wq101 = tl.load(wq + 385)
    xq110 = tl.load(xq + 512)
    wq110 = tl.load(wq + 512)
    xq111 = tl.load(xq + 513)
    wq111 = tl.load(wq + 513)
    xq120 = tl.load(xq + 640)
    wq120 = tl.load(wq + 640)
    xq121 = tl.load(xq + 641)
    wq121 = tl.load(wq + 641)
    xq200 = tl.load(xq + 768)
    wq200 = tl.load(wq + 768)
    xq201 = tl.load(xq + 769)
    wq201 = tl.load(wq + 769)
    xq210 = tl.load(xq + 896)
    wq210 = tl.load(wq + 896)
    xq211 = tl.load(xq + 897)
    wq211 = tl.load(wq + 897)
    xq220 = tl.load(xq + 1024)
    wq220 = tl.load(wq + 1024)
    xq221 = tl.load(xq + 1025)
    wq221 = tl.load(wq + 1025)
    xq300 = tl.load(xq + 1152)
    wq300 = tl.load(wq + 1152)
    xq301 = tl.load(xq + 1153)
    wq301 = tl.load(wq + 1153)
    x000 = _lo32(xq000)
    w000 = _lo32(wq000)
    x001 = _hi32(xq000)
    w001 = _hi32(wq000)
    x002 = _lo32(xq001)
    w002 = _lo32(wq001)
    x003 = _hi32(xq001)
    w003 = _hi32(wq001)
    x010 = _lo32(xq010)
    w010 = _lo32(wq010)
    x011 = _hi32(xq010)
    w011 = _hi32(wq010)
    x012 = _lo32(xq011)
    w012 = _lo32(wq011)
    x013 = _hi32(xq011)
    w013 = _hi32(wq011)
    x020 = _lo32(xq020)
    w020 = _lo32(wq020)
    x021 = _hi32(xq020)
    w021 = _hi32(wq020)
    x022 = _lo32(xq021)
    w022 = _lo32(wq021)
    x023 = _hi32(xq021)
    w023 = _hi32(wq021)
    x100 = _lo32(xq100)
    w100 = _lo32(wq100)
    x101 = _hi32(xq100)
    w101 = _hi32(wq100)
    x102 = _lo32(xq101)
    w102 = _lo32(wq101)
    x103 = _hi32(xq101)
    w103 = _hi32(wq101)
    x110 = _lo32(xq110)
    w110 = _lo32(wq110)
    x111 = _hi32(xq110)
    w111 = _hi32(wq110)
    x112 = _lo32(xq111)
    w112 = _lo32(wq111)
    x113 = _hi32(xq111)
    w113 = _hi32(wq111)
    x120 = _lo32(xq120)
    w120 = _lo32(wq120)
    x121 = _hi32(xq120)
    w121 = _hi32(wq120)
    x122 = _lo32(xq121)
    w122 = _lo32(wq121)
    x123 = _hi32(xq121)
    w123 = _hi32(wq121)
    x200 = _lo32(xq200)
    w200 = _lo32(wq200)
    x201 = _hi32(xq200)
    w201 = _hi32(wq200)
    x202 = _lo32(xq201)
    w202 = _lo32(wq201)
    x203 = _hi32(xq201)
    w203 = _hi32(wq201)
    x210 = _lo32(xq210)
    w210 = _lo32(wq210)
    x211 = _hi32(xq210)
    w211 = _hi32(wq210)
    x212 = _lo32(xq211)
    w212 = _lo32(wq211)
    x213 = _hi32(xq211)
    w213 = _hi32(wq211)
    x220 = _lo32(xq220)
    w220 = _lo32(wq220)
    x221 = _hi32(xq220)
    w221 = _hi32(wq220)
    x222 = _lo32(xq221)
    w222 = _lo32(wq221)
    x223 = _hi32(xq221)
    w223 = _hi32(wq221)
    x300 = _lo32(xq300)
    w300 = _lo32(wq300)
    x301 = _hi32(xq300)
    w301 = _hi32(wq300)
    x302 = _lo32(xq301)
    w302 = _lo32(wq301)
    x303 = _hi32(xq301)
    w303 = _hi32(wq301)
    s0 = _lo(x000) * _lo(x000)
    s0 = s0 + _hi(x000) * _hi(x000)
    s0 = s0 + _lo(x001) * _lo(x001)
    s0 = s0 + _hi(x001) * _hi(x001)
    s0 = s0 + _lo(x002) * _lo(x002)
    s0 = s0 + _hi(x002) * _hi(x002)
    s0 = s0 + _lo(x003) * _lo(x003)
    s0 = s0 + _hi(x003) * _hi(x003)
    s0 = s0 + _lo(x010) * _lo(x010)
    s0 = s0 + _hi(x010) * _hi(x010)
    s0 = s0 + _lo(x011) * _lo(x011)
    s0 = s0 + _hi(x011) * _hi(x011)
    s0 = s0 + _lo(x012) * _lo(x012)
    s0 = s0 + _hi(x012) * _hi(x012)
    s0 = s0 + _lo(x013) * _lo(x013)
    s0 = s0 + _hi(x013) * _hi(x013)
    s0 = s0 + _lo(x020) * _lo(x020)
    s0 = s0 + _hi(x020) * _hi(x020)
    s0 = s0 + _lo(x021) * _lo(x021)
    s0 = s0 + _hi(x021) * _hi(x021)
    s0 = s0 + _lo(x022) * _lo(x022)
    s0 = s0 + _hi(x022) * _hi(x022)
    s0 = s0 + _lo(x023) * _lo(x023)
    s0 = s0 + _hi(x023) * _hi(x023)
    s0 = _bcast63(_wave_sum(s0))
    s1 = _lo(x100) * _lo(x100)
    s1 = s1 + _hi(x100) * _hi(x100)
    s1 = s1 + _lo(x101) * _lo(x101)
    s1 = s1 + _hi(x101) * _hi(x101)
    s1 = s1 + _lo(x102) * _lo(x102)
    s1 = s1 + _hi(x102) * _hi(x102)
    s1 = s1 + _lo(x103) * _lo(x103)
    s1 = s1 + _hi(x103) * _hi(x103)
    s1 = s1 + _lo(x110) * _lo(x110)
    s1 = s1 + _hi(x110) * _hi(x110)
    s1 = s1 + _lo(x111) * _lo(x111)
    s1 = s1 + _hi(x111) * _hi(x111)
    s1 = s1 + _lo(x112) * _lo(x112)
    s1 = s1 + _hi(x112) * _hi(x112)
    s1 = s1 + _lo(x113) * _lo(x113)
    s1 = s1 + _hi(x113) * _hi(x113)
    s1 = s1 + _lo(x120) * _lo(x120)
    s1 = s1 + _hi(x120) * _hi(x120)
    s1 = s1 + _lo(x121) * _lo(x121)
    s1 = s1 + _hi(x121) * _hi(x121)
    s1 = s1 + _lo(x122) * _lo(x122)
    s1 = s1 + _hi(x122) * _hi(x122)
    s1 = s1 + _lo(x123) * _lo(x123)
    s1 = s1 + _hi(x123) * _hi(x123)
    s1 = _bcast63(_wave_sum(s1))
    s2 = _lo(x200) * _lo(x200)
    s2 = s2 + _hi(x200) * _hi(x200)
    s2 = s2 + _lo(x201) * _lo(x201)
    s2 = s2 + _hi(x201) * _hi(x201)
    s2 = s2 + _lo(x202) * _lo(x202)
    s2 = s2 + _hi(x202) * _hi(x202)
    s2 = s2 + _lo(x203) * _lo(x203)
    s2 = s2 + _hi(x203) * _hi(x203)
    s2 = s2 + _lo(x210) * _lo(x210)
    s2 = s2 + _hi(x210) * _hi(x210)
    s2 = s2 + _lo(x211) * _lo(x211)
    s2 = s2 + _hi(x211) * _hi(x211)
    s2 = s2 + _lo(x212) * _lo(x212)
    s2 = s2 + _hi(x212) * _hi(x212)
    s2 = s2 + _lo(x213) * _lo(x213)
    s2 = s2 + _hi(x213) * _hi(x213)
    s2 = s2 + _lo(x220) * _lo(x220)
    s2 = s2 + _hi(x220) * _hi(x220)
    s2 = s2 + _lo(x221) * _lo(x221)
    s2 = s2 + _hi(x221) * _hi(x221)
    s2 = s2 + _lo(x222) * _lo(x222)
    s2 = s2 + _hi(x222) * _hi(x222)
    s2 = s2 + _lo(x223) * _lo(x223)
    s2 = s2 + _hi(x223) * _hi(x223)
    s2 = _bcast63(_wave_sum(s2))
    s3 = _lo(x300) * _lo(x300)
    s3 = s3 + _hi(x300) * _hi(x300)
    s3 = s3 + _lo(x301) * _lo(x301)
    s3 = s3 + _hi(x301) * _hi(x301)
    s3 = s3 + _lo(x302) * _lo(x302)
    s3 = s3 + _hi(x302) * _hi(x302)
    s3 = s3 + _lo(x303) * _lo(x303)
    s3 = s3 + _hi(x303) * _hi(x303)
    s3 = _bcast63(_wave_sum(s3))
    tot = (s0 + s1) + (s2 + s3)
    mean = tot * _vop(tl.zeros_like(tot) + H, "v_rcp_iflag_f32")
    eps = tl.full([64], NORM_EPS, tl.float64)
    rstd = _vop((mean.to(tl.float64) + eps).to(tl.float32), "v_rsq_f32")
    ol000 = (_lo(x000) * rstd) * _lo(w000)
    oh000 = (_hi(x000) * rstd) * _hi(w000)
    ol001 = (_lo(x001) * rstd) * _lo(w001)
    oh001 = (_hi(x001) * rstd) * _hi(w001)
    ol002 = (_lo(x002) * rstd) * _lo(w002)
    oh002 = (_hi(x002) * rstd) * _hi(w002)
    ol003 = (_lo(x003) * rstd) * _lo(w003)
    oh003 = (_hi(x003) * rstd) * _hi(w003)
    ol010 = (_lo(x010) * rstd) * _lo(w010)
    oh010 = (_hi(x010) * rstd) * _hi(w010)
    ol011 = (_lo(x011) * rstd) * _lo(w011)
    oh011 = (_hi(x011) * rstd) * _hi(w011)
    ol012 = (_lo(x012) * rstd) * _lo(w012)
    oh012 = (_hi(x012) * rstd) * _hi(w012)
    ol013 = (_lo(x013) * rstd) * _lo(w013)
    oh013 = (_hi(x013) * rstd) * _hi(w013)
    ol020 = (_lo(x020) * rstd) * _lo(w020)
    oh020 = (_hi(x020) * rstd) * _hi(w020)
    ol021 = (_lo(x021) * rstd) * _lo(w021)
    oh021 = (_hi(x021) * rstd) * _hi(w021)
    ol022 = (_lo(x022) * rstd) * _lo(w022)
    oh022 = (_hi(x022) * rstd) * _hi(w022)
    ol023 = (_lo(x023) * rstd) * _lo(w023)
    oh023 = (_hi(x023) * rstd) * _hi(w023)
    ol100 = (_lo(x100) * rstd) * _lo(w100)
    oh100 = (_hi(x100) * rstd) * _hi(w100)
    ol101 = (_lo(x101) * rstd) * _lo(w101)
    oh101 = (_hi(x101) * rstd) * _hi(w101)
    ol102 = (_lo(x102) * rstd) * _lo(w102)
    oh102 = (_hi(x102) * rstd) * _hi(w102)
    ol103 = (_lo(x103) * rstd) * _lo(w103)
    oh103 = (_hi(x103) * rstd) * _hi(w103)
    ol110 = (_lo(x110) * rstd) * _lo(w110)
    oh110 = (_hi(x110) * rstd) * _hi(w110)
    ol111 = (_lo(x111) * rstd) * _lo(w111)
    oh111 = (_hi(x111) * rstd) * _hi(w111)
    ol112 = (_lo(x112) * rstd) * _lo(w112)
    oh112 = (_hi(x112) * rstd) * _hi(w112)
    ol113 = (_lo(x113) * rstd) * _lo(w113)
    oh113 = (_hi(x113) * rstd) * _hi(w113)
    ol120 = (_lo(x120) * rstd) * _lo(w120)
    oh120 = (_hi(x120) * rstd) * _hi(w120)
    ol121 = (_lo(x121) * rstd) * _lo(w121)
    oh121 = (_hi(x121) * rstd) * _hi(w121)
    ol122 = (_lo(x122) * rstd) * _lo(w122)
    oh122 = (_hi(x122) * rstd) * _hi(w122)
    ol123 = (_lo(x123) * rstd) * _lo(w123)
    oh123 = (_hi(x123) * rstd) * _hi(w123)
    ol200 = (_lo(x200) * rstd) * _lo(w200)
    oh200 = (_hi(x200) * rstd) * _hi(w200)
    ol201 = (_lo(x201) * rstd) * _lo(w201)
    oh201 = (_hi(x201) * rstd) * _hi(w201)
    ol202 = (_lo(x202) * rstd) * _lo(w202)
    oh202 = (_hi(x202) * rstd) * _hi(w202)
    ol203 = (_lo(x203) * rstd) * _lo(w203)
    oh203 = (_hi(x203) * rstd) * _hi(w203)
    ol210 = (_lo(x210) * rstd) * _lo(w210)
    oh210 = (_hi(x210) * rstd) * _hi(w210)
    ol211 = (_lo(x211) * rstd) * _lo(w211)
    oh211 = (_hi(x211) * rstd) * _hi(w211)
    ol212 = (_lo(x212) * rstd) * _lo(w212)
    oh212 = (_hi(x212) * rstd) * _hi(w212)
    ol213 = (_lo(x213) * rstd) * _lo(w213)
    oh213 = (_hi(x213) * rstd) * _hi(w213)
    ol220 = (_lo(x220) * rstd) * _lo(w220)
    oh220 = (_hi(x220) * rstd) * _hi(w220)
    ol221 = (_lo(x221) * rstd) * _lo(w221)
    oh221 = (_hi(x221) * rstd) * _hi(w221)
    ol222 = (_lo(x222) * rstd) * _lo(w222)
    oh222 = (_hi(x222) * rstd) * _hi(w222)
    ol223 = (_lo(x223) * rstd) * _lo(w223)
    oh223 = (_hi(x223) * rstd) * _hi(w223)
    ol300 = (_lo(x300) * rstd) * _lo(w300)
    oh300 = (_hi(x300) * rstd) * _hi(w300)
    ol301 = (_lo(x301) * rstd) * _lo(w301)
    oh301 = (_hi(x301) * rstd) * _hi(w301)
    ol302 = (_lo(x302) * rstd) * _lo(w302)
    oh302 = (_hi(x302) * rstd) * _hi(w302)
    ol303 = (_lo(x303) * rstd) * _lo(w303)
    oh303 = (_hi(x303) * rstd) * _hi(w303)
    if TOKEN_QUANT:
        mx = tl.full([64], 1e-10, tl.float32)
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol000), tl.abs(oh000)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol001), tl.abs(oh001)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol002), tl.abs(oh002)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol003), tl.abs(oh003)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol010), tl.abs(oh010)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol011), tl.abs(oh011)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol012), tl.abs(oh012)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol013), tl.abs(oh013)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol020), tl.abs(oh020)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol021), tl.abs(oh021)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol022), tl.abs(oh022)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol023), tl.abs(oh023)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol100), tl.abs(oh100)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol101), tl.abs(oh101)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol102), tl.abs(oh102)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol103), tl.abs(oh103)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol110), tl.abs(oh110)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol111), tl.abs(oh111)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol112), tl.abs(oh112)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol113), tl.abs(oh113)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol120), tl.abs(oh120)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol121), tl.abs(oh121)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol122), tl.abs(oh122)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol123), tl.abs(oh123)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol200), tl.abs(oh200)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol201), tl.abs(oh201)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol202), tl.abs(oh202)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol203), tl.abs(oh203)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol210), tl.abs(oh210)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol211), tl.abs(oh211)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol212), tl.abs(oh212)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol213), tl.abs(oh213)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol220), tl.abs(oh220)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol221), tl.abs(oh221)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol222), tl.abs(oh222)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol223), tl.abs(oh223)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol300), tl.abs(oh300)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol301), tl.abs(oh301)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol302), tl.abs(oh302)))
        mx = tl.maximum(mx, tl.maximum(tl.abs(ol303), tl.abs(oh303)))
        qs = tl.max(mx, 0) * inv_fp8_max
        tl.store(qscale_ptr + t, qs)
        inv = _vop(tl.zeros_like(mx) + qs, "v_rcp_f32")
        qb = norm_ptr.to(tl.pointer_type(tl.int64)) + t * (H // 8) + lane
        tl.store(qb + 0, (_q8b(ol000 * inv) << 0) | (_q8b(oh000 * inv) << 8) | (_q8b(ol001 * inv) << 16) | (_q8b(oh001 * inv) << 24) | (_q8b(ol002 * inv) << 32) | (_q8b(oh002 * inv) << 40) | (_q8b(ol003 * inv) << 48) | (_q8b(oh003 * inv) << 56))
        tl.store(qb + 64, (_q8b(ol010 * inv) << 0) | (_q8b(oh010 * inv) << 8) | (_q8b(ol011 * inv) << 16) | (_q8b(oh011 * inv) << 24) | (_q8b(ol012 * inv) << 32) | (_q8b(oh012 * inv) << 40) | (_q8b(ol013 * inv) << 48) | (_q8b(oh013 * inv) << 56))
        tl.store(qb + 128, (_q8b(ol020 * inv) << 0) | (_q8b(oh020 * inv) << 8) | (_q8b(ol021 * inv) << 16) | (_q8b(oh021 * inv) << 24) | (_q8b(ol022 * inv) << 32) | (_q8b(oh022 * inv) << 40) | (_q8b(ol023 * inv) << 48) | (_q8b(oh023 * inv) << 56))
        tl.store(qb + 192, (_q8b(ol100 * inv) << 0) | (_q8b(oh100 * inv) << 8) | (_q8b(ol101 * inv) << 16) | (_q8b(oh101 * inv) << 24) | (_q8b(ol102 * inv) << 32) | (_q8b(oh102 * inv) << 40) | (_q8b(ol103 * inv) << 48) | (_q8b(oh103 * inv) << 56))
        tl.store(qb + 256, (_q8b(ol110 * inv) << 0) | (_q8b(oh110 * inv) << 8) | (_q8b(ol111 * inv) << 16) | (_q8b(oh111 * inv) << 24) | (_q8b(ol112 * inv) << 32) | (_q8b(oh112 * inv) << 40) | (_q8b(ol113 * inv) << 48) | (_q8b(oh113 * inv) << 56))
        tl.store(qb + 320, (_q8b(ol120 * inv) << 0) | (_q8b(oh120 * inv) << 8) | (_q8b(ol121 * inv) << 16) | (_q8b(oh121 * inv) << 24) | (_q8b(ol122 * inv) << 32) | (_q8b(oh122 * inv) << 40) | (_q8b(ol123 * inv) << 48) | (_q8b(oh123 * inv) << 56))
        tl.store(qb + 384, (_q8b(ol200 * inv) << 0) | (_q8b(oh200 * inv) << 8) | (_q8b(ol201 * inv) << 16) | (_q8b(oh201 * inv) << 24) | (_q8b(ol202 * inv) << 32) | (_q8b(oh202 * inv) << 40) | (_q8b(ol203 * inv) << 48) | (_q8b(oh203 * inv) << 56))
        tl.store(qb + 448, (_q8b(ol210 * inv) << 0) | (_q8b(oh210 * inv) << 8) | (_q8b(ol211 * inv) << 16) | (_q8b(oh211 * inv) << 24) | (_q8b(ol212 * inv) << 32) | (_q8b(oh212 * inv) << 40) | (_q8b(ol213 * inv) << 48) | (_q8b(oh213 * inv) << 56))
        tl.store(qb + 512, (_q8b(ol220 * inv) << 0) | (_q8b(oh220 * inv) << 8) | (_q8b(ol221 * inv) << 16) | (_q8b(oh221 * inv) << 24) | (_q8b(ol222 * inv) << 32) | (_q8b(oh222 * inv) << 40) | (_q8b(ol223 * inv) << 48) | (_q8b(oh223 * inv) << 56))
        tl.store(qb + 576, (_q8b(ol300 * inv) << 0) | (_q8b(oh300 * inv) << 8) | (_q8b(ol301 * inv) << 16) | (_q8b(oh301 * inv) << 24) | (_q8b(ol302 * inv) << 32) | (_q8b(oh302 * inv) << 40) | (_q8b(ol303 * inv) << 48) | (_q8b(oh303 * inv) << 56))
    else:
        oq = norm32_ptr.to(tl.pointer_type(tl.int64)) + t * (H // 4) + lane * 2
        tl.store(oq + 0, (_rne_bits(ol000) | (_rne_bits(oh000) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol001) | (_rne_bits(oh001) << 16)).to(tl.int64) << 32))
        tl.store(oq + 1, (_rne_bits(ol002) | (_rne_bits(oh002) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol003) | (_rne_bits(oh003) << 16)).to(tl.int64) << 32))
        tl.store(oq + 128, (_rne_bits(ol010) | (_rne_bits(oh010) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol011) | (_rne_bits(oh011) << 16)).to(tl.int64) << 32))
        tl.store(oq + 129, (_rne_bits(ol012) | (_rne_bits(oh012) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol013) | (_rne_bits(oh013) << 16)).to(tl.int64) << 32))
        tl.store(oq + 256, (_rne_bits(ol020) | (_rne_bits(oh020) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol021) | (_rne_bits(oh021) << 16)).to(tl.int64) << 32))
        tl.store(oq + 257, (_rne_bits(ol022) | (_rne_bits(oh022) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol023) | (_rne_bits(oh023) << 16)).to(tl.int64) << 32))
        tl.store(oq + 384, (_rne_bits(ol100) | (_rne_bits(oh100) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol101) | (_rne_bits(oh101) << 16)).to(tl.int64) << 32))
        tl.store(oq + 385, (_rne_bits(ol102) | (_rne_bits(oh102) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol103) | (_rne_bits(oh103) << 16)).to(tl.int64) << 32))
        tl.store(oq + 512, (_rne_bits(ol110) | (_rne_bits(oh110) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol111) | (_rne_bits(oh111) << 16)).to(tl.int64) << 32))
        tl.store(oq + 513, (_rne_bits(ol112) | (_rne_bits(oh112) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol113) | (_rne_bits(oh113) << 16)).to(tl.int64) << 32))
        tl.store(oq + 640, (_rne_bits(ol120) | (_rne_bits(oh120) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol121) | (_rne_bits(oh121) << 16)).to(tl.int64) << 32))
        tl.store(oq + 641, (_rne_bits(ol122) | (_rne_bits(oh122) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol123) | (_rne_bits(oh123) << 16)).to(tl.int64) << 32))
        tl.store(oq + 768, (_rne_bits(ol200) | (_rne_bits(oh200) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol201) | (_rne_bits(oh201) << 16)).to(tl.int64) << 32))
        tl.store(oq + 769, (_rne_bits(ol202) | (_rne_bits(oh202) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol203) | (_rne_bits(oh203) << 16)).to(tl.int64) << 32))
        tl.store(oq + 896, (_rne_bits(ol210) | (_rne_bits(oh210) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol211) | (_rne_bits(oh211) << 16)).to(tl.int64) << 32))
        tl.store(oq + 897, (_rne_bits(ol212) | (_rne_bits(oh212) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol213) | (_rne_bits(oh213) << 16)).to(tl.int64) << 32))
        tl.store(oq + 1024, (_rne_bits(ol220) | (_rne_bits(oh220) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol221) | (_rne_bits(oh221) << 16)).to(tl.int64) << 32))
        tl.store(oq + 1025, (_rne_bits(ol222) | (_rne_bits(oh222) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol223) | (_rne_bits(oh223) << 16)).to(tl.int64) << 32))
        tl.store(oq + 1152, (_rne_bits(ol300) | (_rne_bits(oh300) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol301) | (_rne_bits(oh301) << 16)).to(tl.int64) << 32))
        tl.store(oq + 1153, (_rne_bits(ol302) | (_rne_bits(oh302) << 16)).to(tl.int64) & 4294967295 | ((_rne_bits(ol303) | (_rne_bits(oh303) << 16)).to(tl.int64) << 32))
    # --- END GENERATED norm
    # fmt: on


@triton.jit
def _gates(
    t,
    lane,
    part_ptr,
    part_ts,
    part_ss,
    scale_ptr,
    base_ptr,
    post_out_ptr,
    comb_out_ptr,
    pre_out_ptr,
    inv_k,
    rms_eps,
    pre_eps,
    sk_eps,
    post_mult,
    NS: tl.constexpr,
    SK_ITERS: tl.constexpr,
):
    """mhc_seam_gates_b40's arithmetic for row t: lanes 0..31 as its 32
    lanes (32..63 mirror them). part[s, t] is at
    part_ptr + t * part_ts + s * part_ss."""
    l32 = lane % 32
    # lane -> partial slot, as the gates kernel: lanes 0..15 comb (8 + lane),
    # 16..23 pre / post (lane - 16), 24 the square sum
    slot = tl.where(l32 < 16, l32 + 8, tl.where(l32 < 24, l32 - 16, l32))
    prow = part_ptr + t * part_ts + slot
    acc = tl.zeros_like(lane.to(tl.float32))
    for s in tl.static_range(NS):
        acc = tl.load(prow + s * part_ss) + acc
    if NS < 40:
        # the gates kernel adds a batch of 40, zeros past the partials
        acc = 0.0 + acc
    sq = tl.zeros([64], dtype=tl.float32) + tl.sum(tl.where(lane == 24, acc, 0.0), 0)
    rstd = _vop(inv_k * sq + rms_eps, "v_rsq_f32")
    sc = tl.where(
        l32 < 16,
        tl.load(scale_ptr + 2),
        tl.where(l32 < 20, tl.load(scale_ptr), tl.load(scale_ptr + 1)),
    )
    bs = tl.load(base_ptr + slot, mask=slot < 24, other=0.0)
    a = tl.fma(acc * rstd, sc, bs)
    sg = _vop(1.0 + _vop(a * (-_LOG2E), "v_exp_f32"), "v_rcp_f32")
    first = lane < 32
    tl.store(
        pre_out_ptr + t * 4 + (l32 - 16),
        sg + pre_eps,
        mask=(l32 >= 16) & (l32 < 20) & first,
    )
    tl.store(
        post_out_ptr + t * 4 + (l32 - 20),
        post_mult * sg,
        mask=(l32 >= 20) & (l32 < 24) & first,
    )
    # Sinkhorn on lanes 0..15: quad i = row i of comb, lane j within it
    mx = _dpp_max(_dpp_max(a, "quad_perm:[1,0,3,2]"), "quad_perm:[2,3,0,1]")
    ex = _vop((a - mx) * _LOG2E, "v_exp_f32")
    rs = _dpp_add(_dpp_add(ex, "quad_perm:[1,0,3,2]"), "quad_perm:[2,3,0,1]")
    cm = ex * _vop(rs, "v_rcp_f32") + sk_eps
    cs = _dpp_add(_dpp_add(cm, "row_ror:8"), "row_ror:4") + sk_eps
    cm = cm * _vop(cs, "v_rcp_f32")
    for _ in range(SK_ITERS - 1):
        rs = _dpp_add(_dpp_add(cm, "quad_perm:[1,0,3,2]"), "quad_perm:[2,3,0,1]")
        cm = cm * _vop(rs + sk_eps, "v_rcp_f32")
        cs = _dpp_add(_dpp_add(cm, "row_ror:8"), "row_ror:4") + sk_eps
        cm = cm * _vop(cs, "v_rcp_f32")
    tl.store(comb_out_ptr + t * 16 + lane, cm, mask=lane < 16)


@triton.jit
def _gates_norm_kernel(
    part_ptr,  # (S, T, 32) fp32 partials of aiter's ASM seam kernel
    part_ts,
    part_ss,
    scale_ptr,  # (3,) fp32
    base_ptr,  # (24,) fp32
    w32_ptr,  # (H/2,) int32 view of the norm weight
    x132_ptr,  # (T, H/2) int32 view of the ASM seam kernel's BF16 collapse
    norm_ptr,  # (T, H) FP8                               [TOKEN_QUANT]
    norm32_ptr,  # (T, H/2) int32 view of the BF16 norm   [not TOKEN_QUANT]
    qscale_ptr,  # (T,) fp32                              [TOKEN_QUANT]
    post_out_ptr,  # (T, 4) fp32
    comb_out_ptr,  # (T, 4, 4) fp32
    pre_out_ptr,  # (T, 4) fp32
    T,
    inv_k,
    rms_eps,
    pre_eps,
    sk_eps,
    post_mult,
    inv_fp8_max,
    H: tl.constexpr,
    NS: tl.constexpr,
    SK_ITERS: tl.constexpr,
    TOKEN_QUANT: tl.constexpr,
    NORM_EPS: tl.constexpr,
):
    """Waves 0..T-1: the gates of row pid; waves T..2T-1: the RMSNorm of
    row pid - T."""
    pid = tl.program_id(0)
    lane = tl.arange(0, 64)
    if pid < T:
        _gates(
            pid.to(tl.int64),
            lane,
            part_ptr,
            part_ts,
            part_ss,
            scale_ptr,
            base_ptr,
            post_out_ptr,
            comb_out_ptr,
            pre_out_ptr,
            inv_k,
            rms_eps,
            pre_eps,
            sk_eps,
            post_mult,
            NS=NS,
            SK_ITERS=SK_ITERS,
        )
    else:
        _norm_exact(
            (pid - T).to(tl.int64),
            lane,
            x132_ptr,
            w32_ptr,
            norm_ptr,
            norm32_ptr,
            qscale_ptr,
            inv_fp8_max,
            H=H,
            NORM_EPS=NORM_EPS,
            TOKEN_QUANT=TOKEN_QUANT,
        )


# ------------------------------------------------------------------ host


@functools.cache
def _f32(x):
    """x rounded to FP32, as a Python float (an FP32 kernel argument)."""
    return float(torch.tensor(x, dtype=torch.float32))


def finish_gates_norm(
    part,
    x1,
    hc_scale,
    hc_base,
    norm_weight,
    norm,
    qscale,
    post_out,
    comb_out,
    next_pre,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    norm_eps,
):
    t, h = x1.shape
    per_token = qscale is not None
    norm32 = (x1 if per_token else norm).view(torch.int32)
    inv_fp8_max = _f32(1 / torch.finfo(norm.dtype).max) if per_token else 1.0
    _gates_norm_kernel[(2 * t,)](
        part,
        32,
        t * 32,
        hc_scale,
        hc_base,
        norm_weight.view(torch.int32),
        x1.view(torch.int32),
        norm,
        norm32,
        qscale if per_token else post_out,
        post_out,
        comb_out,
        next_pre,
        t,
        _f32(1.0 / (4 * h)),
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        inv_fp8_max,
        H=h,
        NS=part.shape[0],
        SK_ITERS=int(sinkhorn_repeat),
        TOKEN_QUANT=per_token,
        NORM_EPS=float(norm_eps),
        num_warps=1,
        enable_fp_fusion=False,
    )
