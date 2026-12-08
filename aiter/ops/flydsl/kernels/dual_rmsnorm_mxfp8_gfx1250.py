# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Dual RMSNorm for gfx1250: Q to MXFP8 (E4M3 + E8M0 per 32), KV to BF16.

The FlyDSL twin of the Triton ``_fused_dual_rmsnorm_mxfp8_quant_kernel``
(``aiter/ops/triton/_triton_kernels/quant/fused_mxfp8_quant.py``); the API is
``aiter/ops/flydsl/dual_rmsnorm_mxfp8.py``.

Triton runs a row on 128 threads (4 warps of 32), thread ``t`` holding the
``per_thread = next_pow2(dim) / 128`` contiguous elements from ``t *
per_thread``. Here a row runs on ``waves_per_row`` (1, 2 or 4) waves, wave
``a``'s lane ``l`` playing Triton threads ``l + 32 j`` for the warps ``j = a,
a + waves_per_row, ...``, and the row's squares are added in Triton's order:
within a thread a pairwise tree over element pairs, then the pair's two
halves; across a warp a butterfly over 8, 4, 2, 1 then 16 lanes; across the
warps ``(w0 + w2) + (w1 + w3)`` (in a wave, or through LDS when the warps are
on different waves). With every other step Triton's (``rsqrt(ss / dim +
eps)``, ``y = x * r * w`` left to right, the group amax floored at
``amax_floor``, rounded up to a power of two by ``(bits + 2^21) & ~(2^23 -
1)``, E8M0 ``= clamp(exponent - 8)``, ``y * 2^-scale`` to E4M3 nearest-even),
the outputs are Triton's bit for bit.

One wave a row has no LDS and no barrier and wins on many rows; more waves a
row cut a lone row's latency. A 32-wide MXFP8 group is ``32 / per_thread``
adjacent lanes; its amax is a shuffle reduction. Tails past ``q_dim`` /
``kv_dim`` and rows past ``rows`` fall outside their buffer resources, so
their loads read 0 (an exact zero in every sum) and their stores drop.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.arith import maxnumf
from flydsl.expr.typing import Int32, Int64, T

# Raw buffer-resource loads / stores (as rmsnorm_gfx1250): 64-bit per-row bases
# with per-row bounds, which drop tails and dead rows without branches.
from .mega_moe_tp.common import bld, bst, lds_ld, lds_st, rsrc

_WAVE = 32
_TRITON_WARPS = 4  # the Triton launch's default num_warps
_GROUP = 32  # MXFP8 group
_MAX_VEC = 8  # BF16 values per 16 B access
_LOG2_FP8_MAX = 8  # floor(log2(448))


def triton_per_thread(dim: int) -> int:
    """Elements per Triton thread for a ``dim``-wide row (BLOCK = next pow2)."""
    return (1 << (dim - 1).bit_length()) // (_WAVE * _TRITON_WARPS)


def dims_supported(q_dim: int, kv_dim: int) -> bool:
    """Widths whose Triton layout the kernel reproduces: per_thread 4..16 for
    Q (width 257..2048, a multiple of 32) and 4..8 for KV (width 257..1024),
    the width a multiple of ``min(per_thread, 8)``. Triton lays wider rows out
    otherwise (measured: Q 4096 and KV 2048 are not bit-exact)."""
    for dim, max_pt in ((q_dim, 16), (kv_dim, 8)):
        pt = triton_per_thread(dim) if dim > 0 else 0
        if not 4 <= pt <= max_pt or dim % min(pt, _MAX_VEC):
            return False
    return q_dim % _GROUP == 0


# Triton's tl.max / tl.maximum on floats are maxnum (a NaN operand yields the
# other one); fx.max propagates NaN.
def _fmax(a, b):
    return fx.Float32(maxnumf(a, b))


# FlyDSL has no typed f32 -> E4M3 vector conversion; v_cvt_pk_fp8_f32 is the
# nearest-even encode Triton's ``.to(float8e4nv)`` lowers to on gfx1250.
def _fp8x4(v):
    lo = rocdl.cvt_pk_fp8_f32(
        res=T.i32, src_a=v[0], src_b=v[1], old=fx.Int32(0), word_sel=False
    )
    return fx.Int32(
        rocdl.cvt_pk_fp8_f32(res=T.i32, src_a=v[2], src_b=v[3], old=lo, word_sel=True)
    )


def _thread_sum(xs):
    """A Triton thread's sum of its squares: a pairwise tree over the pairs
    ``(x0^2, x1^2), (x2^2, x3^2), ...`` (one packed add a level), then the
    pair's two halves."""
    pairs = [(xs[i] * xs[i], xs[i + 1] * xs[i + 1]) for i in range(0, len(xs), 2)]
    while len(pairs) > 1:
        pairs = [(a[0] + b[0], a[1] + b[1]) for a, b in zip(pairs[0::2], pairs[1::2])]
    return pairs[0][0] + pairs[0][1]


def _warp_sum(p):
    """A Triton warp's sum of its 32 partials: row_shr 8, 4, 2, 1 in each
    16-lane row, then across the two rows; a butterfly in the same order."""
    for offset in (8, 4, 2, 1, 16):
        p = p + p.shuffle_xor(offset, _WAVE)
    return p


def _add(a, b):
    """``a + b`` with ``None`` an exact zero (a sum of squares is never -0)."""
    if a is None:
        return b
    if b is None:
        return a
    return a + b


def _warps_sum(p):
    """Triton's cross-warp order over the warp sums ``p`` (``None``: zero):
    ``(p0 + p2) + (p1 + p3)``, or ``p0 + p1`` for a pair already combined."""
    if len(p) == 4:
        return _add(_add(p[0], p[2]), _add(p[1], p[3]))
    if len(p) == 2:
        return _add(p[0], p[1])
    return p[0]


def _first(lane, j, pt):
    """First element of Triton thread ``lane + 32 j``."""
    return (lane + j * _WAVE) * fx.Int32(pt)


def _load_thread(rs, lane, j, pt):
    """Triton thread ``lane + 32 j``'s ``pt`` BF16 values as f32."""
    vec = min(pt, _MAX_VEC)
    out = []
    for c in range(pt // vec):
        byte = (_first(lane, j, pt) + fx.Int32(c * vec)) * fx.Int32(2)
        raw = bld(rs, byte, 0, T.vec(vec // 2, T.i32))
        v = fx.Vector(raw).bitcast(fx.BFloat16).to(fx.Float32)
        out += [fx.Float32(v[i]) for i in range(vec)]
    return out


def _load_row(rs, w_rs, lane, warps, dim, pt):
    """``(x, weight)`` per Triton warp this wave plays; ``None`` for a
    compile-time warp past the row (it holds only zeros)."""
    out = []
    for j in warps:
        if isinstance(j, int) and j * _WAVE * pt >= dim:
            out.append(None)
        else:
            out.append((_load_thread(rs, lane, j, pt), _load_thread(w_rs, lane, j, pt)))
    return out


def _wave_sum(xw):
    """This wave's part of the row's sum of squares."""
    return _warps_sum([None if t is None else _warp_sum(_thread_sum(t[0])) for t in xw])


@functools.cache
def build_dual_rmsnorm_mxfp8_gfx1250(
    q_dim: int, kv_dim: int, waves_per_row: int = 1, rows_per_block: int = 2
):
    """Build the launcher for ``q_dim``-wide Q rows and ``kv_dim``-wide KV rows:
    ``waves_per_row`` (1, 2 or 4) waves a row, ``rows_per_block`` rows a block.
    The widths must pass :func:`dims_supported`."""
    if not dims_supported(q_dim, kv_dim):
        raise ValueError(f"unsupported widths q_dim={q_dim}, kv_dim={kv_dim}")
    if waves_per_row not in (1, 2, 4):
        raise ValueError(f"waves_per_row must be 1, 2 or 4, got {waves_per_row}")

    W = waves_per_row
    slots = _TRITON_WARPS // W  # Triton warps a wave plays
    q_pt, kv_pt = triton_per_thread(q_dim), triton_per_thread(kv_dim)
    q_groups = q_dim // _GROUP
    q_lanes_per_group = _GROUP // q_pt
    threads = rows_per_block * W * _WAVE
    lds_bytes = rows_per_block * W * 8  # two floats a wave

    @flyc.kernel(
        name=f"dual_rmsnorm_mxfp8_q{q_dim}_kv{kv_dim}_w{W}r{rows_per_block}_gfx1250",
        known_block_size=[threads, 1, 1],
    )
    def kernel(
        q_addr: Int64,
        kv_addr: Int64,
        q_weight_addr: Int64,
        kv_weight_addr: Int64,
        yq_addr: Int64,
        sq_addr: Int64,
        ykv_addr: Int64,
        rows: Int32,
        q_stride: Int32,  # row strides, in elements
        kv_stride: Int32,
        yq_stride: Int32,
        sq_stride: Int32,
        ykv_stride: Int32,
        eps_q: fx.Float32,
        eps_kv: fx.Float32,
        amax_floor: fx.Float32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % fx.Int32(_WAVE)
        wave = tid // fx.Int32(_WAVE)
        row_in_block = wave // fx.Int32(W)
        row = fx.Int32(gpu.block_id("x")) * fx.Int32(rows_per_block) + row_in_block
        live = row < rows
        row64 = fx.Int64(live.select(row, fx.Int32(0)))

        # A dead row (past ``rows``) gets empty resources.
        def row_rsrc(addr, stride, elem_bytes, nbytes):
            return rsrc(
                addr + row64 * fx.Int64(stride) * fx.Int64(elem_bytes),
                live.select(fx.Int32(nbytes), fx.Int32(0)),
            )

        q_rs = row_rsrc(q_addr, q_stride, 2, q_dim * 2)
        kv_rs = row_rsrc(kv_addr, kv_stride, 2, kv_dim * 2)
        yq_rs = row_rsrc(yq_addr, yq_stride, 1, q_dim)
        sq_rs = row_rsrc(sq_addr, sq_stride, 1, q_groups)
        ykv_rs = row_rsrc(ykv_addr, ykv_stride, 2, kv_dim * 2)
        q_w_rs = rsrc(q_weight_addr, q_dim * 2)
        kv_w_rs = rsrc(kv_weight_addr, kv_dim * 2)

        # The Triton warps this wave plays; compile-time with one wave a row.
        part = 0
        if const_expr(W > 1):
            part = wave % fx.Int32(W)
        warps = [part + s * W for s in range_constexpr(slots)]

        # Every load first: one row's reads in flight per lane.
        q_in = _load_row(q_rs, q_w_rs, lane, warps, q_dim, q_pt)
        kv_in = _load_row(kv_rs, kv_w_rs, lane, warps, kv_dim, kv_pt)

        q_ss = _wave_sum(q_in)
        kv_ss = _wave_sum(kv_in)
        if const_expr(W > 1):
            # The row's waves swap their parts through LDS.
            lds = fx.Int32(
                fx.ptrtoint(fx.SharedAllocator(static=False).allocate(lds_bytes)._ptr)
            )
            lds_st(lds, wave * fx.Int32(8), q_ss)
            lds_st(lds, wave * fx.Int32(8) + fx.Int32(4), kv_ss)
            gpu.barrier()
            base = row_in_block * fx.Int32(W * 8)
            q_ss = _warps_sum(
                [
                    fx.Float32(lds_ld(lds, base + fx.Int32(8 * a), T.f32))
                    for a in range_constexpr(W)
                ]
            )
            kv_ss = _warps_sum(
                [
                    fx.Float32(lds_ld(lds, base + fx.Int32(8 * a + 4), T.f32))
                    for a in range_constexpr(W)
                ]
            )

        # Divide like Triton (``ss / dim``), not multiply by a rounded 1 / dim.
        q_r = fmath.rsqrt(q_ss / fx.Float32(float(q_dim)) + eps_q)
        kv_r = fmath.rsqrt(kv_ss / fx.Float32(float(kv_dim)) + eps_kv)

        # KV: BF16 out.
        kv_vec = min(kv_pt, _MAX_VEC)
        for s in range_constexpr(slots):
            if const_expr(kv_in[s] is not None):
                x, w = kv_in[s]
                for c in range_constexpr(kv_pt // kv_vec):
                    y = [
                        (x[c * kv_vec + i] * kv_r) * w[c * kv_vec + i]
                        for i in range_constexpr(kv_vec)
                    ]
                    out = fx.Vector.from_elements(y, fx.Float32).to(fx.BFloat16)
                    byte = (_first(lane, warps[s], kv_pt) + fx.Int32(c * kv_vec)) * 2
                    bst(out.bitcast(fx.Int32), ykv_rs, byte, 0)

        # Q: MXFP8 out.
        lead = lane % fx.Int32(q_lanes_per_group) == fx.Int32(0)
        for s in range_constexpr(slots):
            if const_expr(q_in[s] is not None):
                x, w = q_in[s]
                first = _first(lane, warps[s], q_pt)
                y = [(x[i] * q_r) * w[i] for i in range_constexpr(q_pt)]
                amax = fx.absf(y[0])
                for i in range_constexpr(1, q_pt):
                    amax = _fmax(amax, fx.absf(y[i]))
                for k in range_constexpr(q_lanes_per_group.bit_length() - 1):
                    amax = _fmax(amax, amax.shuffle_xor(1 << k, _WAVE))
                # Floored only for a positive floor, as Triton's AMAX_FLOOR: a
                # NaN group's amax stays NaN (code 254), not the floor.
                amax = (amax_floor > fx.Float32(0.0)).select(
                    _fmax(amax, amax_floor), amax
                )
                # amax rounded to a power of two (up when its mantissa is
                # >= .75), whose exponent less log2(448)'s is the E8M0 code,
                # clamped to [0, 254] as Triton's log2(0) = -inf and log2(inf)
                # = +inf are.
                rounded = (amax.bitcast(fx.Int32) + fx.Int32(0x200000)) & fx.Int32(
                    -0x800000
                )
                exponent = (rounded >> fx.Int32(23)) & fx.Int32(0xFF)
                code = (exponent == fx.Int32(0xFF)).select(
                    fx.Int32(254),
                    fx.max(exponent - fx.Int32(_LOG2_FP8_MAX), fx.Int32(0)),
                )
                # 2^(127 - code), exact; code 254 (an inf / NaN group) gives 0.
                quant = ((fx.Int32(254) - code) << fx.Int32(23)).bitcast(fx.Float32)
                words = [
                    _fp8x4([y[i + e] * quant for e in range_constexpr(4)])
                    for i in range_constexpr(0, q_pt, 4)
                ]
                if const_expr(len(words) == 1):  # per_thread 4: 4 bytes
                    bst(words[0], yq_rs, first, 0)
                else:  # 8 or 16 bytes a store
                    for c in range_constexpr(0, len(words), 4):
                        part_words = words[c : c + 4]
                        bst(
                            fx.Vector.from_elements(part_words, fx.Int32),
                            yq_rs,
                            first + fx.Int32(4 * c),
                            0,
                        )
                # One lane of a group stores its code; the others aim past the
                # resource (``q_groups`` bytes) and their stores drop.
                group = first // fx.Int32(_GROUP)
                bst(code.to(fx.Int8), sq_rs, lead.select(group, fx.Int32(q_groups)), 0)

    @flyc.jit
    def launch(
        q_addr: Int64,
        kv_addr: Int64,
        q_weight_addr: Int64,
        kv_weight_addr: Int64,
        yq_addr: Int64,
        sq_addr: Int64,
        ykv_addr: Int64,
        rows: Int32,
        blocks: Int32,
        q_stride: Int32,
        kv_stride: Int32,
        yq_stride: Int32,
        sq_stride: Int32,
        ykv_stride: Int32,
        eps_q: fx.Float32,
        eps_kv: fx.Float32,
        amax_floor: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            q_addr,
            kv_addr,
            q_weight_addr,
            kv_weight_addr,
            yq_addr,
            sq_addr,
            ykv_addr,
            rows,
            q_stride,
            kv_stride,
            yq_stride,
            sq_stride,
            ykv_stride,
            eps_q,
            eps_kv,
            amax_floor,
        ).launch(
            grid=(fx.Int64(blocks), 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    # Preload the kernel arguments into SGPRs, as Triton does on gfx1250: a
    # lone row's latency otherwise starts with a scalar load of them.
    launch.compile_hints["llvm_options"] = {"amdgpu-kernarg-preload-count": 16}
    return launch
