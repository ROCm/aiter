# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL kernels of the KDA chunk forward (K = V = 128, chunk 64, no GVA).

Stage ports of ``chunk_delta_attn_fwd`` in
``aiter/ops/triton/_triton_kernels/kimi_delta_attn/chunk_fwd.py``; the
inter-chunk recurrence between ``intra`` and ``output`` is the GDN K5 kernel.

* ``intra``: the gate's chunk-local log2 cumsum, optionally through
  ``-exp(A_log) * softplus(g + dt_bias)`` or
  ``lower_bound * sigmoid(exp(A_log) * (g + dt_bias))``; optional q/k l2norm
  and beta sigmoid; then per chunk
  ``Aqk = tril(q k^T * decay) * scale``,
  ``Akk^-1 = (I + strict_tril(beta k k^T * decay))^-1``,
  ``w = Akk^-1 (beta k exp2(g))``, ``u = Akk^-1 (beta v)``,
  ``qg = q exp2(g)`` and ``kg = k exp2(g_last - g)``.
* ``output``: ``o = scale * qg h + Aqk v_new``.

Every program owns one 64-token chunk of one head with 256 threads; wave
``w`` owns the 16-row tile ``16w .. 16w + 15``. The ``Aqk`` / ``Akk`` tiles
(the diagonal ones only for the ``lower_bound`` gate, else exact fp32; in
training ``Akk`` and the diagonal tiles from bf16 hi + lo operands), ``w`` /
``u`` and both ``output`` GEMMs run on the 16x16x16 bf16 MFMA, the
``(I + Akk)^-1`` block rows on the fp32 16x16x4 one. Row-wise work gives
thread ``tid`` row ``tid // 4`` and 32 contiguous columns, so a row reduction
is two lane shuffles. ``intra`` stages ~135 KB of LDS, which needs gfx950.

Layouts are token-major ``[B, T, H, *]`` except ``h`` (the K5 snapshot,
``[B, NT, H, V, K]``) and ``v_new`` (head-major ``[B, H, T, V]``), which are
read as the K5 kernel writes them.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, gpu, range_constexpr

from .dpp_utils import update_dpp_i32

BT = 64
K = 128
V = 128
NUM_THREADS = 256
NE = K // 4  # row columns per thread
_LOG2E = 1.4426950408889634
_RCP_LN2 = 1.4426950408889634
_EXTENT = 1 << 30
_L2_EPS = 1e-6


def _num(dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return fx.BFloat16
    if dtype == torch.float32:
        return fx.Float32
    raise ValueError(f"KDA FlyDSL forward: unsupported dtype {dtype}")


def _flat(tensor, base):
    """1-D element view of ``tensor`` starting at element ``base``."""
    it = fx.get_iter(fx.rocdl.make_buffer_tensor(tensor, max_size=True))
    if base is not None:
        it = fx.add_offset(it, base)
    return fx.Tensor(fx.make_view(it, fx.make_layout((_EXTENT, 1), (1, 1))))


def _lds(arr, n):
    return arr.view(fx.make_layout((n, 1), (1, 1)))


def _g_atom(num):
    if num is fx.BFloat16:
        return fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
    return fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)


def _s_atom(num):
    return fx.make_copy_atom(fx.UniversalCopy(16 if num is fx.BFloat16 else 32), num)


def _rd(atom, view, i, num):
    frag = fx.make_rmem_tensor(1, num)
    fx.copy(atom, fx.slice(view, (i, None)), frag)
    val = frag.load()[0]
    return val if num is fx.Float32 else val.to(fx.Float32)


def _wr(atom, view, i, val, num):
    frag = fx.make_rmem_tensor(1, num)
    val = fx.Float32(val)
    if num is not fx.Float32:
        val = val.to(num)
    frag.store(fx.Vector.from_elements([val], dtype=num))
    fx.copy(atom, frag, fx.slice(view, (i, None)))


def ldg(view, i, num):
    return _rd(_g_atom(num), view, i, num)


def stg(view, i, val, num):
    _wr(_g_atom(num), view, i, val, num)


def lds_ld(view, i, num=fx.Float32):
    return _rd(_s_atom(num), view, i, num)


def lds_st(view, i, val, num=fx.Float32):
    _wr(_s_atom(num), view, i, val, num)


def _results(res, n):
    return [res] if n == 1 and not isinstance(res, (list, tuple)) else list(res)


def _zero():
    return fx.Float32(0.0)


def _sel(cond, a, b):
    return cond.select(a, b)


def _min(a, b):
    return (a < b).select(a, b)


def _exp2(x):
    return fx.exp2(x, fastmath="afn")


def _sigmoid(x):
    return fx.Float32(1.0) / (fx.Float32(1.0) + _exp2(-x * _LOG2E))


def _row_sum(x):
    """Sum over the 4 lanes that share a row."""
    x = x + x.shuffle_xor(fx.Int32(1), fx.Int32(64))
    return x + x.shuffle_xor(fx.Int32(2), fx.Int32(64))


def _seg_sum(x):
    """Sum over the 4 lanes ``l % 16`` apart by 16 (one row's column segments)."""
    x = x + x.shuffle_xor(fx.Int32(16), fx.Int32(64))
    return x + x.shuffle_xor(fx.Int32(32), fx.Int32(64))


_DPP_ROW_SHR = 0x110
_DPP_ROW_SHARE = 0x150


def _dpp_f32(x, ctrl):
    """``x`` moved by DPP ``ctrl`` within 16-lane rows; 0 where a lane has no source."""
    xi = fx.Float32(x).bitcast(fx.Int32)
    return fx.Int32(update_dpp_i32(fx.Int32(0), xi, ctrl)).bitcast(fx.Float32)


def _dpp_f32_bc(x, ctrl):
    """``_dpp_f32`` with ``bound_ctrl`` and a poison ``old``: the same values,
    without a zeroed destination register before every move."""
    xi = fx.Float32(x).bitcast(fx.Int32).ir_value()
    old = _llvm.mlir_poison(xi.type)
    moved = fx.rocdl.update_dpp(fx.Int32.ir_type, old, xi, ctrl, 0xF, 0xF, True)
    return fx.Int32(moved).bitcast(fx.Float32)


def _row_sum_dpp(x):
    """``_row_sum`` (the same adds) with DPP quad permutes instead of LDS swizzles."""
    x = x + _dpp_f32_bc(x, 0xB1)  # quad_perm [1, 0, 3, 2]: lane ^ 1
    return x + _dpp_f32_bc(x, 0x4E)  # quad_perm [2, 3, 0, 1]: lane ^ 2


def _vflat(tensor, base, n):
    """Element view of ``tensor`` from ``base`` addressed in groups of ``n``."""
    it = fx.add_offset(
        fx.get_iter(fx.rocdl.make_buffer_tensor(tensor, max_size=True)), base
    )
    return fx.Tensor(fx.make_view(it, fx.make_layout((_EXTENT // n, n), (n, 1))))


def _bits(num):
    return 16 if num is fx.BFloat16 else 32


def ldg_n(view_n, i, n, num):
    """``n`` contiguous elements at element ``i`` (a multiple of ``n``), as fp32."""
    frag = fx.make_rmem_tensor(n, num)
    fx.copy(
        fx.make_copy_atom(fx.rocdl.BufferCopy(n * _bits(num)), num),
        fx.slice(view_n, (i // n, None)),
        frag,
    )
    vec = fx.Vector(frag.load())
    return [vec[e] if num is fx.Float32 else vec[e].to(fx.Float32) for e in range(n)]


def stg_n(view_n, i, vals, num):
    frag = fx.make_rmem_tensor(len(vals), num)
    frag.store(
        fx.Vector.from_elements(
            [
                fx.Float32(x) if num is fx.Float32 else fx.Float32(x).to(num)
                for x in vals
            ],
            dtype=num,
        )
    )
    fx.copy(
        fx.make_copy_atom(fx.rocdl.BufferCopy(len(vals) * _bits(num)), num),
        frag,
        fx.slice(view_n, (i // len(vals), None)),
    )


def _row_ld(view_n, row, c0, rv, num):
    """Columns ``c0 .. c0 + NE`` of ``row`` in 128-bit loads, zero when ``not rv``."""
    n = 128 // _bits(num)
    out = []
    for m in range_constexpr(NE // n):
        out += ldg_n(view_n, row + c0 + m * n, n, num)
    if rv is None:
        return out
    return [_sel(rv, x, _zero()) for x in out]


def _row_st(view_n, row, c0, vals, num):
    n = 128 // _bits(num)
    for m in range_constexpr(NE // n):
        stg_n(view_n, row + c0 + m * n, vals[m * n : (m + 1) * n], num)


def _swz(row, col, row_len, g=4):
    """Element index of ``(row, col)`` in a ``[*, row_len]`` LDS tile whose
    ``g``-element chunks are XOR-swizzled by row.

    MFMA operand reads fetch one column chunk from 16 rows at once; with 256 /
    512-byte rows those rows share a bank (a 16-way conflict). XOR-ing the
    chunk with the row spreads them; ``col`` must not cross a chunk, so every
    vector access is ``g``-aligned and at most ``g`` wide.
    """
    mask = min(row_len // g, 16) - 1
    return row * row_len + (((col // g) ^ (row & mask)) * g) + col % g


def _wy_offset(row, col):
    """BF16 [token, feature] tile: 8-element groups stay contiguous.

    For a b128 write (4 rows x 4 segments) vary the low two group bits
    by row. For a transpose read (8 rows x 16 columns) vary bits 1..3.
    """
    mask = (row % 8) * 2 + (row // 2) % 2
    return row * K + ((col // 8) ^ mask) * 8 + col % 8


def _lds4(arr, n):
    """LDS view addressed in aligned groups of 4 elements."""
    return arr.view(fx.make_layout((n // 4, 4), (4, 1)))


def lds_ld4(view4, i, num=fx.Float32):
    """4 contiguous elements starting at element ``i`` (a multiple of 4)."""
    frag = fx.make_rmem_tensor(4, num)
    bits = 64 if num is fx.BFloat16 else 128
    fx.copy(
        fx.make_copy_atom(fx.UniversalCopy(bits), num),
        fx.slice(view4, (i // 4, None)),
        frag,
    )
    return fx.Vector(frag.load())


def _pk_bf16x4(v):
    """fp32x4 -> bf16x4 (RNE) as an MFMA operand (i16x4), converted in pairs:
    `v.to(BF).bitcast(I16)` converts element by element and repacks."""
    words = [
        fx.Vector.from_elements([v[2 * i], v[2 * i + 1]], dtype=fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
        for i in range(2)
    ]
    return fx.Vector.from_elements(words, dtype=fx.Int32).bitcast(fx.Int16)


def _bf4(vals):
    return fx.Vector.from_elements(
        [fx.Float32(x).to(fx.BFloat16) for x in vals], dtype=fx.BFloat16
    )


def _lo4(vals):
    """The fp32 residuals ``x - bf16(x)``: ``bf16(x) + bf16(residual)`` keeps ~16 bits."""
    return [fx.Float32(x) - fx.Float32(x).to(fx.BFloat16).to(fx.Float32) for x in vals]


def _mfma(a, b, acc):
    """One ``v_mfma_f32_16x16x16_bf16_1k`` on bare v4 register values.

    Lane ``l`` holds ``A[l % 16][4 * (l // 16) + v]``,
    ``B[4 * (l // 16) + v][l % 16]`` and returns
    ``C[4 * (l // 16) + v][l % 16]``.
    """
    mma = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, fx.BFloat16))
    fa = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.BFloat16)
    fb = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.BFloat16)
    fc = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
    fx.memref_store_vec(a, fa)
    fx.memref_store_vec(b, fb)
    fx.memref_store_vec(acc, fc)
    fx.mma_atom_call(mma, fc, fa, fb, fc)
    return fx.Vector(fx.memref_load_vec(fc))


def _mfma_f32(a, b, acc):
    """A 16x16x16 fp32 product as four ``v_mfma_f32_16x16x4_f32``.

    Same lane layout as ``_mfma``: step ``p`` pairs ``A[.][4 * (l // 16) + p]``
    with ``B[4 * (l // 16) + p][.]``, so the four steps cover all 16 of K.
    """
    mma = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 4, fx.Float32))
    fa = fx.make_rmem_tensor(1, fx.Float32)
    fb = fx.make_rmem_tensor(1, fx.Float32)
    fc = fx.make_rmem_tensor(4, fx.Float32)
    fc.store(acc)
    for p in range_constexpr(4):
        fa[0] = a[p]
        fb[0] = b[p]
        fx.gemm(mma, fc, fa, fb, fc)
    return fx.Vector(fc.load())


def _lds_n(arr, size, n):
    return arr.view(fx.make_layout((size // n, n), (n, 1)))


def lds_st_n(view_n, i, vals, num):
    """Store ``len(vals)`` contiguous elements at element ``i`` (a multiple)."""
    n = len(vals)
    frag = fx.make_rmem_tensor(n, num)
    frag.store(
        fx.Vector.from_elements(
            [
                fx.Float32(x) if num is fx.Float32 else fx.Float32(x).to(num)
                for x in vals
            ],
            dtype=num,
        )
    )
    fx.copy(
        fx.make_copy_atom(fx.UniversalCopy(n * _bits(num)), num),
        frag,
        fx.slice(view_n, (i // n, None)),
    )


def lds_ld_n(view_n, i, n, num):
    frag = fx.make_rmem_tensor(n, num)
    fx.copy(
        fx.make_copy_atom(fx.UniversalCopy(n * _bits(num)), num),
        fx.slice(view_n, (i // n, None)),
        frag,
    )
    vec = fx.Vector(frag.load())
    return [vec[e] if num is fx.Float32 else vec[e].to(fx.Float32) for e in range(n)]


def lds_st4(view4, i, vals):
    frag = fx.make_rmem_tensor(4, fx.Float32)
    frag.store(fx.Vector.from_elements([fx.Float32(x) for x in vals], dtype=fx.Float32))
    fx.copy(
        fx.make_copy_atom(fx.UniversalCopy(128), fx.Float32),
        frag,
        fx.slice(view4, (i // 4, None)),
    )


def _zero4():
    return fx.Vector.filled(4, 0.0, fx.Float32)


def _l2norm(x, row_sum=_row_sum):
    ss = _zero()
    for e in range_constexpr(NE):
        ss = ss + x[e] * x[e]
    rstd = fx.rsqrt(row_sum(ss) + _L2_EPS)
    return [x[e] * rstd for e in range_constexpr(NE)]


def _load_tile(view, ld_stride, lds_view, rows, cols, nvalid, tid, num, lds_num):
    """Stage a ``[rows, cols]`` token tile into LDS, zeroing rows ``>= nvalid``."""
    for e in range_constexpr(rows * cols // NUM_THREADS):
        i = tid + e * NUM_THREADS
        t = i // cols
        c = i % cols
        ok = t < nvalid
        x = ldg(view, _sel(ok, t, 0) * ld_stride + c, num)
        lds_st(lds_view, i, _sel(ok, x, _zero()), lds_num)


def _chunk(i_t, T):
    t0 = i_t * BT
    return t0, _min(T - t0, fx.Int32(BT))


def ldg_i32(view, i):
    frag = fx.make_rmem_tensor(1, fx.Int32)
    fx.copy(
        fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32),
        fx.slice(view, (i, None)),
        frag,
    )
    return frag.load()[0]


def _chunk_of(i_t, T, varlen, cbos, clen):
    """First token and valid length of chunk ``i_t``.

    Varlen (B = 1): ``i_t`` is the global chunk in K5's ``chunk_offsets``
    order, and the host tables ``cbos`` / ``clen`` give its first packed
    token and its length, so no chunk crosses a sequence boundary.
    """
    if const_expr(varlen):
        return ldg_i32(_flat(cbos, None), i_t), ldg_i32(_flat(clen, None), i_t)
    return _chunk(i_t, T)


# ---------------------------------------------------------------------------
# intra
# ---------------------------------------------------------------------------
@functools.cache
def compile_intra(
    H: int,
    qk_dtype: torch.dtype,
    v_dtype: torch.dtype,
    beta_dtype: torch.dtype,
    l2norm_qk: bool,
    beta_sigmoid: bool,
    store_qkb: bool,
    varlen: bool = False,
    diag_mfma: bool = False,
    g_dtype: torch.dtype = torch.float32,
    use_gate: bool = False,
    has_bias: bool = False,
    use_lower_bound: bool = False,
    compact: bool = False,
    rsolve: int = 0,
    a_bf16: bool = False,
):
    """``g`` is the raw gate: the chunk cumsum (and, with ``use_gate``, the
    ``A_log`` / ``dt_bias`` activation) runs here and ``gc`` gets the log2
    cumsum for the K5 recurrence.

    ``diag_mfma``: the diagonal tiles also run on MFMA, with the decay split
    at the block's middle row. Needs a per-token log2 decay bounded well under
    127 / 8 (the ``lower_bound`` gate: at most 5 / ln 2), else fp32.

    ``compact`` (the forward without ``return_intermediates``) writes only what
    the K5 recurrence and ``output`` read: no ``Akk``, ``gc`` only on each
    chunk's last row (K5 reads ``g_last`` alone) and ``Aqk`` in bf16 (the
    ``output`` MFMA operand precision) with only its lower-triangular 16x16
    tiles written (``output`` masks the rest). Without ``compact`` (training)
    the ``Akk`` tiles and the MFMA diagonal tiles take bf16 hi + lo operands
    (three MFMAs each), near Triton's fp32 products.

    ``rsolve`` (needs ``compact``) leaves applying the inverse to the
    recurrence: no ``u``; ``w`` gets ``beta k exp2(g)``; ``bt`` (fp32
    ``[B * H, T + 64]``) gets beta; ``mx`` (bf16, laid out as ``Aqk``) gets,
    with ``rsolve=1``, ``-L_IJ`` in its blocks below the diagonal and the
    16x16 inverses ``(I + L_II)^-1`` on it, with ``rsolve=2`` the lower
    blocks of ``(I + L)^-1``."""
    assert compact or not rsolve
    QN = _num(qk_dtype)
    VN = _num(v_dtype)
    BN = _num(beta_dtype)
    GN = _num(g_dtype)
    BF = fx.BFloat16
    AQN = BF if (compact or a_bf16) else fx.Float32
    # Akk storage: bf16 halves its traffic (Triton keeps it bf16 as well).
    AKN = BF if a_bf16 else fx.Float32
    # Packed TP8 training. Keep the compact and non-MFMA paths unchanged.
    packed_wy = (
        H == 12
        and varlen
        and diag_mfma
        and store_qkb
        and not compact
        and QN is BF
        and VN is BF
    )
    row_sum = _row_sum_dpp if packed_wy else _row_sum
    extend_gate = packed_wy and use_gate and use_lower_bound
    row_gate = extend_gate and GN is BF
    four_rows = row_gate and l2norm_qk

    @fx.struct
    class Smem:
        # 80 KB, so two programs fit a gfx950 CU. q / k are MFMA operands and
        # bf16 anyway; g, L and X stay fp32. Once the tiles are built g is
        # dead and holds X ([0, 4096)) and, unless packed_wy, solve scratch.
        q: fx.Array[fx.BFloat16, BT * K, 16]  # q, later beta k exp2(g)
        k: fx.Array[fx.BFloat16, BT * K, 16]  # k, later beta v
        g: fx.Array[fx.Float32, BT * K, 16]  # g, later X and the scratch
        l: fx.Array[fx.Float32, BT * BT, 16]  # L; beta in its unused block (0, 3)

    @flyc.kernel(name="kda_fwd_intra_flydsl")
    def kernel(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        g: fx.Tensor,
        A_log: fx.Tensor,
        dt_bias: fx.Tensor,
        gc: fx.Tensor,
        beta: fx.Tensor,
        qn: fx.Tensor,
        kn: fx.Tensor,
        bn: fx.Tensor,
        qg: fx.Tensor,
        kg: fx.Tensor,
        w: fx.Tensor,
        u: fx.Tensor,
        Aqk: fx.Tensor,
        Akk: fx.Tensor,
        mx: fx.Tensor,
        bt: fx.Tensor,
        cbos: fx.Tensor,
        clen: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        lower_bound: fx.Float32,
    ):
        i_t = fx.block_idx.x
        i_bh = fx.block_idx.y
        b = i_bh // H
        h = i_bh % H
        tid = fx.thread_idx.x
        r = tid // 4
        seg = tid % 4
        t0, nvalid = _chunk_of(i_t, T, varlen, cbos, clen)
        # Captured varlen grids are sized on a chunk-count bound: the padding
        # programs (clen == 0) skip the whole body.
        if nvalid > 0:
            rv = r < nvalid
            rc = _sel(rv, r, 0)
            hb = fx.Int64(b * T + t0) * H + fx.Int64(h)
            hk = hb * K
            row = rc * (H * K)

            lds = fx.SharedAllocator().allocate(Smem).peek()
            s_q = _lds(lds.q, BT * K)
            s_k = _lds(lds.k, BT * K)
            s_g = _lds(lds.g, BT * K)
            s_l = _lds(lds.l, BT * BT)
            s_x = s_g
            s_b = s_l

            def bix(i):
                # beta[i] lives in rows 0..3, columns 48..63 of L, which no stage reads.
                return (i // 16) * BT + 48 + i % 16

            # Thread (r, seg) owns the contiguous columns seg * NE .. seg * NE + NE.
            c0 = seg * NE
            cols = [c0 + e for e in range_constexpr(NE)]
            q_r = _row_ld(_vflat(q, hk, 128 // _bits(QN)), row, c0, rv, QN)
            k_r = _row_ld(_vflat(k, hk, 128 // _bits(QN)), row, c0, rv, QN)
            # rc already clamps the load. With the bounded gate we need to
            # mask only the activation, not both inputs and the activation.
            if const_expr(row_gate):
                # Four tokens at the same eight features per lane. The bias
                # is common to all four, and 16 lanes read a complete row.
                gt = (tid // 16) * 4
                gc8 = (tid % 16) * 8
                a = fx.exp(ldg(_flat(A_log, None), h, fx.Float32))
                bias = [_zero()] * 8
                if const_expr(has_bias):
                    bias4 = _vflat(dt_bias, fx.Int64(0), 4)
                    bias = ldg_n(bias4, h * K + gc8, 4, fx.Float32) + ldg_n(
                        bias4, h * K + gc8 + 4, 4, fx.Float32
                    )
                g8 = _vflat(g, hk, 8)
                g_r = []
                for m in range_constexpr(4):
                    t = gt + m
                    ok = t < nvalid
                    raw = ldg_n(g8, _sel(ok, t, 0) * (H * K) + gc8, 8, BF)
                    for e in range_constexpr(8):
                        x = lower_bound * _sigmoid(a * (raw[e] + bias[e]))
                        g_r.append(_sel(ok, x, _zero()))
            else:
                gate_rv = None if const_expr(extend_gate) else rv
                g_r = _row_ld(_vflat(g, hk, 128 // _bits(GN)), row, c0, gate_rv, GN)
            if const_expr(use_gate and not row_gate):
                a = fx.exp(ldg(_flat(A_log, None), h, fx.Float32))
                bias = [_zero()] * NE
                if const_expr(has_bias):
                    bias = _row_ld(
                        _vflat(dt_bias, fx.Int64(0), 4), h * K, c0, gate_rv, fx.Float32
                    )
                act = []
                for e in range_constexpr(NE):
                    z = g_r[e] + bias[e]
                    if const_expr(use_lower_bound):
                        x = lower_bound * _sigmoid(a * z)
                    else:
                        sp = _sel(
                            z > fx.Float32(20.0), z, fx.log(fx.Float32(1.0) + fx.exp(z))
                        )
                        x = -a * sp
                    act.append(_sel(rv, x, _zero()))
                g_r = act
            if const_expr(l2norm_qk):
                q_r = _l2norm(q_r, row_sum)
                k_r = _l2norm(k_r, row_sum)
            beta_r = ldg(_flat(beta, hb), rc * H, BN)
            if const_expr(beta_sigmoid):
                beta_r = _sigmoid(beta_r)
            beta_r = _sel(rv, beta_r, _zero())

            s_q4 = _lds4(lds.q, BT * K)
            s_k4 = _lds4(lds.k, BT * K)
            s_g4 = _lds4(lds.g, BT * K)
            for m in range_constexpr(NE // 4):
                o4 = _swz(r, c0 + 4 * m, K)
                lds_st_n(s_q4, o4, q_r[4 * m : 4 * m + 4], BF)
                lds_st_n(s_k4, o4, k_r[4 * m : 4 * m + 4], BF)
                go = (
                    _swz(gt + m // 2, gc8 + (m % 2) * 4, K)
                    if const_expr(row_gate)
                    else o4
                )
                lds_st4(s_g4, go, g_r[4 * m : 4 * m + 4])
            if seg == 0:
                lds_st(s_b, bix(r), beta_r)
            if const_expr(store_qkb):  # noqa: SIM102 (compile-time vs runtime branch)
                if rv:
                    if const_expr(not four_rows):
                        _row_st(
                            _vflat(qn, hk, 128 // _bits(QN)), r * (H * K), c0, q_r, QN
                        )
                        _row_st(
                            _vflat(kn, hk, 128 // _bits(QN)), r * (H * K), c0, k_r, QN
                        )
                    if seg == 0:
                        stg(_flat(bn, hb), r * H, beta_r, fx.Float32)
            gpu.barrier()

            # Chunk-local cumsum down each column, in log2, then gc for K5.
            # Unrolled: every load issues up front, the adds keep the serial order.
            if tid < K:
                gv = [lds_ld(s_g, _swz(t, tid, K)) for t in range_constexpr(BT)]
                run = _zero()
                for t in range_constexpr(BT):
                    run = run + gv[t]
                    # The activated padding is zero. Keeping its prefix in
                    # LDS extends the last valid row without changing gc.
                    prefix = run * _RCP_LN2
                    if const_expr(not extend_gate):
                        prefix = _sel(fx.Int32(t) < nvalid, prefix, _zero())
                    lds_st(s_g, _swz(t, tid, K), prefix)
            gpu.barrier()
            if const_expr(four_rows):
                # Return to the gate's four-token, eight-channel mapping.
                # The four beta values are contiguous in the spare block of L.
                betas = lds_ld4(_lds4(lds.l, BT * BT), bix(gt))
                g_end = [
                    lds_ld4(s_g4, _swz(BT - 1, gc8 + p * 4, K))
                    for p in range_constexpr(2)
                ]
                qs = _lds_n(lds.q, BT * K, 8)
                ks = _lds_n(lds.k, BT * K, 8)
                kb_r = []
                cache_rows = []
                for j in range_constexpr(4):
                    t = gt + j
                    # Two four-column XOR groups in one b128. The halves
                    # are reversed on odd rows; gt is a multiple of four.
                    off8 = _swz(t, gc8, K) // 8 * 8
                    qr = lds_ld_n(qs, off8, 8, BF)
                    kr = lds_ld_n(ks, off8, 8, BF)
                    q8, k8, g8_row, qg8, kg8 = [], [], [], [], []
                    for p in range_constexpr(2):
                        g4 = lds_ld4(s_g4, _swz(t, gc8 + p * 4, K))
                        for vi in range_constexpr(4):
                            ix = (p ^ (j % 2)) * 4 + vi
                            eg = _exp2(g4[vi])
                            q8.append(qr[ix])
                            k8.append(kr[ix])
                            g8_row.append(g4[vi])
                            qg8.append(qr[ix] * eg)
                            kg8.append(kr[ix] * _exp2(g_end[p][vi] - g4[vi]))
                            kb_r.append(kr[ix] * betas[j] * eg)
                    cache_rows.append((q8, k8, g8_row, qg8, kg8))
                # Keep all four row loads above the first tail predicate.
                for j in range_constexpr(4):
                    t = gt + j
                    q8, k8, g8_row, qg8, kg8 = cache_rows[j]
                    if t < nvalid:
                        dst = t * (H * K) + gc8
                        stg_n(_vflat(qn, hk, 8), dst, q8, BF)
                        stg_n(_vflat(kn, hk, 8), dst, k8, BF)
                        stg_n(_vflat(gc, hk, 4), dst, g8_row[:4], fx.Float32)
                        stg_n(_vflat(gc, hk, 4), dst + 4, g8_row[4:], fx.Float32)
                        stg_n(_vflat(qg, hk, 8), dst, qg8, BF)
                        stg_n(_vflat(kg, hk, 8), dst, kg8, BF)
            else:
                g_r = []
                for m in range_constexpr(NE // 4):
                    g4 = lds_ld4(s_g4, _swz(r, c0 + 4 * m, K))
                    g_r += [g4[vi] for vi in range_constexpr(4)]
                gc_row = (r == nvalid - 1) if const_expr(compact) else rv
                if gc_row:
                    _row_st(_vflat(gc, hk, 4), r * (H * K), c0, g_r, fx.Float32)
                # qg / kg now, while the rows are in registers: nothing after this
                # keeps q_r / k_r / g_r alive through the MFMA tiles.
                # beta k exp2(g) too, from the bf16 k the MFMA tiles use; it waits in
                # registers for the transposed store after the tiles.
                # With store_qkb (training) qg / kg also start from the bf16 q / k:
                # the backward reads those rows, and the gate gradient summed over a
                # long sequence drifts when kg and w round k differently.
                qg_r, kg_r, kb_r = [], [], []
                last = BT - 1 if const_expr(extend_gate) else nvalid - 1
                for m in range_constexpr(NE // 4):
                    gl4 = lds_ld4(s_g4, _swz(last, c0 + 4 * m, K))
                    for vi in range_constexpr(4):
                        e = 4 * m + vi
                        eg = _exp2(g_r[e])
                        k16 = k_r[e].to(BF).to(fx.Float32)
                        if const_expr(store_qkb):
                            qx = q_r[e].to(BF).to(fx.Float32)
                            kx = k16
                        else:
                            qx = q_r[e]
                            kx = k_r[e]
                        qg_r.append(qx * eg)
                        kg_r.append(kx * _exp2(gl4[vi] - g_r[e]))
                        kb_r.append(k16 * beta_r * eg)
                if rv:
                    _row_st(_vflat(qg, hk, 8), r * (H * K), c0, qg_r, BF)
                    _row_st(_vflat(kg, hk, 8), r * (H * K), c0, kg_r, BF)
                    if const_expr(rsolve):
                        _row_st(_vflat(w, hk, 8), r * (H * K), c0, kb_r, BF)
                        if seg == 0:
                            stg(
                                _flat(
                                    bt, fx.Int64(i_bh) * fx.Int64(T + BT) + fx.Int64(t0)
                                ),
                                r,
                                beta_r,
                                fx.Float32,
                            )

            lane = tid % 64
            wave = tid // 64
            lr = lane % 16
            lk = (lane // 16) * 4
            aqk_v = _flat(Aqk, hb * BT)
            aqk_v4 = _vflat(Aqk, hb * BT, 4)
            mx_v4 = _vflat(mx, hb * BT, 4)
            s_l4 = _lds4(lds.l, BT * BT)
            s_x4 = s_g4

            # Off-diagonal 16x16 tiles (I > J) on MFMA. The decay splits at
            # gn = g[end of block J]: exp2(g_i - gn) and exp2(gn - g_j) are both
            # <= 1 there, so the bf16 operands neither overflow nor need masking.
            # Tiles of one block column J share gn and the B operand, so a wave
            # takes them together: (1,0) (2,0) on wave 0, (2,1) (3,1) on wave 1,
            # (3,0) on wave 2 and (3,2) on wave 3.
            ia = wave * 16 + lr  # A-operand row

            def tile_exp(delta, cap):
                # With the extended prefix, the entire tile is nonincreasing
                # and each step is in [-5/ln(2), 0]. Off-diagonal exponents
                # are <= 0 and diagonal ones <= 8*5/ln(2) < 64, even in tails.
                if const_expr(extend_gate):
                    return _exp2(delta)
                return _exp2(_min(delta, cap))

            def _offdiag_tiles(tIs, tJ):
                jb = tJ * 16 + lr  # B-operand row (column j of the tile)
                gn_row = tJ * 16 + 15
                if const_expr(not extend_gate):
                    gn_row = _min(gn_row, nvalid - 1)
                accs = [[_zero4(), _zero4()] for _ in tIs]
                for kt in range_constexpr(K // 16):
                    kc = kt * 16 + lk
                    gn = lds_ld4(s_g4, _swz(gn_row, kc, K))
                    gj = lds_ld4(s_g4, _swz(jb, kc, K))
                    kj = lds_ld4(s_k4, _swz(jb, kc, K), BF)
                    bjf = [kj[vi] * _exp2(gn[vi] - gj[vi]) for vi in range_constexpr(4)]
                    bj = _bf4(bjf)
                    if const_expr(not compact):
                        bj_lo = _bf4(_lo4(bjf))
                    for n in range_constexpr(len(tIs)):
                        ra = tIs[n] * 16 + lr  # row i of the tile
                        gi = lds_ld4(s_g4, _swz(ra, kc, K))
                        qi = lds_ld4(s_q4, _swz(ra, kc, K), BF)
                        ki = lds_ld4(s_k4, _swz(ra, kc, K), BF)
                        # Zero-padded prefixes require the clamp to keep inf * 0 out.
                        di = [
                            tile_exp(gi[vi] - gn[vi], _zero())
                            for vi in range_constexpr(4)
                        ]
                        accs[n][0] = _mfma(
                            bj,
                            _bf4([qi[vi] * di[vi] for vi in range_constexpr(4)]),
                            accs[n][0],
                        )
                        akf = [ki[vi] * di[vi] for vi in range_constexpr(4)]
                        accs[n][1] = _mfma(bj, _bf4(akf), accs[n][1])
                        # Training: Akk from bf16 hi + lo operands (hi hi + lo hi +
                        # hi lo), near the fp32 products of Triton's Akk; with bf16
                        # operands the inverse rounds to other bf16 values often
                        # enough to move u, and each layer's dt_bias gradient sums
                        # that over the layer's micro-batches past the tolerance.
                        if const_expr(not compact):
                            accs[n][1] = _mfma(bj_lo, _bf4(akf), accs[n][1])
                            accs[n][1] = _mfma(bj, _bf4(_lo4(akf)), accs[n][1])
                # Operands swapped (the tile transposed): lane (lr, lk) holds row
                # i = 16 tI + lr, columns j0 .. j0 + 3.
                j0 = tJ * 16 + lk
                for n in range_constexpr(len(tIs)):
                    acc_q, acc_k = accs[n]
                    i = tIs[n] * 16 + lr
                    beta_i = lds_ld(s_b, bix(i))
                    if const_expr(rsolve != 1):
                        lds_st4(
                            s_l4,
                            _swz(i, j0, BT),
                            [acc_k[vi] * beta_i for vi in range_constexpr(4)],
                        )
                    if i < nvalid:
                        stg_n(
                            aqk_v4,
                            i * (H * BT) + j0,
                            [acc_q[vi] * scale for vi in range_constexpr(4)],
                            AQN,
                        )
                        if const_expr(rsolve == 1):
                            stg_n(
                                mx_v4,
                                i * (H * BT) + j0,
                                [-(acc_k[vi] * beta_i) for vi in range_constexpr(4)],
                                BF,
                            )

            if wave < 2:
                _offdiag_tiles([wave + 1, wave + 2], wave)
            else:
                _offdiag_tiles([fx.Int32(3)], (wave - 2) * 2)

            if const_expr(diag_mfma):
                # Diagonal tiles on MFMA, decay split at the block's middle row:
                # |g_i - g_ref| <= 8 tokens of bounded decay, so no bf16 overflow.
                # min(., 64) only bites on padded rows (g = 0), which are dropped.
                jb = wave * 16 + lr
                ref = wave * 16 + 7
                if const_expr(not extend_gate):
                    ref = _min(ref, nvalid - 1)
                cap = fx.Float32(64.0)
                acc_q = _zero4()
                acc_k = _zero4()
                for kt in range_constexpr(K // 16):
                    kc = kt * 16 + lk
                    gr = lds_ld4(s_g4, _swz(ref, kc, K))
                    gi = lds_ld4(s_g4, _swz(ia, kc, K))
                    qi = lds_ld4(s_q4, _swz(ia, kc, K), BF)
                    ki = lds_ld4(s_k4, _swz(ia, kc, K), BF)
                    gj = lds_ld4(s_g4, _swz(jb, kc, K))
                    kj = lds_ld4(s_k4, _swz(jb, kc, K), BF)
                    di = [tile_exp(gi[vi] - gr[vi], cap) for vi in range_constexpr(4)]
                    bjf = [
                        kj[vi] * tile_exp(gr[vi] - gj[vi], cap)
                        for vi in range_constexpr(4)
                    ]
                    bj = _bf4(bjf)
                    # Training: bf16 hi + lo operands, as the off-diagonal Akk.
                    if const_expr(not compact):
                        bj_lo = _bf4(_lo4(bjf))
                    aqf = [qi[vi] * di[vi] for vi in range_constexpr(4)]
                    acc_q = _mfma(bj, _bf4(aqf), acc_q)
                    if const_expr(not compact):
                        acc_q = _mfma(bj_lo, _bf4(aqf), acc_q)
                        acc_q = _mfma(bj, _bf4(_lo4(aqf)), acc_q)
                    akf = [ki[vi] * di[vi] for vi in range_constexpr(4)]
                    acc_k = _mfma(bj, _bf4(akf), acc_k)
                    if const_expr(not compact):
                        acc_k = _mfma(bj_lo, _bf4(akf), acc_k)
                        acc_k = _mfma(bj, _bf4(_lo4(akf)), acc_k)
                # Transposed as the off-diagonal tiles: row i, columns j0 .. j0 + 3.
                i = wave * 16 + lr
                j0 = wave * 16 + lk
                beta_i = lds_ld(s_b, bix(i))
                lds_st4(
                    s_l4,
                    _swz(i, j0, BT),
                    [
                        _sel(j0 + vi < i, acc_k[vi] * beta_i, _zero())
                        for vi in range_constexpr(4)
                    ],
                )
                if i < nvalid:
                    stg_n(
                        aqk_v4,
                        i * (H * BT) + j0,
                        [
                            _sel(j0 + vi <= i, acc_q[vi] * scale, _zero())
                            for vi in range_constexpr(4)
                        ],
                        AQN,
                    )
            else:
                # Diagonal tiles in fp32 with the exact pairwise decay: wave I, row
                # 16I + lane // 4, columns 16I + lane % 4 + 4p.
                di_r = wave * 16 + lane // 4
                for kk, st in range(0, K, 1, init=[_zero()] * 8):
                    kq = fx.Int32(kk)
                    qx = lds_ld(s_q, _swz(di_r, kq, K), BF)
                    kx = lds_ld(s_k, _swz(di_r, kq, K), BF)
                    gx = lds_ld(s_g, _swz(di_r, kq, K))
                    acc_q, acc_k = [], []
                    for p in range_constexpr(4):
                        j = wave * 16 + lane % 4 + 4 * p
                        ex = _exp2(
                            _sel(
                                j <= di_r,
                                _min(gx - lds_ld(s_g, _swz(j, kq, K)), _zero()),
                                _zero(),
                            )
                        )
                        kj = lds_ld(s_k, _swz(j, kq, K), BF) * ex
                        acc_q.append(st[p] + qx * kj)
                        acc_k.append(st[4 + p] + kx * kj)
                    res = yield acc_q + acc_k
                acc = _results(res, 8)
                beta_d = lds_ld(s_b, bix(di_r))
                for p in range_constexpr(4):
                    j = wave * 16 + lane % 4 + 4 * p
                    lds_st(
                        s_l,
                        _swz(di_r, j, BT),
                        _sel(j < di_r, acc[4 + p] * beta_d, _zero()),
                    )
                    if di_r < nvalid:
                        stg(
                            aqk_v,
                            di_r * (H * BT) + j,
                            _sel(j <= di_r, acc[p] * scale, _zero()),
                            AQN,
                        )
            # Aqk above the diagonal tiles is zero (compact: output masks them).
            if rv and const_expr(not compact):
                if const_expr(packed_wy):
                    for j in range_constexpr(1, BT // 16):
                        if wave < j:
                            stg_n(
                                aqk_v4,
                                r * (H * BT) + j * 16 + seg * 4,
                                [_zero()] * 4,
                                AQN,
                            )
                else:
                    for e in range_constexpr(16):
                        j = seg + 4 * e
                        if j // 16 > r // 16:
                            stg(aqk_v, r * (H * BT) + j, _zero(), AQN)

            if const_expr(four_rows):
                vb_r = []
                for j in range_constexpr(4):
                    t = gt + j
                    ok = t < nvalid
                    src = _sel(ok, t, 0) * (H * K) + gc8
                    vals = ldg_n(_vflat(v, hk, 8), src, 8, BF)
                    vb_r += [_sel(ok, x, _zero()) * betas[j] for x in vals]
            elif const_expr(not rsolve):
                vb_r = [
                    x * beta_r
                    for x in _row_ld(_vflat(v, hk, 128 // _bits(VN)), row, c0, rv, VN)
                ]
            gpu.barrier()

            if const_expr(packed_wy):
                # Write rows as b128 and transpose on read. Zero only X's
                # upper blocks: the diagonal solve writes disjoint addresses.
                s_q8 = _lds_n(lds.q, BT * K, 8)
                s_k8 = _lds_n(lds.k, BT * K, 8)
                for m in range_constexpr(NE // 8):
                    off = (
                        _wy_offset(gt + m, gc8)
                        if four_rows
                        else _wy_offset(r, c0 + m * 8)
                    )
                    lds_st_n(s_q8, off, kb_r[m * 8 : m * 8 + 8], BF)
                    lds_st_n(s_k8, off, vb_r[m * 8 : m * 8 + 8], BF)
                for j in range_constexpr(1, BT // 16):
                    if wave < j:
                        lds_st4(s_x4, _swz(r, j * 16 + seg * 4, BT), [_zero()] * 4)
            elif const_expr(not rsolve):
                # Transposed ([col][token]) so each MFMA B operand is 4 contiguous tokens.
                for e in range_constexpr(NE):
                    lds_st(s_q, _swz(cols[e], r, BT), kb_r[e], BF)
                    lds_st(s_k, _swz(cols[e], r, BT), vb_r[e], BF)

            # X = (I + L)^-1 blockwise. Each wave inverts its 16x16 diagonal block
            # by forward substitution, then block row I is
            # X_IJ = -X_II sum_{K < I} L_IK X_KJ on fp32 MFMA (X's upper blocks
            # are zero, so the sum can start at K = 0).
            if const_expr(rsolve != 1 and not packed_wy):
                for e in range_constexpr(BT * BT // NUM_THREADS):
                    lds_st(s_x, tid + e * NUM_THREADS, _zero())
                gpu.barrier()
            dbase = wave * 16
            dc = lane // 4
            dseg = lane % 4
            # Column dc of X_II stays in registers: lane (dc, dseg) holds rows
            # dseg + 4m, so a row needs no LDS round trip or barrier; the L
            # loads issue up front.
            l_d = [
                [
                    lds_ld(s_l, _swz(dbase + i, dbase + dseg + 4 * m, BT))
                    for m in range_constexpr(4)
                ]
                for i in range_constexpr(16)
            ]
            x_d = [_zero()] * 4
            for i in range_constexpr(16):
                part = _zero()
                for m in range_constexpr(4):
                    part = part + _sel(dseg + 4 * m < i, l_d[i][m] * x_d[m], _zero())
                part = row_sum(part)
                x_d[i // 4] = _sel(
                    dseg == i % 4, _sel(dc == i, fx.Float32(1.0), -part), x_d[i // 4]
                )
            for m in range_constexpr(4):
                lds_st(s_x, _swz(dbase + dseg + 4 * m, dbase + dc, BT), x_d[m])
            gpu.barrier()

            if const_expr(rsolve == 1):
                # (I + L_II)^-1 as rows of 4 bf16, like the Aqk tiles.
                xi = wave * 16 + lr
                xj = wave * 16 + lk
                if xi < nvalid:
                    stg_n(
                        mx_v4,
                        xi * (H * BT) + xj,
                        list(lds_ld4(s_x4, _swz(xi, xj, BT))),
                        BF,
                    )
            else:
                s_l4 = _lds4(lds.l, BT * BT)
                s_t = s_g
                tbase = BT * BT + wave * 256
                # Each wave owns a whole block column J. C is already in
                # B layout, so retain X_KJ and the two products in registers.
                # Only the diagonal and final X need cross-wave publication.
                if const_expr(packed_wy):
                    diag = [
                        lds_ld(s_x, _swz(dbase + lk + p, dbase + lr, BT))
                        for p in range_constexpr(4)
                    ]
                    xcol = [
                        fx.Vector.from_elements(
                            [_sel(wave == 0, x, _zero()) for x in diag],
                            dtype=fx.Float32,
                        )
                    ]
                for I in range_constexpr(1, BT // 16):
                    acc = _zero4()
                    for Kb in range_constexpr(I):
                        a = lds_ld4(s_l4, _swz(I * 16 + lr, Kb * 16 + lk, BT))
                        if const_expr(packed_wy):
                            bx = xcol[Kb]
                        else:
                            bx = fx.Vector.from_elements(
                                [
                                    lds_ld(s_x, _swz(Kb * 16 + lk + p, dbase + lr, BT))
                                    for p in range_constexpr(4)
                                ],
                                dtype=fx.Float32,
                            )
                        acc = _mfma_f32(a, bx, acc)
                    if const_expr(not packed_wy):
                        for vi in range_constexpr(4):
                            lds_st(s_t, tbase + (lk + vi) * 16 + lr, acc[vi])
                        gpu.barrier()
                    a = lds_ld4(s_x4, _swz(I * 16 + lr, I * 16 + lk, BT))
                    if const_expr(packed_wy):
                        bt_ = acc
                    else:
                        bt_ = fx.Vector.from_elements(
                            [
                                lds_ld(s_t, tbase + (lk + p) * 16 + lr)
                                for p in range_constexpr(4)
                            ],
                            dtype=fx.Float32,
                        )
                    acc = _mfma_f32(a, bt_, _zero4())
                    if const_expr(packed_wy and I < BT // 16 - 1):
                        xcol.append(
                            fx.Vector.from_elements(
                                [
                                    _sel(
                                        wave < I,
                                        -acc[p],
                                        _sel(wave == I, diag[p], _zero()),
                                    )
                                    for p in range_constexpr(4)
                                ],
                                dtype=fx.Float32,
                            )
                        )
                    if wave < I:
                        for vi in range_constexpr(4):
                            lds_st(
                                s_x, _swz(I * 16 + lk + vi, dbase + lr, BT), -acc[vi]
                            )
                    if const_expr(not packed_wy or I == BT // 16 - 1):
                        gpu.barrier()

                if const_expr(rsolve == 2):
                    # The lower blocks of X as rows of 4 bf16, like the Aqk tiles.
                    if rv:
                        for m in range_constexpr(4):
                            if seg <= r // 16:
                                jx = seg * 16 + 4 * m
                                stg_n(
                                    mx_v4,
                                    r * (H * BT) + jx,
                                    list(lds_ld4(s_x4, _swz(r, jx, BT))),
                                    BF,
                                )
                else:
                    # Every column of a valid row is written, the upper triangle as +0 like
                    # Triton's Akk (the solve can leave -0 there); thread (r, seg) stores
                    # columns 16 seg .. 16 seg + 15 in 128-bit pieces.
                    if rv and const_expr(not compact and not packed_wy):
                        akk_v4 = _vflat(Akk, hb * BT, 4)
                        for m in range_constexpr(4):
                            ja = seg * 16 + 4 * m
                            x4 = lds_ld4(s_x4, _swz(r, ja, BT))
                            stg_n(
                                akk_v4,
                                r * (H * BT) + ja,
                                [
                                    _sel(ja + vi <= r, x4[vi], _zero())
                                    for vi in range_constexpr(4)
                                ],
                                AKN,
                            )

                    # w = X (beta k exp2(g)), u = X (beta v) on MFMA: wave I owns rows
                    # 16I..16I+15; X is lower triangular, so its upper tiles add zeros.
                    if const_expr(packed_wy):
                        inverse = [
                            lds_ld4(s_x4, _swz(ia, jt * 16 + lk, BT))
                            for jt in range_constexpr(BT // 16)
                        ]
                        # Store the very same fp32 fragments WY consumes.
                        # Four lane groups cover a contiguous 16-column tile.
                        if ia < nvalid:
                            akk_v4 = _vflat(Akk, hb * BT, 4)
                            for jt in range_constexpr(BT // 16):
                                ja = jt * 16 + lk
                                stg_n(
                                    akk_v4,
                                    ia * (H * BT) + ja,
                                    [
                                        _sel(ja + vi <= ia, inverse[jt][vi], _zero())
                                        for vi in range_constexpr(4)
                                    ],
                                    AKN,
                                )
                        xa = [_bf4(list(x)) for x in inverse]
                    else:
                        xa = [
                            _bf4(list(lds_ld4(s_x4, _swz(ia, jt * 16 + lk, BT))))
                            for jt in range_constexpr(BT // 16)
                        ]

                    def wy_frag(view, nt, tj):
                        if const_expr(packed_wy):
                            # Lane lr receives column 16*nt + lr, rows tj..tj+3.
                            # XOR only affects columns. Factor out the first
                            # tile's offset: the mask repeats every 8 rows.
                            base = _wy_offset(lk + lr // 4, (lr % 4) * 4)
                            off = (base ^ (nt * 16)) + (tj - lk) * K
                            frag = fx.make_rmem_tensor(4, BF)
                            fx.copy(
                                fx.make_copy_atom(
                                    fx.rocdl.cdna4.LDSReadTrans16_64b(), BF
                                ),
                                fx.slice(view, (off // 4, None)),
                                frag,
                            )
                            return fx.Vector(frag.load())
                        return _bf4(list(lds_ld4(view, _swz(nt * 16 + lr, tj, BT), BF)))

                    accs_w, accs_u = [], []
                    for nt in range_constexpr(K // 16):
                        acc_w = _zero4()
                        acc_u = _zero4()
                        # Operands swapped (w^T = kb^T X^T): lane (lr, lk) gets row
                        # 16 wave + lr, columns c .. c + 3, so the staging is 64-bit.
                        for jt in range_constexpr(BT // 16):
                            tj = jt * 16 + lk
                            acc_w = _mfma(wy_frag(s_q4, nt, tj), xa[jt], acc_w)
                            acc_u = _mfma(wy_frag(s_k4, nt, tj), xa[jt], acc_u)
                        accs_w.append(acc_w)
                        accs_u.append(acc_u)
                    # Stage w / u row-major in the (now dead) kb / vb tiles for 128-bit stores.
                    gpu.barrier()
                    for nt in range_constexpr(K // 16):
                        o4 = _swz(ia, nt * 16 + lk, K, 8 if packed_wy else 4)
                        lds_st_n(
                            s_q4, o4, [accs_w[nt][vi] for vi in range_constexpr(4)], BF
                        )
                        lds_st_n(
                            s_k4, o4, [accs_u[nt][vi] for vi in range_constexpr(4)], BF
                        )
                    if const_expr(packed_wy):
                        # A wave reads only its own 16 rows. Group the b64
                        # fragments into b128 and write four full rows at once.
                        tbase = wave * 16 + lane // 16
                        c8 = lr * 8
                        offs = [
                            _swz(tbase + m * 4, c8, K, 8) for m in range_constexpr(4)
                        ]
                        wr = [lds_ld_n(s_q8, o, 8, BF) for o in offs]
                        ur = [lds_ld_n(s_k8, o, 8, BF) for o in offs]
                        packed_w8 = _vflat(w, hk, 8)
                        packed_u8 = _vflat(u, hk, 8)
                        for m in range_constexpr(4):
                            t = tbase + m * 4
                            if t < nvalid:
                                stg_n(packed_w8, t * (H * K) + c8, wr[m], BF)
                                stg_n(packed_u8, t * (H * V) + c8, ur[m], BF)
                    else:
                        gpu.barrier()
                        if rv:
                            w_v8 = _vflat(w, hk, 8)
                            u_v8 = _vflat(u, hk, 8)
                            for m in range_constexpr(NE // 8):
                                xw, xu = [], []
                                for hf in range_constexpr(2):
                                    o = _swz(r, c0 + 8 * m + 4 * hf, K)
                                    xw += lds_ld_n(s_q4, o, 4, BF)
                                    xu += lds_ld_n(s_k4, o, 4, BF)
                                stg_n(w_v8, r * (H * K) + c0 + 8 * m, xw, BF)
                                stg_n(u_v8, r * (H * V) + c0 + 8 * m, xu, BF)

    @flyc.jit
    def launch(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        g: fx.Tensor,
        A_log: fx.Tensor,
        dt_bias: fx.Tensor,
        gc: fx.Tensor,
        beta: fx.Tensor,
        qn: fx.Tensor,
        kn: fx.Tensor,
        bn: fx.Tensor,
        qg: fx.Tensor,
        kg: fx.Tensor,
        w: fx.Tensor,
        u: fx.Tensor,
        Aqk: fx.Tensor,
        Akk: fx.Tensor,
        mx: fx.Tensor,
        bt: fx.Tensor,
        cbos: fx.Tensor,
        clen: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        lower_bound: fx.Float32,
        NT: fx.Int32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            q,
            k,
            v,
            g,
            A_log,
            dt_bias,
            gc,
            beta,
            qn,
            kn,
            bn,
            qg,
            kg,
            w,
            u,
            Aqk,
            Akk,
            mx,
            bt,
            cbos,
            clen,
            T,
            scale,
            lower_bound,
        ).launch(grid=(NT, NBH, 1), block=(NUM_THREADS, 1, 1), stream=stream)

    return launch


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------
@functools.cache
def compile_output(
    H: int,
    h_dtype: torch.dtype,
    vn_dtype: torch.dtype,
    o_dtype: torch.dtype,
    varlen: bool = False,
    OV: int = V,
    a_dtype: torch.dtype = torch.float32,
):
    """``OV``: V columns per program (V / OV programs per chunk and head).

    ``a_dtype``: ``Aqk``'s dtype (bf16 from the compact ``intra``, whose tiles
    above the diagonal are unwritten: entries past the diagonal read as 0)."""
    assert V % OV == 0 and OV % 64 == 0
    AN = _num(a_dtype)
    HN = _num(h_dtype)
    VN = _num(vn_dtype)
    ON = _num(o_dtype)
    BF = fx.BFloat16

    @fx.struct
    class Smem:
        h: fx.Array[fx.BFloat16, OV * K, 16]  # K5 snapshot rows h[v0 + v][k]
        qg: fx.Array[fx.BFloat16, BT * K, 16]  # qg, later the o tile
        vn: fx.Array[fx.BFloat16, OV * BT, 16]  # v_new^T [v][t]
        a: fx.Array[fx.BFloat16, BT * BT, 16]

    @flyc.kernel(name="kda_fwd_output_flydsl")
    def kernel(
        qg: fx.Tensor,
        hs: fx.Tensor,
        vnew: fx.Tensor,
        Aqk: fx.Tensor,
        o: fx.Tensor,
        cbos: fx.Tensor,
        clen: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
    ):
        i_t = fx.block_idx.x
        i_bh = fx.block_idx.y
        v0 = fx.block_idx.z * OV
        b = i_bh // H
        h = i_bh % H
        tid = fx.thread_idx.x
        NT = (T + (BT - 1)) // BT
        t0, nvalid = _chunk_of(i_t, T, varlen, cbos, clen)
        # Captured varlen grids are sized on a chunk-count bound: the padding
        # programs (clen == 0) skip the whole body.
        if nvalid > 0:
            hb = fx.Int64(b * T + t0) * H + fx.Int64(h)
            # Varlen has B = 1, so b * NT + i_t is the global chunk either way.
            state = (fx.Int64(b * NT + i_t) * H + fx.Int64(h)) * (K * V)

            lds = fx.SharedAllocator().allocate(Smem).peek()
            s_vn = _lds(lds.vn, OV * BT)
            # 128-bit staging; rows past nvalid read row 0 and are zeroed.
            s_h4w = _lds4(lds.h, OV * K)
            h_v = _vflat(hs, state + fx.Int64(v0 * K), 8)
            for e in range_constexpr(OV * K // 8 // NUM_THREADS):
                i8 = (tid + e * NUM_THREADS) * 8
                x = ldg_n(h_v, i8, 8, HN)
                for hf in range_constexpr(2):
                    lds_st_n(
                        s_h4w,
                        _swz(i8 // K, i8 % K + 4 * hf, K),
                        x[4 * hf : 4 * hf + 4],
                        BF,
                    )
            s_qg4w = _lds4(lds.qg, BT * K)
            qg_v = _vflat(qg, hb * K, 8)
            for e in range_constexpr(BT * K // 8 // NUM_THREADS):
                i8 = (tid + e * NUM_THREADS) * 8
                t = i8 // K
                ok = t < nvalid
                x = [
                    _sel(ok, y, _zero())
                    for y in ldg_n(qg_v, _sel(ok, t, 0) * (H * K) + i8 % K, 8, BF)
                ]
                for hf in range_constexpr(2):
                    lds_st_n(
                        s_qg4w, _swz(t, i8 % K + 4 * hf, K), x[4 * hf : 4 * hf + 4], BF
                    )
            s_a4b = _lds_n(lds.a, BT * BT, 4)
            a_v = _vflat(Aqk, hb * BT, 4)
            for e in range_constexpr(BT * BT // 4 // NUM_THREADS):
                i4 = (tid + e * NUM_THREADS) * 4
                t = i4 // BT
                ok = t < nvalid
                x = ldg_n(a_v, _sel(ok, t, 0) * (H * BT) + i4 % BT, 4, AN)
                lds_st_n(
                    s_a4b,
                    _swz(t, i4 % BT, BT),
                    [_sel(ok & (i4 % BT + p <= t), x[p], _zero()) for p in range(4)],
                    BF,
                )
            vn_v = _vflat(vnew, (fx.Int64(i_bh) * fx.Int64(T) + fx.Int64(t0)) * V, 8)
            for e in range_constexpr(BT * OV // 8 // NUM_THREADS):
                i8 = (tid + e * NUM_THREADS) * 8
                t = i8 // OV
                ok = t < nvalid
                x = ldg_n(vn_v, _sel(ok, t, 0) * V + v0 + i8 % OV, 8, VN)
                for m in range_constexpr(8):
                    lds_st(s_vn, _swz(i8 % OV + m, t, BT), _sel(ok, x[m], _zero()), BF)
            gpu.barrier()

            # o = scale * qg h + Aqk v_new on MFMA; wave I owns rows 16I..16I+15.
            lane = tid % 64
            wave = tid // 64
            lr = lane % 16
            lk = (lane // 16) * 4
            ia = wave * 16 + lr
            s_h4 = _lds4(lds.h, OV * K)
            s_qg4 = _lds4(lds.qg, BT * K)
            s_vn4 = _lds4(lds.vn, OV * BT)
            s_a4 = _lds4(lds.a, BT * BT)
            qa = [
                lds_ld4(s_qg4, _swz(ia, kt * 16 + lk, K), BF)
                for kt in range_constexpr(K // 16)
            ]
            aa = [
                lds_ld4(s_a4, _swz(ia, jt * 16 + lk, BT), BF)
                for jt in range_constexpr(BT // 16)
            ]
            s_qg = _lds(lds.qg, BT * K)
            for nt in range_constexpr(OV // 16):
                c = nt * 16 + lr
                acc_h = _zero4()
                for kt in range_constexpr(K // 16):
                    acc_h = _mfma(
                        qa[kt], lds_ld4(s_h4, _swz(c, kt * 16 + lk, K), BF), acc_h
                    )
                acc_v = _zero4()
                for jt in range_constexpr(BT // 16):
                    acc_v = _mfma(
                        aa[jt], lds_ld4(s_vn4, _swz(c, jt * 16 + lk, BT), BF), acc_v
                    )
                # Each wave only rewrites its own qg rows, already in registers.
                for vi in range_constexpr(4):
                    lds_st(
                        s_qg,
                        _swz(wave * 16 + lk + vi, c, K),
                        acc_h[vi] * scale + acc_v[vi],
                        BF,
                    )
            gpu.barrier()
            r = tid // 4
            c0 = (tid % 4) * (OV // 4)
            if r < nvalid:
                s_o4 = _lds4(lds.qg, BT * K)
                o_vn = _vflat(o, hb * V + fx.Int64(v0), 8)
                for m in range_constexpr(OV // 32):
                    x = []
                    for hf in range_constexpr(2):
                        x += lds_ld_n(s_o4, _swz(r, c0 + 8 * m + 4 * hf, K), 4, BF)
                    stg_n(o_vn, r * (H * V) + c0 + 8 * m, x, ON)

    @flyc.jit
    def launch(
        qg: fx.Tensor,
        hs: fx.Tensor,
        vnew: fx.Tensor,
        Aqk: fx.Tensor,
        o: fx.Tensor,
        cbos: fx.Tensor,
        clen: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        NT: fx.Int32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(qg, hs, vnew, Aqk, o, cbos, clen, T, scale).launch(
            grid=(NT, NBH, V // OV), block=(NUM_THREADS, 1, 1), stream=stream
        )

    return launch


@functools.cache
def compile_intra16(
    H: int,
    qk_dtype: torch.dtype,
    beta_dtype: torch.dtype,
    l2norm_qk: bool,
    beta_sigmoid: bool,
    varlen: bool = False,
    g_dtype: torch.dtype = torch.float32,
    has_bias: bool = False,
    wave_local: bool = True,
    lean: bool = True,
    dpp_sum: bool = True,
):
    """``compile_intra(..., compact=True, rsolve=3)`` for the ``lower_bound``
    gate, with each 16-token tile on one wave.

    Lane ``l`` of wave ``w`` holds row ``16 w + l % 16`` of the chunk and its
    columns ``32 (l // 16) .. + 31``. The tile's log2 cumsum is then a DPP scan
    down each 16-lane row, and the lane's own columns are the k-slices of the
    diagonal Aqk / L tiles' MFMA operands (a product's k order is free), so
    only the 16x16 solve goes through LDS; the bounded decay keeps the bf16
    operands of the diagonal tiles in range.

    Launch as ``compile_intra``. Outputs, for ``compile_recurrence16``: per
    16-token tile, ``qg`` / ``w = beta k exp2(g)`` decayed from the tile's
    start, ``kg`` to its last valid row, ``gc`` the tile's total (log2) on
    that row, ``bt`` beta, and head-major ``[B * H, T, 16]`` bf16 diagonal
    blocks: ``Aqk`` gets ``scale q k^T`` (lower triangle), ``mx``
    ``(I + L_II)^-1``.

    A wave's LDS (its staged rows, its L_II) is its own, and a wave's LDS
    accesses complete in order: ``wave_local`` drops the workgroup barriers
    and stages qg / kg / w one after another in one buffer per wave.

    ``lean`` gives the same outputs with fewer instructions: the DPP moves
    use ``bound_ctrl`` instead of a zeroed ``old``, and rows past the chunk
    load row 0 without zeroing q / k. Their own outputs are never stored, and
    a valid row's Aqk / L entries and solve read only valid rows; their gate
    is still zeroed, which keeps the tile's total exact.
    """
    NO = 1 if wave_local else 3  # staged outputs per wave
    dpp = _dpp_f32_bc if lean else _dpp_f32
    # The solve's 16 steps are a serial chain: its row sums use DPP, not LDS swizzles.
    row_sum = _row_sum_dpp if dpp_sum else _row_sum
    QN = _num(qk_dtype)
    BN = _num(beta_dtype)
    GN = _num(g_dtype)
    BF = fx.BFloat16
    F32 = fx.Float32

    @fx.struct
    class Smem:
        # L_II of each wave's tile, then (I + L_II)^-1 over it (the wave reads
        # its L_II into registers first).
        l: fx.Array[fx.Float32, 4 * 256, 16]
        o: fx.Array[fx.BFloat16, 4 * NO * 16 * K, 16]  # qg / kg / w staging

    @flyc.kernel(name="kda_fwd_intra16_flydsl")
    def kernel(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        g: fx.Tensor,
        A_log: fx.Tensor,
        dt_bias: fx.Tensor,
        gc: fx.Tensor,
        beta: fx.Tensor,
        qn: fx.Tensor,
        kn: fx.Tensor,
        bn: fx.Tensor,
        qg: fx.Tensor,
        kg: fx.Tensor,
        w: fx.Tensor,
        u: fx.Tensor,
        Aqk: fx.Tensor,
        Akk: fx.Tensor,
        mx: fx.Tensor,
        bt: fx.Tensor,
        cbos: fx.Tensor,
        clen: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        lower_bound: fx.Float32,
    ):
        i_t = fx.block_idx.x
        i_bh = fx.block_idx.y
        b = i_bh // H
        h = i_bh % H
        tid = fx.thread_idx.x
        wave = tid // 64
        lane = tid % 64
        lr = lane % 16
        l4 = lane // 16
        r = wave * 16 + lr
        t0, nvalid = _chunk_of(i_t, T, varlen, cbos, clen)
        if nvalid > 0:
            rv = r < nvalid
            rc = _sel(rv, r, 0)
            hb = fx.Int64(b * T + t0) * H + fx.Int64(h)
            hk = hb * K
            row = rc * (H * K)
            c0 = l4 * NE
            lrv = None if lean else rv
            q_r = _row_ld(_vflat(q, hk, 128 // _bits(QN)), row, c0, lrv, QN)
            k_r = _row_ld(_vflat(k, hk, 128 // _bits(QN)), row, c0, lrv, QN)
            g_r = _row_ld(_vflat(g, hk, 128 // _bits(GN)), row, c0, lrv, GN)
            a = fx.exp(ldg(_flat(A_log, None), h, F32))
            bias = [_zero()] * NE
            if const_expr(has_bias):
                bias = _row_ld(_vflat(dt_bias, fx.Int64(0), 4), h * K, c0, lrv, F32)
            g_r = [
                _sel(rv, lower_bound * _sigmoid(a * (g_r[e] + bias[e])), _zero())
                for e in range_constexpr(NE)
            ]
            if const_expr(l2norm_qk):
                q_r = _l2norm(q_r, _seg_sum)
                k_r = _l2norm(k_r, _seg_sum)
            beta_r = ldg(_flat(beta, hb), rc * H, BN)
            if const_expr(beta_sigmoid):
                beta_r = _sigmoid(beta_r)
            beta_r = _sel(rv, beta_r, _zero())

            # Log2 cumsum within the tile: an inclusive scan down each 16-lane
            # row. Padded rows add 0, so row 15 holds the tile's total and row 7
            # the diagonal tiles' decay split (8 bounded steps either way).
            x_r = []
            for e in range_constexpr(NE):
                x = g_r[e] * _RCP_LN2
                for sh in range_constexpr(4):
                    x = x + dpp(x, _DPP_ROW_SHR | (1 << sh))
                x_r.append(x)
            if r == _min(wave * 16 + 15, nvalid - 1):
                _row_st(_vflat(gc, hk, 4), r * (H * K), c0, x_r, F32)
            # Staged in LDS and stored a row per 16 lanes: straight from these
            # registers a b128 store would write 16-byte pieces of 16 rows (32
            # partly written cache lines).
            lds = fx.SharedAllocator().allocate(Smem).peek()
            s_o8 = _lds_n(lds.o, 4 * NO * 16 * K, 8)
            obase = wave * (NO * 16 * K)
            cp8 = fx.make_copy_atom(fx.UniversalCopy(128), BF)
            gp8 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), BF)

            # Each output is formed 8 columns at a time and staged right away,
            # and the tile's total / split (rows 15 / 7) are re-read with DPP
            # where used: only q, k and the cumsum stay live (VGPR budget).
            def stage(t_, val):
                tb = obase + (t_ % NO) * 16 * K
                for m in range_constexpr(NE // 8):
                    lds_st_n(
                        s_o8,
                        tb + _swz(lr, c0 + 8 * m, K, 8),
                        [val(e) for e in range(8 * m, 8 * m + 8)],
                        BF,
                    )

            def unstage(t_, dst):
                # Rows 4 i + l4 of the tile, 8 columns per lane: 4 whole rows a store.
                tb = obase + (t_ % NO) * 16 * K
                dv = _vflat(dst, hk, 8)
                for i in range_constexpr(4):
                    ro = 4 * i + l4
                    frag = fx.make_rmem_tensor(8, BF)
                    fx.copy(
                        cp8,
                        fx.slice(s_o8, ((tb + _swz(ro, lr * 8, K, 8)) // 8, None)),
                        frag,
                    )
                    if wave * 16 + ro < nvalid:
                        fx.copy(
                            gp8,
                            frag,
                            fx.slice(
                                dv, (((wave * 16 + ro) * (H * K) + lr * 8) // 8, None)
                            ),
                        )

            def row_of(e, src):
                return dpp(x_r[e], _DPP_ROW_SHARE | src)

            outs = (
                (qg, lambda e: q_r[e] * _exp2(x_r[e])),
                (kg, lambda e: k_r[e] * _exp2(row_of(e, 15) - x_r[e])),
                (w, lambda e: k_r[e].to(BF).to(F32) * beta_r * _exp2(x_r[e])),
            )
            for t_ in range_constexpr(3):
                stage(t_, outs[t_][1])
                if const_expr(wave_local):
                    unstage(t_, outs[t_][0])
            if rv:  # noqa: SIM102
                if l4 == 0:
                    stg(
                        _flat(bt, fx.Int64(i_bh) * fx.Int64(T + BT) + fx.Int64(t0)),
                        r,
                        beta_r,
                        F32,
                    )

            # Diagonal tiles: lane (lr, l4) feeds row lr and k-slice kt of the
            # MFMA from its columns c0 + 4 kt .. + 3, and gets row lr, columns
            # 4 l4 .. + 3 back (operands swapped, as compile_intra).
            cap = fx.Float32(64.0)
            acc_q = _zero4()
            acc_k = _zero4()
            for kt in range_constexpr(NE // 4):
                es = [kt * 4 + vi for vi in range(4)]
                gm = [row_of(e, 7) for e in es]
                di = [_exp2(_min(x_r[e] - gm[n], cap)) for n, e in enumerate(es)]
                bj = _bf4(
                    [
                        k_r[e].to(BF).to(F32) * _exp2(_min(gm[n] - x_r[e], cap))
                        for n, e in enumerate(es)
                    ]
                )
                acc_q = _mfma(
                    bj,
                    _bf4([q_r[e].to(BF).to(F32) * di[n] for n, e in enumerate(es)]),
                    acc_q,
                )
                acc_k = _mfma(
                    bj,
                    _bf4([k_r[e].to(BF).to(F32) * di[n] for n, e in enumerate(es)]),
                    acc_k,
                )
            j0 = l4 * 4
            lbase = wave * 256
            s_l = _lds(lds.l, 4 * 256)
            s_x = s_l
            s_l4 = _lds4(lds.l, 4 * 256)
            s_x4 = s_l4
            lds_st4(
                s_l4,
                lbase + lr * 16 + j0,
                [
                    _sel(j0 + vi < lr, acc_k[vi] * beta_r, _zero())
                    for vi in range_constexpr(4)
                ],
            )
            # Diagonal blocks head-major ([B * H, T, 16]): a tile is 512
            # contiguous bytes.
            dg_row = fx.Int64(b * H + h) * fx.Int64(T) + fx.Int64(t0 + r)
            if rv:
                stg_n(
                    _vflat(Aqk, fx.Int64(0), 4),
                    dg_row * 16 + j0,
                    [
                        _sel(j0 + vi <= lr, acc_q[vi] * scale, _zero())
                        for vi in range_constexpr(4)
                    ],
                    BF,
                )
            if const_expr(not wave_local):
                gpu.barrier()
                for t_ in range_constexpr(3):
                    unstage(t_, outs[t_][0])

            # (I + L_II)^-1 by forward substitution, as compile_intra: lane
            # (dc, dseg) keeps rows dseg + 4m of column dc.
            dc = lane // 4
            dseg = lane % 4
            l_d = [
                [lds_ld(s_l, lbase + i * 16 + dseg + 4 * m) for m in range_constexpr(4)]
                for i in range_constexpr(16)
            ]
            x_d = [_zero()] * 4
            for i in range_constexpr(16):
                part = _zero()
                for m in range_constexpr(4):
                    part = part + _sel(dseg + 4 * m < i, l_d[i][m] * x_d[m], _zero())
                part = row_sum(part)
                x_d[i // 4] = _sel(
                    dseg == i % 4, _sel(dc == i, fx.Float32(1.0), -part), x_d[i // 4]
                )
            for m in range_constexpr(4):
                lds_st(s_x, lbase + (dseg + 4 * m) * 16 + dc, x_d[m])
            if const_expr(not wave_local):
                gpu.barrier()
            if rv:
                stg_n(
                    _vflat(mx, fx.Int64(0), 4),
                    dg_row * 16 + j0,
                    list(lds_ld4(s_x4, lbase + lr * 16 + j0)),
                    BF,
                )

    @flyc.jit
    def launch(
        q: fx.Tensor,
        k: fx.Tensor,
        v: fx.Tensor,
        g: fx.Tensor,
        A_log: fx.Tensor,
        dt_bias: fx.Tensor,
        gc: fx.Tensor,
        beta: fx.Tensor,
        qn: fx.Tensor,
        kn: fx.Tensor,
        bn: fx.Tensor,
        qg: fx.Tensor,
        kg: fx.Tensor,
        w: fx.Tensor,
        u: fx.Tensor,
        Aqk: fx.Tensor,
        Akk: fx.Tensor,
        mx: fx.Tensor,
        bt: fx.Tensor,
        cbos: fx.Tensor,
        clen: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        lower_bound: fx.Float32,
        grid_t: fx.Int32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            q,
            k,
            v,
            g,
            A_log,
            dt_bias,
            gc,
            beta,
            qn,
            kn,
            bn,
            qg,
            kg,
            w,
            u,
            Aqk,
            Akk,
            mx,
            bt,
            cbos,
            clen,
            T,
            scale,
            lower_bound,
        ).launch(grid=(grid_t, NBH, 1), block=(NUM_THREADS, 1, 1), stream=stream)

    return launch


# ---------------------------------------------------------------------------
# recurrence (+ output) with the state in registers
# ---------------------------------------------------------------------------
def _bview(tensor, base, shape, stride):
    """Buffer view of ``tensor`` from element ``base`` with ``shape`` / ``stride``."""
    it = fx.get_iter(fx.rocdl.make_buffer_tensor(tensor, max_size=True))
    if base is not None:
        it = fx.add_offset(it, base)
    return fx.Tensor(fx.make_view(it, fx.make_layout(shape, stride)))


def _ld_vec(atom, tile, width, numeric):
    frag = fx.make_rmem_tensor(width, numeric)
    fx.copy(atom, tile, frag)
    return frag.load()


@functools.cache
def compile_recurrence(
    H: int,
    use_h0: bool,
    store_fs: bool,
    varlen: bool = False,
    bv: int = 64,
    fuse_output: bool = True,
    num_xcds: int = 8,
    a_dtype: torch.dtype = torch.float32,
    rsolve: int = 0,
    save_state: bool = False,
):
    """KDA's chunk recurrence with the state in MFMA registers.

    Per chunk, with ``h`` the state entering it: ``v_new = u - w @ h`` and
    ``h <- h * exp2(gk_last) + kg^T @ v_new``. ``fuse_output`` also computes
    ``o = scale * qg @ h + Aqk @ v_new`` in the same pass (``h`` and ``v_new``
    from registers). The unfused path writes ``h`` ``[B, NT, H, V, K]`` and
    ``v_new`` ``[B, H, T, V]`` for ``compile_output``. With ``save_state``
    the fused path also writes both tensors, for the training backward.

    Each wave owns 16 V columns of the ``[K, bv]`` state over all 128 K: the
    state's accumulator layout (bf16) is the B operand of ``w @ h`` and
    ``qg @ h``, and ``w @ h``'s accumulator is the B operand of
    ``kg^T @ v_new`` and ``Aqk @ v_new``. Normally the input tiles are loaded
    two chunks ahead and written into one of two LDS buffers one chunk ahead
    (one barrier per chunk, two with ``save_state``); outputs are stored a chunk later
    in b128 rows. Products, bf16 operand roundings and accumulation orders are
    those of K5 + ``compile_output``, so the outputs match them bit for bit.

    Packed H12 fused replay stages one chunk, reuses w/u for h/v_new
    after their last read, and drains all three outputs within the chunk.

    Launch: ``(kg, w, u, gk, qg, Aqk, h0, hs, vn, o, fs, cu, co, T, scale,
    NBH, stream)``; token-major ``[B, T, H, *]`` inputs, gk fp32 log2 (only
    each chunk's last row is read), Aqk fp32 or (``a_dtype``) bf16: the
    training intra's (tiles above the diagonal written as 0) or the compact
    intra's (those tiles unwritten; entries past the diagonal then read as
    0); ``h0`` / ``fs`` fp32 ``[N, H, V, K]``; with
    ``cu`` / ``co`` the varlen ``cu_seqlens`` and K5 ``chunk_offsets`` (B = 1).

    ``rsolve`` takes the ``rsolve`` intra's outputs: ``w`` is
    ``beta k exp2(g)``, ``u`` is ``v``, ``bt`` beta and ``mx`` the 16x16
    factors, and ``v_new = (I + L)^-1 (beta v - w @ h)`` runs here: with
    ``rsolve=1`` as a forward substitution over the four 16-row blocks,
    ``v_new_I = (I + L_II)^-1 (r_I - sum_{J < I} L_IJ v_new_J)``; with
    ``rsolve=2`` as ``v_new_I = sum_{J <= I} X_IJ r_J`` from the intra's
    ``X = (I + L)^-1``.
    """
    from flydsl.compiler.protocol import dsl_size_of
    from flydsl.expr import rocdl
    from flydsl.expr.typing import T as TT

    assert bv in (16, 32, 64), bv
    NV = V // bv
    NW = bv // 16  # waves; each owns 16 V columns
    NTH = 64 * NW
    NVT = BT * (K // 8) // NTH  # 16-byte vectors per thread of a [64, 128] bf16 tile
    NAV = BT * BT // 4 // NTH  # 4-element vectors per thread of the Aqk tile
    A_BF = a_dtype == torch.bfloat16
    assert A_BF or a_dtype == torch.float32, a_dtype
    assert A_BF or not rsolve
    single = save_state and H == 12 and varlen and use_h0 and not store_fs
    MT = BT // 16  # token tiles
    NU = 0 if rsolve else 2  # b128 u loads per thread (rsolve: v_regs)
    NS = K // 16  # state tiles (K rows) per wave
    LQ = K + 8  # [t][k] row stride (bf16) of w / qg
    LT = BT + 8  # [k][t] / [c][t] / [t][j] row strides (bf16)
    LH = K + 8  # snapshot staging h[c][k] row stride (bf16)
    LV = bv + 8  # [t][c] staging row stride (bf16) of v_new / o
    W_OFF = 0
    KT_OFF = W_OFF + BT * LQ * 2
    U_OFF = KT_OFF + K * LT * 2  # u^T[c][t]; rsolve: mx[t][j]
    G_OFF = U_OFF + (max(bv, BT) if rsolve else bv) * LT * 2  # exp2(gk_last)[k], fp32
    BETA_OFF = G_OFF + K * 4  # beta[t], fp32 (rsolve)
    END_IN = BETA_OFF + (BT * 4 if rsolve else 0)
    if fuse_output:
        QG_OFF = END_IN
        A_OFF = QG_OFF + BT * LQ * 2
        OS_OFF = A_OFF + BT * LT * 2
        BUF = OS_OFF + BT * LV * 2
        if save_state:
            # With bv=BT, h and v_new exactly fit the dead w and u tiles.
            assert bv == BT and not rsolve
            HS_OFF, VS_OFF = W_OFF, U_OFF
            assert HS_OFF + bv * LH * 2 == KT_OFF
            assert VS_OFF + BT * LV * 2 == G_OFF
    else:
        assert not save_state
        HS_OFF = END_IN
        VS_OFF = HS_OFF + bv * LH * 2
        BUF = VS_OFF + BT * LV * 2
    LDS_BYTES = BUF if single else 2 * BUF
    assert LDS_BYTES <= 160 * 1024, LDS_BYTES
    NHV = bv * K // 8 // NTH  # b128 snapshot stores per thread
    NVV = BT * bv // 8 // NTH  # b128 v_new / o stores per thread
    BF = fx.BFloat16
    I16 = fx.Int16

    @fx.struct
    class Smem:
        buf: fx.Array[fx.Int32, LDS_BYTES // 4, 16]

    @flyc.kernel(name="kda_fwd_recurrence_flydsl")
    def kernel(
        kg: fx.Tensor,
        w: fx.Tensor,
        u: fx.Tensor,
        gk: fx.Tensor,
        qg: fx.Tensor,
        Aqk: fx.Tensor,
        h0: fx.Tensor,
        hs: fx.Tensor,
        vn: fx.Tensor,
        o: fx.Tensor,
        fs: fx.Tensor,
        bt: fx.Tensor,
        mx: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
    ):
        # Dispatch puts linear workgroup p on XCD p % num_xcds; remap so the
        # V blocks of one state run on one XCD and share its L2.
        n_pid = fx.Int32(fx.grid_dim.y) * NV
        pid = fx.Int32(fx.block_idx.y) * NV + fx.Int32(fx.block_idx.x)
        per_xcd = (n_pid + (num_xcds - 1)) // num_xcds
        tall = n_pid % num_xcds
        tall = (tall == 0).select(fx.Int32(num_xcds), tall)
        xcd = pid % num_xcds
        local = pid // num_xcds
        pid = (xcd < tall).select(
            xcd * per_xcd + local,
            tall * per_xcd + (xcd - tall) * (per_xcd - 1) + local,
        )
        i_v = pid % NV
        i_nh = pid // NV
        n = i_nh // H
        h = i_nh % H
        tid = fx.thread_idx.x
        wid = tid // 64
        lane = tid % 64
        l16 = lane % 16
        l4 = lane // 16
        if const_expr(varlen):
            cu_v = _flat(cu, None)
            bos = ldg_i32(cu_v, n)
            T_loc = ldg_i32(cu_v, n + 1) - bos
            boh = ldg_i32(_flat(co, None), n)
            vn_base = (fx.Int64(h) * fx.Int64(T) + fx.Int64(bos)) * V
        else:
            bos = n * T
            T_loc = T
            boh = n * ((T + (BT - 1)) // BT)
            vn_base = (fx.Int64(n) * H + fx.Int64(h)) * fx.Int64(T) * V
        NT = (T_loc + (BT - 1)) // BT
        # An empty varlen sequence has bos == T: its (unused) loads read from
        # token 0 instead, so they stay inside the inputs.
        bos_s = fx.Int64((T_loc > 0).select(bos, fx.Int32(0)))
        cl = wid * 16 + l16  # this lane's V column in the block
        col = i_v * bv + cl

        lds = fx.SharedAllocator().allocate(Smem).peek()
        lds_base = fx.recast_iter(fx.Uint8, lds.buf.ptr)

        def lptr(byte_off, ty):
            p = fx.add_offset(lds_base, fx.make_int_tuple(byte_off))
            pty = fx.PointerType.get(
                ty.ir_type, fx.AddressSpace.Shared, dsl_size_of(ty)
            )
            return fx.recast_iter(pty, p)

        def lload(byte_off, n_, ty=BF):
            return fx.Vector(
                fx.ptr_load(lptr(byte_off, ty), result_type=fx.Vector.make_type(n_, ty))
            )

        def lload4(byte_off):
            return lload(byte_off, 4).bitcast(I16)

        def clamp(row):
            # Rows past the end read row 0 (finite); their products are masked.
            return (row < T_loc).select(row, fx.Int32(0))

        cp8 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), BF)
        cpf4 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
        cpa4 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), BF) if A_BF else cpf4
        AQT = BF if A_BF else fx.Float32
        tok_base = (bos_s * H + fx.Int64(h)) * K
        w3 = _bview(w, tok_base, (_EXTENT, K // 8, 8), (H * K, 8, 1))
        k3 = _bview(kg, tok_base, (_EXTENT, K // 8, 8), (H * K, 8, 1))
        q3 = _bview(qg, tok_base, (_EXTENT, K // 8, 8), (H * K, 8, 1))
        gk3 = _bview(gk, tok_base, (_EXTENT, K // 4, 4), (H * K, 4, 1))
        a3 = _bview(
            Aqk, (bos_s * H + fx.Int64(h)) * BT, (_EXTENT, BT // 4, 4), (H * BT, 4, 1)
        )
        u3 = _bview(
            u,
            (bos_s * H + fx.Int64(h)) * V + fx.Int64(i_v * bv),
            (_EXTENT, bv // 8, 8),
            (H * V, 8, 1),
        )
        g_q = tid % (K // 4)
        if const_expr(rsolve):
            # beta is [B * H, T + 64]: varlen keeps one row per head (B = 1).
            bt_row = (fx.Int64(i_nh) if not varlen else fx.Int64(h)) * fx.Int64(T + BT)
            bt3 = _bview(
                bt, bt_row + fx.Int64(bos if varlen else 0), (_EXTENT, 4), (4, 1)
            )
            m3 = _bview(
                mx,
                (bos_s * H + fx.Int64(h)) * BT,
                (_EXTENT, BT // 4, 4),
                (H * BT, 4, 1),
            )
            cpm = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), BF)
            b_q = tid % (BT // 4)
            # v as the A operand of v @ I: lane (l16, l4) reads row l16,
            # columns 4 * l4 .. + 3 of its wave's 16. Each wave loads only its
            # own columns, so u^T needs no LDS stage and mx takes its place.
            v4 = _bview(
                u,
                (bos_s * H + fx.Int64(h)) * V + fx.Int64(i_v * bv),
                (_EXTENT, bv // 4, 4),
                (H * V, 4, 1),
            )

            def v_regs(chunk):
                t0 = chunk * BT
                return [
                    _ld_vec(
                        cpm,
                        fx.slice(v4, (clamp(t0 + mt * 16 + l16), wid * 4 + l4, None)),
                        4,
                        BF,
                    )
                    for mt in range_constexpr(MT)
                ]

        # [64, 128] row-major tiles (w, qg): thread vector e is row
        # (tid // 16) * NVT + e, 8-column group tid % 16. kg: vector q * 4 + r
        # is row 4 * (v % 16) + r, column group v // 16 with v = q * NTH + tid,
        # so the 4 rows of a column pack into one b64 kg^T write.
        w_cg = tid % (K // 8)
        w_r0 = (tid // (K // 8)) * NVT

        def k_pos(q, r):
            v = q * NTH + tid
            return (v % 16) * 4 + r, v // 16

        def u_rp():
            return tid // (bv // 8), tid % (bv // 8)

        def a_pos(e):
            v = e * NTH + tid
            return v // (BT // 4), v % (BT // 4)

        def tile_regs(chunk):
            t0 = chunk * BT
            out = []
            for e in range_constexpr(NVT):
                row = clamp(t0 + w_r0 + e)
                out.append(_ld_vec(cp8, fx.slice(w3, (row, w_cg, None)), 8, BF))
            for q in range_constexpr(NVT // 4):
                for r in range_constexpr(4):
                    row, cg = k_pos(q, r)
                    out.append(
                        _ld_vec(cp8, fx.slice(k3, (clamp(t0 + row), cg, None)), 8, BF)
                    )
            rp, ucg = u_rp()
            for r in range_constexpr(NU):
                out.append(
                    _ld_vec(
                        cp8, fx.slice(u3, (clamp(t0 + 2 * rp + r), ucg, None)), 8, BF
                    )
                )
            end = t0 + BT
            # An empty sequence has no last row: clamp(-1) keeps -1 (-1 < 0 == T_loc)
            # and the gk load would read before the tensor.
            last = (T_loc > 0).select(
                clamp((end < T_loc).select(end, T_loc) - 1), fx.Int32(0)
            )
            out.append(_ld_vec(cpf4, fx.slice(gk3, (last, g_q, None)), 4, fx.Float32))
            if const_expr(fuse_output):
                for e in range_constexpr(NVT):
                    row = clamp(t0 + w_r0 + e)
                    out.append(_ld_vec(cp8, fx.slice(q3, (row, w_cg, None)), 8, BF))
                for e in range_constexpr(NAV):
                    t, jq = a_pos(e)
                    out.append(
                        _ld_vec(cpa4, fx.slice(a3, (clamp(t0 + t), jq, None)), 4, AQT)
                    )
            if const_expr(rsolve):
                for e in range_constexpr(NAV):
                    t, jq = a_pos(e)
                    out.append(
                        _ld_vec(cpm, fx.slice(m3, (clamp(t0 + t), jq, None)), 4, BF)
                    )
                out += v_regs(chunk)
                out.append(
                    _ld_vec(
                        cpf4,
                        fx.slice(bt3, (chunk * (BT // 4) + b_q, None)),
                        4,
                        fx.Float32,
                    )
                )
            return out

        def tile_store(regs, buf, chunk):
            for e in range_constexpr(NVT):
                fx.ptr_store(
                    fx.Vector(regs[e], (8,), BF),
                    lptr(buf + W_OFF + ((w_r0 + e) * LQ + w_cg * 8) * 2, BF),
                )
            for q in range_constexpr(NVT // 4):
                kv = [fx.Vector(regs[NVT + q * 4 + r], (8,), BF) for r in range(4)]
                row0, cg = k_pos(q, 0)
                for j in range_constexpr(8):
                    fx.ptr_store(
                        fx.Vector.from_elements([kv[r][j] for r in range(4)], dtype=BF),
                        lptr(buf + KT_OFF + ((cg * 8 + j) * LT + row0) * 2, BF),
                    )
            o_ = 2 * NVT
            if const_expr(not rsolve):
                rp, ucg = u_rp()
                uv = [fx.Vector(regs[o_ + r], (8,), BF) for r in range(2)]
                for j in range_constexpr(8):
                    fx.ptr_store(
                        fx.Vector.from_elements([uv[0][j], uv[1][j]], dtype=BF),
                        lptr(buf + U_OFF + ((ucg * 8 + j) * LT + 2 * rp) * 2, BF),
                    )
            g4 = fx.Vector(regs[o_ + NU], (4,), fx.Float32)
            fx.ptr_store(
                fx.Vector.from_elements(
                    [_exp2(g4[p]) for p in range(4)], dtype=fx.Float32
                ),
                lptr(buf + G_OFF + g_q * 16, fx.Float32),
            )
            if const_expr(fuse_output):
                o_ += NU + 1
                for e in range_constexpr(NVT):
                    fx.ptr_store(
                        fx.Vector(regs[o_ + e], (8,), BF),
                        lptr(buf + QG_OFF + ((w_r0 + e) * LQ + w_cg * 8) * 2, BF),
                    )
                o_ += NVT
                for e in range_constexpr(NAV):
                    t, jq = a_pos(e)
                    if const_expr(A_BF):
                        # Compact Aqk: zero the unwritten entries past the diagonal.
                        a4 = fx.Vector(regs[o_ + e], (4,), BF).to(fx.Float32)
                        a4 = fx.Vector.from_elements(
                            [
                                (jq * 4 + p <= t).select(a4[p], fx.Float32(0.0))
                                for p in range(4)
                            ],
                            dtype=fx.Float32,
                        ).to(BF)
                    else:
                        a4 = fx.Vector(regs[o_ + e], (4,), fx.Float32).to(BF)
                    fx.ptr_store(a4, lptr(buf + A_OFF + (t * LT + jq * 4) * 2, BF))
            if const_expr(rsolve):
                # mx[t][j] in the u^T slot; only the blocks on and below the
                # diagonal are read.
                mo = NTR - 1 - MT - NAV
                for e in range_constexpr(NAV):
                    t, jq = a_pos(e)
                    fx.ptr_store(
                        fx.Vector(regs[mo + e], (4,), BF),
                        lptr(buf + U_OFF + (t * LT + jq * 4) * 2, BF),
                    )
                # Masked here rather than at load time: a select on the loaded
                # value would wait for the load in the iteration that issues it.
                # Rows past the end get beta 0, so their (finite) v_new stays finite.
                b4 = fx.Vector(regs[NTR - 1], (4,), fx.Float32)
                if tid < BT // 4:
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [
                                (chunk * BT + b_q * 4 + p < T_loc).select(
                                    b4[p], fx.Float32(0.0)
                                )
                                for p in range(4)
                            ],
                            dtype=fx.Float32,
                        ),
                        lptr(buf + BETA_OFF + b_q * 16, fx.Float32),
                    )

        NTR = (
            2 * NVT
            + NU
            + 1
            + (NVT + NAV if fuse_output else 0)
            + (NAV + MT + 1 if rsolve else 0)
        )
        st0 = []
        for mt in range_constexpr(NS):
            if const_expr(use_h0):
                h03 = _bview(h0, fx.Int64(i_nh) * (V * K), (V, K // 4, 4), (K, 4, 1))
                st0.append(
                    _ld_vec(
                        cpf4, fx.slice(h03, (col, mt * 4 + l4, None)), 4, fx.Float32
                    )
                )
            else:
                st0.append(fx.Vector.filled(4, 0.0, fx.Float32))

        hs_v = _bview(hs, None, (_EXTENT, 8), (8, 1))
        vn3 = _bview(vn, vn_base + fx.Int64(i_v * bv), (_EXTENT, bv // 8, 8), (V, 8, 1))
        o3 = _bview(
            o,
            (bos_s * H + fx.Int64(h)) * V + fx.Int64(i_v * bv),
            (_EXTENT, bv // 8, 8),
            (H * V, 8, 1),
        )

        def store_rows(view, chunk, sbuf, off):
            """b128 stores of a staged ``[t][c]`` tile's valid rows."""
            for e in range_constexpr(NVV):
                v = e * NTH + tid
                t = v // (bv // 8)
                cq = v % (bv // 8)
                row = chunk * BT + t
                val = lload(sbuf + off + (t * LV + cq * 8) * 2, 8)
                if row < T_loc:
                    frag = fx.make_rmem_tensor(8, BF)
                    frag.store(val)
                    fx.copy(cp8, frag, fx.slice(view, (row, cq, None)))

        def flush(chunk, sbuf, pred):
            """Global stores of ``chunk``'s staged outputs."""
            if pred:
                if const_expr(fuse_output):
                    store_rows(o3, chunk, sbuf, OS_OFF)
                if const_expr(not fuse_output or save_state):
                    hbase = (fx.Int64(boh + chunk) * H + fx.Int64(h)) * (
                        V * K
                    ) + fx.Int64(i_v * bv * K)
                    for e in range_constexpr(NHV):
                        v = e * NTH + tid
                        c = v // (K // 8)
                        kq = v % (K // 8)
                        frag = fx.make_rmem_tensor(8, BF)
                        frag.store(lload(sbuf + HS_OFF + (c * LH + kq * 8) * 2, 8))
                        fx.copy(
                            cp8,
                            frag,
                            fx.slice(hs_v, ((hbase + c * K + kq * 8) // 8, None)),
                        )
                    store_rows(vn3, chunk, sbuf, VS_OFF)

        tr0 = tile_regs(fx.Int32(0))
        if const_expr(single):
            init = st0 + tr0
        else:
            tile_store(tr0, 0, fx.Int32(0))
            gpu.barrier()
            init = st0 + tile_regs(fx.Int32(1))
        # rsolve: v stays in registers, one chunk behind the staged tiles.
        NVR = MT if rsolve else 0
        if const_expr(rsolve):
            init = init + tr0[NTR - 1 - MT : NTR - 1]
            # B operand of v @ I: the C layout of v from its A layout.
            eye = (
                fx.Vector.from_elements(
                    [
                        (l4 * 4 + j == l16).select(fx.Float32(1.0), fx.Float32(0.0))
                        for j in range(4)
                    ],
                    dtype=fx.Float32,
                )
                .to(BF)
                .bitcast(I16)
            )
        # Per-lane A-operand offsets within a buffer: [t][k] (w, qg),
        # kg^T[k][t] and Aqk[t][j].
        a_w = (l16 * LQ + l4 * 4) * 2
        a_k = KT_OFF + (l16 * LT + l4 * 4) * 2
        a_a = A_OFF + (l16 * LT + l4 * 4) * 2 if fuse_output else 0

        for i, s in range(0, NT, 1, init=init):
            it = fx.Int32(i)
            st = [fx.Vector(s[j], (4,), fx.Float32) for j in range_constexpr(NS)]
            tr = list(s[NS : NS + NTR])
            if const_expr(single):
                buf = 0
                tile_store(tr, buf, it)
                gpu.barrier()
            else:
                buf = (it % 2) * BUF
                nbuf = BUF - buf
            uf = []
            if const_expr(rsolve):
                for mt in range_constexpr(MT):
                    v4c = fx.Vector(
                        rocdl.mfma_f32_16x16x16bf16_1k(
                            TT.f32x4,
                            [
                                fx.Vector(s[NS + NTR + mt], (4,), BF).bitcast(I16),
                                eye,
                                fx.Vector.filled(4, 0.0, fx.Float32),
                                0,
                                0,
                                0,
                            ],
                        )
                    )
                    uf += [v4c[p] for p in range(4)]
            else:
                for mt in range_constexpr(MT):
                    u4 = lload(buf + U_OFF + (cl * LT + mt * 16 + l4 * 4) * 2, 4)
                    uf += [u4[p].to(fx.Float32) for p in range(4)]
            gke = [
                lload(buf + G_OFF + (mt * 16 + l4 * 4) * 4, 4, fx.Float32)
                for mt in range_constexpr(NS)
            ]

            # The state entering this chunk in bf16: the B operand of w @ h
            # (and qg @ h), and the snapshot.
            sb = [st[mt].to(BF) for mt in range_constexpr(NS)]
            if const_expr(not fuse_output):
                for mt in range_constexpr(NS):
                    fx.ptr_store(
                        sb[mt],
                        lptr(buf + HS_OFF + (cl * LH + mt * 16 + l4 * 4) * 2, BF),
                    )
            if const_expr(not single):
                flush(it - 1, nbuf, it > 0)
            if const_expr(not save_state):
                tile_store(tr, nbuf, it + 1)
                nxt = tile_regs(it + 2)
            if const_expr(rsolve):
                nxt = nxt + tr[NTR - 1 - MT : NTR - 1]

            # v_new = u - w @ h
            acc = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(MT)]
            for ks in range_constexpr(NS):
                b_op = sb[ks].bitcast(I16)
                for mt in range_constexpr(MT):
                    a_op = lload4(buf + a_w + (mt * 16 * LQ + ks * 16) * 2)
                    acc[mt] = fx.Vector(
                        rocdl.mfma_f32_16x16x16bf16_1k(
                            TT.f32x4, [a_op, b_op, acc[mt], 0, 0, 0]
                        )
                    )
            gated = []
            t0 = it * BT
            mc = []
            if const_expr(rsolve):
                # A operands of the mx blocks, row block major, J <= I.
                for bi in range_constexpr(MT):
                    for bj in range_constexpr(bi + 1):
                        mc.append(
                            lload4(
                                buf
                                + U_OFF
                                + ((bi * 16 + l16) * LT + bj * 16 + l4 * 4) * 2
                            )
                        )
            if const_expr(rsolve == 2):
                # r = beta v - w @ h, rounded once; rows past the end are zeroed
                # (their mx rows are row 0's, partly unwritten).
                b4s = [
                    lload(buf + BETA_OFF + (mt * 16 + l4 * 4) * 4, 4, fx.Float32)
                    for mt in range_constexpr(MT)
                ]
                rbs = []
                for mt in range_constexpr(MT):
                    rbs.append(
                        fx.Vector.from_elements(
                            [
                                (t0 + mt * 16 + l4 * 4 + p < T_loc).select(
                                    uf[mt * 4 + p] * b4s[mt][p] - acc[mt][p],
                                    fx.Float32(0.0),
                                )
                                for p in range(4)
                            ],
                            dtype=fx.Float32,
                        )
                        .to(BF)
                        .bitcast(I16)
                    )
                for mt in range_constexpr(MT):
                    xs = fx.Vector.filled(4, 0.0, fx.Float32)
                    for jb in range_constexpr(mt + 1):
                        xs = fx.Vector(
                            rocdl.mfma_f32_16x16x16bf16_1k(
                                TT.f32x4,
                                [mc[mt * (mt + 1) // 2 + jb], rbs[jb], xs, 0, 0, 0],
                            )
                        )
                    vals = []
                    for p in range_constexpr(4):
                        row = t0 + mt * 16 + l4 * 4 + p
                        if const_expr(not fuse_output):
                            fx.ptr_store(
                                xs[p].to(BF),
                                lptr(
                                    buf
                                    + VS_OFF
                                    + ((mt * 16 + l4 * 4 + p) * LV + cl) * 2,
                                    BF,
                                ),
                            )
                        vals.append((row < T_loc).select(xs[p], fx.Float32(0.0)))
                    gated.append(
                        fx.Vector.from_elements(vals, dtype=fx.Float32)
                        .to(BF)
                        .bitcast(I16)
                    )
            if const_expr(rsolve == 1):
                # Block I: r_I = beta v - (w @ h)_I, then
                # v_new_I = X_II (r_I - sum_{J < I} L_IJ v_new_J); mx holds -L_IJ.
                b4s = [
                    lload(buf + BETA_OFF + (mt * 16 + l4 * 4) * 4, 4, fx.Float32)
                    for mt in range_constexpr(MT)
                ]
                for mt in range_constexpr(MT):
                    rr = fx.Vector.from_elements(
                        [uf[mt * 4 + p] * b4s[mt][p] - acc[mt][p] for p in range(4)],
                        dtype=fx.Float32,
                    )
                    for jb in range_constexpr(mt):
                        rr = fx.Vector(
                            rocdl.mfma_f32_16x16x16bf16_1k(
                                TT.f32x4,
                                [mc[mt * (mt + 1) // 2 + jb], gated[jb], rr, 0, 0, 0],
                            )
                        )
                    # Rows past the end read row 0's mx, whose upper blocks are
                    # unwritten: zero them before X_II mixes them into valid rows.
                    rr = fx.Vector.from_elements(
                        [
                            (t0 + mt * 16 + l4 * 4 + p < T_loc).select(
                                rr[p], fx.Float32(0.0)
                            )
                            for p in range(4)
                        ],
                        dtype=fx.Float32,
                    )
                    xs = fx.Vector(
                        rocdl.mfma_f32_16x16x16bf16_1k(
                            TT.f32x4,
                            [
                                mc[mt * (mt + 1) // 2 + mt],
                                rr.to(BF).bitcast(I16),
                                fx.Vector.filled(4, 0.0, fx.Float32),
                                0,
                                0,
                                0,
                            ],
                        )
                    )
                    vals = []
                    for p in range_constexpr(4):
                        row = t0 + mt * 16 + l4 * 4 + p
                        if const_expr(not fuse_output):
                            fx.ptr_store(
                                xs[p].to(BF),
                                lptr(
                                    buf
                                    + VS_OFF
                                    + ((mt * 16 + l4 * 4 + p) * LV + cl) * 2,
                                    BF,
                                ),
                            )
                        vals.append((row < T_loc).select(xs[p], fx.Float32(0.0)))
                    gated.append(
                        fx.Vector.from_elements(vals, dtype=fx.Float32)
                        .to(BF)
                        .bitcast(I16)
                    )
            for mt in range_constexpr(0 if rsolve else MT):
                vals = []
                for p in range_constexpr(4):
                    row = t0 + mt * 16 + l4 * 4 + p
                    x = uf[mt * 4 + p] - acc[mt][p]
                    if const_expr(not fuse_output):
                        fx.ptr_store(
                            x.to(BF),
                            lptr(
                                buf + VS_OFF + ((mt * 16 + l4 * 4 + p) * LV + cl) * 2,
                                BF,
                            ),
                        )
                    vals.append((row < T_loc).select(x, fx.Float32(0.0)))
                gated.append(
                    fx.Vector.from_elements(vals, dtype=fx.Float32).to(BF).bitcast(I16)
                )

            if const_expr(save_state):
                # Finish w/u reads before publishing h/v_new there.
                gpu.barrier()
                if const_expr(single):
                    nxt = tile_regs(it + 1)
                else:
                    tile_store(tr, nbuf, it + 1)
                    nxt = tile_regs(it + 2)
                for mt in range_constexpr(NS):
                    fx.ptr_store(
                        sb[mt],
                        lptr(buf + HS_OFF + (cl * LH + mt * 16 + l4 * 4) * 2, BF),
                    )
                for mt in range_constexpr(MT):
                    v4 = gated[mt].bitcast(BF)
                    for p in range_constexpr(4):
                        fx.ptr_store(
                            v4[p],
                            lptr(
                                buf + VS_OFF + ((mt * 16 + l4 * 4 + p) * LV + cl) * 2,
                                BF,
                            ),
                        )

            # out_part is traced within this iteration of the loop body, so
            # binding loop variables late is intended (B023).
            def out_part():
                # o = scale * qg @ h + Aqk @ v_new (compile_output's order).
                for mt in range_constexpr(MT):
                    acc_h = fx.Vector.filled(4, 0.0, fx.Float32)
                    for ks in range_constexpr(NS):
                        a_op = lload4(
                            buf  # noqa: B023
                            + QG_OFF
                            + a_w
                            + (mt * 16 * LQ + ks * 16) * 2
                        )
                        acc_h = fx.Vector(
                            rocdl.mfma_f32_16x16x16bf16_1k(
                                TT.f32x4,
                                [
                                    a_op,
                                    sb[ks].bitcast(I16),  # noqa: B023
                                    acc_h,
                                    0,
                                    0,
                                    0,
                                ],
                            )
                        )
                    acc_v = fx.Vector.filled(4, 0.0, fx.Float32)
                    for js in range_constexpr(MT):
                        a_op = lload4(
                            buf + a_a + (mt * 16 * LT + js * 16) * 2  # noqa: B023
                        )
                        acc_v = fx.Vector(
                            rocdl.mfma_f32_16x16x16bf16_1k(
                                TT.f32x4,
                                [a_op, gated[js], acc_v, 0, 0, 0],  # noqa: B023
                            )
                        )
                    for p in range_constexpr(4):
                        fx.ptr_store(
                            (acc_h[p] * scale + acc_v[p]).to(BF),
                            lptr(
                                buf  # noqa: B023
                                + OS_OFF
                                + ((mt * 16 + l4 * 4 + p) * LV + cl) * 2,
                                BF,
                            ),
                        )

            # h = h * exp2(gk_last) + kg^T @ v_new
            acc2 = [st[mt] * gke[mt] for mt in range_constexpr(NS)]
            for ks in range_constexpr(MT):
                for mt in range_constexpr(NS):
                    a_op = lload4(buf + a_k + (mt * 16 * LT + ks * 16) * 2)
                    acc2[mt] = fx.Vector(
                        rocdl.mfma_f32_16x16x16bf16_1k(
                            TT.f32x4, [a_op, gated[ks], acc2[mt], 0, 0, 0]
                        )
                    )
            # The output products come after the state update, off the serial
            # chain (kernel trace H96 T8192: 585 -> 547 us).
            if const_expr(fuse_output):
                out_part()
            gpu.barrier()
            if const_expr(single):
                flush(it, buf, True)
                # All waves must retire the snapshot reads before w/u
                # overwrite those addresses in the next iteration.
                gpu.barrier()
            res = yield acc2 + nxt
        if const_expr(not single):
            last_c = NT - 1
            flush(last_c, (last_c % 2) * BUF, NT > 0)
        if const_expr(store_fs):
            fin = _results(res, NS + NTR + NVR)[:NS]
            fs3 = _bview(fs, fx.Int64(i_nh) * (V * K), (V, K // 4, 4), (K, 4, 1))
            for mt in range_constexpr(NS):
                frag = fx.make_rmem_tensor(4, fx.Float32)
                frag.store(fx.Vector(fin[mt], (4,), fx.Float32))
                fx.copy(cpf4, frag, fx.slice(fs3, (col, mt * 4 + l4, None)))

    @flyc.jit
    def launch(
        kg: fx.Tensor,
        w: fx.Tensor,
        u: fx.Tensor,
        gk: fx.Tensor,
        qg: fx.Tensor,
        Aqk: fx.Tensor,
        h0: fx.Tensor,
        hs: fx.Tensor,
        vn: fx.Tensor,
        o: fx.Tensor,
        fs: fx.Tensor,
        bt: fx.Tensor,
        mx: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            kg, w, u, gk, qg, Aqk, h0, hs, vn, o, fs, bt, mx, cu, co, T, scale
        ).launch(grid=(NV, NBH, 1), block=(NTH, 1, 1), stream=stream)

    return launch


@functools.cache
def compile_recurrence16(
    H: int,
    use_h0: bool,
    store_fs: bool,
    varlen: bool = False,
    bv: int = 64,
    num_xcds: int = 8,
    nbuf: int = 2,
    ab: bool = False,
    lds_pf: bool = True,
):
    """``compile_recurrence`` (fused output) with the state advanced every 16
    tokens, on the ``rsolve=3`` intra's outputs.

    Per 16-token tile ``I`` of a chunk, with ``h`` the state entering it:
    ``v_new_I = (I + L_II)^-1 (beta v_I - w_I @ h)``,
    ``o_I = scale * qg_I @ h + Aqk_II @ v_new_I`` and
    ``h <- h * exp2(gk_I) + kg_I^T @ v_new_I``, where ``w`` / ``qg`` are
    decayed from the tile's start, ``kg`` to its last valid row, ``gk`` holds
    the tile's total (log2) on that row, and ``mx`` / ``Aqk`` hold only the
    diagonal 16x16 blocks, head-major ``[B * H, T, 16]`` (``compile_intra16``).
    No block below the diagonal is formed.

    ``nbuf=1`` stages one chunk's tiles in LDS instead of two (a second
    barrier per chunk), so two workgroups fit on a CU. ``lds_pf`` loads a
    16-token tile's LDS operands during the previous tile's MFMAs.

    Launch as ``compile_recurrence`` (``hs`` / ``vn`` unused).

    ``ab`` (varlen, the affine route's segments as sequences) writes each
    segment's map ``h_out = A h_in + B`` instead of ``o``, as
    ``compile_seg_rec("ab")``: ``B`` from ``h = 0`` into ``fs`` (fp32
    ``[V, K]``), ``A`` from ``h = I`` with ``v = 0`` into ``hs`` (bf16,
    row-major ``[K, K]``), row ``seg * H + h``.
    """
    from flydsl.compiler.protocol import dsl_size_of
    from flydsl.expr import rocdl
    from flydsl.expr.typing import T as TT

    assert bv in (16, 32, 64), bv
    assert not ab or (varlen and not use_h0 and not store_fs and V == K)
    NV = V // bv
    NW = bv // 16  # waves; each owns 16 V columns
    NTH = 64 * NW
    NVT = BT * (K // 8) // NTH  # 16-byte vectors per thread of a [64, 128] bf16 tile
    NAD = BT * 16 // 4 // NTH  # 4-element vectors per thread of the diagonal blocks
    MT = BT // 16  # token tiles
    NS = K // 16  # state tiles (K rows) per wave
    NG = MT * K // 4  # 4-element vectors of the tile decays
    NGT = (NG + NTH - 1) // NTH
    LQ = K + 8  # [t][k] row stride (bf16) of w / qg
    LT = BT + 8  # kg^T[k][t] row stride (bf16)
    LD = 16 + 8  # [t][j] row stride (bf16) of the diagonal blocks
    LV = bv + 8  # [t][c] staging row stride (bf16) of o
    W_OFF = 0
    KT_OFF = W_OFF + BT * LQ * 2
    MX_OFF = KT_OFF + K * LT * 2
    G_OFF = MX_OFF + BT * LD * 2  # exp2(gk_I)[I][k], fp32
    BETA_OFF = G_OFF + MT * K * 4  # beta[t], fp32
    AD_OFF = BETA_OFF + BT * 4
    QG_OFF = AD_OFF + BT * LD * 2
    OS_OFF = QG_OFF + BT * LQ * 2
    BUF = AD_OFF if ab else OS_OFF + BT * LV * 2
    assert nbuf in (1, 2), nbuf
    assert nbuf * BUF <= 160 * 1024, BUF
    NVV = BT * bv // 8 // NTH  # b128 o stores per thread
    NQA = 0 if ab else NVT + NAD  # qg / Aqk_II vectors (output only)
    NTR = 2 * NVT + NGT + NAD + NQA + MT + 1
    NST = 2 * NS if ab else NS  # carried state vectors (ab: B run, A run)
    BF = fx.BFloat16
    I16 = fx.Int16

    @fx.struct
    class Smem:
        buf: fx.Array[fx.Int32, nbuf * BUF // 4, 16]

    @flyc.kernel(
        name="kda_fwd_seg_ab16_flydsl" if ab else "kda_fwd_recurrence16_flydsl"
    )
    def kernel(
        kg: fx.Tensor,
        w: fx.Tensor,
        u: fx.Tensor,
        gk: fx.Tensor,
        qg: fx.Tensor,
        Aqk: fx.Tensor,
        h0: fx.Tensor,
        hs: fx.Tensor,
        vn: fx.Tensor,
        o: fx.Tensor,
        fs: fx.Tensor,
        bt: fx.Tensor,
        mx: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
    ):
        n_pid = fx.Int32(fx.grid_dim.y) * NV
        pid = fx.Int32(fx.block_idx.y) * NV + fx.Int32(fx.block_idx.x)
        per_xcd = (n_pid + (num_xcds - 1)) // num_xcds
        tall = n_pid % num_xcds
        tall = (tall == 0).select(fx.Int32(num_xcds), tall)
        xcd = pid % num_xcds
        local = pid // num_xcds
        pid = (xcd < tall).select(
            xcd * per_xcd + local,
            tall * per_xcd + (xcd - tall) * (per_xcd - 1) + local,
        )
        i_v = pid % NV
        i_nh = pid // NV
        n = i_nh // H
        h = i_nh % H
        tid = fx.thread_idx.x
        wid = tid // 64
        lane = tid % 64
        l16 = lane % 16
        l4 = lane // 16
        if const_expr(varlen):
            cu_v = _flat(cu, None)
            bos = ldg_i32(cu_v, n)
            T_loc = ldg_i32(cu_v, n + 1) - bos
        else:
            bos = n * T
            T_loc = T
        NT = (T_loc + (BT - 1)) // BT
        bos_s = fx.Int64((T_loc > 0).select(bos, fx.Int32(0)))
        cl = wid * 16 + l16
        col = i_v * bv + cl

        lds = fx.SharedAllocator().allocate(Smem).peek()
        lds_base = fx.recast_iter(fx.Uint8, lds.buf.ptr)

        def lptr(byte_off, ty):
            p = fx.add_offset(lds_base, fx.make_int_tuple(byte_off))
            pty = fx.PointerType.get(
                ty.ir_type, fx.AddressSpace.Shared, dsl_size_of(ty)
            )
            return fx.recast_iter(pty, p)

        def lload(byte_off, n_, ty=BF):
            return fx.Vector(
                fx.ptr_load(lptr(byte_off, ty), result_type=fx.Vector.make_type(n_, ty))
            )

        def lload4(byte_off):
            return lload(byte_off, 4).bitcast(I16)

        def clamp(row):
            return (row < T_loc).select(row, fx.Int32(0))

        def mfma(a, b, c):
            return fx.Vector(
                rocdl.mfma_f32_16x16x16bf16_1k(TT.f32x4, [a, b, c, 0, 0, 0])
            )

        def zeros4():
            return fx.Vector.filled(4, 0.0, fx.Float32)

        cp8 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), BF)
        cpf4 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
        cpm = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), BF)
        tok_base = (bos_s * H + fx.Int64(h)) * K
        w3 = _bview(w, tok_base, (_EXTENT, K // 8, 8), (H * K, 8, 1))
        k3 = _bview(kg, tok_base, (_EXTENT, K // 8, 8), (H * K, 8, 1))
        q3 = _bview(qg, tok_base, (_EXTENT, K // 8, 8), (H * K, 8, 1))
        gk3 = _bview(gk, tok_base, (_EXTENT, K // 4, 4), (H * K, 4, 1))
        # Head-major [B * H, T, 16] diagonal blocks.
        dg_base = (
            (fx.Int64(h) * fx.Int64(T) + bos_s)
            if varlen
            else fx.Int64(i_nh) * fx.Int64(T)
        ) * 16
        a3 = _bview(Aqk, dg_base, (_EXTENT, 4, 4), (16, 4, 1))
        m3 = _bview(mx, dg_base, (_EXTENT, 4, 4), (16, 4, 1))
        bt_row = (fx.Int64(i_nh) if not varlen else fx.Int64(h)) * fx.Int64(T + BT)
        bt3 = _bview(bt, bt_row + fx.Int64(bos if varlen else 0), (_EXTENT, 4), (4, 1))
        b_q = tid % (BT // 4)
        v4 = _bview(
            u,
            (bos_s * H + fx.Int64(h)) * V + fx.Int64(i_v * bv),
            (_EXTENT, bv // 4, 4),
            (H * V, 4, 1),
        )

        w_cg = tid % (K // 8)
        w_r0 = (tid // (K // 8)) * NVT

        def k_pos(q, r):
            v = q * NTH + tid
            return (v % 16) * 4 + r, v // 16

        def d_pos(e):
            # Diagonal-block vector e: row t, 4-column group jq of its block.
            v = e * NTH + tid
            return v // 4, v % 4

        def g_pos(e):
            v = e * NTH + tid
            gv = v % NG
            return v, gv // (K // 4), gv % (K // 4)

        def diag_regs(src, t0):
            out = []
            for e in range_constexpr(NAD):
                t, jq = d_pos(e)
                out.append(
                    _ld_vec(cpm, fx.slice(src, (clamp(t0 + t), jq, None)), 4, BF)
                )
            return out

        def tile_regs(chunk):
            t0 = chunk * BT
            out = []
            for e in range_constexpr(NVT):
                row = clamp(t0 + w_r0 + e)
                out.append(_ld_vec(cp8, fx.slice(w3, (row, w_cg, None)), 8, BF))
            for q in range_constexpr(NVT // 4):
                for r in range_constexpr(4):
                    row, cg = k_pos(q, r)
                    out.append(
                        _ld_vec(cp8, fx.slice(k3, (clamp(t0 + row), cg, None)), 8, BF)
                    )
            for e in range_constexpr(NGT):
                _, gi, gq = g_pos(e)
                te = t0 + gi * 16 + 15
                te = (te < T_loc).select(te, T_loc - 1)
                te = (te > 0).select(te, fx.Int32(0))
                out.append(_ld_vec(cpf4, fx.slice(gk3, (te, gq, None)), 4, fx.Float32))
            if const_expr(not ab):
                for e in range_constexpr(NVT):
                    row = clamp(t0 + w_r0 + e)
                    out.append(_ld_vec(cp8, fx.slice(q3, (row, w_cg, None)), 8, BF))
                out += diag_regs(a3, t0)
            out += diag_regs(m3, t0)
            for mt in range_constexpr(MT):
                out.append(
                    _ld_vec(
                        cpm,
                        fx.slice(v4, (clamp(t0 + mt * 16 + l16), wid * 4 + l4, None)),
                        4,
                        BF,
                    )
                )
            out.append(
                _ld_vec(
                    cpf4, fx.slice(bt3, (chunk * (BT // 4) + b_q, None)), 4, fx.Float32
                )
            )
            return out

        def tile_store(regs, buf, chunk):
            for e in range_constexpr(NVT):
                fx.ptr_store(
                    fx.Vector(regs[e], (8,), BF),
                    lptr(buf + W_OFF + ((w_r0 + e) * LQ + w_cg * 8) * 2, BF),
                )
            for q in range_constexpr(NVT // 4):
                kv = [fx.Vector(regs[NVT + q * 4 + r], (8,), BF) for r in range(4)]
                row0, cg = k_pos(q, 0)
                for j in range_constexpr(8):
                    fx.ptr_store(
                        fx.Vector.from_elements([kv[r][j] for r in range(4)], dtype=BF),
                        lptr(buf + KT_OFF + ((cg * 8 + j) * LT + row0) * 2, BF),
                    )
            o_ = 2 * NVT
            for e in range_constexpr(NGT):
                v, gi, gq = g_pos(e)
                g4 = fx.Vector(regs[o_ + e], (4,), fx.Float32)
                # Tiles starting past the end keep the state.
                live = chunk * BT + gi * 16 < T_loc
                dec = fx.Vector.from_elements(
                    [live.select(_exp2(g4[p]), fx.Float32(1.0)) for p in range(4)],
                    dtype=fx.Float32,
                )
                if const_expr(NGT * NTH == NG):
                    fx.ptr_store(
                        dec, lptr(buf + G_OFF + (gi * K + gq * 4) * 4, fx.Float32)
                    )
                else:
                    if v < NG:
                        fx.ptr_store(
                            dec, lptr(buf + G_OFF + (gi * K + gq * 4) * 4, fx.Float32)
                        )
            o_ += NGT
            if const_expr(not ab):
                for e in range_constexpr(NVT):
                    fx.ptr_store(
                        fx.Vector(regs[o_ + e], (8,), BF),
                        lptr(buf + QG_OFF + ((w_r0 + e) * LQ + w_cg * 8) * 2, BF),
                    )
                o_ += NVT
                for e in range_constexpr(NAD):
                    t, jq = d_pos(e)
                    # Aqk_II: zero the unwritten entries past the diagonal.
                    a4 = fx.Vector(regs[o_ + e], (4,), BF).to(fx.Float32)
                    a4 = fx.Vector.from_elements(
                        [
                            (jq * 4 + p <= t % 16).select(a4[p], fx.Float32(0.0))
                            for p in range(4)
                        ],
                        dtype=fx.Float32,
                    ).to(BF)
                    fx.ptr_store(a4, lptr(buf + AD_OFF + (t * LD + jq * 4) * 2, BF))
                o_ += NAD
            for e in range_constexpr(NAD):
                t, jq = d_pos(e)
                fx.ptr_store(
                    fx.Vector(regs[o_ + e], (4,), BF),
                    lptr(buf + MX_OFF + (t * LD + jq * 4) * 2, BF),
                )
            b4 = fx.Vector(regs[NTR - 1], (4,), fx.Float32)
            if tid < BT // 4:
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [
                            (chunk * BT + b_q * 4 + p < T_loc).select(
                                b4[p], fx.Float32(0.0)
                            )
                            for p in range(4)
                        ],
                        dtype=fx.Float32,
                    ),
                    lptr(buf + BETA_OFF + b_q * 16, fx.Float32),
                )

        st0 = []
        for mt in range_constexpr(NS):
            if const_expr(use_h0):
                h03 = _bview(h0, fx.Int64(i_nh) * (V * K), (V, K // 4, 4), (K, 4, 1))
                st0.append(
                    _ld_vec(
                        cpf4, fx.slice(h03, (col, mt * 4 + l4, None)), 4, fx.Float32
                    )
                )
            else:
                st0.append(zeros4())
        if const_expr(ab):
            # The A run starts from the identity: column col, rows mt * 16 + l4 * 4 + p.
            for mt in range_constexpr(NS):
                st0.append(
                    fx.Vector.from_elements(
                        [
                            (fx.Int32(mt * 16 + p) + l4 * 4 == col).select(
                                fx.Float32(1.0), fx.Float32(0.0)
                            )
                            for p in range(4)
                        ],
                        dtype=fx.Float32,
                    )
                )

        if const_expr(not ab):
            o3 = _bview(
                o,
                (bos_s * H + fx.Int64(h)) * V + fx.Int64(i_v * bv),
                (_EXTENT, bv // 8, 8),
                (H * V, 8, 1),
            )

        def flush(chunk, sbuf, pred):
            if const_expr(not ab):  # noqa: SIM102 (compile-time vs runtime branch)
                if pred:
                    for e in range_constexpr(NVV):
                        v = e * NTH + tid
                        t = v // (bv // 8)
                        cq = v % (bv // 8)
                        row = chunk * BT + t
                        val = lload(sbuf + OS_OFF + (t * LV + cq * 8) * 2, 8)
                        if row < T_loc:
                            frag = fx.make_rmem_tensor(8, BF)
                            frag.store(val)
                            fx.copy(cp8, frag, fx.slice(o3, (row, cq, None)))

        tr0 = tile_regs(fx.Int32(0))
        tile_store(tr0, 0, fx.Int32(0))
        gpu.barrier()
        # v stays in registers, one chunk behind the staged tiles.
        init = st0 + tile_regs(fx.Int32(1)) + tr0[NTR - 1 - MT : NTR - 1]
        eye = (
            fx.Vector.from_elements(
                [
                    (l4 * 4 + j == l16).select(fx.Float32(1.0), fx.Float32(0.0))
                    for j in range(4)
                ],
                dtype=fx.Float32,
            )
            .to(BF)
            .bitcast(I16)
        )
        a_w = (l16 * LQ + l4 * 4) * 2
        a_k = KT_OFF + (l16 * LT + l4 * 4) * 2
        a_d = (l16 * LD + l4 * 4) * 2

        def frags(buf, ti):
            """Tile ti's LDS operands, loaded ahead of their MFMAs."""
            f = {
                "w": [
                    lload4(buf + a_w + (ti * 16 * LQ + ks * 16) * 2)
                    for ks in range_constexpr(NS)
                ],
                "b4": lload(buf + BETA_OFF + (ti * 16 + l4 * 4) * 4, 4, fx.Float32),
                "mx": lload4(buf + MX_OFF + a_d + ti * 16 * LD * 2),
                "kt": [
                    lload4(buf + a_k + (mt * 16 * LT + ti * 16) * 2)
                    for mt in range_constexpr(NS)
                ],
                "dec": [
                    lload(buf + G_OFF + (ti * K + mt * 16 + l4 * 4) * 4, 4, fx.Float32)
                    for mt in range_constexpr(NS)
                ],
            }
            if const_expr(not ab):
                f["qg"] = [
                    lload4(buf + QG_OFF + a_w + (ti * 16 * LQ + ks * 16) * 2)
                    for ks in range_constexpr(NS)
                ]
                f["ad"] = lload4(buf + AD_OFF + a_d + ti * 16 * LD * 2)
            return f

        def solve(f, t0, ti, s_, v_):
            """v_new_I (bf16, masked) of the run with state ``s_``; ``v_`` None
            for the A run (v = 0)."""
            sb = [_pk_bf16x4(s_[ks]) for ks in range_constexpr(NS)]
            acc = zeros4()
            for ks in range_constexpr(NS):
                acc = mfma(f["w"][ks], sb[ks], acc)
            b4 = f["b4"]
            # Rows past the end read row 0's tiles: zero them before
            # (I + L_II)^-1 mixes them into valid rows.
            rr = fx.Vector.from_elements(
                [
                    (t0 + ti * 16 + l4 * 4 + p < T_loc).select(
                        (
                            (v_[p] * b4[p] - acc[p])
                            if const_expr(v_ is not None)
                            else -acc[p]
                        ),
                        fx.Float32(0.0),
                    )
                    for p in range(4)
                ],
                dtype=fx.Float32,
            )
            xs = mfma(
                f["mx"],
                _pk_bf16x4(rr),
                zeros4(),
            )
            gated = _pk_bf16x4(
                fx.Vector.from_elements(
                    [
                        (t0 + ti * 16 + l4 * 4 + p < T_loc).select(
                            xs[p], fx.Float32(0.0)
                        )
                        for p in range(4)
                    ],
                    dtype=fx.Float32,
                )
            )
            return sb, gated

        def advance(f, s_, gated):
            # h = h * exp2(gk_I) + kg_I^T @ v_new_I
            for mt in range_constexpr(NS):
                s_[mt] = mfma(f["kt"][mt], gated, s_[mt] * f["dec"][mt])

        for i, s in range(0, NT, 1, init=init):
            it = fx.Int32(i)
            st = [fx.Vector(s[j], (4,), fx.Float32) for j in range_constexpr(NS)]
            sa = [
                fx.Vector(s[NS + j], (4,), fx.Float32)
                for j in range_constexpr(NST - NS)
            ]
            tr = list(s[NST : NST + NTR])
            vf = [
                mfma(fx.Vector(s[NST + NTR + mt], (4,), BF).bitcast(I16), eye, zeros4())
                for mt in range_constexpr(MT)
            ]
            if const_expr(nbuf == 2):
                buf = (it % 2) * BUF
                obuf = BUF - buf
                flush(it - 1, obuf, it > 0)
                tile_store(tr, obuf, it + 1)
                nxt = tile_regs(it + 2) + tr[NTR - 1 - MT : NTR - 1]
            else:
                buf = 0
            t0 = it * BT
            fr = frags(buf, 0)
            for ti in range_constexpr(MT):
                f = fr if const_expr(lds_pf or ti == 0) else frags(buf, ti)
                if const_expr(lds_pf and ti + 1 < MT):
                    fr = frags(buf, ti + 1)
                sb, gated = solve(f, t0, ti, st, vf[ti])
                if const_expr(ab):
                    _, gated_a = solve(f, t0, ti, sa, None)
                advance(f, st, gated)
                if const_expr(ab):
                    advance(f, sa, gated_a)
                else:
                    # o_I = scale * qg_I @ h + Aqk_II @ v_new_I
                    acc_h = zeros4()
                    for ks in range_constexpr(NS):
                        acc_h = mfma(f["qg"][ks], sb[ks], acc_h)
                    acc_v = mfma(f["ad"], gated, zeros4())
                    for p in range_constexpr(4):
                        fx.ptr_store(
                            (acc_h[p] * scale + acc_v[p]).to(BF),
                            lptr(
                                buf + OS_OFF + ((ti * 16 + l4 * 4 + p) * LV + cl) * 2,
                                BF,
                            ),
                        )
            gpu.barrier()
            if const_expr(nbuf == 1):
                flush(it, 0, True)
                tile_store(tr, 0, it + 1)
                nxt = tile_regs(it + 2) + tr[NTR - 1 - MT : NTR - 1]
                gpu.barrier()
            res = yield st + sa + nxt
        if const_expr(nbuf == 2):
            last_c = NT - 1
            flush(last_c, (last_c % 2) * BUF, NT > 0)
        if const_expr(store_fs or ab):
            fin = _results(res, NST + NTR + MT)[:NST]
            fs3 = _bview(fs, fx.Int64(i_nh) * (V * K), (V, K // 4, 4), (K, 4, 1))
            for mt in range_constexpr(NS):
                frag = fx.make_rmem_tensor(4, fx.Float32)
                frag.store(fx.Vector(fin[mt], (4,), fx.Float32))
                fx.copy(cpf4, frag, fx.slice(fs3, (col, mt * 4 + l4, None)))
        if const_expr(ab):
            # A row-major [K][K] bf16: lane holds rows mt * 16 + l4 * 4 + p of column col.
            a_v = _bview(hs, fx.Int64(i_nh) * (K * K), (_EXTENT, 1), (1, 1))
            cpb = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), BF)
            for mt in range_constexpr(NS):
                av = fx.Vector(fin[NS + mt], (4,), fx.Float32)
                for p in range_constexpr(4):
                    frag = fx.make_rmem_tensor(1, BF)
                    frag.store(fx.Vector.from_elements([av[p].to(BF)], dtype=BF))
                    fx.copy(
                        cpb,
                        frag,
                        fx.slice(a_v, ((mt * 16 + l4 * 4 + p) * K + col, None)),
                    )

    @flyc.jit
    def launch(
        kg: fx.Tensor,
        w: fx.Tensor,
        u: fx.Tensor,
        gk: fx.Tensor,
        qg: fx.Tensor,
        Aqk: fx.Tensor,
        h0: fx.Tensor,
        hs: fx.Tensor,
        vn: fx.Tensor,
        o: fx.Tensor,
        fs: fx.Tensor,
        bt: fx.Tensor,
        mx: fx.Tensor,
        cu: fx.Tensor,
        co: fx.Tensor,
        T: fx.Int32,
        scale: fx.Float32,
        NBH: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            kg, w, u, gk, qg, Aqk, h0, hs, vn, o, fs, bt, mx, cu, co, T, scale
        ).launch(grid=(NV, NBH, 1), block=(NTH, 1, 1), stream=stream)

    return launch
