# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""LayerNorm forward kernel builders.

LayerNorm(x) = (x - mean) / sqrt(var + eps) * gamma + beta

  - ``build_layernorm_module``: the plain kernel.
  - ``build_fused_add_layernorm_module``: adds a residual first and also
    writes the sum.
  - ``build_layernorm_smoothquant_module`` and
    ``build_fused_add_layernorm_smoothquant_module``: multiply the result by
    a per-column scale and quantize it with one scale per row.

All four are one kernel, ``_build_rows_module``, that computes what the CK
``layernorm2d_fwd`` kernels these replaced computed, the way they did:

  - The thread layout comes from CK's instance table (``_CK_LAYOUTS``): the
    row length picks how many rows a block normalizes, how many threads a row
    takes and how many elements a thread loads at once.
  - The row statistics are Welford's, as in CK's kernels for unquantized
    rows of more than 64 elements. CK's other kernels took the variance as
    ``mean(x*x) - mean**2``, which in fp32 loses the variance of a row whose
    mean is large against its spread; these do not.
  - Rows longer than CK's single-pass kernels are read twice instead of
    being kept in registers.

Started from FlyDSL ``kernels/norm/layernorm_kernel.py`` (commit e19823b8),
whose tile load, store and bf16 conversion helpers remain.

The operands are bare pointers: ``M`` rows of ``N`` contiguous elements and
contiguous ``[N]`` parameters of the input dtype, an fp32 ``[N]`` ``XScale``,
an fp32 ``[M]`` ``YScale`` and, for the quantizing kernels, an ``Output`` of
bytes. As in the CK kernels, each tensor of rows comes with its row stride in
elements, a launch argument. The launch wrappers in
``aiter/ops/flydsl/layernorm.py`` check that. ``N``, the dtype and ``eps``
are compile-time constants.
"""

from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import ReductionOp, T, full
from flydsl.runtime.device import get_rocm_arch

EPS = 1e-5

VEC_WIDTH = 8
WARP_THREADS = 64

# aiter's kernels_common.dtype_to_elem_type returns MLIR types; this kernel
# needs the fx numeric types.
_ELEM_TYPES = {"f16": fx.Float16, "bf16": fx.BFloat16}


def dtype_to_elem_type(dtype_str: str):
    return _ELEM_TYPES[dtype_str]


class RowLayout(NamedTuple):
    """How a block's threads cover rows of one length: ``rows`` rows per
    block, each on ``threads`` threads; a thread takes ``repeat`` tiles of
    ``vec`` elements, tile ``t`` of the row on thread ``t % threads``. With
    ``two_pass`` the thread reads its tiles again to normalize them."""

    rows: int
    threads: int
    repeat: int
    vec: int
    two_pass: bool


# CK's layernorm2d_fwd instances (example/ck_tile/02_layernorm2d/generate.py):
# (longest row, [(rows, threads, repeat, vec), ...]). A row takes the first
# group that holds it and, in the group, the first entry whose ``vec`` divides
# its length.
_CK_LAYOUTS = (
    (64, [(8, 8, 1, 8), (4, 16, 1, 4), (4, 64, 1, 1)]),
    (128, [(4, 16, 1, 8), (4, 64, 1, 2), (4, 64, 2, 1)]),
    (256, [(4, 64, 1, 4), (4, 64, 2, 2), (4, 64, 4, 1)]),
    (512, [(4, 64, 1, 8), (4, 64, 2, 4), (4, 64, 4, 2), (4, 64, 8, 1)]),
    (768, [(4, 64, 3, 4), (4, 64, 6, 2), (4, 64, 12, 1)]),
    (1024, [(2, 128, 1, 8), (2, 128, 2, 4), (2, 128, 4, 2), (1, 256, 4, 1)]),
    (1536, [(4, 64, 3, 8), (2, 128, 3, 4), (1, 256, 3, 2), (1, 256, 6, 1)]),
    (2048, [(1, 256, 1, 8), (1, 256, 2, 4), (1, 256, 4, 2), (1, 256, 8, 1)]),
    (3072, [(1, 128, 3, 8), (1, 256, 3, 4), (1, 256, 6, 2), (1, 1024, 3, 1)]),
    (4096, [(1, 256, 2, 8), (1, 256, 4, 4), (1, 1024, 2, 2), (1, 1024, 4, 1)]),
    (6144, [(1, 256, 3, 8), (1, 512, 3, 4), (1, 1024, 3, 2), (1, 1024, 6, 1)]),
    (8192, [(1, 256, 4, 8), (1, 512, 4, 4), (1, 1024, 4, 2), (1, 1024, 8, 1)]),
)
# CK's two-pass instances for longer rows; ``repeat`` is per chunk of
# ``threads * repeat * vec`` elements.
_CK_TWO_PASS_LAYOUTS = [
    (1, 1024, 1, 8),
    (1, 256, 4, 4),
    (1, 256, 12, 2),
    (1, 1024, 4, 1),
]
# CK has no quantizing kernel for rows over its single-pass limit. Those keep
# the layout this kernel had before it followed CK's table.
_LONG_QUANT_THREADS = 256


def row_layout(N: int, quant: bool) -> RowLayout:
    for max_n, layouts in _CK_LAYOUTS:
        if N <= max_n:
            for rows, threads, repeat, vec in layouts:
                if N % vec == 0:
                    return RowLayout(rows, threads, repeat, vec, False)
    if quant:
        vec = next(v for v in (8, 4, 2, 1) if N % v == 0)
        repeat = -(-(N // vec) // _LONG_QUANT_THREADS)
        return RowLayout(1, _LONG_QUANT_THREADS, repeat, vec, False)
    for rows, threads, repeat, vec in _CK_TWO_PASS_LAYOUTS:
        if N % vec == 0:
            chunks = -(-N // (threads * repeat * vec))
            return RowLayout(rows, threads, repeat * chunks, vec, True)
    raise AssertionError("a vec of 1 divides every N")


def _load_vec(copy_atom, vec_width, elem_dtype, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_width, elem_dtype)
    fx.copy(copy_atom, fx.slice(div_tensor, (None, idx)), r)
    return fx.memref_load_vec(r)


def _store_vec(copy_atom, vec_width, elem_dtype, val, div_tensor, idx):
    r = fx.make_rmem_tensor(vec_width, elem_dtype)
    fx.memref_store_vec(val, r)
    fx.copy(copy_atom, r, fx.slice(div_tensor, (None, idx)))


def _to_elem_vec(dtype_str: str, elem_dtype, use_hw_cvt_bf16: bool, y):
    """Eight fp32 values rounded to the dtype."""
    if const_expr(dtype_str == "bf16"):
        if const_expr(use_hw_cvt_bf16):
            return y.to(elem_dtype)
        u = y.bitcast(fx.Uint32)
        upper = u >> 16
        lsb = upper & 1
        bias = lsb + 0x7FFF
        u_round = y.bitcast(fx.Uint32) + bias
        bf16_bits = u_round >> 16
        even = bf16_bits.shuffle(bf16_bits, [0, 2, 4, 6])
        odd = bf16_bits.shuffle(bf16_bits, [1, 3, 5, 7])
        odd_sh = odd << 16
        packed = even | odd_sh
        return packed.bitcast(elem_dtype)
    return y.to(elem_dtype)


# ── Tiles: ``vec`` elements as a vector, or one element as a scalar ─────────


def _tile_view(buf, width: int):
    """``buf`` in tiles of ``width`` elements; elements themselves for 1."""
    if const_expr(width == 1):
        return buf
    return fx.logical_divide(buf, fx.make_layout(width, 1))


# Elements a view of strided rows can address; the buffers have no record
# bound, so this only sizes the layout.
_ROWS_VIEW_ELEMS = 1 << 30


def _rows_view(ptr, width: int):
    """The elements from ``ptr`` on as a buffer whose tile ``i`` is the
    ``width`` elements starting at element ``i``: rows with a runtime stride
    do not start on a multiple of ``width``."""
    buf = fx.rocdl.make_buffer_tensor(ptr.view(fx.make_layout(_ROWS_VIEW_ELEMS, 1)))
    if const_expr(width == 1):
        return buf
    return fx.make_view(
        fx.get_iter(buf), fx.make_layout((width, _ROWS_VIEW_ELEMS), (1, 1))
    )


def _tile_atom(width: int, elem_bits: int):
    if const_expr(width == 1):
        return None
    copy_op = getattr(fx.rocdl, f"BufferCopy{width * elem_bits}b")
    return fx.make_copy_atom(copy_op(), elem_bits)


def _load_tile(vec: int, elem_dtype, atom, view, idx):
    if const_expr(vec == 1):
        return view[idx]
    return _load_vec(atom, vec, elem_dtype, view, idx)


def _store_tile(vec: int, elem_dtype, atom, val, view, idx):
    if const_expr(vec == 1):
        view[idx] = val
    else:
        _store_vec(atom, vec, elem_dtype, val, view, idx)


def _to_elem_tile(vec: int, dtype_str: str, elem_dtype, use_hw_cvt_bf16: bool, y):
    if const_expr(vec == 1):
        return y.to(elem_dtype)
    if const_expr(vec == VEC_WIDTH or dtype_str != "bf16" or use_hw_cvt_bf16):
        return _to_elem_vec(dtype_str, elem_dtype, use_hw_cvt_bf16, y)
    # No vector fp32 -> bf16 conversion on this architecture below eight wide.
    return fx.Vector.from_elements(
        [y[j].to(elem_dtype) for j in range(vec)], elem_dtype
    )


def _tile_abs_max(vec: int, y):
    if const_expr(vec == 1):
        return (y < 0.0).select(fx.Float32(0.0) - y, y)
    abs_mask = full(vec, fx.Uint32(0x7FFFFFFF), fx.Uint32)
    y_abs = (y.bitcast(fx.Uint32) & abs_mask).bitcast(fx.Float32)
    return y_abs.reduce(ReductionOp.MAX)


# ── Welford statistics, as CK's welford_update and welford_merge ───────────


def _welford_merge(a, b):
    """Merge two ``[mean, sum of squared deviations, count, 0]`` partials."""
    count_a = a[2]
    count_b = b[2]
    count = count_a + count_b
    b_over = (count == 0.0).select(fx.Float32(0.0), count_b / count)
    delta = b[0] - a[0]
    mean = a[0] + delta * b_over
    m2 = a[1] + b[1] + delta * delta * count_a * b_over
    return fx.Vector.from_elements([mean, m2, count, fx.Float32(0.0)], fx.Float32)


def _welford_update(mean, m2, x, count: int):
    """``x`` is this thread's ``count``-th value."""
    delta = x - mean
    mean = mean + delta * (1.0 / float(count))
    return mean, m2 + delta * (x - mean)


def _welford_tile(vec: int, stats, x, base_count: int, is_valid):
    """Add a tile to the thread's ``(mean, m2, count)``. A thread's valid
    tiles are its first ones, so its running count is a constant."""
    mean, m2, count = stats
    m, s = mean, m2
    if const_expr(vec == 1):
        m, s = _welford_update(m, s, x, base_count + 1)
    else:
        for j in range(vec):
            m, s = _welford_update(m, s, x[j], base_count + j + 1)
    step = is_valid.select(fx.Float32(float(vec)), fx.Float32(0.0))
    return is_valid.select(m, mean), is_valid.select(s, m2), count + step


# ── Quantized output ────────────────────────────────────────────────────────

# Largest magnitude of the fp8 format each architecture's conversion
# instruction writes: e4m3fnuz on gfx942, OCP e4m3fn on gfx950.
_FP8_MAX = {"gfx942": 240.0, "gfx950": 448.0}

# Bytes per store of quantized output, and fp32 smooth scales per load.
_QUANT_WIDTH = 4


def _quant_dtype_max(dtype_str: str) -> float:
    if dtype_str == "i8":
        return 127.0
    if dtype_str == "fp8":
        arch = str(get_rocm_arch())
        if arch not in _FP8_MAX:
            raise ValueError(f"no fp8 output for {arch} (supported: {list(_FP8_MAX)})")
        return _FP8_MAX[arch]
    raise ValueError(f"unsupported quant dtype: {dtype_str!r} (expected i8 or fp8)")


def _f32x4_to_fp8(a, b, c, d):
    """Four fp32 values as the four fp8 bytes of one dword, rounded to nearest
    even and saturated."""
    # Raw op: FlyDSL 0.5.5 has no typed fp32 -> fp8 conversion; this is the
    # architecture's v_cvt_pk_fp8_f32, two values per call.
    lo = fx.rocdl.cvt_pk_fp8_f32(T.i32, a, b, fx.Int32(0), 0)
    return fx.Int32(fx.rocdl.cvt_pk_fp8_f32(T.i32, c, d, lo, 1))


def _fp8_bytes(a, b, c, d):
    """The four fp8 bytes of ``_f32x4_to_fp8`` as the low half of a vector."""
    word = _f32x4_to_fp8(a, b, c, d)
    return fx.Vector.from_elements([word, word], fx.Int32).bitcast(fx.Int8)


def _quantize_tile(vec: int, quant_dtype_str: str, q):
    """A tile of scaled fp32 values as its output bytes, truncated to int8 or
    converted to fp8: a list of vectors of ``min(vec, 4)`` bytes, or one byte
    for ``vec`` 1."""
    fp8 = quant_dtype_str == "fp8"
    if const_expr(vec == 1):
        if const_expr(fp8):
            return _f32x4_to_fp8(q, q, q, q).to(fx.Int8)
        return q.to(fx.Int8)
    if const_expr(vec == 2):
        if const_expr(fp8):
            b = _fp8_bytes(q[0], q[1], q[0], q[1])
            return [b.shuffle(b, [0, 1])]
        return [q.to(fx.Int8)]
    if const_expr(vec == 4):
        if const_expr(fp8):
            b = _fp8_bytes(q[0], q[1], q[2], q[3])
            return [b.shuffle(b, [0, 1, 2, 3])]
        return [q.to(fx.Int8)]
    if const_expr(fp8):
        words = [
            _f32x4_to_fp8(q[i], q[i + 1], q[i + 2], q[i + 3])
            for i in range(0, VEC_WIDTH, 4)
        ]
        q_i8 = fx.Vector.from_elements(words, fx.Int32).bitcast(fx.Int8)
    else:
        q_i8 = q.to(fx.Int8)
    return [q_i8.shuffle(q_i8, [0, 1, 2, 3]), q_i8.shuffle(q_i8, [4, 5, 6, 7])]


def _load_xscale_tile(vec: int, atom, view, idx):
    """A tile's fp32 smooth scales; ``view`` is in tiles of ``min(vec, 4)``."""
    if const_expr(vec == 1):
        return view[idx]
    if const_expr(vec <= _QUANT_WIDTH):
        return _load_vec(atom, vec, fx.Float32, view, idx)
    lo = _load_vec(atom, _QUANT_WIDTH, fx.Float32, view, idx * 2)
    hi = _load_vec(atom, _QUANT_WIDTH, fx.Float32, view, idx * 2 + 1)
    return fx.Vector.from_elements(
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]], fx.Float32
    )


def _build_rows_module(
    N: int,
    dtype_str: str,
    eps: float,
    x_bias: bool,
    add: bool,
    quant_dtype_str: str | None,
    large_batch: bool = False,
):
    """The launcher of the kernel for rows of ``N`` elements.

    ``Output = layer_norm(Input + XBias) * Gamma + Beta``. With ``add``,
    ``ResidualOut = Input + XBias + ResidualIn``, summed in fp32 and rounded
    to the dtype, is normalized instead. With ``quant_dtype_str`` ("i8", the
    quotient truncated, or "fp8", the architecture's format, rounded) the
    result is multiplied by ``XScale`` and divided by ``YScale[i] = max|row i|
    / quant max`` before it is stored."""
    arch = get_rocm_arch()
    USE_HW_CVT_PK_BF16_F32 = (arch == "gfx950") or str(arch).startswith("gfx95")
    quant = quant_dtype_str is not None
    quant_dtype_max = _quant_dtype_max(quant_dtype_str) if quant else 0.0

    ROWS, THREADS, REPEAT, VEC, TWO_PASS = row_layout(N, quant)
    # On gfx950, two waves reduce cross-wave work for large batches of
    # plain 4096-wide rows. Keep four waves for small-batch latency.
    if arch == "gfx950" and large_batch and N == 4096 and not x_bias:
        THREADS, REPEAT = 128, 4
    BLOCK_THREADS = ROWS * THREADS
    TILES = N // VEC
    # A row's threads are whole warps, or a power-of-two part of one.
    LANES = min(THREADS, WARP_THREADS)
    ROW_WARPS = THREADS // LANES
    QUANT_VEC = min(VEC, _QUANT_WIDTH)
    QUANT_STORES = VEC // QUANT_VEC

    @fx.struct
    class SharedStorage:
        # One [mean, m2, count, -] or [max, -, -, -] per warp.
        slots: fx.Array[fx.Float32, 4 * max(BLOCK_THREADS // WARP_THREADS, 1), 16]

    @flyc.kernel
    def layernorm_rows_kernel(
        Input: fx.Pointer,
        Gamma: fx.Pointer,
        Beta: fx.Pointer,
        Output: fx.Pointer,
        XBias: fx.Pointer,
        ResidualIn: fx.Pointer,
        ResidualOut: fx.Pointer,
        XScale: fx.Pointer,
        YScale: fx.Pointer,
        InStride: fx.Int32,
        ResInStride: fx.Int32,
        OutStride: fx.Int32,
        ResOutStride: fx.Int32,
        M: fx.Int32,
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x

        elem_dtype = dtype_to_elem_type(dtype_str)
        fm_fast = arith.FastMathFlags.fast
        c_zero_f = fx.Float32(0.0)
        c_one_f = fx.Float32(1.0)

        if const_expr(ROWS == 1):
            row_in_block = 0
            lane = tid
        else:
            row_in_block = tid // THREADS
            lane = tid % THREADS
            # The last block can hold fewer than ROWS rows.
            in_row = (bid * ROWS + row_in_block) < M

        if const_expr(ROW_WARPS > 1):
            lds = fx.SharedAllocator().allocate(SharedStorage).peek()

        # One buffer per block and operand, so that its descriptor is uniform
        # over the wave; a thread addresses its row inside it.
        row_layout_n = fx.make_layout(N, 1)
        first_row = fx.Int64(bid) * ROWS

        def block_rows(ptr, stride, width):
            """The block's rows of an operand, by element (``_rows_view``)."""
            return _rows_view(ptr + first_row * fx.Int64(stride), width)

        def row_elem(stride, tile):
            """Where tile ``tile`` of this thread's row starts in the block."""
            elem = tile * VEC
            if const_expr(ROWS > 1):
                elem = elem + row_in_block * stride
            return elem

        Gamma_buf = fx.rocdl.make_buffer_tensor(Gamma.view(row_layout_n))
        Beta_buf = fx.rocdl.make_buffer_tensor(Beta.view(row_layout_n))

        atom = _tile_atom(VEC, 16)
        in_t = block_rows(Input, InStride, VEC)
        gamma_t = _tile_view(Gamma_buf, VEC)
        beta_t = _tile_view(Beta_buf, VEC)
        if const_expr(x_bias):
            XBias_buf = fx.rocdl.make_buffer_tensor(XBias.view(row_layout_n))
            xb_t = _tile_view(XBias_buf, VEC)
        if const_expr(add):
            res_in_t = block_rows(ResidualIn, ResInStride, VEC)
            res_out_t = block_rows(ResidualOut, ResOutStride, VEC)
        if const_expr(quant):
            XScale_buf = fx.rocdl.make_buffer_tensor(XScale.view(row_layout_n))
            YScale_buf = fx.rocdl.make_buffer_tensor(
                (YScale + fx.Int64(bid) * ROWS).view(fx.make_layout(ROWS, 1))
            )
            xscale_t = _tile_view(XScale_buf, QUANT_VEC)
            out_q_t = block_rows(Output, OutStride, QUANT_VEC)
            atom_xs = _tile_atom(QUANT_VEC, 32)
            atom_q = _tile_atom(QUANT_VEC, 8)
        else:
            out_t = block_rows(Output, OutStride, VEC)

        # ── Pass 1: the value to normalize and the row statistics ────────
        cached = []
        stats = (c_zero_f, c_zero_f, c_zero_f)
        for rep in range_constexpr(REPEAT):
            tile = lane + rep * THREADS
            is_valid = tile < TILES
            if const_expr(ROWS > 1):
                is_valid = is_valid & in_row
            col = is_valid.select(tile, 0)
            x_e = _load_tile(
                VEC,
                elem_dtype,
                atom,
                in_t,
                is_valid.select(row_elem(InStride, tile), 0),
            )
            x = x_e.to(fx.Float32)
            if const_expr(x_bias):
                x = x + _load_tile(VEC, elem_dtype, atom, xb_t, col).to(fx.Float32)
            if const_expr(add):
                # As the CK kernel did: x_bias first, then the residual.
                res_in = _load_tile(
                    VEC,
                    elem_dtype,
                    atom,
                    res_in_t,
                    is_valid.select(row_elem(ResInStride, tile), 0),
                )
                x = x + res_in.to(fx.Float32)
                x_e = _to_elem_tile(
                    VEC, dtype_str, elem_dtype, USE_HW_CVT_PK_BF16_F32, x
                )
                x = x_e.to(fx.Float32)
                if is_valid:
                    _store_tile(
                        VEC,
                        elem_dtype,
                        atom,
                        x_e,
                        res_out_t,
                        row_elem(ResOutStride, tile),
                    )
            if const_expr(not TWO_PASS):
                # The rounded sum with ``add``, the input without: x_bias is
                # loaded again rather than kept in fp32.
                cached.append(x_e)
            stats = _welford_tile(VEC, stats, x, rep * VEC, is_valid)

        # ── The row's mean and 1 / sqrt(var + eps) ───────────────────────
        partial = fx.Vector.from_elements(
            [stats[0], stats[1], stats[2], c_zero_f], fx.Float32
        )
        # A bare vector would be read as four scalar items; name the element.
        total = fx.coop.warp_reduce(
            partial, _welford_merge, width=LANES, _dtype=fx.Float32x4
        )
        if const_expr(ROW_WARPS > 1):
            if tid % WARP_THREADS == 0:
                slot = (tid // WARP_THREADS) * 4
                lds.slots[slot] = total[0]
                lds.slots[slot + 1] = total[1]
                lds.slots[slot + 2] = total[2]
            gpu.barrier()
            first = row_in_block * (ROW_WARPS * 4)
            total = fx.Vector.from_elements(
                [
                    lds.slots[first],
                    lds.slots[first + 1],
                    lds.slots[first + 2],
                    c_zero_f,
                ],
                fx.Float32,
            )
            for w in range_constexpr(1, ROW_WARPS):
                other = fx.Vector.from_elements(
                    [
                        lds.slots[first + 4 * w],
                        lds.slots[first + 4 * w + 1],
                        lds.slots[first + 4 * w + 2],
                        c_zero_f,
                    ],
                    fx.Float32,
                )
                total = _welford_merge(total, other)
        mean = total[0]
        var = total[1] * (1.0 / float(N))
        rstd = fmath.rsqrt(var + eps, fastmath=fm_fast)

        # ── Pass 2: normalize and apply the affine parameters ────────────
        if const_expr(not quant):
            for rep in range_constexpr(REPEAT):
                tile = lane + rep * THREADS
                is_valid = tile < TILES
                if const_expr(ROWS > 1):
                    is_valid = is_valid & in_row
                if is_valid:
                    if const_expr(not TWO_PASS):
                        x_e = cached[rep]
                    elif const_expr(add):
                        x_e = _load_tile(
                            VEC,
                            elem_dtype,
                            atom,
                            res_out_t,
                            row_elem(ResOutStride, tile),
                        )
                    else:
                        x_e = _load_tile(
                            VEC, elem_dtype, atom, in_t, row_elem(InStride, tile)
                        )
                    x = x_e.to(fx.Float32)
                    if const_expr(x_bias and not add):
                        x = x + _load_tile(VEC, elem_dtype, atom, xb_t, tile).to(
                            fx.Float32
                        )
                    g = _load_tile(VEC, elem_dtype, atom, gamma_t, tile).to(fx.Float32)
                    b = _load_tile(VEC, elem_dtype, atom, beta_t, tile).to(fx.Float32)
                    y = (x - mean) * rstd
                    y = y * g + b
                    y_e = _to_elem_tile(
                        VEC, dtype_str, elem_dtype, USE_HW_CVT_PK_BF16_F32, y
                    )
                    _store_tile(
                        VEC, elem_dtype, atom, y_e, out_t, row_elem(OutStride, tile)
                    )
        else:
            # Keep the smooth-scaled result and find the row's largest magnitude.
            thread_row_max = c_zero_f
            y_local = []
            for rep in range_constexpr(REPEAT):
                tile = lane + rep * THREADS
                is_valid = tile < TILES
                if const_expr(ROWS > 1):
                    is_valid = is_valid & in_row
                col = is_valid.select(tile, 0)
                x = cached[rep].to(fx.Float32)
                if const_expr(x_bias and not add):
                    x = x + _load_tile(VEC, elem_dtype, atom, xb_t, col).to(fx.Float32)
                g = _load_tile(VEC, elem_dtype, atom, gamma_t, col).to(fx.Float32)
                b = _load_tile(VEC, elem_dtype, atom, beta_t, col).to(fx.Float32)
                y = (x - mean) * rstd
                y = y * g + b
                y = y * _load_xscale_tile(VEC, atom_xs, xscale_t, col)
                y_local.append(y)
                thread_row_max = fx.max(
                    thread_row_max, is_valid.select(_tile_abs_max(VEC, y), c_zero_f)
                )

            row_max = fx.coop.warp_reduce(
                thread_row_max, ReductionOp.MAX, width=LANES, _dtype=fx.Float32
            )
            if const_expr(ROW_WARPS > 1):
                # Finish readers of the statistics before reusing their slots.
                gpu.barrier()
                if tid % WARP_THREADS == 0:
                    lds.slots[(tid // WARP_THREADS) * 4] = row_max
                gpu.barrier()
                first = row_in_block * (ROW_WARPS * 4)
                row_max = lds.slots[first]
                for w in range_constexpr(1, ROW_WARPS):
                    row_max = fx.max(row_max, lds.slots[first + 4 * w])

            scale = row_max / fx.Float32(quant_dtype_max)
            final_scale = (scale == c_zero_f).select(c_one_f, scale)
            if const_expr(ROWS > 1):
                if (lane == 0) & in_row:
                    YScale_buf[row_in_block] = final_scale
            else:
                if tid == 0:
                    YScale_buf[0] = final_scale
            inv_scale = c_one_f / final_scale

            # ── Pass 3: quantize with the row's scale ────────────────────
            for rep in range_constexpr(REPEAT):
                tile = lane + rep * THREADS
                is_valid = tile < TILES
                if const_expr(ROWS > 1):
                    is_valid = is_valid & in_row
                if is_valid:
                    elem = row_elem(OutStride, tile)
                    q = _quantize_tile(VEC, quant_dtype_str, y_local[rep] * inv_scale)
                    if const_expr(VEC == 1):
                        out_q_t[elem] = q
                    else:
                        for k in range_constexpr(QUANT_STORES):
                            _store_vec(
                                atom_q,
                                QUANT_VEC,
                                fx.Int8,
                                q[k],
                                out_q_t,
                                elem + k * QUANT_VEC,
                            )

    # ── JIT host launchers ────────────────────────────────────────────────
    # An operand a kernel does not read is given Gamma, and a stride it does
    # not use one of the others.
    GRID_ROUND = ROWS - 1

    if quant and add:

        @flyc.jit
        def launch_fused_add_layernorm_smoothquant(
            Input: fx.Pointer,
            ResidualIn: fx.Pointer,
            Gamma: fx.Pointer,
            Beta: fx.Pointer,
            XScale: fx.Pointer,
            Output: fx.Pointer,
            ResidualOut: fx.Pointer,
            YScale: fx.Pointer,
            XBias: fx.Pointer,
            in_stride: fx.Int32,
            res_in_stride: fx.Int32,
            out_stride: fx.Int32,
            res_out_stride: fx.Int32,
            m_in: fx.Int32,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            launcher = layernorm_rows_kernel(
                Input,
                Gamma,
                Beta,
                Output,
                XBias,
                ResidualIn,
                ResidualOut,
                XScale,
                YScale,
                in_stride,
                res_in_stride,
                out_stride,
                res_out_stride,
                m_in,
            )
            launcher.launch(
                grid=((m_in + GRID_ROUND) // ROWS, 1, 1),
                block=(BLOCK_THREADS, 1, 1),
                stream=stream,
            )

        return launch_fused_add_layernorm_smoothquant

    if quant:

        @flyc.jit
        def launch_layernorm_smoothquant(
            Input: fx.Pointer,
            Gamma: fx.Pointer,
            Beta: fx.Pointer,
            XScale: fx.Pointer,
            Output: fx.Pointer,
            YScale: fx.Pointer,
            XBias: fx.Pointer,
            in_stride: fx.Int32,
            out_stride: fx.Int32,
            m_in: fx.Int32,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            launcher = layernorm_rows_kernel(
                Input,
                Gamma,
                Beta,
                Output,
                XBias,
                Gamma,
                Gamma,
                XScale,
                YScale,
                in_stride,
                in_stride,
                out_stride,
                out_stride,
                m_in,
            )
            launcher.launch(
                grid=((m_in + GRID_ROUND) // ROWS, 1, 1),
                block=(BLOCK_THREADS, 1, 1),
                stream=stream,
            )

        return launch_layernorm_smoothquant

    if add:

        @flyc.jit
        def launch_fused_add_layernorm(
            Input: fx.Pointer,
            ResidualIn: fx.Pointer,
            Gamma: fx.Pointer,
            Beta: fx.Pointer,
            Output: fx.Pointer,
            ResidualOut: fx.Pointer,
            XBias: fx.Pointer,
            in_stride: fx.Int32,
            res_in_stride: fx.Int32,
            out_stride: fx.Int32,
            res_out_stride: fx.Int32,
            m_in: fx.Int32,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            launcher = layernorm_rows_kernel(
                Input,
                Gamma,
                Beta,
                Output,
                XBias,
                ResidualIn,
                ResidualOut,
                Gamma,
                Gamma,
                in_stride,
                res_in_stride,
                out_stride,
                res_out_stride,
                m_in,
            )
            launcher.launch(
                grid=((m_in + GRID_ROUND) // ROWS, 1, 1),
                block=(BLOCK_THREADS, 1, 1),
                stream=stream,
            )

        return launch_fused_add_layernorm

    if x_bias:

        @flyc.jit
        def launch_layernorm_x_bias(
            Input: fx.Pointer,
            Gamma: fx.Pointer,
            Beta: fx.Pointer,
            Output: fx.Pointer,
            XBias: fx.Pointer,
            in_stride: fx.Int32,
            out_stride: fx.Int32,
            m_in: fx.Int32,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            launcher = layernorm_rows_kernel(
                Input,
                Gamma,
                Beta,
                Output,
                XBias,
                Gamma,
                Gamma,
                Gamma,
                Gamma,
                in_stride,
                in_stride,
                out_stride,
                out_stride,
                m_in,
            )
            launcher.launch(
                grid=((m_in + GRID_ROUND) // ROWS, 1, 1),
                block=(BLOCK_THREADS, 1, 1),
                stream=stream,
            )

        return launch_layernorm_x_bias

    @flyc.jit
    def launch_layernorm(
        Input: fx.Pointer,
        Gamma: fx.Pointer,
        Beta: fx.Pointer,
        Output: fx.Pointer,
        in_stride: fx.Int32,
        out_stride: fx.Int32,
        m_in: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        launcher = layernorm_rows_kernel(
            Input,
            Gamma,
            Beta,
            Output,
            Gamma,
            Gamma,
            Gamma,
            Gamma,
            Gamma,
            in_stride,
            in_stride,
            out_stride,
            out_stride,
            m_in,
        )
        launcher.launch(
            grid=((m_in + GRID_ROUND) // ROWS, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch_layernorm


def build_layernorm_module(
    N: int,
    dtype_str: str,
    eps: float = EPS,
    x_bias: bool = False,
    large_batch: bool = False,
):
    """``launch(Input, Gamma, Beta, Output, [XBias,] in_stride, out_stride, m,
    stream)``; the strides are the row strides of ``Input`` and ``Output`` in
    elements."""
    return _build_rows_module(N, dtype_str, eps, x_bias, False, None, large_batch)


def build_fused_add_layernorm_module(
    N: int, dtype_str: str, eps: float = EPS, x_bias: bool = False
):
    """``launch(Input, ResidualIn, Gamma, Beta, Output, ResidualOut, XBias,
    in_stride, res_in_stride, out_stride, res_out_stride, m, stream)``; without
    ``x_bias``, ``XBias`` is not read."""
    return _build_rows_module(N, dtype_str, eps, x_bias, True, None)


def build_layernorm_smoothquant_module(
    N: int,
    dtype_str: str,
    quant_dtype_str: str = "i8",
    eps: float = EPS,
    x_bias: bool = False,
):
    """``launch(Input, Gamma, Beta, XScale, Output, YScale, XBias, in_stride,
    out_stride, m, stream)``; without ``x_bias``, ``XBias`` is not read."""
    return _build_rows_module(N, dtype_str, eps, x_bias, False, quant_dtype_str)


def build_fused_add_layernorm_smoothquant_module(
    N: int,
    dtype_str: str,
    quant_dtype_str: str = "i8",
    eps: float = EPS,
    x_bias: bool = False,
):
    """``launch(Input, ResidualIn, Gamma, Beta, XScale, Output, ResidualOut,
    YScale, XBias, in_stride, res_in_stride, out_stride, res_out_stride, m,
    stream)``; without ``x_bias``, ``XBias`` is not read."""
    return _build_rows_module(N, dtype_str, eps, x_bias, True, quant_dtype_str)
