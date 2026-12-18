# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MXFP8 x MXFP4 / MXFP4 x MXFP8 GEMM on plain quantized operands (gfx950).

C[M, N] = A @ B^T with A and B as a quantizer writes them, in any of the four
DeepGEMM layouts, and plain e8m0 scales: no transpose, repack or shuffle of an
operand or a scale before the launch.

- A K-major operand (A [M, K], B [N, K]; fp4 packs two K a byte) is staged into
  LDS row by row and read with ds_read_b128 in the scaled MFMA's operand order.
- An MN-major operand (A [K, M], B [K, N]; fp4 packs two M / N a byte) is staged
  as K rows and read with ds_read_tr8_b64 (fp8) / ds_read_tr4_b64 (fp4), which
  hand each lane K-contiguous values of its row, the order the MFMA takes.
- A scale is any [rows, K / 32] e8m0 view (row stride, K-group stride), e.g. a
  quantizer's [rows, K / 32] or the transpose of its [K / 32, rows]; each lane
  reads the byte of its row and 32-K group.

The compute is the preshuffle GEMM's: v_mfma_scale_f32_16x16x128_f8f6f4, lane
``l`` holding row ``l % 16`` and the 32-K group ``l // 16`` of each 128-K step
(fp8 as K [16 g, 16 g + 16) and [64 + 16 g, ..), fp4 as K [32 g, 32 g + 32)), and
the scale byte of that group.

256 threads, four waves side by side along N. One LDS buffer per operand; the
next K tile's global loads are issued before the current tile's MFMAs.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import (
    BFloat16,
    Float4E2M1FN,
    Float8E4M3FN,
    Float16,
    Float32,
    Int32,
    T,
)
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)

NUM_THREADS = 256
NUM_WAVES = 4
# LDS row padding: keeps the 16 rows a ds_read / ds_read_tr touches off one bank.
_PAD = 16
_ELEM = {"fp4": Float4E2M1FN, "fp8": Float8E4M3FN}
_SHORT = {"fp4": "F4", "fp8": "F8"}


def plain_kernel_name(
    tile_m,
    tile_n,
    tile_k,
    a_dtype,
    b_dtype,
    layout,
    out_dtype,
    wave_m=1,
    stages=1,
    a_direct=False,
    b_direct=False,
):
    """``flydsl_mxplain_{BM}x{BN}x{BK}_{A}_{B}_{layout}_{B16|F16}``, then
    ``_w{wave_m}x{wave_n}_s{stages}`` unless the waves sit 1 x 4 with one stage,
    then ``_da`` / ``_db`` / ``_dab`` for operands read straight from memory."""
    out = "B16" if out_dtype == "bf16" else "F16"
    name = (
        f"flydsl_mxplain_{tile_m}x{tile_n}x{tile_k}_{_SHORT[a_dtype]}_"
        f"{_SHORT[b_dtype]}_{layout}_{out}"
    )
    if (wave_m, stages) != (1, 1):
        name += f"_w{wave_m}x{NUM_WAVES // wave_m}_s{stages}"
    if a_direct or b_direct:
        name += "_d" + ("a" if a_direct else "") + ("b" if b_direct else "")
    return name


def tile_lds_bytes(rows, tile_k, fp4, kmajor):
    """LDS bytes of one operand tile of ``rows`` rows (M or N) and ``tile_k`` K."""
    if kmajor:
        return rows * ((tile_k // 2 if fp4 else tile_k) + _PAD)
    return tile_k * ((rows // 2 if fp4 else rows) + _PAD)


@functools.cache
def build_plain_gemm(
    N: int,
    K: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    a_dtype: str,
    b_dtype: str,
    layout: str,
    out_dtype: str,
    wave_m: int = 1,
    stages: int = 1,
    a_direct: bool = False,
    b_direct: bool = False,
):
    """JIT launcher ``(c, a, b, sa, sb, M, lda, sa_rs, sa_ks, sa_nrec, sb_rs,
    sb_ks, sb_nrec, stream)``: ``lda`` is A's row stride in bytes, the scale
    strides and record counts are in bytes.

    The four waves sit ``wave_m`` x ``4 // wave_m`` over the tile. ``stages`` 1
    stages one K tile at a time (two barriers a tile, the tile's scales read
    before its MFMAs); 2 double-buffers LDS: the next tile is written to the
    other buffer and the next tile's scales are read while this tile computes,
    one barrier a tile.

    ``a_direct`` / ``b_direct`` read a K-major operand straight from global memory
    into its MFMA registers, a K tile ahead, instead of through LDS: each lane
    loads its row's 16-byte K runs, whole cache lines a row across the wave."""
    BM, BN, BK = tile_m, tile_n, tile_k
    assert a_dtype in _ELEM and b_dtype in _ELEM
    assert layout in ("nt", "nn", "tn", "tt")
    assert BK in (128, 256) and K % BK == 0
    assert wave_m in (1, 2, 4) and stages in (1, 2)
    assert not a_direct or layout[0] == "n", "a_direct reads a K-major A"
    assert not b_direct or layout[1] == "t", "b_direct reads a K-major B"
    wave_n = NUM_WAVES // wave_m
    sub_m, sub_n = BM // wave_m, BN // wave_n  # one wave's rows / columns
    assert sub_m % 16 == 0 and sub_n % 16 == 0 and N % BN == 0
    a_km = layout[0] == "n"  # A [M, K]; else [K, M]
    b_km = layout[1] == "t"  # B [N, K]; else [K, N]
    a_fp4 = a_dtype == "fp4"
    b_fp4 = b_dtype == "fp4"
    k_steps = BK // 128
    k_tiles = K // BK
    m_chunks = sub_m // 16
    n_chunks = sub_n // 16
    out_elem = BFloat16 if out_dtype == "bf16" else Float16
    a_lds = tile_lds_bytes(BM, BK, a_fp4, a_km)
    b_lds = tile_lds_bytes(BN, BK, b_fp4, b_km)
    # B's row stride in bytes (its shape depends on N and K only).
    if b_km:
        ldb = K // 2 if b_fp4 else K
    else:
        ldb = N // 2 if b_fp4 else N
    kname = plain_kernel_name(
        BM,
        BN,
        BK,
        a_dtype,
        b_dtype,
        layout,
        out_dtype,
        wave_m,
        stages,
        a_direct,
        b_direct,
    )

    @fx.struct
    class _Lds:
        a: fx.Array[Int32, 4 if a_direct else a_lds * stages // 4, 16]
        b: fx.Array[Int32, 4 if b_direct else b_lds * stages // 4, 16]

    def _tile_geom(rows, fp4, kmajor):
        """(units per LDS row, staged rows, 16-byte units, LDS pitch) of a tile."""
        if kmajor:
            row_b = BK // 2 if fp4 else BK
            n_rows = rows
        else:
            row_b = rows // 2 if fp4 else rows
            n_rows = BK
        upr = row_b // 16
        return upr, n_rows, upr * n_rows, row_b + _PAD

    a_geom = _tile_geom(BM, a_fp4, a_km)
    b_geom = _tile_geom(BN, b_fp4, b_km)
    # Whole rounds of 16-byte loads: fp4 A needs BM % 64 == 0, fp8 A BM % 32 == 0.
    assert a_geom[2] % NUM_THREADS == 0 and b_geom[2] % NUM_THREADS == 0

    @flyc.kernel(name=kname)
    def kernel(
        arg_c: fx.Int64,
        arg_a: fx.Int64,
        arg_b: fx.Int64,
        arg_sa: fx.Int64,
        arg_sb: fx.Int64,
        i32_m: fx.Int32,
        lda: fx.Int32,
        sa_rs: fx.Int32,
        sa_ks: fx.Int32,
        sa_nrec: fx.Int32,
        sb_rs: fx.Int32,
        sb_ks: fx.Int32,
        sb_nrec: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bx_m = fx.Int32(fx.block_idx.x) * BM
        by_n = fx.Int32(fx.block_idx.y) * BN
        wave = rocdl.readfirstlane(T.i32, tid // 64)
        wm = wave // wave_n
        wn = wave % wave_n
        lane = tid % 64
        r = lane % 16
        g = lane // 16

        # Each operand's buffer starts at this block's rows (K-major) or columns
        # (MN-major), so every offset is relative to the tile and fits 32 bits.
        if const_expr(a_km):
            a_base = arg_a + fx.Int64(bx_m) * fx.Int64(lda)
            a_rows_left = i32_m - bx_m
            a_rows = (a_rows_left < BM).select(a_rows_left, fx.Int32(BM))
            a_nrec = fx.Int64(a_rows) * fx.Int64(lda)
        else:
            a_col0 = (bx_m // 2) if const_expr(a_fp4) else bx_m
            a_base = arg_a + fx.Int64(a_col0)
            a_nrec = fx.Int64(K) * fx.Int64(lda) - fx.Int64(a_col0)
        if const_expr(b_km):
            b_base = arg_b + fx.Int64(by_n) * fx.Int64(ldb)
            b_nrec = fx.Int64(BN) * fx.Int64(ldb)
        else:
            b_col0 = (by_n // 2) if const_expr(b_fp4) else by_n
            b_base = arg_b + fx.Int64(b_col0)
            b_nrec = fx.Int64(K) * fx.Int64(ldb) - fx.Int64(b_col0)
        a_t = ptr_buf_tensor(a_base, unit_elems=4, num_records_bytes=a_nrec)
        b_t = ptr_buf_tensor(b_base, unit_elems=4, num_records_bytes=b_nrec)
        sa_t = ptr_buf_tensor(
            arg_sa, elem=fx.Uint8, num_records_bytes=fx.Int64(sa_nrec)
        )
        sb_t = ptr_buf_tensor(
            arg_sb, elem=fx.Uint8, num_records_bytes=fx.Int64(sb_nrec)
        )

        lds = fx.SharedAllocator().allocate(_Lds).peek()
        a_lds_u8 = fx.recast_iter(fx.Uint8, lds.a.ptr)
        b_lds_u8 = fx.recast_iter(fx.Uint8, lds.b.ptr)

        def _lds_ptr(base, byte_off, align):
            ptr_ty = fx.PointerType.get(Int32.ir_type, fx.AddressSpace.Shared, align)
            return fx.recast_iter(
                ptr_ty, fx.add_offset(base, fx.make_int_tuple(byte_off))
            )

        def load_tile(t, geom, ld_units, kt, kmajor):
            """This thread's 16-byte units of K tile ``kt`` (global -> VGPRs)."""
            upr, _, units, _ = geom
            vals = []
            for i in range_constexpr(units // NUM_THREADS):
                u = tid + i * NUM_THREADS
                row = u // upr
                cb = u % upr
                if const_expr(kmajor):
                    idx = row * ld_units + kt * upr + cb
                else:
                    idx = (kt * BK + row) * ld_units + cb
                vals.append(buf_copy_load(t, idx, unit_elems=4))
            return vals

        def store_tile(base, geom, vals, buf_off=0):
            upr, _, _, pitch = geom
            for i in range_constexpr(len(vals)):
                u = tid + i * NUM_THREADS
                off = buf_off + (u // upr) * pitch + (u % upr) * 16
                fx.ptr_store(vals[i], _lds_ptr(base, off, 16))

        def _ld128(base, off):
            return Vec(
                fx.ptr_load(
                    _lds_ptr(base, off, 16), result_type=Vec.make_type(4, Int32)
                )
            )

        def _tr(base, off, fp4):
            ptr = _lds_ptr(base, off, 8).llvm_ptr
            ty = Vec.make_type(2, Int32)
            if const_expr(fp4):
                raw = rocdl.ds_read_tr4_b64(ty, ptr)
            else:
                raw = rocdl.ds_read_tr8_b64(ty, ptr)
            return Vec(getattr(raw, "result", raw))

        def read_operand(base, geom, row0, s, fp4, kmajor, buf_off=0):
            """The MFMA operand of rows row0 .. row0 + 15 (tile-relative) for 128-K
            step ``s``: i32[8] for fp8, i32[4] for fp4."""
            pitch = geom[3]
            base = fx.add_offset(base, fx.make_int_tuple(buf_off))
            if const_expr(kmajor):
                off = (row0 + r) * pitch
                if const_expr(fp4):
                    v = _ld128(base, off + s * 64 + g * 16)
                else:
                    lo = _ld128(base, off + s * 128 + g * 16)
                    hi = _ld128(base, off + s * 128 + 64 + g * 16)
                    v = lo.shuffle(hi, list(range(8)))
            else:
                if const_expr(fp4):
                    # tr4: lane r of the 16 supplies K row kb + r (16 values of the
                    # chunk's 16 columns) and gets column r's 16 K values.
                    parts = []
                    for j in range_constexpr(2):
                        kb = s * 128 + g * 32 + j * 16
                        parts.append(_tr(base, (kb + r) * pitch + row0 // 2, True))
                    v = parts[0].shuffle(parts[1], list(range(4)))
                else:
                    # tr8: lanes 2 q, 2 q + 1 supply the two halves of K row kb + q
                    # and lane r gets column r's 8 K values.
                    parts = []
                    for h in range_constexpr(2):
                        for j in range_constexpr(2):
                            kb = s * 128 + h * 64 + g * 16 + j * 8
                            off = (kb + r // 2) * pitch + row0 + (r % 2) * 8
                            parts.append(_tr(base, off, False))
                    lo = parts[0].shuffle(parts[1], list(range(4)))
                    hi = parts[2].shuffle(parts[3], list(range(4)))
                    v = lo.shuffle(hi, list(range(8)))
            frag = fx.make_rmem_tensor(4 if fp4 else 8, Int32)
            frag.store(v)
            return frag

        def load_scale(t, rs, ks, row, kt, s):
            kb = kt * (BK // 32) + s * 4 + g
            return fx.Int32(t[row * rs + kb * ks]) & fx.Int32(0xFF)

        atom = fx.make_mma_atom(
            fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, _ELEM[a_dtype], _ELEM[b_dtype])
        )
        # Rows past M (a ragged last tile) read row M - 1's scales: their output
        # is never stored, and the offsets stay inside the scale's span.
        a_sc_rows = []
        for mi in range_constexpr(m_chunks):
            row = bx_m + wm * sub_m + mi * 16 + r
            a_sc_rows.append((row < i32_m).select(row, i32_m - 1))
        b_sc_rows = [
            by_n + wn * sub_n + ni * 16 + r for ni in range_constexpr(n_chunks)
        ]
        lda_units = lda // 16
        ldb_units = ldb // 16
        n_acc = m_chunks * n_chunks

        def load_scales(kt):
            """This lane's scale words of K tile ``kt``: A's then B's, by step."""
            sa = [
                load_scale(sa_t, sa_rs, sa_ks, a_sc_rows[mi], kt, s)
                for s in range_constexpr(k_steps)
                for mi in range_constexpr(m_chunks)
            ]
            sb = [
                load_scale(sb_t, sb_rs, sb_ks, b_sc_rows[ni], kt, s)
                for s in range_constexpr(k_steps)
                for ni in range_constexpr(n_chunks)
            ]
            return sa + sb

        def load_direct(t, ld_units, fp4, row0s, kt):
            """This lane's MFMA operands of K tile ``kt`` straight from a K-major
            operand: rows row0 + r of each chunk, by step then chunk."""
            upr = (BK // 2 if fp4 else BK) // 16
            step_units = 4 if fp4 else 8
            vals = []
            for s in range_constexpr(k_steps):
                for row0 in row0s:
                    idx = (row0 + r) * ld_units + kt * upr + s * step_units + g
                    lo = buf_copy_load(t, idx, unit_elems=4)
                    if const_expr(fp4):
                        vals.append(lo)
                    else:
                        hi = buf_copy_load(t, idx + 4, unit_elems=4)
                        vals.append(lo.shuffle(hi, list(range(8))))
            return vals

        a_row0s = [wm * sub_m + mi * 16 for mi in range_constexpr(m_chunks)]
        b_row0s = [wn * sub_n + ni * 16 for ni in range_constexpr(n_chunks)]

        def fetch_a(kt):
            if const_expr(a_direct):
                return load_direct(a_t, lda_units, a_fp4, a_row0s, kt)
            return load_tile(a_t, a_geom, lda_units, kt, a_km)

        def fetch_b(kt):
            if const_expr(b_direct):
                return load_direct(b_t, ldb_units, b_fp4, b_row0s, kt)
            return load_tile(b_t, b_geom, ldb_units, kt, b_km)

        def stage(lds_u8, geom, vals, direct, buf_off=0):
            if const_expr(not direct):
                store_tile(lds_u8, geom, vals, buf_off)

        def _frag(v, fp4):
            frag = fx.make_rmem_tensor(4 if fp4 else 8, Int32)
            frag.store(v)
            return frag

        def compute(accs, scales, a_off=0, b_off=0, a_dir=None, b_dir=None):
            c_frags = [fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(n_acc)]
            for i in range_constexpr(n_acc):
                c_frags[i].store(Vec(accs[i]))
            n_sa = k_steps * m_chunks
            for s in range_constexpr(k_steps):
                if const_expr(b_direct):
                    bv = [
                        _frag(b_dir[s * n_chunks + ni], b_fp4)
                        for ni in range_constexpr(n_chunks)
                    ]
                else:
                    bv = [
                        read_operand(
                            b_lds_u8, b_geom, b_row0s[ni], s, b_fp4, b_km, b_off
                        )
                        for ni in range_constexpr(n_chunks)
                    ]
                for mi in range_constexpr(m_chunks):
                    if const_expr(a_direct):
                        av = _frag(a_dir[s * m_chunks + mi], a_fp4)
                    else:
                        av = read_operand(
                            a_lds_u8, a_geom, a_row0s[mi], s, a_fp4, a_km, a_off
                        )
                    for ni in range_constexpr(n_chunks):
                        cf = c_frags[mi * n_chunks + ni]
                        fx.gemm(
                            atom,
                            cf,
                            av,
                            bv[ni],
                            cf,
                            scale_a=scales[s * m_chunks + mi],
                            scale_b=scales[n_sa + s * n_chunks + ni],
                        )
            return [c_frags[i].load().ir_value() for i in range_constexpr(n_acc)]

        def _ir(vals):
            return [v.ir_value() for v in vals]

        acc0 = [Vec.filled(4, 0.0, Float32).ir_value() for _ in range_constexpr(n_acc)]
        a_items0 = fetch_a(fx.Int32(0))
        b_items0 = fetch_b(fx.Int32(0))
        n_a = len(a_items0)
        n_b = len(b_items0)
        no_lds = a_direct and b_direct

        if const_expr(stages == 1):
            # State: tile kt's operand registers (LDS-staged or direct).
            init = acc0 + _ir(a_items0 + b_items0)
            for kt, state in range(0, k_tiles, 1, init=init):
                kt = fx.Int32(kt)
                accs = list(state[:n_acc])
                a_items = [Vec(v) for v in state[n_acc : n_acc + n_a]]
                b_items = [Vec(v) for v in state[n_acc + n_a :]]
                stage(a_lds_u8, a_geom, a_items, a_direct)
                stage(b_lds_u8, b_geom, b_items, b_direct)
                if const_expr(not no_lds):
                    gpu.barrier()
                kt_next = (kt + 1 < k_tiles).select(kt + 1, kt)
                a_next = fetch_a(kt_next)
                b_next = fetch_b(kt_next)
                accs = compute(accs, load_scales(kt), a_dir=a_items, b_dir=b_items)
                if const_expr(not no_lds):
                    gpu.barrier()
                results = yield accs + _ir(a_next + b_next)
        else:
            # State: an LDS operand's registers hold tile kt + 1 (tile kt is in
            # buffer kt % 2), a direct operand's hold tile kt; tile kt's scales.
            stage(a_lds_u8, a_geom, a_items0, a_direct)
            stage(b_lds_u8, b_geom, b_items0, b_direct)
            kt1 = fx.Int32(min(1, k_tiles - 1))
            a_items1 = a_items0 if a_direct else fetch_a(kt1)
            b_items1 = b_items0 if b_direct else fetch_b(kt1)
            sc0 = load_scales(fx.Int32(0))
            if const_expr(not no_lds):
                gpu.barrier()
            init = acc0 + _ir(a_items1 + b_items1)
            init += [fx.Int32(v).ir_value() for v in sc0]
            for kt, state in range(0, k_tiles, 1, init=init):
                kt = fx.Int32(kt)
                accs = list(state[:n_acc])
                a_items = [Vec(v) for v in state[n_acc : n_acc + n_a]]
                b_items = [Vec(v) for v in state[n_acc + n_a : n_acc + n_a + n_b]]
                scales = [fx.Int32(v) for v in state[n_acc + n_a + n_b :]]
                cur = kt % 2
                # The other buffer was last read before the previous barrier.
                stage(a_lds_u8, a_geom, a_items, a_direct, (1 - cur) * a_lds)
                stage(b_lds_u8, b_geom, b_items, b_direct, (1 - cur) * b_lds)
                kt_n1 = (kt + 1 < k_tiles).select(kt + 1, kt)
                kt_n2 = (kt + 2 < k_tiles).select(kt + 2, kt_n1)
                a_next = fetch_a(kt_n1 if a_direct else kt_n2)
                b_next = fetch_b(kt_n1 if b_direct else kt_n2)
                sc_next = load_scales(kt_n1)
                accs = compute(accs, scales, cur * a_lds, cur * b_lds, a_items, b_items)
                if const_expr(not no_lds):
                    gpu.barrier()
                results = yield accs + _ir(a_next + b_next) + _ir(sc_next)

        accs = list(results[:n_acc])

        # C rows of this block: the base is folded in, offsets are tile-relative and
        # the record count stops at the last valid row (ragged M stores nothing).
        rows_left = i32_m - bx_m
        rows_wg = (rows_left < BM).select(rows_left, fx.Int32(BM))
        c_t = ptr_buf_tensor(
            arg_c + fx.Int64(bx_m) * fx.Int64(N * 2),
            elem=out_elem,
            num_records_bytes=fx.Int64(rows_wg) * fx.Int64(N * 2),
        )
        col_w = by_n + wn * sub_n + r
        for mi in range_constexpr(m_chunks):
            for ni in range_constexpr(n_chunks):
                acc = Vec(accs[mi * n_chunks + ni]).to(out_elem)
                for ii in range_constexpr(4):
                    row = wm * sub_m + mi * 16 + g * 4 + ii
                    buf_copy_store(
                        c_t, row * N + col_w + ni * 16, acc[ii], elem=out_elem
                    )

    @flyc.jit
    def launch(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_sa: fx.Pointer,
        arg_sb: fx.Pointer,
        i32_m: fx.Int32,
        lda: fx.Int32,
        sa_rs: fx.Int32,
        sa_ks: fx.Int32,
        sa_nrec: fx.Int32,
        sb_rs: fx.Int32,
        sb_ks: fx.Int32,
        sb_nrec: fx.Int32,
        stream: fx.Stream,
    ):
        gx = (i32_m + (BM - 1)) // BM
        kernel(
            fx.Int64(fx.ptrtoint(arg_c)),
            fx.Int64(fx.ptrtoint(arg_a)),
            fx.Int64(fx.ptrtoint(arg_b)),
            fx.Int64(fx.ptrtoint(arg_sa)),
            fx.Int64(fx.ptrtoint(arg_sb)),
            i32_m,
            lda,
            sa_rs,
            sa_ks,
            sa_nrec,
            sb_rs,
            sb_ks,
            sb_nrec,
        ).launch(grid=(gx, N // BN, 1), block=(NUM_THREADS, 1, 1), stream=stream)

    return launch
