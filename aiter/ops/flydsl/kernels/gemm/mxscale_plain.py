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


def plain_kernel_name(tile_m, tile_n, tile_k, a_dtype, b_dtype, layout, out_dtype):
    """``flydsl_mxplain_{BM}x{BN}x{BK}_{A}_{B}_{layout}_{B16|F16}``."""
    out = "B16" if out_dtype == "bf16" else "F16"
    return (
        f"flydsl_mxplain_{tile_m}x{tile_n}x{tile_k}_{_SHORT[a_dtype]}_"
        f"{_SHORT[b_dtype]}_{layout}_{out}"
    )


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
):
    """JIT launcher ``(c, a, b, sa, sb, M, lda, sa_rs, sa_ks, sa_nrec, sb_rs,
    sb_ks, sb_nrec, stream)``: ``lda`` is A's row stride in bytes, the scale
    strides and record counts are in bytes."""
    BM, BN, BK = tile_m, tile_n, tile_k
    assert a_dtype in _ELEM and b_dtype in _ELEM
    assert layout in ("nt", "nn", "tn", "tt")
    assert BK in (128, 256) and K % BK == 0
    assert BM % 16 == 0 and BN % (16 * NUM_WAVES) == 0 and N % BN == 0
    a_km = layout[0] == "n"  # A [M, K]; else [K, M]
    b_km = layout[1] == "t"  # B [N, K]; else [K, N]
    a_fp4 = a_dtype == "fp4"
    b_fp4 = b_dtype == "fp4"
    k_steps = BK // 128
    k_tiles = K // BK
    m_chunks = BM // 16
    wave_n = BN // NUM_WAVES
    n_chunks = wave_n // 16
    out_elem = BFloat16 if out_dtype == "bf16" else Float16
    a_lds = tile_lds_bytes(BM, BK, a_fp4, a_km)
    b_lds = tile_lds_bytes(BN, BK, b_fp4, b_km)
    # B's row stride in bytes (its shape depends on N and K only).
    if b_km:
        ldb = K // 2 if b_fp4 else K
    else:
        ldb = N // 2 if b_fp4 else N
    kname = plain_kernel_name(BM, BN, BK, a_dtype, b_dtype, layout, out_dtype)

    @fx.struct
    class _Lds:
        a: fx.Array[Int32, a_lds // 4, 16]
        b: fx.Array[Int32, b_lds // 4, 16]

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

        def store_tile(base, geom, vals):
            upr, _, _, pitch = geom
            for i in range_constexpr(len(vals)):
                u = tid + i * NUM_THREADS
                off = (u // upr) * pitch + (u % upr) * 16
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

        def read_operand(base, geom, row0, s, fp4, kmajor):
            """The MFMA operand of rows row0 .. row0 + 15 (tile-relative) for 128-K
            step ``s``: i32[8] for fp8, i32[4] for fp4."""
            pitch = geom[3]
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
            row = bx_m + mi * 16 + r
            a_sc_rows.append((row < i32_m).select(row, i32_m - 1))
        lda_units = lda // 16
        ldb_units = ldb // 16
        n_acc = m_chunks * n_chunks

        acc0 = [Vec.filled(4, 0.0, Float32).ir_value() for _ in range_constexpr(n_acc)]
        a_regs0 = load_tile(a_t, a_geom, lda_units, fx.Int32(0), a_km)
        b_regs0 = load_tile(b_t, b_geom, ldb_units, fx.Int32(0), b_km)
        n_a = len(a_regs0)
        init = acc0 + [v.ir_value() for v in a_regs0 + b_regs0]

        for kt, state in range(0, k_tiles, 1, init=init):
            kt = fx.Int32(kt)
            accs = list(state[:n_acc])
            a_regs = [Vec(v) for v in state[n_acc : n_acc + n_a]]
            b_regs = [Vec(v) for v in state[n_acc + n_a :]]
            store_tile(a_lds_u8, a_geom, a_regs)
            store_tile(b_lds_u8, b_geom, b_regs)
            gpu.barrier()
            kt_next = (kt + 1 < k_tiles).select(kt + 1, kt)
            a_next = load_tile(a_t, a_geom, lda_units, kt_next, a_km)
            b_next = load_tile(b_t, b_geom, ldb_units, kt_next, b_km)

            c_frags = [fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(n_acc)]
            for i in range_constexpr(n_acc):
                c_frags[i].store(Vec(accs[i]))
            for s in range_constexpr(k_steps):
                sa = [
                    load_scale(sa_t, sa_rs, sa_ks, a_sc_rows[mi], kt, s)
                    for mi in range_constexpr(m_chunks)
                ]
                sb = [
                    load_scale(
                        sb_t, sb_rs, sb_ks, by_n + wave * wave_n + ni * 16 + r, kt, s
                    )
                    for ni in range_constexpr(n_chunks)
                ]
                bv = [
                    read_operand(
                        b_lds_u8, b_geom, wave * wave_n + ni * 16, s, b_fp4, b_km
                    )
                    for ni in range_constexpr(n_chunks)
                ]
                for mi in range_constexpr(m_chunks):
                    av = read_operand(a_lds_u8, a_geom, mi * 16, s, a_fp4, a_km)
                    for ni in range_constexpr(n_chunks):
                        cf = c_frags[mi * n_chunks + ni]
                        fx.gemm(
                            atom, cf, av, bv[ni], cf, scale_a=sa[mi], scale_b=sb[ni]
                        )
            gpu.barrier()
            accs = [c_frags[i].load().ir_value() for i in range_constexpr(n_acc)]
            results = yield accs + [v.ir_value() for v in a_next + b_next]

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
        col_w = by_n + wave * wave_n + r
        for mi in range_constexpr(m_chunks):
            for ni in range_constexpr(n_chunks):
                acc = Vec(accs[mi * n_chunks + ni]).to(out_elem)
                for ii in range_constexpr(4):
                    row = mi * 16 + g * 4 + ii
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
