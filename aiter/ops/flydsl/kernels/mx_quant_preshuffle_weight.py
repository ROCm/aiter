# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""bf16 weight -> per-1x32 MX quant + preshuffle in one pass (FlyDSL, gfx950).

Writes the B operand of the gfx950 FlyDSL mxscale preshuffle GEMM straight from a
bf16 weight, in place of a quant kernel followed by ``prepare_*_weight``:

- fp4 (a8w4's B) as ``per_1x32_mx_quant_hip(W, fp4x2)`` quantizes, fp8 (a4w8's B)
  as ``per_group_quant_hip(W, fp8, 32, e8m0)`` does: the same amax, round-up e8m0
  scale (fp8 capped at 2^127) and hardware converts, so every byte matches;
- the codes in ``shuffle_weight(., (16, 16))``'s layout (16 rows x 32 bytes a tile,
  16-byte vectors), the e8m0 bytes in ``shuffle_scale``'s (32 rows x 8 groups a
  256-byte tile), its pad rows / groups 0x7F.

The weight is read as [N, K] (``kn=False``) or as [K, N] (``kn=True``, staged
through LDS and read down the columns), so a [K, N] weight needs no transposed copy.

One 256-thread block owns one scale tile: 32 rows x 8 groups of 32 K values. Wave
``w`` takes rows ``16 * (w % 2)`` .. +16 and groups ``4 * (w // 2)`` .. +4, lane
``(gq, nn) = divmod(lane, 16)`` row ``nn`` and group ``gq`` of those, so a wave's
code stores fill 1 KiB (fp4) / 2 KiB (fp8) back to back. The scale bytes of lane
``L`` in the four waves make dword ``L`` of the tile, which wave 0 writes.

Grid ``(pad256(N) / 32, pad8(K / 32) / 8)``: the tiles past N or K / 32 write only
the scale pad.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as llvm_d
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from aiter.ops.flydsl.kernels.quant_utils import emit_mx_e8m0_scale
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)
from aiter.utility.mx_types import MxDtypeInt

BLOCK_THREADS = 256
TILE_ROWS = 32
TILE_GROUPS = 8
GROUP = 32
# Dwords a staged [K, N] row of the tile takes: 32 bf16 are 16 dwords, and the
# odd pitch keeps the column reads of the four row groups off one bank.
_KN_PITCH = 17


def _bf16x2(word):
    return as_ir_value(fx.Vector.from_elements([word], fx.Int32).bitcast(fx.BFloat16))


def _group_amax(words):
    """max |v| over the 32 bf16 of ``words`` (two to an Int32), floored at 1e-10 as
    the HIP quant's ``kAmaxFloor``; NaNs drop out of the max as there."""
    amax = fx.Float32(0.0)
    for w in words:
        lo = (w << fx.Int32(16)).bitcast(fx.Float32)
        hi = (w & fx.Int32(-65536)).bitcast(fx.Float32)
        amax = fx.maxnumf(amax, abs(lo))
        amax = fx.maxnumf(amax, abs(hi))
    return fx.maxnumf(amax, fx.Float32(1e-10))


def _quant_fp4(words):
    """16 bytes of fp4 codes (four Int32) and the e8m0 byte of one group: the
    round-up scale ceil_pow2(amax / 6) and v_cvt_scalef32_pk_fp4_bf16, which
    divides by it, as the HIP quant's ``scaled_cast<fp4_t>`` does."""
    e8 = fx.Int32(emit_mx_e8m0_scale(_group_amax(words), dtype=MxDtypeInt.FP4_E2M1))
    scale = as_ir_value((e8 << fx.Int32(23)).bitcast(fx.Float32))
    codes = []
    for d in range_constexpr(4):
        pk = as_ir_value(fx.Int32(0))
        for j in range_constexpr(4):
            pk = rocdl.cvt_scalef32_pk_fp4_bf16(
                T.i32, pk, _bf16x2(words[4 * d + j]), scale, j
            )
        codes.append(fx.Int32(pk))
    return codes, e8


def _quant_fp8(words):
    """32 bytes of fp8 e4m3 codes (eight Int32) and the e8m0 byte of one group: the
    round-up scale ceil_pow2(amax / 448) capped at 2^127 (``mxfp8_cap_scale``), then
    ldexp by its negated exponent and v_cvt_pk_fp8_f32 without a clamp, the HIP
    quant's ``scaled_cast_fp8_noclamp_div``."""
    e8 = fx.Int32(emit_mx_e8m0_scale(_group_amax(words), dtype=MxDtypeInt.FP8_E4M3))
    e8 = fx.min(e8, fx.Int32(254))
    div_exp = as_ir_value(fx.Int32(127) - e8)

    def scaled(v):
        return as_ir_value(
            fx.Float32(llvm_d.intr_ldexp(T.f32, as_ir_value(v), div_exp))
        )

    codes = []
    for d in range_constexpr(8):
        pk = as_ir_value(fx.Int32(0))
        for half in range_constexpr(2):
            w = words[2 * d + half]
            lo = (w << fx.Int32(16)).bitcast(fx.Float32)
            hi = (w & fx.Int32(-65536)).bitcast(fx.Float32)
            pk = rocdl.cvt_pk_fp8_f32(T.i32, scaled(lo), scaled(hi), pk, bool(half))
        codes.append(fx.Int32(pk))
    return codes, e8


@functools.cache
def build_mx_quant_preshuffle_weight(b_fp4: bool, kn: bool):
    """JIT launcher ``(src, wq, scale, N, K, grid_x, grid_y, stream)`` of the fused
    quant + preshuffle of a bf16 weight: fp4 codes when ``b_fp4``, else fp8; the
    weight as [K, N] when ``kn``, else [N, K]. ``wq`` is the [N, K / 2] (fp4) or
    [N, K] (fp8) byte buffer, ``scale`` the [pad256(N), pad8(K / 32)] one."""
    tag = f"{'fp4' if b_fp4 else 'fp8'}_{'kn' if kn else 'nk'}"

    @fx.struct
    class _Storage:
        scale: fx.Array[fx.Int32, BLOCK_THREADS, 16]
        tile: fx.Array[fx.Int32, (GROUP * TILE_GROUPS * _KN_PITCH) if kn else 4, 16]

    @flyc.kernel(name=f"mx_quant_preshuffle_weight_{tag}")
    def quant_preshuffle_kernel(
        src: fx.Pointer,
        wq: fx.Pointer,
        scale: fx.Pointer,
        N: fx.Int32,
        K: fx.Int32,
    ):
        # Uint32 throughout: every value is a non-negative count or offset.
        tid = fx.Uint32(fx.thread_idx.x)
        bx = fx.Uint32(fx.block_idx.x)
        by = fx.Uint32(fx.block_idx.y)
        n_rows = fx.Uint32(N)
        k_cols = fx.Uint32(K)
        kg = k_cols // GROUP
        kg_pad = (kg + (TILE_GROUPS - 1)) // TILE_GROUPS * TILE_GROUPS

        wave = tid // 64
        lane = tid % 64
        nn = lane % 16
        gq = lane // 16
        row_in = (wave % 2) * 16 + nn
        col_in = (wave // 2) * 4 + gq
        n = bx * TILE_ROWS + row_in
        g = by * TILE_GROUPS + col_in

        # An out-of-range load reads 0 (only tiles past N or K / 32 make one, and
        # they store no codes).
        src_t = ptr_buf_tensor(
            src, unit_elems=4, num_records_bytes=fx.Int64(n_rows) * fx.Int64(k_cols) * 2
        )
        wq_t = ptr_buf_tensor(wq, unit_elems=4)
        scale_t = ptr_buf_tensor(scale)
        lds = fx.SharedAllocator().allocate(_Storage).peek()
        lds_scale = lds.scale.ptr

        if const_expr(kn):
            # Stage the tile's 256 K rows x 32 columns: 64 bytes, four 16-byte units,
            # a row; thread tid + 256 i loads unit (k_l, part) = divmod(., 4).
            lds_tile = lds.tile.ptr
            n_units = n_rows // 8
            for i in range_constexpr(4):
                u = tid + i * BLOCK_THREADS
                k_l = u // 4
                part = u % 4
                unit = (by * (TILE_GROUPS * GROUP) + k_l) * n_units + bx * 4 + part
                vals = buf_copy_load(src_t, unit, unit_elems=4)
                for j in range_constexpr(4):
                    lds_tile[k_l * _KN_PITCH + part * 4 + j] = vals[j]
            gpu.barrier()
            shift = (row_in % 2) * 16
            col = row_in // 2
            words = []
            for t in range_constexpr(GROUP // 2):
                k0 = col_in * GROUP + 2 * t
                a = fx.Uint32(lds_tile[k0 * _KN_PITCH + col]) >> shift
                b = fx.Uint32(lds_tile[(k0 + 1) * _KN_PITCH + col]) >> shift
                words.append(fx.Int32((a & 0xFFFF) | (b << 16)))
        else:
            unit = n * (k_cols // 8) + g * 4
            words = []
            for i in range_constexpr(4):
                vals = buf_copy_load(src_t, unit + i, unit_elems=4)
                for j in range_constexpr(4):
                    words.append(vals[j])

        codes, e8 = _quant_fp4(words) if b_fp4 else _quant_fp8(words)
        valid = (n < n_rows) & (g < kg)
        lds_scale[tid] = valid.select(e8, fx.Int32(0x7F))

        if valid:
            # shuffle_weight(., (16, 16)): 16-byte unit nn of the 512-byte tile
            # (row tile n // 16, 32-byte column), the column g for fp4 (16 bytes a
            # group, two groups a column) and 2 g, 2 g + 1 for fp8.
            n0 = n // 16
            if const_expr(b_fp4):
                buf_copy_store(
                    wq_t,
                    (n0 * kg + g) * 16 + nn,
                    fx.Vector.from_elements(codes, fx.Int32),
                    unit_elems=4,
                )
            else:
                base = (n0 * kg + g) * 32 + nn
                buf_copy_store(
                    wq_t,
                    base,
                    fx.Vector.from_elements(codes[:4], fx.Int32),
                    unit_elems=4,
                )
                buf_copy_store(
                    wq_t,
                    base + 16,
                    fx.Vector.from_elements(codes[4:], fx.Int32),
                    unit_elems=4,
                )

        gpu.barrier()
        if tid < 64:
            # shuffle_scale: byte (c % 4) * 64 + (r % 16) * 4 + (c // 4) * 2 + r // 16
            # of the tile holds row r, group c; for lane L those are the four waves'
            # lane L, wave w at byte w of dword L.
            d = fx.Int32(0)
            for w in range_constexpr(4):
                d = d | ((lds_scale[w * 64 + tid] & fx.Int32(0xFF)) << (8 * w))
            scale_t[bx * (TILE_ROWS * kg_pad // 4) + by * 64 + tid] = d

    @flyc.jit
    def launch(
        src: fx.Pointer,
        wq: fx.Pointer,
        scale: fx.Pointer,
        N: fx.Int32,
        K: fx.Int32,
        grid_x: fx.Int32,
        grid_y: fx.Int32,
        stream: fx.Stream,
    ):
        quant_preshuffle_kernel(src, wq, scale, N, K).launch(
            grid=(fx.Int64(grid_x), fx.Int64(grid_y), 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    launch.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }
    return launch
