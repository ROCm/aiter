# SPDX-License-Identifier: MIT
"""One FNUZ scale per valid routed row on gfx942."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from aiter.aot.flydsl.aot_launch import aot_factory

from .tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor


@flyc.jit
def _quant_row(
    x, y, row, lane, cols, shared=False, scratch=None, direct=False, active=320
):
    # Direct W13 reads want each K8 in MFMA order. Emit two dwords
    # containing the even and odd columns respectively.
    width = 8 if direct else 4
    a = ptr_buf_tensor(x, unit_elems=width // 2)
    if const_expr(shared):
        b = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4), y)
    else:
        b = ptr_buf_tensor(y)
    # HIP dynamic quantization flushes FP32 subnormals to zero.
    tiny = fx.Float32(2.0**-126)
    # Inactive waves participate in the barrier but never write FNUZ bytes.
    threads = 64 if scratch is None else active
    src = lane % threads
    steps = (cols // 4 + threads - 1) // threads
    values = []
    am = fx.Float32(0.0)
    for i in range_constexpr((cols // width + threads - 1) // threads):
        # Replicate a valid word for the reduction in a partial wave.
        # The duplicated lanes never write beyond the row.
        column = src + i * threads
        if const_expr((i + 1) * threads * width > cols):
            column = fx.min(column, fx.Int32(cols // width - 1))
        idx = row * (cols // width) + column
        raw = fx.Vector(buf_copy_load(a, idx, unit_elems=width // 2)).bitcast(
            fx.BFloat16
        )
        for j in range_constexpr(width):
            k = j % 4 * 2 + j // 4 if direct else j
            value = raw[k].to(fx.Float32)
            values.append(value)
            am = am.maximumf(fmath.absf(value))
    for j in range_constexpr(6):
        am = am.maximumf(am.shuffle_xor(1 << j, 64))
    if const_expr(scratch is not None):
        if lane % 64 == 0:
            scratch[lane // 64] = am.bitcast(fx.Int32)
        gpu.barrier()
        for wave in range_constexpr(threads // 64):
            am = am.maximumf(fx.Int32(scratch[fx.Int32(wave)]).bitcast(fx.Float32))
    dest = [
        (lane + i // 2 * threads) * 2 + i % 2 if direct else lane + i * threads
        for i in range_constexpr(steps)
    ]
    scale = am * fx.Float32(1.0 / 240.0)
    scale = (scale < tiny).select(fx.Float32(0.0), scale)
    # The native HIP quantizer uses a hardware FP32 reciprocal. In its zero-scale
    # branch the clamp maps +inf to +240 and -inf or NaN to -240.
    if scale == fx.Float32(0.0):
        for i in range_constexpr(steps):
            bits = fx.Int32(0)
            for j in range_constexpr(4):
                code = (values[4 * i + j] >= tiny).select(fx.Int32(127), fx.Int32(255))
                bits = bits | (code << fx.Int32(8 * j))
            if const_expr(shared):
                if lane < min(threads, cols // 4 - i * threads):
                    b[src + i * threads] = bits
            elif const_expr(scratch is not None or (i + 1) * threads * 4 > cols):
                if lane < min(threads, cols // 4 - i * threads):
                    buf_copy_store(b, row * (cols // 4) + dest[i], bits)
            else:
                buf_copy_store(b, row * (cols // 4) + dest[i], bits)
    else:
        # Use ROCDL to match the hardware reciprocal and packed FNUZ
        # conversion in the native quantizer, including its tie rounding.
        inv = fx.Float32(fx.rocdl.rcp(fx.Float32.ir_type, scale.ir_value()))
        for i in range_constexpr(steps):
            args = []
            for j in range_constexpr(4):
                val = values[4 * i + j]
                v = (fmath.absf(val) < tiny).select(fx.Float32(0.0), val)
                args.append((v * inv).ir_value())
            pk = fx.rocdl.cvt_pk_fp8_f32(
                fx.Int32.ir_type, args[0], args[1], fx.Int32(0).ir_value(), 0
            )
            pk = fx.Int32(
                fx.rocdl.cvt_pk_fp8_f32(fx.Int32.ir_type, args[2], args[3], pk, 1)
            )
            if const_expr(shared):
                if lane < min(threads, cols // 4 - i * threads):
                    b[src + i * threads] = pk
            elif const_expr(scratch is not None or (i + 1) * threads * 4 > cols):
                if lane < min(threads, cols // 4 - i * threads):
                    buf_copy_store(b, row * (cols // 4) + dest[i], pk)
            else:
                buf_copy_store(b, row * (cols // 4) + dest[i], pk)
    return scale


@flyc.jit
def _single_row(x, shared, row, wave, lane, cols):
    scratch = fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4), shared + cols
    )
    active = 192 if cols % 768 == 0 else 256
    scale = _quant_row(
        x, shared, row, wave * 64 + lane, cols, True, scratch, active=active
    )
    gpu.barrier()
    return scale


@flyc.jit
def _few_rows(x, shared, row, wave, lane, ids, start, tokens, cols):
    token = fx.Int32(ptr_buf_tensor(ids)[start + wave]) & 0xFFFFFF
    src = (token < tokens).select(row + wave, row)
    scale = _quant_row(x, shared + wave * cols, src, lane, cols, True)
    if lane == 0:
        buf = fx.inttoptr(fx.PointerType.get(T.f32, fx.AddressSpace.Shared, 4), shared)
        buf[fx.Int32(cols) + wave] = scale
    gpu.barrier()


@aot_factory("moe_mxfp4_qrow")
@cache
def build_quant_rows(cols, compact=False, local=None):
    """Quantize Q2 from sort counts, or Q1 from a global expert mask.

    local=(global_experts, topk) selects Q1. Only a live route reads
    its input row in W13. Keep row zero available for padding reads.
    """
    assert cols % 128 == 0
    waves = 1 if local else 2
    experts, topk = local or (0, 0)

    @flyc.kernel
    def qrow(
        x: fx.Int64,
        y: fx.Int64,
        scales: fx.Int64,
        ids: fx.Int64,
        meta: fx.Int64,
        tokens: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        row = fx.Int32(fx.block_idx.x) * waves + tid // 64
        lane = tid % 64
        if const_expr(local is not None):
            used = fx.Int32(0)
            for j in range_constexpr(topk):
                eid = fx.Int32(ptr_buf_tensor(ids)[row * topk + j])
                ok = (eid >= 0) & (eid < experts)
                index = ok.select(eid, fx.Int32(0))
                used = used | ok.select(
                    fx.Int32(ptr_buf_tensor(meta)[index]), fx.Int32(0)
                )
            valid = (row == 0) | (used != 0)
        elif const_expr(compact):
            valid = row < fx.Int32(ptr_buf_tensor(meta)[2])
        else:
            valid = row < fx.Int32(ptr_buf_tensor(meta)[0])
            valid = valid & ((fx.Int32(ptr_buf_tensor(ids)[row]) & 0xFFFFFF) < tokens)
        if valid:
            scale = _quant_row(x, y, row, lane, cols)
            if lane == 0:
                buf_copy_store(
                    ptr_buf_tensor(scales, fx.Float32), row, scale, elem=fx.Float32
                )

    @flyc.jit
    def launch(
        x: fx.Int64,
        y: fx.Int64,
        scales: fx.Int64,
        ids: fx.Int64,
        meta: fx.Int64,
        tokens: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        qrow(x, y, scales, ids, meta, tokens).launch(
            grid=(fx.Int64(grid), 1, 1), block=(64 * waves, 1, 1), stream=stream
        )

    return launch
