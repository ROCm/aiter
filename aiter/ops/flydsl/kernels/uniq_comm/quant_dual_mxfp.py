# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Quantize local BF16 rows into FP4 dispatch and row-major FP8 shared inputs."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.quant_utils import (
    emit_cvt_scalef32_pk8_fp4_bf16,
    emit_cvt_scalef32_pk8_fp8_f32,
    emit_mx_e8m0_scale,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_store as store,
    ptr_buf_tensor as view,
)
from aiter.utility.mx_types import MxDtypeInt, MxScaleRoundModeInt

from .quant_preshuffle import _pack_scale_quad, _pk_max_raw, _typed_quant_input


@flyc.jit
def _dual_exponents(values):
    words = values.bitcast(fx.Int32)
    absolute = [words[i] & fx.Int32(0x7FFF7FFF) for i in range_constexpr(4)]
    maximum = _pk_max_raw(
        _pk_max_raw(absolute[0], absolute[1]),
        _pk_max_raw(absolute[2], absolute[3]),
    )
    maximum = _pk_max_raw(maximum, maximum.shuffle_xor(1, 32))
    maximum = _pk_max_raw(maximum, maximum.shuffle_xor(2, 32))
    maximum = _pk_max_raw(maximum, maximum, True)
    biased = (maximum >> 23) & fx.Int32(255)
    fraction = maximum & fx.Int32(127)
    amax = (maximum & fx.Int32(0xFFFF0000)).bitcast(fx.Float32)
    exponent4 = biased - fx.Int32(2) + fx.Int32(fraction > fx.Int32(64))
    if biased < fx.Int32(4):
        exponent4 = fx.Int32(emit_mx_e8m0_scale(amax, dtype=MxDtypeInt.FP4_E2M1))
    if biased == fx.Int32(255):
        exponent4 = fx.Int32(255)
    exponent8 = fx.Int32(emit_mx_e8m0_scale(
        fx.maxnumf(amax, fx.Float32(1e-10)),
        mode=MxScaleRoundModeInt.RoundUp,
        dtype=MxDtypeInt.FP8_E4M3,
    ))
    return exponent4, exponent8


def build_quant_dual(*, tokens, hidden, threads=256, tile_h=2560, prefetch=5,
                     token_capacity=None, runtime_extent=False, mask_route_k=None, weight_prefetch=0):
    from .ep4_quant_route_config import quant_profile
    profile = quant_profile(tokens, hidden)
    if (profile is not None and profile[0] == "dual_wide"
            and threads in (256, 512) and tile_h == 2560 and prefetch == 5):
        if weight_prefetch:
            from .quant_native_shared_prefetch import build_quant_dual_wide_prefetch
            return build_quant_dual_wide_prefetch(
                tokens=tokens, hidden=hidden, threads=profile[1],
                elements=16, prefetch=profile[3], token_capacity=token_capacity,
                runtime_extent=runtime_extent, mask_route_k=mask_route_k,
                weight_prefetch=weight_prefetch)
        from .quant_ep4_tuned import build_quant_dual_wide
        return build_quant_dual_wide(tokens=tokens, hidden=hidden,
                                     threads=profile[1], elements=16, prefetch=profile[3],
                                     token_capacity=token_capacity, runtime_extent=runtime_extent,
                                     mask_route_k=mask_route_k)
    if weight_prefetch:
        raise ValueError("Native weight prefetch requires the accepted wide profile")
    if mask_route_k is not None:
        raise ValueError("Masked inference quant requires the accepted wide profile")
    if (tokens < 0 or hidden not in (5120, 7168) or threads not in (128, 256, 512)
            or hidden % tile_h or tile_h % (256 * prefetch)):
        raise ValueError("Unsupported local dual-format quant profile")
    physical_tokens = tokens if token_capacity is None else token_capacity
    padded = max(256, (tokens + 255) // 256 * 256)
    tile_rows, h_tiles = threads // 32, hidden // tile_h
    reset = max(16, (tokens + 511) // 512)

    @flyc.kernel(
        name=f"uniq_quant_dual_fp4fp8_t{tokens}_h{tile_h}_w{threads}_p{prefetch}_reset{reset}",
        known_block_size=(threads, 1, 1),
    )
    def kernel(x: fx.Pointer, q4: fx.Pointer, s4: fx.Pointer,
               q8: fx.Pointer, s8: fx.Pointer, ready: fx.Pointer, execution_tokens: fx.Int32):
        tid = fx.thread_idx.x
        live_reset = fx.max(fx.Int32(16), (execution_tokens + 511) // 512) if const_expr(runtime_extent) else fx.Int32(reset)
        if fx.block_idx.x == 0:
            for part in range_constexpr((reset + threads - 1) // threads):
                index = part * threads + tid
                if index < live_reset:
                    store(view(ready, fx.Int64), index, fx.Int64(0), fx.Int64)
        lane, wave = tid % 32, tid // 32
        row = fx.block_idx.x // h_tiles * tile_rows + wave
        h_tile = fx.block_idx.x % h_tiles
        for group in range_constexpr(tile_h // (256 * prefetch)):
            fragments = []
            for part in range_constexpr(prefetch):
                col = h_tile * tile_h + (group * prefetch + part) * 256 + lane * 8
                fragments.append(_typed_quant_input(x, row, col, hidden, physical_tokens, execution_tokens, runtime_extent))
            scales4, scales8 = [], []
            for part in range_constexpr(prefetch):
                col = h_tile * tile_h + (group * prefetch + part) * 256 + lane * 8
                values = fragments[part]
                exponent4, exponent8 = _dual_exponents(values)
                word4 = fx.Int32(emit_cvt_scalef32_pk8_fp4_bf16(
                    values, (exponent4 << 23).bitcast(fx.Float32),
                    i32_ty=fx.Int32.ir_type,
                ))
                word8 = fx.Vector(emit_cvt_scalef32_pk8_fp8_f32(
                    values.to(fx.Float32).ir_value(),
                    (exponent8 << 23).bitcast(fx.Float32),
                    v2i32_ty=T.vec(2, T.i32), rocdl=fx.rocdl,
                ))
                if const_expr(not runtime_extent and tokens == padded) or row < (execution_tokens if const_expr(runtime_extent) else fx.Int32(tokens)):
                    # Dispatch retains its accepted system-visible store policy.
                    store(view(q4), row * (hidden // 8) + col // 8,
                          word4, cache_modifier=24)
                store(view(q8, fx.Int32, unit_elems=2),
                      row * (hidden // 8) + col // 8, word8, fx.Int32, 2)
                shift = lane % 16 // 4 * 8
                scales4.append(_pack_scale_quad(exponent4 << shift))
                scales8.append(_pack_scale_quad(exponent8 << shift))
            if lane % 16 == 0:
                for part in range_constexpr(prefetch):
                    col = h_tile * tile_h + (group * prefetch + part) * 256 + lane * 8
                    index = row * (hidden // 128) + col // 128
                    if const_expr(not runtime_extent and tokens == padded) or row < (execution_tokens if const_expr(runtime_extent) else fx.Int32(tokens)):
                        store(view(s4), index, scales4[part], cache_modifier=24)
                    store(view(s8), index, scales8[part])

    @flyc.jit
    def run(x: fx.Pointer, q4: fx.Pointer, s4: fx.Pointer,
            q8: fx.Pointer, s8: fx.Pointer, ready: fx.Pointer, stream: fx.Stream):
        kernel(x, q4, s4, q8, s8, ready, fx.Int32(tokens)).launch(
            grid=(padded // tile_rows * h_tiles,), block=(threads,), stream=stream,
        )


    @flyc.jit
    def run_runtime(x: fx.Pointer, q4: fx.Pointer, s4: fx.Pointer,
            q8: fx.Pointer, s8: fx.Pointer, ready: fx.Pointer, execution_tokens: fx.Int32, stream: fx.Stream):
        kernel(x, q4, s4, q8, s8, ready, execution_tokens).launch(
            grid=(fx.max(fx.Int32(256), (execution_tokens + 255) // 256 * 256) // tile_rows * h_tiles,), block=(threads,), stream=stream,
        )

    run = run_runtime if runtime_extent else run

    return run
