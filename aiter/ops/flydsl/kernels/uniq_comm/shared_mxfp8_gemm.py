# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Local MXFP8 shared FFNs using the existing gfx1250 GEMM.

Weights are preshuffled once by the caller. The activation/quantizer writes
row-major MXFP8 and E8M0 for the second GEMM; neither stage uses a peer arena.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import fused_silu_swiglu_elem
from aiter.ops.flydsl.kernels.gemm_a8w8_256x256_gfx1250 import launch_gemm_a8w8_256x256
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load as load
from aiter.ops.flydsl.kernels.tensor_shim import ptr_buf_tensor as view

from .shared_mxfp8 import _quantize_group


def build_shared8_native(*, rank, world, tokens, hidden, inter, experts,
                         route_k, offsets, role_mask=1):
    """Retained two-launch FFN; weights use gate16/up16 and native B layouts."""
    if ((world, hidden, inter, experts, route_k) != (4, 5120, 2304, 96, 6)
            or tokens < 4096 or not 0 <= rank < world or role_mask != 1):
        raise ValueError("Native MXFP8 shared FFN requires the independent H5120 profile")
    padded = (tokens + 255) // 256 * 256

    @flyc.jit
    def run(a1: fx.Pointer, s1: fx.Pointer, w1: fx.Pointer, ws1: fx.Pointer,
            a2: fx.Pointer, s2: fx.Pointer, w2: fx.Pointer, ws2: fx.Pointer,
            output: fx.Pointer, ends: fx.Pointer, q: fx.Pointer, scales: fx.Pointer,
            ids: fx.Pointer, weights: fx.Pointer, arena: fx.Int64,
            counters: fx.Pointer, state: fx.Pointer, ready: fx.Pointer,
            dev_comm: fx.Int64, sdma_epoch: fx.Pointer, stream: fx.Stream):
        # The shared/dispatch ABI passes scale words as Int32 pointers. Native
        # MXFP8 descriptors address E8M0 bytes, so normalize their element type
        # before applying row/column offsets; retaining Int32 scales offsets x4.
        sa1 = fx.recast_iter(fx.Int8, s1)
        sb1 = fx.recast_iter(fx.Int8, ws1)
        sa2 = fx.recast_iter(fx.Int8, s2)
        sb2 = fx.recast_iter(fx.Int8, ws2)
        launch_gemm_a8w8_256x256(
            a2, a1, w1, sa1, sb1, fx.Int32(padded), stream,
            fx.Int32(2 * inter), fx.Int32(hidden), fx.Int32(hidden // 32),
            fx.Int32(hidden), fx.Int32(inter), sa2, fx.Int32(2),
            256, 256, 128, 2, 2, 0, 2, True, 2, True, 32,
            1, False, 1, False, False, 1, False, False, 1, True, False, True, 0,
        )
        launch_gemm_a8w8_256x256(
            output, a2, w2, sa2, sb2, fx.Int32(padded), stream,
            fx.Int32(hidden), fx.Int32(inter), fx.Int32(inter // 32),
            fx.Int32(inter), fx.Int32(hidden), sa2, fx.Int32(2),
            256, 256, 128, 2, 2, 0, 2, True, 2, True, 32,
            1, False, 1, False, False, 1, False, False, 1, False, False, False, 1,
        )

    run.compile_hints.update(launch_gemm_a8w8_256x256.compile_hints)
    run.fused_info = {
        "variant": "native_shared8_t256n256k128_b2_cm2cn2",
        "shared_tile": [256, 256, 128], "waves": [2, 2], "buffers": 2,
        "cluster": [2, 2], "launches": 2, "role_mask": 1,
        "padded_tokens": padded, "weight_preshuffle": "setup_only",
    }
    return run


def build_shared_activation_quant(*, tokens, inter, threads=128, input_float32=True):
    """SiLU(gate) * up, BF16 round, then exact group-32 MXFP8 quant."""
    if tokens <= 0 or inter % 32 or threads not in (128, 256):
        raise ValueError("Invalid shared activation/quant geometry")
    groups = inter // 32

    @flyc.kernel(
        name=f"uniq_shared8_silu_quant_t{tokens}_i{inter}_v32_b{threads}_f32{int(input_float32)}",
        known_block_size=(threads, 1, 1),
    )
    def kernel(gate_up: fx.Pointer, output: fx.Pointer, scales: fx.Pointer):
        index = fx.block_idx.x * threads + fx.thread_idx.x
        if index < tokens * groups:
            row, col = index // groups, index % groups * 32
            values = []
            for panel in range_constexpr(4):
                if const_expr(input_float32):
                    base = (row * (2 * inter) + col + panel * 8) // 4
                    g0 = load(view(gate_up, fx.Int32, unit_elems=4), base,
                              fx.Int32, 4).bitcast(fx.Float32)
                    g1 = load(view(gate_up, fx.Int32, unit_elems=4), base + 1,
                              fx.Int32, 4).bitcast(fx.Float32)
                    u0 = load(view(gate_up, fx.Int32, unit_elems=4),
                              base + inter // 4, fx.Int32, 4).bitcast(fx.Float32)
                    u1 = load(view(gate_up, fx.Int32, unit_elems=4),
                              base + inter // 4 + 1, fx.Int32, 4).bitcast(fx.Float32)
                    g = g0.shuffle(g1, list(range(8)))
                    u = u0.shuffle(u1, list(range(8)))
                else:
                    base = (row * (2 * inter) + col + panel * 8) // 8
                    g = load(view(gate_up, fx.Int32, unit_elems=4), base,
                             fx.Int32, 4).bitcast(fx.BFloat16).to(fx.Float32)
                    u = load(view(gate_up, fx.Int32, unit_elems=4),
                             base + inter // 8, fx.Int32, 4).bitcast(
                                 fx.BFloat16).to(fx.Float32)
                for j in range_constexpr(8):
                    activated = fused_silu_swiglu_elem(
                        g[j], u[j], swiglu=False,
                        limit_f32=fx.Float32(float("inf")),
                        neg_limit_f32=fx.Float32(float("-inf")),
                    )
                    values.append(activated.to(fx.BFloat16).to(fx.Float32))
            _quantize_group(values, output, scales, row * inter + col, index)

    @flyc.jit
    def run(gate_up: fx.Pointer, output: fx.Pointer, scales: fx.Pointer,
            stream: fx.Stream):
        kernel(gate_up, output, scales).launch(
            grid=((tokens * groups + threads - 1) // threads,),
            block=(threads,), stream=stream,
        )

    return run
