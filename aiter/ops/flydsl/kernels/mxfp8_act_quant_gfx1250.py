# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Group-32 MXFP8 quant of a bf16 activation (FlyDSL, gfx1250).

For ``x`` bf16 with ``numel`` a multiple of 32, viewed flat as groups of 32
consecutive values (row-major ``[..., K]`` with ``K % 32 == 0``: the groups of a
row, rows in order):

    e8m0 = ceil_pow2(max(amax_32(x), 1e-10) * f32(1 / 448))   # one byte a group
    out  = e4m3_rne(x / 2^(e8m0 - 127))

``out`` has ``x``'s layout in fp8 e4m3 and ``scale`` holds ``numel / 32`` E8M0
bytes in group order (``[..., K / 32]`` row major). Bit for bit ATOM's
``quantize_fp8`` and aiter's ``per_group_quant(group_size=32, fp8, e8m0)`` on
finite inputs; like the latter a NaN does not raise the scale and a group
holding an Inf gets scale 2^127 (0xFE).

Layout: the kernel is shape agnostic. A block owns ``threads * vec * iters``
consecutive values; in iteration ``it`` lane ``t`` owns the ``vec`` values at
``(it * threads + t) * vec`` (one 16-byte load per 8), ``32 / vec`` adjacent
lanes one group (``quant_utils.emit_mxfp8_quant_bf16_words_gfx1250`` with a
butterfly amax reduction over them). Buffer descriptors span the block's live
values, so the partial last block reads zeros and drops its stores past the end.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from .mega_moe_tp.common import bld, bst, rsrc
from .quant_utils import emit_mxfp8_quant_bf16_words_gfx1250
from .tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)

_WAVE = 32
_OOB = 1 << 30  # an offset past every descriptor: the access is dropped
VECS = (8, 16, 32)


def _group_amax(lanes_per_group):
    def reduce(amax):
        off = 1
        while off < lanes_per_group:
            amax = fx.maxnumf(amax, amax.shuffle_xor(off, _WAVE))
            off *= 2
        return amax

    return reduce


@functools.cache
def build_mxfp8_act_quant_gfx1250(vec: int = 8, threads: int = 256, iters: int = 2):
    """Build the quant kernel: ``vec`` bf16 values a lane (8, 16 or 32: a quarter,
    half or whole group), ``threads`` lanes a block, ``iters`` lane-strided chunks
    a block, every load of them issued up front."""
    if vec not in VECS:
        raise ValueError(f"mxfp8_act_quant: vec must be one of {VECS}, got {vec}")
    if threads % _WAVE or not 0 < threads <= 1024 or not 1 <= iters <= 8:
        raise ValueError(f"mxfp8_act_quant: bad block {threads=} {iters=}")
    chunk = threads * vec * iters  # values a block
    loads = vec // 8  # 16-byte loads a lane and iteration
    reduce = _group_amax(32 // vec) if vec < 32 else None

    @flyc.kernel(
        name=f"mxfp8_act_quant_v{vec}_t{threads}_i{iters}_gfx1250",
        known_block_size=[threads, 1, 1],
    )
    def kernel(
        x_addr: Int64,  # [numel] bf16
        out_addr: Int64,  # [numel] fp8
        scale_addr: Int64,  # [numel / 32] e8m0
        numel: Int32,  # below 2^31
    ):
        tid = Int32(gpu.thread_id("x"))
        bid = Int32(gpu.block_id("x"))
        live = fx.min(numel - bid * Int32(chunk), Int32(chunk))  # values of this block
        base = Int64(bid) * Int64(chunk)
        x_rs = rsrc(x_addr + base * 2, live * Int32(2))
        out_rs = rsrc(out_addr + base, live)
        scale_rs = rsrc(scale_addr + base // 32, live >> Int32(5))

        slots = []
        for it in range_constexpr(iters):
            lane = tid + Int32(it * threads)  # this lane's vec-chunk in the block
            words = []
            for k in range_constexpr(loads):
                v = bld(x_rs, lane * Int32(2 * vec) + Int32(16 * k), 0, T.vec(4, T.i32))
                words += [fx.Vector(v)[w] for w in range_constexpr(4)]
            slots.append((lane, words))

        for lane, words in slots:
            codes, e8 = emit_mxfp8_quant_bf16_words_gfx1250(words, reduce_amax=reduce)
            # the e4m3 bytes, 16 a store (8 with vec 8)
            for k in range_constexpr((len(codes) + 3) // 4):
                bst(
                    fx.Vector.from_elements(codes[4 * k : 4 * k + 4], fx.Int32),
                    out_rs,
                    lane * Int32(vec) + Int32(16 * k),
                    0,
                )
            # The group's first lane stores the exponent; the others aim past the
            # block, where the descriptor bound drops the store (no divergence).
            if const_expr(vec == 32):
                s_off = lane
            else:
                lpg = 32 // vec
                s_off = ((lane & Int32(lpg - 1)) == Int32(0)).select(
                    lane // Int32(lpg), Int32(_OOB)
                )
            bst(fx.Int8(e8), scale_rs, s_off, 0)

    @flyc.jit
    def launch(
        x_addr: Int64,
        out_addr: Int64,
        scale_addr: Int64,
        numel: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(x_addr, out_addr, scale_addr, numel).launch(
            grid=((numel + (chunk - 1)) // chunk, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    # Arguments in SGPRs at wave start: no kernarg load ahead of the first
    # buffer load (a decode-sized launch is that latency).
    launch.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }
    return launch
