# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""FP8 (OCP E4M3FN) K or V of a QSA prefill context as packed BF16, on gfx950.

One launch reads each token's row, through the slot table of a pool, multiplies it
by its dequantization scale and writes [tokens, HK, 256] BF16 for the BF16 prefill
kernels. FP8 to BF16 is exact and the scale product is taken in FP32, so each value
rounds once, as torch rounds x8.float() * scale.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import rocdl
from flydsl.expr.typing import T

from .sparse_prefill_prepare import _compiled

THREADS = 256
# One thread converts 16 values: a 256-value row of one KV head takes 16 threads.
VALUES = 16
ROWS_PER_BLOCK = THREADS * VALUES // 256


def _pointer(address, alignment):
    return fx.inttoptr(
        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, alignment),
        fx.Int64(address),
    )


@flyc.kernel(name="sparse_prefill_dequant_fp8_d256", known_block_size=[THREADS, 1, 1])
def _kernel(
    SRC: fx.Tensor,  # the FP8 K or V as uint8; row r starts r * STRIDE elements on
    DST: fx.Tensor,  # BF16 [tokens, HK, 256]
    SLOTS: fx.Tensor,  # int32 [tokens]: each token's row of SRC
    SCALE: fx.Tensor,  # fp32 [1] or [rows of SRC x HK]
    HEAD_ROWS: fx.Int32,  # tokens x HK
    STRIDE: fx.Int64,
    HK: fx.Constexpr[int],
    PER_TOKEN: fx.Constexpr[bool],
    SLOTTED: fx.Constexpr[bool],
):
    tid = fx.thread_idx.x
    column = (tid % (256 // VALUES)) * VALUES
    head_row = fx.block_idx.x * ROWS_PER_BLOCK + tid // (256 // VALUES)
    if head_row < HEAD_ROWS:
        token, head = head_row // HK, head_row % HK
        if fx.const_expr(SLOTTED):
            row = SLOTS[token]
        else:
            row = token
        source = fx.Int64(fx.ptrtoint(fx.get_iter(SRC))) + fx.Int64(row) * STRIDE
        source = source + fx.Int64(head * 256 + column)
        # The op's row stride rule, 8 elements, leaves an FP8 row 8-byte aligned.
        words = fx.Vector(fx.generic_load(_pointer(source, 8), count=VALUES // 4))
        if fx.const_expr(PER_TOKEN):
            scale = fx.Float32(SCALE[row * HK + head])
        else:
            scale = fx.Float32(SCALE[0])
        # Raw rocdl: FlyDSL has no typed wrapper for this convert. Its own scale
        # input applies only the scale's power of two: convert exactly, with a scale
        # of one, then multiply.
        one = fx.Float32(1.0)
        values = []
        for word in fx.range_constexpr(VALUES // 4):
            for high in (False, True):
                pair = fx.Vector(
                    rocdl.cvt_scalef32_pk_bf16_fp8(
                        T.vec(2, T.bf16), words[word].ir_value(), one.ir_value(), high
                    )
                )
                values += [pair[0], pair[1]]
        exact = fx.Vector.from_elements(values, dtype=fx.BFloat16)
        scaled = exact.extf(T.vec(VALUES, T.f32)) * scale
        packed = scaled.truncf(T.vec(VALUES, T.bf16)).bitcast(fx.Int32)
        target = fx.Int64(fx.ptrtoint(fx.get_iter(DST))) + fx.Int64(
            head_row
        ) * fx.Int64(256 * 2)
        fx.generic_store(_pointer(target + fx.Int64(column * 2), 16), packed)


@flyc.jit
def _launch(
    SRC: fx.Tensor,
    DST: fx.Tensor,
    SLOTS: fx.Tensor,
    SCALE: fx.Tensor,
    HEAD_ROWS: fx.Int32,
    STRIDE: fx.Int64,
    HK: fx.Constexpr[int],
    PER_TOKEN: fx.Constexpr[bool],
    SLOTTED: fx.Constexpr[bool],
    stream: fx.Stream,
):
    if HEAD_ROWS > 0:
        _kernel(
            SRC, DST, SLOTS, SCALE, HEAD_ROWS, STRIDE, HK, PER_TOKEN, SLOTTED
        ).launch(
            grid=((HEAD_ROWS + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )


def dequantize(src, scale, slots=None):
    """BF16 [tokens, HK, 256] of FP8 `src` [rows, HK, 256] times `scale`, per tensor
    ([1]) or per row and KV head ([rows, HK]); token t is row slots[t] of src, or row t
    without a slot table. The rows of src may be strided, its values within one not."""
    tokens = src.shape[0] if slots is None else slots.shape[0]
    hk = src.shape[1]
    out = torch.empty((tokens, hk, 256), dtype=torch.bfloat16, device=src.device)
    if tokens:
        stride = src.stride(0) if src.shape[0] > 1 else hk * 256
        per_token, slotted = scale.ndim == 2, slots is not None
        args = (
            src.view(torch.uint8),
            out,
            slots if slotted else out,
            scale.view(-1),
            tokens * hk,
            stride,
            hk,
            per_token,
            slotted,
            torch.cuda.current_stream(src.device),
        )
        compiled = _compiled(_launch, args, 4, (hk, per_token, slotted))
        with torch.cuda.device(src.device):
            compiled(*args)
    return out
