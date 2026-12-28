# SPDX-License-Identifier: MIT
"""Prepare N16 MXFP4 weights and exact K32 exponents before capture."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from aiter.aot.flydsl.aot_launch import aot_factory

from .tensor_shim import (
    buf_base_i64,
    buf_copy_atom,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)


@aot_factory("moe_mxfp4_pack")
@cache
def build_mxfp4_pack(n: int, groups: int, preshuffled: bool, interleaved: bool):
    # One vector per K32 group. Use one wave for an odd number of K128 tiles.
    step = 4 if groups % 8 else 8

    @flyc.kernel
    def mxfp4_pack(src: fx.Pointer, dst: fx.Pointer):
        tid = fx.Int32(fx.thread_idx.x)
        row = fx.Int32(fx.block_idx.y)
        g = fx.Int32(fx.block_idx.x) * step + tid % step
        expert_bytes = fx.Int64(fx.block_idx.z) * (n * groups * 16)
        src_t = ptr_buf_tensor(buf_base_i64(src) + expert_bytes, unit_elems=4)
        dst_t = ptr_buf_tensor(buf_base_i64(dst) + expert_bytes, unit_elems=4)
        atom = buf_copy_atom(16)
        frag = fx.make_fragment_like(fx.slice(src_t, (0, None)))
        to = (row * groups + g) * 16 + tid // step
        if const_expr(interleaved):
            # A16W4 GUGU alternates whole 16-row gate and up tiles.
            pairs = n // 32
            tile = (row % pairs) * 2 + row // pairs
            index = (tile * groups + g) * 16 + tid // step
        elif const_expr(preshuffled):
            index = to
        else:
            index = (row * 16 + tid // step) * groups + g
        fx.copy(atom, fx.slice(src_t, (index, None)), frag)
        # Adding 7 gives the high bit iff the mantissa/exponent is nonzero.
        # It cannot carry out of a nibble.
        for j in range_constexpr(4):
            w = frag[j]
            frag[j] = w & (((w & 0x77777777) + 0x77777777) | 0x77777777)
        fx.copy(atom, frag, fx.slice(dst_t, (to, None)))

    @flyc.jit
    def launch(src: fx.Pointer, dst: fx.Pointer, experts: fx.Int32, stream: fx.Stream):
        mxfp4_pack(src, dst).launch(
            grid=(groups // step, n // 16, fx.Int64(experts)),
            block=(16 * step, 1, 1),
            stream=stream,
        )

    return launch


@aot_factory("moe_mxfp4_exponents")
@cache
def build_exponents(groups: int, preshuffled: bool, pairs: int):
    """Pack eight K32 exponents per dword, using one subgroup per row.

    The caller supplies an integral number of 256-row tiles. Reference
    exponents are clamped to normal FP32 powers. E2M1 values multiplied
    by 2**(s - max(hi, 6) + 5) have nonzero magnitudes in [2**-10, 192]
    for spans up to 14. Only spans above 11 need FNUZ subnormals.
    """
    assert groups > 0 and groups % 4 == 0
    chunks = (groups + 7) // 8
    log_width = min(6, (chunks - 1).bit_length())
    width = 1 << log_width
    rows = 256 // width

    @flyc.kernel
    def exponents(src: fx.Int64, dst: fx.Int64, refs: fx.Int64, spans: fx.Int64):
        tid = fx.Int32(fx.thread_idx.x)
        row = fx.Int32(fx.block_idx.x) * rows + tid // width
        lane = tid % width
        lo = fx.Int32(255)
        hi = fx.Int32(0)
        values = []
        for i in range_constexpr((chunks + width - 1) // width):
            # Duplicate the last group for the inactive lanes. Neither
            # minimum nor maximum is changed by the duplicate.
            c = fx.min(lane + i * width, fx.Int32(chunks - 1))
            if const_expr(preshuffled):
                # A 32 x 8 scale tile stores columns j and j+4 in
                # alternate half words, rows r and r+16 in alternate bytes.
                if const_expr(pairs > 0):
                    # Pair the corresponding gate/up rows within each expert,
                    # including non-power-of-two intermediate dimensions.
                    tile = row // 16
                    pair = tile // (2 * pairs) * pairs + tile % pairs
                    shift = tile // pairs % 2 * 8
                else:
                    pair = row // 32
                    shift = row // 16 % 2 * 8
                k = (pair * chunks + c) * 64 + row % 16
                words = [
                    fx.Int32(buf_copy_load(ptr_buf_tensor(src), k + 16 * j))
                    for j in range_constexpr(4)
                ]
            elif const_expr(groups % 8 != 0):
                # Read the final four exponents without crossing a row.
                raw = [
                    fx.Int32(
                        buf_copy_load(
                            ptr_buf_tensor(src),
                            row * (groups // 4)
                            + fx.min(2 * c + j, fx.Int32(groups // 4 - 1)),
                        )
                    )
                    for j in range_constexpr(2)
                ]
            else:
                raw = buf_copy_load(
                    ptr_buf_tensor(src, unit_elems=2), row * chunks + c, unit_elems=2
                )
            for j in range_constexpr(8):
                if const_expr(preshuffled):
                    s = words[j % 4].shrui(shift + (j // 4) * 16) & 255
                    if const_expr(groups % 8 != 0 and j >= 4):
                        # Ignore the standard preshuffle's 0x7f padding in both extrema.
                        s = (c == chunks - 1).select(values[-4], s)
                else:
                    s = fx.Int32(raw[j // 4]).shrui(fx.Int32(8 * (j % 4))) & 255
                values.append(s)
                lo = fx.min(lo, s)
                hi = fx.max(hi, s)
        for i in range_constexpr(log_width):
            lo = fx.min(lo, fx.Int32(gpu.shuffle_xor(lo, 1 << i, 64)))
            hi = fx.max(hi, fx.Int32(gpu.shuffle_xor(hi, 1 << i, 64)))
        clipped = fx.max(hi, fx.Int32(6))
        if lane == 0:
            flag = (hi == 255).select(fx.Int32(255), hi - lo)
            buf_copy_store(
                ptr_buf_tensor(refs, fx.Uint8),
                row,
                fx.Uint8(clipped - 5),
                elem=fx.Uint8,
            )
            buf_copy_store(
                ptr_buf_tensor(spans, fx.Uint8), row, fx.Uint8(flag), elem=fx.Uint8
            )
        for i in range_constexpr((chunks + width - 1) // width):
            d = fx.Int32(0)
            for j in range_constexpr(8):
                code = fx.Int32(14) - clipped + values[8 * i + j]
                d = d | (code << fx.Int32(4 * j))
            c = lane + i * width
            if c < chunks:
                buf_copy_store(
                    ptr_buf_tensor(dst), (row // 16 * chunks + c) * 16 + row % 16, d
                )

    @flyc.jit
    def launch(
        src: fx.Int64,
        dst: fx.Int64,
        refs: fx.Int64,
        spans: fx.Int64,
        nrows: fx.Int32,
        stream: fx.Stream,
    ):
        exponents(src, dst, refs, spans).launch(
            grid=(fx.Int64(nrows // rows), 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch
