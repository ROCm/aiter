# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Frozen helpers for the retained receive route+pack configuration.

Only the fixed public route_pack factory selects these helpers.
Function bodies retain the validated constexpr branches, memory
completion waits and publication protocol.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_store as store,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    ptr_buf_tensor as view,
)

from .route_pack_barriers import compiler_barrier


@flyc.jit
def keep_fragments(
    values: fx.Vector,
    words: fx.Constexpr[int],
    offsets: fx.Vector,
    offset_words: fx.Constexpr[int],
):
    # No instruction is emitted. The explicit operands extend SSA liveness
    # beyond the next LDS loads, and the memory clobber preserves that order.
    # LLVM must still protect XNACK replay operands when banks are reused;
    # this does not remove any XCNT, DS, Tensor or DEV publication wait.
    operands = []
    for item in range_constexpr(words):
        operands.append(values[item].ir_value())
    for item in range_constexpr(offset_words):
        operands.append(offsets[item].ir_value())
    llvm.InlineAsmOp(
        res=None,
        operands_=operands,
        asm_string="",
        constraints="v," * (words + offset_words) + "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
    )


@flyc.jit
def read_payload_part(
    staging: fx.Pointer,
    fragment,
    tid: fx.Uint32,
    part: fx.Constexpr[int],
    hidden: fx.Constexpr[int],
    rows: fx.Constexpr[int],
    threads: fx.Constexpr[int],
    pitch: fx.Constexpr[int],
    packed: fx.Constexpr[bool] = False,
    swizzled: fx.Constexpr[bool] = False,
):
    vectors = hidden // 32
    if const_expr(16 * vectors % threads == 0):
        per_tile = 16 * vectors // threads
        row = part // per_tile * 16 + tid % 16
        column = part % per_tile * (threads // 16) + tid // 16
    else:
        unit = part * threads + tid
        tile, local = unit // (16 * vectors), unit % (16 * vectors)
        row, column = tile * 16 + local % 16, local // 16
    units = fx.make_view(staging, fx.make_layout((rows * pitch, 4), (1, 1)))
    atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
    if const_expr(swizzled):
        # Shader Guide4.7.1:64 four-byte LDS banks. XOR the M16 row
        # with the vector column so contiguous input runs and transposed
        # output runs both spread their aligned B128 accesses across banks.
        address = (
            (row // 16 * vectors + column) * 16 + ((row % 16) ^ (column % 16))
        ) * 4
    elif const_expr(packed):
        address = (part * threads + tid) * 4
    else:
        address = row * pitch + column * 4
    if const_expr(rows * vectors % threads == 0):
        fx.copy(atom, fx.slice(units, (address, None)), fragment)
    else:
        if part * threads + tid < rows * vectors:
            fx.copy(atom, fx.slice(units, (address, None)), fragment)


@flyc.jit
def store_lds_pipeline(
    output: fx.Pointer,
    staging: fx.Pointer,
    destination: fx.Int32,
    hidden: fx.Constexpr[int],
    rows: fx.Constexpr[int],
    threads: fx.Constexpr[int],
    pitch: fx.Constexpr[int],
    banks: fx.Constexpr[int],
    lookahead: fx.Constexpr[int],
    output_cpol: fx.Constexpr[int],
    packed: fx.Constexpr[bool] = False,
    retain_tail: fx.Constexpr[int] = 0,
    swizzled: fx.Constexpr[bool] = False,
    thread_offset: fx.Int32 = 0,
):
    tid, dest = fx.Uint32(fx.thread_idx.x - thread_offset), fx.Uint32(destination)
    vectors = hidden // 32
    parts = (rows * vectors + threads - 1) // threads
    fragments = fx.make_rmem_tensor((4, parts), fx.Int32)
    out = view(output, fx.Int32, unit_elems=4, unit_stride=1)
    for part in range_constexpr(min(lookahead, parts)):
        read_payload_part(
            staging,
            fx.slice(fragments, (None, part)),
            tid,
            part,
            hidden,
            rows,
            threads,
            pitch,
            packed,
            swizzled,
        )
    previous = []
    for part in range_constexpr(parts):
        if const_expr(part + lookahead < parts):
            read_payload_part(
                staging,
                fx.slice(fragments, (None, part + lookahead)),
                tid,
                part + lookahead,
                hidden,
                rows,
                threads,
                pitch,
                packed,
                swizzled,
            )
        word_offset = (dest * vectors + part * threads + tid) * 4
        byte_offset = fx.Int32(word_offset * 4)
        offsets = fx.Vector.from_elements([byte_offset], fx.Int32)
        for keep in range_constexpr(min(banks - 1, part)):
            # The accepted bank helper's operand-only asm extends prior
            # XNACK sources across these LDS loads. Do not consume a future
            # fragment here: that would force its DScnt wait before this store.
            keep_fragments(previous[part - 1 - keep], 5, offsets, 1)
        value = fx.slice(fragments, (None, part)).load()
        if const_expr(rows * vectors % threads == 0):
            store(out, word_offset, value, fx.Int32, 4, cache_modifier=output_cpol)
        else:
            if part * threads + tid < rows * vectors:
                store(out, word_offset, value, fx.Int32, 4, cache_modifier=output_cpol)
        previous.append(
            fx.Vector.from_elements(
                [value[0], value[1], value[2], value[3], byte_offset], fx.Int32
            )
        )
        # Limit motion to the bounded preload window. This is the existing
        # compiler-only barrier, not an LDS or global completion fence.
        compiler_barrier()
    # Optional boundary retention is an isolated SSA-lifetime experiment.
    # The caller consumes these exact data/address operands after ScaleA
    # writes. LLVM still emits every real XACK/replay protection at reuse.
    tail = []
    for keep in range_constexpr(max(1, retain_tail)):
        for word in range_constexpr(5):
            value = fx.Int32(0)
            if const_expr(retain_tail > 0 and keep < parts):
                value = previous[parts - 1 - keep][word]
            tail.append(value)
    return fx.Vector.from_elements(tail, fx.Int32)
