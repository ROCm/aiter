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
def store_banked_payload(
    output: fx.Pointer,
    staging: fx.Pointer,
    destination: fx.Int32,
    hidden: fx.Constexpr[int],
    rows: fx.Constexpr[int],
    threads: fx.Constexpr[int],
    pitch: fx.Constexpr[int],
    group: fx.Constexpr[int],
    banks: fx.Constexpr[int],
    output_cpol: fx.Constexpr[int],
    keep_addresses: fx.Constexpr[bool] = False,
):
    # Named subgroups pass their own thread count. Full-WG calls fold this
    # modulo using known_block_size; every output owner stays unchanged.
    tid, dest = fx.Uint32(fx.thread_idx.x) % threads, fx.Uint32(destination)
    vectors = hidden // 32
    units = fx.make_view(staging, fx.make_layout((rows * pitch, 4), (1, 1)))
    atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
    out = view(output, fx.Int32, unit_elems=4, unit_stride=1)
    parts = (rows * vectors + threads - 1) // threads
    batches = (parts + group - 1) // group
    previous = []
    for batch in range_constexpr(batches):
        fragments = fx.make_rmem_tensor((4, group), fx.Int32)
        for item in range_constexpr(group):
            unit = (batch * group + item) * threads + tid
            if unit < rows * vectors:
                if const_expr(16 * vectors % threads == 0):
                    # Full M16 tiles have an integral number of thread
                    # stripes. Resolve their tile index at specialization
                    # time rather than dividing a dynamic unit by 3584.
                    per_tile = 16 * vectors // threads
                    part = batch * group + item
                    row = part // per_tile * 16 + tid % 16
                    column = part % per_tile * (threads // 16) + tid // 16
                elif const_expr(threads == 1024 and vectors * 16 >= threads):
                    # Resolve fixed M16 stripes at specialization time. Only
                    # a crossing stripe needs a comparison rather than the
                    # non-power-of-two division (H7168: 3584 vectors/tile).
                    part = batch * group + item
                    first_tile = part * threads // (16 * vectors)
                    last_tile = ((part + 1) * threads - 1) // (16 * vectors)
                    tile = fx.Uint32(first_tile)
                    if const_expr(first_tile != last_tile):
                        edge = (first_tile + 1) * 16 * vectors - part * threads
                        tile = tile + fx.Uint32(tid >= edge)
                    row = tile * 16 + tid % 16
                    column = part * (threads // 16) + tid // 16 - tile * vectors
                else:
                    tile, local = unit // (16 * vectors), unit % (16 * vectors)
                    row, column = tile * 16 + local % 16, local // 16
                fx.copy(
                    atom,
                    fx.slice(units, (row * pitch + column * 4, None)),
                    fx.slice(fragments, (None, item)),
                )
        word_offsets, byte_offsets = [], []
        for item in range_constexpr(group):
            unit = (batch * group + item) * threads + tid
            word_offset = (dest * vectors + unit) * 4
            word_offsets.append(word_offset)
            byte_offsets.append(fx.Int32(word_offset * 4))
        current_offsets = fx.Vector.from_elements(byte_offsets, fx.Int32)
        # Retain up to banks-1 prior groups across these new LDS loads. No
        # payload crosses a WG or changes its exact APRE M16 destination.
        for keep in range_constexpr(min(banks - 1, batch)):
            keep_fragments(
                previous[batch - 1 - keep],
                group * (5 if const_expr(keep_addresses) else 4),
                current_offsets,
                group if const_expr(keep_addresses) else 0,
            )
        retained = []
        for item in range_constexpr(group):
            unit = (batch * group + item) * threads + tid
            value = fx.slice(fragments, (None, item)).load()
            for word in range_constexpr(4):
                retained.append(value[word])
            word_offset = word_offsets[item]
            if const_expr(keep_addresses):
                # tensor_shim turns this DWORD index into a byte offset.
                # Retain that exact i32 expression, so both address and
                # data sources can remain available for XNACK replay.
                retained.append(current_offsets[item])
            if unit < rows * vectors:
                store(out, word_offset, value, fx.Int32, 4, cache_modifier=output_cpol)
        previous.append(fx.Vector.from_elements(retained, fx.Int32))
