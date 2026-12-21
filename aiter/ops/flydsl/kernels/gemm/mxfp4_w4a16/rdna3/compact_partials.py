# SPDX-License-Identifier: MIT

"""Split-K workspace limited to live rows of a tiny gfx11 WMMA tile."""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf


def reduce_tiny_m_partials(
    c, partials, counters, group, split_id, lane, rows, tile_n, splits, store_output
):
    # For a wave32 WMMA fragment, a lane owns one column and either the
    # even or odd rows. Each additional N tile has eight row slots.
    slots = (rows + 1) // 2
    lanes = 16 if rows == 1 else 32
    columns = tile_n // 16
    tile_values = columns * slots * lanes

    def reduce():
        group_offset = group * splits * tile_values
        for column in fx.range_constexpr(columns):
            for slot in fx.range_constexpr(slots):
                offset = group_offset + split_id * tile_values + (column * slots + slot) * lanes + lane
                value = fx.make_view(fx.get_iter(partials) + offset, fx.make_layout(1, 1))
                value[0] = c[column * 8 + slot]

        counter = fx.get_iter(counters) + group * 32 + lane
        arrived = fx.atomic_add(
            counter, 1, ordering=fx.AtomicOrdering.AcqRel, syncscope=fx.rocdl.SyncScope.Agent
        )
        final = scf.IfOp((arrived == splits - 1).ir_value(), [], has_else=False)
        with ir.InsertionPoint(final.then_block):
            c.fill(0)
            for part in fx.range_constexpr(splits):
                for column in fx.range_constexpr(columns):
                    for slot in fx.range_constexpr(slots):
                        offset = group_offset + part * tile_values + (column * slots + slot) * lanes + lane
                        value = fx.make_view(fx.get_iter(partials) + offset, fx.make_layout(1, 1))
                        reg = column * 8 + slot
                        c[reg] = c[reg] + value[0]
            store_output()
            fx.generic_store(
                counter, fx.Int32(0), memory_order=fx.AtomicOrdering.Release,
                syncscope=fx.rocdl.SyncScope.Agent,
            )
            scf.yield_([])

    if rows == 1:
        active = scf.IfOp((lane < 16).ir_value(), [], has_else=False)
        with ir.InsertionPoint(active.then_block):
            reduce()
            scf.yield_([])
    else:
        reduce()
