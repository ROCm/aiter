# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""large_M's tasks in the mega kernel: GateUp and Down tiles of 256-row blocks
(``gateup.py``, ``down.py``), also the hybrid path's large tasks (``tasks``). GateUp(b,
0) waits for arrived[b], transposes block b's A scales into recv_scale_t [K/128, rows]
(one cache line per 16 rows' K block) and sets scaled[b] for the block's other tiles
(with one A scale per token every tile waits for arrived[b] and reads recv_scale). Waits
invalidate only the L1: every awaited write is in local memory, whose L2 lines probes
keep coherent.
"""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..atomic import lane0_add, spin_ge
from ..comm import SCHED_EXPECTED, layout
from ..hw import NO_PACKED_FP32
from ..hw import _u as _uniform
from ..mega import OOB_OFFSET, POINTERS, kernel_params, mega_kernel
from ..mem import _load_i32, _rsrc_of, raw_load, raw_store
from .down import down_task_emitter
from .gateup import gateup_task_emitter
from .kloop import SORT_BLOCK_M, SharedTiles

# The kernel's arguments: GateUp's row ids after w1's scales, the transposed A scales last.
PARAMS = kernel_params(POINTERS[:6] + ["pGuIds"] + POINTERS[6:] + ["pRecvScaleT"])


def tasks(
    *,
    I,
    swiglu_limit=0.0,
    wide=False,
    block_m=SORT_BLOCK_M,
    a2s="pA2Scale",
    a1_token=False,
    **shape,
):
    """large_M's GEMM tasks -> SimpleNamespace(gateup, down, gate_tiles, down_tiles) for
    ``mega_kernel`` (``main.tasks``' layer arguments; swiglu_limit > 0 clamps gate and
    up). ``block_m``: the rows of the kernel's blocks, whose expected rows, arrived and
    done counters and scale flag a task uses: 256 (large_M: a task is a block) or 128
    (hybrid: a task spans two blocks, ``block`` the first); ``a2s``: the argument of the
    transposed a2 scales; ``a1_token``: one A scale per token (else per 128-K group)."""
    H, topk, e_local, npes = shape["H"], shape["topk"], shape["e_local"], shape["npes"]
    token_shift = shape["token_shift"]
    KB = H // 128
    ARRIVED = layout(e_local, npes)["ARRIVED"]
    PER = SORT_BLOCK_M // block_m  # blocks per task
    assert PER in (1, 2), block_m
    gateup = gateup_task_emitter(
        I, H, topk, e_local, float(swiglu_limit), wide, a1_token
    )
    down = down_task_emitter(H, I, topk, e_local, token_shift, wide)
    # Closures must hold the emitters themselves: FlyDSL's cache key only recurses into
    # callable closure values.
    emit_gateup, emit_down = gateup.emit, down.emit
    NG = gateup.n_tiles
    # The transpose: each thread copies half a row's scales with dwordx4 loads.
    assert KB % 8 == 0

    def task_rows(a, block):
        """(expected rows of each of the task's blocks, of the task)."""
        rsrc = _rsrc_of(a["pSched"], (SCHED_EXPECTED + 2 * a["num_blocks"]) * 4)
        rows = [
            _uniform(_load_i32(rsrc, (SCHED_EXPECTED + i + block) * 4))
            for i in range(PER)
        ]
        return rows, sum(rows[1:], rows[0])

    @flyc.jit
    def transpose_block_scales(t, row0, expected, flag):
        """GateUp tile 0: the A scales [rows, KB] of the block from row0 on ->
        pRecvScaleT [KB, rows] (padding 0), then flag += 1; thread t copies half of row t %
        256."""
        # An opaque copy of rows_cap: with rows_cap itself, LLVM merges the products
        # here and the GateUp's equal ones into a VGPR phi after this branch, and wraps
        # the GateUp's row-id and K-loop scale loads (their descriptor and soffset) in
        # waterfall loops. Raw asm: FlyDSL 0.5.3 has no stable opaque value. With
        # rows_cap itself the kernel has 248 more instructions (gfx942 compile-only
        # probe, wq fp4).
        rows = fx.Int32(
            llvm.inline_asm(
                T.i32,
                [t.rows_cap.ir_value()],
                "s_mov_b32 $0, $1",
                "=s,s",
                has_side_effects=True,
            )
        )
        src = _rsrc_of(t.a["pRecvScale"], rows * (KB * 4))
        dst = _rsrc_of(t.a["pRecvScaleT"], rows * (KB * 4))
        row = t.tid % SORT_BLOCK_M
        half = _uniform(t.tid // SORT_BLOCK_M)
        sorted_row = row0 + row
        src_offset = (row < expected).select(
            sorted_row * (KB * 4) + half * (KB * 2), fx.Int32(OOB_OFFSET)
        )
        parts = [
            Vec(raw_load(T.i32x4, src, src_offset + i * 16))
            for i in range_constexpr(KB // 8)
        ]
        for i in range_constexpr(KB // 2):
            raw_store(
                parts[i // 4][i % 4].ir_value(),
                dst,
                sorted_row * 4,
                (half * (KB // 2) + i) * rows * 4,
                aux=16,
            )
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if t.wave == 0:
            lane0_add(t.lane, flag, 1)

    @flyc.jit
    def gateup_task(t, block, tile, expert):
        a, num_blocks = t.a, t.a["num_blocks"]
        # Only this task's routes: about two sources' worth, not the whole expert.
        rows, expected = task_rows(a, block)
        arrived = [
            fx.Int64(fx.ptrtoint(a["pWs"])) + fx.Int64((ARRIVED + i + block) * 4)
            for i in range_constexpr(PER)
        ]
        scaled = t.sched + fx.Int64((SCHED_EXPECTED + 2 * num_blocks + block) * 4)
        if t.wave == 0:
            if const_expr(a1_token):
                # no transpose: every tile waits for the rows
                for i in range_constexpr(PER):
                    spin_ge(arrived[i], rows[i], "one-as")
            else:
                # scaled[b] is set after arrived[b] was complete.
                if tile == 0:
                    for i in range_constexpr(PER):
                        spin_ge(arrived[i], rows[i], "one-as")
                else:
                    spin_ge(scaled, 1, "agent-one-as")
        gpu.barrier()
        # a trace-time condition around a runtime one: not one `and`
        if const_expr(not a1_token):  # noqa: SIM102
            if tile == 0:
                transpose_block_scales(t, block * block_m, expected, scaled)
        hook, holder = t.prefetch_hook()
        emit_gateup(
            t.lds,
            a["pRecvA"],
            a["pW1"],
            a["pA2"],
            a[a2s],
            a["pRecvScale" if a1_token else "pRecvScaleT"],
            a["pW1Scale"],
            a["pGuIds"],
            t.rows_cap,
            t.rows_cap,
            block * block_m,
            tile,
            expert,
            t.tid,
            hook,
            expected,
        )
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if t.wave == 0:
            done = t.sched + fx.Int64((SCHED_EXPECTED + num_blocks + block) * 4)
            lane0_add(t.lane, done, 1)
        return holder[0]

    @flyc.jit
    def down_task(t, block, tile, expert):
        a, num_blocks = t.a, t.a["num_blocks"]
        # issued before the wait, which hides its latency
        _, rows = task_rows(a, block)
        if t.wave == 0:
            done = t.sched + fx.Int64((SCHED_EXPECTED + num_blocks + block) * 4)
            spin_ge(done, NG, "agent-one-as")
        gpu.barrier()
        hook, holder = t.prefetch_hook()
        emit_down(
            t.lds,
            a["pA2"],
            a["pW2"],
            a["pOutTable"],
            a[a2s],
            a["pW2Scale"],
            a["pDownIds"],
            a["pRecvW"],
            npes << token_shift,
            t.rows_cap,
            block * block_m,
            tile,
            expert,
            t.tid,
            hook,
            rows,
        )
        return holder[0]

    return SimpleNamespace(
        gateup=gateup_task, down=down_task, gate_tiles=NG, down_tiles=down.n_tiles
    )


def build_kernel(*, I, swiglu_limit=0.0, wide=False, a1_token=False, **shape):
    """large_M's mega kernel launcher (``tasks``' arguments)."""
    H, topk, e_local, npes = shape["H"], shape["topk"], shape["e_local"], shape["npes"]
    m = tasks(I=I, swiglu_limit=swiglu_limit, wide=wide, a1_token=a1_token, **shape)
    return mega_kernel(
        name=(
            f"a8w4_megamoe_large_h{H}_i{I}_k{topk}_e{e_local}_t{shape['token_shift']}"
            f"_p{shape['producers']}_l{shape['lag']}"
            + (f"_lim{swiglu_limit:g}".replace(".", "p") if swiglu_limit else "")
            + f"_x{shape['xcds']}_n{npes}"
            + ("_wide" if wide else "")
            + ("_a1t" if a1_token else "")
        ),
        params=PARAMS,
        shared=SharedTiles,
        block_m=SORT_BLOCK_M,
        gate=m.gateup,
        down=m.down,
        gate_tiles=m.gate_tiles,
        down_tiles=m.down_tiles,
        prefetch=True,
        attrs=NO_PACKED_FP32,
        wide=wide,
        a1_token=a1_token,
        **shape,
    )
