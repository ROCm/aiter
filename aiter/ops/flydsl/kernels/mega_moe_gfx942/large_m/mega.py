# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""large_M's tasks in the mega kernel (``mega.py``): GateUp and Down tiles of 256-row
blocks, A and W staged through LDS (``gateup.py``, ``down.py``).

Only GateUp(b, 0) waits for arrived[b]: it copies block b's A scales from recv_scale
[rows, K/128] into recv_scale_t [K/128, rows] (a K block's scale load of 16 rows then
touches one cache line instead of 16) and sets scaled[b], which the block's other GateUp
tiles wait for. GateUp writes a2 through to memory (sc1) and both waits invalidate only
the L1: all data a task waits for is in local memory, whose L2 lines are kept coherent by
probes, and nothing reads it before it is written within a launch. Both skip the MFMAs of
a block's 64-row packets past its valid rows and take the next ticket in their epilogue.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..atomic import lane0_add, spin_ge
from ..comm import SCHED_EXPECTED, layout
from ..hw import _u as _uniform
from ..mega import OOB_OFFSET, POINTERS, kernel_params, mega_kernel
from ..mem import _load_i32, _rsrc_of, raw_load, raw_store
from .down import down_task_emitter
from .gateup import gateup_task_emitter
from .kloop import SORT_BLOCK_M, SharedTiles

# The kernel's arguments: GateUp's row ids after w1's scales, the transposed A scales last.
PARAMS = kernel_params(POINTERS[:6] + ["pGuIds"] + POINTERS[6:] + ["pRecvScaleT"])


def build_kernel(
    *,
    H,
    I,
    topk,
    e_local,
    token_shift,
    producers,
    lag,
    xcds,
    npes,
    swiglu_limit=0.0,
    wide=False,
):
    """large_M's mega kernel launcher (``main.build_kernel``'s arguments): ``wide``
    addresses the receive rows and a2 from a 64-bit base per block; ``swiglu_limit`` > 0
    clamps gate and up (``gateup_task_emitter``)."""
    KB = H // 128
    ARRIVED = layout(e_local, npes)["ARRIVED"]
    gateup = gateup_task_emitter(I, H, topk, e_local, float(swiglu_limit), wide)
    down = down_task_emitter(H, I, topk, e_local, token_shift, wide)
    # Closures must hold the emitters themselves: FlyDSL's cache key only recurses into
    # callable closure values.
    emit_gateup, emit_down = gateup.emit, down.emit
    NG = gateup.n_tiles
    # The transpose: each thread copies half a row's scales with dwordx4 loads.
    assert KB % 8 == 0

    @flyc.jit
    def transpose_block_scales(t, block, expected, flag):
        """GateUp tile 0: block's A scales from recv_scale [rows, KB] into pRecvScaleT
        [KB, rows] (padding rows 0), then flag += 1. Thread t copies row t % 256, K
        blocks [KB/2 (t // 256), +KB/2)."""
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
        sorted_row = block * SORT_BLOCK_M + row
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
        # Only this block's routes: about two sources' worth, not the whole expert.
        expected = _uniform(
            _load_i32(
                _rsrc_of(a["pSched"], (SCHED_EXPECTED + 2 * num_blocks) * 4),
                (SCHED_EXPECTED + block) * 4,
            )
        )
        arrived = fx.Int64(fx.ptrtoint(a["pWs"])) + fx.Int64((ARRIVED + block) * 4)
        scaled = t.sched + fx.Int64((SCHED_EXPECTED + 2 * num_blocks + block) * 4)
        if t.wave == 0:
            # scaled[b] is set after arrived[b] was complete.
            if tile == 0:
                spin_ge(arrived, expected, "one-as")
            else:
                spin_ge(scaled, 1, "agent-one-as")
        gpu.barrier()
        if tile == 0:
            transpose_block_scales(t, block, expected, scaled)
        hook, holder = t.prefetch_hook()
        emit_gateup(
            t.lds,
            a["pRecvA"],
            a["pW1"],
            a["pA2"],
            a["pA2Scale"],
            a["pRecvScaleT"],
            a["pW1Scale"],
            a["pGuIds"],
            t.rows_cap,
            num_blocks,
            block,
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
        rows = _uniform(
            _load_i32(
                _rsrc_of(a["pSched"], (SCHED_EXPECTED + 2 * num_blocks) * 4),
                (SCHED_EXPECTED + block) * 4,
            )
        )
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
            a["pA2Scale"],
            a["pW2Scale"],
            a["pDownIds"],
            a["pRecvW"],
            npes << token_shift,
            num_blocks,
            block,
            tile,
            expert,
            t.tid,
            hook,
            rows,
        )
        return holder[0]

    return mega_kernel(
        name=(
            f"a8w4_megamoe_large_h{H}_i{I}_k{topk}_e{e_local}_t{token_shift}"
            f"_p{producers}_l{lag}"
            + (f"_lim{swiglu_limit:g}".replace(".", "p") if swiglu_limit else "")
            + f"_x{xcds}_n{npes}"
            + ("_wide" if wide else "")
        ),
        params=PARAMS,
        shared=SharedTiles,
        block_m=SORT_BLOCK_M,
        gate=gateup_task,
        down=down_task,
        gate_tiles=NG,
        down_tiles=down.n_tiles,
        H=H,
        topk=topk,
        e_local=e_local,
        token_shift=token_shift,
        producers=producers,
        lag=lag,
        xcds=xcds,
        npes=npes,
        wide=wide,
        prefetch=True,
        # No packed FP32 VALU: without it LLVM packs the FP32 math into 421
        # v_pk_{mul,fma,add}_f32 (with 491 more v_mov_b32 and 51 more s_nop around
        # them), and the kernel takes 5.5% longer at 512 and 2048 tokens per rank
        # and 2.2% at 8192 (MI308X, EP4 DeepSeek-V4.1-Flash a8w4, wq fp4,
        # bench_mega_moe_gfx942.py, three runs each). FlyDSL 0.5.3 has no public
        # target-feature option (no compile hint carries one): llvm.passthrough
        # forwards the LLVM function attribute.
        attrs={"llvm.passthrough": [["target-features", "-packed-fp32-ops"]]},
    )
