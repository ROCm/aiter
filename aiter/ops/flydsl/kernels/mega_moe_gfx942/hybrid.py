# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The hybrid path's mega kernel: per expert, every full 256 rows (and a tail past
``tail_min`` rows) run as large_M tasks (``large_m/tasks.py``, two 128-row blocks each)
and the rest as main tasks of up to 128 rows (``main.py``, a variant every 16 rows),
in one persistent kernel on the main path's 128-row blocks: prep and plan write the task
list (``comm.hybrid_split``), ``mega.mega_kernel`` runs it. Both kinds have I / 128
GEMM1 and H / 256 GEMM2 tiles, so they pair and lag in the queues alike.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx

from . import main
from .hw import NO_PACKED_FP32
from .large_m import tasks as large
from .mega import POINTERS, kernel_params, mega_kernel

# Both engines' arguments; the large tasks' a2 scales ([I/128, rows]) apart from the
# main tasks' ([rows, I/128]).
PARAMS = kernel_params(
    POINTERS + ["pW1Exp", "pW2Exp", "pGuIds", "pRecvScaleT", "pA2ScaleT"]
)


def build_kernel(
    *,
    I,
    swiglu_limit=0.0,
    wide=False,
    bcm1=2,
    bcm2=2,
    a1_token=False,
    fp8w=False,
    route_out=False,
    **shape,
):
    """The hybrid mega kernel launcher (``main.tasks``' arguments; ``bcm1`` / ``bcm2``
    the main tasks' only)."""
    small = main.tasks(
        I=I,
        swiglu_limit=swiglu_limit,
        wide=wide,
        bcm1=bcm1,
        bcm2=bcm2,
        a1_token=a1_token,
        fp8w=fp8w,
        route_out=route_out,
        **shape,
    )
    big = large.tasks(
        I=I,
        swiglu_limit=swiglu_limit,
        wide=wide,
        block_m=main.BLOCK_M,
        a2s="pA2ScaleT",
        a1_token=a1_token,
        fp8w=fp8w,
        route_out=route_out,
        **shape,
    )
    assert (small.gate_tiles, small.down_tiles) == (big.gate_tiles, big.down_tiles)
    main_gate, main_down = small.gemm1, small.gemm2
    large_gate, large_down = big.gateup, big.down

    @flyc.jit
    def gate(t, task, tile, expert):
        """GEMM1 tile of a task (first block * 2 + large) -> the ticket the large
        task's epilogue took (-1: none)."""
        taken = fx.Int32(-1)
        if (task & 1) != 0:
            taken = large_gate(t, task >> 1, tile, expert)
        else:
            taken = main_gate(t, task >> 1, tile, expert)
        return taken

    @flyc.jit
    def down(t, task, tile, expert):
        taken = fx.Int32(-1)
        if (task & 1) != 0:
            taken = large_down(t, task >> 1, tile, expert)
        else:
            taken = main_down(t, task >> 1, tile, expert)
        return taken

    return mega_kernel(
        name=small.name.replace("_megamoe_ep_", "_megamoe_hybrid_", 1),
        params=PARAMS,
        # main's LDS struct: 64 KiB of i32 ``ab``, the A tile (4 packets) and B tile
        # after it that large_M's tasks stage (``large_m.kloop``)
        shared=small.shared,
        block_m=main.BLOCK_M,
        gate=gate,
        down=down,
        gate_tiles=small.gate_tiles,
        down_tiles=small.down_tiles,
        setup=small.setup,
        prefetch=True,
        small_chunks=True,
        tasks=True,
        attrs=NO_PACKED_FP32,
        wide=wide,
        a1_token=a1_token,
        **shape,
    )
