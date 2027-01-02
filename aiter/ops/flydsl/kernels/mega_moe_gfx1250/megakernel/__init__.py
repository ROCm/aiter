# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MegaMoE megakernel: quant, dispatch, GEMM1, GEMM2 and combine as ONE kernel
(gfx1250).

The single-kernel counterpart of the staged compact path (plan, quant,
dispatch, GEMM1, GEMM2 + EP scatter, combine sync, reduce: seven launches),
after the gfx950 small-M MegaMoE (ROCm/aiter#6881). Two layouts share one
protocol: slots (fixed per-expert slots, for small steps) and compact (the
staged compact layout, with bounds in config.compact_variants). Every CTA of an
all-resident grid of 4-wave CTAs runs the same phases:

1. DISPATCH, slots. One wave per local route (token, k) reserves a slot of the
   destination expert with one SCOPE_SYS atomic on that rank's
   ``running[parity][expert]``, quantizes the token's row to the fp4 wire in
   registers (the staged quant's bytes) and stores the row and its
   ``(meta, w)`` rowmap pair into the slot. The waves completing this rank's
   slot atomics, then its row stores, publish ``reserved[rank]`` and
   ``src_done[rank]`` to every destination.
2. PLAN. CTA 0 alone polls the peers' flags, reads the expert counts and
   publishes them in ``PLAN_REPS`` replicas; each CTA lays the m-tiles
   (expert-major, ``tile_m`` rows) out in LDS from its replica. CTA 0 then
   opens the rows-landed gates.
3. GEMM. One dynamic queue: every GEMM1 item ``(m, n)``, then every GEMM2
   item, the bodies of ``build_gemm_a8w4_tdm_task``. GEMM1 (act + fp4 quant
   into a2) waits for the rows-landed gate and publishes ``g1_ready[m]`` once
   an m-tile's items are done; GEMM2 waits for ``g1_ready`` and scatters each
   weighted row into its token owner's ``comb_inp`` slot.
4. CLOSE. The count completing this rank's GEMM2 units stores the generation
   into every peer's ``comb_flag[rank]``.
5. REDUCE. Once every peer closed, each token's top-k slots are summed in k
   order in fp32, the staged reduce's arithmetic: the output is bitwise the
   staged one.

compact replaces 1. with a count-first dispatch
on the staged compact layout (expert-major, each expert padded to ``tile_m``,
sources in rank order), so its rows, m-tiles and GEMMs are the staged path's:

1a. TALLY. CTAs 1..T count chunks of this rank's routes per segment (a
    destination rank's expert) and take each route's rank in its segment; the
    last tally CTA sends the segment totals, tagged with the launch's 16-bit
    tag, into every peer's X1 row for this source.
1b. LAYOUT. CTA 0 waits until every X1 row carries this launch's tag, lays
    every destination's segments out (all ranks compute the same layout),
    publishes this rank's send bases and opens the send gates.
1c. SEND. One wave per token quantizes its row and stores it, with its rowmap
    pair, at each route's row.

DSV4.1 Flash EP4 (384 routed experts, top-6, SiLU, A4W4, BF16 combine)
can stay on compact through 32768 tokens/rank, including ordinary unplaced
weights. Placed decode can reserve a whole local expert run with one remote
atomic. Compact STREAM uses the smaller GEMM body for half-full tiles and
passes packed activations directly to GEMM2. With the 128-row tile, all
ranks use X1 to agree on moving a suffix of one hot expert to a helper if
the projected peak of the pair drops by at least 16 tiles. A placement
mismatch vetoes that move. The helper keeps its original route and return
indices and waits for both projections' weights, scales and placement data.
This is per-launch work redistribution, not a persistent expert remapping.

Forward progress: dispatch waits only on the peers' tallies (compact);
the plan waits only on dispatch. Helper copies use producers with no
static GEMM assignment. The EP4 interleaved queues give every GEMM2
item strictly earlier GEMM1 tickets and wait for their actual completion.
The reduce waits for the required peer closes; a rank with no live routes
still joins the reuse fence. No other kernel may hold CUs while this one
runs; a wait traps after ``TIMEOUT_S`` unless ``AITER_DMK_NOTRAP`` is set.

Cross-launch reuse: rank s writes rank d's rows, rowmap and counters in launch
L+1 only after its launch L ended, which needed d's close of L, which comes
after d's last read of them in L. ``comb_inp`` rows on s are written in L+1
only for tokens s produced in L+1. compact sends to d only once d's X1 row of
the same launch arrived; the staged path, which shares ``disp_out``,
``ep_rowmap`` and ``comb_inp``, waits for d's counts likewise. A slots kernel
that reduces on arrival ends without every peer's close: s may enter L + 1
while d is in L, no further (its plan needs d's reservations of L + 1). Its
rows and rowmap alternate by launch, a set per kernel.

Modules: ``config`` (tiles, switches, admission, arena regions), ``protocol``
(control block, entry ticket, waits and gates, plan, GEMM queue, close,
reduce), ``dispatch_slots`` / ``dispatch_compact`` (phase 1. of each layout),
``kernel`` (make_megakernel) and ``host`` (the MegaKernel classes).
"""

from .config import (
    compact_reason,
    compact_regions,
    compact_variants,
    read_megakernel,
    slots_reason,
    slots_regions,
    slots_variants,
)
from .host import (
    CompactMega,
    CompactMegaSet,
    MegaKernel,
    SlotsMega,
    SlotsMegaSet,
)
from .kernel import (
    make_megakernel,
)
from .protocol import (
    ctl_arena_bytes,
    ctl_words,
    epr_pad,
)

__all__ = [
    "CompactMega",
    "CompactMegaSet",
    "MegaKernel",
    "SlotsMega",
    "SlotsMegaSet",
    "compact_reason",
    "compact_regions",
    "compact_variants",
    "ctl_arena_bytes",
    "ctl_words",
    "epr_pad",
    "make_megakernel",
    "read_megakernel",
    "slots_reason",
    "slots_regions",
    "slots_variants",
]
