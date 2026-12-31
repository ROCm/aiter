# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The megakernel's host-side configuration: the switch and the step ranges,
the GEMM tiles of each layout, the admission checks, the arena regions and
the row capacities."""

from __future__ import annotations

import os

from ..config import _WAVE_SIZE as WAVE
from ..config import read_megakernel
from .protocol import (
    COMPACT_SCRATCH_MAX,
    SEG_BITS,
    TALLY_MAX,
    TALLY_MAXR,
    compact_scratch_bytes,
    ctl_arena_bytes,
    epr_pad,
    segs_pad,
    src_off,
)

#: AITER_MEGAKERNEL=1 runs steps whose receive bound is at most SLOTS_RECV
#: tokens on slots and larger steps below COMPACT_MAX_TOKENS per rank on
#: compact; eligible DSV4.1 Flash and MiniMax-M3.1 instances extend that
#: range (see compact_variants). Larger steps run the staged path.
#: A step's size is its receive
#: bound per rank (``recv_token_bound``, else ``world * max_tokens_per_rank``),
#: the same on every rank, so every rank picks the same path. The caps are
#: receive bounds, not tokens per rank: slots' cost follows the rows a rank
#: receives, so a cap measured at one world size holds at another (a per-rank
#: cap tuned at EP4 would double the rows slots serves at EP8).
SLOTS_RECV = 2048
#: SLOTS_RECV by (hidden, inter, world) where a world size moves the crossover.
#: DSV4.1 Flash at real 2-node EP8 (48 experts a rank, uniform routing, 61
#: layers, us a layer as the bench prints it), slots 64-row tile / compact
#: 128-row tile: 320 tokens per rank 139.3 / 156.8, 384 147.6 / 160.7, 448
#: 167.0 / 162.3, 512 177.2 / 173.3: 384 tokens per rank (3072).
SLOTS_RECV_BY_SHAPE = {
    (5120, 2304, 8): 3072,  # DSV4.1 Flash, EP8
}
#: With IOD-placed weights (AITER_MOE_LOC) slots runs steps whose receive
#: bound is at most this, by (hidden, inter): placed, slots claims by IOD
#: domain, and compact's 128-row tile is faster past it. Where it crosses
#: depends on the model: compact's fixed cost (every expert's weights read
#: once, the dispatch ahead of the first m-tile) weighs more with more experts
#: per rank and fewer rows each. Measured at world 4 (the caps are 4x the
#: tokens per rank below). EP4, MoE alone, steady state at the power limit,
#: us/layer, slots / compact:
#: - DeepSeek-R1 (recorded routing): 128 tokens 129.6 / 145.9, 192 150.9 /
#:   154.9, 256 173.5 / 159.3, 384 195.0 / 176.8.
#: - DSV4.1 Flash (uniform routing): 512 tokens 168.5 / 184.4, 768 173.8 /
#:   189.5, 896 195.6 / 193.5, 1024 203.4 / 195.2.
#: - Kimi-K3 (SiTUv2, uniform routing; EP4 simulating EP8 / EP16, per-rank
#:   bound in tokens; us/layer with the bench's glue): 512 138.8 / 165.8,
#:   640 216.8 / 252.3, 768 150.0 / 171.4 and 230.7 / 256.0, 896 274.1 / 273.6,
#:   1024 187.1 / 178.1 and 314.6 / 281.8.
SLOTS_RECV_PLACED = {
    (7168, 2048): 768,  # DeepSeek-R1
    (5120, 2304): 3072,  # DSV4.1 Flash
    (3584, 3072): 3072,  # Kimi-K3
    None: 1024,
}
COMPACT_MAX_TOKENS = 8192
M31_PREFILL_TOKENS = 16384
M31_DECODE_TOKENS = 120
M31_IOD_DECODE_TOKENS = 128
# The 48-CTA shared tile uses the same cutoffs on the local token count.
M31_M32_TOKENS = 92
M31_IOD_M32_TOKENS = 108

# AITER_EP8_RANK_LOAD / AITER_EP16_RANK_LOAD: set identically before sizing the
# arena, placing weights or constructing a pipeline; never read device counts
# on the host during forward/capture. The profile is peak / mean rank rows
# from a representative batch, not the local rank's load.
DSV_BALANCED_MAX = 1.25
DSV_BALANCED_TOKENS = 384  # EP16, placed weights
# With batched reservations the M64 slots tile handles skewed steps too.
# Real EP8, 384 tokens/rank, Zipf(1), plain weights: 255 -> 188 us/layer.
EP8_SLOTS_TOKENS = 512
EP8_SKEWED_SLOTS_TOKENS = 416
EP8_SPLIT_AFTER = 896
EP16_SPLIT_AFTER = 2048

# DSV4.1 Flash EP4 (routed SiLU, no shared replicas). Keep the predicates
# collective: a layer can fail to place one of its weights on just one rank.
# The compact X1 exchange, not a host-side lookup, decides whether that
# layer may move work to another rank. Plain weights retain the stock
# selection below the staged cutoff. Placed weights use slots followed by
# the two-CTA STREAM schedule, including uneven DP prefill steps.
EP4_MAX_TOKENS = 32768
EP4_SLOTS_TOKENS = 128  # small-instance reservation protocol (kernel.py)
# Larger instances use ordinary M32 slots through 16 rows/expert, then
# M64 with batched reservations through 32 rows/expert.
EP4_PLACED_SLOTS_TOKENS = 512
EP4_PREFILL_TOKENS = 8192
DSV_24_WIDE_TOKENS = 160  # 40 rows per local expert at top-6


def _m31_recipe(config) -> bool:
    """M3.1 with the FP4 compact dispatch and fused scatter.

    Use only collective configuration here. In particular, a rank with
    no local input still serves the same receive bound as its peers.
    """
    geo = config.geometry
    shape = (config.hidden_dim, geo.inter_dim, geo.experts, config.topk)
    if shape != (6144, 3072, 128, 4) or config.combine_quant != "none":
        return False
    from aiter import ActivationType

    return (
        config.recipe.compute.activation == ActivationType.Swiglu
        and _mega_reason(config, COMPACT_TILES[-1][1]) is None
    )


def _m31_prefill(config) -> bool:
    return (
        config.world_size in (2, 4)
        and COMPACT_MAX_TOKENS
        <= config.geometry.max_tokens_per_rank
        <= M31_PREFILL_TOKENS
        and _m31_recipe(config)
        and (os.environ.get("AITER_MOE_LOC", "0").strip() or "0") in ("0", "1")
    )


def _m31_decode(config) -> bool:
    return (
        config.world_size == 8
        and _m31_recipe(config)
        and (os.environ.get("AITER_MOE_LOC", "0").strip() or "0") in ("0", "1")
    )


def _m31_ep16(config) -> bool:
    """M3.1 decode at EP16 (8 experts a rank) with unplaced weights."""
    from ..s1f_ctl import iod_placement_reason

    return (
        config.world_size == 16
        and iod_placement_reason() is None
        and _m31_recipe(config)
    )


def _on_arrival(config) -> bool:
    """Decode that sums a token once its slots hold data (slots_arrival_layout),
    wherever the weights live."""
    return _m31_ep16(config) or _m31_decode(config)


def _dsv_recipe(config, *worlds) -> bool:
    """The specialized protocols require the full 384 routed experts."""
    return (
        config.world_size in worlds
        and config.geometry.experts == 384
        and _dsv_stream_compatible(config)
    )


def _dsv_stream_compatible(config) -> bool:
    """STREAM eligibility known collectively, before any rank's weights exist."""
    geo = config.geometry
    loc = os.environ.get("AITER_MOE_LOC", "0").strip() or "0"
    if (
        (config.hidden_dim, geo.inter_dim, config.topk) != (5120, 2304, 6)
        or not 32 <= geo.max_tokens_per_rank <= EP4_MAX_TOKENS
        or not read_megakernel()
        or loc not in ("0", "1")
    ):
        return False
    from aiter import ActivationType

    from ..s1f_ctl import iod_placement_reason

    return (
        config.recipe.compute.activation == ActivationType.Silu
        and config.combine_quant == "none"
        and _mega_reason(config, COMPACT_TILES[-1][1]) is None
        and (
            loc == "0"
            or (
                iod_placement_reason() is not None
                and _reads_placed(COMPACT_TILES[-1][1], config)
            )
        )
    )


def _dsv_ep4(config) -> bool:
    """DSV4.1 Flash at EP4. Plain weights take it from EP4_PREFILL_TOKENS on."""
    loc = os.environ.get("AITER_MOE_LOC", "0").strip() or "0"
    if loc == "0" and config.geometry.max_tokens_per_rank < EP4_PREFILL_TOKENS:
        return False
    return _dsv_recipe(config, 4)


def _dsv_stream(config) -> bool:
    """DSV4.1 Flash at EP8 / EP16."""
    return _dsv_recipe(config, 8, 16)


def _dsv_24_local(config) -> bool:
    """The four-rank DSV4.1 shard with EP16's 24 experts per rank."""
    return (
        config.world_size == 4
        and config.experts_per_rank == 24
        and _dsv_stream_compatible(config)
    )


def ep4_shard(layout):
    """One helper expert, in the existing unplaced or 512 x 128 layout.

    W13 has four paired units plus the ninth column's pair. W2 has five
    pairs; its 90 local scale stages can start 0, 2, 4 or 6 stages into
    the first pair. Twelve 32 KiB pairs cover them even at the last expert.
    The header holds the generation and two rebased phase rows.
    """
    if layout == "plain":
        # Each projection is contiguous by expert. 30 CTAs, four waves,
        # four rounds. One wave can hold all four pieces in LDS together.
        n = 5120 * 2304
        sizes = (n, n // 16, n // 2, n // 32)
        chunks = tuple(s // 480 for s in sizes)
        return {
            "sizes": sizes,
            "chunks": chunks,
            "positions": tuple(sum(chunks[:i]) for i in range(4)),
            "offsets": tuple(256 + sum(sizes[:i]) for i in range(4)),
            "size": 256 + sum(sizes),
            "lds": 4 * sum(chunks),
        }
    if layout != "iod":
        raise ValueError(f"unknown EP4 helper layout: {layout}")
    lengths = (800, 50, 360, 24)  # 16 KiB granules, payload / scales per GEMM
    return {
        "granules": sum(lengths),
        "offsets": tuple(1024 + (sum(lengths[:i]) << 14) for i in range(4)),
        "size": 1024 + (sum(lengths) << 14),
        "lds": 4 * 2 * 16384,
    }


#: slots' GEMM tiles: the a4w4 CSV's decode row for this shape family. The
#: staged optimum (t16x512x128 b2 GEMM1) is slower here: its m-tiles finish
#: later and GEMM2 waits on them. A tile never changes the bits (every output
#: element sums K in the same order).
SLOTS_TILE = dict(  # noqa: C408 - the builder's keyword names
    tile_m=16,
    tile_n=256,
    tile_k=256,
    num_buffers=3,
    tile_n2=512,
    tile_k2=128,
    num_buffers2=3,
)
#: Deeper pipelines for the 16-row tile: with few rows an item is bound by the
#: bytes a CTA keeps in flight, not by HBM. The 64-row tile's 4 stages do not
#: fit 2 CTAs per CU.
SLOTS_TILE_M16 = dict(  # noqa: C408 - the builder's keyword names
    num_buffers=4,
    tile_k2=256,
    num_buffers2=2,
)
#: Tokens per rank past which the 32-row, then the 64-row tile is faster. The
#: 64-row switch by (hidden, inter): it pays once an expert's rows pass 32
#: (a 32-row tile then runs a second, mostly empty m-tile). MiniMax-M3.1
#: (128 experts, top-4 + 1 shared replica) reaches that sooner: EP4, MoE alone,
#: us a layer, 32 -> 64 rows: 192 tokens per rank 96.6 -> 99.7, 224 104.1 ->
#: 101.4, 256 115.2 -> 102.6. Both by (hidden, inter[, world]) (by_shape).
#: DSV4.1 Flash at EP2 (192 experts a rank, uniform routing, MoE alone, two
#: interleaved repeats, us a layer) keeps the 16-row tile to 256 tokens per
#: rank and the 32-row tile to 512: 128 tokens 32 -> 16 rows (with
#: SLOTS_WEIGHT_TDM_TOKENS) 269.2 -> 263.3, 256 281.7 -> 275.0, 512 64 -> 32
#: rows 314.5 -> 296.9; 1024 stays on 64 (32 rows 394.9 against 345.8). At
#: EP4 (96 a rank) the 16-row tile also serves 128: 170.6 -> 167.7.
SLOTS_TILE_M32_TOKENS = {
    (5120, 2304, 2): 256,  # DSV4.1 Flash, EP2
    (5120, 2304, 4): 128,  # DSV4.1 Flash, EP4
    None: 64,
}
#: DSV4.1 Flash at real 2-node EP8 (48 a rank, with SLOTS_WEIGHT_TDM_TOKENS),
#: 16 / 32 / 64 rows: 64 tokens per rank 114.0 / 115.4 / -, 128 - / 120.3 /
#: 125.3, 192 - / 127.2 / 128.9, 256 - / 148.4 / 133.7.
SLOTS_TILE_M64_TOKENS = {
    (6144, 3072): 192,  # MiniMax-M3.1
    (5120, 2304, 2): 512,  # DSV4.1 Flash, EP2
    (5120, 2304, 8): 192,  # DSV4.1 Flash, EP8
    None: 256,
}
#: Slots' tile by step, for shapes whose best m tile changes within one
#: instance: ((rows an expert up to which a step runs the tile, tile_m), ...),
#: the last with None for every larger step, ascending. A step's rows an
#: expert are its receive bound x topk / experts, the shared replicas counted.
#: Each tile is its own kernel (slots_variants), as compact's are. An instance
#: sized for a large step (the model's max_tokens_per_rank) used to run its
#: one tile on every step, so decode ran the 64-row tile. MiniMax-M3.1 (128
#: experts, top-4), real instance sizing (max_tpr 16384, 256 tokens per rank
#: at EP8), MoE alone, us a layer, 64 / 32 / 16-row tile: EP8 simulated (-e 64,
#: 0.25 rows an expert a token per rank) 8 tokens per rank 74.0 / 69.2 / 65.2,
#: 32 76.5 / 72.6 / 68.5, 48 76.5 / 72.6 / 70.6, 64 77.7 / 72.7 / 76.7, 96 67.1
#: / 75.2 / 88.3, 128 71.3 / 91.7 / 98.5; EP4 (-e 128, 0.15 rows) 8 85.1 / 80.9
#: / 78.0, 32 96.6 / 91.2 / 88.9, 64 95.6 / 91.7 / 90.2, 128 96.8 / 92.7 /
#: 104.4, 192 99.0 / 95.2 / 131.7, 256 100.8 / 114.5 / 155.3. The 16 -> 32
#: switch is at about 13 rows an expert, 32 -> 64 at about 23. Those are
#: uniform routes; a served decode's are skewed (AgentX, EP4: Zipf ~0.8 over
#: the experts) and its hot experts hold several 16-row m-tiles while the
#: step's mean is still below 13 rows. EP4, --routing zipf --zipf_s 0.8,
#: us a layer, 16 / 32-row tile: 48 tokens per rank 128.3 / 131.2, 64 130.6
#: / 131.5, 80 136.8 / 132.7, 96 145.7 / 133.6, 112 149.1 / 134.7; uniform
#: 80 130.1 / 132.0, 96 129.0 / 132.4, 112 132.9 / 132.2. EP4 switches at 9
#: rows an expert (72 tokens per rank).
#: DSV4.1 Flash (by_shape): a real instance caps slots at SLOTS_RECV (512
#: tokens per rank at EP4, 1024 at EP2), so its one tile was the 64-row one at
#: every step. EP4, uniform, MoE alone, us a layer, the step's own tile
#: against the 64-row tile: 16 tokens per rank 126.4 / 135.5, 32 150.0 /
#: 162.9, 64 161.6 / 174.1, 128 164.0 / 176.4, 256 173.7 / 180.8. The steps
#: are the tiles SLOTS_TILE_M32_TOKENS / SLOTS_TILE_M64_TOKENS pick for an
#: instance of the step's size (16 rows to 8 an expert, 32 to 16); EP4 also
#: cuts the 16-row tile at 4 rows, past which SLOTS_TILE_N512_TOKENS runs
#: 512-wide n tiles.
SLOTS_TILE_STEPS = {
    (6144, 3072): ((13, 16), (23, 32), (None, 64)),  # MiniMax-M3.1
    (6144, 3072, 4): ((9, 16), (23, 32), (None, 64)),  # MiniMax-M3.1, EP4
    (5120, 2304, 2): ((8, 16), (16, 32), (None, 64)),  # DSV4.1 Flash, EP2
    (5120, 2304, 4): ((4, 16), (8, 16), (16, 32), (None, 64)),  # DSV4.1, EP4
    (5120, 2304, 8): ((8, 16), (24, 32), (None, 64)),  # DSV4.1 Flash, EP8
    None: (),
}
#: SLOTS_TILE_STEPS with IOD-placed weights (by_shape; a shape without a row
#: keeps the instance's one tile). Every step's tile reads the placed layouts
#: (_slots_tile keeps the placed GEMM2 and the 512 x 128 GEMM1). DSV4.1 Flash
#: at EP2 at the placed switches of SLOTS_TILE_M_TOKENS_PLACED (320 and 896
#: tokens per rank: 10 and 28 rows an expert); EP4, without placed switches of
#: its own, at the unplaced ones. Real instance (max_tpr 16384, receive bound
#: world x tokens), uniform, 61 layers, us a layer, two interleaved repeats,
#: one tile -> steps: EP4 16 tokens per rank 137.0 -> 120.9, 32 159.4 ->
#: 140.3, 64 165.4 -> 153.5, 128 169.8 -> 157.6, 256 177.3 -> 169.2, flat at
#: 512 and 768; EP2 16 144.8 -> 135.9, 64 232.1 -> 214.0, 256 264.0 -> 246.6,
#: 512 288.8 -> 275.5, flat at 1024 and 1536.
SLOTS_TILE_STEPS_PLACED = {
    (5120, 2304, 2): ((10, 16), (28, 32), (None, 64)),  # DSV4.1 Flash, EP2
    (5120, 2304, 4): ((4, 16), (8, 16), (16, 32), (None, 64)),  # DSV4.1, EP4
    (5120, 2304, 8): ((8, 16), (24, 32), (None, 64)),  # DSV4.1 Flash, EP8
    None: (),
}
#: Slots kernels one instance may build (arena slots_ctl, slots_ctl1, ...).
SLOTS_MAX_KERNELS = 4
#: The 64-row tile's GEMM2 by (hidden, inter). MiniMax-M3.1, EP4, 256 tokens
#: per rank, us a layer: 512 x 128 b3 99.6 -> 512 x 256 b2 98.0 (with
#: SLOTS_WEIGHT_TDM_TOKENS); 512 tokens per rank 130.0 -> 128.9.
#: Tokens per rank past which slots' GEMM1 runs 512-wide n tiles (every m
#: tile), by (hidden, inter[, world]); 0 = never. DSV4.1 Flash at EP4 (96
#: experts a rank, uniform routing, MoE alone, us a layer), 256 -> 512: 16
#: tokens per rank 127.6 -> 133.3, 128 (16-row tile) 166.0 -> 164.0, 256 179.0
#: -> 176.9, 512 208.6 -> 205.8. EP2 (192 a rank): 16 139.4 -> 141.7, 32
#: 187.6 -> 186.0, 64 236.7 -> 231.6, 128 263.3 -> 256.9, 256 275.1 -> 269.6,
#: 512 297.0 -> 292.5, 1024 flat.
SLOTS_TILE_N512_TOKENS = {
    (5120, 2304, 2): 16,  # DSV4.1 Flash, EP2
    (5120, 2304, 4): 64,  # DSV4.1 Flash, EP4
    None: 0,
}
#: With IOD-placed weights, (SLOTS_TILE_M32_TOKENS, SLOTS_TILE_M64_TOKENS)
#: by (hidden, inter, world). DSV4.1 Flash at EP2, MoE alone, us a layer, two
#: repeats: 16 / 32 rows 320 tokens per rank 218.9 / 221.9, 384 231.5 /
#: 225.9; 32 / 64 rows 640 235.4 / 250.0, 768 244.1 / 256.3, 896 255.5 /
#: 258.3, 1024 288.1 / 260.3.
SLOTS_TILE_M_TOKENS_PLACED = {
    (5120, 2304, 2): (320, 896),  # DSV4.1 Flash, EP2
}
#: Tokens per rank up to which placed slots' GEMM2 runs 256 x 256 (3 stages)
#: on the 512 x 128 W2 layout. DSV4.1 Flash at EP2, three repeats, 512 x 128
#: -> 256 x 256: 16 tokens per rank 103.5 -> 101.2; 32 143.4 -> 143.9, 64
#: 187.9 -> 188.2. At EP4 (every slots step), real size, interleaved: 16
#: 120.1 -> 119.2, 64 153.0 -> 151.0, 128 158.1 -> 154.7, 256 169.6 -> 168.3,
#: 512 204.9 -> 204.9, 768 234.6 -> 231.7.
SLOTS_G2_256_TOKENS_PLACED = {
    (5120, 2304, 2): 16,  # DSV4.1 Flash, EP2
    (5120, 2304, 4): 1 << 30,  # DSV4.1 Flash, EP4
    (5120, 2304, 8): 1 << 30,  # DSV4.1 Flash, EP8
    None: 0,
}
#: GEMM1 stages of the 512 x 128 tile (IOD-placed W1 on the 512 x 128
#: layout) by tile_m. DSV4.1 Flash at EP2, us a layer, 3 / 4 stages: 64
#: tokens per rank 189.6 / 188.0, 256 217.3 / 215.0, 512 236.0 / 234.2; 5
#: (and 64-row 4) do not fit the CU's LDS beside GEMM2's.
SLOTS_N512_K128_BUFFERS = {16: 4, 32: 4, 64: 3}
SLOTS_TILE_M64 = {
    (6144, 3072): dict(tile_k2=256, num_buffers2=2),  # noqa: C408
    # Kimi-K3, EP8 simulated (max_tpr 2t): 192 tokens per rank 124.3 -> 120.8
    # (512 x 128 b4 -> 512 x 256 b2); flat within noise at 256 and 512.
    (3584, 3072): dict(tile_k2=256, num_buffers2=2),  # noqa: C408
    # DSV4.1 Flash, real 2-node EP8: 512 x 128 b3 -> 512 x 256 b2 192 tokens
    # per rank 130.3 -> 128.9, 256 135.4 -> 133.7, 448 168.8 -> 167.0.
    (5120, 2304, 8): dict(tile_k2=256, num_buffers2=2),  # noqa: C408
    None: {},
}
#: Tokens per rank up to which slots streams its weight TDM loads (WEIGHT_TDM_TH
#: (1, 1)), by (hidden, inter); 0 = never. It pays while an expert's rows fit
#: one m-tile (each weight read once a launch); past that its m-tiles share
#: the weights through L2. MiniMax-M3.1, EP4, MoE alone, us a layer, two
#: repeats, (0, 0) -> (1, 1): 8 tokens per rank 78.4 -> 72.9, 64 93.9 -> 89.5,
#: 128 94.9 -> 91.7, 192 96.7 -> 94.5, 256 102.6 -> 99.6, 384 104.3 -> 102.3,
#: 512 128.9 -> 134.2 (the 64-row tile then holds about 78 rows an expert).
#: DSV4.1 Flash at EP2 (16-row tile): 128 tokens per rank 265.4 -> 262.1, 256
#: 276.8 -> 275.3; 512 (32-row tile) 295.4 -> 294.8, within noise. EP4 (with
#: SLOTS_TILE_N512_TOKENS): 16 127.6 -> 126.1, 64 163.6 -> 161.2, 128 167.7 ->
#: 166.0, 256 176.9 -> 173.4, 512 205.8 -> 203.8. EP2 with the 512-wide n
#: tiles: 512 tokens per rank 292.5 -> 290.4.
SLOTS_WEIGHT_TDM_TOKENS = {
    (6144, 3072): 384,  # MiniMax-M3.1
    (5120, 2304, 2): 512,  # DSV4.1 Flash, EP2
    (5120, 2304, 4): 512,  # DSV4.1 Flash, EP4
    # Real 2-node EP8, (0, 0) -> (1, 1): 16 tokens per rank 111.4 -> 109.5,
    # 32 116.6 -> 113.1, 64 119.8 -> 115.9, 128 124.6 -> 120.1, 256 (64-row
    # tile) 136.6 -> 133.4, 384 148.9 -> 146.1.
    (5120, 2304, 8): 384,  # DSV4.1 Flash, EP8
    None: 0,
}
#: The fewest tokens in a step for slots' W1 prefetch while the plan is
#: pending (by (hidden, inter)). The loads run before the CTA polls for its
#: plan, so past the plan's arrival they delay its first item, and a miss
#: costs HBM time. MiniMax-M3.1 (EP8 simulated -e 64 and EP4 -e 128, max_tpr
#: = tokens per rank, MoE alone, us a layer), prefetch on -> off: EP8 32
#: tokens per rank 72.6 -> 67.9, 64 81.5 -> 76.1, 160 91.7 -> 86.8, 192 95.0
#: -> 90.2; on wins from 256 (95.2 against 99.1); EP4 32 88.6 -> 83.9, 64
#: 91.3 -> 87.3. Kimi-K3 on real 2-node EP8 (routed only, same units): 32
#: tokens per rank 144.7 -> 143.0 off, 64 150.6 -> 147.0, 128 155.4 -> 152.3,
#: 160 163.5 -> 161.3; flat at 8, 16 and from 192 (compact takes over). EP4
#: (-e 448): 32 140.5 -> 138.4, 64 147.0 -> 142.2, 128 151.1 -> 147.2.
#: DSV4.1 Flash at EP4 prefetches from the first token: 16 tokens per rank
#: flat, 512 203.8 -> 201.1 (by_shape). At EP2 it never prefetches: 32 186.0
#: -> 184.2, 64 231.6 -> 229.9, 256 268.1 -> 266.7; flat at 16, 128 and 1024.
SLOTS_PREFETCH_MIN_TOK = {
    (6144, 3072): 224,  # MiniMax-M3.1
    (3584, 3072): 224,  # Kimi-K3
    (5120, 2304, 2): 1 << 30,  # DSV4.1 Flash, EP2
    (5120, 2304, 4): 0,  # DSV4.1 Flash, EP4
    # Real 2-node EP8 never prefetches (with weight TDM streaming): 32 tokens
    # per rank 113.5 -> 111.3, 64 115.9 -> 114.0; flat at 16 and 128.
    (5120, 2304, 8): 1 << 30,  # DSV4.1 Flash, EP8
    None: 32,
}
#: The most rows an expert (tokens per rank x world x topk / experts, shared
#: experts counted) a step may bring to slots, by (hidden, inter,
#: experts per rank); 0 = SLOTS_RECV alone. Past it compact serves the step.
#: Slots' fixed per-expert tiles read each expert's weights again for every
#: m-tile, and past about 20 rows at EP8 (112 + 2 shared replicas per rank) it
#: falls behind compact's small tile (COMPACT_SMALL_ROWS_MAX). Kimi-K3 at real
#: 2-node EP8 (896 experts), compact on its packed STREAM table
#: (STREAM_SEG_PACK), MoE alone, us a layer, slots / compact small tile:
#: routed only (112 experts a rank, top-16): 160 tokens per rank 164.1 /
#: 170.5, 176 169.3 / 171.9, 184 172.6 / 171.0, 192 176.4 / 172.6, 256 227.9 /
#: 174.9: 26 rows = 182 tokens per rank (the 2048-token SLOTS_RECV alone, 256,
#: ran slots 30% slower at 256). With 2 shared replicas a rank (114, top-18):
#: 160 171.7 / 176.3, 168 173.9 / 174.5, 176 176.7 / 175.6, 184 181.6 / 176.7,
#: 256 240.8 / 182.6: 27 rows = 171. EP4 (224 + 2 per rank) keeps SLOTS_RECV
#: alone: its 512-token slots step runs the 64-row tile, and the small compact
#: tile is 2% slower at 320-512.
SLOTS_ROWS_MAX = {
    (3584, 3072, 112): 26,  # Kimi-K3, EP8 routed only
    (3584, 3072, 114): 27,  # Kimi-K3, EP8 with 2 shared replicas a rank
    None: 0,
}
SLOTS_CTAS_PER_CU = 2


def slots_tile(config) -> dict:
    """The decode tiles for an instance serving up to slots_tokens tokens."""
    return _slots_tile(config, slots_tokens(config))


def _slots_tile(config, max_tokens_per_rank, tile_m=None) -> dict:
    """The decode tiles for steps of up to ``max_tokens_per_rank`` tokens per
    rank; ``tile_m`` (16, 32 or 64) forces the m tile (SLOTS_TILE_STEPS)."""
    from ..s1f_ctl import iod_placement_reason

    shape = (config.hidden_dim, config.geometry.inter_dim)
    wshape = (*shape, config.world_size)
    tile = dict(SLOTS_TILE)
    placed = iod_placement_reason() is not None
    m32_tok = by_shape(SLOTS_TILE_M32_TOKENS, *wshape)
    m64_tok = by_shape(SLOTS_TILE_M64_TOKENS, *wshape)
    if placed:
        m32_tok, m64_tok = SLOTS_TILE_M_TOKENS_PLACED.get(wshape, (m32_tok, m64_tok))
    if tile_m == 64 or (tile_m is None and max_tokens_per_rank > m64_tok):
        tile["tile_m"] = 64
        tile.update(by_shape(SLOTS_TILE_M64, *wshape))
    elif tile_m == 32 or (tile_m is None and max_tokens_per_rank > m32_tok):
        tile["tile_m"] = 32
    else:
        tile.update(SLOTS_TILE_M16)
    if placed:
        # A placed W2 (512 x 128 layout) is read by 512 x 128 tiles, and
        # 256 x 256 ones (b_placed 2) up to SLOTS_G2_256_TOKENS_PLACED.
        tile.update(
            tile_k2=SLOTS_TILE["tile_k2"], num_buffers2=SLOTS_TILE["num_buffers2"]
        )
        if max_tokens_per_rank <= by_shape(SLOTS_G2_256_TOKENS_PLACED, *wshape):
            tile.update(tile_n2=256, tile_k2=256, num_buffers2=3)
    if 0 < by_shape(SLOTS_TILE_N512_TOKENS, *wshape) < max_tokens_per_rank:
        if not placed:
            tile["tile_n"] = 512
        elif _placed_layouts(config)[0] == (512, 128):
            # A placed W1 on the 512 x 128 layout: its 512-wide n tiles run
            # 128-deep k tiles (a 256 x 256 W1 layout keeps 256-wide ones).
            tile.update(
                tile_n=512,
                tile_k=128,
                num_buffers=SLOTS_N512_K128_BUFFERS[tile["tile_m"]],
            )
    stream_until = by_shape(SLOTS_WEIGHT_TDM_TOKENS, *wshape)
    if tile["tile_m"] == 64 and _dsv_24_local(config):
        # With one m-tile per expert, 9 W1 columns only fill 216 of 512
        # CTAs. Keep the wide plain reader through 40 rows/expert.
        # Above that, spread W1/W2 over 18/20 columns on both layouts.
        if not placed and max_tokens_per_rank <= DSV_24_WIDE_TOKENS:
            tile.update(tile_k2=256, num_buffers2=2)
        else:
            tile.update(tile_n=256, tile_k=256, num_buffers=3)
            tile.update(tile_n2=256, tile_k2=256, num_buffers2=3)
        if placed:
            stream_until = 256
    if max_tokens_per_rank <= stream_until:
        tile["weight_th"] = (1, 1)
    decode_limit = M31_IOD_DECODE_TOKENS if placed else M31_DECODE_TOKENS
    if max_tokens_per_rank <= decode_limit and _m31_decode(config):
        # With 16 experts per rank, 24 down tiles per expert keep more
        # CTAs busy than 12 wide tiles. The 256 x 256 reader consumes
        # the 512 x 128 placed W2 by pairing adjacent K tiles.
        tile.update(tile_n2=256, tile_k2=256, num_buffers2=3, m31_decode=True)
        if tile["tile_m"] < 64 and not placed:
            # Half the K tiles to hand over. Two 64-row ones do not fit the LDS.
            tile.update(tile_k=512, num_buffers=2)
    if tile["tile_m"] < 64 and _m31_ep16(config):
        # 8 experts per rank make only 96 GEMM2 items of 512 columns. Split
        # W2 into 24 columns and read W1 in 512-deep K tiles.
        tile.update(tile_k=512, num_buffers=2)
        tile.update(tile_n2=256, tile_k2=256, num_buffers2=3)
    if _on_arrival(config):
        tile["arrival"] = True
    if _dsv_ep4(config) and config.geometry.max_tokens_per_rank <= EP4_SLOTS_TOKENS:
        tile["ep4"] = "iod"
        if max_tokens_per_rank > 64:
            # Let long runs share one W1 slice over two M16 groups.
            tile["tile_m"] = 32
    elif _dsv_stream(config):
        if config.world_size == 8:
            tile["ep4"] = "iod" if placed else "plain"
            if max_tokens_per_rank > stream_until:
                # Hot experts span multiple M64 tiles. Reuse the weights
                # through L2 and split W2 into 20 columns on both layouts.
                tile.update(tile_n2=256, tile_k2=256, num_buffers2=3)
        else:
            # EP16: stream the weights on small steps. The placed W2
            # layout also serves 256x256 (b_placed=2).
            if placed:
                tile.update(tile_n2=256, tile_k2=256, num_buffers2=3)
            if tile["tile_m"] == 32:
                tile["weight_th"] = (1, 1)
    return tile


def slots_reason(config) -> str | None:
    """Why this MegaMoE cannot run the slots megakernel, or None if it can."""
    if not read_megakernel() or SLOTS_RECV <= 0:
        return "AITER_MEGAKERNEL is off"
    from ..s1f_ctl import iod_placement_reason

    tile = slots_tile(config)
    why = iod_placement_reason()
    # Placed weights stop slots only when its tiles cannot read them
    # (GEMM1 256 x 256 and GEMM2 512 x 128 read the layouts as laid).
    if why is not None and not _reads_placed(tile, config):
        return why
    return _mega_reason(config, tile)


def compact_reason(config) -> str | None:
    """Why this MegaMoE cannot run the compact megakernel, or None if it can."""
    if not read_megakernel():
        return "AITER_MEGAKERNEL is off"
    geo = config.geometry
    if geo.max_tokens_per_rank > 0xFFFF:
        return "X1 holds a source's rows of an expert in 16 bits"
    if geo.max_tokens_per_rank * config.topk > TALLY_MAX * TALLY_MAXR:
        return "more routes per rank than the tally CTAs count"
    npes, epr = config.world_size, config.experts_per_rank
    segs = segs_pad(npes=npes, experts_per_rank=epr)
    if segs > (1 << SEG_BITS):
        return "too many (rank, expert) segments for a route slot"
    if npes * segs * 4 > src_off(epr):
        return "the X1 rows do not fit the control region"
    if compact_scratch_bytes(npes=npes, experts_per_rank=epr) > COMPACT_SCRATCH_MAX:
        return "compact's dispatch LDS does not fit the GEMM arena"
    variants = compact_variants(config)
    if not variants:
        return "slots serves every step of this instance"
    for _, _, tile, _ in variants:
        why = _mega_reason(config, tile)
        if why is not None:
            return why
    return _placed_reason(config, variants)


def _placed_layouts(config) -> tuple:
    """The (tile_n, tile_k) layouts of this shape's IOD-placed W1 and W2."""
    from aiter.ops.flydsl import mega_iod_locality

    H, I = config.hidden_dim, config.geometry.inter_dim
    return mega_iod_locality.w13_tile(2 * I, H), mega_iod_locality.w2_tile(H, I)


def _reads_placed(tile, config) -> bool:
    """Whether a tile's GEMMs read the IOD-placed W1 and W2."""
    from aiter.ops.flydsl import mega_iod_locality

    l1, l2 = _placed_layouts(config)
    return bool(
        mega_iod_locality.placed_ratio(l1, tile["tile_n"], tile["tile_k"])
        and mega_iod_locality.placed_ratio(l2, tile["tile_n2"], tile["tile_k2"])
    )


def _compact_tiles(config):
    """COMPACT_TILES, less the rows whose tiles cannot read IOD-placed
    weights when they are placed and, for a COMPACT_LARGE_ONLY shape, every
    bounded row: the next row serves their steps."""
    from ..s1f_ctl import iod_placement_reason

    if _dsv_ep4(config) and iod_placement_reason() is not None:
        # The 768-CTA M64 schedule timed out in ATOM with a (1,1,1,1280)
        # prefill. The generic small tile cannot read placed weights. Use
        # the M128 reader on every rank; never dispatch on local row counts.
        return (COMPACT_TILES[-1],)
    shape = (config.hidden_dim, config.geometry.inter_dim)
    rows = COMPACT_TILES
    if config.world_size == 16 and _dsv_stream(config):
        # At 384/512 the large STREAM tile wins for uniform and Zipf(1).
        # The placed reader below skips the incompatible small tile.
        rows = ((256, *rows[0][1:]), *rows[1:])
    if shape in COMPACT_LARGE_ONLY or (*shape, config.world_size) in COMPACT_LARGE_ONLY:
        rows = tuple(r for r in rows if r[0] is None)
    small = COMPACT_SMALL_ROWS_MAX.get(
        (*shape, config.experts_per_rank), COMPACT_SMALL_ROWS_MAX[None]
    )
    if small:
        upto = small * config.geometry.experts // (config.world_size * config.topk)
        rows = tuple(
            r if r[0] is None else (min(int(r[0]), max(1, upto)), *r[1:]) for r in rows
        )
    if iod_placement_reason() is None:
        return rows
    return tuple(r for r in rows if r[0] is None or _reads_placed(r[1], config))


def _placed_reason(config, variants) -> str | None:
    """Why the compact megakernel cannot read IOD-placed weights, or None
    (also when nothing is placed). Its GEMMs read them through the builder's
    ``b_placed`` when every variant's tiles serve the placed layouts."""
    from ..s1f_ctl import iod_placement_reason

    why = iod_placement_reason()
    if why is None:
        return None
    if not all(_reads_placed(t, config) for _, _, t, _ in variants):
        return why
    return None


def _mega_reason(config, t) -> str | None:
    from aiter import ActivationType, QuantType

    from ..recipe import CombineKind, DispatchKind

    recipe, geo = config.recipe, config.geometry
    if recipe.dispatch is not DispatchKind.COMPACT or config.dispatch_wire != "fp4":
        return "needs the compact dispatch on the fp4 wire"
    if recipe.combine is not CombineKind.FUSED_SCATTER:
        return "needs the fused-scatter combine"
    if recipe.post_expert_norm:
        # The megakernel's GEMM2 scatters its rows straight to the peers.
        return "the post-GEMM2 RMSNorm (post_expert_norm) needs the staged path"
    comp = recipe.compute
    if comp.activation not in (
        ActivationType.Silu,
        ActivationType.Swiglu,
        ActivationType.Situv2,
    ):
        return f"activation {comp.activation} not supported"
    if (
        comp.quant_type != QuantType.per_1x32
        or comp.hidden_pad
        or comp.intermediate_pad
    ):
        return "needs per_1x32 quant and no padding"
    H, I = config.hidden_dim, geo.inter_dim
    if H % 512 or (2 * I) % t["tile_n"] or H % t["tile_n2"]:
        return f"hidden {H} / inter {I} do not tile"
    if config.world_size > WAVE or geo.experts % config.world_size:
        return "experts must split evenly over at most 32 ranks"
    return None


def slots_tokens(config) -> int:
    """Tokens per rank slots serves: its receive cap (SLOTS_RECV, or
    SLOTS_RECV_PLACED's by shape) over the world size, at most SLOTS_ROWS_MAX's
    rows an expert and the instance's ``max_tokens_per_rank``."""
    from ..s1f_ctl import iod_placement_reason

    placed = iod_placement_reason() is not None
    if not placed:
        recv = SLOTS_RECV_BY_SHAPE.get(
            (config.hidden_dim, config.geometry.inter_dim, config.world_size),
            SLOTS_RECV,
        )
    else:
        recv = by_shape(
            SLOTS_RECV_PLACED,
            config.hidden_dim,
            config.geometry.inter_dim,
            config.world_size,
        )
        if _dsv_ep4(config):
            recv = config.world_size * EP4_PLACED_SLOTS_TOKENS
    if _dsv_stream(config):
        profile = os.environ.get(f"AITER_EP{config.world_size}_RANK_LOAD")
        if config.world_size == 8:
            # Keep the earlier compact crossover for known rank skew.
            # No routing hint is required for a full 4096-row slots step.
            skewed = profile and float(profile) > DSV_BALANCED_MAX
            recv = config.world_size * (
                EP8_SKEWED_SLOTS_TOKENS if skewed else EP8_SLOTS_TOKENS
            )
        elif placed and profile and 1 <= float(profile) <= DSV_BALANCED_MAX:
            recv = config.world_size * DSV_BALANCED_TOKENS
    per_rank = max(1, recv // config.world_size)
    rows = SLOTS_ROWS_MAX.get(
        (config.hidden_dim, config.geometry.inter_dim, config.experts_per_rank),
        SLOTS_ROWS_MAX[None],
    )
    if rows:
        per_rank = min(
            per_rank,
            max(1, rows * config.geometry.experts // (config.world_size * config.topk)),
        )
    return min(per_rank, int(config.geometry.max_tokens_per_rank))


def slots_recv_cap(config) -> int:
    """The largest receive bound (tokens) a step may have to run slots."""
    return config.world_size * slots_tokens(config)


def slots_variants(config) -> list:
    """(recv_lo, recv_hi, tile) of each slots kernel: the rows of
    SLOTS_TILE_STEPS cut to the receive bounds slots serves (up to
    slots_recv_cap). A step runs the kernel whose (recv_lo, recv_hi] holds its
    bound. One row (the instance's tile) when the shape has no steps (with
    IOD-placed weights, no SLOTS_TILE_STEPS_PLACED row), fewer than two steps
    are in the instance's range, or a step's tile cannot read the placed
    weights."""
    from ..s1f_ctl import iod_placement_reason

    cap = slots_recv_cap(config)
    shape = (config.hidden_dim, config.geometry.inter_dim)
    placed = iod_placement_reason() is not None
    table = SLOTS_TILE_STEPS_PLACED if placed else SLOTS_TILE_STEPS
    steps = by_shape(table, *shape, config.world_size)
    if _m31_decode(config):
        # At 48 tokens per rank a hot expert can already fill an M16
        # tile twice. Switch to M32 above 11 mean rows per expert.
        # With IOD, M64 covers the full 128-token slots range. A bound
        # rounded up from 120 to 128 keeps the same W2 reader and queue.
        limit = M31_IOD_DECODE_TOKENS if placed else M31_DECODE_TOKENS
        rows = limit * config.topk // config.experts_per_rank
        # IOD queues keep M32 competitive through 27 mean routed rows per
        # expert. A local placement miss must not change the collective cut.
        m32_tokens = M31_IOD_M32_TOKENS if placed else M31_M32_TOKENS
        m32_rows = m32_tokens * config.topk // config.experts_per_rank
        # Simulated EP8 (EP4, -e 64, 16 experts a rank), unplaced, routes drawn
        # from recorded M3.1 expert loads, MoE alone, us a layer, medians of
        # three: gated reduce, claim before the item, 256-deep K tiles and no
        # W1 prefetch -> _slots_tile's EP8 tiles, reduced on arrival. Routed
        # only: 8 tokens per rank 59.4 -> 48.2, 16 60.7 -> 52.6, 24 64.4 ->
        # 56.7, 32 65.7 -> 59.2, 48 67.7 -> 61.1, 64 70.0 -> 64.3. One FP8
        # shared expert (gated reduce on both sides, before shared_tile's
        # present tiles): 16 66.6 -> 62.7, 24 69.8 -> 64.1, 48 74.5 -> 69.4.
        # Placed weights, one shared expert, gated -> on arrival: 24 66.7 ->
        # 63.9, 32 68.9 -> 66.4; M32 from 32 tokens instead: 66.8.
        steps = ((11, 16), (m32_rows, 32), (rows, 64), (None, None if placed else 64))
    if _m31_ep16(config):
        # A hot expert fills a 16-row tile twice from about 5 mean rows (10
        # tokens per rank). Simulated EP16 (EP4, -e 32, 8 experts a rank),
        # routed only, routes drawn from recorded M3.1 expert loads, MoE
        # alone, us a layer, two repeats, with _slots_tile's EP16 tiles,
        # before -> after: 8 tokens per rank 48.1 -> 44.6, 16 51.4 -> 46.3,
        # 24 57.1 -> 48.2, 32 53.0 -> 51.7, 40 55.3 -> 55.5; uniform 8 47.7
        # -> 44.8, 16 48.9 -> 45.8, 24 49.7 -> 46.5. Reducing on arrival
        # (slots_arrival_layout), later runs, medians of three: 8 44.0 ->
        # 42.2, 16 46.5 -> 44.1, 24 48.2 -> 45.7, 32 51.6 -> 49.7, 40 55.4 ->
        # 53.6. Not timed on 16 GPUs.
        steps = ((5, 16), (23, 32), (None, 64))
    if _dsv_24_local(config):
        # The two M16 ranges use identical tiles here. Use the spare
        # variant for the M64 streaming (placed) or width (plain) cut.
        cut = 64 if placed else DSV_24_WIDE_TOKENS // 4
        steps = ((8, 16), (16, 32), (cut, 64), (None, 64))
    if config.world_size == 8 and _dsv_stream(config):
        # At 192 tokens/rank, M64 avoids repeat weight loads for hot experts.
        # Split M64 at 48 rows/expert (SLOTS_WEIGHT_TDM_TOKENS, 384).
        steps = ((8, 16), (20, 32), (48, 64), (None, 64))
    if placed and config.world_size == 16 and _dsv_stream(config):
        # 24 rows/expert = 96 tokens/rank. Default to the 192-token cap:
        # at 256, Zipf(1) already favours compact over fixed slots.
        steps = ((24, 32), (None, 64))
    out, lo = [], -1
    if steps:
        for rows, tm in steps:
            hi = cap
            if rows is not None:
                hi = min(cap, rows * config.geometry.experts // config.topk)
            if hi > lo:
                tokens = max(1, hi // config.world_size)
                out.append((lo, hi, _slots_tile(config, tokens, tm)))
                lo = hi
            if lo >= cap:
                break
    if (
        len(out) < 2
        or len(out) > SLOTS_MAX_KERNELS
        or (placed and not all(_reads_placed(t, config) for _, _, t in out))
    ):
        return [(-1, cap, slots_tile(config))]
    return out


def slots_ctl_region(i: int) -> str:
    """The arena control region of slots' i-th kernel."""
    return "slots_ctl" if i == 0 else f"slots_ctl{i}"


def slots_arrival_layout(config) -> list | None:
    """(cap, first row) of each slots kernel when they reduce on arrival
    (protocol.reduce_arrival), else None. A rank may then be one launch behind
    its peers, whose next rows must not land on the ones it still reads: every
    kernel has rows of its own, twice, by launch parity. ``cap`` covers the
    kernel's own receive bound only."""
    if not _on_arrival(config):
        return None
    out, first = [], 0
    for _, hi, t in slots_variants(config):
        cap = (hi + t["tile_m"] - 1) // t["tile_m"] * t["tile_m"]
        out.append((cap, first))
        first += 2 * config.experts_per_rank * cap
    return out


def slots_cap(config) -> int:
    """Rows each local expert reserves. A token's top-k experts are distinct, so
    an expert gets at most one row per token its rank receives, and a served
    step receives at most ``slots_recv_cap`` tokens. Every kernel of the
    instance shares the slots, so they are aligned to the largest tile."""
    tm = max(t["tile_m"] for _, _, t in slots_variants(config))
    rows = slots_recv_cap(config)
    return (rows + tm - 1) // tm * tm


#: compact's GEMM tile by step size: (tokens per rank up to which a step runs
#: it, None for every larger step; the tile of both GEMMs; CTAs per CU). Each
#: row is its own kernel with its own control block, covering the steps whose
#: receive bound falls in its range (see compact_variants). The large tile
#: reads each expert's weights fewer times once steps grow past 512 tokens per
#: rank; its arena fits 2 CTAs per CU, the small tile's (~70 KB) 4.
COMPACT_TILES = (
    (
        512,
        dict(  # noqa: C408 - the builder's keyword names
            tile_m=64,
            tile_n=256,
            tile_k=128,
            num_buffers=3,
            tile_n2=256,
            tile_k2=128,
            num_buffers2=3,
        ),
        4,
    ),
    (
        None,
        dict(  # noqa: C408 - the builder's keyword names
            tile_m=128,
            tile_n=256,
            tile_k=256,
            num_buffers=2,
            tile_n2=256,
            tile_k2=256,
            num_buffers2=2,
        ),
        2,
    ),
)
#: Rows the tile table may have: each kernel has its own arena control region
#: (compact_ctl, compact_ctl1, ... in arena._ARENA_REGION_ORDER).
COMPACT_MAX_KERNELS = 4
assert len(COMPACT_TILES) <= COMPACT_MAX_KERNELS
#: (hidden, inter) whose compact steps all run the large tile. MiniMax-M3.1
#: (about tokens/4 rows an expert at EP8) fills its 128-row m-tiles, and the
#: small tile's 4 CTAs leave no LDS for the FP8 shared experts' tile. EP4
#: simulating EP8 at 384 / 480 tokens per rank (1536 / 1920 bound), us a
#: layer, small tile -> large (with its STREAM_TILES), uniform / zipf 1.0:
#: routed shared replica 163.0 -> 155.9 / 175.6 -> 160.7 and 180.5 -> 168.6 /
#: 192.6 -> 171.6; FP8 shared (a 64 x 128 shared tile beside the small one)
#: 166.7 -> 162.4 / 180.6 -> 168.4.
#: Also by (hidden, inter, world): DSV4.1 Flash at real 2-node EP8 (48
#: experts a rank), us a layer, small -> large tile: 512 tokens per rank
#: 189.8 -> 173.3 (slots serves up to 384, SLOTS_RECV_BY_SHAPE).
COMPACT_LARGE_ONLY = frozenset(
    {
        (6144, 3072),  # MiniMax-M3.1
        (5120, 2304, 8),  # DSV4.1 Flash, EP8
    }
)
#: The most rows an expert the small compact tile serves, by (hidden, inter,
#: experts per rank); the steps past it run the large tile. Kimi-K3 at real
#: 2-node EP8 (see SLOTS_ROWS_MAX), small / large, us a layer: routed only:
#: 320 tokens per rank 177.8 / 193.5, 384 190.8 / 198.9, 400 201.7 / 196.5,
#: 416 202.3 / 198.3, 448 217.9 / 198.2, 512 253.0 / 205.0: 56 rows = 392
#: tokens per rank (the 512 of COMPACT_TILES alone ran the small tile 23%
#: slower at 512). With 2 shared replicas: 320 185.3 / 203.1, 384 200.4 /
#: 207.2, 400 206.6 / 207.8, 416 209.6 / 209.0, 448 232.2 / 212.2: 64 rows =
#: 405. EP4 (224 + 2 per rank) keeps the tile from its bound.
COMPACT_SMALL_ROWS_MAX = {
    (3584, 3072, 112): 56,  # Kimi-K3, EP8 routed only
    (3584, 3072, 114): 64,  # Kimi-K3, EP8 with 2 shared replicas a rank
    None: 0,
}


def compact_variants(config) -> list:
    """(recv_lo, recv_hi, tile, CTAs per CU) of each compact kernel: the rows
    of COMPACT_TILES cut to the receive bounds compact serves, from past
    slots' (or 0) to below COMPACT_MAX_TOKENS per rank, or through
    EP4_MAX_TOKENS for eligible DSV4.1 instances and M31_PREFILL_TOKENS
    for M3.1 EP2/EP4 and IOD EP8. A step runs the kernel whose (recv_lo, recv_hi]
    holds its bound."""
    from ..s1f_ctl import iod_placement_reason

    lo = slots_recv_cap(config) if slots_reason(config) is None else 0
    top = min(config.max_recv, config.world_size * COMPACT_MAX_TOKENS - 1)
    ep4 = _dsv_ep4(config)
    dsv_stream = _dsv_stream(config)
    ep8 = config.world_size == 8 and dsv_stream
    # Staged grouped GEMM cannot read placed weights. Cover the full
    # instance with ordinary STREAM even without a specialized protocol
    # (EP2 or a smaller expert set), keeping helper selection separate.
    placed = iod_placement_reason() is not None
    m31 = _m31_prefill(config)
    # EP8 decode can also arrive with a loose receive bound, including
    # None (max_recv). The staged down projection cannot read placed W2.
    # X1 counts a single source's rows per expert (<= 16384), while the
    # compact plan carries the total from all eight sources in 32 bits.
    m31_iod = (
        placed
        and config.geometry.max_tokens_per_rank <= M31_PREFILL_TOKENS
        and _m31_decode(config)
    )
    if (
        ep4
        or ep8
        or m31
        or m31_iod
        or (placed and dsv_stream)
        or (placed and config.world_size in (2, 4) and _dsv_stream_compatible(config))
    ):
        top = config.max_recv
    elif dsv_stream:
        # Plain EP16 keeps the staged fallback beyond the measured 8192.
        top = min(config.max_recv, config.world_size * COMPACT_MAX_TOKENS)
    out = []
    for upto, tile, ctas in _compact_tiles(config):
        if lo >= top:
            break
        hi = top if upto is None else min(top, config.world_size * int(upto))
        if hi > lo:
            out.append((lo, hi, dict(tile), ctas))
            lo = hi
    # STREAM packs the plan, which leaves the large tile room for a third
    # stage (EP4, 2048 tokens per rank).
    if (
        out
        and out[-1][2]["tile_m"] == 128
        and stream_reason(config, *out[-1][2:]) is None
    ):
        out[-1][2].update(
            by_shape(
                STREAM_TILES,
                config.hidden_dim,
                config.geometry.inter_dim,
                config.world_size,
            )
        )
        if m31 or m31_iod:
            out[-1][2]["m31_prefill"] = True
            if placed:
                # W2's 512x128 layout requires the 256x256 reader.
                out[-1][2].update(tile_k2=256, num_buffers2=3, lds_interleave2=0)
        if m31:
            # Split on the collective bound. A full step reuses each
            # expert's weights across 8 (EP2) or 16 (EP4) M128 tiles.
            lo, hi, tile, ctas = out[-1]
            cut = config.world_size * (COMPACT_MAX_TOKENS - 1)
            if hi > cut:
                if lo < cut:
                    out[-1] = (lo, cut, tile, ctas)
                    out.append((cut, hi, dict(tile), ctas))
                out[-1][2].update(producers=64, m31_wide=True)
    if ep4 or ep8:
        layout = "iod" if placed else "plain"
        for _, _, tile, ctas in out:
            if stream_reason(config, tile, ctas) is None:
                tile["ep4"] = layout
                if (
                    ep4
                    and tile["tile_m"] == 128
                    and config.geometry.max_tokens_per_rank >= EP4_PREFILL_TOKENS
                ):
                    # Leave more consumers on the initial GEMM1 wave.
                    tile["producers"] = 64
        if ep8 and out and "AITER_EP8_OPT" not in os.environ:
            # At 64–112 rows/expert, ordinary STREAM with 48 producers
            # leaves more CTAs for W1 and avoids the helper exchange.
            # Use the 80-row W1 loop on short tiles. Keep the helper
            # for explicit skew and for larger steps.
            lo, hi, tile, ctas = out[-1]
            cut = EP8_SPLIT_AFTER * config.world_size
            if lo == EP8_SLOTS_TOKENS * config.world_size and "ep4" in tile:
                direct = dict(tile, producers=48, short_rows=(80, 0))
                del direct["ep4"]
                out[-1] = (lo, min(hi, cut), direct, ctas)
                if hi > cut:
                    out.append((cut, hi, tile, ctas))
    elif dsv_stream and out and os.environ.get("AITER_EP16_EPLB") == "1":
        # Separate control generations for the two protocols. Only a long
        # M128 STREAM step can amortize the copy of a complete expert.
        lo, hi, tile, ctas = out[-1]
        cut = EP16_SPLIT_AFTER * config.world_size
        if (
            hi > cut
            and tile["tile_m"] == 128
            and stream_reason(config, tile, ctas) is None
        ):
            if lo < cut:
                out[-1] = (lo, cut, tile, ctas)
                out.append((cut, hi, dict(tile), ctas))
            out[-1][2]["ep4"] = "iod" if placed else "plain"
    return _split_g2_early(config, out)


#: Early GEMM2 CTAs (the builder's ``g2_early``, after ROCm/aiter#7788's
#: early_k) by (hidden, inter): ((tokens per rank up to which a step runs the
#: setting, None for every larger step; one CTA in KE of each XCC group, 0 =
#: off), ...). A kernel row of compact_variants whose range spans a boundary
#: splits there into its own kernels. GEMM2 is XGMI-bound and the links idle
#: while GEMM1 runs, so the early CTAs start the scatter sooner; the gain grows
#: with the step. Measured EP4, MoE alone, KE 2 against off, three interleaved
#: repeats of 100 iterations: DSR1 -1.3 us (-0.4%) at 1536 tokens per rank,
#: -14 us (-2.1%) at 4096; DSV4.1 Flash none, so it stays off.
G2_EARLY_TILES = {
    (7168, 2048): ((None, 2),),  # DSR1
    None: ((None, 0),),
}
#: GEMM1 items an early CTA runs before it switches.
G2_EARLY_AFTER = 1


def _split_g2_early(config, variants) -> list:
    """compact_variants' rows cut at the G2_EARLY_TILES boundaries of this
    instance's shape, each with its ``g2_early`` / ``g2_early_after``.
    Splitting stops at COMPACT_MAX_KERNELS kernels; a row past it keeps the
    setting of its upper bound."""
    rows = by_shape(
        G2_EARLY_TILES,
        config.hidden_dim,
        config.geometry.inter_dim,
        config.world_size,
    )
    bounds = [
        (None if upto is None else config.world_size * int(upto), int(ke))
        for upto, ke in rows
    ]

    def ke_at(recv):  # the setting of a step whose receive bound is recv
        for hi, ke in bounds:
            if hi is None or recv <= hi:
                return ke
        return 0

    out = []
    for lo, hi, tile, ctas in variants:
        cuts = [b for b, _ in bounds if b is not None and lo < b < hi]
        if len(out) + len(cuts) + 1 > COMPACT_MAX_KERNELS:
            cuts = []
        for edge in [*cuts, hi]:
            t = dict(tile, g2_early=ke_at(edge), g2_early_after=G2_EARLY_AFTER)
            if t.get("m31_wide"):
                # Each early CTA switches queues after its own 18th
                # gate/up item. Other CTAs keep serving gate/up.
                t.update(g2_early=4, g2_early_after=18)
            out.append((lo, edge, t, ctas))
            lo = edge
    return out


#: compact STREAM: the dispatch is the
#: S1F producer pipeline inside the kernel. Every CTA quantizes its tokens
#: into local wire rows, ``STREAM_PRODUCERS`` CTAs ship them a run (<= 8 rows
#: of one destination flag tile) at a time and publish a flag per (flag tile,
#: source), and each GEMM item waits only on its own m-tile's flags.
STREAM_PRODUCERS = 128
STREAM_RUN_ROWS = 8
#: STREAM's large-tile settings by (hidden, inter): DSV4.1 Flash takes a third
#: GEMM2 stage, DSR1 (and the rest) a third GEMM1 stage only. Kimi-K3 also runs
#: fewer producers (more CTAs left for the GEMMs) and GEMM2's interleaved LDS SoA
#: loads. EP4 simulating EP8, 640 tokens per rank: 64 producers -1.3% and the
#: interleave -2.0% on their own against 282.9 us a layer. Real 2-node EP8, 640
#: tokens per rank, interleaved with S1F (301.8): 48 producers 294.9, 32 299.6,
#: 64 305.7, 128 306.2, 256 322.5. Its GEMM2 runs four 128-deep stages
#: instead of two 256-deep ones (same LDS): real EP4, 640 tokens per rank,
#: interleaved, 274.5 -> 272.4 us a layer (three stages 276.4, five 273.8).
#: MiniMax-M3.1 takes Kimi-K3's GEMM2 but keeps 128 producers. EP4 simulating
#: EP8, FP8 shared, 384 tokens per rank, us a layer, uniform / zipf 1.0: the
#: GEMM2 alone 171.6 -> 165.6 / 176.5 -> 173.0; 48 producers 175.5 / 180.0, 64
#: 173.6 / 178.4. With GEMM1_XCC_BY_MTILE, GEMM_SHORT_ROWS and REDUCE_ITEMS
#: (two repeats): 384 tokens 161.8 / 168.0, 480 184.2 -> 175.2 / 189.3 ->
#: 179.9, 520 192.5 -> 184.3 / 196.0 -> 188.1, 1024 241.6 -> 236.6 / 256.7 ->
#: 250.6.
STREAM_TILES = {
    (5120, 2304): dict(num_buffers=3, num_buffers2=3),  # noqa: C408
    # DSV4.1 Flash at real 2-node EP8, 128 -> 64 producers: 768 tokens per
    # rank 201.5 -> 195.7 (200.9 -> 196.6 in another session); 1024-6144
    # within noise.
    (5120, 2304, 8): dict(num_buffers=3, num_buffers2=3, producers=64),  # noqa: C408
    (3584, 3072): dict(  # noqa: C408
        num_buffers=3,
        producers=48,
        lds_interleave2=1,
        tile_k2=128,
        num_buffers2=4,
    ),
    (6144, 3072): dict(  # noqa: C408
        num_buffers=3,
        lds_interleave2=1,
        tile_k2=128,
        num_buffers2=4,
    ),
    None: dict(num_buffers=3),  # noqa: C408
}


#: compact's reduce: (token, 512-element chunk) items a wave loads before it
#: sums them, by (hidden, inter). Each item holds all top-k slots in registers,
#: so with Kimi-K3's top-16 one item a pass is faster than two. Kimi-K3 SiTUv2,
#: EP4 simulating EP8 / EP16, steady state, us a layer, 2 -> 1 (same bits):
#: EP8 512 tokens per rank 263.7 -> 257.0, 640 277.1 -> 270.9, 1024 408.5 ->
#: 403.5; EP16 256 162.9 -> 161.9, 512 235.2 -> 232.2. MiniMax-M3.1 (top-4),
#: EP4 simulating EP8, FP8 shared, 384 tokens per rank, uniform / zipf 1.0:
#: 171.6 -> 168.3 / 176.5 -> 174.6. DSV4.1 Flash at EP4 (top-6, uniform):
#: 1024 tokens per rank 263.5 -> 258.0, 4096 537.5 -> 532.6, flat at 2048 and
#: 6144 (by_shape).
REDUCE_ITEMS = {
    (3584, 3072): 1,  # Kimi-K3
    (6144, 3072): 1,  # MiniMax-M3.1
    (5120, 2304, 4): 1,  # DSV4.1 Flash, EP4
    None: 2,
}

#: compact STREAM's GEMM1 by m-tile per XCC (protocol.gemm_queue), by (hidden,
#: inter): XCC x runs every n-tile of the m-tiles x, x + 8, ..., n fastest, so
#: an m-tile's A is read through one L2. For a shape whose experts hold about
#: one m-tile each: no two m-tiles share a W1 slice to keep in an L2, while
#: every n-tile of an m-tile reads the same A. Kimi-K3 SiTUv2 (about 91 rows an
#: expert, 24 n-tiles), tokens per rank 640, us a layer, off -> on: EP8 on two
#: nodes 284.7 -> 281.0 and 285.4 -> 281.6, EP4 simulating EP8 277.3 -> 271.4;
#: EP4 simulating EP16 at 320 tokens per rank 173.3 -> 171.0 (same bits).
#: MiniMax-M3.1 (about 96 rows an expert), EP4 simulating EP8, FP8 shared, 384
#: tokens per rank, uniform / zipf 1.0: 171.6 -> 166.9 / 176.5 -> 172.8.
GEMM1_XCC_BY_MTILE = {
    (3584, 3072): 1,  # Kimi-K3
    (6144, 3072): 1,  # MiniMax-M3.1
    None: 0,
}

#: The weight TDM loads' temporal hint (the builder's ``tdm_b_th``, gfx12
#: CPol TH) of (GEMM1, GEMM2), by (hidden, inter). Each expert's weights are
#: read once a launch (about one m-tile an expert), so streaming them leaves
#: the cache to the rows. Kimi-K3 SiTUv2, real EP4, 640 tokens per rank, us a
#: layer, four interleaved pairs: (0, 0) 276.8 -> (1, 1) 274.8; (1, 0) and
#: (0, 1) alone 276.2. slots sets its own (SLOTS_WEIGHT_TDM_TOKENS).
#: MiniMax-M3.1's compact keeps (0, 0): EP4 simulating EP8, FP8 shared, 384
#: tokens per rank, (1, 1) 171.8 / 181.4 against 171.6 / 176.5.
WEIGHT_TDM_TH = {
    (3584, 3072): (1, 1),  # Kimi-K3
    None: (0, 0),
}

#: (GEMM1, GEMM2) rows up to which an m-tile runs a second mainloop that
#: issues its WMMAs for those rows only (the builder's ``mma_m_groups``), by
#: (hidden, inter); 0 = one mainloop. A multiple of 16 above half the m-tile;
#: the valid rows' results are the same. Kimi-K3 SiTUv2 (about 91 rows an
#: expert), real EP4, 640 tokens per rank, us a layer, interleaved: (0, 0)
#: 272.8 -> (96, 0) 268.6; (96, 96) 268.8, (0, 96) 272.6, (112, 112) 269.5,
#: (80, 80) 276.3; a third mainloop at 112 rows 273.0. MiniMax-M3.1 (about 96
#: rows an expert), EP4 simulating EP8, FP8 shared, 384 tokens per rank,
#: uniform / zipf 1.0: (96, 0) alone 171.6 -> 167.9 / 176.5 -> 174.5; on top of
#: the other M3.1 settings (96, 0) 161.8 / 168.0, (112, 0) 162.3 / 168.4,
#: (96, 96) 162.2 / 168.9. DSV4.1 Flash at EP2 (large tile, uniform routing):
#: (0, 0) -> (80, 0) 6144 tokens per rank 802.9 -> 792.3; (96, 0) and
#: (112, 0) gain less. At EP4, interleaved, IOD-placed / unplaced: 1024
#: tokens per rank 266.3 -> 254.1 / 260.1 -> 257.2, 2048 344.5 -> 331.6 /
#: 339.2 -> 342.2, 4096 540.1 -> 518.8 / 532.5 -> 533.8, 6144 737.7 -> 714.9
#: / 730.9 -> 730.7; (96, 0) and (112, 0) within noise of it.
GEMM_SHORT_ROWS = {
    (3584, 3072): (96, 0),  # Kimi-K3
    (6144, 3072): (96, 0),  # MiniMax-M3.1
    (5120, 2304, 2): (80, 0),  # DSV4.1 Flash, EP2
    (5120, 2304, 4): (80, 0),  # DSV4.1 Flash, EP4
    None: (0, 0),
}


def by_shape(table: dict, hidden: int, inter: int, world: int):
    """A per-shape table's entry: (hidden, inter, world) first, then
    (hidden, inter), then the None default."""
    for key in ((hidden, inter, world), (hidden, inter)):
        if key in table:
            return table[key]
    return table[None]


def _pow2_at_least(n: int, lo: int) -> int:
    p = lo
    while p < n:
        p *= 2
    return p


def stream_flag_m(tile_m: int) -> int:
    from ..s1f_stage1 import s1f_flag_m

    return s1f_flag_m(tile_m)


def stream_reason(config, tile, ctas_per_cu) -> str | None:
    """Why this compact kernel cannot run STREAM, or None if it can."""
    from ..s1f_stage1 import s1f_producer_lds

    npes, tm = config.world_size, int(tile["tile_m"])
    fm = stream_flag_m(tm)
    if tm % fm or fm % STREAM_RUN_ROWS or (tm // fm) * npes > WAVE or npes > 16:
        return f"tile_m={tm} / {npes} ranks: flag tiles do not fit one poll"
    row = wire_row(config)
    if row > 0xFFFF or config.geometry.max_tokens_per_rank > 0xFFFF:
        return "the producer gathers 16-bit rows of a 16-bit width"
    lds = s1f_producer_lds(run_rows=STREAM_RUN_ROWS, row_stride=row)["end"]
    if stream_seg_cols(config) == 3:
        # The kernel's own check (kernel.py): the producer's LDS past its
        # 128-aligned ring, plus the control words beside the arena.
        lds = (lds + 127) // 128 * 128 + stream_table_lds(config)
        need = (lds + 64 + epr_pad(config.experts_per_rank) * 4 + 2047) // 2048
    else:
        lds += stream_table_lds(config)
        need = (lds + 4096 + 2047) // 2048
    if int(ctas_per_cu) * need * 2048 > 327680:
        return f"the producer ring ({lds} B) does not fit {ctas_per_cu} CTAs per CU"
    return None


def stream_npos(config) -> int:
    """(destination, local expert) positions of the run order, padded to a
    power of two of at least one per thread."""
    return _pow2_at_least(config.world_size * config.experts_per_rank, 128)


#: (hidden, inter) whose STREAM segment table packs a position's row count and
#: segment into one word (count | segment << 16: a source's rows of an expert
#: are 16-bit, X1's, and a segment is below 2^15), three columns instead of
#: four. The producers copy the table into LDS past their ring; at Kimi-K3's
#: real EP8 (896 or 912 positions, 1024 padded) the four columns left the
#: small compact tile's 4 CTAs a CU 1280 B short of STREAM, and it ran the
#: dispatch without it. A packed table is checked against the kernel's
#: control words instead of a 4 KB guard. Real 2-node EP8, 320 tokens per
#: rank, us a layer, without STREAM -> packed STREAM: routed only 206.4 ->
#: 178.4, with 2 shared replicas 212.5 -> 185.5.
STREAM_SEG_PACK = {
    (3584, 3072): 1,  # Kimi-K3
    None: 0,
}


def stream_seg_cols(config) -> int:
    """Columns of the STREAM segment table: 3 when STREAM_SEG_PACK packs it
    and the producers' 16-byte copy covers three columns evenly, else 4."""
    npos = stream_npos(config)
    pack = STREAM_SEG_PACK.get(
        (config.hidden_dim, config.geometry.inter_dim), STREAM_SEG_PACK[None]
    )
    if (
        pack
        and 3 * npos % (16 * WAVE) == 0
        and config.world_size * config.experts_per_rank < 1 << 15
    ):
        return 3
    return 4


def stream_table_lds(config) -> int:
    """Bytes of a producer's LDS copy of the segment table."""
    return (stream_seg_cols(config) * stream_npos(config) + 32) * 4


def stream_layout(*, npes, experts_per_rank, max_tok_per_rank, row, tile_cap):
    """Byte offsets of STREAM's local scratch: the send list (route ids,
    segment s at s * max_tok_per_rank), the segment table (run starts, row
    starts, rows and segment per run-order position, then the run count),
    the per-flag-tile source masks and the wire rows."""
    nseg = int(npes) * int(experts_per_rank)
    npos = _pow2_at_least(nseg, 128)

    def al(x):
        return (x + 255) // 256 * 256

    send = 0
    segt = al(send + nseg * int(max_tok_per_rank) * 4)
    tsrc = al(segt + (4 * npos + 32) * 4)
    wire = al(tsrc + int(tile_cap) * 4)
    return {
        "send": send,
        "send_n": nseg * int(max_tok_per_rank),
        "segt": segt,
        "npos": npos,
        "tsrc": tsrc,
        "wire": wire,
        "bytes": al(wire + int(max_tok_per_rank) * int(row)),
    }


def stream_flag_rel(*, npes, experts_per_rank) -> int:
    """STREAM's flag tiles start this far into compact's control region."""
    b = ctl_arena_bytes(npes=npes, experts_per_rank=experts_per_rank)
    return (b + 4095) // 4096 * 4096


def stream_tile_cap(rows: int, tile_m: int) -> int:
    fm = stream_flag_m(tile_m)
    return (int(rows) + fm - 1) // fm


def compact_ctl_region(i: int) -> str:
    """The arena control region of compact's i-th kernel."""
    return "compact_ctl" if i == 0 else f"compact_ctl{i}"


def compact_caps(config, recv_bound: int, tile_m: int) -> int:
    """Compact rows a step with this receive bound may fill: the staged
    plan's capacity at this compact kernel's alignment."""
    from ..compact_plan import compact_row_capacity

    return compact_row_capacity(
        max_recv=int(recv_bound),
        topk=config.topk,
        experts_per_rank=config.experts_per_rank,
        tile_m=int(tile_m),
    )


def compact_regions(config) -> dict:
    """The arena regions compact needs ({} when it is off): a control region
    per kernel, and the staged compact rows / rowmap at least as large as the
    widest kernel's alignment needs (merged with the staged sizes)."""
    if compact_reason(config) is not None:
        return {}
    variants = compact_variants(config)
    caps = max(compact_caps(config, hi, t["tile_m"]) for _, hi, t, _ in variants)
    rows, rowmap = compact_row_regions()
    regions = {rows: caps * wire_row(config), rowmap: (caps + 1) * 8}
    for i, (_, hi, t, ctas) in enumerate(variants):
        nb = ctl_arena_bytes(
            npes=config.world_size, experts_per_rank=config.experts_per_rank
        )
        if stream_reason(config, t, ctas) is None:
            # + STREAM's flag tiles (one FLAG_STRIDE slot each).
            nb = stream_flag_rel(
                npes=config.world_size, experts_per_rank=config.experts_per_rank
            ) + 256 * stream_tile_cap(
                compact_caps(config, hi, t["tile_m"]), t["tile_m"]
            )
            if t.get("ep4") and t["tile_m"] == 128:
                nb += ep4_shard(t["ep4"])["size"]
        regions[compact_ctl_region(i)] = nb
    return regions


def compact_row_regions() -> tuple:
    """compact's wire rows and rowmap: the staged path's."""
    return "disp_out", "ep_rowmap"


def wire_row(config) -> int:
    h = config.hidden_dim
    return (h // 2 + h // 32 + 127) // 128 * 128


def slots_regions(config) -> dict:
    """The arena regions the slots megakernel adds ({} when it is off)."""
    if slots_reason(config) is not None:
        return {}
    epr = config.experts_per_rank
    arrival = slots_arrival_layout(config)
    if arrival is None:
        rows = epr * slots_cap(config)
    else:
        rows = arrival[-1][1] + 2 * epr * arrival[-1][0]
    regions = {"slots_rows": rows * wire_row(config), "slots_rowmap": rows * 8}
    if arrival is not None:
        # What comb_inp holds, but idle at a pattern the reduce waits out. A
        # rank has at most the tokens of the whole step, slots' receive bound.
        regions["slots_comb"] = (
            min(config.geometry.max_tokens_per_rank, slots_recv_cap(config))
            * config.topk
            * config.combine_slot_stride_for(0)
        )
    for i in range(len(slots_variants(config))):
        regions[slots_ctl_region(i)] = ctl_arena_bytes(
            npes=config.world_size, experts_per_rank=epr
        )
    return regions
