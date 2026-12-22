# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


"""Input geometries and special MXFP4 fixtures for FlyDSL PA decode."""

from functools import partial
from itertools import product

import pytest
import torch

from aiter import dtypes
from aiter.utility import fp4_utils


def _mxfp4_dequant(pool):
    """f32 [pages, heads, 128, 128] of a pool of MXFP4 pages (see ``_mxfp4_pages``)."""
    pages, heads, _ = pool.shape
    data = pool[..., : 128 * 64].reshape(-1, 64).clone()
    scale = pool[..., 128 * 64 :].reshape(-1, 4)
    dequant = fp4_utils.mxfp4_to_f32(data) * fp4_utils.e8m0_to_f32(
        scale
    ).repeat_interleave(32, dim=-1)
    return dequant.reshape(pages, heads, 128, 128)


# (tag, (q exponent, K e8m0 byte, K e2m1 bytes, V e2m1 bytes[, V e8m0 byte, tokens])).
# V byte and tokens default to 127 and len(k_codes). Logits stay inside f32; the query
# and K scale alone are extreme. With tokens, Q = K = 0: every token has weight 1, the
# codes cycle over the tokens, and the output is the mean of V, exact in bf16 and
# checked bitwise.
_MXFP4_POOL_SPECS = [
    ("mxfp4-tiny-query", (-80, 207, (0x22, 0xAA), (0x22, 0xAA))),
    ("mxfp4-tiny-query-k2e120", (-80, 247, (0x22, 0xAA), (0x22, 0xAA))),
    ("mxfp4-unit-query-k2e120", (0, 247, (0x22, 0xAA), (0x22, 0xAA))),
    ("mxfp4-subnormal-query-k2e127", (-133, 254, (0x22, 0xAA), (0x22, 0xAA))),
    ("mxfp4-huge-query-k2e-120", (120, 7, (0x22, 0xAA), (0x22, 0xAA))),
    # Logits 0.35, 0.71, 1.06: the softmax weights depend on the restored scale.
    ("mxfp4-weighted", (-104, 227, (0x11, 0x22, 0x33), (0x22, 0xAA, 0x11))),
    # Four equal weights of V = 2**126 (byte 253): output 2**126, but an unscaled f32 PV
    # sum reaches 2**128 before the division.
    ("mxfp4-pv-sum-2e128", (None, 127, (0x00,) * 4, (0x22,) * 4, 253)),
    # Two tokens at 2**127 (byte 254), two zeros: sum 2**128, output 2**126.
    (
        "mxfp4-pv-sum-2e127-mixed",
        (None, 127, (0x00,) * 4, (0x22, 0x00, 0x22, 0x00), 254),
    ),
    # Smallest valid magnitudes (e2m1 0.5 at e8m0 byte 1; byte 0 is unsupported): the PV
    # sum nears the f32 subnormal floor under the P shift and must stay exact, not zero.
    ("mxfp4-pv-1tok-2e-126", (None, 127, (0,), (0x22,), 1, 1)),
    ("mxfp4-pv-1tok-2e-127", (None, 127, (0,), (0x11,), 1, 1)),
    ("mxfp4-pv-4tok-2e-127", (None, 127, (0,), (0x11,), 1, 4)),
    ("mxfp4-pv-4tok-mixed-2e-126", (None, 127, (0,), (0x11, 0x33), 1, 4)),
    # Largest context one task owns (4096 staged pages) at the largest finite V
    # (1.5 * 2**127): an unscaled f32 PV sum would reach 1.5 * 2**146.
    ("mxfp4-pv-ctx2e19-v2e127", (None, 127, (0,), (0x33,), 254, 2**19)),
]


def _mxfp4_pool_inputs(
    q_exp, k_byte, k_codes, v_codes, v_byte=127, tokens=None, *, device
):
    """One-head decode over hand-built MXFP4 pages (every logical page is page 0).

    A bf16 query at 2**q_exp (zero for None) meets K scales of 2**(k_byte - 127): the
    logits are finite, but the e4m3-normalized query times such a K scale reaches f32
    range or beyond before the query scale is restored. V scales of 2**(v_byte - 127)
    test the PV sum: it must not overflow where the output is finite. With ``tokens``
    the context is that long, and tokens past it hold 6.0 so a missing mask shows.
    """
    length = tokens or len(k_codes)
    rows = min(length, 128)

    def page(codes, exponent, poison=False):
        pool = torch.zeros(1, 1, 128 * 64 + 128 * 4, dtype=torch.uint8, device=device)
        data, scale = pool[..., : 128 * 64], pool[..., 128 * 64 :]
        if poison:
            data[...] = 0x77
            scale[...] = exponent
        for token in range(rows):
            data.view(1, 1, 128, 64)[..., token, :] = codes[token % len(codes)]
        scale.view(1, 1, 128, 4)[..., :rows, :] = exponent
        return pool, _mxfp4_dequant(pool)

    query = torch.full(
        (1, 1, 128),
        0.0 if q_exp is None else 2.0**q_exp,
        dtype=torch.bfloat16,
        device=device,
    )
    table = torch.zeros(1, -(-length // 128), dtype=torch.int32, device=device)
    context = torch.tensor([length], dtype=torch.int32, device=device)
    return (
        query,
        page(k_codes, k_byte),
        page(v_codes, v_byte, poison=tokens is not None and length < 128),
        table,
        context,
    )


def _short_bound_pool(*, device):
    """313 pages, K = 0 (uniform softmax), V = 1 only on logical pages 256 and up: the
    output is the share of those tokens (0.18) unless their pages go through the table.
    """
    pages, length = 313, 40000
    table = torch.randperm(pages, dtype=torch.int32, device=device)[None]
    key_pool = torch.zeros(
        pages, 1, 128 * 64 + 128 * 4, dtype=torch.uint8, device=device
    )
    value_pool = torch.zeros_like(key_pool)
    key_pool[..., 128 * 64 :] = value_pool[..., 128 * 64 :] = 127
    value_pool[table[0, 256:].long(), :, : 128 * 64] = 0x22
    query = torch.ones(1, 16, 128, dtype=torch.bfloat16, device=device)
    context = torch.tensor([length], dtype=torch.int32, device=device)
    return (
        query,
        (key_pool, _mxfp4_dequant(key_pool)),
        (value_pool, _mxfp4_dequant(value_pool)),
        table,
        context,
    )


def _tail_pool(lengths, query_length, tail_page, *, device):
    """K = 0 (uniform softmax), V = 1 only on logical pages ``tail_page`` and up:
    each row's output is the share of those tokens it sees, 0 if they are dropped.
    """
    width = -(-max(lengths) // 128)
    pages = len(lengths) * width
    table = torch.randperm(pages, dtype=torch.int32, device=device)
    table = table.reshape(len(lengths), width)
    key_pool = torch.zeros(
        pages, 1, 128 * 64 + 128 * 4, dtype=torch.uint8, device=device
    )
    value_pool = torch.zeros_like(key_pool)
    key_pool[..., 128 * 64 :] = value_pool[..., 128 * 64 :] = 127
    value_pool[table[:, tail_page:].reshape(-1).long(), :, : 128 * 64] = 0x22
    query = torch.ones(
        len(lengths) * query_length, 16, 128, dtype=torch.bfloat16, device=device
    )
    context = torch.tensor(lengths, dtype=torch.int32, device=device)
    return (
        query,
        (key_pool, _mxfp4_dequant(key_pool)),
        (value_pool, _mxfp4_dequant(value_pool)),
        table,
        context,
    )


def _window_head_pool(lengths, query_length, window, *, device):
    """K = 0, V = 1, but tokens before every row's window start carry a 2**20
    V scale. Counted in the running scale S_b, they would push the visible
    V'' below E4M3's range; each visible row's output is 1.
    """
    width = -(-max(lengths) // 128)
    pages = len(lengths) * width
    table = torch.randperm(pages, dtype=torch.int32, device=device)
    table = table.reshape(len(lengths), width)
    key_pool = torch.zeros(
        pages, 1, 128 * 64 + 128 * 4, dtype=torch.uint8, device=device
    )
    value_pool = torch.zeros_like(key_pool)
    key_pool[..., 128 * 64 :] = 127
    value_pool[..., : 128 * 64] = 0x22
    scales = torch.full(
        (len(lengths), width * 128), 127, dtype=torch.uint8, device=device
    )
    for seq, length in enumerate(lengths):
        scales[seq, : max(0, length - query_length + 1 - window)] = 127 + 20
    value_pool[table.reshape(-1).long(), 0, 128 * 64 :] = scales.reshape(
        -1, 128
    ).repeat_interleave(4, dim=1)
    query = torch.ones(
        len(lengths) * query_length, 16, 128, dtype=torch.bfloat16, device=device
    )
    context = torch.tensor(lengths, dtype=torch.int32, device=device)
    return (
        query,
        (key_pool, _mxfp4_dequant(key_pool)),
        (value_pool, _mxfp4_dequant(value_pool)),
        table,
        context,
    )


_COMMON_CASES = [
    ("decode", {"block_size": 16, "max_partitions": 1, "quant": "fused"}),
    (
        "window",
        {
            "query_length": 4,
            "group_size": 16,
            "block_size": 128,
            "max_partitions": 7,
            "window": 257,
            "sink_dtype": torch.float32,
        },
    ),
    (
        "head1024",
        {
            "group_size": 4,
            "head_dim": 1024,
            "block_size": 128,
            "sink_dtype": torch.bfloat16,
        },
    ),
    *[
        (
            f"{pattern}-page{page}-g{group}",
            {"group_size": group, "block_size": page, "pattern": pattern},
        )
        for page, group in ((16, 8), (128, 16))
        for pattern in ("small_query", "probability_tail")
    ],
    # Sparse decode rows of up to 2048 tokens take 8 partitions, which gfx1250
    # merges within one workgroup cluster; replays must not see stale partials.
    (
        "cluster8",
        {
            "group_size": 16,
            "block_size": 16,
            "lengths": ((2048,) * 6 + (0, 1, 257, 2047)) * 2,
            "max_partitions": 8,
            "capture": True,
            "cluster": 8,
            "cluster_steps": True,
            "quant": "fused",
        },
    ),
    # Batches within one 16-CTA cluster per CU split each row into 16
    # step-sized parts whatever the cap; short rows leave parts idle.
    (
        "cluster16-steps",
        {
            "group_size": 16,
            "block_size": 16,
            "lengths": (2048,) * 6 + (0, 1, 129, 257, 2047),
            "max_partitions": 8,
            "capture": True,
            "cluster": 16,
            "cluster_steps": True,
            "quant": "fused",
        },
    ),
    # Two KV heads split each row's steps per head and keep their partials
    # apart.
    (
        "cluster16-steps-kv2",
        {
            "kv_heads": 2,
            "group_size": 8,
            "block_size": 16,
            "lengths": (2048, 0, 129, 1000, 2047),
            "max_partitions": 8,
            "capture": True,
            "cluster": 16,
            "cluster_steps": True,
        },
    ),
    # Block tables of more than 16 steps keep plan-derived tasks.
    (
        "cluster4-wide-table",
        {
            "group_size": 16,
            "block_size": 16,
            "lengths": (1000, 0, 777, 1),
            "table_width": 129,
            "max_partitions": 8,
            "cluster": 4,
            "cluster_steps": False,
        },
    ),
    # Two query tiles take 64-token steps, so these clusters keep
    # plan-derived tasks rather than 16 step-sized parts.
    (
        "cluster2-gqa32",
        {
            "group_size": 32,
            "block_size": 16,
            "lengths": (512, 0, 1, 300),
            "max_partitions": 2,
            "cluster": 2,
            "cluster_steps": False,
        },
    ),
    # A budget beyond two CTAs per CU grows the grid past the 128-token step
    # bounds (two CTAs per CU for BF16, four for FP8): plan-derived tasks.
    (
        "cluster8-wide-grid",
        {
            "group_size": 16,
            "block_size": 16,
            "lengths": ((2048,) * 4 + (0, 1, 129, 1000)) * 20,
            "max_partitions": 8,
            "budget": 2048,
            "cluster": 8,
            "cluster_steps": False,
        },
    ),
    # FP8-output clusters with ragged rows (GQA 6 over 4 CTAs, D64) and with
    # several rows per wave (GQA 32 over 2); single tasks pad an M-tile or
    # span two.
    (
        "g6-d64-cluster4",
        {
            "group_size": 6,
            "head_dim": 64,
            "block_size": 16,
            "lengths": (1024,) * 3 + (0, 1, 300),
            "window": 600,
            "max_partitions": 4,
            "cluster": 4,
            "quant": "fused",
        },
    ),
    (
        "g32-d256-page128-cluster2",
        {
            "group_size": 32,
            "head_dim": 256,
            "block_size": 128,
            "lengths": (512,) * 3 + (0, 200),
            "max_partitions": 2,
            "cluster": 2,
            "quant": "fused",
        },
    ),
    (
        "mtp4-g16-page128",
        {
            "query_length": 4,
            "group_size": 16,
            "block_size": 128,
            "max_partitions": 7,
            "sink_dtype": torch.float32,
        },
    ),
    # More than 240 split sequences share two-sequence clusters on gfx1250;
    # an odd batch pads the last cluster, and empty rows still meet the barrier.
    (
        "cluster2-shared",
        {
            "group_size": 16,
            "block_size": 16,
            "lengths": (512, 0, 300) * 81,
            "max_partitions": 2,
            "capture": True,
            "cluster": 2,
            "cluster_seqs": 2,
            "cluster_steps": True,
            "quant": "fallback",
        },
    ),
]
# Non-causal blocks (e.g. DFlash draft blocks whose own keys are cached) let
# every row see the whole context, so lengths below query_length leave no row
# empty. FP8 P error over a handful of keys exceeds the tolerance, so random
# FP8 cases keep lengths of 0, 1 or a few hundred; the FP8 one-hot case covers
# short contexts exactly.
_NONCAUSAL_CASES = [
    (
        "noncausal-q5-g4-d64",
        {
            "causal": False,
            "query_length": 5,
            "kv_heads": 2,
            "group_size": 4,
            "head_dim": 64,
            "block_size": 16,
            "lengths": (0, 1, 255, 256, 257, 1029),
            "max_partitions": 3,
        },
    ),
    (
        "noncausal-q7-page128",
        {
            "causal": False,
            "query_length": 7,
            "kv_heads": 2,
            "group_size": 4,
            "head_dim": 64,
            "block_size": 128,
            "max_partitions": 5,
            "sink_dtype": torch.float32,
        },
    ),
    # Full and partial page-128 tiles at G16. FP8 per-token splits the rows
    # across CTAs; gfx950 BF16 runs the fused BF16 multi-query tile.
    (
        "noncausal-q4-g16-tile-edge",
        {
            "causal": False,
            "query_length": 4,
            "group_size": 16,
            "block_size": 128,
            "lengths": (1, 256, 257, 259, 260, 515),
            "max_partitions": 2,
        },
    ),
    (
        "noncausal-q5-mixed-np96",
        {
            "causal": False,
            "query_length": 5,
            "kv_heads": 2,
            "group_size": 4,
            "head_dim": 64,
            "block_size": 16,
            "lengths": (97 * 256,) + (0, 1, 257, 1027) * 10,
            "max_partitions": 96,
            "budget": 4096,
        },
    ),
    (
        "noncausal-q5-g4-d64-page128",
        {
            "causal": False,
            "query_length": 5,
            "kv_heads": 2,
            "group_size": 4,
            "head_dim": 64,
            "block_size": 128,
            "lengths": (0, 1, 255, 256, 257, 1029, 3000),
            "max_partitions": 8,
        },
    ),
    # One query row sees the same keys either way, so both modes share a kernel.
    (
        "noncausal-q1",
        {"causal": False, "group_size": 8, "block_size": 64, "max_partitions": 2},
    ),
    (
        "noncausal-q1-window",
        {
            "causal": False,
            "group_size": 8,
            "block_size": 64,
            "window": 100,
            "lengths": (0, 1, 99, 100, 101, 1027),
            "max_partitions": 2,
        },
    ),
    # Two-sided windows keep each row's causal left edge. Lengths straddle
    # W + query_length - 1, where the oldest row first loses keys, and tile edges.
    (
        "noncausal-window-q5-g4-d64",
        {
            "causal": False,
            "query_length": 5,
            "kv_heads": 2,
            "group_size": 4,
            "head_dim": 64,
            "block_size": 16,
            "window": 300,
            "lengths": (0, 1, 255, 300, 304, 305, 557, 1029, 3000),
            "max_partitions": 4,
            "sink_dtype": torch.float32,
        },
    ),
    # DFlash2 drafter geometry: GQA 4, head 128, window 2048, blocks of 8 and 16.
    *[
        (
            f"noncausal-window2048-q{query_length}-page{page}",
            {
                "causal": False,
                "query_length": query_length,
                "kv_heads": 2,
                "group_size": 4,
                "block_size": page,
                "window": 2048,
                "lengths": tuple(
                    length + query_length for length in (2047, 2048, 2303, 2304)
                )
                + (1, 9000),
                "max_partitions": 8,
            },
        )
        for query_length, page in ((8, 128), (16, 16))
    ],
]
_FP8_NONCAUSAL_CASES = _NONCAUSAL_CASES + [
    # One-hot tokens cover contexts shorter than the block exactly.
    (
        "noncausal-q5-short-one-hot",
        {
            "causal": False,
            "query_length": 5,
            "kv_heads": 2,
            "group_size": 4,
            "head_dim": 64,
            "block_size": 16,
            "lengths": (0, 1, 2, 3, 4, 5, 6, 17),
            "max_partitions": 2,
            "pattern": "one_hot_token",
        },
    ),
    # Full tiles of the fused gfx950 per-token MTP4 schedule skip the mask. A
    # 66-tile row keeps the plan wide enough that the query rows stay fused.
    (
        "noncausal-q4-g16-mtp4-fused",
        {
            "causal": False,
            "query_length": 4,
            "group_size": 16,
            "block_size": 128,
            "lengths": (65 * 256 + 3, 1, 256, 257, 259, 515),
            "max_partitions": 64,
            "budget": 4096,
            "mtp4_fused": True,
        },
    ),
    # Two KV heads keep a windowed MTP4 plan's query rows fused.
    (
        "noncausal-window-q4-g16-mtp4-fused",
        {
            "causal": False,
            "query_length": 4,
            "kv_heads": 2,
            "group_size": 16,
            "block_size": 128,
            "window": 300,
            "lengths": (65 * 256 + 3, 1, 256, 257, 259, 515),
            "max_partitions": 64,
            "budget": 4096,
            "mtp4_fused": True,
        },
    ),
    # One-hot tokens mark the keys each row sees, so a window edge one token off,
    # or one shared by the block, fails. Window 3 ends before the newest row.
    *[
        (
            f"noncausal-window{window}-q5-one-hot",
            {
                "causal": False,
                "query_length": 5,
                "kv_heads": 2,
                "group_size": 4,
                "head_dim": 64,
                "block_size": 16,
                "window": window,
                "lengths": lengths,
                "max_partitions": 3,
                "pattern": "one_hot_token",
            },
        )
        for window, lengths in (
            (3, (1, 2, 3, 5, 7, 17, 260)),
            (300, (4, 5, 6, 298, 299, 303, 304, 305, 600, 1029)),
        )
    ],
    # Random keys hide a few edge keys of a 2048-key window; one-hot ones do not.
    (
        "noncausal-window2048-q16-one-hot",
        {
            "causal": False,
            "query_length": 16,
            "kv_heads": 2,
            "group_size": 4,
            "block_size": 16,
            "window": 2048,
            "lengths": (2062, 2063, 2064, 2318, 2319, 2320, 4111),
            "max_partitions": 8,
            "pattern": "one_hot_token",
        },
    ),
]
# The mask does not depend on the query dtype or V layout: the per-tensor and
# per-token (tuned gfx950) schedules in BF16, and the FP16 / plain-V path.
_FP8_NONCAUSAL_VARIANTS = (
    (torch.bfloat16, "per-tensor", True),
    (torch.bfloat16, "per-token", True),
    (torch.float16, "per-tensor", False),
)
_FP8_CASES = _COMMON_CASES + [
    # Page128 clusters under a length bound give each CTA a fixed run of
    # tiles: bound rows split evenly, shorter rows leave CTAs idle, and rows
    # within one tile store directly. A nine-tile bound takes nine CTAs.
    (
        "cluster16-runs-page128",
        {
            "group_size": 16,
            "block_size": 128,
            "lengths": (8192, 0, 1, 129, 1000, 4097, 7777, 8191),
            "max_partitions": 16,
            "capture": True,
            "cluster": 16,
            "cluster_runs": True,
        },
    ),
    (
        "cluster16-runs-page128-kv2",
        {
            "kv_heads": 2,
            "group_size": 8,
            "block_size": 128,
            "lengths": (2048, 300, 0, 2049),
            "max_partitions": 16,
            "cluster": 9,
            "cluster_runs": True,
        },
    ),
    (
        "packed-mtp4",
        {
            "query_length": 4,
            "kv_heads": 2,
            "group_size": 8,
            "head_dim": 256,
            "block_size": 128,
            "max_partitions": 7,
            "sink_dtype": torch.float32,
        },
    ),
    (
        "mtp",
        {
            "query_length": 3,
            "kv_heads": 2,
            "group_size": 4,
            "head_dim": 64,
            "max_partitions": 3,
            "sink_dtype": torch.float16,
        },
    ),
    (
        "head256",
        {
            "query_length": 2,
            "kv_heads": 2,
            "head_dim": 256,
            "block_size": 16,
            "max_partitions": 7,
        },
    ),
    (
        "default-cap",
        {"group_size": 16, "block_size": 128, "max_partitions": None, "quant": "fused"},
    ),
    # Four 16-row query tiles at D128 give each gfx1250 wave its own tile.
    # Varied token magnitudes make a misplaced per-token scale fail; rows past
    # one page run unmasked interior pages (two-token rows exceed FP8 P error).
    (
        "mtp4-g16-page128-direct",
        {"query_length": 4, "group_size": 16, "block_size": 128, "quant": "fused"},
    ),
    (
        "mtp4-g16-page128-varied",
        {
            "query_length": 4,
            "group_size": 16,
            "block_size": 128,
            "max_partitions": None,
            "lengths": (65, 129, 257, 300, 1027, 4100),
            "pattern": "varied",
        },
    ),
    (
        "mtp4-g16-page128-probability_tail",
        {
            "query_length": 4,
            "group_size": 16,
            "block_size": 128,
            "pattern": "probability_tail",
        },
    ),
    # One task slot per sequence: slots of the empty rows give the long row
    # several tasks, which its last-arriving CTA merges across replays.
    (
        "mtp4-g16-page128-merge",
        {
            "query_length": 4,
            "group_size": 16,
            "block_size": 128,
            "lengths": (0, 0, 1027, 4100),
            "max_partitions": 4,
            "budget": 1,
            "capture": True,
        },
    ),
    # 60 rows pad the last wave's tile; GQA 8 puts two queries in each tile.
    (
        "mtp5-g12-page128",
        {
            "query_length": 5,
            "group_size": 12,
            "block_size": 128,
            "max_partitions": 7,
            "quant": "fused",
        },
    ),
    ("mtp8-g8-page128", {"query_length": 8, "block_size": 128, "max_partitions": 7}),
]
_BF16_CASES = _COMMON_CASES + [
    *_NONCAUSAL_CASES,
    # Fixed runs of tiles, as for FP8; one-CTA grids stage two pages a step.
    (
        "cluster16-runs-page128",
        {
            "group_size": 16,
            "block_size": 128,
            "lengths": (8192, 0, 1, 129, 1000, 4097, 7777, 8191),
            "max_partitions": 16,
            "capture": True,
            "cluster": 16,
            "cluster_runs": True,
        },
    ),
    (
        "cluster9-runs-page128-bs1",
        {
            "group_size": 16,
            "block_size": 128,
            "lengths": (2049,),
            "max_partitions": 16,
            "cluster": 9,
            "cluster_runs": True,
        },
    ),
    (
        "mtp",
        {
            "query_length": 4,
            "kv_heads": 2,
            "group_size": 4,
            "head_dim": 64,
            "max_partitions": 3,
            "sink_dtype": torch.float16,
        },
    ),
    (
        "head256",
        {"kv_heads": 2, "head_dim": 256, "block_size": 16, "max_partitions": 7},
    ),
    (
        "cluster16",
        {
            "group_size": 16,
            "block_size": 16,
            "lengths": ((4096,) * 3 + (0, 255)) * 4,
            "max_partitions": 16,
            "cluster": 16,
            "cluster_steps": False,
        },
    ),
    # The spilling D1024/G16/MTP4 page128 tile splits its query rows over four
    # CTAs on gfx1250, so its FP8 output takes the standalone quant.
    (
        "head1024-mtp4-g16-page128",
        {
            "query_length": 4,
            "group_size": 16,
            "head_dim": 1024,
            "block_size": 128,
            "quant": "fallback",
        },
    ),
    # Plain BF16 V takes 64-token page16 steps: plan-derived tasks.
    (
        "cluster2-plain-v",
        {
            "group_size": 16,
            "block_size": 16,
            "lengths": (512, 0, 1, 300),
            "max_partitions": 2,
            "trans_v": False,
            "cluster": 2,
            "cluster_steps": False,
        },
    ),
    ("head192-decode", {"group_size": 16, "head_dim": 192, "max_partitions": 4}),
    (
        "head192-mtp",
        {"query_length": 4, "group_size": 16, "head_dim": 192, "max_partitions": 4},
    ),
    # Large BF16 Q/P operands must split MTP rows to fit the LDS budget.
    *[
        (
            f"head{dim}-mtp-split{splits}",
            {
                "query_length": length,
                "group_size": 16,
                "head_dim": dim,
                "max_partitions": 4,
            },
        )
        for length, dim, splits in ((4, 512, 2), (4, 1024, 4), (3, 1024, 3))
    ],
    (
        "noncausal-head512-mtp-split2",
        {
            "causal": False,
            "query_length": 4,
            "group_size": 16,
            "head_dim": 512,
            "max_partitions": 4,
        },
    ),
    # Four 16-row query tiles at D64/D128 over page128 caches: on gfx1250, wave
    # pairs share two tiles and split every page, in each output mode. One
    # task per sequence runs window-masked, unmasked and causal pages in turn;
    # one slot per sequence merges the long rows' tasks across replays.
    (
        "mtp4-g16-page128-direct",
        {"query_length": 4, "group_size": 16, "block_size": 128, "quant": "fused"},
    ),
    (
        "mtp4-g16-page128-cluster",
        {
            "query_length": 4,
            "kv_heads": 2,
            "group_size": 16,
            "block_size": 128,
            "max_partitions": 7,
            "quant": "fallback",
        },
    ),
    (
        "mtp4-g16-page128-merge",
        {
            "query_length": 4,
            "group_size": 16,
            "block_size": 128,
            "lengths": (0, 0, 1027, 4100),
            "max_partitions": 4,
            "budget": 1,
            "capture": True,
            "quant": "fallback",
        },
    ),
    (
        "mtp4-g16-page128-fp16-query",
        {
            "query_length": 4,
            "group_size": 16,
            "block_size": 128,
            "query_dtype": torch.float16,
            "lengths": (65, 1027, 4100),
            "max_partitions": 3,
            "sink_dtype": torch.float16,
        },
    ),
    (
        "mtp4-g16-page128-window",
        {
            "query_length": 4,
            "group_size": 16,
            "block_size": 128,
            "lengths": (65, 300, 1027, 4100),
            "window": 700,
            "sink_dtype": torch.float32,
        },
    ),
    # 60 rows pad the last tile; GQA 8 puts two queries in each tile.
    (
        "mtp5-g12-page128",
        {"query_length": 5, "group_size": 12, "block_size": 128, "max_partitions": 7},
    ),
    ("mtp8-g8-page128", {"query_length": 8, "block_size": 128, "max_partitions": 7}),
    # D64 takes the same wave-pair pipeline with V chunks 1 KiB apart.
    *[
        (f"{name}-d64", dict(geometry, head_dim=64))
        for name, geometry in (
            (
                "mtp4-g16-page128-direct",
                {"query_length": 4, "group_size": 16, "block_size": 128},
            ),
            (
                "mtp4-g16-page128-cluster",
                {
                    "query_length": 4,
                    "kv_heads": 2,
                    "group_size": 16,
                    "block_size": 128,
                    "max_partitions": 7,
                },
            ),
            (
                "mtp4-g16-page128-merge",
                {
                    "query_length": 4,
                    "group_size": 16,
                    "block_size": 128,
                    "lengths": (0, 0, 1027, 4100),
                    "max_partitions": 4,
                    "budget": 1,
                    "capture": True,
                },
            ),
            (
                "mtp4-g16-page128-window",
                {
                    "query_length": 4,
                    "group_size": 16,
                    "block_size": 128,
                    "lengths": (65, 300, 1027, 4100),
                    "window": 700,
                    "sink_dtype": torch.float32,
                },
            ),
            (
                "mtp5-g12-page128",
                {
                    "query_length": 5,
                    "group_size": 12,
                    "block_size": 128,
                    "max_partitions": 7,
                },
            ),
        )
    ],
    ("graph-workspace", {"query_length": 4, "max_partitions": 7, "capture": True}),
    (
        "noncausal-graph-workspace",
        {
            "causal": False,
            "query_length": 5,
            "kv_heads": 2,
            "group_size": 4,
            "head_dim": 64,
            "max_partitions": 7,
            "capture": True,
        },
    ),
    # A window narrower than the block ends W - 1 keys after each row.
    (
        "noncausal-window3-q5",
        {
            "causal": False,
            "query_length": 5,
            "kv_heads": 2,
            "group_size": 4,
            "head_dim": 64,
            "block_size": 16,
            "window": 3,
            "lengths": (1, 2, 5, 7, 260, 1029),
            "max_partitions": 3,
        },
    ),
    (
        "loose-bound",
        {
            "block_size": 16,
            "lengths": (0, 1, 257, 300, 512),
            "max_partitions": None,
            "table_width": 768,
            "max_context": None,
        },
    ),
    (
        "head192-np80",
        {
            "group_size": 16,
            "head_dim": 192,
            "lengths": (80 * 256,),
            "max_partitions": 80,
        },
    ),
    *[
        (
            f"head{dim}-mixed-np96",
            {
                "query_length": 4,
                "kv_heads": 2,
                "group_size": 16,
                "head_dim": dim,
                "lengths": (97 * 256,) + (0, 1, 257, 1027) * 10,
                "max_partitions": 96,
                "budget": 4096,
            },
        )
        for dim in (256, 128)
    ],
]
# FP8 head 256, page 64, plain V, uniform query length with at most 32 query
# rows: the gfx950 pipe, for per-tensor and per-token scales. A plan-independent
# staging bound selects its specialization;
# other architectures run the same cases on the generic path.
_PIPE_BASE = {
    "kv_dtype": "fp8",
    "scale_mode": "per-tensor",
    "trans_v": False,
    "head_dim": 256,
    "block_size": 64,
    "group_size": 8,
    "pipe": True,
}
_NHD_BASE = {**_PIPE_BASE, "layout": "nhd"}
_PIPE_CASES = [
    # At GQA 8, query length q gives 8 * q rows: one M-tile at 1 and 2 (1 pads
    # it), two at 3 and 4 (3 pads the second). Lengths put some row's causal
    # edge on a page or tile boundary, and lengths below q leave rows empty.
    # P is FP8, so random rows see 0, 1 or at least 6 tokens; the token
    # one-hot token pattern covers short contexts exactly.
    #
    # A task needing more than 4096 page ids cannot stage the whole list.
    (
        "d256-unstaged-q2",
        {
            **_PIPE_BASE,
            "query_length": 2,
            "lengths": (0, 1, 65, 257, 8192),
            "max_partitions": 4,
            "budget": 1,
            "table_width": 20000,
            "max_context": None,
            "staged": False,
        },
    ),
    # max_context_length below the real context used to index past the staged
    # page ids and fault. The tail must still match a full-context reference.
    (
        "d256-page64-short-bound",
        {
            **_PIPE_BASE,
            "lengths": (128 * 1024,),
            "max_partitions": 1,
            "max_context": 8192,
            "budget": 1,
        },
    ),
    # 81 and 130 partitions leave a short tail, and sequences with few or no
    # tasks must not change a channel.
    *(
        (
            f"d256-page64-q4-np{partitions}",
            {
                **_PIPE_BASE,
                "query_length": 4,
                "lengths": (0, 1, 257, 66532),
                "max_partitions": partitions,
                "budget": partitions,
                "pattern": "one_hot_v",
            },
        )
        for partitions in (81, 130)
    ),
    # Without the causal mask each row of the one-hot pattern sees every token.
    (
        "d256-page64-q4-noncausal",
        {
            **_PIPE_BASE,
            "causal": False,
            "query_length": 4,
            "lengths": (0, 1, 3, 65, 257, 2049),
            "max_partitions": 4,
            "pattern": "one_hot_token",
        },
    ),
    (
        "d256-page64-q4-noncausal-window",
        {
            **_PIPE_BASE,
            "causal": False,
            "query_length": 4,
            "window": 70,
            "lengths": (0, 1, 3, 65, 72, 73, 257, 2049),
            "max_partitions": 4,
            "pattern": "one_hot_token",
        },
    ),
    # NHD caches. Window 3 is narrower than the block, so each older row's
    # window ends W - 1 keys past it, before the newest key.
    *[
        (
            name,
            {
                **_NHD_BASE,
                "causal": False,
                "query_length": 4,
                "window": window,
                "lengths": (0, 1, 3, 5, 65, 66, 257, 2049),
                "max_partitions": 8,
                "pattern": "one_hot_token",
                "nhd_bufs": 2,
            },
        )
        for name, window in (
            ("nhd-d256-page64-q4-noncausal", 0),
            ("nhd-d256-page64-q4-noncausal-window3", 3),
        )
    ],
    # A head-major pool of 2**15 + 1 blocks puts KV head 2 past 2**31 bytes, so
    # the host must select wide addressing and widen the head term. 288 CTAs
    # exceed the CU count, which selects one V buffer. The long sequence gives
    # each task four tiles that reuse that buffer, and its last tile ends
    # mid-page with two empty pages.
    (
        "nhd-d256-page64-hkv3-head-major-wide",
        {
            **_NHD_BASE,
            "kv_heads": 3,
            "lengths": (1, 65, 32600),
            "max_partitions": 32,
            "nhd_order": "head",
            "pool_blocks": 2**15 + 1,
            "wide": True,
            "nhd_bufs": 1,
        },
    ),
    (
        "nhd-d256-page64",
        {
            **_NHD_BASE,
            "lengths": (0, 1, 63, 64, 65, 255, 256, 257, 8192),
            "max_partitions": 8,
            "nhd_bufs": 2,
            "nhd_contracts": True,
        },
    ),
    # Every KV head in one token row: a head stride of one K/V row pair and a
    # token stride of all heads' rows.
    (
        "nhd-d256-page64-hkv2-token-rows",
        {
            **_NHD_BASE,
            "kv_heads": 2,
            "nhd_order": "token",
            "lengths": (1, 65, 257, 4097),
            "max_partitions": 8,
            "nhd_bufs": 2,
        },
    ),
    # Two M-tiles always take two V buffers. The longest sequence gives tasks
    # several tiles that alternate them, and the last task ends mid-page.
    (
        "nhd-d256-page64-q3",
        {
            **_NHD_BASE,
            "query_length": 3,
            "lengths": (0, 1, 2, 3, 5, 65, 257, 2049),
            "max_partitions": 8,
            "pattern": "one_hot_token",
        },
    ),
    (
        "nhd-d256-page64-q4",
        {
            **_NHD_BASE,
            "query_length": 4,
            "lengths": (0, 1, 65, 66, 257, 258, 8258),
            "max_partitions": 8,
            "nhd_bufs": 2,
            "capture": True,
        },
    ),
    # Per-token scales take the same pipe. The wide grid takes the one-buffer
    # NHD path, whose V gather must not be replaced by a plain-V reload.
    (
        "d256-page64-per-token",
        {
            **_PIPE_BASE,
            "scale_mode": "per-token",
            "lengths": (1, 65, 257, 1027),
            "max_partitions": 4,
            "pattern": "varied",
        },
    ),
    (
        "d256-page64-q4-per-token",
        {
            **_PIPE_BASE,
            "scale_mode": "per-token",
            "query_length": 4,
            "lengths": (0, 1, 65, 257, 2049),
            "max_partitions": 4,
            "pattern": "varied",
        },
    ),
    (
        "d256-page64-q4-per-token-noncausal",
        {
            **_PIPE_BASE,
            "scale_mode": "per-token",
            "causal": False,
            "query_length": 4,
            "lengths": (0, 1, 65, 257, 2049),
            "max_partitions": 4,
            "pattern": "varied",
        },
    ),
    (
        "nhd-d256-page64-per-token",
        {
            **_NHD_BASE,
            "scale_mode": "per-token",
            "lengths": (1, 65, 257, 1027),
            "max_partitions": 4,
            "pattern": "varied",
            "nhd_bufs": 2,
        },
    ),
    (
        "nhd-d256-page64-q4-per-token",
        {
            **_NHD_BASE,
            "scale_mode": "per-token",
            "query_length": 4,
            "lengths": (0, 1, 65, 257, 2049),
            "max_partitions": 4,
            "pattern": "varied",
            "nhd_bufs": 2,
        },
    ),
    (
        "nhd-d256-page64-per-token-wide-grid",
        {
            **_NHD_BASE,
            "scale_mode": "per-token",
            "kv_heads": 3,
            "lengths": (1, 65, 32600),
            "max_partitions": 32,
            "pattern": "varied",
            "nhd_bufs": 1,
        },
    ),
    # A window-257 plan is single-tile and keeps one set of per-token K/V
    # scales. Window 8193 at budget 1 gives tasks that start mid-sequence and
    # loop over tiles with window-bounded page staging.
    (
        "nhd-d256-page64-q4-w257-per-token",
        {
            **_NHD_BASE,
            "scale_mode": "per-token",
            "query_length": 4,
            "window": 257,
            "lengths": (0, 1, 258, 1027, 8258),
            "max_partitions": 8,
            "pattern": "varied",
        },
    ),
    (
        "nhd-d256-page64-w8193",
        {
            **_NHD_BASE,
            "window": 8193,
            "lengths": (1, 257, 8193, 20000),
            "max_partitions": 2,
            "budget": 1,
        },
    ),
]
# MXFP4 K/V on gfx950/gfx1250: head_dim 128, page 128, one query token a row, an
# e4m3 or a bf16 query. Plan-free runs one task per row; unequal 32-element blocks
# make a block/scale mix-up visible.
_E4M3 = torch.float8_e4m3fn
_MXFP4_SWEEP = (1, 15, 16, 17, 127, 128, 129, 255, 256, 257, 511, 2047, 2048)
_MXFP4_BASE = {
    "kv_dtype": "mxfp4",
    "block_size": 128,
    "group_size": 16,
    "max_partitions": None,
    "pattern": "block_scales",
}
_MXFP4_CASES = [
    *[
        (
            f"mxfp4-g{group}-{'e4m3' if dtype == _E4M3 else 'bf16'}-q",
            {
                **_MXFP4_BASE,
                "group_size": group,
                "query_dtype": dtype,
                "lengths": _MXFP4_SWEEP,
            },
        )
        for group in (16, 8)
        for dtype in (torch.bfloat16, _E4M3)
    ],
    *[
        (
            f"mxfp4-plan-free-{'e4m3' if dtype == _E4M3 else 'bf16'}-q",
            {
                **_MXFP4_BASE,
                "query_dtype": dtype,
                "plan_free": True,
                "lengths": (1, 16, 255, 256, 257, 1000, 2048, 4097, 5000),
            },
        )
        for dtype in (torch.bfloat16, _E4M3)
    ],
    *[
        (
            f"mxfp4-kv{kv_heads}-g{group}",
            {
                **_MXFP4_BASE,
                "query_dtype": _E4M3,
                "kv_heads": kv_heads,
                "group_size": group,
                "lengths": (1, 17, 300, 1025),
            },
        )
        for kv_heads, group in ((2, 16), (4, 4), (1, 1), (1, 3))
    ],
    *[
        (
            f"mxfp4-np{partitions}",
            {
                **_MXFP4_BASE,
                "query_dtype": _E4M3,
                "max_partitions": partitions,
                "lengths": (16, 255, 1000, 4097, 5000),
            },
        )
        for partitions in (1, 2, 3, 8)
    ],
    # Default-plan decode of one M-tile: clusters that run in one round split
    # their waves by dims (one and two tiles a CTA at 4k and 8k, a part-filled
    # M-tile at G8); 64 tiles take one-tile tasks and the reducer.
    *[
        (
            (
                f"mxfp4-decode-g{group}-{length // 1024}k-"
                f"{'dims' if cluster else 'reducer'}"
            ),
            {
                **_MXFP4_BASE,
                "group_size": group,
                "query_dtype": torch.bfloat16,
                "cluster": cluster,
                "dims": bool(cluster),
                "lengths": (length,),
            },
        )
        for group, length, cluster in (
            (16, 4096, 16),
            (16, 8192, 16),
            (8, 4096, 16),
            (16, 16384, 0),
        )
    ],
    *[
        (
            f"mxfp4-{pattern}-128k{'-plan-free' if free else ''}",
            {
                **_MXFP4_BASE,
                "query_dtype": _E4M3,
                "pattern": pattern,
                "max_partitions": 8,
                "plan_free": free,
                "lengths": (131072,),
            },
        )
        for pattern, free in (
            ("peaked", False),
            ("peaked", True),
            ("peaked-extreme", False),
        )
    ],
    (
        "mxfp4-one-task-per-row",
        {
            **_MXFP4_BASE,
            "query_dtype": _E4M3,
            "max_partitions": 1,
            "lengths": (2048, 1, 129, 777, 1000, 17, 2048, 300) * 8,
        },
    ),
    *[
        (
            f"mxfp4-{'plan-free-' if free else ''}graph",
            {
                **_MXFP4_BASE,
                "query_dtype": torch.bfloat16,
                "max_partitions": 7,
                "plan_free": free,
                "capture": True,
                "lengths": (2048, 700, 2048, 33),
            },
        )
        for free in (False, True)
    ],
    *[
        (
            tag,
            {
                **_MXFP4_BASE,
                "group_size": 1,
                "query_dtype": torch.bfloat16,
                "pattern": "pool",
                "plan_free": True,
                "pool": partial(_mxfp4_pool_inputs, *spec),
                "exact": len(spec) > 5,
            },
        )
        for tag, spec in _MXFP4_POOL_SPECS
    ],
    # A two-partition plan over 1024 tokens with max_context_length 128: the reducer
    # must merge both partials, whatever the bound.
    (
        "mxfp4-short-bound-np2",
        {
            **_MXFP4_BASE,
            "query_dtype": _E4M3,
            "max_partitions": 2,
            "max_context": 128,
            "lengths": (1024,),
        },
    ),
    # One task per row three ways: plan-free, a one-partition plan, a strided output (the
    # reducer); the same bytes as uint8 views; a context-0 row is zero-filled.
    (
        "mxfp4-one-task-variants",
        {
            **_MXFP4_BASE,
            "query_dtype": _E4M3,
            "max_partitions": 1,
            "plan_free": True,
            "variants": True,
            "lengths": (300, 0, 2048, 5),
        },
    ),
    # max_context_length (128 tokens) far below the context (40000): the page ids past
    # the staged window come from the block table. One task owns all 313 pages:
    # through the reducer (a one-partition plan with a strided output), directly (the
    # same plan, contiguous output) or plan-free.
    *[
        (
            f"mxfp4-short-bound-{mode}",
            {
                **_MXFP4_BASE,
                "query_dtype": _E4M3,
                "max_partitions": 1,
                "max_context": 128,
                "pattern": "pool",
                "pool": _short_bound_pool,
                "plan_free": mode == "plan-free",
                "strided_output": mode == "reducer",
                "ref_mean_min": 0.1,
            },
        )
        for mode in ("reducer", "direct", "plan-free")
    ],
]
# gfx1250 MXFP4 also takes MTP (a CTA keeps query positions / query_splits x heads
# rows, at most 64), sliding windows and explicit query splits. Lengths below the
# query length leave early positions without tokens; 0 is an empty sequence.
_MXFP4_GFX1250_CASES = [
    *[
        (
            f"mxfp4-mtp{query_length}-g{group}",
            {
                **_MXFP4_BASE,
                "query_dtype": torch.bfloat16,
                "query_length": query_length,
                "group_size": group,
                "lengths": (0, 1, query_length, 255, 256, 257, 1027),
            },
        )
        # MTP5 x G8 / G12: one split of 40 / 60 rows, the last M-tile part-filled.
        for query_length, group in (
            (2, 16),
            (3, 16),
            (4, 16),
            (4, 8),
            (3, 4),
            (4, 1),
            (5, 8),
            (5, 12),
        )
    ],
    *[
        (
            f"mxfp4-mtp4-e4m3-np{partitions}",
            {
                **_MXFP4_BASE,
                "query_dtype": _E4M3,
                "query_length": 4,
                "max_partitions": partitions,
                "lengths": (4, 300, 2049, 5000),
            },
        )
        for partitions in (1, 3, 8)
    ],
    *[
        (
            f"mxfp4-window{window}-mtp{query_length}{'-plan-free' if free else ''}",
            {
                **_MXFP4_BASE,
                "query_dtype": torch.bfloat16,
                "query_length": query_length,
                "window": window,
                "plan_free": free,
                "max_partitions": None if free else 7,
                "lengths": (0, 1, 255, 256, 257, 1027, 4097),
            },
        )
        for window, query_length, free in (
            (1, 1, False),
            (64, 1, True),
            (257, 1, False),
            (257, 4, False),
            (100, 4, True),
            (1000, 2, False),
        )
    ],
    *[
        (
            f"mxfp4-mtp4-qs{splits}",
            {
                **_MXFP4_BASE,
                "query_dtype": torch.bfloat16,
                "query_length": 4,
                "query_splits": splits,
                "window": 300,
                "max_partitions": 3,
                "lengths": (4, 257, 1027, 4097),
            },
        )
        for splits in (1, 2, 4)
    ],
    # Enough tiles that a CTA runs two plan slots (fuse_tasks), and more
    # sequences than resident clusters: adjacent tiles of a sequence fuse,
    # pairs across sequences (and empty ones) run apart. Over 40 rows the
    # tasks run whole on wave pairs instead; G8 x MTP5 (40 rows) fuses.
    *[
        (
            (
                f"mxfp4-mtp{qlen}-g{group}-{'pairs' if pairs else 'fused'}"
                f"{'-window' if window else ''}"
            ),
            {
                **_MXFP4_BASE,
                "group_size": group,
                "query_dtype": torch.bfloat16,
                "query_length": qlen,
                "window": window,
                "fused": not pairs,
                "pairs": pairs,
                "lengths": (0, 1, 4, 255, 256, 257, 1027, 513) * 32,
            },
        )
        for qlen, group, pairs, windows in (
            (4, 16, True, (0, 300)),
            (5, 8, False, (0, 300)),
            # Partly filled M-tiles on wave pairs: 48 rows leave the last
            # pair's second M-tile empty, 60 rows fill it partly.
            (3, 16, True, (0,)),
            (5, 12, True, (0,)),
        )
        for window in windows
    ],
    # A table-capacity length bound (as ATOM passes) compiles the fusing
    # kernel, but the plan's 56 live tasks fit one round, so each CTA runs one
    # slot.
    (
        "mxfp4-mtp5-g8-fused-loose-bound",
        {
            **_MXFP4_BASE,
            "group_size": 8,
            "query_dtype": torch.bfloat16,
            "query_length": 5,
            "fused": True,
            "pairs": False,
            "lengths": (0, 1, 4, 255, 256, 257, 1027, 513) * 4,
            "table_width": 1024,
            "max_context": 1024 * 128,
        },
    ),
    # Long contexts behind a window: the window bounds the tiles, so the call
    # neither fuses nor launches the reducer.
    (
        "mxfp4-mtp4-window4096-long",
        {
            **_MXFP4_BASE,
            "query_dtype": torch.bfloat16,
            "query_length": 4,
            "window": 4096,
            "fused": False,
            "cluster": 16,
            "lengths": (32768, 30001, 4100),
        },
    ),
    # Split-row MTP whose clusters give each CTA 8 tiles runs whole: one
    # 4-M-tile CTA a sequence and KV head, 4-CTA clusters of 8k contexts.
    (
        "mxfp4-mtp4-whole-cluster",
        {
            **_MXFP4_BASE,
            "query_dtype": torch.bfloat16,
            "query_length": 4,
            "kv_heads": 4,
            "cluster": 4,
            "splits": 1,
            "lengths": (8192, 8000, 7937, 8192) * 4,
        },
    ),
    # More than 64 rows never runs whole: G16 x MTP8 keeps four 32-row splits
    # where MTP4 would take one CTA (it raised "at most 64 query rows").
    (
        "mxfp4-mtp8-whole-capped",
        {
            **_MXFP4_BASE,
            "query_dtype": torch.bfloat16,
            "query_length": 8,
            "kv_heads": 4,
            "splits": 4,
            "lengths": (8192, 8000, 7937, 8192) * 4,
        },
    ),
    # G16 x MTP6 (two 48-row splits) fuses its tasks; wave pairs take at most
    # 64 rows (it raised "wave_pairs requires one split of 33-64 rows").
    (
        "mxfp4-mtp6-g16-fused",
        {
            **_MXFP4_BASE,
            "query_dtype": torch.bfloat16,
            "query_length": 6,
            "fused": True,
            "pairs": False,
            "lengths": (0, 1, 4, 255, 256, 257, 1027, 513) * 32,
        },
    ),
    # MTP clusters that shrink below the plan's tasks a sequence (a window,
    # so no cluster runs) keep wave partials inside the scratch: 16 tasks a
    # sequence in 8-CTA clusters wrote past it, or over the next KV head.
    *[
        (
            f"mxfp4-mtp8-window4096-cluster-kv{kv_heads}",
            {
                **_MXFP4_BASE,
                "query_dtype": torch.bfloat16,
                "query_length": 8,
                "kv_heads": kv_heads,
                "window": 4096,
                "lengths": (4096,) * 10,
            },
        )
        for kv_heads in (1, 2)
    ],
    # Cluster runs split a length bound below the context (16 one-tile runs
    # of 4096 tokens): the cluster's last CTA also runs the tiles past the
    # runs. Only tokens past 4096 carry V, so a dropped tail outputs 0.
    *[
        (
            f"mxfp4-{mode}-runs-short-bound",
            {
                **_MXFP4_BASE,
                "query_dtype": torch.bfloat16,
                "query_length": query_length,
                "max_context": 4096,
                "pattern": "pool",
                "pool": partial(_tail_pool, (8192, 6000, 4500), query_length, 32),
                "cluster": 16,
                "dims": query_length == 1,
                "ref_mean_min": 0.1,
            },
        )
        for mode, query_length in (("decode", 1), ("mtp4", 4))
    ],
    # Tokens of a masked tile before every row's window start are past the
    # context for V: their 2**20 scales must not raise S_b, which would flush
    # the visible V'' to 0. Wave dims (decode), the split CTAs (B1 MTP4) and
    # wave pairs (256 MTP4 sequences) each mask their own V.
    *[
        (
            f"mxfp4-window-head-scales-{name}",
            {
                **_MXFP4_BASE,
                "query_dtype": torch.bfloat16,
                "query_length": query_length,
                "window": window,
                "pattern": "pool",
                "pool": partial(_window_head_pool, lengths, query_length, window),
                **pins,
            },
        )
        for name, query_length, window, lengths, pins in (
            ("decode-dims", 1, 4096, (8292,) * 3, {"dims": True}),
            ("mtp4", 4, 300, (1027,), {}),
            ("mtp4-pairs", 4, 300, (1027,) * 256, {"pairs": True}),
        )
    ],
    # Decode clusters of more than 4 tiles a CTA keep per-wave partials rather
    # than wave dims (an 8-partition plan over 16k: 8 tiles a CTA).
    (
        "mxfp4-decode-np8-long-cta",
        {
            **_MXFP4_BASE,
            "query_dtype": torch.bfloat16,
            "max_partitions": 8,
            "cluster": 8,
            "dims": False,
            "lengths": (16384, 16000),
        },
    ),
    (
        "mxfp4-mtp4-graph",
        {
            **_MXFP4_BASE,
            "query_dtype": torch.bfloat16,
            "query_length": 4,
            "max_partitions": 7,
            "capture": True,
            "lengths": (2048, 700, 2048, 33),
        },
    ),
    (
        "mxfp4-mtp2-window-kv2",
        {
            **_MXFP4_BASE,
            "query_dtype": _E4M3,
            "kv_heads": 2,
            "group_size": 8,
            "query_length": 2,
            "window": 300,
            "lengths": (2, 299, 300, 301, 1025),
        },
    ),
]
_INVALID_CASES = [
    ("fp16-query", NotImplementedError, "BF16 KV requires bfloat16 queries"),
    ("plain-v", ValueError, "BF16 KV requires the vectorized 5D value_cache layout"),
    (
        "scaled-kv",
        ValueError,
        "BF16 KV is unscaled; key_scale and value_scale must be None",
    ),
    ("vector16-k", ValueError, "key_cache shape must be"),
    ("vector16-v", ValueError, "transposed value_cache shape must be"),
    ("scale-only", ValueError, "must either both be provided or both be None"),
    ("fp8-only", ValueError, "must either both be provided or both be None"),
    ("store-without-fp8", ValueError, "store_output=False requires quantized_output"),
    ("negative-pad-rows", ValueError, "quantized_pad_rows must be a nonnegative int"),
    ("bool-pad-rows", ValueError, "quantized_pad_rows must be a nonnegative int"),
    (
        "pad-rows-without-fp8",
        ValueError,
        "quantized_pad_rows requires quantized_output",
    ),
    ("fp8-missing-pad-row", ValueError, "quantized_output shape must be"),
    ("bf16-quantized-output", TypeError, "quantized_output must use OCP FP8"),
    ("rows-output-scale", ValueError, "output_scale shape"),
    ("fp16-output-scale", TypeError, "output_scale must be float32"),
    # An E8M0 scale holds one byte per 32 elements of a row, not one per row.
    ("e8m0-row-output-scale", ValueError, r"output_scale shape .* must be \(\d+, 32\)"),
]
# FP8-output arguments pa_decode refuses before any kernel compiles.
_QUANT_ARG_ERRORS = {
    "store-without-fp8": {"store_output": False},
    "negative-pad-rows": {"quantized_pad_rows": -1},
    "bool-pad-rows": {"quantized_pad_rows": True},
    "pad-rows-without-fp8": {"quantized_pad_rows": 1},
}
# gfx1250 FP8-output operands (one pad row) with one wrong shape or dtype.
_QUANT_OPERAND_ERRORS = {
    "fp8-missing-pad-row": {"pad": 0},
    "bf16-quantized-output": {"fp8": torch.bfloat16},
    "rows-output-scale": {"scale_tail": ()},
    "fp16-output-scale": {"scale": torch.float16},
    "e8m0-row-output-scale": {"scale": dtypes.fp8_e8m0},
}
_MXFP4_INVALID_CASES = [
    ("fp16-output", TypeError, "bf16 output"),
    ("fp16-query", TypeError, "e4m3 or bf16 query"),
    ("page-64", ValueError, "uint8 .* view"),
    ("17-heads", NotImplementedError, "1..16 query heads"),
    ("sinks", NotImplementedError, "no sinks"),
    ("sliding-window", NotImplementedError, "no sliding window"),
    ("query-length-2", NotImplementedError, "query_length 1, got 2"),
    ("compute-type", NotImplementedError, "compute_type None, uint8 or fp4x2"),
    ("plan-free-strides", ValueError, "output needs the query's strides"),
    ("oversized-task", ValueError, "PAGE_ID_STAGE_LIMIT"),
    # Operands the kernel would read with the wrong layout or plan: each used to
    # produce wrong output (or an AttributeError) instead of an error.
    ("non-contiguous-table", ValueError, "block_tables must be contiguous"),
    ("context-on-cpu", ValueError, "context_lengths must be contiguous on the query"),
    ("context-length-mismatch", ValueError, r"query.shape\[0\] .* must match"),
    ("table-rows-mismatch", ValueError, r"query.shape\[0\] .* must match"),
    ("query-stride-2", ValueError, "contiguous head_dim axis"),
    ("output-stride-2", ValueError, "contiguous head_dim axis"),
    ("query-span", ValueError, "query must span at most"),
    ("output-span", ValueError, "output must span at most"),
    ("output-on-cpu", ValueError, "output must be on the query device"),
    ("scratch-on-cpu", ValueError, "exp_sums must be contiguous .* on cuda"),
    ("key-scale-none", TypeError, "key_scale must be a uint8 torch.Tensor"),
    ("scale-pages-mismatch", ValueError, "key_scale must be a uint8 .* view"),
    ("misaligned-key", ValueError, "key_cache base pointer must be 16 B aligned"),
    ("misaligned-scale", ValueError, "key_scale base pointer must be 4 B aligned"),
    # A windowed plan is refused with one partition (served without it) and more.
    ("windowed-plan-1", ValueError, "sliding_window must match work_plan"),
    ("windowed-plan-2", ValueError, "sliding_window must match work_plan"),
    # gfx1250 only: 5 positions x 16 heads exceed a CTA's 64 rows (5 has no split),
    # and a windowed plan must match the query length.
    ("rows-over-64", NotImplementedError, "at most 64 query rows"),
    ("windowed-plan-query-length", ValueError, "query_length must match work_plan"),
]
# MXFP4 refusals that hold on one architecture only.
_MXFP4_GFX950_ONLY_INVALID = ("sliding-window", "query-length-2", "oversized-task")
_MXFP4_GFX1250_ONLY_INVALID = ("rows-over-64", "windowed-plan-query-length")
# name -> (arch FlyDSL reports, kv_dtype, query_dtype) of a PaDecodeSchedule.select call.
_SELECT_INVALID = {
    "mxfp4-on-gfx942": ("gfx942", dtypes.fp4x2, torch.bfloat16),
    "fp8-query-fp8-kv": ("gfx950", torch.float8_e4m3fn, torch.float8_e4m3fn),
    "fp8-query-bf16-kv": ("gfx950", torch.bfloat16, torch.float8_e4m3fn),
    "fnuz-kv-on-gfx950": ("gfx950", torch.float8_e4m3fnuz, torch.bfloat16),
    "string-kv": ("gfx950", "fp8", torch.bfloat16),
    "unmapped-kv": ("gfx950", torch.complex64, torch.bfloat16),
}
_SELECT_INVALID_CASES = [
    ("mxfp4-on-gfx942", ValueError, "takes MXFP4 KV only on gfx950"),
    ("fp8-query-fp8-kv", ValueError, "An FP8 query needs MXFP4 KV"),
    ("fp8-query-bf16-kv", ValueError, "BF16 KV requires a BF16 query"),
    (
        "fnuz-kv-on-gfx950",
        ValueError,
        r"FP8 KV on gfx950 must be torch\.float8_e4m3fn, got torch\.float8_e4m3fnuz",
    ),
    ("string-kv", TypeError, "PA KV dtype must be a torch.dtype, got 'fp8'"),
    ("unmapped-kv", ValueError, r"Unsupported PA KV dtype torch\.complex64"),
]


_PA_DECODE_CASES = [
    *[
        pytest.param(
            dict(
                geometry,
                kv_dtype="fp8",
                query_dtype=dtype,
                scale_mode=scale_mode,
                trans_v=trans_v,
            ),
            id=f"fp8-{dtype}-{scale_mode}-{'transposed' if trans_v else 'plain'}-v-{name}",
        )
        for name, geometry in _FP8_CASES
        for dtype, scale_mode, trans_v in product(
            (torch.bfloat16, torch.float16),
            ("per-tensor", "per-token"),
            (False, True),
        )
    ],
    *[
        pytest.param(
            dict(
                geometry,
                kv_dtype="fp8",
                query_dtype=dtype,
                scale_mode=scale_mode,
                trans_v=trans_v,
            ),
            id=f"fp8-{dtype}-{scale_mode}-{'transposed' if trans_v else 'plain'}-v-{name}",
        )
        for name, geometry in _FP8_NONCAUSAL_CASES
        for dtype, scale_mode, trans_v in _FP8_NONCAUSAL_VARIANTS
    ],
    *[pytest.param(geometry, id=f"bf16-{name}") for name, geometry in _BF16_CASES],
    *[pytest.param(geometry, id=name) for name, geometry in _PIPE_CASES],
    *[pytest.param(geometry, id=name) for name, geometry in _MXFP4_CASES],
    *[pytest.param(geometry, id=name) for name, geometry in _MXFP4_GFX1250_CASES],
    *[
        pytest.param(
            {
                "invalid_input": invalid,
                "error": error,
                "match": match,
                "lengths": (1,),
            },
            id=f"invalid-bf16-{invalid}",
        )
        for invalid, error, match in _INVALID_CASES
    ],
    *[
        pytest.param(
            {
                "invalid_input": invalid,
                "invalid_kind": "mxfp4",
                "kv_dtype": "mxfp4",
                "error": error,
                "match": match,
            },
            id=f"invalid-mxfp4-{invalid}",
        )
        for invalid, error, match in _MXFP4_INVALID_CASES
    ],
    *[
        pytest.param(
            {
                "invalid_input": invalid,
                "invalid_kind": "select",
                "error": error,
                "match": match,
            },
            id=f"invalid-select-{invalid}",
        )
        for invalid, error, match in _SELECT_INVALID_CASES
    ],
]


# name: (rows, plan kwargs, input kwargs, output mode). M3.1 TP4 shapes (GQA 16,
# D128, top-16 pages); MTP rows are flattened to one row each. Sequences of more
# than 16 rows (query_length x GQA) split their query positions over CTAs.
_NVFP4_CASES = {
    "decode-c4": (4, {}, {}, "cluster8"),
    "decode-c64": (64, {}, {}, "cluster8"),
    "mtp8-c4": (32, {}, {}, "cluster8"),
    "mtp8-c64": (512, {}, {}, "merge"),
    "direct": (32, {"max_partitions": 1}, {}, "direct"),
    "direct-prefill": (1024, {"max_partitions": 1}, {"max_len": 1024}, "direct"),
    "cluster8-c64": (64, {"max_partitions": 8, "workgroup_budget": 512}, {}, "cluster8"),
    "cluster4-short": (64, {"max_partitions": 8, "workgroup_budget": 512}, {"max_len": 1024}, "cluster4"),
    "last-arriver-merge": (8, {"max_partitions": 8, "workgroup_budget": 1}, {}, "merge"),
    "shared-cluster2": (512, {"max_partitions": 2, "workgroup_budget": 1024}, {}, "cluster2x4"),
    "shared-cluster3": (512, {"max_partitions": 3, "workgroup_budget": 1536}, {}, "cluster3x4"),
    "shared-cluster8": (300, {"max_partitions": 8, "workgroup_budget": 4096}, {}, "cluster8x2"),
    "reducer": (600, {"max_partitions": 8, "workgroup_budget": 4800}, {}, "reduce"),
    "short-rows": (96, {}, {"max_len": 200}, "reduce"),
    "f16-query": (32, {"max_partitions": 1}, {"dtype": torch.float16}, "direct"),
    "fp4x2-view": (16, {}, {"view": dtypes.fp4x2}, "cluster8"),
    "gqa8-two-kv-heads": (32, {}, {"kv_heads": 2, "group": 8}, "cluster8"),
    "mtp2-gqa8": (16, {}, {"group": 8, "query_length": 2}, "cluster8"),
    "mtp2-two-kv-heads-reducer": (600, {"max_partitions": 8, "workgroup_budget": 4800}, {"kv_heads": 2, "group": 8, "query_length": 2}, "reduce"),
    "mtp2-split2": (16, {}, {"query_length": 2}, "cluster8"),
    "mtp2-split2-direct": (32, {"max_partitions": 1}, {"query_length": 2}, "direct"),
    "mtp4-split4-merge": (32, {"max_partitions": 8, "workgroup_budget": 1}, {"query_length": 4}, "merge"),
    "mtp4-gqa8-two-kv-heads-split2": (64, {}, {"kv_heads": 2, "group": 8, "query_length": 4}, "cluster8"),
    "mtp3-split3": (12, {}, {"query_length": 3}, "cluster8"),
    "mtp3-gqa8-split3-merge": (24, {"max_partitions": 8, "workgroup_budget": 1}, {"group": 8, "query_length": 3}, "merge"),
    "mtp8-split8-direct": (64, {"max_partitions": 1}, {"query_length": 8}, "direct"),
    "sinks": (32, {}, {"sinks": True}, "reduce"),
    "mtp2-split2-sinks": (32, {}, {"query_length": 2, "sinks": True}, "reduce"),
    "mtp5-gqa4-split5-sinks": (20, {}, {"group": 4, "query_length": 5, "sinks": True}, "reduce"),
    "window-direct": (32, {"max_partitions": 1}, {"window": 300}, "direct"),
    "window-mtp2-merge": (16, {"max_partitions": 8, "workgroup_budget": 1}, {"group": 8, "query_length": 2, "window": 300}, "merge"),
    "window-mtp2-split2": (16, {}, {"query_length": 2, "window": 300}, "cluster3"),
    "window-sinks": (32, {}, {"window": 77, "sinks": True}, "reduce"),
    "interleaved-scales": (32, {}, {"interleave": True}, "cluster8"),
}  # fmt: skip
