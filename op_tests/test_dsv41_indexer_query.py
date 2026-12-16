# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import sys

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes, get_gfx
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, run_perftest

HEADS, HEAD_DIM, Q_LORA, ROPE = aiter.DSV41_INDEXER_QUERY_SHAPE
MAX_POS = 8192


def make_case(seed, position, pos_dtype):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(shape, generator=g, device="cuda")

    wq, w_scale = aiter.pertoken_quant(
        randn(HEADS * HEAD_DIM, Q_LORA) * 0.02, quant_dtype=dtypes.fp8
    )
    qr, qr_scale = aiter.pertoken_quant(randn(1, Q_LORA), quant_dtype=dtypes.fp8)
    angles = torch.arange(MAX_POS, device="cuda")[:, None] * torch.exp(
        -torch.arange(ROPE // 2, device="cuda") / (ROPE // 2) * 9.2
    )
    return {
        "qr": qr,
        "qr_scale": qr_scale.view(1),
        "weight": shuffle_weight(wq, layout=(16, 16)),
        "w_scale": w_scale.view(-1),
        "head_weights": randn(HEADS).to(dtypes.bf16),
        "weights_scale": HEAD_DIM**-0.5 * HEADS**-0.5,
        "cos": angles.cos().to(dtypes.bf16),
        "sin": angles.sin().to(dtypes.bf16),
        "positions": torch.tensor([position], dtype=pos_dtype, device="cuda"),
    }


def four_launches(case):
    """gemm_a8w8_bpreshuffle, the RoPE, dynamic_per_token_scaled_quant and the
    scale fold, as separate steps."""
    y = aiter.gemm_a8w8_bpreshuffle(
        case["qr"],
        case["weight"],
        case["qr_scale"].view(1, 1),
        case["w_scale"].view(-1, 1),
        dtype=dtypes.bf16,
    ).view(HEADS, HEAD_DIM)
    pos = int(case["positions"][0])
    c, s = case["cos"][pos].float(), case["sin"][pos].float()
    tail = y[:, HEAD_DIM - ROPE :].float().view(HEADS, ROPE // 2, 2)
    e, o = tail[..., 0], tail[..., 1]
    rotated = torch.stack((e * c - o * s, o * c + e * s), -1).to(dtypes.bf16)
    y = torch.cat((y[:, : HEAD_DIM - ROPE], rotated.view(HEADS, ROPE)), -1)
    q = torch.empty((HEADS, HEAD_DIM), dtype=dtypes.fp8, device="cuda")
    q_scale = torch.empty((HEADS, 1), dtype=dtypes.fp32, device="cuda")
    aiter.dynamic_per_token_scaled_quant(q, y.contiguous(), q_scale)
    scaled = (case["head_weights"].float() * q_scale.view(-1)) * case["weights_scale"]
    return q.view(1, HEADS, HEAD_DIM), q_scale, scaled.view(1, HEADS)


@benchmark()
def run_case(seed=0, position=4321, pos_dtype=torch.int64):
    case = make_case(seed, position, pos_dtype)
    assert aiter.dsv41_indexer_query_supported(
        case["qr"], case["weight"], case["cos"], case["positions"]
    )
    q, q_scale, scaled = aiter.dsv41_indexer_query(**case)
    q_ref, q_scale_ref, scaled_ref = four_launches(case)
    _, us = run_perftest(aiter.dsv41_indexer_query, **case)
    return {
        "q_bits": torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8)),
        "q_scale_bits": torch.equal(q_scale, q_scale_ref),
        "scaled_bits": torch.equal(scaled, scaled_ref),
        "us_fused": us,
    }


requires_gfx942 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx() != "gfx942",
    reason="dsv41_indexer_query runs on gfx942",
)


@requires_gfx942
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("position", [0, 1, 4321, MAX_POS - 1])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_one_launch_matches_the_four(seed, position, pos_dtype):
    row = run_case(seed, position, pos_dtype)
    assert row["q_bits"] and row["q_scale_bits"] and row["scaled_bits"], row


@requires_gfx942
def test_refuses_what_it_cannot_run():
    case = make_case(0, 1, torch.int32)
    supported = aiter.dsv41_indexer_query_supported
    assert not supported(
        case["qr"], case["weight"][: 31 * HEAD_DIM], case["cos"], case["positions"]
    )
    assert not supported(
        case["qr"], case["weight"], case["cos"].float(), case["positions"]
    )
    assert not supported(
        case["qr"], case["weight"], case["cos"], case["positions"].float()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DeepSeek-V4.1 decode indexer query in one launch vs four (gfx942)"
    )
    parser.add_argument("--seeds", type=int, default=8)
    args = parser.parse_args()
    if not torch.cuda.is_available() or get_gfx() != "gfx942":
        print("[skip] dsv41_indexer_query runs on gfx942 only")
        sys.exit(0)
    rows = [
        run_case(seed, position, pos_dtype)
        for seed in range(args.seeds)
        for position in (0, 4321)
        for pos_dtype in (torch.int32, torch.int64)
    ]
    print(pd.DataFrame(rows).to_markdown(index=False))
