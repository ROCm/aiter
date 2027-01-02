# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import sys

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, run_perftest

HEADS, HEAD_DIM, ROPE, GROUPS, RANK = aiter.INVERSE_ROPE_GROUP_GEMV_SHAPE
WIDTH = HEADS * HEAD_DIM // GROUPS
MAX_POS = 8192


def make_case(seed, position, pos_dtype, table_stride=ROPE // 2):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(shape, generator=g, device="cuda")

    angles = torch.arange(MAX_POS, device="cuda")[:, None] * torch.exp(
        -torch.arange(ROPE // 2, device="cuda") / (ROPE // 2) * 9.2
    )
    tables = []
    for table in (angles.cos(), angles.sin()):
        wide = torch.zeros((MAX_POS, table_stride), dtype=dtypes.bf16, device="cuda")
        wide[:, : ROPE // 2] = table
        tables.append(wide[:, : ROPE // 2])
    return {
        "o": randn(1, HEADS, HEAD_DIM).to(dtypes.bf16),
        "positions": torch.tensor([position], dtype=pos_dtype, device="cuda"),
        "cos_cache": tables[0],
        "sin_cache": tables[1],
        "weight": (randn(GROUPS, RANK, WIDTH) * 0.02).to(dtypes.bf16),
    }


def rotate(case):
    """The separate in-place pass: GPT-J inverse RoPE of each head's last 64 dims
    in fp32, rounded to bf16. Products of bf16 values are exact in fp32, so this
    rounds once, as an FMA does."""
    pos = int(case["positions"][0])
    c, s = case["cos_cache"][pos].float(), case["sin_cache"][pos].float()
    x = case["o"].clone()
    tail = x[..., HEAD_DIM - ROPE :].float().unflatten(-1, (ROPE // 2, 2))
    e, o = tail[..., 0], tail[..., 1]
    rotated = torch.stack((e * c + o * s, o * c - e * s), -1).flatten(-2)
    x[..., HEAD_DIM - ROPE :] = rotated.to(dtypes.bf16)
    return x


def errors(out, expected):
    delta = out.double() - expected
    return (delta.norm() / expected.norm()).item(), delta.abs().max().item()


def check_case(seed=0, position=4321, pos_dtype=torch.int64):
    case = make_case(seed, position, pos_dtype)
    assert aiter.inverse_rope_group_gemv_supported(**case)
    original = case["o"].clone()
    out = aiter.inverse_rope_group_gemv(**case)
    rotated = rotate(case)
    unit = {
        "o": rotated,
        "positions": torch.zeros_like(case["positions"]),
        "cos_cache": torch.ones((1, ROPE // 2), dtype=dtypes.bf16, device="cuda"),
        "sin_cache": torch.zeros((1, ROPE // 2), dtype=dtypes.bf16, device="cuda"),
        "weight": case["weight"],
    }
    unrotated = aiter.inverse_rope_group_gemv(**unit)
    x = rotated.view(GROUPS, 1, WIDTH)
    expected = torch.einsum(
        "gmk,grk->mgr", x.double(), case["weight"].double()
    ).contiguous()
    bmm = torch.bmm(x, case["weight"].transpose(1, 2)).view(1, GROUPS, RANK)
    rel_l2, max_abs = errors(out, expected)
    bmm_rel_l2, bmm_max_abs = errors(bmm, expected)
    return {
        "o_unchanged": torch.equal(
            case["o"].view(torch.int16), original.view(torch.int16)
        ),
        "rotation_bits": torch.equal(
            out.view(torch.int16), unrotated.view(torch.int16)
        ),
        "rel_l2": rel_l2,
        "bmm_rel_l2": bmm_rel_l2,
        "max_abs": max_abs,
        "bmm_max_abs": bmm_max_abs,
    }


@benchmark()
def bench_case(seed=0, position=4321, pos_dtype=torch.int64):
    """A row of the --bench table: the checks, and the time of the op and of
    torch.bmm alone."""
    row = check_case(seed, position, pos_dtype)
    case = make_case(seed, position, pos_dtype)
    x = rotate(case).view(GROUPS, 1, WIDTH)
    _, us = run_perftest(aiter.inverse_rope_group_gemv, **case)
    _, us_bmm = run_perftest(torch.bmm, x, case["weight"].transpose(1, 2))
    return {**row, "us_fused": us, "us_bmm_only": us_bmm}


# The op's own gate: the live GPU, not the build-time GPU_ARCHS.
requires_gfx942 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx942",
    reason="inverse_rope_group_gemv runs on gfx942",
)


@requires_gfx942
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("position", [0, 1, 4321, MAX_POS - 1])
@pytest.mark.parametrize("seed", [0, 1])
def test_matches_rotation_then_projection(seed, position, pos_dtype):
    row = check_case(seed, position, pos_dtype)
    assert row["o_unchanged"] and row["rotation_bits"], row
    assert row["rel_l2"] < 4e-3 and row["max_abs"] <= 2 * row["bmm_max_abs"], row


@requires_gfx942
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
def test_strided_tables_and_positions_outside_them(pos_dtype):
    case = make_case(2, 77, pos_dtype)
    strided = make_case(2, 77, pos_dtype, table_stride=38)
    assert strided["cos_cache"].stride(0) == 38
    out = aiter.inverse_rope_group_gemv(**case)
    assert torch.equal(
        out.view(torch.int16),
        aiter.inverse_rope_group_gemv(**strided).view(torch.int16),
    )
    outside = [-1, MAX_POS] + ([2**40] if pos_dtype == torch.int64 else [2**30])
    for position in outside:
        case["positions"].fill_(position)
        assert not aiter.inverse_rope_group_gemv(**case).count_nonzero(), position


@requires_gfx942
def test_graph_replay_reads_the_position():
    case = make_case(3, 0, torch.int64)
    eager = {}
    for position in (5, MAX_POS - 1, MAX_POS):
        case["positions"].fill_(position)
        eager[position] = aiter.inverse_rope_group_gemv(**case)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = aiter.inverse_rope_group_gemv(**case)
    for position, expected in eager.items():
        case["positions"].fill_(position)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), position


@requires_gfx942
def test_refuses_what_it_cannot_run():
    case = make_case(0, 1, torch.int32)
    supported = aiter.inverse_rope_group_gemv_supported
    odd_rows = torch.zeros((MAX_POS, 33), dtype=dtypes.bf16, device="cuda")[:, :32]
    shifted = torch.zeros(HEADS * HEAD_DIM + 1, dtype=dtypes.bf16, device="cuda")
    for key, value in (
        ("o", case["o"][:, : HEADS // 2]),
        ("o", case["o"].float()),
        ("o", shifted[1:].view(1, HEADS, HEAD_DIM)),
        ("weight", case["weight"][:, : RANK // 2]),
        ("weight", case["weight"].transpose(1, 2).contiguous().transpose(1, 2)),
        ("cos_cache", case["cos_cache"].float()),
        ("cos_cache", odd_rows),
        ("positions", case["positions"].float()),
        ("positions", case["positions"].repeat(2)),
    ):
        assert not supported(**{**case, key: value}), (key, value.shape, value.dtype)
    with pytest.raises(ValueError):
        aiter.inverse_rope_group_gemv(
            **{**case, "positions": case["positions"].float()}
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DeepSeek-V4.1 inverse RoPE + grouped BF16 wo_a in one launch (gfx942)"
    )
    parser.add_argument(
        "--bench",
        action="store_true",
        help="print the timing table instead of running the tests",
    )
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    if not args.bench:
        # CI runs this file as a script.
        sys.exit(pytest.main([__file__, "-q"]))
    rows = [
        bench_case(seed, position, pos_dtype)
        for seed in range(args.seeds)
        for position in (0, 4321)
        for pos_dtype in (torch.int32, torch.int64)
    ]
    print(pd.DataFrame(rows).to_markdown(index=False))
