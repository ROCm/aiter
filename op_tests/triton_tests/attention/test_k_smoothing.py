# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton._triton_kernels.attention.k_smoothing import (
    _k_mean_kernel,
    _k_stats_kernel,
)

HEAD_DIM = 128


def _stats(k, valid, stride):
    """Launch _k_stats_kernel on BSHD `k` ([1, S, H, D]) as FusedGatherAttention does."""
    heads = k.shape[2]
    stats = torch.full(
        (heads * (HEAD_DIM + 1) + 1,), float("nan"), dtype=torch.float32, device="cuda"
    )
    _k_stats_kernel[(heads,)](
        k,
        stats,
        -(-valid // stride),
        stride * k.stride(1),
        k.stride(2),
        heads,
        BLOCK_R=32,
        HEAD_DIM=HEAD_DIM,
    )
    return stats


def _mean(stats, heads, min_common_sq):
    mean = torch.full(
        (heads, HEAD_DIM), float("nan"), dtype=torch.float32, device="cuda"
    )
    _k_mean_kernel[(heads,)](stats, mean, heads, min_common_sq, HEAD_DIM=HEAD_DIM)
    return mean


def _ref_stats(k, valid, stride):
    x = k[0, :valid:stride].float()
    sums = x.sum(0)
    squares = (x * x).sum((0, 2))
    count = torch.tensor([x.shape[0]], dtype=torch.float32, device="cuda")
    return torch.cat([sums.flatten(), squares, count])


@pytest.mark.parametrize(
    "sequence,valid,heads,stride",
    [(1, 1, 1, 1), (77, 77, 3, 1), (300, 290, 5, 7), (9472, 9419, 40, 37)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_k_stats_matches_reference(sequence, valid, heads, stride, dtype):
    """Sums and squared norms of every stride-th row of the first `valid` tokens, then
    the row count. 77 and 290 rows leave a partial tile; padded tokens are skipped.
    """
    torch.manual_seed(0)
    k = torch.randn((1, sequence, heads, HEAD_DIM), device="cuda").to(dtype)

    stats = _stats(k, valid, stride)

    torch.testing.assert_close(
        stats, _ref_stats(k, valid, stride), rtol=1e-4, atol=1e-3
    )


def test_k_stats_reads_token_major_strided_view():
    """K as the head-major buffer's token-major view, the layout the op passes."""
    torch.manual_seed(0)
    heads, sequence = 6, 500
    storage = torch.randn((heads, sequence, HEAD_DIM), device="cuda").bfloat16()
    k = storage.transpose(0, 1).unsqueeze(0)

    stats = _stats(k, sequence, 3)

    torch.testing.assert_close(stats, _ref_stats(k, sequence, 3), rtol=1e-4, atol=1e-3)


def test_k_mean_of_summed_rank_stats_is_group_mean():
    """Stats of two ranks' chunks summed, as the group all-reduce does, give the mean
    of the whole group's sampled rows."""
    torch.manual_seed(0)
    heads, sequence, stride = 4, 640, 5
    shift = torch.randn((1, 1, heads, HEAD_DIM), device="cuda") * 4
    k = (torch.randn((1, 2 * sequence, heads, HEAD_DIM), device="cuda") + shift).to(
        torch.bfloat16
    )

    summed = _stats(k[:, :sequence], sequence, stride) + _stats(
        k[:, sequence:], sequence, stride
    )
    mean = _mean(summed, heads, 0.0)

    expected = torch.cat([k[0, :sequence:stride], k[0, sequence::stride]]).float()
    torch.testing.assert_close(mean, expected.mean(0), rtol=1e-4, atol=1e-4)


def test_k_mean_zeroes_heads_without_a_common_component():
    """Heads whose mean is small against their RMS row norm get a zero mean."""
    torch.manual_seed(0)
    heads, sequence = 4, 1024
    k = torch.randn((1, sequence, heads, HEAD_DIM), device="cuda")
    k[:, :, ::2] += 3.0
    k = k.to(torch.bfloat16)
    min_common_sq = 0.25**2

    mean = _mean(_stats(k, sequence, 1), heads, min_common_sq)

    x = k[0].float()
    ref = x.mean(0)
    keep = (ref * ref).sum(-1) > min_common_sq * (x * x).sum(-1).mean(0)
    assert keep.tolist() == [True, False, True, False]
    torch.testing.assert_close(
        mean, torch.where(keep[:, None], ref, 0.0), rtol=1e-4, atol=1e-4
    )
