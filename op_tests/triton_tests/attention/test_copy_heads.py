# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.attention.utils import copy_heads


@pytest.mark.parametrize(
    "heads,sequence,head_dim", [(1, 1, 64), (3, 77, 128), (40, 9419, 128)]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn, torch.float32])
def test_copy_heads_token_major_into_head_major_slot(heads, sequence, head_dim, dtype):
    """A token-major source goes into one sequence slot of a larger head-major buffer. The
    copy must be exact and must not write outside the slot. 77 rows leave a partial tile.
    """
    torch.manual_seed(0)
    src = (
        torch.randn((sequence, heads, head_dim), device="cuda")
        .to(dtype)
        .transpose(0, 1)
    )
    storage = torch.full(
        (heads, 3 * sequence, head_dim), float("nan"), device="cuda"
    ).to(dtype)
    dst = storage[:, sequence : 2 * sequence]

    copy_heads(dst, src)

    assert torch.equal(dst.view(torch.uint8), src.contiguous().view(torch.uint8))
    outside = torch.cat([storage[:, :sequence], storage[:, 2 * sequence :]], dim=1)
    assert outside.float().isnan().all()


def test_copy_heads_head_major_into_token_major():
    torch.manual_seed(0)
    heads, sequence, head_dim = 5, 300, 128
    src = torch.randn((heads, sequence, head_dim), dtype=torch.bfloat16, device="cuda")
    out = torch.full(
        (sequence, heads, head_dim), float("nan"), dtype=torch.bfloat16, device="cuda"
    )

    copy_heads(out.transpose(0, 1), src)

    assert torch.equal(out, src.transpose(0, 1))


def _bad_call(case):
    src = torch.zeros((2, 16, 128), dtype=torch.bfloat16, device="cuda")
    dst = torch.empty_like(src)
    if case == "same":
        dst = dst[:, :8]
    elif case == "is torch":
        dst = dst.float()
    elif case == "contiguous last dimension":
        src = src.transpose(1, 2).contiguous().transpose(1, 2)
    elif case == "power of two":
        src, dst = src[..., :96], dst[..., :96]
    return dst, src


@pytest.mark.parametrize(
    "case", ["same", "is torch", "contiguous last dimension", "power of two"]
)
def test_copy_heads_rejects_malformed_arguments(case):
    with pytest.raises(ValueError, match=case):
        copy_heads(*_bad_call(case))
