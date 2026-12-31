# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gfx1250 gather-reduce with one workgroup a token gives the bytes of the one with
256-lane workgroups, with dropped routes and with a folded addend."""

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import grouped_moe_gfx1250 as grouped
from aiter.ops.flydsl.kernels.moe_route_maps import DROPPED_ROUTE_ROW

TOPK = 11

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx1250",
    reason="gfx1250 only",
)


@pytest.mark.parametrize("dim", [2560, 3072])
@pytest.mark.parametrize("addend_scale", [None, 1.0, 0.5])
def test_gather_reduce_one_workgroup_a_token(monkeypatch, addend_scale, dim):
    tokens, rows = 1500, 4096
    g = torch.Generator(device="cuda").manual_seed(3)
    src = torch.randn(1, rows, dim, device="cuda", generator=g).to(torch.bfloat16)
    index = torch.randint(0, rows, (tokens, TOPK), device="cuda", generator=g).int()
    index[::7, 3] = DROPPED_ROUTE_ROW
    weight = torch.rand(tokens, TOPK, device="cuda", generator=g)
    kw = {}
    if addend_scale is not None:
        kw["addend"] = torch.randn(tokens, dim, device="cuda", generator=g).to(
            torch.bfloat16
        )
        kw["addend_scale"] = addend_scale
    blocks, compiled = [], grouped._get_compiled_gather_reduce

    def spy(*args):
        blocks.append(args[-1])
        return compiled(*args)

    monkeypatch.setattr(grouped, "_get_compiled_gather_reduce", spy)
    got = grouped.flydsl_moe_gather_reduce(src, index, weight, **kw).clone()
    assert blocks == [dim // 8]
    monkeypatch.setattr(grouped, "_choose_gather_reduce_block", lambda *a: 256)
    assert torch.equal(got, grouped.flydsl_moe_gather_reduce(src, index, weight, **kw))
    assert blocks == [dim // 8, 256]


def test_block_choice():
    choose = grouped._choose_gather_reduce_block
    assert choose(1024, 2560, 4) == 256  # up to 1024 tokens as before
    assert choose(1025, 2560, 4) == 320
    assert choose(1025, 3072, 4) == 384
    assert choose(4096, 1024, 4) == 256  # a row is narrower than the workgroup
    for dim in (3584, 4096, 5120, 6144, 7168, 16384):  # two workgroups idle less
        assert choose(4096, dim, 4) == 256
    assert choose(4096, 2600, 4) == 256  # no whole number of waves


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
