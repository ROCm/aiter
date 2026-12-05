# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""``aiter.fused_moe.moe_route_quant``: the public entry of the decode-shape (8-128 row) MoE router chain against
``route_quant_small`` on its default config, and the inputs it declines.
"""

import pytest
import torch

from aiter.fused_moe import moe_route_quant
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_chain import route_quant_small
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_gemm import router_line_layout


def _gfx950():
    if not torch.cuda.is_available():
        return False
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx950"


pytestmark = pytest.mark.skipif(not _gfx950(), reason="needs a gfx950 GPU")
H, E, SCALE = 6144, 128, 2.0


def _operands(n, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed + n)
    w = (torch.randn(E, H, device="cuda", generator=g) * 0.05).float().contiguous()
    bias = (torch.randn(E, device="cuda", generator=g) * 0.1).float()
    x = torch.randn(n, H, device="cuda", generator=g).bfloat16()
    return x, w, bias


@pytest.mark.parametrize("n", [8, 64, 128])
def test_entry_matches_the_chain(n):
    """Same quantized activations bit for bit (they do not depend on the router config), same routes, and the
    same weights up to the router GEMM's summation order."""
    x, w, bias = _operands(n)
    got = moe_route_quant(x, w, bias, SCALE)
    want = route_quant_small(x, w, router_line_layout(w), bias, SCALE)
    assert got is not None and want is not None
    (q4, s4), (q8, s8), wt, ids = got
    (rq4, rs4), (rq8, rs8), rwt, rids = want
    for a, b in ((q4, rq4), (s4, rs4), (q8, rq8), (s8, rs8)):
        assert torch.equal(a, b)
    order, rorder = ids.sort(dim=1), rids.sort(dim=1)
    assert torch.equal(order.values, rorder.values)
    torch.testing.assert_close(
        wt.gather(1, order.indices), rwt.gather(1, rorder.indices), rtol=1e-3, atol=1e-5
    )


@pytest.mark.parametrize("n", [1, 7, 129])
def test_rows_outside_the_window_are_declined(n):
    x, w, bias = _operands(n)
    assert moe_route_quant(x, w, bias, SCALE) is None


def test_other_gates_are_declined():
    x, w, bias = _operands(16)
    assert moe_route_quant(x, w.bfloat16(), bias, SCALE) is None
    assert moe_route_quant(x, w[:, : H // 2].contiguous(), bias, SCALE) is None
    assert moe_route_quant(x, None, bias, SCALE) is None
    assert moe_route_quant(x, w, None, SCALE) is None
    # the raw gate is not its line layout: it is not read as one (the generic tile runs, or the call declines)
    got = moe_route_quant(x, w, bias, SCALE, router_weight_lines=w)
    want = moe_route_quant(x, w, bias, SCALE)
    assert got is None or torch.equal(
        got[3].sort(dim=1).values, want[3].sort(dim=1).values
    )


@pytest.mark.parametrize("n", [8, 128])
def test_pad_rows_follow_num_valid_rows(n):
    """The entry hands ``num_valid_rows`` to the launches: stale pad rows (a NaN included) give the zeroed-rows
    result bit for bit; a count the launches cannot read declines."""
    x, w, bias = _operands(n)
    valid = n - 3
    nv = torch.tensor([valid], dtype=torch.int32, device="cuda")
    clean = x.clone()
    clean[valid:] = 0
    dirty = x.clone()
    dirty[valid:] = dirty[valid:] * 50 + 7
    dirty[valid, 7] = float("nan")
    got = moe_route_quant(dirty, w, bias, SCALE, num_valid_rows=nv)
    want = moe_route_quant(clean, w, bias, SCALE)
    assert got is not None and want is not None
    for a, b in zip(
        (*got[0], *got[1], got[2], got[3]), (*want[0], *want[1], want[2], want[3])
    ):
        assert torch.equal(a, b)
    assert moe_route_quant(dirty, w, bias, SCALE, num_valid_rows=nv.cpu()) is None
