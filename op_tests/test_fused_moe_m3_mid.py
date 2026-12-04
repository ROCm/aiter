# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MiniMax-M3.1 TP4 MoE at 449-512 rows (the step of 64 requests with DSpark k=7) through the public
``fused_moe(shared_folded=True)`` interface (the ``flydsl_m3mid`` whole-graph row of ``tuned_shared_fmoe.csv``)
and the router entry ``moe_route_quant``.

* ``test_matches_logical_reference``: weights and scales go through the production shuffle helpers, the output is
  compared with the fp32 torch model of the logical tensors that ``test_fused_moe_m3_decode`` uses (an independent
  check of the in-place GGUU W13 read and the scale re-layouts); the bf16 entry equals the prequantized one.
* ``test_route_quant``: the router entry's ids / weights against a torch router and its input codes against the
  standalone quant (the shared scales in the tiled layout).
* ``python op_tests/test_fused_moe_m3_mid.py``: CUDA-graph timing of the public path (router entry + fused_moe).
"""

import statistics

import pytest
import torch

pytest.importorskip("flydsl")
from aiter.jit.utils.chip_info import get_gfx_runtime

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="needs a gfx950 GPU",
)

from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import fused_moe, moe_route_quant
from aiter.ops.flydsl import fused_moe_m3_decode as m3
from aiter.ops.flydsl import fused_moe_m3_mid as mid
from op_tests import test_fused_moe_m3_decode as D
from op_tests import test_mega_moe_tp_decode_expert_gemms as R

E, H, I = mid.E, mid.H, mid.I
dev = D.dev


def _quant(x):
    """MXFP4 / MXFP8 codes of bf16 rows (the standalone quant, 256 rows per launch), the FP8 scales row-major."""
    from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_topk_quant import (
        quant_mxfp4_mxfp8,
    )

    parts = [quant_mxfp4_mxfp8(c.contiguous()) for c in x.split(256)]
    return tuple(
        torch.cat([p[i][j] for p in parts]) for i in range(2) for j in range(2)
    )


def _fmoe(L, wt, ids, x, **kw):
    return fused_moe(
        x,
        L["w1"],
        L["w2"],
        wt,
        ids,
        activation=ActivationType.Swiglu,
        quant_type=QuantType.per_1x32,
        w1_scale=L["w1_scale"],
        w2_scale=L["w2_scale"],
        shared_folded=True,
        shared_w1=L["shared_w1"],
        shared_w2=L["shared_w2"],
        shared_w1_scale=L["shared_w1_scale"],
        shared_w2_scale=L["shared_w2_scale"],
        **kw,
    )


def _layer(seed):
    lg = D._logical_layer(seed)
    L = D._production_layer(lg)
    for k in ("w1", "w2", "shared_w1", "shared_w2"):
        L[k].is_shuffled = True
    return lg, L


@pytest.mark.parametrize("n", [449, 512])
def test_matches_logical_reference(n):
    m3.clear_derived_weight_cache()
    lg, L = _layer(11 + n)
    g = torch.Generator(device=dev).manual_seed(77 + n)
    x = (torch.randn(n, H, generator=g, device=dev) * 0.1).bfloat16()
    xq, xs, q8, s8 = _quant(x)
    x4 = R._fp4_to_f32(xq) * R._e8m0(xs).repeat_interleave(32, dim=-1)
    x8 = q8.view(torch.float8_e4m3fn).float() * R._e8m0(s8).repeat_interleave(
        32, dim=-1
    )
    ids = torch.stack(
        [torch.randperm(E, generator=g, device=dev)[:4] for _ in range(n)]
    ).to(torch.int32)
    wt = torch.rand((n, 4), generator=g, device=dev)
    ref = D._logical_reference(lg, x4, x8, ids, wt)
    got = _fmoe(
        L,
        wt,
        ids,
        xq.view(dtypes.fp4x2),
        a1_scale=xs,
        shared_a1=(q8, mid._tile_scales(s8)),
    ).float()
    err, err_row = R._rel(got, ref), R._rel_rows(got, ref)
    print(f"n={n}: rel err {err:.4f}, worst row {err_row:.4f}")
    assert err < R.TOL and err_row < R.TOL_ROW, (err, err_row)
    # bf16 rows: the same quant runs inside the implementation
    assert torch.equal(_fmoe(L, wt, ids, x).float(), got)


@pytest.mark.parametrize("n", [449, 512])
def test_route_quant(n):
    gate, bias = D.make_router()
    x = D.make_x(n)
    (q4, s4), (q8, s8), wt, ids = moe_route_quant(x, gate, bias, D.SCALE)
    xq, xs, rq8, rs8 = _quant(x)
    assert torch.equal(q4, xq) and torch.equal(s4, xs) and torch.equal(q8, rq8)
    assert torch.equal(s8, mid._tile_scales(rs8))
    score = torch.sigmoid(x.float() @ gate.T)
    ref_ids = (score + bias).topk(4, dim=-1).indices
    assert torch.equal(ids.long().sort(-1).values, ref_ids.sort(-1).values)
    ref_w = score.gather(1, ids.long())
    ref_w = ref_w / ref_w.sum(-1, keepdim=True) * D.SCALE
    torch.testing.assert_close(wt, ref_w, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("n", [448, 513, 600])
def test_rows_outside_the_window_fail_closed(n):
    """The router entry returns None outside 8-128 / 449-512 rows, and fused_moe(shared_folded=True) has no row
    for 513-1024 (padded M 1024)."""
    gate, bias = D.make_router()
    assert moe_route_quant(D.make_x(n), gate, bias) is None
    if n > 512:
        _, L = _layer(3)
        ids = torch.zeros((n, 4), dtype=torch.int32, device=dev)
        ids[:, 1:] = torch.arange(1, 4, device=dev, dtype=torch.int32)
        wt = torch.full((n, 4), 0.25, device=dev)
        with pytest.raises(NotImplementedError):
            _fmoe(L, wt, ids, D.make_x(n))


def test_prequantized_scales_must_be_tiled():
    _, L = _layer(5)
    n = 512
    x = D.make_x(n)
    xq, xs, q8, s8 = _quant(x)
    ids = torch.zeros((n, 4), dtype=torch.int32, device=dev)
    ids[:, 1:] = torch.arange(1, 4, device=dev, dtype=torch.int32)
    wt = torch.full((n, 4), 0.25, device=dev)
    with pytest.raises(NotImplementedError, match="tiled"):
        _fmoe(L, wt, ids, xq.view(dtypes.fp4x2), a1_scale=xs, shared_a1=(q8, s8[:-1]))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_pad_rows_route_as_zero_rows(dtype):
    """``num_valid_rows``: the rows from it on (here stale values, NaN and Inf included) give exactly what zeroed rows
    give, codes, routes and the MoE output."""
    gate, bias = D.make_router()
    _, L = _layer(9)
    n, valid = 512, 300
    x = D.make_x(n)
    stale = x.clone()
    stale[valid:] = torch.randn_like(stale[valid:]) * 50
    stale[valid + 3, 7] = float("nan")
    stale[valid + 5, 9] = float("inf")
    zeroed = x.clone()
    zeroed[valid:] = 0
    nv = torch.tensor([valid], dtype=dtype, device=dev)
    got = moe_route_quant(stale, gate, bias, D.SCALE, num_valid_rows=nv)
    want = moe_route_quant(zeroed, gate, bias, D.SCALE)
    for g, w in zip(got[:2], want[:2]):
        assert torch.equal(g[0], w[0]) and torch.equal(g[1], w[1])
    assert torch.equal(got[2], want[2]) and torch.equal(got[3], want[3])

    def run(r):
        (q4, s4), (q8, s8), wt, ids = r
        return _fmoe(L, wt, ids, q4.view(dtypes.fp4x2), a1_scale=s4, shared_a1=(q8, s8))

    assert torch.equal(run(got), run(want))
    # the 8-128 row tier gives the same contract
    got16 = moe_route_quant(
        stale[:16], gate, bias, D.SCALE, num_valid_rows=torch.tensor([9], device=dev)
    )
    z16 = zeroed[:16].clone()
    z16[9:] = 0
    want16 = moe_route_quant(z16, gate, bias, D.SCALE)
    assert torch.equal(got16[3], want16[3]) and torch.equal(got16[0][0], want16[0][0])


def test_route_quant_needs_the_tuned_row(monkeypatch):
    """The 449-512 row codes (FP8 scales tiled) are only valid input of this chain: without its tuned row for the
    device the router entry declines."""
    import aiter.fused_moe as fm

    gate, bias = D.make_router()
    monkeypatch.setattr(fm, "_shared_fmoe_impl_names", lambda path: {})
    assert moe_route_quant(D.make_x(512), gate, bias) is None
    assert moe_route_quant(D.make_x(512), gate, None) is None


def test_bad_routes_and_scales_fail_closed():
    _, L = _layer(7)
    n = 512
    x = D.make_x(n)
    xq, xs, q8, s8 = _quant(x)
    ids8 = torch.zeros((n, 8), dtype=torch.int32, device=dev)
    ids8[:, 1:] = torch.arange(1, 8, device=dev, dtype=torch.int32)
    wt = torch.full((n, 4), 0.25, device=dev)
    with pytest.raises(NotImplementedError, match="contiguous"):
        _fmoe(L, wt, ids8[:, :4], x)
    with pytest.raises(NotImplementedError, match="a1_scale"):
        _fmoe(
            L,
            wt,
            ids8[:, :4].contiguous(),
            xq.view(dtypes.fp4x2),
            a1_scale=xs[:-1],
            shared_a1=(q8, mid._tile_scales(s8)),
        )


def main():
    gate, bias = D.make_router()
    _, L = _layer(1)
    for n in (449, 512):
        x = D.make_x(n)

        def step(x=x):
            (q4, s4), (q8, s8), wt, ids = moe_route_quant(x, gate, bias, D.SCALE)
            return _fmoe(
                L, wt, ids, q4.view(dtypes.fp4x2), a1_scale=s4, shared_a1=(q8, s8)
            )

        for _ in range(3):
            step()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        ts = []
        for _ in range(50):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            graph.replay()
            b.record()
            torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1000)
        print(
            f"rows {n}: {statistics.median(ts):.1f} us (router entry + fused_moe, CUDA graph, hot weights)"
        )


if __name__ == "__main__":
    main()
