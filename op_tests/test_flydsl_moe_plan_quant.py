# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Expert layout and A quant of the grouped MoE in one launch (moe_plan_quant_gfx1250).

Against the layout rebuilt in torch and the route-indexed quant kernel on the same rows,
byte for byte, also with unrouted and repeated ids; and the grouped MoE call of
Qwen3.8-Flash-Next's decode batches, whose output with the one launch equals the one of the
separate launches, eager and under CUDA-graph replay, for 640-wide experts and their
padding to 768.
"""

import pytest
import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import grouped_moe_gfx1250 as gm
from aiter.ops.flydsl import moe_kernels
from aiter.ops.flydsl.kernels.moe_route_maps import DROPPED_ROUTE_ROW

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx1250",
    reason="the plan + quant kernel is a gfx1250 kernel",
)

HIDDEN, EXPERTS, TOPK = 2560, 513, 11


def _hidden(m, seed):
    """bf16 rows whose 32-wide blocks span 2^-40..2^40, with some all-zero blocks."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, HIDDEN // 32, 32, device="cuda", generator=g)
    exp = torch.randint(-40, 41, (m, HIDDEN // 32, 1), device="cuda", generator=g)
    x = x * torch.exp2(exp.float())
    x[torch.rand(m, HIDDEN // 32, device="cuda", generator=g) < 0.02] = 0
    return x.reshape(m, HIDDEN).to(torch.bfloat16)


def _ids(m, seed, kind="routed"):
    """Uneven top-10 routing plus the shared expert. "unrouted": the last rows are pad rows
    (-1) and one more route carries -1; "repeated": the last rows are pad rows filled with
    one id (0, then the shared expert), and some tokens route to an expert twice; "one id":
    every route goes to one expert."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    popular = 0.6 * torch.randn(1, EXPERTS - 1, device="cuda", generator=g)
    score = torch.randn(m, EXPERTS - 1, device="cuda", generator=g) + popular
    ids = torch.full((m, TOPK), EXPERTS - 1, dtype=torch.int32, device="cuda")
    ids[:, : TOPK - 1] = score.topk(TOPK - 1, dim=1).indices.int()
    if kind == "unrouted":
        ids[m - m // 8 :] = -1
        ids[5, 0] = -1
    elif kind == "repeated":
        ids[m - m // 8 :] = 0
        ids[m - m // 16 :] = EXPERTS - 1
        ids[2:8, 7] = ids[2:8, 1]
        ids[4, 3] = ids[4, 1]
    elif kind == "one id":
        ids[:] = 0
    return ids


def _layout(ids, align):
    """psum, rows of the kept routes and their mask: an expert's rows in token order, one
    per route, the routes of a token that repeat an expert all on the first of theirs.
    """
    flat = ids.reshape(-1).long()
    kept = (flat >= 0) & (flat < EXPERTS)
    e = flat[kept]
    token = (torch.arange(flat.numel(), device=flat.device) // ids.shape[1])[kept]
    count = torch.bincount(e, minlength=EXPERTS)
    padded = (count + align - 1) // align * align
    start = torch.cumsum(padded, 0) - padded
    pair = e * ids.shape[0] + token
    first = torch.searchsorted(pair.sort().values, pair)
    before = torch.cumsum(count, 0) - count
    return (start + count).int(), start[e] + first - before[e], kept


def _packed_map(psum, align, tile):
    """contiguous_psum_remap's packed map: expert | later-tile bit | row end << 32."""
    psum = psum.long()
    e = torch.arange(EXPERTS, device=psum.device)
    ends = -(-psum // align) * align
    tiles = torch.diff(ends, prepend=ends[:1] * 0) // tile
    owner = torch.repeat_interleave(e, tiles)
    nth = (
        torch.arange(owner.numel(), device=e.device)
        - (torch.cumsum(tiles, 0) - tiles)[owner]
    )
    return psum[owner] << 32 | owner | (nth > 0).long() << 31


def _scale_rows(scale, rows, wmma_rep):
    """e8m0 dwords (len(rows), K / 128) of grouped rows from the interleaved layout."""
    sdw = HIDDEN // 128
    tile, rit = rows // (16 * wmma_rep), rows % (16 * wmma_rep)
    base = tile * (sdw * wmma_rep) * 16 + rit
    step = torch.arange(sdw, device=rows.device) * (wmma_rep * 16)
    return scale.reshape(-1).view(torch.int32)[base[:, None] + step[None]]


def _contiguous_m(m, align):
    return -(-(m * TOPK + EXPERTS * (align - 1)) // align) * align


@pytest.mark.parametrize("kind", ["routed", "unrouted", "repeated", "one id"])
@pytest.mark.parametrize("groups", [None, 1, 10])
@pytest.mark.parametrize("wmma_rep, align", [(1, 16), (2, 32), (4, 64)])
@pytest.mark.parametrize("m", [16, 187, 256, 257, 384, 513, 1000, 1024])
def test_layout_and_quant(m, wmma_rep, align, groups, kind):
    x, ids, cm = _hidden(m, m), _ids(m, m + 1, kind), _contiguous_m(m, align)
    tile = align if kind == "routed" else 16
    if kind == "unrouted":
        ids[3, 4] = EXPERTS
    payload, scale, psum, rows, packed = moe_kernels.flydsl_moe_plan_quant(
        x,
        ids,
        experts=EXPERTS,
        contiguous_m=cm,
        tile_m=align,
        expert_tile_m=tile,
        groups_per_wave=groups,
    )
    ref_map = _packed_map(psum, align, tile)
    assert torch.equal(packed[: ref_map.numel()], ref_map)
    ref_psum, ref_rows, kept = _layout(ids, align)
    assert torch.equal(psum, ref_psum)
    assert torch.equal(rows.reshape(-1)[kept].long(), ref_rows)
    assert (rows.reshape(-1)[~kept] == DROPPED_ROUTE_ROW).all()

    ref_payload, ref_scale = moe_kernels.flydsl_moe_fused_quant_preshuffle(
        x.reshape(1, m, HIDDEN),
        1,
        cm,
        wmma_rep=wmma_rep,
        quant_mode="fp8",
        topids_to_rows=rows,
        source_topk=TOPK,
    )
    assert torch.equal(payload[0][ref_rows], ref_payload.reshape(-1, HIDDEN)[ref_rows])
    # Row-major here, interleaved over the 16 rows of a WMMA tile there.
    assert torch.equal(
        scale.view(torch.int32)[0][ref_rows], _scale_rows(ref_scale, ref_rows, wmma_rep)
    )


def test_gate():
    def taken(m, dtype=torch.bfloat16, ids_dtype=torch.int32, topk=TOPK, dim=HIDDEN):
        x = torch.empty(m, dim, dtype=dtype, device="cuda")
        ids = torch.empty(m, topk, dtype=ids_dtype, device="cuda")
        return moe_kernels.plan_quant_eligible(x, ids, EXPERTS)

    # From the first batch whose routes do not fit the fused route + psum launch.
    least = gm._FUSED_ROUTE_PSUM_MAX_NUMEL // TOPK + 1
    most = moe_kernels.PLAN_QUANT_MAX_TOKENS
    sizes = (least - 1, least, most, most + 1)
    assert [taken(m) for m in sizes] == [False, True, True, False]
    assert not taken(400, dtype=torch.float16)
    assert not taken(400, ids_dtype=torch.int64)
    assert not taken(400, topk=8)
    assert not taken(400, dim=2048)
    strided = torch.empty(400, 2 * HIDDEN, dtype=torch.bfloat16, device="cuda")
    ids = torch.empty(400, TOPK, dtype=torch.int32, device="cuda")
    assert not moe_kernels.plan_quant_eligible(strided[:, :HIDDEN], ids, EXPERTS)


_LAYERS = {}
WIDTHS = [pytest.param(640, id="w640"), pytest.param(768, id="w768")]


def _layer(width):
    if width not in _LAYERS:
        g = torch.Generator(device="cuda").manual_seed(width)

        def rand_u8(shape, lo=0, hi=256):
            return torch.randint(
                lo, hi, shape, dtype=torch.uint8, device="cuda", generator=g
            )

        _LAYERS[width] = dict(
            w1=rand_u8((EXPERTS, 2 * width, HIDDEN // 2)),
            w2=rand_u8((EXPERTS, HIDDEN, width // 2)),
            s1=rand_u8((EXPERTS, 2 * width, HIDDEN // 32), 118, 123),
            s2=rand_u8((EXPERTS, HIDDEN, width // 32), 118, 123),
        )
    return _LAYERS[width]


def _moe(width, x, ids, weights):
    layer = _layer(width)
    return gm.grouped_gemm_gfx1250_a8w4(
        x,
        layer["w1"],
        layer["w2"],
        weights,
        ids,
        E=EXPERTS,
        model_dim=HIDDEN,
        inter_dim=width,
        dtype=torch.bfloat16,
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x32,
        q_dtype_a=dtypes.fp8,
        q_dtype_w=dtypes.fp4x2,
        isG1U1=True,
        doweight_stage1=False,
        w1_scale=layer["s1"],
        w2_scale=layer["s2"],
        expert_mask=None,
        hidden_pad=0,
        intermediate_pad=0,
        bias1=None,
        bias2=None,
    )


def _call(m, seed, kind="routed"):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, HIDDEN, device="cuda", generator=g).to(torch.bfloat16)
    weights = torch.rand(m, TOPK, device="cuda", generator=g)
    return x, _ids(m, seed, kind), weights


def _separate(monkeypatch, *args):
    with monkeypatch.context() as patch:
        patch.setattr(moe_kernels, "plan_quant_eligible", lambda *a: False)
        return _moe(*args)


def _count_plans(monkeypatch):
    calls = []
    plan = moe_kernels.flydsl_moe_plan_quant

    def counted(*args, **kwargs):
        calls.append(args[0].shape[0])
        return plan(*args, **kwargs)

    monkeypatch.setattr(moe_kernels, "flydsl_moe_plan_quant", counted)
    return calls


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize(
    "m", [176, 186, 187, 224, 256, 257, 288, 400, 512, 640, 768, 1000, 1024, 1025]
)
def test_grouped_moe_output(monkeypatch, width, m):
    calls = _count_plans(monkeypatch)
    for kind in ("routed", "unrouted", "repeated"):
        call = _call(m, m, kind)
        ref = _separate(monkeypatch, width, *call)
        assert not calls
        out = _moe(width, *call)
        assert calls == ([m] if 187 <= m <= 1024 else [])
        calls.clear()
        assert out.isfinite().all() and torch.equal(out, ref)
        if kind == "unrouted":
            assert (out[m - m // 8 :] == 0).all()


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("m", [192, 320, 768])
def test_cuda_graph_replay(monkeypatch, width, m):
    x, ids, weights = _call(m, 0)
    calls = _count_plans(monkeypatch)
    _moe(width, x, ids, weights)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _moe(width, x, ids, weights)
    assert calls == [m, m]
    for seed in range(1, 4):
        fresh = _call(m, seed, ("routed", "unrouted", "repeated")[seed - 1])
        for dst, src in zip((x, ids, weights), fresh):
            dst.copy_(src)
        graph.replay()
        assert torch.equal(out, _separate(monkeypatch, width, *fresh))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
