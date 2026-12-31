# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Qwen3.8-Flash-Next decode MoE front end (moe_qwen38_frontend_gfx1250) on gfx1250.

From the router logits it routes (top-10 softmax plus the shared expert), lays out the
contiguous expert rows and quantizes the hidden rows, in one launch. Checked against:
a stable torch sort (lowest id wins a tie) and an FP64 softmax; the row layout rebuilt in
torch; the quant kernel (flydsl_moe_fused_quant_preshuffle) on the same rows, byte for
byte; and the grouped MoE call, whose output with the front end's presort equals the one
without it, for 640-wide experts and their padding to 768. A presort of another geometry
or for other rows is not taken (or only its rows are), with the same output.
"""

import subprocess
import sys

import pytest
import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import grouped_moe_gfx1250 as gm
from aiter.ops.flydsl import moe_kernels

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx1250",
    reason="the front end is a gfx1250 kernel",
)

HIDDEN, EXPERTS, SLOTS, TOPK = 2560, 513, 11, 10
STRIDE = 528
MS = [1, 2, 5, 8, 9, 16, 33, 64, 100, 128]


def _fe():
    from aiter.ops.flydsl.kernels import moe_qwen38_frontend_gfx1250 as fe

    return fe


def _logits(m, seed):
    """Routed logits BF16-rounded (as the router writes them) with ties and a -0.0 /
    +0.0 pair, the shared-gate logit at column 512 and NaN in the unread padding."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.full((m, STRIDE), float("nan"))
    routed = (torch.randn(m, 512, generator=g) * 2).bfloat16().float()
    routed[:, 7] = routed[:, 3]
    routed[:, 300] = routed[:, 3]
    routed[::2, 40] = 0.0
    routed[::2, 41] = -0.0
    x[:, :512] = routed
    x[:, 512] = torch.randn(m, generator=g)
    return x.cuda()


def _hidden(m, seed):
    g = torch.Generator(device="cpu").manual_seed(seed + 1)
    return (torch.randn(m, HIDDEN, generator=g) * 1.5).bfloat16().cuda()


def _scale_rows(scale, rows, wmma_rep, k=HIDDEN):
    """e8m0 bytes (len(rows), k // 32) of grouped rows from the interleaved layout."""
    dw = scale.reshape(-1).view(torch.int32)
    sdw = k // 32 // 4
    rows = rows.long()
    rpt = 16 * wmma_rep
    tile, rit = rows // rpt, rows % rpt
    base = tile * (sdw * wmma_rep) * 16 + (rit // 16) * 16 + rit % 16
    idx = base[:, None] + torch.arange(sdw, device=rows.device)[None, :] * (
        wmma_rep * 16
    )
    return dw[idx].contiguous().view(torch.uint8).reshape(len(rows), k // 32)


def _layout(ids, align):
    """psum and rows of the contiguous layout: expert starts aligned to ``align``, the
    rows of an expert in token order."""
    flat = ids.reshape(-1).long()
    n = flat.numel()
    cnt = torch.bincount(flat, minlength=EXPERTS)
    aligned = (cnt + align - 1) // align * align
    starts = torch.cumsum(aligned, 0) - aligned
    order = torch.argsort(flat * n + torch.arange(n, device=flat.device))
    rank = (
        torch.arange(n, device=flat.device) - (torch.cumsum(cnt, 0) - cnt)[flat[order]]
    )
    rows = torch.empty_like(flat)
    rows[order] = starts[flat[order]] + rank
    return (starts + cnt).int(), rows.int()


@pytest.mark.parametrize("m", MS)
def test_routing_layout_and_quant(m):
    fe = _fe()
    logits, x = _logits(m, m), _hidden(m, m)
    scale = 0.73
    geo = fe.qwen38_frontend_geometry(m, dtypes.fp8)
    out = fe.qwen38_moe_frontend(logits, x, scale, **geo)
    wr, align = geo["wmma_rep"], geo["align"]

    routed = logits[:, :512]
    top = torch.sort(routed, dim=1, descending=True, stable=True)
    assert torch.equal(out["topk_ids"][:, :TOPK], top.indices[:, :TOPK].int())
    assert (out["topk_ids"][:, TOPK] == 512).all()
    v = top.values[:, :TOPK].double()
    w = torch.exp(v - v[:, :1])
    ref_w = torch.cat(
        [
            w / w.sum(1, keepdim=True),
            torch.sigmoid(logits[:, 512:513].double()) * scale,
        ],
        dim=1,
    )
    torch.testing.assert_close(out["topk_weights"].double(), ref_w, rtol=2e-6, atol=0)

    psum, rows = _layout(out["topk_ids"], align)
    assert torch.equal(out["psum"], psum)
    assert torch.equal(out["rows_out"], rows)
    assert int(psum[-1]) <= geo["contiguous_m"]

    pay_ref, sc_ref = moe_kernels.flydsl_moe_fused_quant_preshuffle(
        x.reshape(1, m, HIDDEN),
        1,
        geo["contiguous_m"],
        wmma_rep=wr,
        quant_mode="fp8",
        masked_m=None,
        topids_to_rows=out["rows_out"].view(m, SLOTS),
        source_topk=SLOTS,
    )
    r = out["rows_out"].long()
    assert torch.equal(out["payload"][0][r], pay_ref.reshape(-1, HIDDEN)[r])
    assert torch.equal(_scale_rows(out["scale"], r, wr), _scale_rows(sc_ref, r, wr))


def test_geometry_follows_the_expert_width():
    fe = _fe()
    for m in range(1, fe.MAX_TOKENS + 1):
        for width in (640, 768):
            geo = fe.qwen38_frontend_geometry(m, dtypes.fp8, width)
            assert geo["align"] == gm.qwen38_presort_tiles(m, dtypes.fp8, width)[0]
        # The decode table serves 640-wide experts and their padding with one row.
        assert fe.qwen38_frontend_geometry(
            m, dtypes.fp8, 768
        ) == fe.qwen38_frontend_geometry(m, dtypes.fp8, 640)


_LAYERS = {}
WIDTHS = [pytest.param(640, id="w640"), pytest.param(768, id="w768")]


def _layer(width):
    # The grouped GEMM launches key their cached kernels without N, which is all
    # that tells the two widths apart: each width runs in its own process.
    ran = [w for w in _LAYERS if w != width]
    if ran:
        pytest.skip(f"width {ran[0]} ran in this process; run -k w{width} alone")
    if width not in _LAYERS:
        from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

        g = torch.Generator(device="cuda").manual_seed(width)

        def rand_u8(shape, lo=0, hi=256):
            return torch.randint(
                lo, hi, shape, dtype=torch.uint8, device="cuda", generator=g
            )

        w13 = rand_u8((EXPERTS, 2 * width, HIDDEN // 2))
        w2 = rand_u8((EXPERTS, HIDDEN, width // 2))
        s13 = rand_u8((EXPERTS, 2 * width, HIDDEN // 32), 120, 124)
        s2 = rand_u8((EXPERTS, HIDDEN, width // 32), 120, 124)
        _LAYERS[width] = dict(
            w1=moe_shuffle_weight(w13, is_guinterleave=True, gate_up=True),
            w2=moe_shuffle_weight(w2),
            s1=moe_shuffle_scale(
                s13, experts_cnt=EXPERTS, is_guinterleave=True, gate_up=True
            ),
            s2=moe_shuffle_scale(s2, experts_cnt=EXPERTS),
            width=width,
        )
    return _LAYERS[width]


def _moe(layer, x, ids, wts):
    return gm.grouped_gemm_gfx1250_a8w4(
        x,
        layer["w1"],
        layer["w2"],
        wts,
        ids,
        E=EXPERTS,
        model_dim=HIDDEN,
        inter_dim=layer["width"],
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


class _Launches:
    """Counts the route + psum and A-quant launches of grouped MoE calls."""

    def __init__(self, monkeypatch):
        self.route = self.quant = 0
        route, quant = (
            gm.fused_route_psum_remap,
            moe_kernels.flydsl_moe_fused_quant_preshuffle,
        )

        def counted_route(*a, **kw):
            self.route += 1
            return route(*a, **kw)

        def counted_quant(*a, **kw):
            self.quant += 1
            return quant(*a, **kw)

        monkeypatch.setattr(gm, "fused_route_psum_remap", counted_route)
        monkeypatch.setattr(
            moe_kernels, "flydsl_moe_fused_quant_preshuffle", counted_quant
        )

    def take(self):
        got = (self.route, self.quant)
        self.route = self.quant = 0
        return got


def _with_presort(presort, layer, x):
    gm.register_qwen38_presort(presort)
    try:
        return _moe(layer, x, presort["topk_ids"], presort["topk_weights"])
    finally:
        gm.register_qwen38_presort(None)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("m", [1, 4, 8, 12, 64, 128])
def test_grouped_moe_takes_the_presort(monkeypatch, width, m):
    fe = _fe()
    layer = _layer(width)
    launches = _Launches(monkeypatch)
    logits, x = _logits(m, 100 + m), _hidden(m, 100 + m)
    out = fe.qwen38_moe_frontend(
        logits, x, 1.0, **fe.qwen38_frontend_geometry(m, dtypes.fp8, width)
    )
    ref = _moe(layer, x, out["topk_ids"], out["topk_weights"])
    assert launches.take() == (1, 1)
    got = _with_presort(out, layer, x)
    assert launches.take() == (0, 0)
    assert torch.equal(got, ref)


def test_other_geometry_or_rows_fall_back(monkeypatch):
    fe = _fe()
    layer = _layer(640)
    launches = _Launches(monkeypatch)
    m = 12
    logits, x = _logits(m, 7), _hidden(m, 7)
    geo = fe.qwen38_frontend_geometry(m, dtypes.fp8)
    ref_out = fe.qwen38_moe_frontend(logits, x, 1.0, **geo)
    ref = _moe(layer, x, ref_out["topk_ids"], ref_out["topk_weights"])
    launches.take()

    # Another row alignment: the call routes itself.
    align = 2 * geo["align"]
    routes = m * SLOTS
    cm = -(
        -min(routes + EXPERTS * align - SLOTS, routes + routes * (align - 1)) // align
    )
    other = dict(geo, align=align, contiguous_m=max(align, cm * align))
    got = _with_presort(fe.qwen38_moe_frontend(logits, x, 1.0, **other), layer, x)
    assert launches.take() == (1, 1) and torch.equal(got, ref)

    # Another A layout (wmma_rep): its rows and psum are taken, the A rows requantized.
    other = dict(geo, wmma_rep=2 if geo["wmma_rep"] == 1 else 1)
    got = _with_presort(fe.qwen38_moe_frontend(logits, x, 1.0, **other), layer, x)
    assert launches.take() == (0, 1) and torch.equal(got, ref)

    # Built from other hidden rows than the call's: requantized from the call's.
    out = fe.qwen38_moe_frontend(logits, x.clone(), 1.0, **geo)
    got = _with_presort(out, layer, x)
    assert launches.take() == (0, 1) and torch.equal(got, ref)


@pytest.mark.parametrize("m", [8, 64])
def test_cuda_graph_replay(m):
    fe = _fe()
    layer = _layer(640)
    geo = fe.qwen38_frontend_geometry(m, dtypes.fp8)
    logits, x = _logits(m, 0), _hidden(m, 0)

    def step():
        return _with_presort(fe.qwen38_moe_frontend(logits, x, 1.0, **geo), layer, x)

    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = step()
    for seed in range(1, 4):
        logits.copy_(_logits(m, seed))
        x.copy_(_hidden(m, seed))
        graph.replay()
        ref_out = fe.qwen38_moe_frontend(logits.clone(), x.clone(), 1.0, **geo)
        ref = _moe(layer, x, ref_out["topk_ids"], ref_out["topk_weights"])
        assert torch.equal(out, ref)


if __name__ == "__main__":
    # One process per expert width (see _layer).
    # A negative code (killed by a signal) is a failure too.
    codes = [
        subprocess.call([sys.executable, "-m", "pytest", __file__, "-q", "-k", k])
        for k in ("not w768", "w768")
    ]
    raise SystemExit(int(any(codes)))
