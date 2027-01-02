# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Qwen3.8-Flash-Next decode MoE, stage 1 + stage 2 in one launch (moe_qwen38_s12_gfx1250).

Up to 8 tokens the grouped MoE call runs GEMM1 (with its requant) and GEMM2 as one
cluster launch. Its output must equal the two launches' bit for bit: on the decode
table's tiles for 640-wide experts and their padding to 768 (where GEMM1 has more
n-tiles than GEMM2), with GEMM1's K split over 1, 2 and 4 wave groups (4: GEMM1 has
more waves than GEMM2, the spare ones sit GEMM2 out), when a workgroup's LDS would not
fit (the two launches run), on many calls in a row and under CUDA-graph replay with
new inputs.
"""

import contextlib
import subprocess
import sys

import pytest
import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import grouped_moe_gfx1250 as gm

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx1250",
    reason="the one-launch MoE is a gfx1250 kernel",
)

HIDDEN, EXPERTS, SLOTS = 2560, 513, 11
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


def _inputs(m, seed):
    """Hidden rows and routes: 10 of a 24-expert pool per token (so experts hold
    several tokens) plus the shared expert 512."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    pool = torch.randperm(512, generator=g)[:24]
    pick = torch.rand(m, 24, generator=g).argsort(dim=1)[:, :10]
    ids = torch.cat([pool[pick], torch.full((m, 1), 512)], dim=1).int()
    wts = torch.softmax(torch.randn(m, SLOTS, generator=g), dim=1)
    x = (torch.randn(m, HIDDEN, generator=g) * 1.5).bfloat16()
    return x.cuda(), ids.cuda(), wts.cuda()


def _moe(layer, x, ids, wts, tiles=None):
    if tiles is None:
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
    return gm._grouped_a8w4_tdm_moe(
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
        w1_scale=layer["s1"],
        w2_scale=layer["s2"],
        bias1=None,
        bias2=None,
        swiglu_limit=None,
        doweight_stage1=False,
        tiles_configured=True,
        **tiles,
    )


class _OneLaunch:
    """Counts the calls that ran as one launch and keeps the last launch spec."""

    def __init__(self, monkeypatch):
        self.hits = 0
        self.spec = None
        run, lds = gm._qwen38_s12, gm._qwen38_s12_lds

        def counted(**kw):
            out = run(**kw)
            self.hits += out is not None
            return out

        def spec_seen(spec):
            self.spec = spec
            return lds(spec)

        monkeypatch.setattr(gm, "_qwen38_s12", counted)
        monkeypatch.setattr(gm, "_qwen38_s12_lds", spec_seen)

    def take(self):
        hits, self.hits = self.hits, 0
        return hits

    def named_spec(self):
        return dict(zip(gm._QWEN38_S12_TASK_ARGS, self.spec))

    @contextlib.contextmanager
    def off(self):
        counted = gm._qwen38_s12
        gm._qwen38_s12 = lambda **kw: None
        try:
            yield
        finally:
            gm._qwen38_s12 = counted


def _table_row(m, width):
    keys = gm._qwen38_smallm_keys(
        ActivationType.Silu, dtypes.bf16, dtypes.fp4x2, QuantType.per_1x32
    )
    return gm._qwen38_smallm_row(m, HIDDEN, width, EXPERTS, SLOTS, dtypes.fp8, keys)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 8, 9])
def test_one_launch_equals_two(monkeypatch, width, m):
    layer = _layer(width)
    s12 = _OneLaunch(monkeypatch)
    for seed in (1, 2):
        x, ids, wts = _inputs(m, 10 * m + seed)
        with s12.off():
            ref = _moe(layer, x, ids, wts)
        got = _moe(layer, x, ids, wts)
        again = _moe(layer, x, ids, wts)
        assert torch.equal(got, ref) and torch.equal(again, ref)
        if m > gm._QWEN38_S12_MAX_TOKENS:
            assert s12.take() == 0
        elif _table_row(m, width) is not None:
            assert s12.take() == 2


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("m", [1, 2, 5, 8])
def test_many_calls_in_a_row(monkeypatch, width, m):
    layer = _layer(width)
    s12 = _OneLaunch(monkeypatch)
    calls = [_inputs(m, 1000 * m + i) for i in range(48)]
    with s12.off():
        refs = [_moe(layer, *c) for c in calls]
    outs = [_moe(layer, *c) for c in calls]
    if _table_row(m, width) is not None:
        assert s12.take() == len(calls)
        if width == 768:
            # Workgroups past GEMM2's n-tiles: they signal and wait on the barrier.
            spec = s12.named_spec()
            assert spec["N1"] // spec["tile_n1"] > spec["N2"] // spec["tile_n2"]
    for got, ref in zip(outs, refs):
        assert torch.equal(got, ref)


# The decode table's tiles at 8 tokens, GEMM1's K split over k_waves1 wave groups.
_TILES = dict(
    tile_m=16,
    tile_n=128,
    tile_k=128,
    m_warp=1,
    n_warp=2,
    num_buffers=4,
    tile_m2=16,
    tile_n2=256,
    tile_k2=128,
    m_warp2=1,
    n_warp2=4,
    num_buffers2=5,
)


@pytest.mark.parametrize("k_waves1", [1, 2, 4])
@pytest.mark.parametrize("m", [1, 8])
def test_split_k_gemm1(monkeypatch, k_waves1, m):
    layer = _layer(640)
    s12 = _OneLaunch(monkeypatch)
    tiles = dict(_TILES, k_waves1=k_waves1)
    x, ids, wts = _inputs(m, 7 + k_waves1)
    with s12.off():
        ref = _moe(layer, x, ids, wts, tiles)
    got = _moe(layer, x, ids, wts, tiles)
    assert torch.equal(got, ref)
    # GEMM2 takes 4 waves; GEMM1 has 2 per K group.
    assert s12.take() == (k_waves1 > 1)
    if k_waves1 > 1:
        spec = s12.named_spec()
        assert spec["k_waves1"] == k_waves1 and spec["n_warp1"] * k_waves1 >= 4


def test_lds_that_does_not_fit_takes_two_launches(monkeypatch):
    from aiter.ops.flydsl.kernels import moe_qwen38_s12_gfx1250 as s12mod

    layer = _layer(640)
    s12 = _OneLaunch(monkeypatch)
    x, ids, wts = _inputs(4, 3)
    with s12.off():
        ref = _moe(layer, x, ids, wts)
    monkeypatch.setattr(s12mod, "LDS_PER_WGP", 1024)
    got = _moe(layer, x, ids, wts)
    assert s12.take() == 0 and torch.equal(got, ref)


@pytest.mark.parametrize("m", [1, 8])
def test_cuda_graph_replay(monkeypatch, m):
    layer = _layer(640)
    s12 = _OneLaunch(monkeypatch)
    x, ids, wts = _inputs(m, 0)
    _moe(layer, x, ids, wts)
    s12.take()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _moe(layer, x, ids, wts)
    if _table_row(m, 640) is not None:
        assert s12.take() == 1
    for seed in range(1, 6):
        for dst, src in zip((x, ids, wts), _inputs(m, seed)):
            dst.copy_(src)
        graph.replay()
        with s12.off():
            ref = _moe(layer, x, ids, wts)
        assert torch.equal(out, ref)


if __name__ == "__main__":
    # One process per expert width (see _layer).
    # A negative code (killed by a signal) is a failure too.
    codes = [
        subprocess.call([sys.executable, "-m", "pytest", __file__, "-q", "-k", k])
        for k in ("not w768", "w768")
    ]
    raise SystemExit(int(any(codes)))
