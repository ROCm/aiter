# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoeTP's chain of launches for decode-size steps (``MegaMoeTP.small_weights`` / ``small_ok`` /
``forward_small``, ``kernels/mega_moe_tp/chain*.py``): 8-128 rows of the E128 top-4, H6144 / I768 MoE with MXFP4
routed experts and an MXFP8 shared expert (MiniMax-M3.1 TP4), against independent torch references.

* the whole layer against an fp32 model of the logical tensors (weights and scales through the production shuffle
  helpers, so a wrong scale re-layout or weight interpretation fails), by batch norm, worst row and worst element;
* the router (routes, weights, MXFP4 + MXFP8 input quant) and the expert GEMM pair against torch;
* pad rows (``num_valid_rows``), operand validation, the tuned table;
* latency (opt-in): ``AITER_SMALL_M_BENCH=1 python3 -m pytest -q -s op_tests/test_mega_moe_tp_small.py -k bench``.

Single GPU, gfx950. CI runs this file through pytest (``.github/scripts/aiter_test.sh``).
"""

import os
import time

import pytest
import torch

pytest.importorskip("flydsl")
from aiter.jit.utils.chip_info import get_gfx_runtime

# a module-wide mark (not a module-level skip) keeps the tests collected on other GPUs, so the per-file pytest
# run reports skips instead of "no tests collected" (exit code 5)
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="needs a gfx950 GPU",
)

from aiter import dtypes
from aiter.ops.flydsl.kernels.mega_moe_tp import chain
from aiter.ops.flydsl.kernels.mega_moe_tp.chain import (
    SMALL_ROWS,
    route_quant_small,
    router_line_layout,
    small_cfg,
)
from aiter.ops.flydsl.kernels.mega_moe_tp.chain_router import (
    compile_router_direct,
    compile_router_nblocks,
)
from aiter.ops.flydsl.mega_moe_tp import MegaMoeTP
from aiter.ops.shuffle import shuffle_scale, shuffle_weight

H, I, E, TOPK, SCALE, G = 6144, 768, 128, 4, 2.0, 32  # G: values per quant group
dev = "cuda"
E8, FP8 = dtypes.fp8_e8m0, torch.float8_e4m3fn

# Relative Frobenius error ||out - ref|| / ||ref|| allowed against the fp32 reference. Measured on gfx950 at
# 8..128 rows: 0.0016-0.0017 (the BF16 output rounding dominates; the requantization codes agree with the
# kernels'). The gate is 6x above it and ~2 orders below the error of any layout, expert-offset or K-order mistake.
TOL = 0.01
# worst single token (per-row Frobenius): rows carry fewer elements than the batch, so more rounding noise
TOL_ROW = 0.02
# worst single element, |out - ref| in units of its reference row's RMS: the norm gates dilute one corrupted element
# by sqrt(row size). A zeroed element errs by its own magnitude (1.0 for one of RMS size). Measured maxima on gfx950
# (AITER_SMALL_M_CAL=1 prints "ELEM_ERR <test>:<tag> <value>"): 0.016 expert GEMMs, 0.027 the whole layer.
TOL_ELEM = 0.06

FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

# ---------------------------------------------------------------- torch references


def _fp4_to_f32(codes):
    """(..., K/2) packed MXFP4 bytes (low nibble first) -> (..., K) fp32 values."""
    tab = torch.tensor(FP4_VALUES + tuple(-v for v in FP4_VALUES), device=codes.device)
    lo, hi = (codes & 15).long(), (codes >> 4).long()
    return torch.stack((tab[lo], tab[hi]), dim=-1).flatten(-2)


def _e8m0(e):
    return torch.ldexp(torch.ones_like(e, dtype=torch.float32), e.long() - 127)


def _e8m0_fp4_ref(amax):
    """Quark even scale: exponent of amax plus half an e2m1 mantissa ulp (0x200000), minus 2, at least 1."""
    return ((amax.view(torch.int32) - 0xE00000) >> 23).clamp(min=1)


def _e8m0_fp8_ref(amax):
    """exponent byte of ceil_pow2(amax / 448), at least 1."""
    u = (amax * (1.0 / 448.0)).view(torch.int32)
    e = (u >> 23) & 255
    return torch.where(((u & 0x7FFFFF) != 0) & (e < 255), e + 1, e).clamp(min=1)


def _fp4_quant_dequant(y):
    """The kernels' MXFP4 requantization contract, per 32 columns: the Quark even e8m0 (amax / 2^(e-127) lands in
    (0, 7]), then round-to-nearest-even onto the e2m1 grid with saturation at 6."""
    yg = y.view(*y.shape[:-1], -1, 32)
    s = _e8m0(_e8m0_fp4_ref(yg.abs().amax(-1, keepdim=True)))
    q = (yg / s).abs().clamp(max=6.0)
    # ties go to the even code: 0.25->0, 0.75->1.0, 1.25->1.0, 1.75->2, 2.5->2, 3.5->4, 5->4
    edges = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=y.device)
    ties_up = torch.tensor([0, 1, 0, 1, 0, 1, 0], device=y.device, dtype=torch.bool)
    idx = torch.searchsorted(edges, q.contiguous())  # edges[idx - 1] < q <= edges[idx]
    at = idx.clamp(max=6)
    idx = idx + ((idx < 7) & (q == edges[at]) & ties_up[at]).long()
    grid = torch.tensor(FP4_VALUES, device=y.device)
    return (grid[idx] * torch.sign(yg) * s).view_as(y)


def _fp8_quant_dequant(y):
    """MXFP8 requantization contract per 32 columns: e8m0 = ceil_pow2(amax / 448) floored at 1, values / scale
    rounded to e4m3 (saturating)."""
    yg = y.view(*y.shape[:-1], -1, 32)
    u = (yg.abs().amax(-1, keepdim=True) / 448.0).view(torch.int32)
    e = (u >> 23) & 255
    s = _e8m0(torch.where(((u & 0x7FFFFF) != 0) & (e < 255), e + 1, e).clamp(min=1))
    q = (yg / s).clamp(-448.0, 448.0).to(FP8).float()
    return (q * s).view_as(y)


def _swiglu(g, u):
    """SwiGLU-OAI: clamp(g, max=7), clamp(u, -7, 7), g * sigmoid(1.702 g) * (u + 1)."""
    g = g.clamp(max=7.0)
    u = u.clamp(-7.0, 7.0)
    return g * torch.sigmoid(1.702 * g) * (u + 1.0)


def _deq4(q, s):
    return _fp4_to_f32(q) * _e8m0(s).repeat_interleave(G, dim=-1)


def _deq8(q, s):
    return q.view(FP8).float() * _e8m0(s).repeat_interleave(G, dim=-1)


def _rel(out, ref):
    return ((out.float() - ref).norm() / ref.norm()).item()


def _rel_rows(out, ref):
    """Worst per-token relative error: a batch-wide norm lets a corrupted chunk of one token hide."""
    n = out.shape[0]
    d = (out.float() - ref).reshape(n, -1).norm(dim=1)
    return (d / ref.reshape(n, -1).norm(dim=1)).max().item()


def _elem_err(out, ref, tag=""):
    """Worst element: max |out - ref| over the RMS of the reference row (last dim) it belongs to."""
    rms = ref.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-30)
    err = ((out.float() - ref).abs() / rms).max().item()
    if os.environ.get("AITER_SMALL_M_CAL") == "1":  # calibration aid for TOL_ELEM
        test = os.environ.get("PYTEST_CURRENT_TEST", "?").split(" ")[0]
        print(f"ELEM_ERR {test}:{tag} {err:.5f}", flush=True)
    return err


def _check_close(out, ref, tag=""):
    """The norm gates (batch, worst token) and the elementwise gate against an fp32 reference."""
    err, err_row, err_elem = (
        _rel(out, ref),
        _rel_rows(out, ref),
        _elem_err(out, ref, tag),
    )
    assert err < TOL and err_row < TOL_ROW and err_elem <= TOL_ELEM, (
        tag,
        err,
        err_row,
        err_elem,
    )


# ---------------------------------------------------------------- operands


def _u8(shape, g, lo=0, hi=256):
    return torch.randint(lo, hi, shape, generator=g, dtype=torch.uint8, device=dev)


def _logical_layer(seed):
    """Row-major logical operands: packed MXFP4 routed weights, MXFP8 shared weights, e8m0 scales that differ per
    output row and K group (routed and shared), and the router gate / bias."""
    g = torch.Generator(device=dev).manual_seed(seed)
    f8 = lambda *shape: (torch.randn(*shape, generator=g, device=dev) * 0.15).to(FP8)
    return {
        "w1": _u8((E, 2 * I, H // 2), g),
        "w2": _u8((E, H, I // 2), g),
        "w1_scale": _u8((E, 2 * I, H // 32), g, 121, 124),
        "w2_scale": _u8((E, H, I // 32), g, 121, 124),
        "shared_w1": f8(2 * I, H),
        "shared_w2": f8(H, I),
        "shared_w1_scale": _u8((2 * I, H // 32), g, 126, 129).view(E8),
        "shared_w2_scale": _u8((H, I // 32), g, 126, 129).view(E8),
        "gate": (torch.randn(E, H, device=dev, generator=g) * 0.05).float(),
        "bias": (torch.randn(E, device=dev, generator=g) * 0.1).float(),
    }


def _routed(lg):
    """The routed experts as a model holds them: weights through ``shuffle_weight`` (16, 16), scales through
    ``shuffle_scale``. No chain code."""
    return (
        shuffle_weight(lg["w1"].view(dtypes.fp4x2), (16, 16)),
        shuffle_scale(lg["w1_scale"].view(E * 2 * I, H // 32)).view(E8),
        shuffle_weight(lg["w2"].view(dtypes.fp4x2), (16, 16)),
        shuffle_scale(lg["w2_scale"].view(E * H, I // 32)).view(E8),
    )


def _small(lg, **over):
    t = dict(lg, **over)
    return MegaMoeTP.small_weights(
        t["shared_w1"],
        t["shared_w1_scale"],
        t["shared_w2"],
        t["shared_w2_scale"],
        t["gate"],
        t["bias"],
    )


def _x(n, seed=2):
    g = torch.Generator(device=dev).manual_seed(seed + n)
    return (torch.randn(n, H, device=dev, generator=g) * 0.1).bfloat16()


@pytest.fixture(scope="module")
def layer():
    lg = _logical_layer(0)
    return lg, _routed(lg), _small(lg)


def _route(x, gate, bias, num_valid_rows=None, lines=None):
    """The router launches with the tuned config of the row count (``lines``: the gate's line layout, built here
    when not given)."""
    cfg = small_cfg(x.shape[0])[1]
    lines = router_line_layout(gate) if lines is None else lines
    return route_quant_small(x, gate, lines, bias, SCALE, cfg, num_valid_rows)


# ---------------------------------------------------------------- the whole layer


def _logical_reference(lg, x, n):
    """fp32 routed (GEMM1, SwiGLU-OAI, MXFP4 requant, GEMM2, top-k weight) + shared (MXFP8) output from the logical
    tensors: each weight row scaled by its own [row, K / 32] e8m0 scale. The routes and the input codes are the
    router's (checked against torch below)."""
    (xq, xs), (q8, s8), wt, ids = _route(x, lg["gate"], lg["bias"])
    x4, x8 = _deq4(xq, xs), _deq8(q8, s8)
    # the codes decode to the rows they quantize (FP4 / FP8 rounding)
    assert _rel(x4, x.float()) < 0.3 and _rel(x8, x.float()) < 0.05
    out = torch.zeros((n, H), device=dev)
    for e in ids.unique().tolist():
        tok, slot = (ids == e).nonzero(as_tuple=True)
        w13 = _deq4(lg["w1"][e], lg["w1_scale"][e])  # (2I, H): gate rows, up rows
        h = _fp4_quant_dequant(_swiglu(x4[tok] @ w13[:I].T, x4[tok] @ w13[I:].T))
        y = h @ _deq4(lg["w2"][e], lg["w2_scale"][e]).T
        out.index_put_((tok,), y * wt[tok, slot].unsqueeze(-1), accumulate=True)
    s13 = _deq8(lg["shared_w1"], lg["shared_w1_scale"].view(torch.uint8))
    h8 = _fp8_quant_dequant(_swiglu(x8 @ s13[:I].T, x8 @ s13[I:].T))
    return out + h8 @ _deq8(lg["shared_w2"], lg["shared_w2_scale"].view(torch.uint8)).T


@pytest.mark.parametrize("n", [8, 16, 64, 128])
def test_matches_logical_reference(n):
    """End to end against an independent fp32 model (no chain layout code on the reference side); the scales flat
    or viewed are the same operands."""
    chain.clear_small_cache()
    lg = _logical_layer(11 + n)
    x = _x(n, 77)
    ref = _logical_reference(lg, x, n)
    assert 0.05 < ref.pow(2).mean().sqrt() < 500, ref.pow(2).mean().sqrt()
    w1, w1_scale, w2, w2_scale = _routed(lg)
    assert MegaMoeTP.small_ok(n)
    got = MegaMoeTP.forward_small(x, w1, w1_scale, w2, w2_scale, _small(lg), SCALE)
    assert got.dtype == torch.bfloat16 and got.shape == (n, H)
    print(f"n={n}: rel err {_rel(got, ref):.4f}, worst row {_rel_rows(got, ref):.4f}")
    _check_close(got, ref, "e2e")  # batch norm, worst row, worst element
    flat = MegaMoeTP.forward_small(
        x, w1, w1_scale.reshape(-1), w2, w2_scale.reshape(-1), _small(lg), SCALE
    )
    assert torch.equal(flat, got)


def test_every_tuned_row_runs(layer):
    """Every row count of the window has a tuned row whose launches run (a config the chain declines would make
    ``forward_small`` raise for those rows) and give finite rows."""
    _, routed, small = layer
    x = _x(SMALL_ROWS[1])
    for n in range(SMALL_ROWS[0], SMALL_ROWS[1] + 1):
        ecfg, rcfg = small_cfg(n)
        assert MegaMoeTP.small_ok(n) and rcfg.fits(n), (n, ecfg, rcfg)
        out = MegaMoeTP.forward_small(x[:n].contiguous(), *routed, small, SCALE)
        assert out.shape == (n, H) and torch.isfinite(out.float()).all(), n
    assert not MegaMoeTP.small_ok(SMALL_ROWS[0] - 1)
    assert not MegaMoeTP.small_ok(SMALL_ROWS[1] + 1)


# ---------------------------------------------------------------- router


def _router_inputs(n, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    w = (torch.randn(E, H, device=dev, generator=g) * 0.05).float().contiguous()
    bias = (torch.randn(E, device=dev, generator=g) * 0.1).float()
    x = torch.randn(n, H, device=dev, dtype=torch.bfloat16, generator=g)
    return x, w, bias


def _check_partials(p, x, w):
    """Slot ``s`` holds the product over K chunk ``s`` (the fixed split-K order fixes the downstream fp32 sum and
    so the top-k ids: permuted slots fail here although their sum is unchanged)."""
    kc = H // p.shape[1]
    xd, wd = x.double(), w.double()
    for s in range(p.shape[1]):
        ref = xd[:, s * kc : (s + 1) * kc] @ wd[:, s * kc : (s + 1) * kc].T
        torch.testing.assert_close(p[:, s].double(), ref, rtol=1e-4, atol=1e-5)


def _check_quant(x, q4, s4, q8, s8):
    """Both input quants against torch: the scales exactly, the codes by their dequantization error bound."""
    xf, n = x.float(), x.shape[0]
    amax = xf.view(n, H // G, G).abs().amax(-1)
    assert torch.equal(s8, _e8m0_fp8_ref(amax).to(torch.uint8))
    assert torch.equal(s4, _e8m0_fp4_ref(amax).to(torch.uint8))
    scale8, scale4 = (_e8m0(s).repeat_interleave(G, 1) for s in (s8, s4))
    # e4m3: relative error <= 2^-4 (3 mantissa bits), plus the subnormal step 2^-9 * scale
    assert ((_deq8(q8, s8) - xf).abs() <= xf.abs() / 16 + scale8 * 2**-9).all()
    # e2m1: neighbouring codes are at most 2 apart (4 -> 6), and amax / scale < 8 saturates at 6
    assert ((_deq4(q4, s4) - xf).abs() <= 2 * scale4).all()
    # no row is lost: every row reconstructs
    assert ((_deq8(q8, s8) - xf).norm(dim=1) / xf.norm(dim=1)).max() < 0.05
    assert ((_deq4(q4, s4) - xf).norm(dim=1) / xf.norm(dim=1)).max() < 0.25


@pytest.mark.parametrize("n", [8, 16, 32, 64, 128])
def test_router_partials_are_the_k_chunks(n):
    """The router GEMM launch of each tuned row, issued alone as the chain compiles it (``direct`` at 8 / 16 rows,
    ``nblocks`` at 32, ``nblocks`` with the quant workgroups at 64 / 128): the partials are the K chunks, and the
    quant workgroups sharing the launch match torch."""
    x, w, _ = _router_inputs(n, 100 + n)
    cfg, wl = small_cfg(n)[1], router_line_layout(w)
    p = torch.empty((n, cfg.split_k, E), dtype=torch.float32, device=dev)
    quant = [
        torch.empty((n, k), dtype=torch.uint8, device=dev)
        for k in (H // 2, H // G, H, H // G)
    ]
    if cfg.kind == "direct":
        exe = compile_router_direct(cfg.split_k, cfg.block_k, (n + 15) // 16)
        args = (x.data_ptr(), wl.data_ptr(), p.data_ptr(), n, x.stride(0))
    else:
        exe = compile_router_nblocks(
            cfg.split_k, cfg.block_k, cfg.waves, cfg.nbw, cfg.quant, False
        )
        outs = [t.data_ptr() if cfg.quant else 0 for t in quant]
        args = (x.data_ptr(), w.data_ptr(), p.data_ptr(), n, x.stride(0), *outs, 0)
    chain._launch(exe, x.device, *args)  # (nblocks: no pad-row bound)
    torch.cuda.synchronize()
    _check_partials(p, x, w)
    if cfg.quant:
        _check_quant(x, *quant)


@pytest.mark.parametrize("n", [8, 9, 16, 17, 32, 33, 64, 65, 100, 128])
def test_route_quant_small_matches_torch(n):
    x, w, bias = _router_inputs(n, n)
    (q4, s4), (q8, s8), wt, ids = _route(x, w, bias)
    sig = torch.sigmoid(x.double() @ w.double().T)
    ref_ids = torch.topk(sig + bias.double(), TOPK, dim=1).indices
    assert ids.dtype == torch.int32
    assert torch.equal(ids.long().sort(1).values, ref_ids.sort(1).values)
    sel = sig.gather(1, ids.long())
    ref_wt = sel / sel.sum(1, keepdim=True) * SCALE
    torch.testing.assert_close(wt.double(), ref_wt, rtol=1e-4, atol=1e-6)
    _check_quant(x, q4, s4, q8, s8)


@pytest.mark.parametrize("n", [8, 32, 64, 128])
def test_underflowed_scores_give_zero_weights(n):
    """Logits of -96 underflow every sigmoid to 0: the renorm divides by the floor (topk_gating's RENORM_SUM_FLOOR),
    so the weights are zero, not inf / NaN."""
    x = torch.ones(n, H, device=dev, dtype=torch.bfloat16)
    w = torch.full((E, H), -1.0 / 64, device=dev, dtype=torch.float32)
    wt, ids = _route(x, w, torch.zeros(E, device=dev))[2:]
    assert torch.isfinite(wt).all() and (wt == 0).all()
    assert ((ids >= 0) & (ids < E)).all()


# ---------------------------------------------------------------- pad rows


@pytest.mark.parametrize("n", [8, 32, 64, 128])
def test_router_pad_rows_follow_num_valid_rows_across_graph_replays(n):
    """``num_valid_rows`` is read on the device: a captured CUDA graph follows its value at replay time, and the
    rows from it on (stale values, NaN / Inf included: the loads are masked by a select) give bit for bit the
    outputs of zeroed rows."""
    x, w, bias = _router_inputs(n, 5)
    flat = lambda r: (*r[0], *r[1], r[2], r[3])
    same = lambda a, b: all(torch.equal(g, r) for g, r in zip(flat(a), flat(b)))
    buf, wl = x.clone(), router_line_layout(w)
    nv = torch.tensor([n], dtype=torch.int32, device=dev)
    _route(buf, w, bias, nv, wl)  # compile outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = _route(buf, w, bias, nv, wl)
    for valid, fill in ((n - 3, float("nan")), (1, float("inf")), (n, 0.0), (5, 1e4)):
        clean = x.clone()
        clean[valid:] = 0
        nv.fill_(valid)
        buf.copy_(x)
        buf[valid:] = fill
        graph.replay()
        torch.cuda.synchronize()
        assert same(got, _route(clean, w, bias)), valid
    # a strided one-element count (int64, stride 2) is read in place, like a contiguous one
    strided = torch.tensor([n - 3, 0], dtype=torch.int64, device=dev)[::2]
    clean = x.clone()
    clean[n - 3 :] = 0
    assert same(_route(x, w, bias, strided), _route(clean, w, bias))
    for bad in (nv.cpu(), torch.tensor([n, n], dtype=torch.int32, device=dev), n):
        assert _route(x, w, bias, bad) is None


@pytest.mark.parametrize("n,valid", [(8, 5), (16, 16), (40, 33), (128, 1)])
def test_num_valid_rows_masks_the_pad_rows(layer, n, valid):
    """Pad rows (stale values, a NaN and an Inf included) are not read and come back as zeros; the valid rows are
    bit for bit those of the zero-padded input. The count is read on the device (int32 or int64).
    """
    _, routed, small = layer
    x = _x(n)
    clean, dirty = x.clone(), x.clone()
    clean[valid:] = 0
    if valid < n:
        dirty[valid:] = dirty[valid:] * 50 + 7
        dirty[valid, 7], dirty[-1, 9] = float("nan"), float("inf")
    want = MegaMoeTP.forward_small(clean, *routed, small, SCALE)
    assert (want[valid:] == 0).all()
    for dtype in (torch.int32, torch.int64):
        nv = torch.tensor([valid], dtype=dtype, device=dev)
        got = MegaMoeTP.forward_small(dirty, *routed, small, SCALE, num_valid_rows=nv)
        assert torch.equal(got, want)
    with pytest.raises(ValueError):  # a host int cannot follow a CUDA-graph replay
        MegaMoeTP.forward_small(x, *routed, small, SCALE, num_valid_rows=valid)


def test_forward_small_in_a_cuda_graph_follows_num_valid_rows(layer):
    """The whole chain captured after an eager warm-up: replays follow the device-side row count and ignore
    dirty pad rows, bit for bit the eager result of the zero-padded input."""
    _, routed, small = layer
    n = 64
    x = _x(n)
    buf = x.clone()
    nv = torch.tensor([n], dtype=torch.int32, device=dev)
    MegaMoeTP.forward_small(buf, *routed, small, SCALE, num_valid_rows=nv)  # warm-up
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = MegaMoeTP.forward_small(buf, *routed, small, SCALE, num_valid_rows=nv)
    for valid, fill in ((n - 3, float("nan")), (1, 1e4), (n, 0.0), (17, float("inf"))):
        clean = x.clone()
        clean[valid:] = 0
        nv.fill_(valid)
        buf.copy_(x)
        buf[valid:] = fill
        graph.replay()
        torch.cuda.synchronize()
        want = MegaMoeTP.forward_small(clean, *routed, small, SCALE)
        assert torch.equal(got, want), valid


# ---------------------------------------------------------------- expert GEMM pair


def _rand_bytes(shape, g):
    return torch.randint(0, 256, shape, generator=g, dtype=torch.uint8).to(dev)


def _f8(shape, g, std):
    """e4m3 bytes of N(0, std) values."""
    return (torch.randn(shape, generator=g) * std).to(FP8).view(torch.uint8).to(dev)


def _pack_fp4(w, tiles_k):
    """(..., N, K/2) logical MXFP4 bytes -> kernel layout [N/16][kstep][q16][l16][16 B] (``tiles_k`` = K bytes / 64)."""
    *lead, n, _ = w.shape
    w = w.reshape(*lead, n // 16, 16, tiles_k, 4, 16)
    nl = len(lead)
    perm = tuple(range(nl)) + tuple(nl + i for i in (0, 2, 3, 1, 4))
    return w.permute(*perm).contiguous()


def _pack_fp8(w):
    """(N, K) logical MXFP8 bytes -> kernel layout [N/16][kstep][half][q16][l16][16 B]."""
    n, k = w.shape
    w = w.reshape(n // 16, 16, k // 128, 2, 4, 16)
    return w.permute(0, 2, 3, 4, 1, 5).contiguous()


def _build(n, g):
    """Logical operands and the kernel-layout tensors packed from them. Weight scales are constant per expert (the
    scale layouts inside an expert are covered by the logical reference above); the activation scales vary per row
    and K group. The routed w13 is packed in the preshuffled ``[E, 2, I/16, block]`` layout.
    """
    # magnitudes chosen so gate/up pre-activations are O(1): the SwiGLU clamp stays rare
    xq = _rand_bytes((n, H // 2), g)
    xs = torch.randint(122, 125, (n, H // 32), generator=g, dtype=torch.uint8).to(dev)
    q8 = _f8((n, H), g, 0.15)
    s8 = torch.randint(125, 128, (n, H // 32), generator=g, dtype=torch.uint8).to(dev)
    w13 = _rand_bytes((E, 2, I, H // 2), g)  # [gate rows, up rows] per expert
    w2 = _rand_bytes((E, H, I // 2), g)
    e13 = torch.randint(121, 124, (E,), generator=g, dtype=torch.uint8)
    e2 = torch.randint(121, 124, (E,), generator=g, dtype=torch.uint8)
    sw13, sw2 = _f8((2 * I, H), g, 0.15), _f8((H, I), g, 0.15)
    packed = (
        _pack_fp4(w13, H // 128).view(-1),  # (E, 2, I/16, 48, 4, 16, 16)
        e13.repeat_interleave(I * H // 16).to(dev),
        _pack_fp4(w2, I // 128).view(-1),
        e2.repeat_interleave(H * I // 32).to(dev),
    )
    shared = (
        _pack_fp8(sw13).view(-1),
        torch.full((I * (H // 16),), 127, dtype=torch.uint8, device=dev),
        _pack_fp8(sw2).view(-1),
        torch.full((H * (I // 32),), 127, dtype=torch.uint8, device=dev),
    )
    ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(n)])
    ids = ids.to(torch.int32).to(dev)
    wt = torch.rand((n, TOPK), generator=g).to(dev)
    logical = (xq, xs, q8, s8, w13, e13.to(dev), w2, e2.to(dev), sw13, sw2)
    return logical, (xq, xs, q8, s8, packed, shared, ids, wt)


def _reference(n, logical, ids, wt):
    """fp32 routed + shared expert outputs from the logical operands."""
    xq, xs, q8, s8, w13, e13, w2, e2, sw13, sw2 = logical
    x, x8 = _deq4(xq, xs), _deq8(q8, s8)
    slots = torch.zeros((n, TOPK, H), device=x.device)
    for e in ids.unique().tolist():
        if not 0 <= e < E:  # a dropped route: its slot stays zero
            continue
        tok, slot = (ids == e).nonzero(as_tuple=True)
        wg = _fp4_to_f32(w13[e]) * _e8m0(e13[e])  # (2, I, H)
        h = _fp4_quant_dequant(_swiglu(x[tok] @ wg[0].T, x[tok] @ wg[1].T))
        w2e = _fp4_to_f32(w2[e]) * _e8m0(e2[e])  # (H, I)
        slots[tok, slot] = (h @ w2e.T) * wt[tok, slot].unsqueeze(-1)
    w13s = sw13.view(FP8).float()
    h8 = _fp8_quant_dequant(_swiglu(x8 @ w13s[:I].T, x8 @ w13s[I:].T))
    return slots, h8 @ sw2.view(FP8).float().T


def _expert_gemms(n, args):
    out = chain.expert_gemms(chain.get_plan(n, small_cfg(n)[0]), *args)
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("n", [8, 16, 24, 64, 97, 128])
def test_expert_gemms_match_torch(n):
    logical, args = _build(n, torch.Generator().manual_seed(4321 + n))
    out, sh_out = _expert_gemms(n, args)
    ref, ref_sh = _reference(n, logical, args[-2], args[-1])
    # non-degenerate: outputs of O(1) size, not an all-clamped or all-zero case
    assert 0.05 < ref.pow(2).mean().sqrt() < 500, ref.pow(2).mean().sqrt()
    assert 0.05 < ref_sh.pow(2).mean().sqrt() < 500, ref_sh.pow(2).mean().sqrt()
    # batch norm, per token (localized corruption of one row: a missing store, a wrong row / scale offset, is not
    # diluted) and per element
    _check_close(out, ref, "routed")
    _check_close(sh_out, ref_sh, "shared")


@pytest.mark.parametrize("case", ["all_dropped", "mixed"])
def test_expert_gemms_dropped_routes(case):
    """Ids outside [0, E) (dropped routes) are ignored: the valid slots and the shared expert are unaffected. The
    dropped slots' rows are not written (the caller's reduction masks them)."""
    n = 16
    logical, args = _build(n, torch.Generator().manual_seed(99))
    ids, wt = args[-2], args[-1]
    if case == "all_dropped":
        ids.fill_(-1)
    else:
        ids[:, 1] = -1
        ids[0, :] = E
        ids[3, 2] = 2**20
    valid = (ids >= 0) & (ids < E)
    ref, ref_sh = _reference(n, logical, ids, wt)
    out, sh_out = _expert_gemms(n, args)
    if valid.any():
        assert _rel(out[valid], ref[valid]) < TOL
        assert _elem_err(out[valid], ref[valid], "routed") <= TOL_ELEM
    assert _rel(sh_out, ref_sh) < TOL
    assert _elem_err(sh_out, ref_sh, "shared") <= TOL_ELEM


# ---------------------------------------------------------------- validation


def _retag(t, **tags):
    """A new tensor object over the same storage carrying ``is_shuffled`` and ``tags``."""
    v = t.view(t.shape)
    v.is_shuffled = True
    for k, val in tags.items():
        setattr(v, k, val)
    return v


def test_rows_outside_the_window_raise(layer):
    _, routed, small = layer
    for n in (1, 7, 129):
        assert not MegaMoeTP.small_ok(n)
        with pytest.raises(ValueError, match="rows"):
            MegaMoeTP.forward_small(_x(n), *routed, small)


def test_conflicting_layout_tags_raise(layer):
    """``is_shuffled`` alone does not name the layout: a tag of ``aiter.ops.shuffle`` for another shuffle tile, an
    interleaved gate / up order or a re-laid scale is refused, not read as the (16, 16) separated layout.
    """
    _, routed, small = layer
    for pos, tags in (
        (0, {"aiter_shuffle_layout": (32, 16)}),
        (0, {"gate_up_interleave": True}),
        (2, {"aiter_shuffle_is_guinterleave": True}),
        (2, {"a8w4_gfx942_layout": True}),
        (1, {"gate_up_interleave": True}),
        (3, {"gate_up_interleave": True}),
        (1, {"a8w4_gfx942_layout": True}),
        (3, {"a8w4_gfx942_layout": True}),
    ):
        bad = list(routed)
        bad[pos] = _retag(routed[pos], **tags)
        name = ("w1", "w1_scale", "w2", "w2_scale")[pos]
        with pytest.raises(ValueError, match=name):
            MegaMoeTP.forward_small(_x(16), *bad, small)
    # the tags ``shuffle_weight(w, (16, 16))`` sets (the fixture's weights carry them) are the served layout
    assert routed[0].aiter_shuffle_layout == (16, 16)


def test_wrong_operands_raise(layer):
    """An operand of the right byte count in another encoding, shape or place is refused, not reinterpreted."""
    lg, (w1, s1, w2, s2), small = layer
    x = _x(16)
    plain = w1.view(w1.shape)  # no is_shuffled marker
    as_fp8 = _retag(w2.view(torch.uint8).view(FP8))  # FP8 bytes are not packed FP4
    bad_calls = [
        (x.float(), w1, s1, w2, s2, small),
        (x[:, : H // 2], w1, s1, w2, s2, small),
        (torch.cat([x, x], 1)[:, :H], w1, s1, w2, s2, small),  # rows not contiguous
        (x, plain, s1, w2, s2, small),
        (x, w1, s1, as_fp8, s2, small),
        (x, w1, s1.view(torch.uint8).view(FP8), w2, s2, small),  # E4M3 is not E8M0
        (x, w1, s1.reshape(-1)[:-32], w2, s2, small),
        (x, w1, s1, w2, None, small),
        (x, w1, s1, _retag(w2.cpu()), s2, small),
        (x, w1, s1, w2, s2, None),
        (x, w1, s1, w2, s2, {k: v for k, v in small.items() if k != "gate"}),
        (
            x,
            w1,
            s1,
            w2,
            s2,
            dict(small, sw1=small["sw1"][:-16]),
        ),  # a short shared weight
        (x.cpu(), w1, s1, w2, s2, small),
    ]
    for args in bad_calls:
        with pytest.raises(ValueError):
            MegaMoeTP.forward_small(*args)
    # small_weights: None for another shape, ValueError for another encoding of the right shape
    assert _small(lg, gate=lg["gate"][:64].contiguous()) is None
    assert _small(lg, shared_w2=lg["shared_w2"][:, : I // 2].contiguous()) is None
    assert _small(lg, shared_w1=lg["shared_w1"].cpu()) is None
    with pytest.raises(ValueError):
        _small(lg, shared_w1=lg["shared_w1"].view(torch.float8_e5m2))
    with pytest.raises(ValueError):
        _small(lg, shared_w1_scale=lg["shared_w1_scale"].view(FP8))
    with pytest.raises(ValueError):
        _small(lg, bias=lg["bias"].long())
    # an operand that already went through aiter.ops.shuffle would be shuffled twice
    for name in ("shared_w1", "shared_w2"):
        with pytest.raises(ValueError):
            _small(lg, **{name: shuffle_weight(lg[name].view(FP8), layout=(16, 16))})


def test_a_device_without_tuned_rows_is_not_served(layer, monkeypatch):
    """No row of the tuned table for the device's gfx / cu_num: ``small_weights`` None and ``small_ok`` False
    (the caller keeps its other path), never an exception."""
    lg, _, _ = layer
    monkeypatch.setattr(
        chain, "device_key", lambda device=None: {"gfx": "gfx950", "cu_num": 1}
    )
    chain._tuned.cache_clear()
    try:
        assert not any(MegaMoeTP.small_ok(n) for n in (8, 16, 64, 128))
        assert _small(lg) is None
    finally:
        monkeypatch.undo()
        chain._tuned.cache_clear()
    assert MegaMoeTP.small_ok(64)


def test_the_tuned_rows_are_keyed_by_the_live_gpu_arch(layer, monkeypatch):
    """The table is looked up with the live device's arch: a build whose target arch (``get_gfx()``, what
    ``device_key`` reports) is another one still serves the chain on a gfx950."""
    lg, _, _ = layer
    real = chain.device_key
    monkeypatch.setattr(
        chain, "device_key", lambda device=None: {**real(device), "gfx": "gfx942"}
    )
    chain._tuned.cache_clear()
    try:
        assert MegaMoeTP.small_ok(64)
        assert _small(lg) is not None
    finally:
        monkeypatch.undo()
        chain._tuned.cache_clear()


# ---------------------------------------------------------------- latency (opt-in)


@pytest.mark.skipif(
    os.environ.get("AITER_SMALL_M_BENCH") != "1", reason="opt-in: AITER_SMALL_M_BENCH=1"
)
def test_forward_small_bench(layer):
    """Measurement aid, no timing assertion: the wall time of a CUDA-graph replay of the whole chain per row count
    (200 replays between two synchronizes, 5 repeats)."""
    _, routed, small = layer
    for n in (8, 16, 32, 64, 128):
        x = _x(n)
        nv = torch.tensor([n], dtype=torch.int32, device=dev)
        for _ in range(3):  # eager warm-up (compiles, fills the caches)
            MegaMoeTP.forward_small(x, *routed, small, SCALE, num_valid_rows=nv)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = MegaMoeTP.forward_small(x, *routed, small, SCALE, num_valid_rows=nv)
        us = []
        for _ in range(6):  # the first repeat is a warm-up
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(200):
                graph.replay()
            torch.cuda.synchronize()
            us.append((time.perf_counter() - t0) * 1e6 / 200)
        us = sorted(us[1:])
        assert out.shape == (n, H)
        print(
            f"SMALL_M_BENCH rows={n} us_per_call={us[0]:.1f} median={us[2]:.1f}",
            flush=True,
        )
