# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Kernels of MegaMoeTP's small-M chain (``kernels/mega_moe_tp/decode_*``; E128 top-4, H6144 / I768) against
independent torch references, with the launch configs of the tuned table (``decode_small.small_cfg``):

* router: the split-K partials are each K chunk's product, the routes / weights / MXFP4 + MXFP8 input quant of
  ``route_quant_small`` match torch, every table row runs for every row count it serves;
* experts: ``decode_expert_gemms`` (routed GEMM1 + SwiGLU-OAI + MXFP4 requant + GEMM2 + top-k weight, shared MXFP8
  expert) against fp32 torch on logical operands packed with plain ``view`` / ``permute``; dropped routes; the
  in-place preshuffled w13 layout is bit-identical to the interleaved one;
* ``decode_id_routing``: the canonical 16-row expert blocks GEMM1 builds from ``topk_ids``.

Single GPU, gfx950. CI runs this file through pytest (``.github/scripts/aiter_test.sh``).
"""

import dataclasses
import os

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

import flydsl.compiler as flyc
import flydsl.expr as fx

from aiter.ops.flydsl.kernels.mega_moe_tp import decode_expert_gemms as D
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_id_routing import (
    WAVE_BYTES,
    wave_block_rows,
    wave_expert,
)
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_chain import route_quant_small
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_common import run_on_device
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_gemm import (
    router_gemm_partials,
    router_line_layout,
)
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_small import SMALL_ROWS, small_cfg
from aiter.ops.flydsl.kernels.mega_moe_tp.decode_tile_primitives import (
    id_pairs_for,
    max_sorted_rows,
)

H, I, E, TOPK, SCALE, G = 6144, 768, 128, 4, 2.0, 32  # G: values per quant group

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

# ---------------------------------------------------------------- torch references (also used by the entry test)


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
    q = (yg / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * s).view_as(y)


def _swiglu(g, u):
    """SwiGLU-OAI: clamp(g, max=7), clamp(u, -7, 7), g * sigmoid(1.702 g) * (u + 1)."""
    g = g.clamp(max=7.0)
    u = u.clamp(-7.0, 7.0)
    return g * torch.sigmoid(1.702 * g) * (u + 1.0)


def _deq4(q, s):
    return _fp4_to_f32(q) * _e8m0(s).repeat_interleave(G, dim=-1)


def _deq8(q, s):
    return q.view(torch.float8_e4m3fn).float() * _e8m0(s).repeat_interleave(G, dim=-1)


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


# ---------------------------------------------------------------- router


def _router_inputs(n, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(E, H, device="cuda", generator=g) * 0.05).float().contiguous()
    bias = (torch.randn(E, device="cuda", generator=g) * 0.1).float()
    x = torch.randn(n, H, device="cuda", dtype=torch.bfloat16, generator=g)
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


def test_table_rows_run_for_every_row_count():
    """Each table entry is a legal tiling and a router config ``route_quant_small`` accepts for every row count of
    its bucket (a config the chain declines would make ``forward_small`` raise for those rows).
    """
    x, w, bias = _router_inputs(SMALL_ROWS[1], 3)
    wl = router_line_layout(w)
    for n in range(SMALL_ROWS[0], SMALL_ROWS[1] + 1):
        ecfg, rcfg = small_cfg(n)
        assert ecfg.legal() and rcfg.fits(n), (n, ecfg, rcfg)
        r = route_quant_small(x[:n], w, wl, bias, SCALE, rcfg)
        assert r is not None, (n, rcfg)
        ids = r[3]
        assert ids.shape == (n, TOPK) and ((ids >= 0) & (ids < E)).all(), n
    torch.cuda.synchronize()


@pytest.mark.parametrize("n", [8, 9, 16, 17, 32, 33, 64, 65, 100, 128])
def test_route_quant_small_matches_torch(n):
    x, w, bias = _router_inputs(n, n)
    r = route_quant_small(x, w, router_line_layout(w), bias, SCALE, small_cfg(n)[1])
    (q4, s4), (q8, s8), wt, ids = r
    sig = torch.sigmoid(x.double() @ w.double().T)
    ref_ids = torch.topk(sig + bias.double(), TOPK, dim=1).indices
    assert ids.dtype == torch.int32
    assert torch.equal(ids.long().sort(1).values, ref_ids.sort(1).values)
    sel = sig.gather(1, ids.long())
    ref_wt = sel / sel.sum(1, keepdim=True) * SCALE
    torch.testing.assert_close(wt.double(), ref_wt, rtol=1e-4, atol=1e-6)
    _check_quant(x, q4, s4, q8, s8)


@pytest.mark.parametrize("pad", [0, 32])
@pytest.mark.parametrize("n", [8, 13, 16, 17, 24, 32])
def test_router_partials_are_the_k_chunks(n, pad):
    """The partials-only router launch (``direct`` to 16 rows, ``nblocks`` to 32), also on the first H columns of
    a [n, H + pad] buffer (the row stride must reach the kernel)."""
    x, w, _ = _router_inputs(n, 100 + n)
    cfg = small_cfg(n)[1]
    assert cfg.quant == 0
    xp = torch.randn(n, H + pad, device="cuda", dtype=torch.bfloat16)
    xp[:, :H] = x
    p = router_gemm_partials(xp[:, :H], w, router_line_layout(w), cfg)
    assert p.shape == (n, cfg.split_k, E)
    _check_partials(p, x, w)


@pytest.mark.parametrize("pad", [0, 32])
@pytest.mark.parametrize("n", [33, 58, 64, 65, 128])
def test_router_launch_with_input_quant(n, pad):
    """The ``nblocks`` launch with the quant workgroups, as the chain issues it for 33-128 rows: the partials are
    still the K chunks (the extra workgroups share the launch) and both quants match torch.
    """
    from aiter.ops.flydsl.kernels.mega_moe_tp.decode_router_gemm_nblocks import (
        _get_kernel,
    )

    x, w, _ = _router_inputs(n, 5)
    cfg = small_cfg(n)[1]
    assert cfg.kind == "nblocks" and cfg.quant != 0
    xp = torch.randn(n, H + pad, device="cuda", dtype=torch.bfloat16)
    xp[:, :H] = x
    p = torch.empty((n, cfg.split_k, E), dtype=torch.float32, device="cuda")
    q4, s4, q8, s8 = (
        torch.empty((n, k), dtype=torch.uint8, device="cuda")
        for k in (H // 2, H // G, H, H // G)
    )
    exe = _get_kernel(
        cfg.split_k, cfg.block_k, cfg.waves, cfg.nbw, cfg.quant, cfg.x_direct, True
    )
    ptrs = (t.data_ptr() for t in (xp, w, p))
    outs = (t.data_ptr() for t in (q4, s4, q8, s8))
    run_on_device(exe, x.device, *ptrs, n, xp.stride(0), *outs, 0)  # no pad-row bound
    _check_partials(p, x, w)
    _check_quant(x, q4, s4, q8, s8)


@pytest.mark.parametrize("n", [8, 32, 64, 128])
def test_pad_rows_follow_num_valid_rows_across_graph_replays(n):
    """``num_valid_rows`` is read on the device: a captured CUDA graph follows its value at replay time, and the
    rows from it on (stale values, NaN / Inf included: the loads are masked by a select) give bit for bit the
    outputs of zeroed rows."""
    x, w, bias = _router_inputs(n, 5)
    wl, cfg = router_line_layout(w), small_cfg(n)[1]
    flat = lambda r: (*r[0], *r[1], r[2], r[3])
    buf = x.clone()
    nv = torch.tensor([n], dtype=torch.int32, device="cuda")
    route_quant_small(buf, w, wl, bias, SCALE, cfg, nv)  # compile outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = route_quant_small(buf, w, wl, bias, SCALE, cfg, nv)
    for valid, fill in ((n - 3, float("nan")), (1, float("inf")), (n, 0.0), (5, 1e4)):
        clean = x.clone()
        clean[valid:] = 0
        nv.fill_(valid)
        buf.copy_(x)
        buf[valid:] = fill
        graph.replay()
        torch.cuda.synchronize()
        want = route_quant_small(clean, w, wl, bias, SCALE, cfg)
        assert all(torch.equal(g, r) for g, r in zip(flat(got), flat(want))), valid
    # a strided one-element count (int64, stride 2) is read in place, like a contiguous one
    strided = torch.tensor([n - 3, 0], dtype=torch.int64, device="cuda")[::2]
    clean = x.clone()
    clean[n - 3 :] = 0
    got = route_quant_small(x, w, wl, bias, SCALE, cfg, strided)
    want = route_quant_small(clean, w, wl, bias, SCALE, cfg)
    assert all(torch.equal(g, r) for g, r in zip(flat(got), flat(want)))
    for bad in (nv.cpu(), torch.tensor([n, n], dtype=torch.int32, device="cuda"), n):
        assert route_quant_small(x, w, wl, bias, SCALE, cfg, bad) is None


@pytest.mark.parametrize("n", [8, 32, 64, 128])
def test_underflowed_scores_give_zero_weights(n):
    """Logits of -96 underflow every sigmoid to 0: the renorm divides by the floor (topk_gating's RENORM_SUM_FLOOR),
    so the weights are zero, not inf / NaN."""
    x = torch.ones(n, H, device="cuda", dtype=torch.bfloat16)
    w = torch.full((E, H), -1.0 / 64, device="cuda", dtype=torch.float32)
    bias = torch.zeros(E, device="cuda", dtype=torch.float32)
    r = route_quant_small(x, w, router_line_layout(w), bias, SCALE, small_cfg(n)[1])
    wt, ids = r[2], r[3]
    assert torch.isfinite(wt).all() and (wt == 0).all()
    assert ((ids >= 0) & (ids < E)).all()


def test_router_unsupported_inputs_return_none():
    x, w, bias = _router_inputs(8, 1)
    wl, cfg = router_line_layout(w), small_cfg(8)[1]
    route = lambda x_, w_=w, wl_=wl, b_=bias, c_=cfg: route_quant_small(
        x_, w_, wl_, b_, SCALE, c_
    )
    assert route(x[:0]) is None  # no rows
    assert route(x.float()) is None  # not bf16
    assert route(x[:1].expand(8, H)) is None  # stride 0
    padded = torch.randn(8, H + 32, device="cuda", dtype=torch.bfloat16)[:, :H]
    assert route(padded) is None  # rows not contiguous
    assert route(x, b_=bias[:1]) is None  # short bias
    assert route(x, b_=bias.cpu()) is None  # bias on the host
    assert route(x, w_=w.cpu()) is None
    assert route(x, wl_=None) is None  # the direct kernel needs the line layout
    assert route(x, wl_=wl.cpu()) is None
    big = torch.randn(32, H, device="cuda", dtype=torch.bfloat16)
    assert route(big) is None  # a direct config does not fit 32 rows
    # a direct config with nblocks-only fields set is not legal (it would reach the nblocks quant launch)
    assert not dataclasses.replace(cfg, quant=1).fits(8)
    assert route(x, c_=dataclasses.replace(cfg, quant=1)) is None
    assert router_gemm_partials(x, w, wl, small_cfg(64)[1]) is None  # quant config
    assert router_gemm_partials(x.cpu(), w.cpu(), wl.cpu(), cfg) is None


# ---------------------------------------------------------------- expert GEMM pair


def _rand_bytes(shape, g, dev):
    return torch.randint(0, 256, shape, generator=g, dtype=torch.uint8).to(dev)


def _f8(shape, g, dev, std):
    """e4m3 bytes of N(0, std) values."""
    x = torch.randn(shape, generator=g) * std
    return x.to(torch.float8_e4m3fn).view(torch.uint8).to(dev)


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
    return (
        w.reshape(n // 16, 16, k // 128, 2, 4, 16)
        .permute(0, 2, 3, 4, 1, 5)
        .contiguous()
    )


def _build(n, g, dev="cuda"):
    """Logical operands and the kernel-layout tensors packed from them. Weight scales are constant per expert (the
    scale layouts inside an expert are covered by the entry test's logical reference); the activation scales vary
    per row and K group. The routed w13 is packed in the preshuffled ``[E, 2, I/16, block]`` layout (``w13_split``).
    """
    # magnitudes chosen so gate/up pre-activations are O(1): the SwiGLU clamp stays rare
    xq = _rand_bytes((n, H // 2), g, dev)
    xs = torch.randint(122, 125, (n, H // 32), generator=g, dtype=torch.uint8).to(dev)
    q8 = _f8((n, H), g, dev, 0.15)
    s8 = torch.randint(125, 128, (n, H // 32), generator=g, dtype=torch.uint8).to(dev)
    w13 = _rand_bytes((E, 2, I, H // 2), g, dev)  # [gate rows, up rows] per expert
    w2 = _rand_bytes((E, H, I // 2), g, dev)
    e13 = torch.randint(121, 124, (E,), generator=g, dtype=torch.uint8)
    e2 = torch.randint(121, 124, (E,), generator=g, dtype=torch.uint8)
    sw13 = _f8((2 * I, H), g, dev, 0.15)
    sw2 = _f8((H, I), g, dev, 0.15)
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
    w13s = sw13.view(torch.float8_e4m3fn).float()
    h8 = _fp8_quant_dequant(_swiglu(x8 @ w13s[:I].T, x8 @ w13s[I:].T))
    return slots, h8 @ sw2.view(torch.float8_e4m3fn).float().T


def _plan(n, w13_split=True):
    return D.get_plan(n, small_cfg(n)[0].to_tiles(), w13_split=w13_split)


@pytest.mark.parametrize("n", [8, 16, 24, 64, 97, 128])
def test_expert_gemms_match_torch(n):
    logical, args = _build(n, torch.Generator().manual_seed(4321 + n))
    out, sh_out = D.decode_expert_gemms(_plan(n), *args)
    torch.cuda.synchronize()
    ref, ref_sh = _reference(n, logical, args[-2], args[-1])
    # non-degenerate: outputs of O(1) size, not an all-clamped or all-zero case
    assert 0.05 < ref.pow(2).mean().sqrt() < 500, ref.pow(2).mean().sqrt()
    assert 0.05 < ref_sh.pow(2).mean().sqrt() < 500, ref_sh.pow(2).mean().sqrt()
    err, err_sh = _rel(out, ref), _rel(sh_out, ref_sh)
    print(f"n={n}: routed rel err {err:.4f}, shared rel err {err_sh:.4f}")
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
    out, sh_out = D.decode_expert_gemms(_plan(n), *args)
    torch.cuda.synchronize()
    if valid.any():
        assert _rel(out[valid], ref[valid]) < TOL
        assert _elem_err(out[valid], ref[valid], "routed") <= TOL_ELEM
    assert _rel(sh_out, ref_sh) < TOL
    assert _elem_err(sh_out, ref_sh, "shared") <= TOL_ELEM


def test_expert_gemms_reject_bad_operands():
    """The launch binds its buffers from ``plan.n``: a mismatched operand must raise."""
    n = 8
    _, (xq, xs, q8, s8, w, shared, ids, wt) = _build(
        n, torch.Generator().manual_seed(1)
    )
    with pytest.raises(AssertionError):  # plan for 16 rows, operands for 8
        D.decode_expert_gemms(_plan(16), xq, xs, q8, s8, w, shared, ids, wt)
    wide = torch.zeros((n, H), dtype=torch.uint8, device="cuda")[:, ::2]
    with pytest.raises(AssertionError):
        D.decode_expert_gemms(_plan(n), wide, xs, q8, s8, w, shared, ids, wt)
    with pytest.raises(AssertionError):
        D.decode_expert_gemms(_plan(n), xq, xs, q8, s8, w, shared, ids.long(), wt)


@pytest.mark.parametrize("n", [8, 64, 128])
def test_expert_gemms_w13_layouts_are_bitwise_equal(n):
    """The routed w13 read in place in its preshuffled [E, 2, I/16, block] layout gives the same bits as the
    gate / up interleaved [E, I/16, 2, block] copy."""
    _, args = _build(n, torch.Generator().manual_seed(777 + n))
    xq, xs, q8, s8, (w13, s13, w2, s2), shared, ids, wt = args
    inter = w13.view(E, 2, I // 16, -1).transpose(1, 2).contiguous().view(-1)
    out_s, sh_s = D.decode_expert_gemms(_plan(n), *args)
    out, sh = D.decode_expert_gemms(
        _plan(n, False), xq, xs, q8, s8, (inter, s13, w2, s2), shared, ids, wt
    )
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), out_s.view(torch.int16))
    assert torch.equal(sh.view(torch.int16), sh_s.view(torch.int16))


# ---------------------------------------------------------------- in-kernel id routing
# A one-wave probe kernel runs ``wave_expert`` / ``wave_block_rows`` for every canonical block of a ``topk_ids``
# tensor and writes (expert, rank of the block's first row, block count, 16 packed rows) back. The oracle is plain
# Python on the same ids: experts in ascending order, each padded to a multiple of 16 rows, rows in (token, slot)
# pair order, padding rows = token ``m``.

# the most canonical blocks any decode row count can produce (m = 128)
NBLOCKS = max_sorted_rows(128, E, TOPK, 16) // 16
_PROBES = {}


def _make_probe(pairs):
    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, WAVE_BYTES, 16]

    @flyc.kernel(known_block_size=[64, 1, 1])
    def probe(IDS: fx.Tensor, OUT: fx.Tensor, m: fx.Int32):
        lane = fx.Int32(fx.thread_idx.x)
        block = fx.Int32(fx.block_idx.x)
        smem = fx.SharedAllocator().allocate(Shared).peek()
        hb = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        expert, first, total, vals = wave_expert(IDS, m, block, lane, hb, pairs)
        # OUT row of a block: [expert, first, total, 0, 16 packed rows]; -1 = block unused
        base = block * 20
        if block < total:
            packed = wave_block_rows(vals, expert, first, lane, hb)
            if lane < 16:
                OUT[base + 4 + lane] = packed
            if lane == 0:
                OUT[base] = expert
                OUT[base + 1] = first
                OUT[base + 2] = total
        if (block >= total) & (lane == 0):
            OUT[base + 2] = total

    @flyc.jit
    def launch(IDS: fx.Tensor, OUT: fx.Tensor, m: fx.Int32, stream: fx.Stream):
        probe(IDS, OUT, m).launch(grid=(NBLOCKS, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def _check_blocks(ids):
    m = ids.shape[0]
    pairs = id_pairs_for(m)
    if pairs not in _PROBES:
        _PROBES[pairs] = _make_probe(pairs)
    out = torch.full((NBLOCKS, 20), -1, dtype=torch.int32, device=ids.device)
    _PROBES[pairs](ids.contiguous(), out.view(-1), m, torch.cuda.current_stream())
    torch.cuda.synchronize()
    out = out.cpu()
    flat = ids.flatten().tolist()
    ref = []  # (expert, first, rows)
    for e in range(E):
        hits = [q for q, v in enumerate(flat) if v == e]
        for first in range(0, len(hits), 16):
            rows = [(q >> 2) | ((q & 3) << 24) for q in hits[first : first + 16]]
            ref.append((e, first, rows + [m] * (16 - len(rows))))
    for b, (e, first, rows) in enumerate(ref):
        got = out[b].tolist()
        assert got[2] == len(ref), (b, got[2], len(ref))
        assert (got[0], got[1]) == (e, first), (b, got[:2], (e, first))
        assert got[4:] == rows, (b, got[4:], rows)
    # past the last block the kernel only reports the block count
    for b in range(len(ref), out.shape[0]):
        assert out[b][2].item() == len(ref)


def _ids(kind, m, seed):
    g = torch.Generator().manual_seed(seed)
    if kind == "uniform":  # four distinct experts per token
        ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(m)])
        return ids.to(torch.int32)
    if kind == "skewed":  # a few hot experts take most of the pairs
        return torch.randint(0, 6, (m, TOPK), generator=g).to(torch.int32)
    # every token routes to the same four experts: >= 16 rows deep
    return torch.tensor([[0, 1, 2, 3]] * m, dtype=torch.int32)


@pytest.mark.parametrize("kind", ["uniform", "skewed", "one"])
@pytest.mark.parametrize("m", [8, 15, 16, 17, 32, 33, 64, 65, 97, 128])
def test_id_routing_canonical_blocks(m, kind):
    _check_blocks(_ids(kind, m, seed=m).cuda())


@pytest.mark.parametrize("m", [16, 64, 96])
def test_id_routing_ignores_ids_outside_the_expert_range(m):
    """Dropped-token markers (-1) and ids >= E must not reach the histogram: the oracle treats them as absent, and
    a stray write past a wave's scratch slice would corrupt its neighbour."""
    ids = _ids("uniform", m, seed=1000 + m)
    g = torch.Generator().manual_seed(m)
    bad = torch.rand(ids.shape, generator=g) < 0.2
    # ids 256 + r alias the wave's row table slot r (the padding value of a short block), 336+ lands past the
    # wave's scratch slice
    junk = torch.tensor(
        [-1, E, E + 8, 336, 1 << 20] + [256 + r for r in range(16)], dtype=torch.int32
    )
    ids[bad] = junk[torch.randint(0, junk.numel(), (int(bad.sum()),), generator=g)]
    _check_blocks(ids.cuda())
    # the pair capacity steps (16/32/64/96 rows -> 64/128/256/512 slots) keep the last token's pairs in range
    assert all(id_pairs_for(r) >= r * TOPK for r in (16, 17, 32, 33, 64, 65, 96, 128))
