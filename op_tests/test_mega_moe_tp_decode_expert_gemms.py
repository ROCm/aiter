# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Decode-shape MoE expert GEMM pair (``decode_expert_gemms``), E128 top4, H6144 / I768.

Checked on a gfx950 GPU:

* ``test_decode_expert_gemms_matches_torch``: an independent fp32 torch reference (no
  amd-kernels, no aiter kernel code). Operands are built from logical tensors and packed into
  the kernels' preshuffled byte layouts with plain ``view`` / ``permute``; the reference
  dequantizes them, runs the routed expert (GEMM1, SwiGLU-OAI, MXFP4 requant, GEMM2, top-k
  weight) and the shared expert (GEMM1, SwiGLU-OAI, MXFP8 requant, GEMM2) in fp32 and compares
  with the BF16 kernel outputs. The intermediate requantization and the fp32 summation order
  differ from the kernels' (a code on a rounding tie can flip), so the gate is a relative
  Frobenius norm: ``TOL``. Weight scales are constant per expert (a scale-layout permutation
  inside an expert is only covered by the bit-identical test below); the activation scales
  vary per row and K group.
"""

import pytest
import torch

pytest.importorskip("flydsl")
from aiter.jit.utils.chip_info import get_gfx_runtime

# a module-wide mark (not a module-level skip) keeps the tests collected on other GPUs, so the
# per-file pytest run reports skips instead of "no tests collected" (exit code 5)
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="needs a gfx950 GPU",
)

from aiter.ops.flydsl.kernels.mega_moe_tp import decode_expert_gemms as D

H, I, E, TOPK = 6144, 768, 128, 4

# Relative Frobenius error ||out - ref|| / ||ref|| allowed against the fp32 reference. Measured on
# gfx950 at 8..128 rows: 0.0016-0.0017 for both outputs (the BF16 output rounding, 2^-9 per
# element, dominates; the requantization codes agree with the kernels'). The gate is 6x above it
# and ~2 orders below the error of any layout, expert-offset or K-order mistake (O(1)).
TOL = 0.01
# worst single token (per-row Frobenius): rows carry fewer elements than the batch, so more rounding noise
TOL_ROW = 0.02

FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _rand_bytes(shape, g, dev):
    return torch.randint(0, 256, shape, generator=g, dtype=torch.uint8).to(dev)


def _f8(shape, g, dev, std):
    """e4m3 bytes of N(0, std) values."""
    x = torch.randn(shape, generator=g) * std
    return x.to(torch.float8_e4m3fn).view(torch.uint8).to(dev)


def _fp4_to_f32(codes):
    """(..., K/2) packed MXFP4 bytes (low nibble first) -> (..., K) fp32 values."""
    tab = torch.tensor(FP4_VALUES + tuple(-v for v in FP4_VALUES), device=codes.device)
    lo, hi = (codes & 15).long(), (codes >> 4).long()
    return torch.stack((tab[lo], tab[hi]), dim=-1).flatten(-2)


def _e8m0(e):
    return torch.ldexp(torch.ones_like(e, dtype=torch.float32), e.long() - 127)


def _fp4_quant_dequant(y):
    """The kernels' MXFP4 requantization contract, per 32 columns: e8m0 exponent
    ``(bits(amax) - 0xE00000) >> 23`` floored at 1 (amax / 2^(e-127) lands in (0, 7]), then
    round-to-nearest-even onto the e2m1 grid with saturation at 6."""
    yg = y.view(*y.shape[:-1], -1, 32)
    amax = yg.abs().amax(-1, keepdim=True)
    e = ((amax.view(torch.int32) - 0xE00000) >> 23).clamp(min=1)
    q = (yg / _e8m0(e)).abs().clamp(max=6.0)
    # ties go to the even code: 0.25->0, 0.75->1.0, 1.25->1.0, 1.75->2, 2.5->2, 3.5->4, 5->4
    edges = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=y.device)
    ties_up = torch.tensor([0, 1, 0, 1, 0, 1, 0], device=y.device, dtype=torch.bool)
    idx = torch.searchsorted(edges, q.contiguous())  # edges[idx - 1] < q <= edges[idx]
    at = idx.clamp(max=6)
    idx = idx + ((idx < 7) & (q == edges[at]) & ties_up[at]).long()
    grid = torch.tensor(FP4_VALUES, device=y.device)
    return (grid[idx] * torch.sign(yg) * _e8m0(e)).view_as(y)


def _fp8_quant_dequant(y):
    """MXFP8 requantization contract per 32 columns: e8m0 = ceil_pow2(amax / 448) floored at
    1, values / scale rounded to e4m3 (saturating)."""
    yg = y.view(*y.shape[:-1], -1, 32)
    amax = yg.abs().amax(-1, keepdim=True)
    u = (amax / 448.0).view(torch.int32)
    e = (u >> 23) & 255
    e = torch.where(((u & 0x7FFFFF) != 0) & (e < 255), e + 1, e).clamp(min=1)
    s = _e8m0(e)
    q = (yg / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * s).view_as(y)


def _swiglu(g, u):
    """SwiGLU-OAI: clamp(g, max=7), clamp(u, -7, 7), g * sigmoid(1.702 g) * (u + 1)."""
    g = g.clamp(max=7.0)
    u = u.clamp(-7.0, 7.0)
    return g * torch.sigmoid(1.702 * g) * (u + 1.0)


def _pack_fp4(w, tiles_k):
    """(..., N, K/2) logical MXFP4 bytes -> kernel layout [N/16][kstep][q16][l16][16 B]
    (``tiles_k`` = K bytes / 64)."""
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


def _build(n, dev, g):
    """Logical operands and the kernel-layout tensors packed from them."""
    # magnitudes chosen so gate/up pre-activations are O(1): the SwiGLU clamp stays rare
    x_e = torch.randint(122, 125, (n, H // 32), generator=g, dtype=torch.uint8)
    xq = _rand_bytes((n, H // 2), g, dev)
    xs = x_e.to(dev)
    q8 = _f8((n, H), g, dev, 0.15)
    s8 = torch.randint(125, 128, (n, H // 32), generator=g, dtype=torch.uint8).to(dev)

    w13 = _rand_bytes((E, 2, I, H // 2), g, dev)  # [gate rows, up rows] per expert
    w2 = _rand_bytes((E, H, I // 2), g, dev)
    e13 = torch.randint(121, 124, (E,), generator=g, dtype=torch.uint8)
    e2 = torch.randint(121, 124, (E,), generator=g, dtype=torch.uint8)
    sw13 = _f8((2 * I, H), g, dev, 0.15)
    sw2 = _f8((H, I), g, dev, 0.15)

    # kernel layouts: gate/up tiles interleave per 16 columns: [tile][gate, up]
    p13 = _pack_fp4(w13.view(E, 2, I, H // 2), H // 128)  # (E, 2, I/16, 48, 4, 16, 16)
    p13 = p13.permute(0, 2, 1, 3, 4, 5, 6).contiguous()
    packed = (
        p13.view(-1),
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
    ids = (
        torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(n)])
        .to(torch.int32)
        .to(dev)
    )
    wt = torch.rand((n, TOPK), generator=g).to(dev)
    logical = (xq, xs, q8, s8, w13, e13.to(dev), w2, e2.to(dev), sw13, sw2)
    return logical, (xq, xs, q8, s8, packed, shared, ids, wt)


def _reference(n, logical, ids, wt):
    """fp32 routed + shared expert outputs from the logical operands."""
    xq, xs, q8, s8, w13, e13, w2, e2, sw13, sw2 = logical
    x = _fp4_to_f32(xq) * _e8m0(xs).repeat_interleave(32, dim=-1)
    x8 = q8.view(torch.float8_e4m3fn).float() * _e8m0(s8).repeat_interleave(32, dim=-1)
    slots = torch.zeros((n, TOPK, H), device=x.device)
    for e in ids.unique().tolist():
        if not 0 <= e < E:  # a dropped route: its slot stays zero
            continue
        tok, slot = (ids == e).nonzero(as_tuple=True)
        wg = _fp4_to_f32(w13[e]) * _e8m0(e13[e])  # (2, I, H)
        gate, up = x[tok] @ wg[0].T, x[tok] @ wg[1].T
        h = _fp4_quant_dequant(_swiglu(gate, up))
        w2e = _fp4_to_f32(w2[e]) * _e8m0(e2[e])  # (H, I)
        slots[tok, slot] = (h @ w2e.T) * wt[tok, slot].unsqueeze(-1)
    w13s = sw13.view(torch.float8_e4m3fn).float()
    gate, up = x8 @ w13s[:I].T, x8 @ w13s[I:].T
    h8 = _fp8_quant_dequant(_swiglu(gate, up))
    shared = h8 @ sw2.view(torch.float8_e4m3fn).float().T
    return slots, shared


def _rel(out, ref):
    return ((out.float() - ref).norm() / ref.norm()).item()


def _rel_rows(out, ref):
    """Worst per-token relative error: a batch-wide norm lets a corrupted chunk of one token hide."""
    n = out.shape[0]
    d = (out.float() - ref).reshape(n, -1).norm(dim=1)
    return (d / ref.reshape(n, -1).norm(dim=1)).max().item()


@pytest.mark.parametrize("n", [8, 16, 24, 40, 64, 97, 128])
def test_decode_expert_gemms_matches_torch(n):
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(4321 + n)
    logical, args = _build(n, dev, g)
    plan = D.get_plan(n)
    out, sh_out = D.decode_expert_gemms(plan, *args)
    torch.cuda.synchronize()
    ids, wt = args[-2], args[-1]
    ref, ref_sh = _reference(n, logical, ids, wt)
    # non-degenerate: outputs of O(1) size, not an all-clamped or all-zero case
    assert 0.05 < ref.pow(2).mean().sqrt() < 500, ref.pow(2).mean().sqrt()
    assert 0.05 < ref_sh.pow(2).mean().sqrt() < 500, ref_sh.pow(2).mean().sqrt()
    err, err_sh = _rel(out, ref), _rel(sh_out, ref_sh)
    print(f"n={n}: routed rel err {err:.4f}, shared rel err {err_sh:.4f}")
    assert err < TOL, err
    assert err_sh < TOL, err_sh
    # per token: localized corruption of one row (a missing store, a wrong row / scale offset) is not diluted
    assert _rel_rows(out, ref) < TOL_ROW, _rel_rows(out, ref)
    assert _rel_rows(sh_out, ref_sh) < TOL_ROW, _rel_rows(sh_out, ref_sh)


@pytest.mark.parametrize("case", ["all_dropped", "mixed"])
def test_decode_expert_gemms_dropped_routes(case):
    """Ids outside [0, E) (dropped routes) are ignored: the valid slots and the shared expert are unaffected. The
    dropped slots' rows are not written (the caller's reduction masks them)."""
    n = 16
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(99)
    logical, args = _build(n, dev, g)
    ids, wt = args[-2], args[-1]
    if case == "all_dropped":
        ids.fill_(-1)
    else:
        ids[:, 1] = -1
        ids[0, :] = E
        ids[3, 2] = 2**20
    valid = (ids >= 0) & (ids < E)
    ref, ref_sh = _reference(n, logical, ids, wt)
    out, sh_out = D.decode_expert_gemms(D.get_plan(n), *args)
    torch.cuda.synchronize()
    if valid.any():
        assert _rel(out[valid], ref[valid]) < TOL
    assert _rel(sh_out, ref_sh) < TOL


def test_decode_expert_gemms_rejects_bad_operands():
    """The launch binds its buffers from ``plan.n``: a mismatched operand must raise."""
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(1)
    n = 8
    _, args = _build(n, dev, g)
    xq, xs, q8, s8, w, shared, ids, wt = args
    plan = D.get_plan(16)  # plan for 16 rows, operands for 8
    with pytest.raises(AssertionError):
        D.decode_expert_gemms(plan, xq, xs, q8, s8, w, shared, ids, wt)
    plan = D.get_plan(n)
    wide = torch.zeros((n, H), dtype=torch.uint8, device=dev)[:, ::2]
    with pytest.raises(AssertionError):
        D.decode_expert_gemms(plan, wide, xs, q8, s8, w, shared, ids, wt)
    with pytest.raises(AssertionError):
        D.decode_expert_gemms(plan, xq, xs, q8, s8, w, shared, ids.long(), wt)


@pytest.mark.parametrize("n", [8, 24, 64, 128])
def test_decode_expert_gemms_w13_split_layout_is_bitwise_equal(n):
    """The routed w13 read in place in its preshuffled [E, 2, I/16, block] layout gives the same bits as the
    gate / up interleaved copy."""
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(777 + n)
    _, args = _build(n, dev, g)
    xq, xs, q8, s8, packed, shared, ids, wt = args
    w13, s13, w2, s2 = packed
    split = (
        w13.view(E, I // 16, 2, -1).transpose(1, 2).contiguous().view(-1),
        s13,
        w2,
        s2,
    )
    out, sh = D.decode_expert_gemms(D.get_plan(n), *args)
    out_s, sh_s = D.decode_expert_gemms(
        D.get_plan(n, w13_split=True), xq, xs, q8, s8, split, shared, ids, wt
    )
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), out_s.view(torch.int16))
    assert torch.equal(sh.view(torch.int16), sh_s.view(torch.int16))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
