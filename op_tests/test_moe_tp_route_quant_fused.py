# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""TP route folded into the MoE activation quant vs the separate route launch.

End to end, ``fused_moe`` is bitwise equal with the fold on and off. At the
kernel limits, which no MoE config reaches, the route outputs are checked
against a CPU reference and payload and scales against the split quant (the
split route orders rows within an expert by LDS atomics, the fold by route).
"""

import argparse
import importlib
import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, run_perftest

W = Path(__file__).resolve().parents[1]
fm = importlib.import_module("aiter.fused_moe")
gm = importlib.import_module("aiter.ops.flydsl.grouped_moe_gfx1250")
mk = importlib.import_module("aiter.ops.flydsl.moe_kernels")
MOE = {"experts": 17, "topk": 5, "model_dim": 256, "inter_dim": 256, "seed": 11}
MOE.update(activation=fm.ActivationType.Swiglu, use_bias=True)
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx1250",
    reason="the route-indexed pk8 quant is gfx1250 only",
)


def routes(tokens, pattern, seed, experts=129):
    """m3: top-4 routed experts plus the last one, shared, on every row. pad:
    TP pad rows (shared expert only) past the first half. drop: -1 and
    out-of-range ids. wide: E = 256, top-8 uniform ids, repeats included."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    if pattern == "wide":
        ids = torch.randint(-1, 257, (tokens, 8), generator=g, device="cuda")
        return ids.to(torch.int32).contiguous()
    logits = torch.randn(tokens, experts - 1, generator=g, device="cuda")
    ids = torch.topk(logits, 4, dim=-1).indices
    ids = torch.cat([ids, torch.full((tokens, 1), experts - 1, device="cuda")], 1)
    ids = ids.to(torch.int32).contiguous()
    if pattern == "drop":
        r = torch.rand(tokens, 4, generator=g, device="cuda")
        ids[:, :4][r < 0.2] = -1
        ids[:, :4][(r >= 0.2) & (r < 0.25)] = experts
    if pattern == "pad":
        ids[max(1, tokens // 2) :, :4] = -1
    return ids


def run_case(tokens, pattern, align, rep, dim=1024):
    """Split and fused route + quant once each, asserted equal; returns the two
    calls and the route count."""
    ids = routes(tokens, pattern, seed=tokens)
    experts, topk = 256 if pattern == "wide" else 129, ids.shape[1]
    numel, pb, ws = ids.numel(), dim // 2, dim // 32
    cm = max(align, gm._tdm_align_up(numel + experts * align - topk, align))
    max_m = max(align, gm._tdm_align_up(numel, align))
    g = torch.Generator(device="cuda").manual_seed(1000 + tokens)
    hidden = torch.randn(tokens, dim, generator=g, device="cuda").to(torch.bfloat16)
    # Sentinel fills, so an unwritten row, scale or route output shows up.
    fills = (((1, cm, pb), 173), ((1, cm // rep, ws * rep), 197))
    u8 = {"dtype": torch.uint8, "device": "cuda"}
    outs = [[torch.full(sh, v, **u8) for sh, v in fills] for _ in "sf"]
    tp = {"topk_ids": ids, "experts": experts, "tile_m": align}
    for k, n in (("masked_m", experts), ("psum", experts), ("rows", numel)):
        tp[k] = torch.full((n,), -3, dtype=torch.int32, device="cuda")

    def quant(out, rows, tp=None):
        mk.flydsl_moe_fused_quant_preshuffle(
            *(hidden[None], 1, cm),
            wmma_rep=rep,
            quant_mode="fp4",
            topids_to_rows=rows,
            source_topk=topk,
            out_payload=out[0],
            out_scale=out[1],
            tp_route_params=tp,
        )

    def split():
        m, rows, psum = gm.fused_route_psum_remap(ids, experts, max_m, align)
        quant(outs[0], rows)
        return m, rows, psum

    def fused():
        quant(outs[1], tp["rows"], tp)

    (m_s, src, psum_s), _ = split(), fused()
    # The route against a CPU reference: rows in route order within an expert.
    flat = ids.reshape(-1).cpu().long()
    live = (flat >= 0) & (flat < experts)
    hist = torch.bincount(flat[live], minlength=experts)
    padded = (hist + align - 1) // align * align
    starts = padded.cumsum(0) - padded
    rows, seen = torch.full_like(flat, -1), torch.zeros_like(hist)
    for i in live.nonzero().flatten().tolist():
        rows[i], seen[flat[i]] = starts[flat[i]] + seen[flat[i]], seen[flat[i]] + 1
    assert torch.equal(tp["masked_m"].cpu().long(), hist)
    assert torch.equal(tp["psum"].cpu().long(), starts + hist)
    assert torch.equal(tp["rows"].cpu().long(), rows)
    assert torch.equal(m_s, tp["masked_m"]) and torch.equal(psum_s, tp["psum"])
    live, src, dst = live.cuda(), src.reshape(-1).long(), tp["rows"].long()
    assert torch.equal(src >= 0, live)

    def as_rows(o):  # payload and scales, one row per grouped row
        sc = o[1].reshape(cm // (16 * rep), ws // 4, rep, 16, 4).permute(0, 2, 3, 1, 4)
        return o[0].reshape(cm, pb), sc.reshape(cm, ws)

    for s, f in zip(as_rows(outs[0]), as_rows(outs[1])):
        moved = s.clone()
        moved[dst[live]] = s[src[live]]
        assert torch.equal(moved, f)
    return split, fused, numel


@benchmark()
def bench_route_quant(tokens, pattern, align, rep, dim=1024):
    split, fused, numel = run_case(tokens, pattern, align, rep, dim=dim)
    # bf16 rows in; payload, scale, id and row per route
    nbytes = tokens * dim * 2 + numel * (dim // 2 + dim // 32 + 8)
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in (("split", split), ("fused", fused)):
        _, us = run_perftest(fn)
        ret[f"{name} us"], ret[f"{name} err"] = us, 0  # run_case asserted
        ret[f"{name} TFLOPS"] = numel * dim / us / 1e6  # one scale mul/element
        ret[f"{name} TB/s"] = nbytes / us / 1e6
    return ret


# What no MoE config below reaches: one token, out-of-range ids, and the
# expert, slot and route limits (E = 256, top-8, 256 x 8 = 2048 routes).
@pytest.mark.parametrize(
    "tokens,pattern,align,rep",
    [(1, "m3", 16, 1), (409, "drop", 32, 2), (63, "wide", 16, 1), (256, "wide", 32, 2)],
)
def test_fused_route_quant_matches_split(tokens, pattern, align, rep):
    run_case(tokens, pattern, align, rep)


# 80 tokens at dim 1024 take the token-multidest route build; at dim 256 the
# row has one K group, so they fall back to the route-indexed one, as 3 do.
@pytest.mark.parametrize(
    "tokens,dim,fmt",
    [(3, 256, "a4w4"), (80, 256, "a8w4"), (80, 1024, "a4w4"), (80, 1024, "a8w4")],
)
def test_public_moe_fused_route_bitwise(tokens, dim, fmt, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "_tp_route_ref", W / "op_tests/flydsl_tests/test_flydsl_grouped_gemm.py"
    )
    ref, captured = importlib.util.module_from_spec(spec), []
    default = torch.get_default_device()
    try:
        spec.loader.exec_module(ref)
        public = ref.fused_moe
        ref.fused_moe = lambda *a, **kw: captured.append((a, kw)) or public(*a, **kw)
        moe = {**MOE, "model_dim": dim}
        ref._run_grouped_via_fused_moe(tokens=tokens, data_format=fmt, **moe)
    finally:
        torch.set_default_device(default)
    a, kw = list(captured[-1][0]), captured[-1][1]
    a[4] = routes(tokens, "pad", 5, experts=17)
    a[3] = torch.where(a[4] >= 0, a[3], torch.zeros_like(a[3]))
    calls, route_fn = [], gm.fused_route_psum_remap
    monkeypatch.setattr(
        gm, "fused_route_psum_remap", lambda *x: calls.append(1) or route_fn(*x)
    )
    md, md_fn = [], mk._get_compiled_token_multidest_quant
    monkeypatch.setattr(
        mk,
        "_get_compiled_token_multidest_quant",
        lambda **k: md.append(k["tp_route_slots"]) or md_fn(**k),
    )
    outs = []
    for fuse in ("0", "1"):
        monkeypatch.setenv("AITER_TDM_FUSE_TP_ROUTE_QUANT", fuse)
        calls.clear()
        outs.append(fm.fused_moe(*a, **kw))
        assert bool(calls) == (fuse == "0"), "route launch only on the split path"
    assert torch.equal(outs[0], outs[1]) and outs[1].isfinite().all()
    # Token-multidest with the route folded in, where the batch splits K.
    assert bool(md and md[-1]) == (dim >= 1024), md


def main():
    if get_gfx_runtime() != "gfx1250":
        aiter.logger.warning("TP route-in-quant is gfx1250 only; skipping")
        return
    parser = argparse.ArgumentParser(description="TP MoE route fused into quant")
    parser.add_argument(
        "-t", "--tokens", type=int, nargs="*", default=[1, 4, 16, 32, 64, 128, 256, 409]
    )
    parser.add_argument("-d", "--dim", type=int, nargs="*", default=[1024, 6144])
    # "wide" is E = 256, top-8: at 256 tokens the 2048-route limit of the kernel.
    pats = ("m3", "pad", "drop", "wide")
    parser.add_argument("-p", "--pattern", nargs="*", default=pats[:3], choices=pats)
    args = parser.parse_args()
    rows = [
        bench_route_quant(t, p, 16, 1, dim=d)
        for d in args.dim
        for p in args.pattern
        for t in args.tokens
    ]
    df = pd.DataFrame(rows)
    aiter.logger.info("TP route + quant (us):\n%s", df.to_markdown(index=False))


if __name__ == "__main__":
    main()
