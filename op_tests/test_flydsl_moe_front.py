# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools
from unittest import mock

import pandas as pd
import torch

import aiter
from aiter.jit.core import AITER_CONFIGS
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.flydsl.moe_front_gfx1250 import (
    flydsl_moe_router_topk,
    flydsl_moe_router_topk_supported,
)
from aiter.ops.topk import topk_gating
from aiter.test_common import benchmark, run_perftest
from aiter.tuned_gemm import tgemm

torch.set_default_device("cuda")
E = 128
# Selection values (score + bias) closer than this may rank either way: the
# kernels round the logits to bf16 (0.5 ulp moves a sigmoid score <= 9e-4).
NEAR_TIE = 2e-3
# Cases with other launch options, as (need_renorm, routed_scaling_factor):
# renorm is compiled in, the scale is a launch argument; "no_bias" also drops
# the expert bias. Every other case runs with a bias, renorm and scale 1.
OPTIONS = {"no_bias": (True, 2.5), "no_renorm": (False, 2.5)}


def make_inputs(m, n, k, case):
    x = torch.randn(m, k).to(torch.bfloat16)
    w = (torch.randn(n, k) * 0.02).to(torch.bfloat16)
    bias = None if case == "no_bias" else torch.randn(n) * 0.05
    nvr = torch.tensor([m - 2], dtype=torch.int32) if case == "pad_rows" else None
    if case == "ties":  # equal experts across lanes and inside one lane
        for a, b in ((5, 77), (3, 35), (64, 96), (0, 127)):
            w[b], bias[b] = w[a], bias[a]
    elif case == "saturate":  # sigmoid == 1.0 on many experts
        x, bias = (x.float() * 60).to(torch.bfloat16), bias.zero_()
    return x, w, bias, nvr


def run_torch(x, w, topk, bias):
    """fp32 reference: each expert's sigmoid score and selection value (score +
    bias), and the top-k selection values in rank order."""
    scores = torch.sigmoid(x.float() @ w.float().t())
    sel = scores if bias is None else scores + bias
    return scores, sel, sel.topk(topk, dim=1).values


def check_routes(ref, out_w, out_i, nvr, renorm, scale):
    """Rows where (out_w, out_i) is no top-k of ``run_torch``: an id whose
    selection value is more than NEAR_TIE off that rank's, a repeated id, or
    weights off ``scale`` times the scores of its ids (renormalized when
    ``renorm``). Rows at or past ``nvr`` must be padding (weight 0, id -1)."""
    scores, sel, vals = ref
    ids = out_i.long().clamp(0, sel.shape[1] - 1)
    w = scores.gather(1, ids)
    if renorm:
        w = w / w.sum(1, keepdim=True)
    w = w * scale
    bad = (out_i < 0).any(1) | (ids.sort(1).values.diff(1) == 0).any(1)
    bad |= (sel.gather(1, ids) - vals).abs().amax(1) > NEAR_TIE
    bad |= ~torch.isclose(out_w, w, rtol=1e-2, atol=1e-3).all(1)
    if nvr is not None:
        pad = torch.arange(len(ids)) >= nvr
        bad = torch.where(pad, (out_i != -1).any(1) | (out_w != 0).any(1), bad)
    return int(bad.sum())


def run_unfused(x, w, topk, bias, nvr, renorm, scale, otype=torch.bfloat16):
    tw = torch.empty(x.shape[0], topk, dtype=torch.float32)
    ti = torch.empty(x.shape[0], topk, dtype=torch.int32)
    logits = tgemm.mm(x, w, None, otype=otype)
    topk_gating(
        tw, ti, logits, bias, renorm, scale, score_func="sigmoid", num_valid_rows=nvr
    )
    return tw, ti


@benchmark()
def test_moe_router_topk(m, k, topk, launch, case):
    x, w, bias, nvr = make_inputs(m, E, k, case)
    renorm, scale = OPTIONS.get(case, (True, 1.0))
    ref = run_torch(x, w, topk, bias)
    candidates = {
        "unfused": (run_unfused, x, w, topk, bias, nvr, renorm, scale),
        "fused": (flydsl_moe_router_topk, x, w, topk, bias, renorm, scale),
    }
    fused_kw = {"num_valid_rows": nvr}
    if launch != "tuned":
        split_k, waves, tile_m = (int(v) for v in launch.split("/"))
        fused_kw.update(split_k=split_k, waves=waves, tile_m=tile_m)
    if case == "strided_out":  # the first columns of wider rows, as ATOM passes
        wide_w = torch.full((m, topk + 3), -1.0)
        wide_i = torch.full((m, topk + 3), -2, dtype=torch.int32)
        fused_kw.update(topk_weights=wide_w[:, :topk], topk_ids=wide_i[:, :topk])
    kwargs = {"fused": fused_kw}
    ret = {}
    for name, (fn, *args) in candidates.items():
        (out_w, out_i), us = run_perftest(fn, *args, **kwargs.get(name, {}))
        ret[f"{name} us"] = us
        ret[f"{name} err"] = check_routes(ref, out_w, out_i, nvr, renorm, scale)
    assert ret["fused err"] == ret["unfused err"] == 0, f"routes differ: {ret}"
    if case == "strided_out":
        assert (wide_w[:, topk:] == -1).all() and (wide_i[:, topk:] == -2).all()
    return ret


def tuned_row(m, k, topk, case):
    """Whether the tuned table fuses this test shape (bias, renorm, scale 1)."""
    if case in OPTIONS:
        return False
    x = torch.empty(m, k, dtype=torch.bfloat16)
    w = torch.empty(E, k, dtype=torch.bfloat16)
    return flydsl_moe_router_topk_supported(x, w, topk, torch.empty(E))


def check_supported():
    """Every tuned row of this GPU: supported where it is fused, not where it is
    not. Unimplemented arguments are unsupported, and the op raises on them."""
    df = pd.read_csv(AITER_CONFIGS.AITER_CONFIG_MOE_ROUTER_TOPK_FILE)
    df = df[(df.gfx == get_gfx_runtime()) & (df.cu_num == get_cu_num())]
    for r in df.itertuples():
        x = torch.empty(r.M, r.K, dtype=torch.bfloat16)
        w = torch.empty(r.N, r.K, dtype=torch.bfloat16)
        ok = flydsl_moe_router_topk_supported(x, w, r.topk, torch.empty(r.N))
        assert ok == bool(r.fused), f"row {r}: supported {ok}"
    x = torch.empty(16, 6144, dtype=torch.bfloat16)
    w = torch.empty(E, 6144, dtype=torch.bfloat16)
    for args in ((x, w, 4, None, True, 1.0, "softmax"), (x, w[:96], 4)):
        assert not flydsl_moe_router_topk_supported(*args)
        try:
            flydsl_moe_router_topk(*args)
        except ValueError:
            continue
        raise AssertionError(f"no ValueError for {args[2:]}")


def check_router_topk_gating():
    """``aiter.router_topk_gating`` is the fused launch where it takes the call,
    else ``tgemm.mm`` + ``topk_gating`` (another expert count, fp32 logits,
    another GPU): bit for bit either way.

    The unfused side is checked on one GEMM launch's logits, handed to both
    sides: a tuned split-K GEMM can add its partial sums with atomics, so two
    launches of it need not agree bit for bit (gfx950, N=128 K=6144 at M=33:
    the M=48 row, a FlyDSL hgemm with ks8 and bf16 packed atomic adds). The
    GEMM call itself is checked: its operands and its logits dtype."""
    for n, otype in ((E, None), (96, None), (E, torch.float32)):
        x, w, bias, _ = make_inputs(33, n, 6144, "rand")
        tw = torch.empty(33, 4, dtype=torch.float32)
        ti = torch.empty(33, 4, dtype=torch.int32)
        if otype is None and flydsl_moe_router_topk_supported(x, w, 4, bias):
            aiter.router_topk_gating(
                tw, ti, x, w, bias, True, 1.0, "sigmoid", logits_dtype=otype
            )
            want = flydsl_moe_router_topk(x, w, 4, bias)
        else:
            ltype = otype or x.dtype
            logits = tgemm.mm(x, w, None, otype=ltype)
            with mock.patch.object(tgemm, "mm", return_value=logits) as mm:
                aiter.router_topk_gating(
                    tw, ti, x, w, bias, True, 1.0, "sigmoid", logits_dtype=otype
                )
                ((args, kwargs),) = mm.call_args_list
                assert args[0] is x and args[1] is w, (n, otype)
                assert kwargs.get("otype") == ltype, (n, otype, kwargs)
                want = run_unfused(x, w, 4, bias, None, True, 1.0, ltype)
        assert torch.equal(tw, want[0]) and torch.equal(ti, want[1]), (n, otype)


def check_scale_is_an_argument():
    """The routed scaling factor is a launch argument: another scale reuses the
    first scale's build (a caller with shared experts fused compiles nothing at
    its first launch), selects the same experts, and scales their weights."""
    from aiter.ops.flydsl import moe_front_gfx1250 as front

    x, w, bias, _ = make_inputs(16, E, 6144, "rand")
    w1, i1 = flydsl_moe_router_topk(x, w, 4, bias, True, 1.0)
    builds = front._build_router_launcher.cache_info().currsize
    w2, i2 = flydsl_moe_router_topk(x, w, 4, bias, True, 2.5)
    assert front._build_router_launcher.cache_info().currsize == builds
    assert torch.equal(i1, i2)
    torch.testing.assert_close(w2, w1 * 2.5, rtol=1e-6, atol=0)


def main():
    check_router_topk_gating()
    if get_gfx_runtime() != "gfx1250":
        aiter.logger.warning("flydsl_moe_router_topk is gfx1250-only; skipping")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", type=int, nargs="*", default=[1, 33, 256])
    ap.add_argument("-k", type=int, nargs="*", default=[6144])
    ap.add_argument("--topk", type=int, nargs="*", default=[1, 4, 32])
    ap.add_argument(
        "--launch",
        nargs="*",
        default=["tuned", "1/1/16", "4/4/16", "16/2/16", "8/8/32", "8/4/64"],
        help="split_k/waves/tile_m of the fused launch, or tuned (its table row)",
    )
    ap.add_argument(
        "--case",
        nargs="*",
        default=["rand", "ties", "saturate", "pad_rows", "strided_out", *OPTIONS],
    )
    args = ap.parse_args()
    check_supported()
    check_scale_is_an_argument()
    shapes = itertools.product(args.m, args.k, args.topk, args.launch, args.case)
    df = [
        test_moe_router_topk(m, k, topk, launch, case)
        for m, k, topk, launch, case in shapes
        if launch != "tuned" or tuned_row(m, k, topk, case)
    ]
    aiter.logger.info("moe_router_topk:\n%s", pd.DataFrame(df).to_markdown(index=False))


if __name__ == "__main__":
    main()
