# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import os
import sys

import torch

import aiter
import aiter.fused_moe as afm
from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.asm import moe_expert_chain

E, TOPK, HIDDEN, INTER = 513, 11, 4096, 128


def make_inputs(M, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w1 = (torch.randn(E, 2 * INTER, HIDDEN, device="cuda", generator=g) * 0.05).to(
        dtypes.fp8
    )
    w2 = (torch.randn(E, HIDDEN, INTER, device="cuda", generator=g) * 0.05).to(
        dtypes.fp8
    )
    w1_scale = (
        torch.rand(E, 2 * INTER // 128, HIDDEN // 128, device="cuda", generator=g)
        * 0.01
        + 0.001
    )
    w2_scale = (
        torch.rand(E, HIDDEN // 128, INTER // 128, device="cuda", generator=g) * 0.01
        + 0.001
    )
    routed = torch.stack(
        [
            torch.randperm(E - 1, device="cuda", generator=g)[: TOPK - 1]
            for _ in range(M)
        ]
    )
    shared = torch.full((M, 1), E - 1, device="cuda")
    topk_ids = torch.cat([routed, shared], dim=1).to(dtypes.i32).contiguous()
    topk_weights = torch.rand(M, TOPK, device="cuda", generator=g)
    topk_weights = (topk_weights / topk_weights.sum(1, keepdim=True)).contiguous()
    hidden = torch.randn(M, HIDDEN, device="cuda", generator=g).to(dtypes.bf16)
    return hidden, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights


def run(inputs, chain):
    hidden, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights = inputs
    calls = []
    afm.kernel_bench_callable = calls
    os.environ["AITER_MOE_FP8_EXPERT_CHAIN"] = "1" if chain else "0"
    try:
        out = afm.fused_moe(
            hidden,
            w1,
            w2,
            topk_weights,
            topk_ids,
            quant_type=QuantType.per_128x128,
            activation=ActivationType.Silu,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            moe_sorting_dispatch_policy=2,
        )
        torch.cuda.synchronize()
    finally:
        afm.kernel_bench_callable = None
        os.environ.pop("AITER_MOE_FP8_EXPERT_CHAIN", None)
    st = dict(calls)
    s1, s2 = st.get("stage1"), st.get("stage2")
    hit1 = s1 is not None and s1.func is moe_expert_chain.stage1
    hit2 = s2 is not None and s2.func is moe_expert_chain.stage2
    if hit2:
        a2, a2_scale = s2.args[1], s2.args[2]
    else:
        a2, a2_scale = s2.args[0], s2.keywords["a2_scale"]
    return out, a2, a2_scale, hit1, hit2


def fixed_order_reference(inputs):
    hidden, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights = inputs
    acc = torch.zeros(topk_ids.shape[0], HIDDEN, device="cuda")
    for j in range(TOPK):
        only_j = torch.zeros_like(topk_weights)
        only_j[:, j] = topk_weights[:, j]
        masked = (hidden, w1, w2, w1_scale, w2_scale, topk_ids, only_j.contiguous())
        acc = (acc + run(masked, False)[0].float()).to(dtypes.bf16).float()
    return acc


def check(M, seed):
    inputs = make_inputs(M, seed)
    o_ref, a2_ref, s_ref, h1o, h2o = run(inputs, False)
    o_on, a2_on, s_on, h1, h2 = run(inputs, True)
    o_on2 = run(inputs, True)[0]
    cfg = next((c for c in moe_expert_chain._cfgs() if c["m"] == M), None)
    st2 = cfg is not None and cfg["spw"] > 0
    res = {
        "hits_off": (h1o, h2o),
        "hits_on": (h1, h2),
        "a2": int(
            (
                a2_on.view(torch.uint8).reshape(-1)[: M * TOPK * INTER]
                != a2_ref.view(torch.uint8).reshape(-1)[: M * TOPK * INTER]
            ).sum()
        ),
        "a2_scale": int(
            (s_on.reshape(-1)[: M * TOPK] != s_ref.reshape(-1)[: M * TOPK]).sum()
        ),
        "rerun": (
            int((o_on.view(torch.int16) != o_on2.view(torch.int16)).sum()) if st2 else 0
        ),
        "maxdiff_on_off": float((o_on.float() - o_ref.float()).abs().max()),
    }
    if st2:
        res["out"] = int((o_on.float() != fixed_order_reference(inputs)).sum())
    ok = (
        res["hits_off"] == (False, False)
        and res["hits_on"] == (cfg is not None, st2)
        and res["a2"] == 0
        and res["a2_scale"] == 0
        and res["rerun"] == 0
        and res.get("out", 0) == 0
    )
    return ok, res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", type=int, nargs="*", default=None)
    args = parser.parse_args()
    if get_gfx() != "gfx942":
        print(f"skip: moe_expert_chain ships gfx942 only, got {get_gfx()}")
        return 0
    if args.m is None:
        rows = sorted(c["m"] for c in moe_expert_chain._cfgs())
        args.m = rows + [rows[-1] + 1]
    failed = 0
    for M in args.m:
        ok, res = check(M, seed=M * 977)
        failed += not ok
        print(f"M={M} {'pass' if ok else 'FAIL'} {res}")
    hidden, w1, w2, w1_scale, w2_scale, topk_ids, _ = make_inputs(4, seed=7)
    a1, a1_scale = aiter.get_hip_quant(QuantType.per_1x128)(
        hidden, quant_dtype=dtypes.fp8
    )
    cfg = moe_expert_chain.find_cfg(
        a1, a1_scale, topk_ids, w1, w1_scale, w2, w2_scale, 4
    )
    try:
        moe_expert_chain.stage1(
            cfg, a1, a1_scale, topk_ids.long(), w1, w1_scale, w2, w2_scale, 4
        )
        raised = False
    except ValueError:
        raised = True
    failed += not raised
    print(f"int64 topk_ids {'rejected' if raised else 'NOT rejected'}")
    for name in ("_bad_s1", "_bad_s2"):
        setattr(moe_expert_chain, name, 1)
        try:
            ok, res = check(4, seed=4 * 977)
        finally:
            setattr(moe_expert_chain, name, 0)
        failed += ok
        print(
            f"bad sample {name}=1 {'red as expected' if not ok else 'NOT caught'} {res}"
        )
    print(f"{'PASS' if failed == 0 else 'FAIL'} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
