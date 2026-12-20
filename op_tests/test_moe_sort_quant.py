# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import sys

import torch
from aiter.jit.utils.chip_info import get_gfx

from aiter import QuantType, dtypes, get_hip_quant
from aiter.moev2.segments import sort as moev2_sort
from aiter.ops.asm import moe_sort_quant

SHAPES = (((513, 11, 4096, 1), (1, 2, 4, 8)), ((384, 8, 7168, 0), (1, 2)))


def make_inputs(E, TOPK, HIDDEN, NSH, M, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    routed = torch.stack(
        [
            torch.randperm(E - NSH, device="cuda", generator=g)[: TOPK - NSH]
            for _ in range(M)
        ]
    )
    shared = torch.full((M, NSH), E - 1, device="cuda")
    topk_ids = torch.cat([routed, shared], dim=1).to(dtypes.i32).contiguous()
    topk_weights = torch.rand(M, TOPK, device="cuda", generator=g)
    hidden = torch.randn(M, HIDDEN, device="cuda", generator=g).to(dtypes.bf16)
    return topk_ids, topk_weights, hidden


def reference(E, topk_ids, topk_weights, hidden, block_m, transpose_scale):
    sids, sw, seids, nv, moe_buf = moev2_sort.moe_sorting(
        topk_ids, topk_weights, E, hidden.shape[1], dtypes.bf16, block_m
    )
    a1, a1_scale = get_hip_quant(QuantType.per_1x128)(
        hidden, quant_dtype=dtypes.fp8, transpose_scale=transpose_scale
    )
    return sids, sw, seids, nv, moe_buf, a1, a1_scale


def mismatches(ref, out, block_m):
    nv = int(ref[3][0])
    pairs = {
        "num_valid_ids": (ref[3], out[3]),
        "sorted_ids": (ref[0][:nv], out[0][:nv]),
        "sorted_weights": (ref[1][:nv].view(dtypes.i32), out[1][:nv].view(dtypes.i32)),
        "sorted_expert_ids": (ref[2][: nv // block_m], out[2][: nv // block_m]),
        "moe_buf": (ref[4].view(torch.int16), out[4].view(torch.int16)),
        "a1": (ref[5].view(torch.uint8), out[5].view(torch.uint8)),
        "a1_scale": (ref[6].view(dtypes.i32), out[6].view(dtypes.i32)),
    }
    return {
        k: int((a != b).sum()) + abs(a.numel() - b.numel())
        for k, (a, b) in pairs.items()
    }


def run_case(shape, M, block_m, transpose_scale, bad=0):
    E = shape[0]
    topk_ids, topk_weights, hidden = make_inputs(*shape, M, seed=M * 131 + block_m)
    cfg = moe_sort_quant.find_cfg(E, topk_ids, topk_weights, hidden, block_m)
    assert cfg is not None, f"no shipped row for E={E} M={M}"
    ref = reference(E, topk_ids, topk_weights, hidden, block_m, transpose_scale)
    moe_sort_quant._bad = bad
    try:
        out = moe_sort_quant.moe_sort_quant_fp8(
            cfg, topk_ids, topk_weights, hidden, block_m, transpose_scale
        )
    finally:
        moe_sort_quant._bad = 0
    torch.cuda.synchronize()
    return mismatches(ref, out, block_m)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", type=int, nargs="*")
    args = parser.parse_args()
    if get_gfx() != "gfx942":
        print(f"skip: moe_sort_quant ships gfx942 only, got {get_gfx()}")
        return 0
    failed = 0
    for shape, ms in SHAPES:
        for M in args.m or ms:
            for block_m in (16, 32):
                for ts in (False, True):
                    diff = run_case(shape, M, block_m, ts)
                    ok = not any(diff.values())
                    failed += not ok
                    print(
                        f"E={shape[0]} M={M} block_m={block_m} transpose_scale={ts} {'pass' if ok else 'FAIL'} {diff}"
                    )
    topk_ids, topk_weights, hidden = make_inputs(*SHAPES[0][0], 4, seed=7)
    cfg = moe_sort_quant.find_cfg(SHAPES[0][0][0], topk_ids, topk_weights, hidden, 16)
    try:
        moe_sort_quant.moe_sort_quant_fp8(
            cfg, topk_ids.long(), topk_weights, hidden, 16, False
        )
        raised = False
    except ValueError:
        raised = True
    failed += not raised
    print(f"int64 topk_ids {'rejected' if raised else 'NOT rejected'}")
    for shape, ms in SHAPES:
        bad = run_case(shape, ms[-1], 16, False, bad=1)
        bad_red = bad["a1_scale"] > 0
        failed += not bad_red
        print(
            f"E={shape[0]} bad sample (a1_scale +1 ulp) {'red as expected' if bad_red else 'NOT caught'} {bad}"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
