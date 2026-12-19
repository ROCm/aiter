# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import sys

import torch
from aiter.jit.utils.chip_info import get_gfx

from aiter import QuantType, dtypes, get_hip_quant
from aiter.moev2.segments import sort as moev2_sort
from aiter.ops.asm.fused_decode_sort_quant_1x128 import fused_decode_sort_quant_1x128

E, TOPK, HIDDEN, LOCAL = 288, 8, 4096, 72


def make_inputs(M, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    topk_ids = torch.stack(
        [torch.randperm(E, device="cuda", generator=g)[:TOPK] for _ in range(M)]
    )
    topk_ids = topk_ids.to(dtypes.i32).contiguous()
    topk_weights = torch.rand(M, TOPK, device="cuda", generator=g)
    hidden = torch.randn(M, HIDDEN, device="cuda", generator=g)
    hidden = (hidden * torch.exp2(torch.randint_like(hidden, -6, 7))).to(dtypes.bf16)
    return topk_ids, topk_weights, hidden


def expert_mask(rank):
    if rank is None:
        return None
    mask = torch.zeros(E, dtype=dtypes.i32, device="cuda")
    mask[rank * LOCAL : (rank + 1) * LOCAL] = 1
    return mask


def reference(topk_ids, topk_weights, hidden, block_m, mask):
    sids, sw, seids, nv, moe_buf = moev2_sort.moe_sorting(
        topk_ids, topk_weights, E, HIDDEN, dtypes.bf16, block_m, mask
    )
    a1, a1_scale = get_hip_quant(QuantType.per_1x128)(hidden, quant_dtype=dtypes.fp8)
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


def run_case(M, block_m, rank, dbg_flags=0):
    topk_ids, topk_weights, hidden = make_inputs(M, seed=M * 131 + block_m)
    mask = expert_mask(rank)
    ref = reference(topk_ids, topk_weights, hidden, block_m, mask)
    out = fused_decode_sort_quant_1x128(
        hidden,
        topk_ids,
        topk_weights,
        model_dim=HIDDEN,
        global_experts=E,
        block_m=block_m,
        moebuf_dtype=dtypes.bf16,
        accumulate=True,
        expert_mask=mask,
        dbg_flags=dbg_flags,
    )
    torch.cuda.synchronize()
    return mismatches(ref, out, block_m)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", type=int, nargs="*", default=[1, 2, 4, 8, 16])
    args = parser.parse_args()
    if get_gfx() != "gfx942":
        print(f"skip: fused_decode_sort_quant_1x128 ships gfx942 only, got {get_gfx()}")
        return 0
    failed = 0
    for M in args.m:
        for block_m in (16, 32):
            for rank in (None, 0, 2):
                diff = run_case(M, block_m, rank)
                ok = not any(diff.values())
                failed += not ok
                print(
                    f"M={M} block_m={block_m} expert_mask_rank={rank} {'pass' if ok else 'FAIL'} {diff}"
                )
    topk_ids, topk_weights, hidden = make_inputs(4, seed=7)
    for name, ids, m in (("int64 topk_ids", topk_ids.long(), 4), ("M=17", None, 17)):
        if ids is None:
            ids, topk_weights_m, hidden_m = make_inputs(m, seed=7)
        else:
            topk_weights_m, hidden_m = topk_weights, hidden
        try:
            fused_decode_sort_quant_1x128(
                hidden_m,
                ids,
                topk_weights_m,
                model_dim=HIDDEN,
                global_experts=E,
                block_m=16,
                moebuf_dtype=dtypes.bf16,
                accumulate=True,
            )
            raised = False
        except ValueError:
            raised = True
        failed += not raised
        print(f"{name} {'rejected' if raised else 'NOT rejected'}")
    bad = run_case(4, 16, 0, dbg_flags=8)
    bad_red = bad["a1"] > 0 or bad["a1_scale"] > 0
    failed += not bad_red
    print(
        f"bad sample (quant perturbed) {'red as expected' if bad_red else 'NOT caught'} {bad}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
