"""Correctness of naive_moe_experts (the naive MegaMoE expert compute) on one GPU.

    HIP_VISIBLE_DEVICES=0 python cguo/test_naive_mega_moe.py
    HIP_VISIBLE_DEVICES=0 python cguo/test_naive_mega_moe.py --recv 1024 --rank 3

Inputs look like what mori's dispatch hands over on the fp4 wire for DSV4.1
Flash EP4 with the shared expert fused (97 experts per rank, top-7): R recv rows
of fp4 payload with e8m0 rows wider than hidden/32, global expert ids over
4 x 97 experts, and only the first num_valid rows live. Tiles come from the CSV
row production would pick for R recv rows.

GEMM2 scatters every route into the comb region of its source rank: recv row r
is rank r // max_tokens's token r % max_tokens, and four slices of one buffer
stand in for the four ranks' comb regions ([max_tokens, topk, hidden] each).

Reference: fp32 GEMM1 on the dequantized operands, SiLU(gate) * up and MXFP4 on
the fp32 result (act_mul_and_mxfp4_quant, the RoundUp scales GEMM1's epilogue
uses), fp32 GEMM2, times the route's weight, per (row, k) on a local expert.
Every other comb slot (remote routes, rows past num_valid) must stay untouched.
"""

import argparse
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aiter import QuantType, dtypes, get_torch_quant
from aiter.ops.triton.fusions.activation import act_mul_and_mxfp4_quant
from aiter.utility.fp4_utils import e8m0_to_f32, mxfp4_to_f32

from naive_mega_moe import naive_expert_weights, naive_moe_experts, naive_tiles
from naive_moe_p2p import comb_scatter

HIDDEN, INTER, EPR, TOPK, WORLD = 5120, 2304, 97, 7, 4
SCALE_STRIDE_PAD = 32  # extra e8m0 bytes per row, like a padded wire scale stride


def quant(x):
    """per-1x32 MXFP4: [.., K] -> fp4 bytes [.., K/2], e8m0 [.., K/32]."""
    q, s = get_torch_quant(QuantType.per_1x32)(x, quant_dtype=dtypes.fp4x2)
    return q.view(torch.uint8).view(*x.shape[:-1], -1), s.view(torch.uint8).view(
        *x.shape[:-1], -1
    )


def dequant(q, s):
    return mxfp4_to_f32(q) * e8m0_to_f32(s).repeat_interleave(32, dim=-1)


def run_case(recv, num_valid, rank, seed):
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    first = rank * EPR
    tiles = naive_tiles(recv, EPR, HIDDEN, INTER)

    w1_bf = (torch.randn(EPR, 2 * INTER, HIDDEN, device=dev) * 0.1).to(torch.bfloat16)
    w2_bf = (torch.randn(EPR, HIDDEN, INTER, device=dev) * 0.1).to(torch.bfloat16)
    w1_q, w1_s = quant(w1_bf)
    w2_q, w2_s = quant(w2_bf)
    w1, w2, w1s, w2s = naive_expert_weights(w1_q, w1_s, w2_q, w2_s)

    x_bf = torch.randn(recv, HIDDEN, device=dev).to(torch.bfloat16)
    x_q, x_s = quant(x_bf)
    x_s_wire = torch.full(
        (recv, HIDDEN // 32 + SCALE_STRIDE_PAD), 0, dtype=torch.uint8, device=dev
    )
    x_s_wire[:, : HIDDEN // 32] = x_s
    # distinct global ids per row; the last column is this rank's shared expert
    # (its last local slot) on about a quarter of the rows, as for local tokens
    ids = torch.rand(recv, WORLD * EPR, device=dev).topk(TOPK, dim=-1).indices
    local_tok = torch.rand(recv, device=dev) < 0.25
    ids[:, -1] = torch.where(local_tok, first + EPR - 1, ids[:, -1])
    ids = ids.to(torch.int32).contiguous()
    wts = torch.rand(recv, TOPK, device=dev)
    wts = (wts / wts.sum(-1, keepdim=True)).contiguous()
    nv = torch.full((1,), num_valid, dtype=torch.int32, device=dev)

    # the four ranks' comb regions; viewed [recv, topk, hidden], row r is (s, t)
    max_tokens = recv // WORLD
    pool = torch.full(
        (WORLD, max_tokens, TOPK, HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev
    )
    peers = torch.tensor([pool[s].data_ptr() for s in range(WORLD)], dtype=torch.int64, device=dev)
    comb = comb_scatter(
        peers, SimpleNamespace(offsets={"comb": 0}), max_tokens=max_tokens, hidden=HIDDEN,
        topk=TOPK,
    )  # fmt: skip
    naive_moe_experts(
        x_q, x_s_wire, ids, wts, nv, first_expert=first, w1=w1, w1_scale=w1s,
        w2=w2, w2_scale=w2s, tiles=tiles, comb=comb,
    )  # fmt: skip
    torch.cuda.synchronize()
    got = pool.view(recv, TOPK, HIDDEN)

    # reference, expert by expert over the live rows, one result per route
    xf = dequant(x_q, x_s)
    ref = torch.zeros(recv, TOPK, HIDDEN, device=dev)
    live_ids = ids[:num_valid].long() - first
    for e in torch.unique(live_ids[(live_ids >= 0) & (live_ids < EPR)]).tolist():
        hit = live_ids == e
        rows = hit.any(dim=1).nonzero().flatten()
        h = xf[rows] @ dequant(w1_q[e], w1_s[e]).T
        a2, a2_s = act_mul_and_mxfp4_quant(h, "silu", scaling_mode="roundup")
        y = dequant(a2, a2_s[:, : INTER // 32]) @ dequant(w2_q[e], w2_s[e]).T
        rr, kk = hit.nonzero(as_tuple=True)
        ref[rr, kk] = wts[rr, kk, None] * y[torch.searchsorted(rows, rr)]
    kept = torch.zeros(recv, TOPK, dtype=torch.bool, device=dev)
    kept[:num_valid] = (live_ids >= 0) & (live_ids < EPR)

    gk, exp = got[kept].float(), ref[kept]
    rel_err = ((gk - exp).abs().max() / exp.abs().max()).item()
    cos = torch.nn.functional.cosine_similarity(gk.flatten(), exp.flatten(), dim=0).item()
    others_untouched = bool(got[~kept].isnan().all())
    ok = rel_err < 2e-2 and cos > 0.9999 and others_untouched
    print(
        f"[{'PASS' if ok else 'FAIL'}] recv={recv} live={num_valid} rank={rank} "
        f"gemm1 {tiles[0]} gemm2 {tiles[1]}: routes={int(kept.sum())} rel_err={rel_err:.3e} "
        f"cos={cos:.6f} other_slots_untouched={others_untouched}",
        flush=True,
    )
    return ok


def main():
    p = argparse.ArgumentParser()
    # recv rows = 4 x tokens/rank: tpr 8 / 256 / 1024 / 1152 / 2048
    p.add_argument("--recv", type=int, nargs="+", default=[32, 1024, 4096, 4608, 8192])
    p.add_argument(
        "--live", type=float, default=0.8, help="live fraction of the recv rows"
    )
    p.add_argument("--rank", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    results = [
        run_case(r, max(1, int(r * args.live)), args.rank, args.seed + i)
        for i, r in enumerate(args.recv)
    ]
    print(f"{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
