"""Correctness of naive_route_gather (route + psum + gather kernels) on one GPU.

    HIP_VISIBLE_DEVICES=0 python cguo/test_naive_moe_route.py

Inputs look like mori's fp4-wire recv rows for DSV4.1 Flash EP4 with the shared
expert fused (97 experts per rank, top-7): payload and e8m0 rows at the wire's
row strides, global ids over 4 x 97 experts, only the first num_valid rows live.
Reference: route_map below, the torch route map naive_mega_moe used in step 0.
Slots inside an expert come from atomics, so rows are compared as sets: psum
must match, every kept route must own a distinct row of its expert, every other
route must be dropped, and each row must hold its token's payload and scales.
The second call also fills GEMM2's row map: each kept route's row must name its
comb slot's TDM row on its source rank and carry its weight.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aiter.ops.flydsl.kernels.moe_route_maps import DROPPED_ROUTE_ROW

from naive_mega_moe import contiguous_rows, naive_tiles
from naive_moe_route import _counts, naive_route_gather

HIDDEN, INTER, EPR, TOPK, WORLD = 5120, 2304, 97, 7, 4
PAYLOAD_PAD, SCALE_PAD = 256, 32  # wire row slack after the payload / the e8m0 row


def route_map(topk_ids, num_valid, first_expert, experts, align):
    """Torch reference: (route_rows [R, K], psum [experts]) with stable slot order."""
    R, K = topk_ids.shape
    dev = topk_ids.device
    local = topk_ids.long() - first_expert
    live = torch.arange(R, device=dev).unsqueeze(1) < num_valid.reshape(1, 1)
    keep = live & (local >= 0) & (local < experts)
    key = torch.where(keep, local, experts).reshape(-1)  # `experts` = dropped
    counts = torch.zeros(experts + 1, dtype=torch.long, device=dev)
    counts.scatter_add_(0, key, torch.ones_like(key))
    rows = counts[:experts]
    padded = (rows + align - 1) // align * align
    starts = torch.cumsum(padded, 0) - padded
    psum = (starts + rows).to(torch.int32)
    sorted_key, order = torch.sort(key, stable=True)
    first_slot = torch.cumsum(counts, 0) - counts
    rank_in_expert = torch.arange(key.numel(), device=dev) - first_slot[sorted_key]
    starts_ext = torch.cat((starts, starts.new_zeros(1)))
    row_sorted = torch.where(
        sorted_key < experts, starts_ext[sorted_key] + rank_in_expert, DROPPED_ROUTE_ROW
    )
    route_rows = torch.empty_like(key).scatter_(0, order, row_sorted)
    return route_rows.view(R, K).to(torch.int32), psum


def run_case(recv, num_valid, rank, seed):
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    first = rank * EPR
    t1, t2 = naive_tiles(recv, EPR, HIDDEN, INTER)
    align = max(t1.tile_m, t2.tile_m)
    m_rows = contiguous_rows(recv * TOPK, EPR, TOPK, align)

    wire = torch.randint(
        0, 256, (recv, HIDDEN // 2 + PAYLOAD_PAD), dtype=torch.uint8, device=dev
    )
    x = wire[:, : HIDDEN // 2]
    x_s_wire = torch.randint(
        100, 140, (recv, HIDDEN // 32 + SCALE_PAD), dtype=torch.uint8, device=dev
    )
    ids = torch.rand(recv, WORLD * EPR, device=dev).topk(TOPK, dim=-1).indices
    local_tok = torch.rand(recv, device=dev) < 0.25
    ids[:, -1] = torch.where(local_tok, first + EPR - 1, ids[:, -1])
    ids = ids.to(torch.int32).contiguous()
    nv = torch.full((1,), num_valid, dtype=torch.int32, device=dev)

    ref_rows, ref_psum = route_map(ids, nv, first, EPR, align)
    # recv row r is source rank r // max_tokens's token r % max_tokens
    max_tokens, units = recv // WORLD, 5
    wts = torch.rand(recv, TOPK, device=dev)
    comb_row0 = torch.tensor([0, 7, 100003, 4000], dtype=torch.int32, device=dev)
    errors = []
    for call in range(2):  # the second call checks that psum reset the counters
        scatter = None if call == 0 else (wts, comb_row0, max_tokens, units)
        got = naive_route_gather(
            x, x_s_wire, ids, nv, first_expert=first, experts=EPR, align=align,
            m_rows=m_rows, tile_m=t1.tile_m, tile_k=t1.tile_k, scatter=scatter,
        )  # fmt: skip
        rows, psum, a, a_scale = got[:4]
        torch.cuda.synchronize()
        if not torch.equal(psum, ref_psum):
            errors.append(f"call {call}: psum differs")
        if _counts(EPR, dev).any():
            errors.append(f"call {call}: counters not reset")
        kept = ref_rows >= 0
        if (
            not torch.equal(rows < 0, ~kept)
            or not (rows[~kept] == DROPPED_ROUTE_ROW).all()
        ):
            errors.append(f"call {call}: dropped routes differ")
            continue
        starts = ref_psum - torch.bincount(
            (ids.long() - first)[kept], minlength=EPR
        ).to(torch.int32)
        e = (ids.long() - first)[kept]
        r = rows[kept].long()
        if not ((r >= starts[e]) & (r < ref_psum[e])).all():
            errors.append(f"call {call}: a row outside its expert")
        if torch.unique(r).numel() != r.numel():
            errors.append(f"call {call}: two routes share a row")
        tok = kept.nonzero()[:, 0]
        if not torch.equal(a[r], x[tok]):
            errors.append(f"call {call}: payload rows differ")
        a_scale_rows = a_scale.permute(0, 2, 1, 3).reshape(m_rows, HIDDEN // 32)
        if not torch.equal(a_scale_rows[r], x_s_wire[tok, : HIDDEN // 32]):
            errors.append(f"call {call}: scale rows differ")
        if scatter is not None:
            row_map = got[4]
            k = kept.nonzero()[:, 1]
            dst = comb_row0[tok // max_tokens] + ((tok % max_tokens) * TOPK + k).to(torch.int32) * units
            if not torch.equal(row_map[r, 0], dst):
                errors.append(f"call {call}: row map destinations differ")
            if not torch.equal(row_map[r, 1].view(torch.float32), wts[kept]):
                errors.append(f"call {call}: row map weights differ")

    ok = not errors
    print(
        f"[{'PASS' if ok else 'FAIL'}] recv={recv} live={num_valid} rank={rank} align={align} "
        f"m_rows={m_rows} tile_k={t1.tile_k} local_routes={int((ref_rows >= 0).sum())}"
        + ("" if ok else ": " + "; ".join(errors)),
        flush=True,
    )
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--recv", type=int, nargs="+", default=[32, 1024, 4096, 4608, 8192])
    p.add_argument("--rank", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    cases = [(r, max(1, int(r * 0.8))) for r in args.recv] + [(1024, 1024), (1024, 0)]
    results = [
        run_case(r, nv, args.rank, args.seed + i) for i, (r, nv) in enumerate(cases)
    ]
    print(f"{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
