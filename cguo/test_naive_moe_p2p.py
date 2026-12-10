"""Correctness of the naive MegaMoE transport (naive_moe_p2p: plan, dispatch,
combine_pull) on one GPU.

    HIP_VISIBLE_DEVICES=0 python cguo/test_naive_moe_p2p.py

Four plain buffers stand in for the four ranks' arenas (DSV4.1 Flash EP4 with
the shared expert fused: 97 experts per rank, top-7) and the peer table points
at them; the ranks run one after another. A kernel waiting on a rank that has
not run yet finds its signal (and, for the plan, its route counts) filled in by
the host; a missing one traps after max_iters polls instead of hanging.

Plan: every rank's starts / psum must match the tile-padded scan of the route
counts over all ranks, the routes of source s on expert e must get exactly the
rows [start[e] + routes of the ranks before s, ... + its own), the counts must
reach every rank, its M tiles' row counts go back to 0 and its phase one up.
Dispatch: on every rank p, each route there must find its fp4 row and e8m0
scales (GEMM1's (M tile, K tile) layout) at its row, recv row s * max_tokens + t
its route rows (-1 off p and past s's token count) and weights, and each M tile
of p the number of rows it got. Combine_pull: with random rows standing in for
the expert results (in each rank's y region), every token must get the sum of its
rows on the ranks it went to, exactly (fp32 in rank order, then bf16), and every
rank's ready slot must hold every rank's phase afterwards. Each case runs twice,
the second time with fewer tokens and the next phase, so a stale row or signal
of the first would show.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from naive_mega_moe import contiguous_rows
from naive_moe_p2p import arena_layout, combine_pull, dispatch, plan, region

HIDDEN, EPR, TOPK, WORLD = 5120, 97, 7, 4
TILE_M, TILE_K = 32, 256  # GEMM1's tile at tpr 256; align = TILE_M
EXPERTS = WORLD * EPR
MAX_ITERS = 1 << 20  # polls before a missing signal traps


def run_case(max_tokens, live, seed):
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    rows = WORLD * max_tokens
    m_rows = contiguous_rows(rows * TOPK, EPR, TOPK, TILE_M)
    tiles = m_rows // TILE_M
    lay = arena_layout(
        world=WORLD, max_tokens=max_tokens, hidden=HIDDEN, topk=TOPK,
        experts_per_rank=EPR, m_rows=m_rows, tile_m=TILE_M,
    )  # fmt: skip
    arenas = [torch.zeros(lay.total_bytes, dtype=torch.uint8, device=dev) for _ in range(WORLD)]
    peers = torch.tensor([a.data_ptr() for a in arenas], dtype=torch.int64, device=dev)
    a_s = [
        (region(a, lay, "a", torch.uint8, (m_rows, HIDDEN // 2)),
         region(a, lay, "a_scale", torch.uint8, (tiles, HIDDEN // TILE_K, TILE_M, TILE_K // 32)),
         region(a, lay, "route_rows", torch.int32, (rows, TOPK)),
         region(a, lay, "recv_wts", torch.float32, (rows, TOPK)))
        for a in arenas
    ]  # fmt: skip
    hists = [region(a, lay, "hist", torch.int32, (2, WORLD, EXPERTS)) for a in arenas]
    tile_rows = [region(a, lay, "tile_rows", torch.int32, (tiles,)) for a in arenas]
    slots = [region(a, lay, "barrier", torch.int64, (WORLD,)) for a in arenas]
    ys = [region(a, lay, "y", torch.bfloat16, (rows, HIDDEN)) for a in arenas]
    readys = [region(a, lay, "ready", torch.int64, (WORLD,)) for a in arenas]
    kw = dict(max_tokens=max_tokens, experts_per_rank=EPR)

    errors = []
    for call, frac in enumerate((live, live / 2)):
        phase = 2 + call  # the plan's phase this call (advanced to phase + 1)
        par = phase % 2
        xs, ids, wts = [], [], []
        for s in range(WORLD):
            n = max(1, min(max_tokens, int(max_tokens * frac) - s))  # ranks differ a little
            xs.append((torch.randint(0, 256, (max_tokens, HIDDEN // 2), dtype=torch.uint8, device=dev),
                       torch.randint(100, 140, (max_tokens, HIDDEN // 32), dtype=torch.uint8, device=dev)))  # fmt: skip
            e = torch.rand(n, EXPERTS, device=dev).topk(TOPK, dim=-1).indices
            e[:, -1] = s * EPR + EPR - 1  # the token's own shared expert
            ids.append(e.to(torch.int32).contiguous())
            wts.append(torch.rand(n, TOPK, device=dev))

        # reference plan
        hist = torch.stack([torch.bincount(i.flatten().long(), minlength=EXPERTS) for i in ids])
        total = hist.sum(0).view(WORLD, EPR)
        padded = (total + TILE_M - 1) // TILE_M * TILE_M
        start = padded.cumsum(1) - padded  # [receiver, local expert]
        first = [(start.flatten() + hist[:s].sum(0)) for s in range(WORLD)]  # [global expert]

        plan_rows, starts, psums = [], [], []
        for s in range(WORLD):
            hists[s][par, s + 1 :] = hist[s + 1 :].to(torch.int32)  # not run yet
            slots[s][s + 1 :] = phase
            tile_rows[s].fill_(-7)  # stale counts must go
            plan_rows.append(torch.full((max_tokens, TOPK), -3, dtype=torch.int32, device=dev))
            starts.append(torch.empty(EPR, dtype=torch.int32, device=dev))
            psums.append(torch.empty(EPR, dtype=torch.int32, device=dev))
            ph = torch.full((1,), phase, dtype=torch.int64, device=dev)
            plan(peers, lay, ph, ids[s], plan_rows[s], starts[s], psums[s], rank=s,
                 align=TILE_M, max_iters=MAX_ITERS, **kw)  # fmt: skip
            torch.cuda.synchronize()
            if ph.item() != phase + 1:
                errors.append(f"call {call}: rank {s}'s plan left phase {ph.item()}")
            if not (torch.equal(starts[s].long(), start[s]) and torch.equal(psums[s].long(), start[s] + total[s])):
                errors.append(f"call {call}: rank {s}'s starts / psum differ")
            if not (tile_rows[s] == 0).all():
                errors.append(f"call {call}: rank {s}'s tile rows not cleared")
            n = ids[s].shape[0]
            g, r = ids[s].flatten().long(), plan_rows[s][:n].flatten().long()
            order = torch.argsort(g * m_rows + r)
            g, r = g[order], r[order]
            place = torch.arange(g.numel(), device=dev) - (hist[s].cumsum(0) - hist[s])[g]
            if not torch.equal(r, first[s][g] + place):
                errors.append(f"call {call}: rank {s}'s route rows differ")
            if not (plan_rows[s][n:] == -3).all():
                errors.append(f"call {call}: rank {s}'s plan wrote past its routes")
        for q in range(WORLD):
            if not (torch.equal(hists[q][par].long(), hist) and (slots[q] == phase).all()):
                errors.append(f"call {call}: rank {q}'s counts / barrier slots differ")

        for s in range(WORLD):
            dispatch(peers, lay, *xs[s], ids[s], wts[s], plan_rows[s], rank=s,
                     tile_m=TILE_M, tile_k=TILE_K, **kw)  # fmt: skip
        torch.cuda.synchronize()
        for p in range(WORLD):
            ra, rs, rr, rw = a_s[p]
            rs = rs.permute(0, 2, 1, 3).reshape(m_rows, HIDDEN // 32)  # one e8m0 row per row
            got_rows = []
            for s in range(WORLD):
                n, sl = ids[s].shape[0], slice(s * max_tokens, (s + 1) * max_tokens)
                here = ids[s] // EPR == p
                want = torch.where(here, plan_rows[s][:n], -1)
                if not (torch.equal(rr[sl][:n], want) and (rr[sl][n:] == -1).all()):
                    errors.append(f"call {call}: rank {p}'s route rows from rank {s} differ")
                if not torch.equal(rw[sl][:n], wts[s]):
                    errors.append(f"call {call}: rank {p}'s weights from rank {s} differ")
                r = plan_rows[s][:n][here].long()
                t = here.nonzero()[:, 0]
                if not torch.equal(ra[r], xs[s][0][t]):
                    errors.append(f"call {call}: rank {p}'s A rows from rank {s} differ")
                if not torch.equal(rs[r], xs[s][1][t]):
                    errors.append(f"call {call}: rank {p}'s A scales from rank {s} differ")
                got_rows.append(r)
            cnt = torch.bincount(torch.cat(got_rows) // TILE_M, minlength=tiles)
            if not torch.equal(tile_rows[p].long(), cnt):
                errors.append(f"call {call}: rank {p}'s M tile row counts differ")

    # random rows stand in for each rank's expert results (in its y region),
        # then pulled home; the plan's counter after this layer's plan
        phase += 1
        outs = [torch.randn(rows, HIDDEN, device=dev).to(torch.bfloat16) for _ in range(WORLD)]
        for p in range(WORLD):
            ys[p].copy_(outs[p])
        for s in range(WORLD):
            n = ids[s].shape[0]
            readys[s][s + 1 :] = phase  # the ranks after s have not signalled yet
            y = torch.full((max_tokens, HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev)
            ph = torch.full((1,), phase, dtype=torch.int64, device=dev)
            got = combine_pull(peers, lay, ph, ids[s], y, rank=s, max_iters=MAX_ITERS, **kw)
            torch.cuda.synchronize()
            ref = torch.zeros(n, HIDDEN, device=dev)
            for p in range(WORLD):
                used = ((ids[s] >= p * EPR) & (ids[s] < (p + 1) * EPR)).any(dim=1, keepdim=True)
                ref = ref + torch.where(used, outs[p][s * max_tokens :][:n].float(), 0.0)
            if not torch.equal(got, ref.to(torch.bfloat16)):
                errors.append(f"call {call}: rank {s}'s combined rows differ")
            if not y[n:].isnan().all():
                errors.append(f"call {call}: rank {s}'s rows past its tokens were written")
            if ph.item() != phase:
                errors.append(f"call {call}: rank {s}'s pull changed the phase")
        for q in range(WORLD):
            if not (readys[q] == phase).all():
                errors.append(f"call {call}: rank {q}'s ready slots {readys[q].tolist()}, not {phase}")

    ok = not errors
    print(
        f"[{'PASS' if ok else 'FAIL'}] max_tokens={max_tokens} live={live}"
        + ("" if ok else ": " + "; ".join(sorted(set(errors)))),
        flush=True,
    )
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, nargs="+", default=[8, 256, 1152])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    cases = [(t, 0.8) for t in args.tokens] + [(256, 1.0)]
    results = [run_case(t, live, args.seed + i) for i, (t, live) in enumerate(cases)]
    print(f"{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
