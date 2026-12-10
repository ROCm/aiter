"""Correctness of the naive MegaMoE transport (naive_moe_p2p: dispatch,
comb_scatter, combine) on one GPU.

    HIP_VISIBLE_DEVICES=0 python cguo/test_naive_moe_p2p.py

Four plain buffers stand in for the four ranks' arenas (DSV4.1 Flash EP4 with
the shared expert fused: 97 experts per rank, top-7) and the peer table points
at them; the ranks run one after another where a barrier would order them.

Dispatch: on every rank, recv row s * max_tokens + t must hold source s's ids
and weights of token t (-1 ids past s's token count) and, when one of those ids
is on that rank, its fp4 / e8m0 row. comb_scatter: TDM row row0[s] of its base
is rank s's comb region (the arenas are carved from one buffer, as the cco window
maps them into one VA range). Combine: with random rows standing in for the
weighted route results GEMM2 writes (in each rank's comb region), every token
must get the sum of its comb rows, exactly (fp32 in k order, then bf16; a -1 id's
row left out), and every rank's ready slot must hold every rank's phase
afterwards. The ranks launch one after another, so the host fills in the ready
signals of the ranks that have not run yet (a missing one traps after max_iters
polls instead of hanging). Each case runs twice, the second time with fewer
tokens and the next phase, so a stale row or signal of the first would show.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from naive_moe_p2p import arena_layout, comb_scatter, combine, dispatch, region

HIDDEN, EPR, TOPK, WORLD = 5120, 97, 7, 4
MAX_ITERS = 1 << 20  # polls before a missing ready signal traps


def run_case(max_tokens, live, seed):
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    rows = WORLD * max_tokens
    lay = arena_layout(world=WORLD, max_tokens=max_tokens, hidden=HIDDEN, topk=TOPK, experts_per_rank=EPR,
                       m_rows=32, tile_m=32)  # fmt: skip
    pitch = (lay.total_bytes + 4095) // 4096 * 4096  # a multiple of comb's TDM row
    pool = torch.zeros(WORLD * pitch, dtype=torch.uint8, device=dev)
    arenas = [pool[s * pitch :][: lay.total_bytes] for s in range(WORLD)]
    peers = torch.tensor([a.data_ptr() for a in arenas], dtype=torch.int64, device=dev)
    recv = [
        (region(a, lay, "recv_x", torch.uint8, (rows, HIDDEN // 2)),
         region(a, lay, "recv_scale", torch.uint8, (rows, HIDDEN // 32)),
         region(a, lay, "recv_ids", torch.int32, (rows, TOPK)),
         region(a, lay, "recv_wts", torch.float32, (rows, TOPK)))
        for a in arenas
    ]  # fmt: skip
    combs = [region(a, lay, "comb", torch.bfloat16, (max_tokens, TOPK, HIDDEN)) for a in arenas]
    readys = [region(a, lay, "ready", torch.int64, (WORLD,)) for a in arenas]
    kw = dict(max_tokens=max_tokens, experts_per_rank=EPR)

    errors = []
    cs = comb_scatter(peers, lay, max_tokens=max_tokens, hidden=HIDDEN, topk=TOPK)
    for q in range(WORLD):
        if cs.base + int(cs.row0[q]) * cs.stride != combs[q].data_ptr():
            errors.append(f"comb_scatter: rank {q}'s row0 misses its comb region")
    if cs.row_units * cs.stride != 2 * HIDDEN:
        errors.append(f"comb_scatter: {cs.row_units} rows of {cs.stride} B per comb slot")
    for call, frac in enumerate((live, live / 2)):
        xs, ids, wts = [], [], []
        for s in range(WORLD):
            n = max(1, min(max_tokens, int(max_tokens * frac) - s))  # ranks differ a little
            xs.append((torch.randint(0, 256, (max_tokens, HIDDEN // 2), dtype=torch.uint8, device=dev),
                       torch.randint(100, 140, (max_tokens, HIDDEN // 32), dtype=torch.uint8, device=dev)))  # fmt: skip
            e = torch.rand(n, WORLD * EPR, device=dev).topk(TOPK, dim=-1).indices
            e[:, -1] = s * EPR + EPR - 1  # the token's own shared expert
            ids.append(e.to(torch.int32).contiguous())
            wts.append(torch.rand(n, TOPK, device=dev))
            dispatch(peers, lay, *xs[s], ids[s], wts[s], rank=s, **kw)
        torch.cuda.synchronize()

        for p in range(WORLD):
            rx, rs, rid, rw = recv[p]
            for s in range(WORLD):
                n, sl = ids[s].shape[0], slice(s * max_tokens, (s + 1) * max_tokens)
                if not (torch.equal(rid[sl][:n], ids[s]) and (rid[sl][n:] == -1).all()):
                    errors.append(f"call {call}: rank {p}'s ids from rank {s} differ")
                if not torch.equal(rw[sl][:n], wts[s]):
                    errors.append(f"call {call}: rank {p}'s weights from rank {s} differ")
                hit = ((ids[s] >= p * EPR) & (ids[s] < (p + 1) * EPR)).any(dim=1)
                if not (torch.equal(rx[sl][:n][hit], xs[s][0][:n][hit])
                        and torch.equal(rs[sl][:n][hit], xs[s][1][:n][hit])):  # fmt: skip
                    errors.append(f"call {call}: rank {p}'s rows from rank {s} differ")

        # random rows stand in for the weighted routes GEMM2 writes into each
        # rank's comb region, then summed; phase is the barrier counter after
        # this layer's dispatch barrier, one more each call
        phase = 2 + call
        for q in range(WORLD):
            combs[q].copy_(torch.randn(max_tokens, TOPK, HIDDEN, device=dev).to(torch.bfloat16))
        for s in range(WORLD):
            n = ids[s].shape[0]
            cid = ids[s].clone()
            if call == 1:
                cid[0, 0] = -1  # a dropped route: its slot must not count
            readys[s][s + 1 :] = phase  # the ranks after s have not signalled yet
            y = torch.full((max_tokens, HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev)
            ph = torch.full((1,), phase, dtype=torch.int64, device=dev)
            got = combine(peers, lay, ph, cid, y, rank=s, max_iters=MAX_ITERS, **kw)
            torch.cuda.synchronize()
            ref = torch.zeros(n, HIDDEN, device=dev)
            for k in range(TOPK):
                ref = ref + torch.where(cid[:, k : k + 1] >= 0, combs[s][:n, k].float(), 0.0)
            if not torch.equal(got, ref.to(torch.bfloat16)):
                errors.append(f"call {call}: rank {s}'s combined rows differ")
            if not y[n:].isnan().all():
                errors.append(f"call {call}: rank {s}'s rows past its tokens were written")
            if ph.item() != phase:
                errors.append(f"call {call}: rank {s}'s combine changed the phase")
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
