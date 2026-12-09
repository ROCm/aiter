"""Correctness of the naive MegaMoE transport (naive_moe_p2p: dispatch, combine,
reduce, combine_pull) on one GPU.

    HIP_VISIBLE_DEVICES=0 python cguo/test_naive_moe_p2p.py

Four plain buffers stand in for the four ranks' arenas (DSV4.1 Flash EP4 with
the shared expert fused: 97 experts per rank, top-7) and the peer table points
at them; the ranks run one after another where a barrier would order them.

Dispatch: on every rank, recv row s * max_tokens + t must hold source s's ids
and weights of token t (-1 ids past s's token count) and, when one of those ids
is on that rank, its fp4 / e8m0 row. Combine + reduce: with random rows standing
in for the expert results (in each rank's y region), every token must get the sum
of its rows on the ranks it went to, exactly (fp32 in rank order, then bf16).
Combine_pull, in both read modes (vgpr, tdm): the same rows, bitwise combine +
reduce's result, and every rank's ready slot must hold every rank's phase
afterwards. The ranks launch one after
another, so the host fills in the ready signals of the ranks that have not run
yet (a missing one traps after max_iters polls instead of hanging). Each case
runs twice, the second time with fewer tokens and the next phase, so a stale row
or signal of the first would show.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from naive_moe_p2p import (
    STAMP_FIELDS,
    STAMP_SLOTS,
    arena_layout,
    combine,
    combine_pull,
    dispatch,
    reduce,
    region,
)

HIDDEN, EPR, TOPK, WORLD = 5120, 97, 7, 4
MAX_ITERS = 1 << 20  # polls before a missing ready signal traps
READS = ("vgpr", "tdm")  # combine_pull read modes


def run_case(max_tokens, live, seed):
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    rows = WORLD * max_tokens
    lay = arena_layout(world=WORLD, max_tokens=max_tokens, hidden=HIDDEN, topk=TOPK)
    arenas = [torch.zeros(lay.total_bytes, dtype=torch.uint8, device=dev) for _ in range(WORLD)]
    peers = torch.tensor([a.data_ptr() for a in arenas], dtype=torch.int64, device=dev)
    recv = [
        (region(a, lay, "recv_x", torch.uint8, (rows, HIDDEN // 2)),
         region(a, lay, "recv_scale", torch.uint8, (rows, HIDDEN // 32)),
         region(a, lay, "recv_ids", torch.int32, (rows, TOPK)),
         region(a, lay, "recv_wts", torch.float32, (rows, TOPK)))
        for a in arenas
    ]  # fmt: skip
    combs = [region(a, lay, "comb", torch.bfloat16, (WORLD, max_tokens, HIDDEN)) for a in arenas]
    ys = [region(a, lay, "y", torch.bfloat16, (rows, HIDDEN)) for a in arenas]
    readys = [region(a, lay, "ready", torch.int64, (WORLD,)) for a in arenas]
    kw = dict(max_tokens=max_tokens, experts_per_rank=EPR)

    errors = []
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

        # random rows stand in for each rank's expert results (in its y region, where
        # the expert compute writes them), then back home
        outs = [torch.randn(rows, HIDDEN, device=dev).to(torch.bfloat16) for _ in range(WORLD)]
        for p in range(WORLD):
            ys[p].copy_(outs[p])
            combine(peers, lay, recv[p][2], ys[p], rank=p, **kw)
        torch.cuda.synchronize()
        pushed = []
        for s in range(WORLD):
            n = ids[s].shape[0]
            y = torch.full((max_tokens, HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev)
            got = reduce(combs[s], ids[s], y, experts_per_rank=EPR)
            torch.cuda.synchronize()
            pushed.append(got)
            ref = torch.zeros(n, HIDDEN, device=dev)
            for p in range(WORLD):
                used = ((ids[s] >= p * EPR) & (ids[s] < (p + 1) * EPR)).any(dim=1, keepdim=True)
                ref = ref + torch.where(used, outs[p][s * max_tokens :][:n].float(), 0.0)
            if not torch.equal(got, ref.to(torch.bfloat16)):
                errors.append(f"call {call}: rank {s}'s combined rows differ")
            if not y[n:].isnan().all():
                errors.append(f"call {call}: rank {s}'s rows past its tokens were written")

        # the same sums, pulled, once per read mode: phase is the barrier counter
        # after this layer's dispatch barrier; every pass takes the next one, so a
        # pass cannot get through on a ready signal of the pass before
        for r, read in enumerate(READS):
            phase = 2 + len(READS) * call + r
            for s in range(WORLD):
                n = ids[s].shape[0]
                readys[s][s + 1 :] = phase  # the ranks after s have not signalled yet
                y = torch.full((max_tokens, HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev)
                ph = torch.full((1,), phase, dtype=torch.int64, device=dev)
                # the second call also records the diagnostic stamps
                st = None
                if call == 1:
                    st = torch.zeros(STAMP_SLOTS, max_tokens, STAMP_FIELDS, dtype=torch.int64, device=dev)
                got = combine_pull(
                    peers, lay, ph, ids[s], y, rank=s, max_iters=MAX_ITERS, stamps=st, read=read,
                    **kw,
                )
                torch.cuda.synchronize()
                if st is not None:
                    row = st[phase % STAMP_SLOTS, :n]
                    mask = sum(
                        ((ids[s] >= p * EPR) & (ids[s] < (p + 1) * EPR)).any(dim=1).long() << p
                        for p in range(WORLD)
                    )
                    if not ((row[:, 1:6] >= row[:, 0:5]).all() and (row[:, 6] == phase).all()
                            and (row[:, 7] == s).all() and (row[:, 0] > 0).all()
                            and torch.equal(row[:, 8], mask)):  # fmt: skip
                        errors.append(f"call {call} {read}: rank {s}'s stamps are off")
                if not torch.equal(got, pushed[s]):
                    errors.append(f"call {call} {read}: rank {s}'s pulled rows differ from the pushed ones")
                if not y[n:].isnan().all():
                    errors.append(f"call {call} {read}: rank {s}'s pulled rows past its tokens were written")
                if ph.item() != phase:
                    errors.append(f"call {call} {read}: rank {s}'s pull changed the phase")
            for q in range(WORLD):
                if not (readys[q] == phase).all():
                    errors.append(f"call {call} {read}: rank {q}'s ready slots {readys[q].tolist()}, not {phase}")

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
