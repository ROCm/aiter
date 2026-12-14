# SPDX-License-Identifier: MIT
"""Correctness of AllReduceAttnRes (aiter/ops/flydsl/fused_ar_attn_res.py) on one node.

The fused kernel runs up to FUSED_MAX_TOKENS tokens; above that the op returns None and the caller keeps its own
all-reduce + read, which the test checks too. Every call gets new inputs, so a kernel that reads a peer's data
from an earlier call fails; the same holds for CUDA-graph replays. The reference reduces in fp32 over the ranks,
rounds the sum and the prefix to bf16 as the op does, and runs the read in fp64. Fused calls: the prefix bit for
bit, the read within 0.03 of the reference. As in tensor parallelism, the weights, the residual and the bank are the
same on every rank and only the partial sums differ; every rank is graded. The CUDA graph holds several calls with
different nvb, so a call that reuses an earlier call's slots or flags fails. The public entry point
CustomAllreduce.fused_allreduce_attn_res is checked the same way. A row must give the same bits at any batch size.

    python op_tests/multigpu_tests/test_fused_ar_attn_res.py --tp 8
"""

import argparse

import torch
import torch.distributed as dist
from torch.multiprocessing import Pool, set_start_method

H = 7168
NB = 9
TOL = 3e-2
CASES_M = (1, 3, 8, 9, 28, 32)
CASES_NVB = tuple(range(1, 9))
GRAPH_M = (1, 8)
GRAPH_NVB = (1, 5, 8)  # one call each, captured in one graph
FACADE_M = (1, 8, 9)
# The facade from the policy file (attn_res_policy): (place, tokens, nvb, fused?)
POLICY_CASES = (
    ("after_attention", 1024, 1, True),
    ("after_attention", 2048, 2, False),
    ("after_attention", 2048, 3, True),
    ("after_moe", 1024, 8, False),
    ("after_moe", 2048, 3, True),
    ("after_moe", 4096, 8, False),
    ("after_attention", 4096, 8, False),
    ("after_moe", 4, 8, False),
)


def _reference(parts_sum, residual, bank, nvb, cw, ow, eps=1e-6):
    prefix = (residual.float() + parts_sum.bfloat16().float()).bfloat16()
    cand = torch.cat([bank[:, :nvb], prefix[:, None]], 1).double()
    dot = (cand * cw.double()).sum(-1)
    score = dot / torch.sqrt((cand * cand).sum(-1) / H + eps)
    w = torch.softmax(score, -1)
    mix = (w[..., None] * cand).sum(1)
    out = mix / torch.sqrt((mix * mix).sum(-1, keepdim=True) / H + eps) * ow.double()
    return out, prefix


def _worker(rank, world, init_method):
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "gloo", init_method=init_method, world_size=world, rank=rank
    )
    group = dist.group.WORLD
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    from aiter.ops.flydsl.fused_ar_attn_res import FUSED_MAX_TOKENS, AllReduceAttnRes

    ca = CustomAllreduce(group, dev)
    op = AllReduceAttnRes(
        group=group,
        device=dev,
        rank=rank,
        world_size=world,
        hidden=H,
    )
    # shared: the same stream on every rank (weights, residual, bank); own: this rank's partial sums
    shared = torch.Generator().manual_seed(1000)
    own = torch.Generator().manual_seed(2000 + rank)

    def rnd(*shape, scale=1.0, gen=shared):
        return (torch.randn(*shape, generator=gen) * scale).to(dev)

    cw = rnd(H, scale=0.05).float()
    ow = (1.0 + 0.1 * rnd(H)).float()

    def fresh(m, inp, residual, bank):
        inp.copy_(rnd(m, H, scale=2.0, gen=own))
        residual.copy_(rnd(m, H, scale=4.0))
        bank.copy_(rnd(m, NB, H, scale=4.0))
        parts = inp.float().cpu()
        dist.all_reduce(parts, op=dist.ReduceOp.SUM, group=group)
        return parts.to(dev)

    def check(tag, got, parts_sum, inp, residual, bank, nvb):
        if not op.fuses(inp.shape[0], nvb):
            return (tag + " returns None", 0.0, True, got is None)
        if got is None:
            return (tag + " returned None", float("nan"), False, False)
        ref_out, ref_prefix = _reference(parts_sum, residual, bank, nvb, cw, ow)
        e_out = (got[0].double() - ref_out).abs().max().item()
        exact = torch.equal(got[1], ref_prefix)
        return (tag, e_out, exact, e_out <= TOL and exact)

    rows = []
    for m in CASES_M:
        for nvb in CASES_NVB:
            inp = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
            residual = torch.empty_like(inp)
            bank = torch.empty(m, NB, H, dtype=torch.bfloat16, device=dev)
            branch = "fused" if op.fuses(m, nvb) else "not fused"
            for call in range(3):
                s = fresh(m, inp, residual, bank)
                got = op(inp, residual, bank, nvb, cw, ow)
                torch.cuda.synchronize()
                rows.append(
                    check(
                        f"M={m} nvb={nvb} {branch} eager call {call}",
                        got,
                        s,
                        inp,
                        residual,
                        bank,
                        nvb,
                    )
                )
    # Batch invariance: the rows of a batch of k give the same bits as the same rows inside a batch of
    # FUSED_MAX_TOKENS (a row's sums must not depend on the batch size).
    nvb, mb = 8, FUSED_MAX_TOKENS
    inp = torch.empty(mb, H, dtype=torch.bfloat16, device=dev)
    residual = torch.empty_like(inp)
    bank = torch.empty(mb, NB, H, dtype=torch.bfloat16, device=dev)
    fresh(mb, inp, residual, bank)
    full = op(inp, residual, bank, nvb, cw, ow)[0].clone()
    for k in range(1, mb):
        got = op(inp[:k].clone(), residual[:k].clone(), bank[:k].clone(), nvb, cw, ow)
        torch.cuda.synchronize()
        same = torch.equal(got[0], full[:k])
        diff = (got[0].float() - full[:k].float()).abs().max().item()
        rows.append(
            (f"M={k} nvb={nvb} rows equal to the same rows of M={mb}", diff, same, same)
        )
    # The public entry point: CustomAllreduce.fused_allreduce_attn_res runs the fused kernel where it takes the
    # shapes and returns None elsewhere, so the caller keeps its own all-reduce + read.
    for m in FACADE_M:
        nvb = 8
        inp = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
        residual = torch.empty_like(inp)
        bank = torch.empty(m, NB, H, dtype=torch.bfloat16, device=dev)
        s = fresh(m, inp, residual, bank)
        got = ca.fused_allreduce_attn_res(inp, residual, bank, nvb, cw, ow)
        torch.cuda.synchronize()
        tag = f"M={m} nvb={nvb} CustomAllreduce.fused_allreduce_attn_res"
        rows.append(check(tag, got, s, inp, residual, bank, nvb))
    # The policy: prefill through FusedARAttnRes where it pays, None elsewhere, at both places of a layer.
    for place, m, nvb, fused in POLICY_CASES:
        inp = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
        residual = torch.empty_like(inp)
        bank = torch.empty(m, NB, H, dtype=torch.bfloat16, device=dev)
        s = fresh(m, inp, residual, bank)
        got = ca.fused_allreduce_attn_res(inp, residual, bank, nvb, cw, ow, place=place)
        torch.cuda.synchronize()
        tag = f"M={m} nvb={nvb} {place} policy {'fused' if fused else 'None'}"
        if not fused:
            rows.append((tag, 0.0, True, got is None))
            continue
        if got is None:
            rows.append((tag + " returned None", float("nan"), False, False))
            continue
        ref_out, ref_prefix = _reference(s, residual, bank, nvb, cw, ow)
        e_out = (got[0].double() - ref_out).abs().max().item()
        exact = torch.equal(got[1], ref_prefix)
        rows.append((tag, e_out, exact, e_out <= TOL and exact))
    for m in GRAPH_M:
        calls = []
        for nvb in GRAPH_NVB:
            inp = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
            residual = torch.empty_like(inp)
            bank = torch.empty(m, NB, H, dtype=torch.bfloat16, device=dev)
            fresh(m, inp, residual, bank)
            op(inp, residual, bank, nvb, cw, ow)  # warm up: build before capture
            calls.append((nvb, inp, residual, bank))
        torch.cuda.synchronize()
        dist.barrier(group=group)
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with ca.capture(), torch.cuda.graph(graph, stream=stream):
            outs = [
                op(inp, residual, bank, nvb, cw, ow)
                for nvb, inp, residual, bank in calls
            ]
        torch.cuda.current_stream().wait_stream(stream)
        for replay in range(3):
            sums = [fresh(m, inp, residual, bank) for _, inp, residual, bank in calls]
            for got in outs:
                got[0].fill_(float("nan"))
            torch.cuda.synchronize()
            dist.barrier(group=group)
            graph.replay()
            torch.cuda.synchronize()
            for (nvb, inp, residual, bank), got, s in zip(calls, outs, sums):
                rows.append(
                    check(
                        f"M={m} nvb={nvb} fused graph replay {replay}"
                        f" (call {GRAPH_NVB.index(nvb) + 1} of {len(GRAPH_NVB)})",
                        got,
                        s,
                        inp,
                        residual,
                        bank,
                        nvb,
                    )
                )
    dist.barrier(group=group)
    op.close()
    ca.close()
    return rows, FUSED_MAX_TOKENS


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--tp", type=int, default=8)
    args = parser.parse_args()
    set_start_method("spawn", force=True)
    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(processes=args.tp) as pool:
        results = pool.starmap(
            _worker, [(r, args.tp, init_method) for r in range(args.tp)]
        )
    # every rank graded: a case passes when it passes on all ranks; the error shown is the largest over the ranks
    max_fused = results[0][1]
    rows = []
    for per_rank in zip(*(r[0] for r in results)):
        tag = per_rank[0][0]
        e_out = max(r[1] for r in per_rank)
        exact = all(r[2] for r in per_rank)
        ok = all(r[3] for r in per_rank)
        bad = [k for k, r in enumerate(per_rank) if not r[3]]
        rows.append(
            (tag + (f" (fails on ranks {bad})" if bad else ""), e_out, exact, ok)
        )
    print(
        f"| case (FUSED_MAX_TOKENS = {max_fused}, tp {args.tp}) | out max_abs | prefix exact | pass |"
    )
    print("|---|---|---|---|")
    for tag, e_out, exact, ok in rows:
        print(f"| {tag} | {e_out:.4f} | {exact} | {ok} |")
    fails = [r for r in rows if not r[3]]
    print(f"{len(rows) - len(fails)} of {len(rows)} passed")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
