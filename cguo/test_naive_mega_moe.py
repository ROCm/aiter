"""naive MegaMoE 的正确性和计时（8 卡，torchrun --nproc-per-node 8）。

输入、权重、fp32 参考和计时都直接用仓库 op_tests/multigpu_tests/test_mega_moe_v2.py 里的函数，和
`--suite routes --time-only` 同一口径：一个 CUDA graph 录 50 次调用，回放 15 次取中位数，8 个 rank 取最大。

  torchrun --nproc-per-node 8 test_naive_mega_moe.py --tokens 224
  # 打点（FlyDSL ktrace），输出每个 rank 一个 pickle，再用 analyze_naive_ktrace.py 分析：
  FLYDSL_KTRACE_ENABLE=1 FLYDSL_KTRACE_BUFFER_BYTES=1073741824 NAIVE_KTRACE_OUT=<目录> \\
      torchrun --nproc-per-node 8 test_naive_mega_moe.py --tokens 224 --ktrace
"""

import argparse
import os
import pickle
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "op_tests", "multigpu_tests"))
import test_mega_moe_v2 as repo  # noqa: E402

from naive_mega_moe import HEAD_STRIDE, ST_XCD_HEAD, STATE_WORDS, NaiveMegaMoE  # noqa: E402

def network():
    return repo.NETWORKS["v41_flash"]


def ktrace_dump(fn, n, rank, device, out_dir, calls=6, trials=7):
    """和 worktree 里 _ktrace_dump 相同：一个 graph 录 calls 次调用，每次 trial 清空 trace 缓冲后回放一次。"""
    from flydsl.expr.ktrace_common import name_table
    from flydsl.expr.rocdl import ktrace_emit

    for _ in range(3):
        fn()
    repo._barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
        for _ in range(calls):
            fn()
    for _ in range(3):
        graph.replay()
    repo._barrier()
    buf = ktrace_emit.current_buffer()
    if buf is None:
        raise RuntimeError("没有 ktrace 缓冲：需要 FLYDSL_KTRACE_ENABLE=1")
    times = []
    for _ in range(trials):
        repo._barrier()
        buf.reset()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        repo._barrier()
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / calls)
    repo._barrier()
    claimed = buf.claimed_waves()
    records = buf.read_records()
    names = name_table()
    del graph
    compact = [(r["dispatch_id"], r["block"][0], r["wave_id"], r["event_id"], r["kind"], r["ts"], r["payload"],
                r["xcc_id"]) for r in records]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"ktrace_bs{n}_rank{rank}.pkl"), "wb") as f:
        pickle.dump({"n": n, "route": "naive", "rank": rank, "calls": calls, "names": names, "records": compact,
                     "times_us": times, "claimed": claimed}, f)
    med = sorted(times)[len(times) // 2]
    worst = repo._reduce_float(med, device, dist.ReduceOp.MAX)
    if rank == 0:
        print(f"[KTRACE] bs/rank={n} naive traced_us={worst:.1f} (median of {trials}, max over ranks) "
              f"records={len(compact)} waves_per_partition_max={max(claimed)} partitions={len(claimed)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=lambda s: [int(v) for v in s.split(",")], default=[224])
    parser.add_argument("--mtpr", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rtol", type=float, default=0.08)
    parser.add_argument("--calls", type=int, default=50)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--repeat-check", type=int, default=5, help="连续调用多少次后再查一次结果（查计数器复位）")
    parser.add_argument("--ktrace", action="store_true")
    parser.add_argument("--no-time", action="store_true")
    args = parser.parse_args()

    rank, world, device = repo._setup_dist()
    net = network()
    D, I, E, K = net["model_dim"], net["inter_dim"], net["experts"], net["topk"]
    limit = net.get("swiglu_limit", 0.0)
    epr = E // world
    failures = []
    try:
        weights = repo._quantize_weights(D, I, epr, rank, args.seed, device)
        w1_q, w1_scale, w2_q, w2_scale = weights[4:]
        moe = NaiveMegaMoE(rank=rank, world_size=world, model_dim=D, inter_dim=I, experts=E, topk=K,
                           mtpr=args.mtpr, swiglu_limit=limit, device=device)
        moe.bind_weights(w1_q.view(torch.uint8), w1_scale.view(torch.uint8), w2_q.view(torch.uint8),
                         w2_scale.view(torch.uint8))
        if rank == 0:
            print(f"[NAIVE] v41_flash EP{world}: model_dim={D} inter_dim={I} experts={E} topk={K} "
                  f"swiglu_limit={limit} mtpr={args.mtpr} grid={moe.grid} producers={moe.producers}", flush=True)
        for n in args.tokens:
            x, w, ids = repo._make_inputs(n, D, E, K, rank, args.seed, device, force_fanout_boundary=False,
                                          inject_invalid_route=False, force_padding_boundary=False)
            ref = repo._reference(x, w, ids, (w1_q, w1_scale, w2_q, w2_scale), rank, world, D, I, E, limit)
            out = moe(x, w, ids).clone()
            torch.cuda.synchronize()
            repo._barrier()
            rel = repo._rel_l2(out, ref)
            for _ in range(args.repeat_check):
                again = moe(x, w, ids)
            torch.cuda.synchronize()
            repo._barrier()
            # A stale queue head can skip work and leave a matching output from a prior call.
            heads = moe.state[ST_XCD_HEAD:STATE_WORDS:HEAD_STRIDE]
            assert repo._all_ranks((heads == 0).all(), device), "XCD queue head was not reset"
            rel_again = repo._rel_l2(again, ref)
            same = repo._all_ranks(torch.equal(again, out), device)
            # 同一参考，但把输入和 GEMM1 输出按 MXFP8 舍入：剩下的差异才是 kernel 自己的误差
            ref_q = repo._reference(x, w, ids, (w1_q, w1_scale, w2_q, w2_scale), rank, world, D, I, E, limit,
                                    quantize=("fp8", "fp8"))
            rel_q = repo._rel_l2(out, ref_q)
            ok = rel < args.rtol and rel_again < args.rtol and repo._all_ranks(torch.isfinite(out).all(), device)
            if rank == 0:
                print(f"[ACC] bs/rank={n} relL2_vs_fp32_ref={rel:.6f} vs_mx_rounded_ref={rel_q:.6f} "
                      f"after {args.repeat_check} more calls {rel_again:.6f} bit-identical={same} "
                      f"{'PASS' if ok else 'FAIL'}", flush=True)
            if not ok:
                failures.append(n)
            if args.ktrace:
                ktrace_dump(lambda: moe(x, w, ids), n, rank, device, os.environ["NAIVE_KTRACE_OUT"])
            elif not args.no_time:
                us = repo._time_replays(lambda: moe(x, w, ids), args.calls, args.trials, device)
                if rank == 0:
                    print(f"[TIME] bs/rank={n:5d} naive={us:8.1f}us (median of {args.trials}, max over ranks)",
                          flush=True)
        if rank == 0:
            print(f"[RESULT] {'ALL PASS' if not failures else 'FAIL ' + str(failures)}", flush=True)
    finally:
        repo._cleanup()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
