# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx942 sparse MLA: stock aiter vs this PR's FlyDSL ping-pong kernel, and aiter's route.

out[t] = softmax(scale * q[t] . kv[idx[t]]^T) @ kv[idx[t]], bf16, H=16, D=512, rope-free
(GLM-5.3-Flash), uniform top-k. For every index pattern x --topk x --tokens it times
  stock  what sparse_mla_fwd runs on gfx942 without this PR: the Gluon kernel (split-K),
         timed with the FlyDSL route turned off
  pr     this PR's FlyDSL 8-wave ping-pong kernel (sparse_mla_pp_fwd_flydsl)
and calls sparse_mla_fwd as is, to show which of the two aiter now routes the call to.
The legend under the tables explains the columns; a summary closes the run: per pattern,
the calls aiter routes to pr and the geometric mean of their speedup.

Index patterns (--pattern), over one KV pool of 3640 blocks x 1152 rows (~4 GiB):
  paged    production chunked prefill. A 131,072-token request owns ~114 blocks at random
           positions, the chunk of T queries is its last T positions, and each query reads
           top-k distinct rows drawn from its causal prefix: neighbouring queries read
           nearly the same rows at the same list position.
  uniform  each query reads top-k distinct rows drawn from the first --uniform-gib GiB of
           the pool, one table per size: no locality between queries, so the hit rate is
           set by the pool size alone (0.25 GiB fits the 256 MiB Infinity Cache).
           Prefill numbers on uniform indices do not carry over to serving.

Every call is checked against an fp32 torch oracle on the first and last --check-tokens
tokens. The L2 / Infinity Cache is flushed before every timed call unless --no-flush.
Only the table is printed: library and profiler output (written straight to the process's
stdout / stderr) goes to a log file, named on failure; --verbose shows it instead.

    python op_tests/op_benchmarks/flydsl/bench_sparse_mla.py      # the default sweep
    python op_tests/op_benchmarks/flydsl/bench_sparse_mla.py --pattern paged --topk 2048
    python op_tests/op_benchmarks/flydsl/bench_sparse_mla.py --pattern uniform --uniform-gib 2
    python op_tests/op_benchmarks/flydsl/bench_sparse_mla.py --topk 256 -t 576 640 --sink
"""

import argparse
import contextlib
import math
import os
import sys
import tempfile
import traceback

H, D = 16, 512
PAGE = 1152
MAX_POOL = (1 << 31) // D - 1  # the kernels' int32 element offsets
ATOL = RTOL = 1e-2
PATTERNS = ("paged", "uniform")
LEGEND = """\
  route    the kernel aiter's sparse_mla_fwd ran for the call (from the profiled kernel
           names): stock or pr; "!" marks a call it routed otherwise than
           sparse_mla_pp_preferred says
  dev us   kernel time on the GPU per call (torch profiler, mean): what the route compares
  speedup  stock us / pr us, on device time (under dev us) and on wall time (under
           wall us), for calls aiter routes to pr; "-" where it keeps stock
  wall us  CUDA-event median around the whole call, including the wrapper's host work,
           which dominates small calls
  max|err| largest |out - ref| of the kernel, ref the fp32 torch oracle, over the first
           and last --check-tokens tokens (all heads and dims). An element passes when
           |out - ref| <= atol + rtol * |ref|, atol = rtol = 1e-2: at |ref| ~ 1 that is
           0.02, about 2.5 bf16 ulps (the outputs are bf16)
  ok       every checked element of aiter's, stock's and pr's outputs passes; else BAD,
           counted in the closing lines, and the run exits 1"""


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--gpu", type=int, default=None, help="HIP_VISIBLE_DEVICES for the run"
    )
    p.add_argument(
        "--pattern", nargs="+", choices=list(PATTERNS), default=list(PATTERNS)
    )
    p.add_argument("--uniform-gib", type=float, nargs="+", default=[0.25, 1.0, 4.0],
                   help="uniform: pool sizes, one table each (at most 4)")  # fmt: skip
    p.add_argument("--topk", type=int, nargs="+", default=[128, 256, 512, 1024, 2048],
                   help="top-k per query, multiples of 32")  # fmt: skip
    p.add_argument("-t", "--tokens", type=int, nargs="+",
                   default=[256, 512, 1024, 4096, 16384])  # fmt: skip
    p.add_argument("--seq-len", type=int, default=131072, help="request length")
    p.add_argument("--sink", action="store_true", help="add a per-head attn_sink")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--flush", action=argparse.BooleanOptionalAction, default=True,
                   help="cold L2 / MALL before every timed call")  # fmt: skip
    p.add_argument("--check-tokens", type=int, default=128, help="0 skips the check")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true",
                   help="show library and profiler output instead of logging it")  # fmt: skip
    return p.parse_args(argv)


def make_indices(torch, pattern, n_tok, rows, topk, seq_len, gen):
    """[n_tok * topk] int32 slot ids for one chunk over the first ``rows`` pool rows
    (see the module docstring)."""
    dev = "cuda"
    if pattern == "uniform":
        draw = torch.randint(
            0, rows - topk + 1, (n_tok, topk), device=dev, generator=gen
        )
        slots = draw.sort(dim=1).values + torch.arange(topk, device=dev)
        return slots.to(torch.int32).reshape(-1).contiguous()
    n_blocks, blocks = rows // PAGE, -(-seq_len // PAGE)
    if seq_len - n_tok + 1 < topk:
        raise ValueError(f"prefix {seq_len - n_tok + 1} < topk {topk}")
    table = torch.randperm(n_blocks, device=dev, generator=gen)[:blocks]
    # query t is position seq_len - n_tok + t: it reads from its prefix [0, that + 1)
    prefix = (seq_len - n_tok + torch.arange(n_tok, device=dev) + 1).unsqueeze(1)
    rand = torch.rand(n_tok, topk, device=dev, generator=gen)
    draw = (rand * (prefix - topk + 1)).long().sort(dim=1).values
    logical = draw + torch.arange(topk, device=dev)  # distinct, ascending
    phys = table[logical // PAGE] * PAGE + logical % PAGE
    return phys.to(torch.int32).reshape(-1).contiguous()


def reference(torch, q, kv, idx, topk, scale, sink, chunk=64):
    """fp32 torch oracle, chunked over tokens."""
    rows = idx.view(q.shape[0], topk).long()
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    for t0 in range(0, q.shape[0], chunk):
        g = kv[rows[t0 : t0 + chunk]].float()
        s = torch.einsum("thd,tkd->thk", q[t0 : t0 + chunk].float(), g) * scale
        if sink is not None:
            sk = sink.float().view(1, H, 1).expand(s.shape[0], H, 1)
            p = torch.softmax(torch.cat([s, sk], -1), -1)[..., :topk]
        else:
            p = torch.softmax(s, -1)
        out[t0 : t0 + chunk] = torch.einsum("thk,tkd->thd", p, g)
    return out


def check(torch, fn, q, kv, idx, topk, scale, sink, n_check):
    """(max |out - oracle|, all within tolerance) on the first and last n_check tokens."""
    out = fn()
    n_tok, err, ok = q.shape[0], 0.0, True
    for t0 in sorted({0, max(0, n_tok - n_check)}):
        t1 = min(t0 + n_check, n_tok)
        ref = reference(
            torch, q[t0:t1], kv, idx[t0 * topk : t1 * topk], topk, scale, sink
        )
        diff = (out[t0:t1].float() - ref).abs()
        ok &= bool((diff <= ATOL + RTOL * ref.abs()).all())
        err = max(err, diff.max().item())
    return err, ok


def wall_us(torch, fn, iters, warmup, flush):
    """CUDA-event median per call, including the wrapper's host work."""
    buf = torch.empty(512 << 20, dtype=torch.uint8, device="cuda") if flush else None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    en = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if buf is not None:
            buf.fill_(i & 0xFF)  # evicts L2 and the 256 MiB Infinity Cache
        st[i].record()
        fn()
        en[i].record()
    torch.cuda.synchronize()
    ts = sorted(s.elapsed_time(e) * 1e3 for s, e in zip(st, en))
    return ts[len(ts) // 2]


def device_us(torch, fn, iters, flush):
    """(mean device time per call, kernel names) of the sparse MLA kernels fn launches
    (their names contain "sparse_mla"), from the torch profiler."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    buf = torch.empty(512 << 20, dtype=torch.uint8, device="cuda") if flush else None
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for i in range(iters):
            if buf is not None:
                buf.fill_(i & 0xFF)
            fn()
        torch.cuda.synchronize()
    events = [
        e
        for e in prof.key_averages()
        if e.device_type == DeviceType.CUDA and "sparse_mla" in e.key
    ]
    total = sum(e.self_device_time_total for e in events)
    return total / iters, {e.key for e in events}


@contextlib.contextmanager
def gluon_only():
    """sparse_mla_fwd with its gfx942 FlyDSL route turned off."""
    import aiter.ops.triton.attention.sparse_mla as smd

    gate = smd._sparse_mla_fwd_gfx942_pp
    smd._sparse_mla_fwd_gfx942_pp = lambda *args, **kwargs: None
    try:
        yield
    finally:
        smd._sparse_mla_fwd_gfx942_pp = gate


def candidates(sparse_mla_fwd, pp_fwd, q, kv, idx, indptr, out, scale, sink):
    """name -> one call. aiter: sparse_mla_fwd as callers see it, with its gfx942 route."""

    def aiter():
        return sparse_mla_fwd(
            q, kv, indptr, idx, scale, qk_rope_head_dim=0, attn_sink=sink
        )[0]

    def stock():
        with gluon_only():
            return aiter()

    def pr():
        return pp_fwd(q, kv, idx, out, softmax_scale=scale, attn_sink=sink)

    return {"aiter": aiter, "stock": stock, "pr": pr}


# two header lines, then one row per (topk, T); widths shared by both
HEAD1 = f"{'':12} {'':6} | {'dev us':^23} | {'wall us':^23} | {'max|err|':^17}"
HEAD2 = (f"{'topk':>5} {'T':>6} {'route':>6} | {'stock':>7} {'pr':>7} {'speedup':>7} | "
         f"{'stock':>7} {'pr':>7} {'speedup':>7} | {'stock':>8} {'pr':>8} {'ok':>3}")  # fmt: skip


def emit_summary(emit, routed, titles):
    """Per section and overall: the calls aiter routes to pr, and the geometric mean,
    min and max of their speedup on device time and on wall time."""

    def gmean(xs):
        return math.exp(sum(math.log(x) for x in xs) / len(xs))

    emit("\nsummary: speedup (stock us / pr us) of the calls aiter routes to pr")
    head = (f"{'pattern':<18} {'calls':>5} | {'dev geomean':>11} {'min':>6} {'max':>6} | "
            f"{'wall geomean':>12} {'min':>6} {'max':>6}")  # fmt: skip
    emit(head)
    emit("-" * len(head))
    rows = [(t, routed[t]) for t in titles if t in routed]
    every = [r for _, rs in rows for r in rs]
    for title, rs in rows + ([("all", every)] if len(rows) > 1 else []):
        dev, wall = [d for d, _ in rs], [w for _, w in rs]
        emit(f"{title:<18} {len(rs):>5} | {gmean(dev):>10.2f}x {min(dev):>5.2f}x "
             f"{max(dev):>5.2f}x | {gmean(wall):>11.2f}x {min(wall):>5.2f}x "
             f"{max(wall):>5.2f}x")  # fmt: skip
    if not every:
        emit("(no call was routed to pr)")


def run_bench(args, emit=print):
    import torch
    import triton  # noqa: F401  # load before torch: this HIP image aborts otherwise

    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.ops.flydsl.sparse_mla_pp import (
        sparse_mla_pp_fwd_flydsl,
        sparse_mla_pp_preferred,
    )
    from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd

    if get_gfx_runtime() != "gfx942":
        emit(f"the FlyDSL ping-pong kernel is gfx942-only, got {get_gfx_runtime()}")
        return 2
    if any(k % 32 for k in args.topk):
        emit("every topk must be a multiple of 32")
        return 2
    pool = MAX_POOL - MAX_POOL % PAGE
    sections = [("paged", "paged", pool)] if "paged" in args.pattern else []
    for gib in args.uniform_gib if "uniform" in args.pattern else []:
        rows = min(pool, int(gib * (1 << 30)) // (D * 2))
        if rows < max(args.topk):
            emit(f"--uniform-gib {gib}: {rows} rows is below topk {max(args.topk)}")
            return 2
        sections.append((f"uniform {gib:g} GiB", "uniform", rows))

    torch.set_default_device("cuda")
    props = torch.cuda.get_device_properties(0)
    emit(f"{props.name} ({props.gcnArchName}), {props.multi_processor_count} CUs; "
         f"H={H} D={D} sink={args.sink} flush={args.flush}; KV pool {pool:,} rows "
         f"({pool * D * 2 / (1 << 30):.1f} GiB), {args.seq_len:,}-token requests")  # fmt: skip

    gen = torch.Generator(device="cuda")
    gen.manual_seed(args.seed)
    scale = D**-0.5
    kv = torch.randn(pool, D, generator=gen).to(torch.bfloat16)
    sink = torch.randn(H, generator=gen) if args.sink else None
    failed = mismatched = 0
    routed = (
        {}
    )  # section -> [(stock / pr on dev us, on wall us)] of the calls routed to pr
    for title, pattern, rows in sections:
        about = (
            f"{args.seq_len:,}-token request, top-k rows drawn from each query's prefix"
            if pattern == "paged"
            else f"top-k rows drawn from {rows:,} pool rows, no locality"
        )
        emit(f"\n{title}: {about}")
        emit(HEAD1)
        emit(HEAD2)
        emit("-" * len(HEAD2))
        for topk in args.topk:
            for n_tok in args.tokens:
                try:
                    idx = make_indices(
                        torch, pattern, n_tok, rows, topk, args.seq_len, gen
                    )
                except ValueError as why:
                    emit(f"{topk:>5} {n_tok:>6}   skipped: {why}")
                    continue
                q = torch.randn(n_tok, H, D, generator=gen).to(torch.bfloat16)
                indptr = torch.arange(0, (n_tok + 1) * topk, topk, dtype=torch.int32)
                cands = candidates(
                    sparse_mla_fwd,
                    sparse_mla_pp_fwd_flydsl,
                    q,
                    kv,
                    idx,
                    indptr,
                    torch.empty_like(q),
                    scale,
                    sink,
                )
                dev, wall, err, ok = {}, {}, {}, True
                for name, fn in cands.items():
                    if args.check_tokens:
                        err[name], good = check(
                            torch, fn, q, kv, idx, topk, scale, sink, args.check_tokens
                        )
                        ok &= good
                    else:
                        err[name] = float("nan")
                    dev[name], kernels = device_us(torch, fn, args.iters, args.flush)
                    if name == "aiter":
                        ran = (
                            "pr"
                            if any("sparse_mla_pp" in k for k in kernels)
                            else "stock"
                        )
                    else:
                        wall[name] = wall_us(
                            torch, fn, args.iters, args.warmup, args.flush
                        )
                failed += not ok
                expected = "pr" if sparse_mla_pp_preferred(n_tok, topk) else "stock"
                mismatched += ran != expected
                route = ran + ("!" if ran != expected else "")
                # speedups only where aiter runs pr: elsewhere the call keeps stock's time
                gain = {
                    k: f"{t['stock'] / t['pr']:.2f}x" if ran == "pr" else "-"
                    for k, t in (("dev", dev), ("wall", wall))
                }
                if ran == "pr":
                    routed.setdefault(title, []).append(
                        (dev["stock"] / dev["pr"], wall["stock"] / wall["pr"])
                    )
                emit(f"{topk:>5} {n_tok:>6} {route:>6} | {dev['stock']:>7.1f} "
                     f"{dev['pr']:>7.1f} {gain['dev']:>7} | "
                     f"{wall['stock']:>7.1f} {wall['pr']:>7.1f} "
                     f"{gain['wall']:>7} | {err['stock']:>8.1e} "
                     f"{err['pr']:>8.1e} {'ok' if ok else 'BAD':>3}")  # fmt: skip
    emit("\n" + LEGEND)
    emit_summary(emit, routed, [t for t, _, _ in sections])
    if failed:
        emit(f"{failed} configuration(s) failed the oracle check")
    if mismatched:
        emit(
            f"{mismatched} configuration(s) routed otherwise than sparse_mla_pp_preferred"
        )
    return 1 if failed or mismatched else 0


@contextlib.contextmanager
def quiet_fds(log_path):
    """Point fds 1 and 2 at log_path (HIP, the profiler and aiter write there directly,
    past sys.stdout) and yield a print function on the original stdout."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    out = os.fdopen(os.dup(1), "w", buffering=1)
    with open(log_path, "w") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            yield lambda line: print(line, file=out, flush=True)
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])
            out.close()


def main(argv=None):
    args = parse_args(argv)
    if args.gpu is not None:
        os.environ["HIP_VISIBLE_DEVICES"] = str(args.gpu)
    if args.verbose:
        sys.exit(run_bench(args))
    fd, log_path = tempfile.mkstemp(prefix="bench_sparse_mla_", suffix=".log")
    os.close(fd)
    try:
        with quiet_fds(log_path) as emit:
            code = run_bench(args, emit)
    except Exception:  # noqa: BLE001  any failure: show it with the log path
        with open(log_path, "a") as log:
            traceback.print_exc(file=log)
        print(f"failed; full output in {log_path}:", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
    if code:
        print(f"library and profiler output: {log_path}")
    else:
        os.remove(log_path)
    sys.exit(code)


if __name__ == "__main__":
    main()
