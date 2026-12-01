# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Latency of gfx942 sparse MLA prefill on a production-like paged KV pool.

out[t] = softmax(scale * q[t] . kv[idx[t]]^T) @ kv[idx[t]], bf16, H=16, D=512, rope-free
(GLM-5.3-Flash). Rows:
  gluon  sparse_mla_fwd's Gluon kernel (split-K), with the FlyDSL route turned off
  pp     the FlyDSL 8-wave ping-pong kernel (sparse_mla_pp_fwd_flydsl), which
         sparse_mla_fwd runs where sparse_mla_pp_preferred(T, topk) holds

"dev us" is the kernels' device time (torch profiler, mean per call), what the route is
decided on; the speedup column is over the first row's. "wall us" is the CUDA-event
median around the call and includes the wrapper's host time, which dominates small calls.

Index pattern, default ``--pattern paged``: the pool is every block of a serving KV cache,
3640 blocks x 1152 rows (~4 GiB). One 131,072-token request owns ~114 of those blocks at
random positions; the chunk is its last T positions, and each query selects topk distinct
rows of its own causal prefix, mapped through the request's block table. Neighbouring
queries read nearly the same rows at the same list position, which is the locality a
uniform random pattern (``--pattern uniform``) lacks: prefill numbers on uniform indices
do not carry over to serving.

Each row is checked against an fp32 torch oracle on the first and last ``--check-tokens``
tokens. The L2 / Infinity Cache is flushed before every timed call unless ``--no-flush``.

    python op_tests/op_benchmarks/flydsl/bench_sparse_mla_pp.py
    python op_tests/op_benchmarks/flydsl/bench_sparse_mla_pp.py -t 320 1024 16384 --sink
    python op_tests/op_benchmarks/flydsl/bench_sparse_mla_pp.py --topk 256 -t 512 640
    python op_tests/op_benchmarks/flydsl/bench_sparse_mla_pp.py --pattern uniform
"""

import argparse
import contextlib
import os
import sys

H, D = 16, 512
MAX_POOL = (1 << 31) // D - 1  # the kernels' int32 element offsets
ATOL = RTOL = 1e-2


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--gpu", type=int, default=None, help="HIP_VISIBLE_DEVICES for the run"
    )
    p.add_argument("-t", "--tokens", type=int, nargs="+", default=[16384])
    p.add_argument("--topk", type=int, default=2048)
    p.add_argument("--pattern", choices=["paged", "uniform"], default="paged")
    p.add_argument("--pool", type=int, default=None,
                   help="KV rows (default: paged 3640 x 1152, uniform 1 GiB)")  # fmt: skip
    p.add_argument("--page", type=int, default=1152, help="paged: rows per KV block")
    p.add_argument("--seq-len", type=int, default=131072, help="paged: request length")
    p.add_argument("--reqs", type=int, default=1, help="paged: requests in the chunk")
    p.add_argument("--sink", action="store_true", help="add a per-head attn_sink")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--flush", action=argparse.BooleanOptionalAction, default=True,
                   help="cold L2 / MALL before every timed call")  # fmt: skip
    p.add_argument("--check-tokens", type=int, default=128, help="0 skips the check")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def make_uniform_indices(torch, n_tok, pool, topk, gen):
    """Every query: topk distinct sorted rows of the whole pool."""
    draw = torch.randint(
        0, pool - topk + 1, (n_tok, topk), device="cuda", generator=gen
    )
    rows = draw.sort(dim=1).values + torch.arange(topk, device="cuda")
    return rows.to(torch.int32).reshape(-1).contiguous()


def make_paged_indices(torch, n_tok, pool, topk, seq_len, page, n_reqs, gen):
    """One chunked-prefill step over a paged KV cache.

    The pool is ``pool // page`` blocks; each request owns ceil(seq_len / page) of them at
    random positions. The chunk's queries split evenly over the requests, each taking the
    last n_tok / n_reqs positions of its prompt. A query at position p selects topk
    distinct rows of its causal prefix [0, p], mapped through its request's block table.
    """
    n_blocks, blocks_per_req = pool // page, -(-seq_len // page)
    if n_reqs * blocks_per_req > n_blocks:
        raise ValueError(
            f"{n_reqs} x {blocks_per_req} blocks exceed the {n_blocks}-block pool"
        )
    if n_tok % n_reqs:
        raise ValueError(f"T={n_tok} must split evenly over {n_reqs} requests")
    per_req = n_tok // n_reqs
    if seq_len - per_req + 1 < topk:
        raise ValueError(f"prefix {seq_len - per_req + 1} < topk {topk}")
    table = torch.randperm(n_blocks, device="cuda", generator=gen)[
        : n_reqs * blocks_per_req
    ].view(n_reqs, -1)
    tok = torch.arange(n_tok, device="cuda")
    prefix = (seq_len - per_req + tok % per_req + 1).unsqueeze(1)
    draw = (
        torch.rand(n_tok, topk, device="cuda", generator=gen) * (prefix - topk + 1)
    ).long()
    logical = draw.sort(dim=1).values + torch.arange(topk, device="cuda")
    phys = table[tok // per_req].gather(1, logical // page) * page + logical % page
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


def time_fn(torch, fn, iters, warmup, flush):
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


def device_time_us(torch, fn, iters, flush):
    """Mean device time per call of the sparse MLA kernels fn launches (their names
    contain "sparse_mla"), from the torch profiler."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    buf = torch.empty(512 << 20, dtype=torch.uint8, device="cuda") if flush else None
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for i in range(iters):
            if buf is not None:
                buf.fill_(i & 0xFF)
            fn()
        torch.cuda.synchronize()
    total = sum(
        e.self_device_time_total
        for e in prof.key_averages()
        if e.device_type == DeviceType.CUDA and "sparse_mla" in e.key
    )
    return total / iters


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
    """name -> one call; the first row is the baseline of the speedup column."""

    def gluon():
        with gluon_only():
            return sparse_mla_fwd(
                q, kv, indptr, idx, scale, qk_rope_head_dim=0, attn_sink=sink
            )[0]

    def pp():
        return pp_fwd(q, kv, idx, out, softmax_scale=scale, attn_sink=sink)

    return {"gluon": gluon, "pp": pp}


def run_bench(args):
    import torch
    import triton  # noqa: F401  # load before torch: this HIP image aborts otherwise

    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.ops.flydsl.sparse_mla_pp import sparse_mla_pp_fwd_flydsl
    from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd

    if get_gfx_runtime() != "gfx942":
        sys.exit(f"the FlyDSL ping-pong kernel is gfx942-only, got {get_gfx_runtime()}")
    if args.topk % 32:
        sys.exit("topk must be a multiple of 32")
    if args.pool is None:
        args.pool = (
            MAX_POOL - MAX_POOL % args.page
            if args.pattern == "paged"
            else (1 << 30) // (D * 2)
        )
    if args.pattern == "paged":
        args.pool -= args.pool % args.page
    if not args.topk <= args.pool <= MAX_POOL:
        sys.exit(f"pool={args.pool} rows must be in [topk, {MAX_POOL}]")

    torch.set_default_device("cuda")
    props = torch.cuda.get_device_properties(0)
    print(
        f"device: {props.name} ({props.gcnArchName}), CUs={props.multi_processor_count}"
    )
    print(f"H={H} D={D} topk={args.topk} sink={args.sink} flush={args.flush} "
          f"pattern={args.pattern} pool={args.pool:,} rows")  # fmt: skip
    hdr = (f"{'T':>6} {'kernel':<6} {'dev us':>9} {'wall us':>9} {'TFLOP/s':>8} "
           f"{'KV MB':>9} {'TB/s':>6} {'max|err|':>9} {'acc':>4} {'speedup':>8}")  # fmt: skip
    print(hdr)
    print("-" * len(hdr))

    gen = torch.Generator(device="cuda")
    scale = D**-0.5
    failed = False
    gen.manual_seed(args.seed)
    kv = torch.randn(args.pool, D, generator=gen).to(torch.bfloat16)
    sink = torch.randn(H, generator=gen) if args.sink else None
    for n_tok in args.tokens:
        q = torch.randn(n_tok, H, D, generator=gen).to(torch.bfloat16)
        if args.pattern == "paged":
            idx = make_paged_indices(
                torch,
                n_tok,
                args.pool,
                args.topk,
                args.seq_len,
                args.page,
                args.reqs,
                gen,
            )
        else:
            idx = make_uniform_indices(torch, n_tok, args.pool, args.topk, gen)
        indptr = torch.arange(0, (n_tok + 1) * args.topk, args.topk, dtype=torch.int32)
        out = torch.empty_like(q)
        cands = candidates(
            sparse_mla_fwd,
            sparse_mla_pp_fwd_flydsl,
            q,
            kv,
            idx,
            indptr,
            out,
            scale,
            sink,
        )

        flop = 4.0 * n_tok * H * D * args.topk
        kv_bytes = n_tok * args.topk * D * 2  # rows as gathered
        base = None
        for name, fn in cands.items():
            err, ok = (
                check(torch, fn, q, kv, idx, args.topk, scale, sink, args.check_tokens)
                if args.check_tokens
                else (float("nan"), True)
            )
            failed |= not ok
            wall = time_fn(torch, fn, args.iters, args.warmup, args.flush)
            dev = device_time_us(torch, fn, args.iters, args.flush)
            base = base or dev
            print(f"{n_tok:>6} {name:<6} {dev:>9.1f} {wall:>9.1f} {flop / dev / 1e6:>8.1f} "
                  f"{kv_bytes / 1e6:>9.1f} {kv_bytes / dev / 1e6:>6.2f} {err:>9.2e} "
                  f"{'PASS' if ok else 'FAIL':>4} {base / dev:>7.3f}x")  # fmt: skip
    return 1 if failed else 0


def main(argv=None):
    args = parse_args(argv)
    if args.gpu is not None:
        os.environ["HIP_VISIBLE_DEVICES"] = str(args.gpu)
    sys.exit(run_bench(args))


if __name__ == "__main__":
    main()
