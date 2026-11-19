# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""unified_attention(output_mx32=...) against the unfused path, at the Qwen3.6 verify shapes.

Fused: the split-KV reduce gates its output and writes o_proj's 1x32 MXFP8 input.
Unfused (production): the reduce writes bf16, then ATOM's _gated_mx32_kernel gates and
quantizes it. Shapes: 16 query / 2 KV heads, head 256, MTP-3 verify (4 rows a sequence),
A8K4V4PT KV (NVFP4 K, fp4pt V) in 128-token pages, the gfx1250 token split as served
(MIN_TILES 16, MAX_TILES 128, 128 segments), a graph bucket of sequences of which `live`
have a context and the rest are pad sequences (context 0), as a padded decode graph.

Checks (each case):
  * bitwise: the fp8 codes and the e8m0 bytes of every live row, eager and on CUDA-graph
    replay after the contexts change in place; the n32k4 pad rows are 0x7F;
  * the soft e4m3 conversion (AITER_GFX12_SPLIT_REDUCE_MX32_SOFT_CVT) is bitwise the same.
Timing: the attention + its epilogue as one CUDA graph, fused and unfused replayed in
alternation (median of reps of `iters` replays), and the per-kernel times by the profiler.

Run (one GPU):
  AITER_LOG_LEVEL=INFO python3 op_tests/op_benchmarks/triton/bench_ua_reduce_gate_mx32.py \\
      --out /work/debug1029/ab/m5_reduce_mx32.md
"""

import os

# the served configuration (launch env of the c256 A8K4V4PT run), before aiter reads it
for _k, _v in {
    "AITER_GFX12_TOKEN_SPLIT": "1",
    "AITER_GFX12_TOKEN_SPLIT_FUSED": "1",
    "AITER_GFX12_TOKEN_SPLIT_MIN_TILES": "16",
    "AITER_GFX12_TOKEN_SPLIT_MIN_TILES_FP4PT": "16",
    "AITER_GFX12_TOKEN_SPLIT_MAX_TILES": "128",
}.items():
    os.environ.setdefault(_k, _v)

import argparse  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402

import torch  # noqa: E402

from aiter import logger  # noqa: E402
from aiter.ops.triton.attention.unified_attention import unified_attention  # noqa: E402
from aiter.ops.triton.utils.types import e4m3_dtype  # noqa: E402

UA = sys.modules[unified_attention.__module__]
H, KVH, D, BS, QLEN = 16, 2, 256, 128, 4
WIDTH = H * D
QKVG_WIDTH = 2 * WIDTH + 2 * KVH * D  # the qkv_proj output row
MAX_MODEL_LEN = 262144
# (graph bucket of sequences, live sequences): c256 / c384 / c512 / c768 means, and 96
DEFAULT_CASES = [(24, 21), (40, 35), (56, 53), (80, 75), (96, 96)]
# (CHUNK, SPEC, warps) of the one-shot reduce; the first is the served one
DEFAULT_CONFIGS = [(64, 32, 2), (64, 0, 2), (32, 16, 2), (32, 0, 2), (32, 16, 1), (64, 32, 4)]


def contexts(live, bucket, mode, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    if mode == "flat":
        ctx = [65536] * live
    else:  # uniform 16k-120k, mean ~68k
        ctx = torch.randint(16384, 120001, (live,), generator=g).tolist()
    return ctx + [0] * (bucket - live)


def make_case(bucket, live, mode, seed):
    """The verify inputs of one decode graph bucket (random valid A8K4V4PT bytes)."""
    ctx = contexts(live, bucket, mode, seed)
    blocks = [(c + BS - 1) // BS for c in ctx]
    num_blocks = sum(blocks) + 16
    torch.manual_seed(seed)
    perm = torch.randperm(num_blocks, dtype=torch.int32, device="cuda")
    block_table = torch.zeros(
        bucket, MAX_MODEL_LEN // BS, dtype=torch.int32, device="cuda"
    )
    off = 0
    for i, b in enumerate(blocks):
        block_table[i, :b] = perm[off : off + b]
        off += b
    # NVFP4 K page row: [BS * D / 2 e2m1 | BS * D / 16 e4m3 scales (0.25 .. 1.125)]
    k_data = BS * D // 2
    k = torch.randint(
        0, 256, (num_blocks, KVH, k_data + BS * D // 16), dtype=torch.uint8, device="cuda"
    )
    k[..., k_data:] = torch.randint(
        0x28, 0x3A, (num_blocks, KVH, BS * D // 16), dtype=torch.uint8, device="cuda"
    )
    k = k.view(num_blocks, KVH, BS, D // 2 + D // 16)
    # fp4pt V page row: [BS * D / 2 e2m1 | BS fp32 per-token scales (0.02 .. 0.2)]
    v_scale = (
        torch.rand(num_blocks, KVH, BS, dtype=torch.float32, device="cuda") * 0.18
        + 0.02
    )
    v = torch.cat(
        [
            torch.randint(
                0, 256, (num_blocks, KVH, BS * D // 2), dtype=torch.uint8, device="cuda"
            ),
            v_scale.view(torch.uint8).view(num_blocks, KVH, BS * 4),
        ],
        dim=-1,
    )
    v = v.view(num_blocks, KVH, BS, D // 2 + 4).view(torch.float4_e2m1fn_x2)
    rows = bucket * QLEN
    q = torch.randn(rows, H, D, dtype=torch.bfloat16, device="cuda").to(e4m3_dtype)
    qkvg = 2 * torch.randn(rows, QKVG_WIDTH, dtype=torch.bfloat16, device="cuda")
    seqused_k = torch.tensor(ctx, dtype=torch.int32, device="cuda")
    tiles = UA._gfx12_token_split_tiles_torch(
        seqused_k, KVH, BS, UA._gfx12_token_split_min_tiles(v.dtype)
    )
    return dict(
        ctx=ctx,
        q=q,
        k=k,
        v=v,
        gate=qkvg[:, :WIDTH],  # the served split: gate | q | k | v
        block_table=block_table,
        seqused_k=seqused_k,
        tiles=tiles,
        cu=torch.arange(
            0, (bucket + 1) * QLEN, QLEN, dtype=torch.int32, device="cuda"
        ),
        v_descale=torch.ones(1, dtype=torch.float32, device="cuda"),
        rows=rows,
        live_rows=torch.tensor(
            [c > 0 for c in ctx for _ in range(QLEN)], device="cuda"
        ),
    )


def attention(c, out, gate=None, mx32=None):
    unified_attention(
        c["q"],
        c["k"],
        c["v"],
        out,
        cu_seqlens_q=c["cu"],
        max_seqlen_q=QLEN,
        seqused_k=c["seqused_k"],
        max_seqlen_k=MAX_MODEL_LEN,
        softmax_scale=D**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=c["block_table"],
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=c["v_descale"],
        shuffled_kv_cache=True,
        equal_seqlen_q=True,
        gfx12_token_split_tiles=(c["tiles"], BS, KVH),
        backend="gluon",
        split_reduce=True,
        split_reduce_oneshot=True,
        output_gate=gate,
        output_mx32=mx32,
    )


def unfused(c):
    """The served path: reduce -> bf16, then ATOM's gate + 1x32 quant kernel."""
    from atom.model_ops.sigmoid_gate import output_gate_mul_mx32

    out = torch.empty(c["rows"], H, D, dtype=torch.bfloat16, device="cuda")
    attention(c, out)
    return output_gate_mul_mx32(out.view(c["rows"], WIDTH), c["gate"])


def fused(c):
    from atom.model_ops import mxfp8_1x32

    out = torch.empty(c["rows"], H, D, dtype=torch.bfloat16, device="cuda")
    qs = mxfp8_1x32.alloc(c["rows"], WIDTH, out.device)
    attention(c, out, gate=c["gate"], mx32=qs)
    return qs


def scale_rows(s, rows):
    """The flat x_scale as [pad32(rows) (or rows), WIDTH / 32] bytes, (row, group) order."""
    kg = WIDTH // 32
    padded = (rows + 31) // 32 * 32 if rows >= 32 else rows
    m = torch.arange(padded, device=s.device)[:, None]
    g = torch.arange(kg, device=s.device)[None, :]
    if rows >= 32:
        off = (m // 32) * (kg * 32) + (g // 4) * 128 + (m % 32) * 4 + g % 4
    else:
        off = m * kg + g
    return s[off]


def compare(c, a, b, what):
    """Bitwise: codes and scale bytes of the live rows; pad rows 0x7F."""
    (qa, sa), (qb, sb) = a, b
    live = c["live_rows"]
    rows = c["rows"]
    ok_q = torch.equal(qa.view(torch.uint8)[live], qb.view(torch.uint8)[live])
    ma, mb = scale_rows(sa, rows), scale_rows(sb, rows)
    ok_s = torch.equal(ma[:rows][live], mb[:rows][live])
    ok_pad = bool((ma[rows:] == 0x7F).all()) and bool((mb[rows:] == 0x7F).all())
    nq = int((qa.view(torch.uint8)[live] != qb.view(torch.uint8)[live]).sum())
    ns = int((ma[:rows][live] != mb[:rows][live]).sum())
    if not (ok_q and ok_s and ok_pad):
        logger.warning(
            "%s: MISMATCH codes %d, scales %d, pad rows ok %s", what, nq, ns, ok_pad
        )
    return ok_q and ok_s and ok_pad


def capture(fn, c):
    fn(c)  # compile and warm
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        res = fn(c)
    # the captured outputs hold values only after a replay
    g.replay()
    torch.cuda.synchronize()
    return g, res


def time_pair(graphs, iters, reps):
    """Median us a replay of each graph, replayed in alternation."""
    for g in graphs:
        for _ in range(20):
            g.replay()
    torch.cuda.synchronize()
    times = [[] for _ in graphs]
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    for _ in range(reps):
        for i, g in enumerate(graphs):
            start.record()
            for _ in range(iters):
                g.replay()
            end.record()
            end.synchronize()
            times[i].append(start.elapsed_time(end) * 1000.0 / iters)
    return [(statistics.median(t), statistics.pstdev(t)) for t in times]


def kernel_times(g, replays=50):
    """Mean us a launch of each kernel in one replay of the graph (profiler)."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(replays):
            g.replay()
        torch.cuda.synchronize()
    res = {}
    for e in prof.key_averages():
        total = getattr(e, "device_time_total", None)
        if total is None:
            total = getattr(e, "cuda_time_total", 0)
        if total and e.count:
            name = e.key
            for short in (
                "_unified_attention_gluon_kernel_3d",
                "reduce_segments_split_oneshot_gluon",
                "_gated_mx32_kernel",
                "attention_output_gate_mx32",
            ):
                if name.startswith(short):
                    res[short] = (total / e.count, e.count / replays)
    return res


def run_case(bucket, live, mode, configs, iters, reps, seed):
    c = make_case(bucket, live, mode, seed)
    rows = []
    UA._GFX12_SPLIT_REDUCE_ONESHOT_CONFIG = configs[0]
    UA._GFX12_SPLIT_REDUCE_MX32_CONFIG = configs[0]
    UA._GFX12_SPLIT_REDUCE_MX32_SOFT_CVT = False
    ref = unfused(c)
    ok = compare(c, ref, fused(c), "eager fused vs unfused")
    UA._GFX12_SPLIT_REDUCE_MX32_SOFT_CVT = True
    ok &= compare(c, ref, fused(c), "eager fused (soft cvt) vs unfused")
    UA._GFX12_SPLIT_REDUCE_MX32_SOFT_CVT = False
    # graph replay after the contexts change in place (shorter, same live count)
    gu, ru = capture(unfused, c)
    gf, rf = capture(fused, c)
    new_ctx = [
        int(torch.randint(max(1, x // 2), x + 1, (1,)).item()) if x else 0
        for x in c["ctx"]
    ]
    c["seqused_k"].copy_(torch.tensor(new_ctx, dtype=torch.int32, device="cuda"))
    c["tiles"].copy_(
        UA._gfx12_token_split_tiles_torch(
            c["seqused_k"], KVH, BS, UA._gfx12_token_split_min_tiles(c["v"].dtype)
        )
    )
    gu.replay()
    gf.replay()
    torch.cuda.synchronize()
    ok &= compare(c, ru, rf, "graph replay fused vs unfused")
    ok &= compare(c, unfused(c), rf, "graph replay fused vs eager unfused")
    for cfg in configs:
        for soft in (False, True):
            UA._GFX12_SPLIT_REDUCE_ONESHOT_CONFIG = cfg
            UA._GFX12_SPLIT_REDUCE_MX32_CONFIG = cfg
            UA._GFX12_SPLIT_REDUCE_MX32_SOFT_CVT = soft
            gu, ru = capture(unfused, c)
            gf, rf = capture(fused, c)
            ok_cfg = compare(c, ru, rf, "config %s soft %s" % (cfg, soft))
            (tu, su), (tf, sf) = time_pair([gu, gf], iters, reps)
            ku, kf = kernel_times(gu), kernel_times(gf)
            rows.append(
                dict(
                    bucket=bucket,
                    live=live,
                    mode=mode,
                    cfg=cfg,
                    soft=soft,
                    ok=ok and ok_cfg,
                    unfused=tu,
                    unfused_sd=su,
                    fused=tf,
                    fused_sd=sf,
                    k_unfused=ku,
                    k_fused=kf,
                )
            )
            logger.info(
                "bucket %d live %d %s cfg %s soft %s: unfused %.2f us, fused %.2f us"
                " (%.2f), bitwise %s",
                bucket,
                live,
                mode,
                cfg,
                soft,
                tu,
                tf,
                tu - tf,
                ok and ok_cfg,
            )
            del gu, gf, ru, rf
            if soft:
                break  # the soft conversion only at the served config
        torch.cuda.empty_cache()
    del c
    torch.cuda.empty_cache()
    return rows


def kfmt(k, name):
    t = k.get(name)
    return "-" if t is None else "%.2f" % t[0]


def report(rows):
    out = [
        "| rows (bucket x 4) | live | ctx | cfg (CHUNK,SPEC,W) | soft | bitwise "
        "| unfused us | fused us | saved us/layer | x10 us/step | 3d us u/f "
        "| reduce us u/f | gate us |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        out.append(
            "| %d | %d | %s | %s | %s | %s | %.2f +- %.2f | %.2f +- %.2f | %.2f | %.1f "
            "| %s / %s | %s / %s | %s |"
            % (
                r["bucket"] * QLEN,
                r["live"],
                r["mode"],
                ",".join(map(str, r["cfg"])),
                int(r["soft"]),
                "yes" if r["ok"] else "NO",
                r["unfused"],
                r["unfused_sd"],
                r["fused"],
                r["fused_sd"],
                r["unfused"] - r["fused"],
                10 * (r["unfused"] - r["fused"]),
                kfmt(r["k_unfused"], "_unified_attention_gluon_kernel_3d"),
                kfmt(r["k_fused"], "_unified_attention_gluon_kernel_3d"),
                kfmt(r["k_unfused"], "reduce_segments_split_oneshot_gluon"),
                kfmt(r["k_fused"], "reduce_segments_split_oneshot_gluon"),
                kfmt(r["k_unfused"], "_gated_mx32_kernel"),
            )
        )
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cases", default=",".join("%d:%d" % c for c in DEFAULT_CASES))
    p.add_argument("--modes", default="spread", help="spread,flat")
    p.add_argument(
        "--configs", default=";".join(",".join(map(str, c)) for c in DEFAULT_CONFIGS)
    )
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    cases = [tuple(map(int, x.split(":"))) for x in a.cases.split(",")]
    configs = [tuple(map(int, x.split(","))) for x in a.configs.split(";")]
    rows = []
    for mode in a.modes.split(","):
        for bucket, live in cases:
            rows += run_case(bucket, live, mode, configs, a.iters, a.reps, a.seed)
            table = report(rows)
            if a.out:
                with open(a.out, "w") as f:
                    f.write(table + "\n")
    logger.info("\n%s", report(rows))
    if not all(r["ok"] for r in rows):
        logger.warning("bitwise check FAILED in some case")
        sys.exit(1)


if __name__ == "__main__":
    main()
