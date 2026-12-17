"""Comprehensive benchmark & exactness harness for Gluon prefill & decode top-k (k=2048).

Roofline model (MI455X gfx1250):
  Bytes = 4 * sum(row_len) + (8 if return_values else 4) * M * K
  HBM_BW = 17e12 B/s, launch_floor = 2.0 us
  roof_us = max(2.0, Bytes / 17e12 * 1e6)
"""
import argparse
import inspect
import json
import os
import sys
import time
import torch

K = 2048
HBM_BW = 17e12
LAUNCH_FLOOR_US = 2.0

PREFILL_SHAPES = [
    # (M, ctx, layout, tag)
    (64, 16384, "uniform", "pf_64x16k"),
    (256, 32768, "uniform", "pf_256x32k"),
    (512, 65536, "uniform", "pf_512x64k"),
    (512, 248000, "causal", "pf_c1_512x248k"),
    (1024, 32768, "uniform", "pf_1024x32k"),
    (1149, 93500, "causal", "pf_c48_sub_1149x93.5k"),
    (2048, 16384, "causal", "pf_2048x16k"),
    (2048, 128000, "causal", "pf_2048x128k"),
    (3903, 65536, "causal", "pf_3903x64k"),
    (4096, 4096, "causal", "pf_4096x4k"),
    (4096, 32768, "causal", "pf_4096x32k"),
    (6781, 16384, "causal", "pf_c16_6781x16k"),
    (6892, 93500, "causal", "pf_c48_6892x93.5k"),
    (8192, 8192, "causal", "pf_8192x8k"),
]

DECODE_SHAPES = [
    # (M, ctx, ragged, tag)
    (1, 317440, False, "dec_1x317k"),
    (4, 128000, False, "dec_4x128k"),
    (8, 16384, False, "dec_8x16k"),
    (8, 93500, False, "dec_8x93.5k"),
    (8, 317440, False, "dec_8x317k"),
    (8, 524288, False, "dec_8x512k"),
    (16, 32768, False, "dec_16x32k"),
    (16, 200000, False, "dec_16x200k"),
    (16, 1048576, False, "dec_16x1M"),
    (28, 52000, True, "dec_28x52k_rag"),
    (32, 8192, False, "dec_32x8k"),
    (32, 79400, False, "dec_32x79.4k"),
    (48, 79400, False, "dec_48x79.4k"),
    (48, 79400, True, "dec_48x79.4k_rag"),
    (61, 52000, True, "dec_61x52k_rag"),
    (64, 4096, False, "dec_64x4k"),
    (64, 16384, False, "dec_64x16k"),
    (64, 93500, False, "dec_64x93.5k"),
    (64, 317440, False, "dec_64x317k"),
    (96, 32768, False, "dec_96x32k"),
    (96, 93500, False, "dec_96x93.5k"),
    (96, 317440, False, "dec_96x317k"),
    (128, 16384, False, "dec_128x16k"),
    (128, 128000, False, "dec_128x128k"),
    (256, 32768, False, "dec_256x32k"),
    (256, 93500, False, "dec_256x93.5k"),
    (384, 16384, False, "dec_384x16k"),
    (384, 32768, False, "dec_384x32k"),
]


def check_prefill_exact(logits, ks, ke, out, vals=None, k=K, sample_rows=16):
    rows = logits.shape[0]
    idxs = torch.linspace(0, rows - 1, min(rows, sample_rows)).long().tolist()
    for r in idxs:
        s, e = int(ks[r]), int(ke[r])
        L = max(e, s) - s
        o = out[r, :k]
        if L <= k:
            exp = torch.cat([torch.arange(L, device=o.device), torch.full((k - L,), -1, device=o.device)]).int()
            if not torch.equal(torch.sort(o)[0], torch.sort(exp)[0]):
                return f"row {r} L={L} short mismatch"
            if vals is not None:
                v = vals[r, :k]
                valid_m = o >= 0
                if not torch.equal(v[valid_m].view(torch.int32), logits[r, s + o[valid_m].long()].view(torch.int32)):
                    return f"row {r} short val mismatch"
                if not (v[~valid_m] == float("-inf")).all():
                    return f"row {r} short val pad mismatch"
            continue
        if (o < 0).any() or (o >= L).any() or o.unique().numel() != k:
            return f"row {r} invalid/dup indices"
        row = logits[r, s:e]
        sel = torch.zeros(L, dtype=torch.bool, device=o.device)
        sel[o.long()] = True
        nan = torch.isnan(row)
        if nan[sel].any():
            if not bool(nan[~sel].all()):
                return f"row {r} picked NaN over finite"
        else:
            if not bool(((row[~sel] <= row[sel].min()) | nan[~sel]).all()):
                return f"row {r} missed element > min(picked)"
        if vals is not None:
            v = vals[r, :k]
            if not torch.equal(v.view(torch.int32), row[o.long()].view(torch.int32)):
                return f"row {r} values mismatch"
    return "OK"


def time_op(fn, flush_buf=None, warmup=3, iters=12):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        if flush_buf is not None:
            flush_buf.fill_(1)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    ts.sort()
    return ts[len(ts) // 2], ts[0]


def bench_prefill(args, flush_buf):
    import aiter.ops.triton.topk_prefill as TP

    sig = inspect.signature(TP.top_k_per_row_prefill)
    has_values_kw = "values" in sig.parameters
    dev = "cuda"
    results = []
    print(f"\n=== PREFILL BENCHMARK (tag={args.tag}, has_values_kw={has_values_kw}, cold={args.cold}) ===")
    print(f"{'tag':22s} {'M':>5s} {'ctx':>7s} {'vals':>4s} {'med_us':>8s} {'min_us':>8s} {'roof_us':>8s} {'TB/s':>6s} {'%roof':>6s} {'check'}")
    val_modes = [False, True] if (args.with_values and has_values_kw) else [False]
    for M, ctx, layout, tag in PREFILL_SHAPES:
        if args.filter and args.filter not in tag:
            continue
        g = torch.Generator(device=dev).manual_seed(42)
        cols = ((ctx + 255) // 256) * 256
        lg = torch.randn((M, cols), device=dev, generator=g)[:, :ctx]
        ks = torch.zeros(M, dtype=torch.int32, device=dev)
        if layout == "causal":
            ke = torch.arange(ctx - M + 1, ctx + 1, dtype=torch.int32, device=dev).clamp(min=1)
        else:
            ke = torch.full((M,), ctx, dtype=torch.int32, device=dev)
        pl_long = float((ke - ks).sum().item())
        for use_vals in val_modes:
            out = torch.full((M, K), -7, dtype=torch.int32, device=dev)
            vals = torch.full((M, K), -9.0, dtype=torch.float32, device=dev) if use_vals else None
            if use_vals:
                fn = lambda: TP.top_k_per_row_prefill(lg, ks, ke, out, K, values=vals)
            else:
                fn = lambda: TP.top_k_per_row_prefill(lg, ks, ke, out, K)
            fn()
            torch.cuda.synchronize()
            chk = check_prefill_exact(lg, ks, ke, out, vals)
            med_us, min_us = time_op(fn, flush_buf if args.cold else None, warmup=args.warmup, iters=args.iters)
            byt = 4.0 * pl_long + (8.0 if use_vals else 4.0) * M * K
            roof_us = max(LAUNCH_FLOOR_US, byt / HBM_BW * 1e6)
            tb_s = byt / (med_us * 1e-6) / 1e12
            pct = 100.0 * roof_us / med_us
            print(f"{tag:22s} {M:5d} {ctx:7d} {int(use_vals):4d} {med_us:8.2f} {min_us:8.2f} {roof_us:8.2f} {tb_s:6.2f} {pct:5.1f}% {chk}", flush=True)
            results.append({
                "kind": "prefill", "tag": tag, "M": M, "ctx": ctx, "layout": layout, "values": use_vals,
                "med_us": med_us, "min_us": min_us, "roof_us": roof_us, "tb_s": tb_s, "pct_roof": pct, "check": chk,
            })
        del lg, ks, ke
        torch.cuda.empty_cache()
    return results


def bench_decode(args, flush_buf):
    from aiter.ops.topk import top_k_per_row_decode
    from aiter.ops.triton.topk_decode import top_k_per_row_decode_gluon

    dev = "cuda"
    results = []
    print(f"\n=== DECODE BENCHMARK (tag={args.tag}, cold={args.cold}) ===")
    print(f"{'tag':22s} {'M':>5s} {'ctx':>7s} {'vals':>4s} {'med_us':>8s} {'min_us':>8s} {'roof_us':>8s} {'TB/s':>6s} {'%roof':>6s} {'check'}")
    val_modes = [False, True] if args.with_values else [False]
    for M, ctx, ragged, tag in DECODE_SHAPES:
        if args.filter and args.filter not in tag:
            continue
        g = torch.Generator(device=dev).manual_seed(42)
        lg = torch.randn((M, ctx), device=dev, generator=g)
        if ragged:
            sl = torch.randint(max(1, ctx // 4), ctx + 1, (M,), device=dev, generator=g).int()
            sl[0] = ctx
        else:
            sl = torch.full((M,), ctx, dtype=torch.int32, device=dev)
        pl_long = float(sl.sum().item())
        for use_vals in val_modes:
            ref_i = torch.empty((M, K), dtype=torch.int32, device=dev)
            ref_v = torch.empty((M, K), dtype=torch.float32, device=dev) if use_vals else None
            top_k_per_row_decode(lg, 1, sl, ref_i, M, lg.stride(0), 1, K, stable=True, values=ref_v)
            out_i = torch.full((M, K), -7, dtype=torch.int32, device=dev)
            out_v = torch.full((M, K), -9.0, dtype=torch.float32, device=dev) if use_vals else None
            fn = lambda: top_k_per_row_decode_gluon(lg, 1, sl, out_i, K, values=out_v)
            fn()
            torch.cuda.synchronize()
            ok_i = torch.equal(out_i, ref_i)
            ok_v = True if not use_vals else torch.equal(out_v.view(torch.int32), ref_v.view(torch.int32))
            chk = "OK" if (ok_i and ok_v) else f"DIFF(i={ok_i},v={ok_v})"
            med_us, min_us = time_op(fn, flush_buf if args.cold else None, warmup=args.warmup, iters=args.iters)
            byt = 4.0 * pl_long + (8.0 if use_vals else 4.0) * M * K
            roof_us = max(LAUNCH_FLOOR_US, byt / HBM_BW * 1e6)
            tb_s = byt / (med_us * 1e-6) / 1e12
            pct = 100.0 * roof_us / med_us
            print(f"{tag:22s} {M:5d} {ctx:7d} {int(use_vals):4d} {med_us:8.2f} {min_us:8.2f} {roof_us:8.2f} {tb_s:6.2f} {pct:5.1f}% {chk}", flush=True)
            results.append({
                "kind": "decode", "tag": tag, "M": M, "ctx": ctx, "ragged": ragged, "values": use_vals,
                "med_us": med_us, "min_us": min_us, "roof_us": roof_us, "tb_s": tb_s, "pct_roof": pct, "check": chk,
            })
        del lg, sl
        torch.cuda.empty_cache()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run")
    ap.add_argument("--kind", choices=["both", "prefill", "decode"], default="both")
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--with-values", action="store_true")
    ap.add_argument("--filter", default="")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    flush_buf = torch.empty(512 << 20, dtype=torch.uint8, device="cuda") if args.cold else None
    res = []
    if args.kind in ("both", "prefill"):
        res.extend(bench_prefill(args, flush_buf))
    if args.kind in ("both", "decode"):
        res.extend(bench_decode(args, flush_buf))
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
