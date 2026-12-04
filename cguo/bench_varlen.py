# SPDX-License-Identifier: MIT
"""Accuracy + perf harness: FlyDSL varlen forward vs CK ``mha_varlen_fwd`` (group mode).

CK is called through ``aiter.mha_varlen_fwd`` itself, the call ``flash_attn_varlen_func``
ends in when no ASM / OPUS / mha_v4 path takes it, with the same window normalization
``_flash_attn_varlen_forward`` applies first.

  python bench_varlen.py                  # accuracy suite + perf suite
  python bench_varlen.py --suite acc      # accuracy only
  python bench_varlen.py -b 1 -q 8192 -k 8192 --hq 64 --hk 8 -d 64 --causal 1 --window 128 0 --sink
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time

import torch

import aiter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_batch_prefill import device_us  # noqa: E402
from varlen_naive import flydsl_flash_attn_varlen_func  # noqa: E402

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
# Kernel vs fp32 reference, as op_tests/test_batch_prefill.py.
TOL = {torch.bfloat16: (2e-2, 1e-2), torch.float16: (1e-3, 1e-3)}
LSE_TOL = (1e-3, 1e-3)
CK_KERNEL = "FmhaFwd"
FLY_KERNEL = "varlen_fwd_kernel"


def make_case(qo_lens, kv_lens, hq, hk, d, dtype, seed=0, q_mul=1.0, k_ramp=0.0, sink=False):
    """``q_mul`` sharpens the softmax; ``k_ramp`` scales K by 1 + k_ramp * pos / kv_len
    along each sequence, so the row max keeps growing across tiles."""
    torch.manual_seed(seed)
    dev = "cuda"
    cu_q = torch.zeros(len(qo_lens) + 1, dtype=torch.int32)
    cu_q[1:] = torch.cumsum(torch.tensor(qo_lens), 0)
    cu_k = torch.zeros(len(kv_lens) + 1, dtype=torch.int32)
    cu_k[1:] = torch.cumsum(torch.tensor(kv_lens), 0)
    q = (torch.randn(int(cu_q[-1]), hq, d, device=dev) * q_mul).to(dtype)
    k = torch.randn(int(cu_k[-1]), hk, d, device=dev)
    if k_ramp:
        for b, n in enumerate(kv_lens):
            s = int(cu_k[b])
            k[s : s + n] *= (1.0 + k_ramp * torch.arange(n, device=dev) / max(n, 1))[:, None, None]
    k = k.to(dtype)
    v = torch.randn(int(cu_k[-1]), hk, d, device=dev, dtype=dtype)
    sink_ptr = torch.linspace(-1.0, 3.0, hq, device=dev) if sink else None
    return dict(q=q, k=k, v=v, cu_q=cu_q.to(dev), cu_k=cu_k.to(dev), qo_lens=list(qo_lens),
                kv_lens=list(kv_lens), cu_q_cpu=cu_q.tolist(), cu_k_cpu=cu_k.tolist(),
                max_q=max(qo_lens), max_k=max(kv_lens), sink=sink_ptr)


def normalize_window(max_q, max_k, causal, window):
    """(causal, left, right, sink_size) as _flash_attn_varlen_forward and CK's host see them."""
    left, right = window[0], window[1]
    sink = window[2] if len(window) > 2 else 0
    left = -1 if left < 0 or left >= max_k else left
    right = -1 if right < 0 or right >= max_k else right
    sink = 0 if sink >= max_k else sink
    if max_q == 1:
        causal = False
    return causal, left, right, sink


def ref_visible(sq, sk, causal, left, right, sink, dev):
    """CK's bottom-right generic mask of one sequence (block_masking.hpp)."""
    i = torch.arange(sq, device=dev)[:, None]
    j = torch.arange(sk, device=dev)[None, :]
    if causal:
        right = 0
    if left < 0 and right < 0:
        return torch.ones(sq, sk, dtype=torch.bool, device=dev)
    L = left if left >= 0 else sk - 1
    R = right if right >= 0 else sq - 1
    x, y = 1 + R + sk - sq, 1 + L + sq - sk
    vis = (j >= i - y + 1) & (j < torch.clamp(i + x, max=sk))
    if sink > 0:
        vis |= (j < sink) & (j < i + x) & (y < sq) & (i < sk)
    return vis


def ref_attention(c, causal, window, scale, soft_cap):
    """fp32 reference: (out, lse [H, total_q]); fully masked rows give 0 / -inf (or the sink)."""
    q = c["q"]
    hq, hk = q.size(1), c["k"].size(1)
    causal, left, right, sink = normalize_window(c["max_q"], c["max_k"], causal, window)
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    lse = torch.full((hq, q.size(0)), float("-inf"), device=q.device)
    for b in range(len(c["qo_lens"])):
        q0, q1 = c["cu_q_cpu"][b], c["cu_q_cpu"][b + 1]
        k0, k1 = c["cu_k_cpu"][b], c["cu_k_cpu"][b + 1]
        sq, sk = q1 - q0, k1 - k0
        if sq == 0:
            continue
        if sk == 0:
            if c["sink"] is not None:
                lse[:, q0:q1] = c["sink"][:, None]
            continue
        vis = ref_visible(sq, sk, causal, left, right, sink, q.device)
        qi = q[q0:q1].float()
        ki = c["k"][k0:k1].float().repeat_interleave(hq // hk, dim=1)
        vi = c["v"][k0:k1].float().repeat_interleave(hq // hk, dim=1)
        for h0 in range(0, hq, 8):
            hs = slice(h0, min(h0 + 8, hq))
            z = torch.einsum("qhd,khd->hqk", qi[:, hs], ki[:, hs]) * scale
            if soft_cap > 0:
                z = soft_cap * torch.tanh(z / soft_cap)
            z = z.masked_fill(~vis, float("-inf"))
            if c["sink"] is not None:
                zs = c["sink"][hs][:, None, None].expand(-1, sq, 1)
                full = torch.cat([z, zs], dim=-1)
            else:
                full = z
            lse_h = torch.logsumexp(full, dim=-1)
            p = torch.exp(full - lse_h[..., None]).nan_to_num_(0.0)[..., :sk]
            out[q0:q1, hs] = torch.einsum("hqk,khd->qhd", p, vi[:, hs])
            lse[hs, q0:q1] = lse_h
    return out, lse


def run_ck(c, causal, window, scale, soft_cap, return_lse, min_q=0, out=None):
    causal, left, right, sink = normalize_window(c["max_q"], c["max_k"], causal, window)
    res = aiter.mha_varlen_fwd(
        c["q"], c["k"], c["v"], c["cu_q"], c["cu_k"], c["max_q"], c["max_k"], min_q, 0.0,
        scale, soft_cap, False, causal, left, right, sink, return_lse, False, out=out,
        sink_ptr=c["sink"],
    )
    return (res[0], res[1]) if return_lse else res[0]


def run_fly(c, causal, window, scale, soft_cap, return_lse, min_q=0, out=None):
    return flydsl_flash_attn_varlen_func(
        c["q"], c["k"], c["v"], c["cu_q"], c["cu_k"], c["max_q"], c["max_k"], min_seqlen_q=min_q,
        softmax_scale=scale, logits_soft_cap=soft_cap, causal=causal, window_size=window,
        return_lse=return_lse, out=out, sink_ptr=c["sink"],
    )


def err_stats(x, ref, rtol, atol, rows=None):
    if rows is not None:
        x, ref = x[rows], ref[rows]
    diff = (x.float() - ref.float()).abs()
    finite = torch.isfinite(ref)
    # -inf LSE rows must match exactly.
    bad = torch.where(finite, diff > atol + rtol * ref.float().abs(), x.float() != ref.float())
    diff = torch.where(finite, diff, torch.zeros_like(diff))
    return diff.max().item() if diff.numel() else 0.0, bad.float().mean().item() * 100 if bad.numel() else 0.0


def attn_flops(c, hq, d, causal, window):
    causal, left, right, sink = normalize_window(c["max_q"], c["max_k"], causal, window)
    pairs = 0
    for sq, sk in zip(c["qo_lens"], c["kv_lens"]):
        if sq and sk:
            pairs += int(ref_visible(sq, sk, causal, left, right, sink, "cpu").sum())
    return 4 * hq * d * pairs


def run_case(cfg, check_ref=True, perf=True, iters=30):
    dtype = DTYPES[cfg["dtype"]]
    c = make_case(cfg["qo"], cfg["kv"], cfg["hq"], cfg["hk"], cfg["d"], dtype, seed=cfg.get("seed", 0),
                  q_mul=cfg.get("q_mul", 1.0), k_ramp=cfg.get("k_ramp", 0.0), sink=cfg.get("sink", False))
    causal, window = cfg["causal"], tuple(cfg["window"])
    scale, cap, lse_on, min_q = cfg["d"] ** -0.5, cfg.get("cap", 0.0), cfg.get("lse", False), cfg.get("min_q", 0)
    row = dict(cfg)
    row["qo"], row["kv"] = _lens_str(cfg["qo"]), _lens_str(cfg["kv"])
    row["window"] = ",".join(str(w) for w in window)

    # Pre-filled outputs: a skipped sequence (min_seqlen_q) must stay untouched.
    fill = float("nan")
    out_ck = torch.full((c["q"].size(0), cfg["hq"], cfg["d"]), fill, dtype=dtype, device="cuda")
    out_fly = out_ck.clone()
    r_ck = run_ck(c, causal, window, scale, cap, lse_on, min_q, out_ck)
    t0 = time.time()
    r_fly = run_fly(c, causal, window, scale, cap, lse_on, min_q, out_fly)
    torch.cuda.synchronize()
    row["fly_first_call_s"] = time.time() - t0
    o_ck, lse_ck = r_ck if lse_on else (r_ck, None)
    o_fly, lse_fly = r_fly if lse_on else (r_fly, None)

    rows = None
    if min_q:
        keep = torch.zeros(c["q"].size(0), dtype=torch.bool)
        for b, n in enumerate(c["qo_lens"]):
            if n > min_q:
                keep[c["cu_q_cpu"][b] : c["cu_q_cpu"][b + 1]] = True
        rows = keep.cuda()
        row["skip_untouched"] = bool(torch.isnan(o_fly[~rows].float()).all() and torch.isnan(o_ck[~rows].float()).all())
    sel = (lambda t: t[rows]) if rows is not None else (lambda t: t)
    row["fly_vs_ck_max"] = (sel(o_fly).float() - sel(o_ck).float()).abs().max().item()
    if check_ref:
        ref, ref_lse = ref_attention(c, causal, window, scale, cap)
        rtol, atol = TOL[dtype]
        row["ck_max"], row["ck_bad"] = err_stats(o_ck, ref, rtol, atol, rows)
        row["fly_max"], row["fly_bad"] = err_stats(o_fly, ref, rtol, atol, rows)
        ok = row["ck_bad"] == 0
        row["ck_ok"] = ok
        row["fly_ok"] = row["fly_bad"] == 0 and (not ok or row["fly_max"] <= 2 * row["ck_max"] + 4e-3)
        if lse_on:
            row["ck_lse_max"], ck_lbad = err_stats(lse_ck.t(), ref_lse.t(), *LSE_TOL, rows)
            row["fly_lse_max"], fly_lbad = err_stats(lse_fly.t(), ref_lse.t(), *LSE_TOL, rows)
            row["ck_ok"] &= ck_lbad == 0
            row["fly_ok"] &= fly_lbad == 0
        if min_q:
            row["fly_ok"] &= row["skip_untouched"]
    if perf:
        flops = attn_flops(c, cfg["hq"], cfg["d"], causal, window)
        ck_us, ck_call_us = device_us(lambda: run_ck(c, causal, window, scale, cap, lse_on, min_q), iters, CK_KERNEL)
        fly_us, _ = device_us(lambda: run_fly(c, causal, window, scale, cap, lse_on, min_q), iters, FLY_KERNEL)
        row.update(ck_us=ck_us, ck_call_us=ck_call_us, fly_us=fly_us, ck_tflops=flops / ck_us / 1e6,
                   fly_tflops=flops / fly_us / 1e6, fly_over_ck=fly_us / ck_us)
    return row


def _lens_str(lens):
    return str(lens[0]) if len(set(lens)) == 1 else f"{min(lens)}..{max(lens)}"


def _cfg(b, qo, kv, hq, hk, d, causal, window=(-1, -1), dtype="bf16", seed=0, **extra):
    qo = [qo] * b if isinstance(qo, int) else list(qo)
    kv = [kv] * b if isinstance(kv, int) else list(kv)
    return dict(b=len(qo), qo=qo, kv=kv, hq=hq, hk=hk, d=d, causal=causal, window=tuple(window),
                dtype=dtype, seed=seed, **extra)


def acc_suite():
    g = torch.Generator().manual_seed(1234)

    def rand_lens(b, max_q, max_k):
        qo = torch.randint(1, max_q + 1, (b,), generator=g).tolist()
        kv = [max(q_, k_) for q_, k_ in zip(qo, torch.randint(1, max_k + 1, (b,), generator=g).tolist())]
        return qo, kv

    cases = []
    for causal in (True, False):
        cases += [
            _cfg(1, 1024, 1024, 32, 8, 128, causal),
            _cfg(1, 1023, 1024, 6, 1, 128, causal),
            _cfg(1, 1024, 1023, 6, 1, 128, causal),  # q > k: top rows fully masked when causal
            _cfg(4, 128, 4096, 32, 8, 128, causal),  # extend with long prefix
            _cfg(7, *rand_lens(7, 1024, 2048), 16, 2, 128, causal),
            _cfg(5, *rand_lens(5, 300, 700), 8, 8, 64, causal),
            _cfg(3, *rand_lens(3, 512, 1024), 16, 4, 256, causal),
            _cfg(3, *rand_lens(3, 512, 1024), 16, 16, 80, causal),  # ViT-like head dim
            _cfg(3, *rand_lens(3, 512, 1024), 8, 2, 128, causal, dtype="fp16"),
            _cfg(16, 1, 777, 32, 8, 128, causal),  # decode-like rows (max_seqlen_q == 1)
            _cfg(2, 1024, 2048, 16, 2, 128, causal, q_mul=8.0),  # peaky softmax
            _cfg(2, 1024, 2048, 16, 2, 128, causal, k_ramp=4.0),  # row max grows across tiles
            _cfg(5, *rand_lens(5, 700, 900), 8, 2, 128, causal, lse=True),
            _cfg(3, *rand_lens(3, 512, 1024), 8, 2, 128, causal, cap=30.0, q_mul=4.0),
            _cfg(3, *rand_lens(3, 512, 1024), 8, 1, 64, causal, sink=True, lse=True),  # gpt-oss sink
            _cfg(6, *rand_lens(6, 600, 600), 8, 2, 128, causal, min_q=300),
        ]
    # Sliding windows, causal and two-sided; StreamingLLM sink tokens.
    cases += [
        _cfg(2, 1024, 1024, 16, 2, 64, True, (128, 0), sink=True, lse=True),  # gpt-oss SWA layer
        _cfg(3, *rand_lens(3, 900, 1500), 8, 2, 128, True, (100, -1)),
        _cfg(3, *rand_lens(3, 900, 1500), 8, 2, 128, False, (64, 32)),
        _cfg(3, *rand_lens(3, 900, 1500), 8, 2, 128, False, (100, -1)),
        _cfg(3, *rand_lens(3, 900, 1500), 8, 2, 128, False, (-1, 50)),
        _cfg(2, 1024, 1024, 8, 2, 128, True, (128, 0, 4)),
        _cfg(3, *rand_lens(3, 900, 1500), 8, 2, 128, False, (64, 32, 8), lse=True),
        _cfg(2, 2048, 2048, 8, 2, 256, True, (511, 0), cap=50.0, q_mul=4.0),  # Gemma-2-like
    ]
    return cases


def perf_suite():
    g = torch.Generator().manual_seed(4321)
    qo = torch.randint(16, 2049, (32,), generator=g).tolist()
    kv = [q + p for q, p in zip(qo, torch.randint(0, 4097, (32,), generator=g).tolist())]
    return [
        # gpt-oss: hd64, 64/8 heads, learned sink; sliding-window and full layers.
        _cfg(1, 8192, 8192, 64, 8, 64, True, (128, 0), sink=True),
        _cfg(4, 2048, 2048, 64, 8, 64, True, (128, 0), sink=True),
        _cfg(1, 8192, 8192, 64, 8, 64, True, sink=True),
        _cfg(4, 2048, 2048, 64, 8, 64, True, sink=True),
        # hd64 dense models.
        _cfg(1, 8192, 8192, 32, 8, 64, True),
        # fp16 hd128.
        _cfg(1, 8192, 8192, 32, 8, 128, True, dtype="fp16"),
        _cfg(4, 2048, 2048, 32, 8, 128, True, dtype="fp16"),
        _cfg(2, 4096, 4096, 32, 8, 128, False, dtype="fp16"),
        # bf16 hd128 sliding window (Mistral-style).
        _cfg(1, 8192, 8192, 32, 8, 128, True, (4095, 0)),
        # hd256 GQA (CK when cu_seqlens_k is its own tensor); Gemma-2-like soft cap + window.
        _cfg(1, 8192, 8192, 16, 2, 256, True),
        _cfg(1, 8192, 8192, 16, 8, 256, True, (4095, 0), cap=50.0),
        # ViT-like: hd80, full attention over many images.
        _cfg(16, 1024, 1024, 16, 16, 80, False),
        # Mixed extend batch, fp16.
        _cfg(32, qo, kv, 32, 8, 128, True, dtype="fp16"),
    ]


ACC_COLS = ["b", "qo", "kv", "hq", "hk", "d", "dtype", "causal", "window", "cap", "sink", "lse", "min_q",
            "q_mul", "k_ramp", "ck_max", "ck_bad", "fly_max", "fly_bad", "ck_lse_max", "fly_lse_max",
            "fly_vs_ck_max", "ck_ok", "fly_ok"]
PERF_COLS = ["b", "qo", "kv", "hq", "hk", "d", "dtype", "causal", "window", "cap", "sink", "ck_us",
             "ck_call_us", "fly_us", "ck_tflops", "fly_tflops", "fly_over_ck", "fly_vs_ck_max"]


def print_table(rows, cols):
    import pandas as pd

    df = pd.DataFrame(rows)
    cols = [x for x in cols if x in df.columns]
    with pd.option_context("display.width", 300, "display.max_columns", 50,
                           "display.float_format", "{:.4g}".format):
        print(df[cols].fillna("").to_string(index=False))
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=["all", "acc", "perf"], default="all")
    ap.add_argument("-b", type=int)
    ap.add_argument("-q", type=int, default=1024)
    ap.add_argument("-k", type=int, default=1024)
    ap.add_argument("--hq", type=int, default=32)
    ap.add_argument("--hk", type=int, default=8)
    ap.add_argument("-d", type=int, default=128)
    ap.add_argument("--causal", type=int, default=1)
    ap.add_argument("--window", type=int, nargs="+", default=[-1, -1])
    ap.add_argument("--cap", type=float, default=0.0)
    ap.add_argument("--sink", action="store_true")
    ap.add_argument("--lse", action="store_true")
    ap.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    ap.add_argument("--no-ref", action="store_true", help="skip the fp32 reference (big shapes)")
    ap.add_argument("--no-perf", action="store_true")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--csv", help="append result rows to this csv")
    ap.add_argument("--tag", default="", help="version label stored with each csv row")
    ap.add_argument("--fly-module", help="varlen_naive.py variant to benchmark (A/B against old commits)")
    args = ap.parse_args()
    if args.fly_module:
        global flydsl_flash_attn_varlen_func
        spec = importlib.util.spec_from_file_location("varlen_variant", args.fly_module)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        flydsl_flash_attn_varlen_func = mod.flydsl_flash_attn_varlen_func

    rows_acc, rows_perf = [], []
    if args.b is not None:
        cfg = _cfg(args.b, args.q, args.k, args.hq, args.hk, args.d, bool(args.causal), args.window,
                   dtype=args.dtype, cap=args.cap, sink=args.sink, lse=args.lse)
        row = run_case(cfg, check_ref=not args.no_ref, perf=not args.no_perf, iters=args.iters)
        (rows_perf if not args.no_perf else rows_acc).append(row)
        print_table([row], ACC_COLS if args.no_perf else ACC_COLS + PERF_COLS[11:-1])
    else:
        if args.suite in ("all", "acc"):
            print("== accuracy (vs fp32 torch reference; *_bad = % elements outside rtol/atol) ==")
            for cfg in acc_suite():
                rows_acc.append(run_case(cfg, check_ref=True, perf=False))
            df = print_table(rows_acc, ACC_COLS)
            print(f"FlyDSL ok: {int(df['fly_ok'].sum())}/{len(df)}   CK ok: {int(df['ck_ok'].sum())}/{len(df)}\n")
        if args.suite in ("all", "perf"):
            print(f"== perf (device time via torch profiler, warm cache, best of 3 x {args.iters} iters; "
                  "ck_us = CK fmha kernel only, ck_call_us = whole mha_varlen_fwd) ==")
            for cfg in perf_suite():
                rows_perf.append(run_case(cfg, check_ref=False, perf=True, iters=args.iters))
            print_table(rows_perf, PERF_COLS)
    if args.csv:
        import pandas as pd

        df = pd.DataFrame(rows_perf if rows_perf else rows_acc)
        df.insert(0, "tag", args.tag)
        df.to_csv(args.csv, mode="a", header=not os.path.exists(args.csv), index=False)


if __name__ == "__main__":
    main()
