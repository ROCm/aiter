# SPDX-License-Identifier: MIT
"""Accuracy + perf harness: FlyDSL batch prefill vs CK ``mha_batch_prefill_func``.

Inputs mimic SGLang's default MHA prefill / extend call: linear KV cache
(``[slots, Hk, D]`` at page 1, ``[pages, page_size, Hk, D]`` otherwise),
shuffled page ids, 1D page table (``kv_indptr`` + ``kv_page_indices``).

  python bench_batch_prefill.py                      # accuracy suite + perf suite
  python bench_batch_prefill.py --suite acc          # accuracy only
  python bench_batch_prefill.py -b 4 -q 512 -k 4096 --hq 32 --hk 8 -d 128 --causal 1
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
from bp_naive import flydsl_batch_prefill  # noqa: E402

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
# Same tolerances as op_tests/test_batch_prefill.py (kernel vs fp32 reference).
TOL = {torch.bfloat16: (2e-2, 1e-2), torch.float16: (1e-3, 1e-3)}


def make_case(batch, qo_lens, kv_lens, hq, hk, d, page_size, dtype, seed=0,
              extra_pages=7, shuffle=True, q_mul=1.0, k_ramp=0.0):
    """``q_mul`` sharpens the softmax; ``k_ramp`` scales K by 1 + k_ramp * pos / kv_len
    along each sequence, so the row max keeps growing across tiles."""
    torch.manual_seed(seed)
    dev = "cuda"
    qo_lens = torch.tensor(qo_lens, dtype=torch.int32)
    kv_lens = torch.tensor(kv_lens, dtype=torch.int32)
    pages_per_seq = (kv_lens + page_size - 1) // page_size
    num_pages = int(pages_per_seq.sum()) + extra_pages  # unused pages in the pool
    cu_q = torch.zeros(batch + 1, dtype=torch.int32)
    cu_q[1:] = torch.cumsum(qo_lens, 0)
    kv_indptr = torch.zeros(batch + 1, dtype=torch.int32)
    kv_indptr[1:] = torch.cumsum(pages_per_seq, 0)
    perm = torch.randperm(num_pages) if shuffle else torch.arange(num_pages)
    kv_indices = perm.to(torch.int32)[: int(kv_indptr[-1])]
    last_page = ((kv_lens - 1) % page_size + 1).to(torch.int32)

    total_q = int(cu_q[-1])
    q = (torch.randn(total_q, hq, d, device=dev) * q_mul).to(dtype)
    if page_size == 1:
        kv_shape = (num_pages, hk, d)
    else:
        kv_shape = (num_pages, page_size, hk, d)
    k = torch.randn(kv_shape, device=dev)
    if k_ramp:
        k_tok = k.view(num_pages * page_size, hk, d)
        for b in range(batch):
            pages = kv_indices[kv_indptr[b] : kv_indptr[b + 1]].long()
            slots = (pages[:, None] * page_size + torch.arange(page_size)).flatten()[: kv_lens[b]]
            ramp = 1.0 + k_ramp * torch.arange(len(slots)) / max(len(slots), 1)
            k_tok[slots.to(dev)] *= ramp.to(dev)[:, None, None]
    k = k.to(dtype)
    v = torch.randn(kv_shape, device=dev, dtype=dtype)
    return dict(
        q=q,
        k=k,
        v=v,
        cu_q=cu_q.to(dev),
        kv_indptr=kv_indptr.to(dev),
        kv_indices=kv_indices.to(dev),
        last_page=last_page.to(dev),
        max_q=int(qo_lens.max()),
        max_k=int(kv_lens.max()),
        qo_lens=qo_lens.tolist(),
        kv_lens=kv_lens.tolist(),
        cu_q_cpu=cu_q.tolist(),
        kv_indptr_cpu=kv_indptr.tolist(),
        kv_indices_cpu=kv_indices,
        page_size=page_size,
    )


def gather_kv(c, b, cache):
    pages = c["kv_indices_cpu"][c["kv_indptr_cpu"][b] : c["kv_indptr_cpu"][b + 1]]
    x = cache[pages.to(cache.device).long()]
    if c["page_size"] > 1:
        x = x.flatten(0, 1)
    return x[: c["kv_lens"][b]]


def ref_attention(c, causal, scale):
    """fp32 reference; bottom-right causal; fully masked rows give 0."""
    q = c["q"]
    hq, hk = q.size(1), c["k"].size(-2)
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    for b in range(len(c["qo_lens"])):
        q0, q1 = c["cu_q_cpu"][b], c["cu_q_cpu"][b + 1]
        sq, sk = q1 - q0, c["kv_lens"][b]
        if sq == 0 or sk == 0:
            continue
        qi = q[q0:q1].float()
        ki = gather_kv(c, b, c["k"]).float().repeat_interleave(hq // hk, dim=1)
        vi = gather_kv(c, b, c["v"]).float().repeat_interleave(hq // hk, dim=1)
        row = torch.arange(sq, device=q.device)[:, None]
        col = torch.arange(sk, device=q.device)[None, :]
        masked = col > row + sk - sq if causal else None
        for h0 in range(0, hq, 8):
            hs = slice(h0, min(h0 + 8, hq))
            s = torch.einsum("qhd,khd->hqk", qi[:, hs], ki[:, hs]) * scale
            if masked is not None:
                s.masked_fill_(masked, float("-inf"))
            p = torch.softmax(s, dim=-1).nan_to_num_(0.0)
            out[q0:q1, hs] = torch.einsum("hqk,khd->qhd", p, vi[:, hs])
    return out


def attn_flops(c, hq, d, causal):
    pairs = 0
    for sq, sk in zip(c["qo_lens"], c["kv_lens"]):
        if not causal:
            pairs += sq * sk
            continue
        # row r sees min(sk, max(0, r + 1 + sk - sq)) keys
        for r in range(sq):
            pairs += min(sk, max(0, r + 1 + sk - sq))
    return 4 * hq * d * pairs


def run_ck(c, causal, scale):
    return aiter.mha_batch_prefill_func(
        c["q"],
        c["k"],
        c["v"],
        c["cu_q"],
        c["kv_indptr"],
        c["kv_indices"],
        c["max_q"],
        c["max_k"],
        softmax_scale=scale,
        causal=causal,
        kv_last_page_lens=c["last_page"],
    )


def run_fly(c, causal, scale):
    return flydsl_batch_prefill(
        c["q"],
        c["k"],
        c["v"],
        c["cu_q"],
        c["kv_indptr"],
        c["kv_indices"],
        c["max_q"],
        c["max_k"],
        softmax_scale=scale,
        causal=causal,
        kv_last_page_lens=c["last_page"],
    )


def err_stats(x, ref, dtype):
    rtol, atol = TOL[dtype]
    diff = (x.float() - ref.float()).abs()
    bad = diff > atol + rtol * ref.float().abs()
    return diff.max().item(), diff.mean().item(), bad.float().mean().item() * 100


CK_KERNEL = "FmhaBatchPrefill"
FLY_KERNEL = "batch_prefill_kernel"


def device_us(fn, iters, kernel_pat, warmup=3, repeats=3):
    """Best of ``repeats`` (main-kernel us, all-kernels us) per call, from torch profiler device time.

    The trace can miss launches (it often drops the last one of a long kernel), so the main
    kernel is averaged over the launches it recorded; a repeat that kept fewer than half is
    discarded.
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    best = None
    for _ in range(repeats):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
        main = other = 0.0
        launches = 0
        for ev in prof.key_averages():
            if kernel_pat in ev.key:
                main += ev.device_time_total
                launches += ev.count
            else:
                other += ev.device_time_total
        if 2 * launches < iters:
            continue
        main_us = main / launches
        if best is None or main_us < best[0]:
            best = (main_us, main_us + other / iters)
    if best is None:
        raise RuntimeError(f"profiler traces kept under half of the '{kernel_pat}' launches")
    return best


def run_case(cfg, check_ref=True, perf=True, iters=30):
    dtype = DTYPES[cfg["dtype"]]
    c = make_case(
        cfg["b"], cfg["qo"], cfg["kv"], cfg["hq"], cfg["hk"], cfg["d"],
        cfg["page"], dtype, seed=cfg.get("seed", 0),
        q_mul=cfg.get("q_mul", 1.0), k_ramp=cfg.get("k_ramp", 0.0),
    )
    causal = cfg["causal"]
    scale = cfg["d"] ** -0.5
    row = dict(cfg)
    row["qo"] = _lens_str(cfg["qo"])
    row["kv"] = _lens_str(cfg["kv"])

    out_ck = run_ck(c, causal, scale)
    t0 = time.time()
    out_fly = run_fly(c, causal, scale)
    torch.cuda.synchronize()
    row["fly_first_call_s"] = time.time() - t0

    row["fly_vs_ck_max"] = (out_fly.float() - out_ck.float()).abs().max().item()
    if check_ref:
        ref = ref_attention(c, causal, scale)
        ck_max, ck_mean, ck_bad = err_stats(out_ck, ref, dtype)
        fl_max, fl_mean, fl_bad = err_stats(out_fly, ref, dtype)
        row.update(ck_max=ck_max, ck_mean=ck_mean, ck_bad=ck_bad)
        row.update(fly_max=fl_max, fly_mean=fl_mean, fly_bad=fl_bad)
        # ok = no element outside the op-test tolerance. FlyDSL must also keep its
        # worst error within 2x of CK's (plus ~1 bf16 ulp) whenever CK itself is ok.
        row["ck_ok"] = ck_bad == 0
        row["fly_ok"] = fl_bad == 0 and (not row["ck_ok"] or fl_max <= 2 * ck_max + 4e-3)
    if perf:
        flops = attn_flops(c, cfg["hq"], cfg["d"], causal)
        ck_us, ck_call_us = device_us(lambda: run_ck(c, causal, scale), iters, CK_KERNEL)
        fly_us, _ = device_us(lambda: run_fly(c, causal, scale), iters, FLY_KERNEL)
        row.update(
            ck_us=ck_us,
            ck_call_us=ck_call_us,
            fly_us=fly_us,
            ck_tflops=flops / ck_us / 1e6,
            fly_tflops=flops / fly_us / 1e6,
            fly_over_ck=fly_us / ck_us,
        )
    return row


def _lens_str(lens):
    return str(lens[0]) if len(set(lens)) == 1 else f"{min(lens)}..{max(lens)}"


def _cfg(b, qo, kv, hq, hk, d, causal, page=1, dtype="bf16", seed=0, **extra):
    qo = [qo] * b if isinstance(qo, int) else list(qo)
    kv = [kv] * b if isinstance(kv, int) else list(kv)
    return dict(b=b, qo=qo, kv=kv, hq=hq, hk=hk, d=d, causal=causal, page=page, dtype=dtype,
                seed=seed, **extra)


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
            _cfg(3, *rand_lens(3, 512, 1024), 8, 2, 128, causal, page=16),
            _cfg(3, *rand_lens(3, 512, 1024), 8, 2, 128, causal, dtype="fp16"),
            _cfg(16, 1, 777, 32, 8, 128, causal),  # decode-like rows
            _cfg(2, 1024, 2048, 16, 2, 128, causal, q_mul=8.0),  # peaky softmax
            _cfg(2, 1024, 2048, 16, 2, 128, causal, k_ramp=4.0),  # row max grows across tiles
        ]
    return cases


def perf_suite():
    cases = []
    for hq, hk, d in ((32, 8, 128), (64, 8, 128), (16, 2, 256)):
        cases += [
            _cfg(1, 8192, 8192, hq, hk, d, True),
            _cfg(4, 2048, 2048, hq, hk, d, True),
            _cfg(16, 512, 512, hq, hk, d, True),
            _cfg(8, 512, 4096, hq, hk, d, True),
            _cfg(2, 4096, 4096, hq, hk, d, False),
        ]
    g = torch.Generator().manual_seed(4321)
    # SGLang-like mixed extend batch: random new tokens over random cached prefixes.
    qo = torch.randint(16, 2049, (32,), generator=g).tolist()
    kv = [q + p for q, p in zip(qo, torch.randint(0, 4097, (32,), generator=g).tolist())]
    cases.append(_cfg(32, qo, kv, 32, 8, 128, True))
    # One long prefill plus short requests: most of the max_seqlen_q grid is empty.
    cases.append(_cfg(17, [8192] + [128] * 16, [8192] + [128] * 16, 32, 8, 128, True))
    return cases


ACC_COLS = ["b", "qo", "kv", "hq", "hk", "d", "page", "dtype", "causal", "q_mul", "k_ramp",
            "ck_max", "ck_bad", "fly_max", "fly_bad", "fly_vs_ck_max", "ck_ok", "fly_ok"]
PERF_COLS = ["b", "qo", "kv", "hq", "hk", "d", "causal", "ck_us", "ck_call_us", "fly_us",
             "ck_tflops", "fly_tflops", "fly_over_ck", "fly_vs_ck_max"]


def print_table(rows, cols):
    import pandas as pd

    df = pd.DataFrame(rows)
    cols = [x for x in cols if x in df.columns]
    with pd.option_context("display.width", 250, "display.max_columns", 50,
                           "display.float_format", "{:.4g}".format):
        print(df[cols].to_string(index=False))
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
    ap.add_argument("--page", type=int, default=1)
    ap.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    ap.add_argument("--no-ref", action="store_true", help="skip the fp32 reference (big shapes)")
    ap.add_argument("--no-perf", action="store_true")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--csv", help="append result rows to this csv")
    ap.add_argument("--tag", default="", help="version label stored with each csv row")
    ap.add_argument("--fly-module", help="bp_naive.py variant to benchmark (A/B against old commits)")
    args = ap.parse_args()
    if args.fly_module:
        global flydsl_batch_prefill
        spec = importlib.util.spec_from_file_location("bp_variant", args.fly_module)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        flydsl_batch_prefill = mod.flydsl_batch_prefill

    rows_acc, rows_perf = [], []
    if args.b is not None:
        cfg = _cfg(args.b, args.q, args.k, args.hq, args.hk, args.d, bool(args.causal),
                   page=args.page, dtype=args.dtype)
        row = run_case(cfg, check_ref=not args.no_ref, perf=not args.no_perf, iters=args.iters)
        (rows_perf if not args.no_perf else rows_acc).append(row)
        print_table([row], ACC_COLS if args.no_perf else ACC_COLS + PERF_COLS[7:-1])
    else:
        if args.suite in ("all", "acc"):
            print("== accuracy (vs fp32 torch reference; *_bad = % elements outside rtol/atol) ==")
            for cfg in acc_suite():
                rows_acc.append(run_case(cfg, check_ref=True, perf=False))
            df = print_table(rows_acc, ACC_COLS)
            print(f"FlyDSL ok: {int(df['fly_ok'].sum())}/{len(df)}   "
                  f"CK ok: {int(df['ck_ok'].sum())}/{len(df)}\n")
        if args.suite in ("all", "perf"):
            print(f"== perf (device time via torch profiler, warm cache, best of 3 x {args.iters} iters; "
                  "ck_us = CK fmha kernel only, ck_call_us = whole mha_batch_prefill_func) ==")
            for cfg in perf_suite():
                rows_perf.append(run_case(cfg, check_ref=False, perf=True, iters=args.iters))
            print_table(rows_perf, PERF_COLS)
    if args.csv:
        import pandas as pd

        df = pd.DataFrame(rows_acc + rows_perf)
        df.insert(0, "tag", args.tag)
        df.to_csv(args.csv, mode="a", header=not os.path.exists(args.csv), index=False)


if __name__ == "__main__":
    main()
