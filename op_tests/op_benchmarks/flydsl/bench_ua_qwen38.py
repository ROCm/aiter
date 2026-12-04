# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen3.8 full-attention baseline: FP8 Q + FP8 KV unified attention, Gluon vs FlyDSL.

Times ``aiter.ops.unified_attention.unified_attention`` per (shape, scenario,
backend) with an explicit backend, so the router never picks for us. FlyDSL
declines are recorded with a reason instead of a time. The shape list is data
(``SHAPES``, or ``--shape-spec``) so head-256 FlyDSL work can be re-measured as it
lands. Run on one GPU:

    ENABLE_CK=0 python3 op_tests/op_benchmarks/flydsl/bench_ua_qwen38.py --out /tmp/ua_qwen38.csv
"""

import argparse
import csv
import itertools
import math
import os
import statistics
import sys
import traceback

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
)

import torch

# name -> (Hq, Hkv, D, page, softmax_scale). Data-driven: extend or use --shape-spec.
SHAPES = {
    "h24k4": (24, 4, 256, 16),
    "h12k2": (12, 2, 256, 16),
    "h6k1": (6, 1, 256, 16),
    "h3k1": (3, 1, 256, 16),
    "h16k1": (16, 1, 256, 16),
    "h8k1": (8, 1, 256, 16),
    "h8k2": (8, 2, 256, 16),
    "ctl_h64k8_p64": (64, 8, 128, 64),
    "ctl_h64k8_p16": (64, 8, 128, 16),
}

# name -> (query_lens, kv_lens, nominal context for the --max-check-ctx budget).
# kv_len = cached context + new tokens.
SCENARIOS = {
    "prefill_8k": ([8192], [8192], 8192),
    "prefill_32k": ([32768], [32768], 32768),
    "prefill_4x8k": ([8192] * 4, [8192] * 4, 8192),
    "extend_2k_on_32k": ([2048], [32768 + 2048], 32768),
    "extend_2k_on_96k": ([2048], [98304 + 2048], 98304),
    "extend_2k_on_128k": ([2048], [131072 + 2048], 131072),
    "mixed_2k_on_64k_32dec_32k": (
        [2048] + [1] * 32,
        [65536 + 2048] + [32768] * 32,
        65536,
    ),
}

# Same bound as op_tests/test_unified_attention.py FP8_REL_ERR (bf16 output).
FP8_REL_ERR = 7.7e-2
COLUMNS = [
    "shape", "Hq", "Hkv", "G", "D", "page", "scenario", "backend", "status",
    "decline_reason", "us", "tflops", "max_err", "correct",
]  # fmt: skip


def q8(x):
    from aiter.ops.quant import per_tensor_quant

    return per_tensor_quant(x, quant_dtype=torch.float8_e4m3fn)


def make_case(query_lens, kv_lens, hq, hkv, d, page, seed=3):
    """FP8 Q, FP8 K|V packed in one [pages, Hkv, page, 2D] buffer (vLLM layout),
    passed as strided [pages, page, Hkv, D] views; random page order."""
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    pages = [(n + page - 1) // page for n in kv_lens]
    n_pages = max(1, sum(pages))
    bf = torch.bfloat16
    q, qs = q8(torch.randn(sum(query_lens), hq, d, device=dev, dtype=bf, generator=g))
    k, ks = q8(torch.randn(n_pages, page, hkv, d, device=dev, dtype=bf, generator=g))
    v, vs = q8(torch.randn(n_pages, page, hkv, d, device=dev, dtype=bf, generator=g))
    kv = torch.cat((k.view(torch.uint8), v.view(torch.uint8)), -1)
    kv = kv.transpose(1, 2).contiguous().view(k.dtype)  # [pages, Hkv, page, 2D]
    del k, v
    perm = torch.randperm(n_pages, generator=torch.Generator().manual_seed(seed + 1))
    bt = torch.zeros(len(pages), max(1, max(pages)), device=dev, dtype=torch.int32)
    off = 0
    for i, c in enumerate(pages):
        bt[i, :c] = perm[off : off + c].to(dev, torch.int32)
        off += c
    cu = torch.tensor(
        [0] + list(itertools.accumulate(query_lens)), device=dev, dtype=torch.int32
    )
    return {
        "q": q,
        "kv": kv,
        "out": torch.full(q.shape, float("nan"), device=dev, dtype=bf),
        "cu_seqlens_q": cu,
        "seqused_k": torch.tensor(kv_lens, device=dev, dtype=torch.int32),
        "block_table": bt,
        "q_descale": qs,
        "k_descale": ks,
        "v_descale": vs,
        "d": d,
    }


def clone_case(case):
    """Fresh buffers (new storage) so rotated calls do not share cache lines."""
    new = {
        k: (t.clone() if isinstance(t, torch.Tensor) else t) for k, t in case.items()
    }
    return new


def kv_views(case):
    d = case["d"]
    kv = case["kv"]
    return kv[..., :d].transpose(1, 2), kv[..., d:].transpose(1, 2)


def call_ua(case, backend, query_lens, kv_lens, scale):
    from aiter.ops.unified_attention import unified_attention

    k, v = kv_views(case)
    return unified_attention(
        case["q"],
        k,
        v,
        case["out"],
        case["cu_seqlens_q"],
        max(query_lens),
        case["seqused_k"],
        max(kv_lens),
        scale,
        True,  # causal
        (-1, -1),
        case["block_table"],
        0,
        case["q_descale"],
        case["k_descale"],
        case["v_descale"],
        backend=backend,
    )


def flydsl_decline_reason(case, query_lens, kv_lens, scale):
    """Name the first FlyDSL gate predicate that rejects the call (host-only).

    flydsl_unified_attention returns None without a reason, so re-evaluate the
    gate predicates of unified_attention_kernels in _supported's order, then the
    post-gate checks that return None inside flydsl_unified_attention.
    """
    try:
        import aiter.ops.flydsl.unified_attention_kernels as K
        from aiter.ops.flydsl.unified_attention import unified_attention_flydsl  # noqa

        q, out = case["q"], case["out"]
        k, v = kv_views(case)
        hkv, page = k.shape[2], k.shape[1]
        nseq = len(kv_lens)
        ds = [
            K._as_1d_descale(case[n]) for n in ("q_descale", "k_descale", "v_descale")
        ]
        qd, kd, vd = ds
        cu, sk, bt = case["cu_seqlens_q"], case["seqused_k"], case["block_table"]
        mk = max(kv_lens)
        checks = [
            ("is_flydsl_available", lambda: K.is_flydsl_available(q.device.index)),
            ("softmax_scale invalid", lambda: K._is_valid_softmax_scale(scale)),
            ("dispatch_mode (window/block_table/skip_reduce)",
             lambda: K._dispatch_mode_ok((-1, -1), bt, False)),
            (f"page_geometry (block_size={page}, max_seqlen_k={mk})",
             lambda: K._page_geometry_ok(page, mk)),
            ("dtypes", lambda: K._dtypes_ok(q, k, v, out, cu, sk, bt)),
            ("descales", lambda: K._descales_ok(qd, kd, vd)),
            (f"geometry (head_size={q.shape[-1]}, Hq={q.shape[1]}, Hkv={hkv}; kernel head_dim={K._HEAD_DIM})",
             lambda: K._geometry_ok(q.shape[-1], q.shape[1], hkv)),
            ("shapes (_shapes_ok)",
             lambda: K._shapes_ok(q, out, k, v, bt, cu, sk, mk, hkv, nseq, False, qd, kd, vd)),
            ("strides (_strides_ok: q/out/K|V/block_table)",
             lambda: K._strides_ok(q, out, k, v, bt, q.shape[1], hkv, q.shape[-1], False)),
        ]  # fmt: skip
        for name, fn in checks:
            if not fn():
                return name
        group = q.shape[1] // hkv
        packed = group in K._PACKED_BN64_GROUPS
        if page != K._PAGE_SIZE and not packed:
            return f"page_size {page} needs packed GQA group in {K._PACKED_BN64_GROUPS}, got group {group}"
        mq = max(query_lens)
        if mq != 1 and not (nseq == 1 or q.shape[0] > (nseq - 1) * mq + 1):
            return "causal batch may hold decode rows (M <= (B-1)*max_seqlen_q+1)"
        return "declined after the gate (batch chunks / kernel route); see flydsl_unified_attention"
    except Exception as e:  # noqa: BLE001
        return f"reason lookup failed: {type(e).__name__}: {e}"


def reference(case, query_lens, kv_lens, scale, qchunk=512):
    """fp32 causal paged attention, bottom-right aligned, chunked over query rows."""
    k, v = kv_views(case)
    page, hkv = k.shape[1], k.shape[2]
    hq = case["q"].shape[1]
    g = hq // hkv
    qd, kd, vd = (case[n].float() for n in ("q_descale", "k_descale", "v_descale"))
    bt = case["block_table"]
    outs, start = [], 0
    for i, (ql, kl) in enumerate(zip(query_lens, kv_lens)):
        npg = (kl + page - 1) // page
        idx = bt[i, :npg].long()
        kk = (k[idx].float() * kd).reshape(-1, hkv, k.shape[3])[:kl]
        vv = (v[idx].float() * vd).reshape(-1, hkv, v.shape[3])[:kl]
        kk = kk.repeat_interleave(g, dim=1)
        vv = vv.repeat_interleave(g, dim=1)
        qq = case["q"][start : start + ql].float() * qd * scale
        for s in range(0, ql, qchunk):
            qb = qq[s : s + qchunk]
            n = qb.shape[0]
            att = torch.einsum("qhd,khd->hqk", qb, kk)
            # query row s+r sees kl - ql + s + r + 1 keys
            lim = (kl - ql + s + torch.arange(n, device=att.device) + 1)[:, None]
            mask = torch.arange(kl, device=att.device)[None, :] >= lim
            att.masked_fill_(mask[None], float("-inf"))
            outs.append(torch.einsum("hqk,khd->qhd", torch.softmax(att, -1), vv))
        start += ql
    return torch.cat(outs, 0)


def causal_pairs(query_lens, kv_lens):
    # Query i of a (q, k) row sees k - q + i + 1 keys; closed form of the sum.
    return sum(q * (k - q) + q * (q + 1) // 2 for q, k in zip(query_lens, kv_lens))


def time_median_us(fn_list, iters, warmup):
    """Median per-call time with events, rotating through independent buffer sets."""
    for i in range(warmup):
        fn_list[i % len(fn_list)]()
    torch.cuda.synchronize()
    ts = []
    for i in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        s.record()
        fn_list[i % len(fn_list)]()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(ts)


def run_point(name, spec, sc_name, backend, args, ref_cache):
    hq, hkv, d, page = spec
    query_lens, kv_lens, ctx = SCENARIOS[sc_name]
    scale = 0.0625 if d == 256 else d**-0.5
    row = dict.fromkeys(COLUMNS, "")
    row.update(shape=name, Hq=hq, Hkv=hkv, G=hq // hkv, D=d, page=page,
               scenario=sc_name, backend=backend)  # fmt: skip
    case = make_case(query_lens, kv_lens, hq, hkv, d, page)
    try:
        call_ua(case, backend, query_lens, kv_lens, scale)
        torch.cuda.synchronize()
    except RuntimeError as e:
        if backend == "flydsl" and "does not support this configuration" in str(e):
            row["status"] = "declined"
            row["decline_reason"] = flydsl_decline_reason(
                case, query_lens, kv_lens, scale
            )
            return row
        raise
    row["status"] = "ok"

    if args.check and ctx <= args.max_check_ctx:
        key = (name, sc_name)
        if key not in ref_cache:
            ref_cache.clear()
            ref_cache[key] = reference(case, query_lens, kv_lens, scale)
        want = ref_cache[key]
        got = case["out"].float()
        err = (got - want).abs().max().item()
        atol = FP8_REL_ERR * want.abs().max().item()
        row["max_err"] = f"{err:.6g}"
        row["correct"] = bool(err <= atol)  # NaN output compares False

    case_bytes = sum(t.nbytes for t in case.values() if isinstance(t, torch.Tensor))
    n_rot = max(1, min(args.max_rotate, math.ceil(args.rotate_mb * 2**20 / case_bytes)))
    cases = [case] + [clone_case(case) for _ in range(n_rot - 1)]
    fns = [(lambda c=c: call_ua(c, backend, query_lens, kv_lens, scale)) for c in cases]
    us = time_median_us(fns, args.iters, args.warmup)
    flops = 4 * hq * d * causal_pairs(query_lens, kv_lens)
    row["us"] = f"{us:.2f}"
    row["tflops"] = f"{flops / us / 1e6:.2f}"
    return row


def parse_shape_spec(s):
    hq, hkv, d, page = (int(x) for x in s.split(":"))
    return f"h{hq}k{hkv}_d{d}_p{page}", (hq, hkv, d, page)


def print_summary(rows):
    print("\n## Summary\n")
    print(
        "| shape | scenario | gluon us | flydsl us | flydsl status | speedup (gluon/flydsl) | correct (gluon/flydsl) |"
    )
    print("|---|---|---|---|---|---|---|")  # fmt: skip
    by = {}
    for r in rows:
        by.setdefault((r["shape"], r["scenario"]), {})[r["backend"]] = r
    for (shape, sc), b in by.items():
        gl, fl = b.get("gluon"), b.get("flydsl")

        def t(r):
            return r["us"] if r and r["status"] == "ok" else "-"

        fstat = "-"
        if fl:
            fstat = fl["status"]
            if fl["status"] == "declined" or fl["status"] == "error":
                fstat += f": {fl['decline_reason']}"
        sp = "-"
        if gl and fl and gl["status"] == "ok" and fl["status"] == "ok":
            sp = f"{float(gl['us']) / float(fl['us']):.2f}x"
        cor = "/".join(
            str(r["correct"]) if r and r["correct"] != "" else "-" for r in (gl, fl)
        )
        print(f"| {shape} | {sc} | {t(gl)} | {t(fl)} | {fstat} | {sp} | {cor} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="bench_ua_qwen38.csv")
    ap.add_argument(
        "--shapes", default="all", help=f"comma list of {list(SHAPES)} or 'all'"
    )
    ap.add_argument("--shape-spec", action="append", default=[],
                    help="extra shape Hq:Hkv:D:page (repeatable)")  # fmt: skip
    ap.add_argument(
        "--scenarios", default="all", help=f"comma list of {list(SCENARIOS)} or 'all'"
    )
    ap.add_argument(
        "--backends", default="gluon,flydsl", help="comma list of gluon,flydsl,triton"
    )
    ap.add_argument("--check", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-check-ctx", type=int, default=32768,
                    help="skip the fp32 reference when scenario context exceeds this")  # fmt: skip
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--rotate-mb", type=int, default=512,
                    help="target footprint of rotated buffer sets (defeats L2/MALL)")  # fmt: skip
    ap.add_argument("--max-rotate", type=int, default=4)
    args = ap.parse_args()

    shapes = dict(SHAPES)
    for s in args.shape_spec:
        n, spec = parse_shape_spec(s)
        shapes[n] = spec
    sel = list(shapes) if args.shapes == "all" else args.shapes.split(",")
    if args.shapes == "all" and args.shape_spec:
        sel = list(shapes)
    scs = list(SCENARIOS) if args.scenarios == "all" else args.scenarios.split(",")
    for n in sel:
        if n not in shapes:
            ap.error(f"unknown shape {n}")
    for n in scs:
        if n not in SCENARIOS:
            ap.error(f"unknown scenario {n}")
    backends = args.backends.split(",")

    rows, ref_cache = [], {}
    for name, sc, be in itertools.product(sel, scs, backends):
        try:
            row = run_point(name, shapes[name], sc, be, args, ref_cache)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            hq, hkv, d, page = shapes[name]
            row = dict.fromkeys(COLUMNS, "")
            row.update(shape=name, Hq=hq, Hkv=hkv, G=hq // hkv, D=d, page=page,
                       scenario=sc, backend=be, status="error",
                       decline_reason=f"{type(e).__name__}: {str(e)[:200]}")  # fmt: skip
            torch.cuda.empty_cache()
        rows.append(row)
        print(
            f"{name} {sc} {be}: {row['status']} us={row['us']} {row['decline_reason']}",
            flush=True,
        )
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, COLUMNS)
            w.writeheader()
            w.writerows(rows)
        torch.cuda.empty_cache()
    print_summary(rows)


if __name__ == "__main__":
    main()
