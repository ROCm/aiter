# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Generalization sweep: head-256 FP8 unified attention, FlyDSL vs Gluon.

Tests whether the speedups measured by bench_ua_qwen38.py on 5 scenarios hold across
head configs, page sizes and scenario families, and records the data needed to
retune the router's low-occupancy rule and the split-KV heuristic. Per point:
FlyDSL correctness vs the bench's fp32 reference, FlyDSL and Gluon timed interleaved
in one process, the router's auto decision, the heuristic split count and, for
extend and single-sequence prefill points, FlyDSL timed at forced split counts (monkeypatching
``_packed_kv_splits``; no source edit). One job = one (config, page) pair:

    ENABLE_CK=0 FLYDSL_RUNTIME_ENABLE_CACHE=0 python3 <this> --configs h24k4 --pages 64 --out /tmp/x.csv
    <this> --dry-run                 # list points, no GPU
    <this> --precompile              # compile every FlyDSL variant of the job into
                                     # $FLYDSL_RUNTIME_CACHE_DIR with no device (run under offlease --compile-only)
    <this> --expect-cached ...       # normal run that fails if any FlyDSL variant had to compile
    <this> --scenario-set heldout    # shapes the split rule was not fitted on (default: main)
    <this> --scenario-set gaps --pages 16,32,64
    <this> --merge <outdir>          # concatenate CSVs, write all.csv + summary.md
"""

import argparse
import csv
import glob
import math
import os
import statistics
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, HERE)

# name -> (Hq, Hkv)
CONFIGS = {
    "h24k4": (24, 4),
    "h12k2": (12, 2),
    "h6k1": (6, 1),
    "h3k1": (3, 1),
    "h16k1": (16, 1),
    "h8k1": (8, 1),
    "h8k2": (8, 2),
}
PAGES = (16, 64)
D = 256
SCALE = 0.0625
MAX_CTX = 131072  # FlyDSL _MAX_KV_TILES (2048) * 64-token tiles
BLOCK_M = 128  # router/kernel packed-BN64 query-row tile
FORCED_SPLITS = (1, 2, 4, 8, 16)
FAMILIES_WITH_ORACLE = ("extend", "vextend", "prefill", "mixed")


def build_heldout_points():
    """Shapes the split rule was not fitted on (the fit used build_main_points)."""
    pts = []
    for q in (1024, 8192):
        for c in (6000, 24000, 70000):
            pts.append(("extend", f"extend_{q}_on_{c}", [q], [c + q]))
    ctxs = [6000, 24000, 70000]
    pts.append(("vextend", "vextend_1024x3_on_6k24k70k", [1024] * 3,
                [c + 1024 for c in ctxs]))  # fmt: skip
    ql, cs = [256, 8192], [70000, 2000]
    pts.append(("vextend", "vextend_256_8192_on_70k2k", ql,
                [c + q for c, q in zip(cs, ql)]))  # fmt: skip
    for n in (1536, 24000):
        pts.append(("prefill", f"prefill_{n}", [n], [n]))
    return pts


def build_main_points():
    """[(family, scenario, query_lens, kv_lens)] before the context cap."""
    pts = []
    for n in (512, 1000, 2048, 3000, 5000, 12000, 48000):
        pts.append(("prefill", f"prefill_{n}", [n], [n]))
    for q in (512, 2048, 4096, 16384):
        for c in (3000, 12000, 48000, 100000):
            pts.append(("extend", f"extend_{q}_on_{c}", [q], [c + q]))
    pts.append(("vprefill", "vprefill_1k3k5k12k", [1000, 3000, 5000, 12000],
                [1000, 3000, 5000, 12000]))  # fmt: skip
    pts.append(("vprefill", "vprefill_8x512_16384", [512] * 8 + [16384],
                [512] * 8 + [16384]))  # fmt: skip
    ctxs = [3000, 12000, 48000, 100000]
    pts.append(("vextend", "vextend_2048x4_on_3k12k48k100k", [2048] * 4,
                [c + 2048 for c in ctxs]))  # fmt: skip
    ql, cs = [512, 4096, 1000], [12000, 60000, 5000]
    pts.append(("vextend", "vextend_512_4096_1000_on_12k60k5k", ql,
                [c + q for c, q in zip(cs, ql)]))  # fmt: skip
    pts.append(("mixed", "mixed_2k_on_64k_32dec_32k", [2048] + [1] * 32,
                [65536 + 2048] + [32768] * 32))  # fmt: skip
    return pts


def build_gaps_points():
    """Shapes outside main/heldout: large batches, off-grid lengths, near-cap context,
    short-query extends and decode-heavy mixed batches."""
    pts = []
    for n, q, c in ((64, 256, 4000), (128, 128, 2000), (200, 64, 8000)):
        pts.append(("vextend", f"vextend_{q}x{n}_on_{c}", [q] * n, [c + q] * n))
    pts.append(("extend", "extend_777_on_3001", [777], [3001 + 777]))
    pts.append(("extend", "extend_1531_on_12345", [1531], [12345 + 1531]))
    pts.append(("prefill", "prefill_4099", [4099], [4099]))
    ql, cs = [333, 1777, 5003], [7, 4097, 29999]
    pts.append(("vextend", "vextend_333_1777_5003_on_7_4097_29999", ql,
                [c + q for c, q in zip(cs, ql)]))  # fmt: skip
    for q, c in ((2048, 129000), (8192, 120000)):
        pts.append(("extend", f"extend_{q}_on_{c}", [q], [c + q]))
    for n, q, c in ((64, 4, 16000), (32, 16, 20000)):
        pts.append(("vextend", f"vextend_{q}x{n}_on_{c}", [q] * n, [c + q] * n))
    pts.append(("mixed", "mixed_1k_on_16k_128dec_8k", [1024] + [1] * 128,
                [16000 + 1024] + [8000] * 128))  # fmt: skip
    pts.append(("mixed", "mixed_2x512_prefill_256dec_4k", [512] * 2 + [1] * 256,
                [512] * 2 + [4000] * 256))  # fmt: skip
    return pts


def build_points(scenario_set="main"):
    pts = []
    if scenario_set in ("main", "all"):
        pts += build_main_points()
    if scenario_set in ("heldout", "all"):
        pts += build_heldout_points()
    if scenario_set in ("gaps", "all"):
        pts += build_gaps_points()
    return pts


def select_points(smoke, scenario_set="main", scenarios="all"):
    keep, skipped = [], []
    names = None if scenarios == "all" else set(scenarios.split(","))
    for p in build_points(scenario_set):
        if names is not None and p[1] not in names:
            continue
        (skipped if max(p[3]) > MAX_CTX else keep).append(p)
    if smoke:
        keep = [p for p in keep if p[1] in ("prefill_512", "extend_512_on_3000")]
    return keep, skipped


COLUMNS = [
    "config", "Hq", "Hkv", "G", "page", "family", "scenario", "query_lens", "kv_lens",
    "total_q", "max_kv", "hkv_qblocks", "wgs_slots", "heur_splits",
    "fly_status", "decline_reason", "fly_med_us", "fly_min_us", "fly_err", "fly_correct",
    "gl_status", "gl_med_us", "gl_min_us", "gl_err", "gl_correct", "speedup_med",
    "auto_pick", "auto_reason",
] + [f"s{s}_{m}" for s in FORCED_SPLITS for m in ("med_us", "min_us", "ok")]  # fmt: skip


def forced_split_list(family, kl):
    """Forced split counts a point is timed at (shared by the run and --precompile)."""
    if family not in FAMILIES_WITH_ORACLE:
        return []
    tiles = -(-max(kl) // 64)
    return [s for s in FORCED_SPLITS if tiles / s >= 1]


def fmt_lens(xs):
    if len(xs) > 1 and len(set(xs)) == 1:
        return f"{xs[0]}*{len(xs)}"
    if len(xs) > 6 and len(set(xs[1:])) == 1:
        return f"{xs[0]},{xs[1]}*{len(xs) - 1}"
    return ",".join(str(x) for x in xs)


def time_us(fn):
    import torch

    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) * 1000.0


def interleaved(variants, cases, rounds, warmup):
    """variants: {name: fn(case)}. Round-robin A,B,A,B...; rotate buffer sets per round."""
    import torch

    for _ in range(warmup):
        for fn in variants.values():
            fn(cases[0])
    torch.cuda.synchronize()
    ts = {n: [] for n in variants}
    for r in range(rounds):
        c = cases[r % len(cases)]
        for n, fn in variants.items():
            ts[n].append(time_us(lambda fn=fn, c=c: fn(c)))
    return {n: (statistics.median(t), min(t)) for n, t in ts.items()}


# Wall-clock phases of one job, printed at the end as "PHASES". flydsl_compile counts
# MlirCompiler.compile calls, i.e. FlyDSL disk-cache misses.
T = {"flydsl_compile_s": 0.0, "flydsl_compiles": 0, "inputs_s": 0.0, "gluon_first_s": None,
     "reference_s": 0.0}  # fmt: skip


def _hook_flydsl_compile():
    import time

    from flydsl.compiler.jit_function import MlirCompiler

    orig = MlirCompiler.compile

    def timed(*a, **kw):
        t = time.time()
        try:
            return orig(*a, **kw)
        finally:
            T["flydsl_compile_s"] += time.time() - t
            T["flydsl_compiles"] += 1

    MlirCompiler.compile = (
        staticmethod(timed)
        if isinstance(MlirCompiler.__dict__.get("compile"), staticmethod)
        else timed
    )


def run_point(cfg, page, pt, args, K, B, order=(None,)):
    """One scenario. order: policy arms to time on the SAME inputs and reference (None = ambient policy).
    Returns {arm: row}."""
    import torch

    from aiter.ops.unified_attention import _flydsl_auto_worthwhile

    family, sc, ql, kl = pt
    hq, hkv = CONFIGS[cfg]
    g = hq // hkv
    row = dict.fromkeys(COLUMNS, "")
    total_q = sum(ql)
    num_wgs = hkv * -(-total_q // (BLOCK_M // g))
    row.update(config=cfg, Hq=hq, Hkv=hkv, G=g, page=page, family=family, scenario=sc,
               query_lens=fmt_lens(ql), kv_lens=fmt_lens(kl), total_q=total_q,
               max_kv=max(kl), hkv_qblocks=num_wgs)  # fmt: skip

    t0 = time.time()
    if (
        "first_gpu_s" not in T
    ):  # lease-relative time of the first device work (make_case's randn)
        T["first_gpu_s"] = t0 - T["t_start"]
    case = B.make_case(ql, kl, hq, hkv, D, page)
    torch.cuda.synchronize()
    T["inputs_s"] += time.time() - t0
    dev = case["q"].device
    slots = 2 * K._num_cu(
        dev
    )  # D256: 2 resident WGs per CU, as in flydsl_unified_attention
    row["wgs_slots"] = slots
    heur = (
        K._packed_kv_splits(num_wgs, max(kl), max(ql), total_q, len(ql))
        if max(ql) > 1
        else 1
    )
    row["heur_splits"] = heur

    def fly(c):
        return B.call_ua(c, "flydsl", ql, kl, SCALE)

    def gluon(c):
        return B.call_ua(c, "gluon", ql, kl, SCALE)

    ref = None
    if args.check:
        t0 = time.time()
        ref = B.reference(case, ql, kl, SCALE)
        torch.cuda.synchronize()
        T["reference_s"] += time.time() - t0
        atol = B.FP8_REL_ERR * ref.abs().max().item()

    def check(fn, c, row, prefix):
        c["out"].fill_(float("nan"))
        fn(c)
        torch.cuda.synchronize()
        err = (c["out"].float() - ref).abs().max().item()
        row[f"{prefix}_err"] = f"{err:.6g}"
        row[f"{prefix}_correct"] = bool(err <= atol)  # NaN compares False

    # Gluon is policy-independent: checked once, shared by every arm's row. It runs everywhere (including
    # declined/mixed points).
    gl_ok = True
    gl_fields = {}
    t_gl = time.time()
    try:
        if ref is not None:
            check(gluon, case, gl_fields, "gl")
        else:
            gluon(case)
        gl_fields["gl_status"] = "ok"
        if T["gluon_first_s"] is None:  # first call carries the Triton/Gluon JIT
            T["gluon_first_s"] = time.time() - t_gl
    except Exception as e:  # noqa: BLE001
        gl_ok = False
        gl_fields["gl_status"] = f"error: {type(e).__name__}: {str(e)[:150]}"

    # Forced-split variants (extend, vextend, prefill and mixed). Patching the module global works because
    # flydsl_unified_attention resolves _packed_kv_splits at call time.
    orig_splits = K._packed_kv_splits
    k_views, _ = B.kv_views(case)
    worthwhile = _flydsl_auto_worthwhile(
        case["q"], k_views, True, max(ql), case["seqused_k"]
    )
    rows, fly_oks, forceds = {}, {}, {}

    def fly_forced(s):
        def fn(c):
            K._packed_kv_splits = lambda *a, **kw: s
            try:
                return fly(c)
            finally:
                K._packed_kv_splits = orig_splits

        return fn

    # Phase 1, per arm: FlyDSL gate, router decision and correctness against the shared reference.
    try:
        for arm in order:
            if arm is not None:
                K._SPLIT_POLICY = arm  # read at call time (line `split_tile = _SPLIT_POLICY == "tile"`)
            r = dict(row)
            r.update(gl_fields)
            rows[arm] = r
            fly_ok = True
            try:
                fly(case)
                torch.cuda.synchronize()
            except RuntimeError as e:
                if "does not support this configuration" not in str(e):
                    raise
                fly_ok = False
                r["fly_status"] = "declined"
                r["decline_reason"] = B.flydsl_decline_reason(case, ql, kl, SCALE)
            if fly_ok:
                r["fly_status"] = "ok"
            fly_oks[arm] = fly_ok
            # Router decision: _flydsl_auto_worthwhile is a pure host function, called as-is
            # (causal prefill/extend, max_seqlen_q > 1, so the decode shortcut never applies).
            if not worthwhile:
                r["auto_pick"], r["auto_reason"] = (
                    "gluon",
                    "router pre-check (occupancy)",
                )
            elif not fly_ok:
                r["auto_pick"], r["auto_reason"] = "gluon", "flydsl declined"
            else:
                r["auto_pick"], r["auto_reason"] = "flydsl", "router pre-check passed"
            forceds[arm] = forced_split_list(family, kl) if fly_ok else []
            if fly_ok and ref is not None:
                check(fly, case, r, "fly")
            for s in forceds[arm]:
                if ref is not None:
                    case["out"].fill_(float("nan"))
                    fly_forced(s)(case)
                    torch.cuda.synchronize()
                    err = (case["out"].float() - ref).abs().max().item()
                    r[f"s{s}_ok"] = bool(err <= atol)
        ref = None  # free the fp32 reference before timing

        # Phase 2: timing, arms in `order` (alternated by the caller), identical per-arm region to the
        # single-arm job: gluon, fly and forced splits interleaved round-robin over rotated buffer sets.
        cases = None
        for arm in order:
            if arm is not None:
                K._SPLIT_POLICY = arm
            r, fly_ok, forced = rows[arm], fly_oks[arm], forceds[arm]
            variants = {}
            if gl_ok:
                variants["gl"] = gluon
            if fly_ok:
                variants["fly"] = fly
                for s in forced:
                    variants[f"s{s}"] = fly_forced(s)
            if not variants:
                continue
            if cases is None:
                case_bytes = sum(
                    t.nbytes for t in case.values() if isinstance(t, torch.Tensor)
                )
                n_rot = max(
                    1,
                    min(
                        args.max_rotate, math.ceil(args.rotate_mb * 2**20 / case_bytes)
                    ),
                )
                cases = [case] + [B.clone_case(case) for _ in range(n_rot - 1)]
            res = interleaved(variants, cases, args.rounds, args.warmup)
            if "fly" in res:
                r["fly_med_us"], r["fly_min_us"] = (f"{x:.2f}" for x in res["fly"])
            if "gl" in res:
                r["gl_med_us"], r["gl_min_us"] = (f"{x:.2f}" for x in res["gl"])
            if "fly" in res and "gl" in res:
                r["speedup_med"] = f"{res['gl'][0] / res['fly'][0]:.3f}"
            for s in forced:
                r[f"s{s}_med_us"], r[f"s{s}_min_us"] = (
                    f"{x:.2f}" for x in res[f"s{s}"]
                )
    finally:
        K._packed_kv_splits = orig_splits
    return rows


def _cache_entries():
    d = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR", "")
    return (
        sorted(glob.glob(os.path.join(d, "**", "*.pkl"), recursive=True)) if d else []
    )


def run_job(args):
    t_start = T["t_start"] = time.time()
    import bench_ua_qwen38 as B
    import torch

    import aiter.ops.flydsl.unified_attention_kernels as K

    T["import_s"] = time.time() - t_start
    _hook_flydsl_compile()
    entries0 = _cache_entries()

    cfgs = list(CONFIGS) if args.configs == "all" else args.configs.split(",")
    pages = (
        list(PAGES) if args.pages == "all" else [int(p) for p in args.pages.split(",")]
    )
    pts, skipped = select_points(args.smoke, args.scenario_set, args.scenarios)
    for p in skipped:
        print(f"SKIP {p[1]}: max kv {max(p[3])} > {MAX_CTX}", flush=True)
    if args.smoke:
        cfgs = cfgs[:1]
        pages = pages[:1]
    arms = args.arms.split(",") if args.arms else [None]
    rows = {arm: [] for arm in arms}
    outs = {arm: args.out.format(arm=arm) for arm in arms}
    idx = 0
    for cfg in cfgs:
        for page in pages:
            for pt in pts:
                # Alternate the arm order per scenario and per repeat to cancel order effects.
                order = arms if (idx + args.repeat) % 2 == 0 else arms[::-1]
                idx += 1
                try:
                    got = run_point(cfg, page, pt, args, K, B, order)
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    hq, hkv = CONFIGS[cfg]
                    got = {}
                    for arm in arms:
                        row = dict.fromkeys(COLUMNS, "")
                        row.update(config=cfg, Hq=hq, Hkv=hkv, G=hq // hkv, page=page,
                                   family=pt[0], scenario=pt[1], fly_status="error",
                                   decline_reason=f"{type(e).__name__}: {str(e)[:200]}")  # fmt: skip
                        got[arm] = row
                for arm in arms:
                    row = got[arm]
                    rows[arm].append(row)
                    print(
                        f"{cfg} p{page} {pt[1]} [{arm}]: fly={row['fly_status']} "
                        f"fly={row['fly_med_us']} gl={row['gl_med_us']} "
                        f"x={row['speedup_med']} ok={row['fly_correct']} "
                        f"auto={row['auto_pick']} {row['decline_reason']}",
                        flush=True,
                    )
                    with open(outs[arm], "w", newline="") as f:
                        w = csv.DictWriter(f, COLUMNS)
                        w.writeheader()
                        w.writerows(rows[arm])
                torch.cuda.empty_cache()
    T["total_s"] = time.time() - t_start
    T.pop("t_start")
    print("PHASES " + " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                               for k, v in T.items()), flush=True)  # fmt: skip
    if args.expect_cached:
        new = set(_cache_entries()) - set(entries0)
        if T["flydsl_compiles"] or new:
            print(f"CACHE MISS: {T['flydsl_compiles']} FlyDSL compiles, {len(new)} new cache "
                  f"entries; run --precompile first with the same env", flush=True)  # fmt: skip
            sys.exit(3)


def _fake_case(torch, ql, kl, hq, hkv, d, page):
    """Device-free stand-in for bench.make_case: same shapes, dtypes and strides."""
    pages = [(n + page - 1) // page for n in kl]
    n_pages = max(1, sum(pages))
    e = lambda *s, dt: torch.empty(s, dtype=dt, device="cuda")
    fp8, bf, f32, i32 = torch.float8_e4m3fn, torch.bfloat16, torch.float32, torch.int32
    return {
        "q": e(sum(ql), hq, d, dt=fp8),
        # Same strides as bench.make_case; Hkv == 1 changes the head stride the kernel specializes on.
        "kv": e(n_pages, page, hkv, 2 * d, dt=fp8).transpose(1, 2).contiguous(),
        "out": e(sum(ql), hq, d, dt=bf),
        "cu_seqlens_q": e(len(ql) + 1, dt=i32),
        "seqused_k": e(len(kl), dt=i32),
        "block_table": e(len(pages), max(1, max(pages)), dt=i32),
        "q_descale": e(1, dt=f32),
        "k_descale": e(1, dt=f32),
        "v_descale": e(1, dt=f32),
        "d": d,
    }


def precompile(args):
    """Compile every FlyDSL variant run_job would launch (heuristic and each forced
    split) into FLYDSL_RUNTIME_CACHE_DIR, on fake tensors, with no device. The Gluon
    reference is Triton and is not compiled here (it JITs once per leased job)."""
    os.environ.setdefault("AITER_AOT_IMPORT", "1")
    import torch

    import aiter.ops.flydsl.unified_attention_kernels as K
    from aiter.aot.flydsl.dry_run import dry_run
    from aiter.ops.unified_attention import unified_attention

    t_start = time.time()
    _hook_flydsl_compile()
    cfgs = list(CONFIGS) if args.configs == "all" else args.configs.split(",")
    pages = (
        list(PAGES) if args.pages == "all" else [int(p) for p in args.pages.split(",")]
    )
    pts, _ = select_points(args.smoke, args.scenario_set, args.scenarios)
    orig = K._packed_kv_splits
    n = 0
    with dry_run("gfx950", 256, python_ops=True):
        for cfg in cfgs:
            hq, hkv = CONFIGS[cfg]
            for page in pages:
                for family, sc, ql, kl in pts:
                    c = _fake_case(torch, ql, kl, hq, hkv, D, page)
                    kv = c["kv"]
                    k, v = kv[..., :D].transpose(1, 2), kv[..., D:].transpose(1, 2)

                    def call(c=c, k=k, v=v, ql=ql, kl=kl):
                        return unified_attention(
                            c["q"], k, v, c["out"], c["cu_seqlens_q"], max(ql),
                            c["seqused_k"], max(kl), SCALE, True, (-1, -1),
                            c["block_table"], 0, c["q_descale"], c["k_descale"],
                            c["v_descale"], backend="flydsl",
                        )  # fmt: skip

                    try:
                        call()
                    except RuntimeError as e:
                        if "does not support this configuration" not in str(e):
                            raise
                        print(f"declined {cfg} p{page} {sc}", flush=True)
                        continue  # the run skips forced splits for declined points
                    n += 1
                    for s in forced_split_list(family, kl):
                        K._packed_kv_splits = lambda *a, s=s, **kw: s
                        try:
                            call()
                        finally:
                            K._packed_kv_splits = orig
                        n += 1
                    print(f"precompiled {cfg} p{page} {sc}", flush=True)
    print(f"PRECOMPILE launches={n} compiles={T['flydsl_compiles']} "
          f"compile_s={T['flydsl_compile_s']:.1f} wall_s={time.time() - t_start:.1f}",
          flush=True)  # fmt: skip


def dry_run(args):
    cfgs = list(CONFIGS) if args.configs == "all" else args.configs.split(",")
    pages = (
        list(PAGES) if args.pages == "all" else [int(p) for p in args.pages.split(",")]
    )
    pts, skipped = select_points(args.smoke, args.scenario_set, args.scenarios)
    if args.smoke:
        cfgs, pages = cfgs[:1], pages[:1]
    for cfg in cfgs:
        hq, hkv = CONFIGS[cfg]
        for page in pages:
            print(
                f"== {cfg} (Hq={hq} Hkv={hkv} G={hq // hkv}) page={page}: {len(pts)} points"
            )
            for fam, sc, ql, kl in pts:
                orc = " +split-oracle" if fam in FAMILIES_WITH_ORACLE else ""
                print(f"  {fam:9s} {sc}: q={fmt_lens(ql)} kv={fmt_lens(kl)}{orc}")
    for p in skipped:
        print(f"SKIPPED (max kv {max(p[3])} > {MAX_CTX}): {p[1]}")


def f(x):
    return float(x) if x not in ("", None) else None


def merge(outdir):
    rows = []
    for path in sorted(glob.glob(os.path.join(outdir, "*.csv"))):
        if os.path.basename(path) == "all.csv":
            continue
        with open(path) as fh:
            rows += list(csv.DictReader(fh))
    with open(os.path.join(outdir, "all.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, COLUMNS)
        w.writeheader()
        w.writerows(rows)

    def key(r):
        return f"{r['config']} p{r['page']} {r['scenario']}"

    out = [f"# UA head-256 generalization sweep\n\n{len(rows)} points from {outdir}\n"]
    timed = [r for r in rows if f(r["speedup_med"]) is not None]

    out.append("\n## Speedup (Gluon/FlyDSL, median) per config and page\n")
    out.append("| config | page | n | min | median | max |\n|---|---|---|---|---|---|")
    for cfg in CONFIGS:
        for page in (16, 32, 64):  # 32 only appears when run with --pages 32
            xs = [f(r["speedup_med"]) for r in timed
                  if r["config"] == cfg and int(r["page"]) == page]  # fmt: skip
            if xs:
                out.append(f"| {cfg} | {page} | {len(xs)} | {min(xs):.2f} | "
                           f"{statistics.median(xs):.2f} | {max(xs):.2f} |")  # fmt: skip

    low = [r for r in timed if f(r["speedup_med"]) < 1.05]
    out.append(f"\n## Points with Gluon/FlyDSL < 1.05 ({len(low)})\n")
    out.append("| point | speedup | auto | Hkv*qblocks |\n|---|---|---|---|")
    for r in sorted(low, key=lambda r: f(r["speedup_med"])):
        out.append(
            f"| {key(r)} | {f(r['speedup_med']):.3f} | {r['auto_pick']} | {r['hkv_qblocks']} |"
        )

    bad = [r for r in rows if r["fly_correct"] == "False" or r["gl_correct"] == "False"
           or any(r[f"s{s}_ok"] == "False" for s in FORCED_SPLITS)]  # fmt: skip
    out.append(f"\n## Correctness failures ({len(bad)})\n")
    for r in bad:
        forced_bad = [s for s in FORCED_SPLITS if r[f"s{s}_ok"] == "False"]
        out.append(f"- {key(r)}: fly_correct={r['fly_correct']} (err {r['fly_err']}), "
                   f"gluon_correct={r['gl_correct']} (err {r['gl_err']}), forced-split bad={forced_bad}")  # fmt: skip

    errs = [
        r
        for r in rows
        if r["fly_status"] == "error" or r["gl_status"].startswith("error")
    ]
    out.append(f"\n## Errors ({len(errs)})\n")
    for r in errs:
        out.append(
            f"- {key(r)}: fly={r['fly_status']} {r['decline_reason']}; gluon={r['gl_status']}"
        )

    declined = [r for r in rows if r["fly_status"] == "declined"]
    out.append(f"\n## FlyDSL declines ({len(declined)})\n")
    for r in declined:
        out.append(f"- {key(r)}: {r['decline_reason']} (gluon {r['gl_med_us']} us)")

    # Split oracle: heuristic pick vs best forced split.
    out.append("\n## Split-KV oracle (extend points)\n")
    regs = []
    for r in rows:
        if r["family"] not in FAMILIES_WITH_ORACLE or f(r["fly_med_us"]) is None:
            continue
        cand = {
            s: f(r[f"s{s}_med_us"])
            for s in FORCED_SPLITS
            if f(r[f"s{s}_med_us"]) is not None
        }
        if not cand:
            continue
        best_s = min(cand, key=cand.get)
        heur_us = f(r["fly_med_us"])
        regs.append((100 * (heur_us / cand[best_s] - 1), r, best_s, cand[best_s]))
    if regs:
        vals = sorted(x[0] for x in regs)
        q = lambda p: vals[min(len(vals) - 1, int(p * len(vals)))]
        out.append(f"{len(vals)} points. Regret % = heuristic median / best forced median - 1 "
                   f"(timing noise is included, a negative value is noise). "
                   f"p50 {q(.5):.1f}, p90 {q(.9):.1f}, max {vals[-1]:.1f}.\n")  # fmt: skip
        hi = [x for x in regs if x[0] > 5]
        out.append(f"Points with regret > 5% ({len(hi)}):\n")
        out.append(
            "| point | heur splits | heur us | best s | best us | regret % |\n|---|---|---|---|---|---|"
        )
        for reg, r, bs, bus in sorted(hi, key=lambda x: -x[0]):
            out.append(
                f"| {key(r)} | {r['heur_splits']} | {r['fly_med_us']} | {bs} | {bus:.2f} | {reg:.1f} |"
            )

    # Router audit.
    out.append("\n## Router audit\n")
    wrong_gl = [
        r for r in timed if r["auto_pick"] == "gluon" and f(r["speedup_med"]) > 1.0
    ]
    wrong_fl = [
        r for r in timed if r["auto_pick"] == "flydsl" and f(r["speedup_med"]) < 1.0
    ]
    for title, lst in (("auto picks Gluon but FlyDSL is faster", wrong_gl),
                       ("auto picks FlyDSL but Gluon is faster", wrong_fl)):  # fmt: skip
        out.append(f"\n{title} ({len(lst)}):\n")
        out.append(
            "| point | Hkv*qblocks | WG threshold (2*CU) | speedup |\n|---|---|---|---|"
        )
        for r in sorted(lst, key=lambda r: int(r["hkv_qblocks"])):
            out.append(
                f"| {key(r)} | {r['hkv_qblocks']} | {r['wgs_slots']} | {f(r['speedup_med']):.3f} |"
            )
    out.append("\n### All timed points by Hkv*qblocks (for crossover fitting)\n")
    out.append("| Hkv*qblocks | speedup | auto | point |\n|---|---|---|---|")
    for r in sorted(timed, key=lambda r: int(r["hkv_qblocks"])):
        out.append(
            f"| {r['hkv_qblocks']} | {f(r['speedup_med']):.3f} | {r['auto_pick']} | {key(r)} |"
        )

    path = os.path.join(outdir, "summary.md")
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"wrote {path} and {os.path.join(outdir, 'all.csv')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--configs", default="all", help=f"comma list of {list(CONFIGS)} or 'all'"
    )
    ap.add_argument(
        "--pages", default="all", help="comma list of 16,32,64 or 'all' (= 16,64)"
    )
    ap.add_argument(
        "--scenario-set",
        choices=("main", "heldout", "gaps", "all"),
        default="main",
        help="main: the 28 shapes the split rule was fitted on; heldout: shapes it was not; gaps: large batches, off-grid, near-cap, short-q, decode-heavy",
    )
    ap.add_argument(
        "--scenarios",
        default="all",
        help="comma list of scenario names (within --scenario-set) or 'all'",
    )
    ap.add_argument("--out", default="sweep_ua_qwen38_generalization.csv",
                    help="with --arms, a template containing {arm}")  # fmt: skip
    ap.add_argument(
        "--arms", default="",
        help="comma list of split policies (host,tile) timed on the same inputs and reference in one job; "
             "empty = the ambient AITER_UA_SPLIT_POLICY, single arm",
    )  # fmt: skip
    ap.add_argument(
        "--repeat", type=int, default=1, help="repeat index; flips the arm order parity"
    )
    ap.add_argument(
        "--merge", metavar="OUTDIR", help="merge OUTDIR/*.csv and write summary.md"
    )
    ap.add_argument("--dry-run", action="store_true", help="list points, no GPU")
    ap.add_argument(
        "--precompile", action="store_true",
        help="compile all FlyDSL variants into FLYDSL_RUNTIME_CACHE_DIR, no device; run under offlease --compile-only",
    )  # fmt: skip
    ap.add_argument(
        "--expect-cached", action="store_true",
        help="exit 3 if the run compiled any FlyDSL variant or added cache entries",
    )  # fmt: skip
    ap.add_argument(
        "--smoke", action="store_true", help="2 points, first config/page only"
    )
    ap.add_argument("--check", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--rounds", type=int, default=10, help="interleaved timing rounds per backend"
    )
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--rotate-mb", type=int, default=512)
    ap.add_argument("--max-rotate", type=int, default=3)
    args = ap.parse_args()
    for c in [] if args.configs == "all" else args.configs.split(","):
        if c not in CONFIGS:
            ap.error(f"unknown config {c}")
    if args.merge:
        merge(args.merge)
    elif args.dry_run:
        dry_run(args)
    elif args.precompile:
        precompile(args)
    else:
        run_job(args)


if __name__ == "__main__":
    main()
