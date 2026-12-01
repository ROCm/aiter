#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Prefill MoE: gemm1 A by TDM gather (AITER_MOE_GATHER_A) vs the default path,
Qwen3.6-35B-A3B MXFP4 (E256 top-8, D2048, I512) on gfx1250, one GPU.

What the gather replaces is the span from the prefill top-k / route / MXFP4
quant launch to the end of MoE gemm1 (gate_up + SiLU + fp4 requant):

- default: the route/quant writes every route's payload copy (top-k copies a
  token) with row-major e8m0 scales; gemm1 reads its A tiles from those rows;
- gather: the route/quant writes each token's payload once plus a grouped-row
  -> token map; gemm1 TDM-gathers its A rows by index.

Both run through aiter's ``fused_moe`` exactly as ATOM's prefill calls it
(top-k deferred to aiter, the gather-reduce deferred to the next norm, the
padded bucket's rows with ``num_local_tokens``). The span is timed by
replaying what those calls launched -- the route/quant with its arguments,
then gemm1 on that launch's outputs -- so it includes the gap between the two
launches. Both the span and the whole MoE (route/quant + gemm1 + gemm2) are
CUDA-graph replays over ``--layers`` distinct layers' weights (each call reads
its experts from HBM, as 40 layers do).

Variants (per token count):
  default            AITER_MOE_GATHER_A=0, the tuned CSV tile
  gather_csv         AITER_MOE_GATHER_A=1 on the CSV tile (gathers where the
                     tile allows: 4+ waves, or 2 with a scale prologue)
  gather:<tile>      AITER_MOE_GATHER_A=1, AITER_MOE_GATHER_CFG=0:<tile>
  tile:<tile>        the same gemm1 tile without the gather
                     (AITER_MOE_GEMM1_CFG_ANY=1): which part of a win is the tile
<tile> = tile_m,tile_n,tile_k,m_warp,n_warp,num_buffers[,scale_prologue].

Outputs are checked against the default path (rows below the real count).
The summary keeps a bucket's gather when it wins the span by >= 3% (balanced
routing), the whole MoE is not slower, the outputs match and the skewed span
is not slower, and prints the AITER_MOE_GATHER_CFG that results.

  python bench_moe_gather_prefill.py --out g.jsonl                 # full sweep
  python bench_moe_gather_prefill.py --m 1024,2048 --out g.jsonl
  python bench_moe_gather_prefill.py --summarize g.jsonl

Measured 2026-11-19 (one MI455X GPU, defaults; all outputs exact), span us per
layer, default -> kept, and the 40-layer step:
  tokens   default   kept    gain  step ms        choice
     512     28.62  28.62    0.0%  1.145          off (64-row tiles pad gemm2)
    1024     31.42  31.42    0.0%  1.257          off
    1536     36.37  36.37    0.0%  1.455          off (CSV gather +2.3%, skew -1.9%)
    2048     38.69  36.87    4.7%  1.548 -> 1.475 128,256,256,2,4,3
    3072     43.12  39.40    8.6%  1.725 -> 1.576 128,256,256,2,4,3 (CSV gather -1.8%)
    4096     51.99  50.36    3.1%  2.080 -> 2.014 128,256,256,2,4,3 (CSV gather -12.4%)
    6144     72.09  66.23    8.1%  2.884 -> 2.649 128,256,256,2,4,3
    8192     79.54  74.10    6.8%  3.181 -> 2.964 128,256,256,2,4,3 (the CSV tile)
  -> AITER_MOE_GATHER_A=1 AITER_MOE_GATHER_CFG='257:off;1537:128,256,256,2,4,3'
128,256,256,2,4,3 also wins every skewed bucket from 1536 (+4-9%). At 1024,
64,256,256,1,4,3 wins the whole MoE by 4.2% but not the span (+0.4%); 3.0% of
it is the tile alone (the CSV gemm1 tile, not the gather). Not yet run:
the 1x8 and 2-wave + scale prologue gather tiles (the 512 / 1024 candidates
with 7 values, the 32,256,*,1,8,* tiles) -- first runs go on an idle machine.
"""
import argparse
import csv
import json
import os
import sys
import time

# The serving prefill's flags (debug1029/k4/all6_1119.sh, serve_ep.sh), set
# before aiter reads them; the gather flags are the variants'.
os.environ.setdefault("AITER_TOPK_ROUTE_QUANT_PREFILL_ROW_MAJOR_SCALE", "1")
os.environ.setdefault("AITER_TOPK_ROUTE_QUANT_DECODE_MAX_ROWS", "256")
os.environ.setdefault("AITER_FLYDSL_FAST_LAUNCH", "1")
_VARIANT_ENV = (
    "AITER_MOE_GATHER_A",
    "AITER_MOE_GATHER_CFG",
    "AITER_MOE_GATHER_CFG_MIN_TOKENS",
    "AITER_MOE_GEMM1_CFG_ANY",
    "AITER_TDM_GATHER_SCALE_PROLOGUE",
)

E, H, I, TOPK = 256, 2048, 512, 8
LAYERS_PER_STEP = 40
# ATOM's prefill token-graph buckets (serve_ep.sh ATOM_TOKEN_GRAPH_SIZES): a
# prefill step runs at the smallest bucket that holds its tokens.
BUCKETS = (256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384)
HBM_TBS = 17.0  # the trace analysis' peak (debug1029/ab/prefill_*.txt)

# The tile AITER_MOE_GATHER_CFG runs today (from 4096 rows).
CUR_CFG = "128,256,256,2,4,3"
# Gather tiles per bucket, beside the CSV tile. tile_k >= 256 (128 B / 256 B
# MXFP4 rows), ~100-200 KiB in flight a CTA. tile_m must be the experts' row
# alignment (max of gemm1's tile_m and the CSV's tile_m2): a shorter gemm1
# tile can start in an expert's padding, whose row_to_token entries are never
# written, and gather from arbitrary token rows -- the 2026-11-19 GPU page
# fault (64x256 under a 128-row alignment at 2048 rows). A taller one raises
# the alignment, which pads gemm2 too. 2-wave tiles need the scale prologue
# (,3). The tile shapes the 11-19 gather commit ran come first in each bucket,
# the owner plans it did not run (1x8 / 2-wave + scale prologue) last.
CANDIDATES = {
    512: (
        "64,256,256,1,4,3",
        "32,256,256,1,8,3",
        "32,256,512,1,8,2",
        "32,256,256,1,2,3,3",
        "32,256,512,1,2,2,3",
    ),
    1024: (
        "64,256,256,1,4,3",
        "64,256,512,1,4,2",
        "64,256,256,2,4,3",
        "64,512,256,2,4,2",
        CUR_CFG,
    ),
    1536: (
        CUR_CFG,
        "128,256,512,2,4,2",
        "128,512,256,2,4,2",
        "128,256,256,2,2,3",
    ),
    2048: (
        CUR_CFG,
        "128,256,512,2,4,2",
        "128,512,256,2,4,2",
        "128,256,256,2,2,3",
    ),
    3072: (CUR_CFG, "128,256,512,2,4,2", "128,512,256,2,4,2"),
    4096: (CUR_CFG, "128,256,512,2,4,2", "128,512,256,2,4,2"),
    6144: (CUR_CFG, "128,256,512,2,4,2", "128,512,256,2,4,2"),
    8192: (CUR_CFG, "128,256,512,2,4,2", "128,512,256,2,4,2"),
}
KEEP_GAIN = 0.03  # the gather must win the span by >= 3%

TILE_KEYS = ("tile_m", "tile_n", "tile_k", "m_warp", "n_warp", "num_buffers")


def log(msg):
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)


# --------------------------------------------------------------------------
# summary (no GPU, no torch)
# --------------------------------------------------------------------------


def _bucket_bound(m):
    """The token bound an AITER_MOE_GATHER_CFG entry for bucket ``m`` starts at:
    one past the next smaller bucket, so an eager step between buckets takes
    the bucket above it (a graph step pads to that bucket anyway)."""
    below = [b for b in BUCKETS if b < m]
    return below[-1] + 1 if below else 0


def _today(m):
    """The variant the 11-19 chain runs at ``m`` rows (AITER_MOE_GATHER_A=1,
    AITER_MOE_GATHER_CFG=128,256,256,2,4,3 from 4096)."""
    return f"gather:{CUR_CFG}" if m >= 4096 else "gather_csv"


def _tile_spec(r):
    spec = ",".join(str(r["gemm1"][x]) for x in TILE_KEYS)
    if r.get("scale_prologue"):
        spec += f",{r['scale_prologue']}"
    return spec


def summarize(path, keep_gain=KEEP_GAIN):
    recs = [json.loads(line) for line in open(path) if line.strip()]
    by = {}
    for r in recs:
        # a rerun of a variant replaces the earlier record
        rs = by.setdefault((r["m"], r["routing"], r.get("fill", 1.0)), {})
        rs[r["variant"]] = r
    choice = {}
    for (m, routing, fill), rs in sorted(by.items()):
        base = rs.get("default")
        base = base if base and "span_us" in base else None
        print(
            f"\n== tokens {m} (real {int(round(m * fill))}), {routing} routing"
            + (f", load max/mean {base['load_max_mean']:.2f}, idle experts {base['experts_idle']}" if base else "")
        )
        print(
            f"{'variant':<28} {'gath':>4} {'gemm1 tile (sp)':<24} {'span us':>8} {'d span':>7} "
            f"{'MoE us':>8} {'d MoE':>7} {'rq / g1 / g2 us':>18}  output"
        )
        for name, r in rs.items():
            if "error" in r:
                print(f"{name:<28} ERROR {r['error'][:100]}")
                continue
            ds = (1 - r["span_us"] / base["span_us"]) * 100 if base else float("nan")
            dm = (1 - r["moe_us"] / base["moe_us"]) * 100 if base else float("nan")
            k = r.get("kernels") or {}
            kk = " / ".join(f"{k.get(c, float('nan')):.1f}" for c in ("route_quant", "gemm1", "gemm2"))
            mt = r.get("match", {})
            ms = "exact" if mt.get("exact") else f"rel {mt.get('rel_l2', float('nan')):.1e}"
            print(
                f"{name:<28} {'y' if r['gathered'] else 'n':>4} {_tile_spec(r):<24} {r['span_us']:8.2f} "
                f"{ds:+6.1f}% {r['moe_us']:8.2f} {dm:+6.1f}% {kk:>18}  {ms}"
            )
        if routing != "balanced" or fill != 1.0 or base is None:
            continue
        # The keep rule: a variant that gathers and wins the span by
        # >= keep_gain, does not lose the whole MoE (a taller gemm1 tile pads
        # gemm2 too), matches the default outputs, and does not lose the
        # skewed case where it was measured.
        skew = {n: r for n, r in by.get((m, "skew", fill), {}).items() if "span_us" in r}
        best = None
        for name, r in rs.items():
            if "span_us" not in r or not r["gathered"] or not name.startswith("gather"):
                continue
            ok = (
                1 - r["span_us"] / base["span_us"] >= keep_gain
                and r["moe_us"] <= base["moe_us"]
                and r.get("match", {}).get("ok", False)
            )
            sk = skew.get(name) or skew.get(f"gather:{_tile_spec(r)}")
            if ok and sk is not None and "default" in skew:
                ok = sk["span_us"] <= skew["default"]["span_us"]
            if ok and (best is None or r["span_us"] < best["span_us"]):
                best = r
        choice[m] = (base, rs.get(_today(m)), best)
    if not choice:
        return
    print(
        f"\n== keep rule: the gather wins the span by >= {keep_gain * 100:.0f}% (balanced routing, full buckets), "
        "the whole MoE is not slower, the outputs match, the skewed span is not slower"
    )
    print("   per layer us (span = route/quant + gemm1); per prefill step ms = 40 MoE layers")
    print(
        f"{'tokens':>6} | {'default':>8} {'today':>8} {'kept':>8} {'gain':>6} | "
        f"{'MoE def':>8} {'MoE kept':>8} | {'step def':>8} {'step kept':>9} | choice"
    )
    entries = []
    for m in sorted(choice):
        base, today, best = choice[m]
        kept = best or base
        td = f"{today['span_us']:8.2f}" if today and "span_us" in today else f"{'-':>8}"
        gain = (1 - kept["span_us"] / base["span_us"]) * 100
        print(
            f"{m:6d} | {base['span_us']:8.2f} {td} {kept['span_us']:8.2f} {gain:5.1f}% | "
            f"{base['moe_us']:8.2f} {kept['moe_us']:8.2f} | "
            f"{base['span_us'] * LAYERS_PER_STEP / 1e3:8.3f} {kept['span_us'] * LAYERS_PER_STEP / 1e3:9.3f} | "
            + (best["variant"] if best else "no gather")
        )
        spec = _tile_spec(best) if best else "off"
        if not entries or entries[-1][1] != spec:
            entries.append((_bucket_bound(m), spec))
    print("\nAITER_MOE_GATHER_A=1 AITER_MOE_GATHER_CFG='" + ";".join(f"{b}:{s}" for b, s in entries) + "'")
    print("(the last entry holds for every larger step; 'off' keeps the CSV tile without the gather)")


# --------------------------------------------------------------------------
# bench (GPU)
# --------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # The mid-concurrency steps' buckets first (c256: 48% of steps at 1025-4096 tokens).
    ap.add_argument("--m", default="2048,1536,3072,1024,4096,512,6144,8192",
                    help="padded token counts (ATOM prefill buckets)")
    ap.add_argument("--fill", type=float, default=1.0,
                    help="real tokens / padded tokens (num_local_tokens); the rest route nowhere")
    ap.add_argument("--routing", default="balanced,skew")
    ap.add_argument("--skew", type=float, default=0.3,
                    help="skewed routing: per-expert logit bias ~ N(0, skew^2) (0.3: hottest expert ~4.5x the mean)")
    ap.add_argument("--layers", type=int, default=6, help="distinct layers' weights (~384 MiB each)")
    ap.add_argument("--reps", type=int, default=4, help="passes over the layers per graph")
    ap.add_argument("--replays", type=int, default=7)
    ap.add_argument("--cands", default="", help="override candidates: 'M=tile|tile;M=tile' (tile with commas)")
    ap.add_argument("--only", default="", help="';'-separated variant names to run (default all)")
    ap.add_argument("--no-profile", action="store_true", help="skip the per-kernel breakdown")
    ap.add_argument("--no-control", action="store_true", help="skip the tile:<best> control")
    ap.add_argument("--out", default="")
    ap.add_argument("--summarize", default="")
    a = ap.parse_args()
    if a.summarize:
        summarize(a.summarize)
        return
    if not a.out:
        ap.error("--out is required")
    for k in _VARIANT_ENV:
        os.environ.pop(k, None)

    import torch
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl import grouped_gemm_mxfp4 as ggm
    from aiter.ops.flydsl import grouped_moe_gfx1250 as gm
    from aiter.ops.flydsl.moe_common import GateMode
    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

    dev = "cuda"
    torch.manual_seed(0)
    gen = torch.Generator(device=dev).manual_seed(0)
    cands = {m: list(v) for m, v in CANDIDATES.items()}
    if a.cands:
        for part in a.cands.split(";"):
            m, _, tiles = part.partition("=")
            cands[int(m)] = [t for t in tiles.split("|") if t]
    only = set(x for x in a.only.split(";") if x)

    tuned_csv = os.path.join(
        os.path.dirname(gm.__file__), "../../configs/model_configs/qwen3_5_35b_a3b_tuned_grouped_fmoe.csv"
    )

    def tuned_row(m):
        pm = gm._get_padded_m(m)
        for r in csv.DictReader(open(tuned_csv)):
            if (r["inter_dim"] == str(I) and r["expert"] == str(E) and r["model_dim"] == str(H)
                    and r["token"] == str(pm) and "float4" in r["q_dtype_a"]):
                return r
        return None

    # ---------------- weights / inputs (ATOM's Mxfp4MoEMethod layout) -------
    def make_layer():
        w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev, generator=gen)
        w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev, generator=gen)
        # e8m0 scales near 1.0 (124..130) keep the outputs finite
        s13 = torch.randint(124, 131, (E * 2 * I, H // 32), dtype=torch.uint8, device=dev, generator=gen)
        s2 = torch.randint(124, 131, (E * H, I // 32), dtype=torch.uint8, device=dev, generator=gen)
        w13 = moe_shuffle_weight(w13.view(dtypes.fp4x2), experts_cnt=E, is_guinterleave=True, gate_up=True)
        w2 = moe_shuffle_weight(w2.view(dtypes.fp4x2), experts_cnt=E, is_guinterleave=True, gate_up=False)
        s13 = moe_shuffle_scale(s13.view(dtypes.fp8_e8m0), E, is_guinterleave=True, gate_up=True)
        s2 = moe_shuffle_scale(s2.view(dtypes.fp8_e8m0), E, is_guinterleave=True, gate_up=False)
        for w in (w13, w2):
            w.is_shuffled = True
        return w13, w2, s13, s2

    expert_bias = torch.randn((E,), dtype=torch.float32, device=dev, generator=gen)

    def make_inputs(m, routing):
        """One (x, logits, nvt, real) per layer: random logits (balanced), or
        plus a fixed per-expert bias (skewed)."""
        real = max(1, min(m, int(round(m * a.fill))))
        sets = []
        for _ in range(a.layers):
            x = torch.randn((m, H), dtype=torch.bfloat16, device=dev, generator=gen) / 10
            logits = torch.randn((m, E), dtype=torch.float32, device=dev, generator=gen)
            if routing == "skew":
                logits += a.skew * expert_bias
            nvt = torch.full((1,), real, dtype=torch.int32, device=dev)
            sets.append((x, logits.to(torch.bfloat16), nvt, real))
        return sets

    def load_stats(sets):
        x, logits, nvt, real = sets[0]
        ids = torch.topk(logits[:real].float(), TOPK, dim=-1).indices
        cnt = torch.bincount(ids.reshape(-1), minlength=E).float()
        return {
            "load_max_mean": float(cnt.max() / cnt.mean()),
            "load_p90_mean": float(torch.quantile(cnt, 0.9) / cnt.mean()),
            "experts_idle": int((cnt == 0).sum()),
        }

    # ---------------- what fused_moe launched -------------------------------
    rec = {"on": False, "rq": None, "gemms": []}
    orig_rq = gm.fused_topk_route_quant_prefill
    orig_g = ggm.flydsl_grouped_gemm_a8w4_masked

    def rq_wrap(*args, **kw):
        out = orig_rq(*args, **kw)
        if rec["on"]:
            rec["rq"] = (args, kw, out)
        return out

    def g_wrap(*args, **kw):
        if rec["on"]:
            rec["gemms"].append((args, kw))
        return orig_g(*args, **kw)

    gm.fused_topk_route_quant_prefill = rq_wrap
    # _grouped_a8w4_tdm_moe imports the GEMM launcher at call time.
    ggm.flydsl_grouped_gemm_a8w4_masked = g_wrap

    def call(layer, inp, defer_reduce=True):
        """ATOM's prefill MoE call (ATOM_MOE_FUSED_TOPK_ROUTE_QUANT +
        ATOM_MOE_GATHER_TAIL_NORM)."""
        w13, w2, s13, s2 = layer
        x, logits, nvt, _ = inp
        tw = torch.empty((x.shape[0], TOPK), dtype=torch.float32, device=dev)
        ti = torch.empty((x.shape[0], TOPK), dtype=torch.int32, device=dev)
        gm.defer_topk_softmax(tw, ti, logits, True, nvt)
        kw = dict(activation=ActivationType.Silu, quant_type=QuantType.per_1x32, w1_scale=s13, w2_scale=s2,
                  gate_mode=GateMode.INTERLEAVE.value, swiglu_limit=0.0, num_local_tokens=nvt)
        if defer_reduce:
            with gm.defer_gather_reduce():
                return fused_moe(x, w13, w2, tw, ti, **kw)
        return fused_moe(x, w13, w2, tw, ti, **kw)

    def record(layer, inp):
        """One eager call; returns (span replay, launch info)."""
        rec.update(on=True, rq=None, gemms=[])
        try:
            call(layer, inp)
        finally:
            rec["on"] = False
        if rec["rq"] is None:
            raise RuntimeError("the prefill route/quant did not run (not a prefill-size call?)")
        rq_args, rq_kw, rq_out = rec["rq"]
        g1 = [g for g in rec["gemms"] if g[1].get("K") == H]
        g2 = [g for g in rec["gemms"] if g[1].get("K") == I]
        if len(g1) != 1 or len(g2) != 1:
            raise RuntimeError(f"expected one gemm1 and one gemm2, got {len(rec['gemms'])} GEMMs")
        g1_args, g1_kw = g1[0]
        gathered = bool(rq_kw.get("gather_payload")) and g1_kw.get("a_row_map") is not None
        # gemm1 reads the route/quant's payload, scales and psum (and row map).
        assert g1_args[1] is rq_out[5] and g1_args[3] is rq_out[6] and g1_args[5] is rq_out[4]
        assert (g1_kw.get("a_row_map") is rq_out[7]) if gathered else g1_kw.get("a_row_map") is None

        def span():
            o = orig_rq(*rq_args, **rq_kw)
            kw = dict(g1_kw)
            kw["a_row_map"] = o[7] if gathered else None
            orig_g(g1_args[0], o[5], g1_args[2], o[6], g1_args[4], o[4], **kw)

        info = {
            "gathered": gathered,
            "contiguous_m": int(g1_kw["contiguous_m"]),
            "align_m": int(rq_kw["align_m"]),
            "gemm1": {k: int(g1_kw[k]) for k in TILE_KEYS},
            "gemm2": {k: int(g2[0][1][k]) for k in TILE_KEYS},
            "scale_prologue": (g1_kw.get("gather_scale_prologue") if gathered else None),
        }
        if gathered and info["scale_prologue"] is None:
            info["scale_prologue"] = ggm._gather_scale_prologue()
        return span, info

    def time_graph(fns):
        """Median / min us per fn over graph replays of a.reps passes."""
        for f in fns:  # warm (compiles) on the capture stream's device
            f()
        torch.cuda.synchronize()
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for f in fns:
                f()
        torch.cuda.current_stream().wait_stream(st)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(a.reps):
                for f in fns:
                    f()
        g.replay()
        torch.cuda.synchronize()
        n = a.reps * len(fns)
        ts = []
        for _ in range(a.replays):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            g.replay()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e) * 1e3 / n)
        ts.sort()
        return ts[len(ts) // 2], ts[0], g, n

    def classify(name):
        if "moe_topk_route_quant_prefill" in name:
            return "route_quant"
        if "a8w4_tdm" in name and f"_K{H}" in name:
            return "gemm1"
        if "a8w4_tdm" in name and f"_K{I}" in name:
            return "gemm2"
        return "other"

    def breakdown(g, n):
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            g.replay()
            torch.cuda.synchronize()
        out = {}
        for it in prof.key_averages():
            t = getattr(it, "device_time_total", None)
            if t is None:
                t = getattr(it, "cuda_time_total", 0.0)
            if not t:
                continue
            c = classify(it.key)
            out[c] = out.get(c, 0.0) + t / n
        return out or None

    def apply(env):
        for k in _VARIANT_ENV:
            os.environ.pop(k, None)
        os.environ.update(env)
        gm.moe_gather_a.cache_clear()
        gm._parse_moe_gather_cfg.cache_clear()

    def gather_env(tile):
        return {"AITER_MOE_GATHER_A": "1", "AITER_MOE_GATHER_CFG": f"0:{tile}"}

    def variants_for(m, routing, best_tile):
        """[(name, env)]: the default path first (the reference)."""
        vs = [("default", {"AITER_MOE_GATHER_A": "0"}), ("gather_csv", {"AITER_MOE_GATHER_A": "1"})]
        tiles = list(cands.get(m, []))
        row = tuned_row(m)
        if row is not None and int(row["m_warp"]) * int(row["n_warp"]) < 4:
            # A 2-wave CSV tile gathers only with the scale prologue.
            tiles.append(",".join(row[k] for k in TILE_KEYS) + ",3")
        if routing != "balanced":
            # The skewed case re-checks today's tile and the balanced winner.
            tiles = [t for t in tiles if t == CUR_CFG] + ([best_tile] if best_tile else [])
        seen = set()
        tm2 = int(row["tile_m2"] or row["tile_m"]) if row is not None else None
        for t in tiles:
            if tm2 is not None and int(t.split(",")[0]) < tm2:
                # Refused here too, whatever the tree's dispatch does: the
                # gather under a taller alignment faults (see CANDIDATES).
                log(f"  skip gather:{t}: tile_m under the CSV tile_m2 {tm2}")
                continue
            if t not in seen:
                seen.add(t)
                vs.append((f"gather:{t}", gather_env(t)))
        if only:
            vs = [v for v in vs if v[0] in only or v[0] == "default"]
        return vs

    def run_variant(m, routing, sets, stats, name, env, results):
        apply(env)
        real = sets[0][3]
        r = {"m": m, "real": real, "fill": a.fill, "routing": routing, "variant": name, "env": env, **stats}
        spans = None
        try:
            spans, infos = [], []
            for li in range(a.layers):
                sp, info = record(layers[li], sets[li])
                spans.append(sp)
                infos.append(info)
            r.update(infos[0])
            # outputs (the reduce included), rows below the real count
            o = call(layers[0], sets[0], defer_reduce=False)[:real].float()
            torch.cuda.synchronize()
            ref = results.get("default", {}).get("_out")
            if name == "default":
                r["_out"] = o.clone()
                ref = r["_out"]
            diff = (o - ref).double()
            rel = float(diff.norm() / ref.double().norm().clamp_min(1e-30))
            finite = bool(torch.isfinite(o).all())
            r["match"] = {"exact": bool(torch.equal(o, ref)), "max_abs": float(diff.abs().max()),
                          "rel_l2": rel, "finite": finite, "ok": finite and rel < 1e-2}
            moe_us, moe_min, g, n = time_graph(
                [lambda li=li: call(layers[li], sets[li]) for li in range(a.layers)])
            r.update(moe_us=moe_us, moe_min_us=moe_min)
            if not a.no_profile:
                try:
                    r["kernels"] = breakdown(g, n)
                except Exception as exc:  # noqa: BLE001
                    r["kernels_error"] = str(exc)[:160]
            del g
            span_us, span_min, g, n = time_graph(spans)
            r.update(span_us=span_us, span_min_us=span_min)
            del g
            # gemm1's HBM floor: every touched expert's w13 + scales once
            r["gemm1_floor_us"] = (E - stats["experts_idle"]) * (2 * I * H // 2 + 2 * I * H // 32) / (HBM_TBS * 1e6)
        except Exception as exc:  # noqa: BLE001 - an invalid tile raises before it launches
            torch.cuda.synchronize()
            r["error"] = f"{type(exc).__name__}: {exc}"[:400]
        finally:
            spans = None
            torch.cuda.empty_cache()
        results[name] = r
        out.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}) + "\n")
        out.flush()
        if "error" in r:
            log(f"  {name:<28} ERROR {r['error'][:160]}")
            return r
        base = results.get("default")
        ds = (1 - r["span_us"] / base["span_us"]) * 100 if base and "span_us" in base else float("nan")
        dm = (1 - r["moe_us"] / base["moe_us"]) * 100 if base and "moe_us" in base else float("nan")
        k = r.get("kernels") or {}
        log(f"  {name:<28} gathered={int(r['gathered'])} g1 {','.join(str(r['gemm1'][x]) for x in TILE_KEYS)} "
            f"span {r['span_us']:.2f} us ({ds:+.1f}%) MoE {r['moe_us']:.2f} us ({dm:+.1f}%) "
            f"rq {k.get('route_quant', float('nan')):.1f} g1 {k.get('gemm1', float('nan')):.1f} "
            f"g2 {k.get('gemm2', float('nan')):.1f}  exact {r['match']['exact']} rel {r['match']['rel_l2']:.1e}")
        return r

    log(f"device {torch.cuda.get_device_name()}, {a.layers} layers, reps {a.reps}, replays {a.replays}, "
        f"fill {a.fill}, routing {a.routing}")
    layers = [make_layer() for _ in range(a.layers)]
    torch.cuda.synchronize()
    out = open(a.out, "a")
    ms = [int(x) for x in a.m.split(",") if x]
    routings = [r for r in a.routing.split(",") if r]
    best_tile = {}
    for routing in routings:
        for m in ms:
            sets = make_inputs(m, routing)
            stats = load_stats(sets)
            log(f"tokens {m} (real {sets[0][3]}) {routing}: load {stats}")
            results = {}
            for name, env in variants_for(m, routing, best_tile.get(m)):
                run_variant(m, routing, sets, stats, name, env, results)
                if name == "default" and "error" in results[name]:
                    break  # no reference
            if routing == "balanced":
                won = [x for x in results.values() if "span_us" in x and x["gathered"]]
                if won:
                    best = min(won, key=lambda x: x["span_us"])
                    t = ",".join(str(best["gemm1"][x]) for x in TILE_KEYS)
                    if best.get("scale_prologue"):
                        t += f",{best['scale_prologue']}"
                    best_tile[m] = t
                    if not a.no_control:
                        # the control: the best gather tile without the gather
                        t6 = ",".join(str(best["gemm1"][x]) for x in TILE_KEYS)
                        run_variant(m, routing, sets, stats, f"tile:{t6}",
                                    {"AITER_MOE_GATHER_A": "0", "AITER_MOE_GEMM1_CFG_ANY": "1",
                                     "AITER_MOE_GATHER_CFG": f"0:{t6}"}, results)
            results = None
            del sets
            torch.cuda.empty_cache()
    out.close()
    log("done")
    summarize(a.out)


if __name__ == "__main__":
    sys.exit(main())
