"""Benchmark, ISA inspector, and ATT target for gfx1250 MXFP4 MQA logits."""

import argparse
import glob
import json
import os
import re
import statistics
import sys

import torch

from aiter.ops.triton.attention.mqa_logits_mxfp4 import (
    mxfp4_mqa_logits,
    mxfp4_paged_mqa_logits,
)

FP4_PEAK_FLOPS = 19.7e15  # 19,700 TFLOPS
HBM_PEAK_BPS = 17.0e12  # 17 TB/s
LAUNCH_FLOOR_US = 2.0

PREFILL_CASES = [
    ("pf_128_4k", 128, 4096, "causal"),
    ("pf_512_4k", 512, 4096, "causal"),
    ("pf_512_16k", 512, 16384, "causal"),
    ("pf_1024_32k", 1024, 32768, "causal"),
    ("pf_1149_93k_c48sub", 1149, 93500, "subchunk_mid"),
    ("pf_2048_16k", 2048, 16384, "causal"),
    ("pf_2048_64k", 2048, 65536, "causal"),
    ("pf_3390_16k_c16sub", 3390, 16384, "causal"),
    ("pf_3903_128k_c1", 3903, 128000, "causal"),
    ("pf_4096_32k", 4096, 32768, "causal"),
    ("pf_6781_16k_c16", 6781, 16384, "causal"),
    ("pf_6892_93k_c48", 6892, 93500, "causal"),
    ("pf_8192_32k", 8192, 32768, "causal"),
    ("pf_2048_248k", 2048, 248000, "causal"),
    ("pf_4096_64k_pack4", 4096, 65536, "packed4"),
    ("pf_2048_32k_ragged", 2048, 32768, "ragged"),
]

DECODE_CASES = [
    ("dc_1x1_8k", 1, 1, 8192),
    ("dc_1x1_64k", 1, 1, 65536),
    ("dc_1x1_317k", 1, 1, 317440),
    ("dc_1x8_8k", 1, 8, 8192),
    ("dc_1x8_64k", 1, 8, 65536),
    ("dc_1x8_317k", 1, 8, 317440),
    ("dc_4x6_79k", 4, 6, 79360),
    ("dc_4x6_317k", 4, 6, 317440),
    ("dc_8x6_32k", 8, 6, 32768),
    ("dc_8x6_79k", 8, 6, 79360),
    ("dc_8x6_317k", 8, 6, 317440),
    ("dc_12x8_79k", 12, 8, 79360),
    ("dc_12x8_317k", 12, 8, 317440),
    ("dc_16x6_79k", 16, 6, 79360),
    ("dc_16x6_128k", 16, 6, 131072),
    ("dc_32x6_79k", 32, 6, 79360),
    ("dc_32x6_128k", 32, 6, 131072),
    ("dc_48x6_79k", 48, 6, 79360),
    ("dc_64x1_64k", 64, 1, 65536),
    ("dc_64x1_128k", 64, 1, 131072),
    ("dc_96x1_32k", 96, 1, 32768),
    ("dc_96x1_79k", 96, 1, 79360),
    ("dc_96x1_317k", 96, 1, 317440),
    ("dc_1x6_512k", 1, 6, 524288),
]


def make_prefill_inputs(rows: int, keys: int, mode: str, device="cuda"):
    g = torch.Generator(device=device).manual_seed(rows * 31 + keys)
    q = torch.randint(0, 256, (rows, 32, 64), dtype=torch.uint8, device=device, generator=g)
    q_s = torch.randint(120, 135, (rows, 32, 4), dtype=torch.uint8, device=device, generator=g)
    kv = torch.randint(0, 256, (keys, 64), dtype=torch.uint8, device=device, generator=g)
    kv_s = torch.randint(120, 135, (keys, 4), dtype=torch.uint8, device=device, generator=g)
    w = torch.randn((rows, 32), dtype=torch.float32, device=device, generator=g)
    r = torch.arange(rows, device=device, dtype=torch.int32)
    max_window = None
    if mode == "causal":
        starts = torch.zeros_like(r)
        ends = (keys - rows + 1 + r).clamp(1, keys)
    elif mode == "subchunk_mid":
        # Realistic c48 sub-chunk: 1149 queries sitting near middle/end of 93.5K keys
        starts = torch.zeros_like(r)
        base = max(1, keys - 3 * rows)
        ends = (base + r).clamp(1, keys)
    elif mode == "packed4":
        q_per = rows // 4
        k_per = keys // 4
        seg = r // q_per
        local_r = r - seg * q_per
        starts = seg * k_per
        ends = (starts + k_per - q_per + 1 + local_r).clamp(1, keys)
        max_window = k_per
    elif mode == "ragged":
        # 4 sequences of unequal lengths summing to keys: 1/16, 3/16, 5/16, 7/16
        lens = [keys // 16, 3 * keys // 16, 5 * keys // 16, keys - 9 * (keys // 16)]
        q_lens = [rows // 8, rows // 4, rows // 4, rows - rows // 8 - rows // 2]
        starts = torch.empty_like(r)
        ends = torch.empty_like(r)
        k_off = 0
        q_off = 0
        for ql, kl in zip(q_lens, lens):
            lr = torch.arange(ql, device=device, dtype=torch.int32)
            starts[q_off : q_off + ql] = k_off
            ends[q_off : q_off + ql] = (k_off + kl - ql + 1 + lr).clamp(k_off + 1, k_off + kl)
            k_off += kl
            q_off += ql
        max_window = max(lens)
    else:
        raise ValueError(mode)
    cols = ((keys + 255) // 256) * 256
    out = torch.empty((rows, cols), dtype=torch.float32, device=device)[:, :keys]
    pl = int((ends - starts).clamp(min=0).sum().item())
    return (q, q_s, kv, kv_s, w, starts, ends, out, max_window), pl


def make_decode_inputs(batch: int, next_n: int, ctx: int, page_size: int = 64, device="cuda"):
    g = torch.Generator(device=device).manual_seed(batch * 1009 + next_n * 37 + ctx)
    pages_per_req = (ctx + page_size - 1) // page_size
    max_model_len = pages_per_req * page_size
    # Share physical blocks across requests when huge to keep memory reasonable while avoiding L2 aliasing
    max_phys_blocks = min(batch * pages_per_req, (4 * 1024**3) // (page_size * 68))
    num_blocks = max(pages_per_req, max_phys_blocks)
    kv_cache = torch.randint(
        0, 256, (num_blocks, page_size, 1, 68), dtype=torch.uint8, device=device, generator=g
    )
    # Set scale bytes (last 4 bytes per key in block-flat: bytes [page_size*64 : page_size*68])
    flat = kv_cache.view(num_blocks, page_size * 68)
    flat[:, page_size * 64 :] = torch.randint(
        120, 135, (num_blocks, page_size * 4), dtype=torch.uint8, device=device, generator=g
    )
    if batch * pages_per_req <= num_blocks:
        perm = torch.randperm(num_blocks, device=device, generator=g)[: batch * pages_per_req]
        bt = perm.reshape(batch, pages_per_req).int()
    else:
        rows_bt = []
        for _ in range(batch):
            rows_bt.append(torch.randperm(num_blocks, device=device, generator=g)[:pages_per_req])
        bt = torch.stack(rows_bt, dim=0).int()
    q = torch.randint(0, 256, (batch, next_n, 32, 64), dtype=torch.uint8, device=device, generator=g)
    q_s = torch.randint(120, 135, (batch, next_n, 32, 4), dtype=torch.uint8, device=device, generator=g)
    w = torch.randn((batch * next_n, 32), dtype=torch.float32, device=device, generator=g)
    ctx_lens = torch.full((batch,), ctx, dtype=torch.int32, device=device)
    out = torch.empty((batch * next_n, max_model_len), dtype=torch.float32, device=device)
    # Valid pairs
    pl = sum(max(0, ctx - next_n + 1 + n) for n in range(next_n)) * batch
    keys_local = batch * ctx
    return (q, q_s, kv_cache, w, ctx_lens, bt, max_model_len, out), pl, keys_local


def roofline_us(m_rows: int, keys_local: int, pl: int):
    flops = 8320.0 * pl
    nbytes = m_rows * 2304.0 + keys_local * 68.0 + 4.0 * pl
    t_comp_us = flops / FP4_PEAK_FLOPS * 1e6
    t_bw_us = nbytes / HBM_PEAK_BPS * 1e6
    roof = max(LAUNCH_FLOOR_US, t_comp_us, t_bw_us)
    bound = "FP4" if t_comp_us >= max(t_bw_us, LAUNCH_FLOOR_US) else ("BW" if t_bw_us >= LAUNCH_FLOOR_US else "FLOOR")
    return roof, t_comp_us, t_bw_us, bound, flops, nbytes


def time_fn(fn, warmup=5, iters=20, flush_buf=None):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1e3)  # us
    return statistics.median(times)


def time_fn_graph(fn, warmup=5, iters=30, reps=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1e3 / reps)
    return statistics.median(times)


def inspect_cache_isa(cache_dir: str):
    files = sorted(glob.glob(os.path.join(cache_dir, "**", "*.amdgcn"), recursive=True))
    print(f"\n=== ISA SUMMARY ({len(files)} kernels in {cache_dir}) ===")
    results = []
    for path in files:
        txt = open(path).read()
        name_m = re.search(r"^\s*\.name:\s*(\S+)", txt, re.M)
        name = name_m.group(1) if name_m else os.path.basename(path)
        if "mxfp4" not in name and "mqa_logits" not in name:
            continue
        def get_int(key):
            m = re.search(rf"\.{key}:\s*(\d+)", txt)
            return int(m.group(1)) if m else -1
        vgpr = get_int("vgpr_count")
        sgpr = get_int("sgpr_count")
        lds = get_int("group_segment_fixed_size")
        scratch = get_int("private_segment_fixed_size")
        vspill = get_int("vgpr_spill_count")
        sspill = get_int("sgpr_spill_count")
        wmma_fp4 = len(re.findall(r"v_wmma_scale_f32_\w+", txt))
        wmma_fp16 = len(re.findall(r"v_wmma_f32_\w+", txt))
        ds_load = len(re.findall(r"\bds_load_", txt))
        ds_store = len(re.findall(r"\bds_store_", txt))
        tdm_load = len(re.findall(r"tensor_load_to_lds", txt))
        buf_st = len(re.findall(r"buffer_store_", txt))
        s_sleep = len(re.findall(r"\bs_sleep\b", txt))
        rec = dict(
            name=name, vgpr=vgpr, sgpr=sgpr, lds=lds, scratch=scratch,
            vspill=vspill, sspill=sspill, wmma_fp4=wmma_fp4, wmma_fp16=wmma_fp16,
            ds_load=ds_load, ds_store=ds_store, tdm_load=tdm_load, buf_st=buf_st,
            s_sleep=s_sleep, path=path,
        )
        results.append(rec)
        print(
            f"  {name}\n"
            f"    VGPR={vgpr} SGPR={sgpr} LDS={lds}B scratch={scratch}B "
            f"vspill={vspill} sspill={sspill} s_sleep={s_sleep}\n"
            f"    wmma_fp4={wmma_fp4} wmma_fp16={wmma_fp16} ds_ld={ds_load} "
            f"ds_st={ds_store} tdm={tdm_load} buf_st={buf_st}"
        )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all", "prefill", "decode"], default="all")
    ap.add_argument("--filter", default="")
    ap.add_argument("--att-case", default="")
    ap.add_argument("--dump-isa", action="store_true")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    if args.att_case:
        for name, rows, keys, mode in PREFILL_CASES:
            if name == args.att_case:
                (q, q_s, kv, kv_s, w, starts, ends, out, mw), _ = make_prefill_inputs(rows, keys, mode)
                for _ in range(4):
                    mxfp4_mqa_logits(q, q_s, kv, kv_s, w, starts, ends, clean_logits=False, out=out, max_window=mw)
                torch.cuda.synchronize()
                return
        for name, b, nn, ctx in DECODE_CASES:
            if name == args.att_case:
                (q, q_s, kv_cache, w, ctx_lens, bt, mml, out), _, _ = make_decode_inputs(b, nn, ctx)
                for _ in range(4):
                    mxfp4_paged_mqa_logits(q, q_s, kv_cache, w, ctx_lens, bt, mml, out=out)
                torch.cuda.synchronize()
                return
        raise ValueError(f"Unknown att-case: {args.att_case}")

    flush_buf = torch.empty((128 * 1024 * 1024,), dtype=torch.int32, device="cuda")  # 512 MB L2 flush
    records = []

    if args.mode in ("all", "prefill"):
        print("\n=== PREFILL (clean_logits=False) ===")
        print(f"{'Case':20s} {'M':>5s} {'KV':>7s} {'Cold(us)':>9s} {'Warm(us)':>9s} {'Roof(us)':>9s} {'Bnd':>5s} {'%Roof(C)':>9s} {'%Roof(W)':>9s} {'TF(C)':>7s}")
        for name, rows, keys, mode in PREFILL_CASES:
            if args.filter and args.filter not in name:
                continue
            inp, pl = make_prefill_inputs(rows, keys, mode)
            q, q_s, kv, kv_s, w, starts, ends, out, mw = inp
            fn = lambda: mxfp4_mqa_logits(q, q_s, kv, kv_s, w, starts, ends, clean_logits=False, out=out, max_window=mw)
            cold_us = time_fn(fn, warmup=3, iters=12, flush_buf=flush_buf)
            warm_us = cold_us if args.no_graph else time_fn_graph(fn, warmup=3, iters=15, reps=3)
            roof, t_comp, t_bw, bnd, flops, nbytes = roofline_us(rows, keys, pl)
            tf_c = flops / (cold_us * 1e-6) / 1e12
            pct_c = roof / cold_us * 100.0
            pct_w = roof / warm_us * 100.0
            print(f"{name:20s} {rows:5d} {keys:7d} {cold_us:9.2f} {warm_us:9.2f} {roof:9.2f} {bnd:>5s} {pct_c:8.1f}% {pct_w:8.1f}% {tf_c:7.0f}")
            records.append(dict(kind="prefill", name=name, rows=rows, keys=keys, mode=mode, pl=pl, cold_us=cold_us, warm_us=warm_us, roof_us=roof, bound=bnd, pct_cold=pct_c, pct_warm=pct_w, tflops_cold=tf_c))
            del inp, q, q_s, kv, kv_s, w, starts, ends, out
            torch.cuda.empty_cache()

    if args.mode in ("all", "decode"):
        print("\n=== PAGED DECODE ===")
        print(f"{'Case':20s} {'B':>3s} {'N':>2s} {'Ctx':>7s} {'Cold(us)':>9s} {'Warm(us)':>9s} {'Roof(us)':>9s} {'Bnd':>5s} {'%Roof(C)':>9s} {'%Roof(W)':>9s} {'TF(C)':>7s}")
        for name, b, nn, ctx in DECODE_CASES:
            if args.filter and args.filter not in name:
                continue
            inp, pl, keys_local = make_decode_inputs(b, nn, ctx)
            q, q_s, kv_cache, w, ctx_lens, bt, mml, out = inp
            fn = lambda: mxfp4_paged_mqa_logits(q, q_s, kv_cache, w, ctx_lens, bt, mml, out=out)
            cold_us = time_fn(fn, warmup=3, iters=15, flush_buf=flush_buf)
            warm_us = cold_us if args.no_graph else time_fn_graph(fn, warmup=3, iters=20, reps=5)
            roof, t_comp, t_bw, bnd, flops, nbytes = roofline_us(b * nn, keys_local, pl)
            tf_c = flops / (cold_us * 1e-6) / 1e12
            pct_c = roof / cold_us * 100.0
            pct_w = roof / warm_us * 100.0
            print(f"{name:20s} {b:3d} {nn:2d} {ctx:7d} {cold_us:9.2f} {warm_us:9.2f} {roof:9.2f} {bnd:>5s} {pct_c:8.1f}% {pct_w:8.1f}% {tf_c:7.0f}")
            records.append(dict(kind="decode", name=name, batch=b, next_n=nn, ctx=ctx, pl=pl, cold_us=cold_us, warm_us=warm_us, roof_us=roof, bound=bnd, pct_cold=pct_c, pct_warm=pct_w, tflops_cold=tf_c))
            del inp, q, q_s, kv_cache, w, ctx_lens, bt, out
            torch.cuda.empty_cache()

    if args.dump_isa:
        cache_dir = os.environ.get("TRITON_CACHE_DIR", "")
        if cache_dir:
            inspect_cache_isa(cache_dir)

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(records, f, indent=2)


if __name__ == "__main__":
    main()
