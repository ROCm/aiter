"""Decode V3: Test BM=4/NW=2, 2x2 sub-grouped BM=4/NW=2, BM=2/NW=4, waves_per_eu, and ATT capture target."""

import argparse
import glob
import os
import re
import statistics
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from proto_decode_v2 import _gluon_mxfp4_paged_v2
from bench_mxfp4_logits import make_decode_inputs, roofline_us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--att", action="store_true")
    ap.add_argument("--bm", type=int, default=4)
    ap.add_argument("--tp", type=int, default=2048)
    args = ap.parse_args()

    if args.att:
        inp, pl, kl = make_decode_inputs(12, 8, 317440)
        q, q_s, kv_cache, w, ctx_lens, bt, mml, out = inp
        flat_cache = kv_cache.reshape(kv_cache.shape[0], -1)
        bm = args.bm
        nw = 8 // bm
        splits = max(1, min(triton.cdiv(args.tp, 12), triton.cdiv(mml, 64)))
        for _ in range(4):
            _gluon_mxfp4_paged_v2[(12, splits)](
                q, flat_cache, w, ctx_lens, bt, out, q_s,
                stride_q_b=q.stride(0), stride_blk=flat_cache.stride(0),
                stride_bt=bt.stride(0), stride_logits=out.stride(0),
                max_blocks=bt.shape[1], num_blocks=kv_cache.shape[0], max_model_len=mml,
                num_kv_splits=splits, NEXT_N=8, CTX_PER_ROW=False, PAGE=64,
                BM=bm, NUM_WARPS=nw, SUB_N=16, KEY_VEC=4, NUM_BUFFERS=3,
                M_INSTR=32, CHAINS=4, HOLD_STORE=True, FAST_UNMASKED=True,
                num_warps=nw,
            )
        torch.cuda.synchronize()
        return

    flush_buf = torch.empty((128 * 1024 * 1024,), dtype=torch.int32, device="cuda")
    cases = [
        ("dc_1x8_317k", 1, 8, 317440),
        ("dc_12x8_317k", 12, 8, 317440),
        ("dc_16x6_79k", 16, 6, 79360),
        ("dc_32x6_128k", 32, 6, 131072),
        ("dc_48x6_79k", 48, 6, 79360),
        ("dc_1x1_317k", 1, 1, 317440),
        ("dc_96x1_317k", 96, 1, 317440),
    ]
    cfgs = [
        dict(name="bm2_nw4_sn16_v4_nb3_tp1024_w0", BM=2, SN=16, V=4, NB=3, TP=1024, WPE=0),
        dict(name="bm2_nw4_sn16_v4_nb3_tp2048_w0", BM=2, SN=16, V=4, NB=3, TP=2048, WPE=0),
        dict(name="bm2_nw4_sn16_v4_nb3_tp2048_w4", BM=2, SN=16, V=4, NB=3, TP=2048, WPE=4),
        dict(name="bm4_nw2_sn16_v4_nb3_tp2048_w0", BM=4, SN=16, V=4, NB=3, TP=2048, WPE=0),
        dict(name="bm4_nw2_sn16_v4_nb3_tp4096_w0", BM=4, SN=16, V=4, NB=3, TP=4096, WPE=0),
        dict(name="bm4_nw2_sn16_v4_nb4_tp2048_w0", BM=4, SN=16, V=4, NB=4, TP=2048, WPE=0),
        dict(name="bm4_nw2_sn16_v4_nb2_tp2048_w0", BM=4, SN=16, V=4, NB=2, TP=2048, WPE=0),
        dict(name="bm8_nw1_sn16_v4_nb3_tp4096_w0", BM=8, SN=16, V=4, NB=3, TP=4096, WPE=0),
    ]
    for cname, b, nn, ctx in cases:
        inp, pl, keys_local = make_decode_inputs(b, nn, ctx)
        q, q_s, kv_cache, w, ctx_lens, bt, mml, out = inp
        flat_cache = kv_cache.reshape(kv_cache.shape[0], -1)
        roof, _, _, bnd, flops, _ = roofline_us(b * nn, keys_local, pl)
        print(f"\n=== {cname} (roof={roof:.2f} us [{bnd}]) ===")
        for c in cfgs:
            bm = min(c["BM"], triton.next_power_of_2(nn))
            nw = max(1, triton.next_power_of_2(nn) // bm)
            tp = 4096 if nn == 1 else c["TP"]
            splits = max(1, min(triton.cdiv(tp, b), triton.cdiv(mml, 64)))
            def fn():
                _gluon_mxfp4_paged_v2[(b, splits)](
                    q, flat_cache, w, ctx_lens, bt, out, q_s,
                    stride_q_b=q.stride(0), stride_blk=flat_cache.stride(0),
                    stride_bt=bt.stride(0), stride_logits=out.stride(0),
                    max_blocks=bt.shape[1], num_blocks=kv_cache.shape[0], max_model_len=mml,
                    num_kv_splits=splits, NEXT_N=nn, CTX_PER_ROW=False, PAGE=64,
                    BM=bm, NUM_WARPS=nw, SUB_N=c["SN"], KEY_VEC=c["V"],
                    NUM_BUFFERS=c["NB"], M_INSTR=32, CHAINS=4,
                    HOLD_STORE=True, FAST_UNMASKED=True,
                    num_warps=nw, waves_per_eu=c["WPE"],
                )
            try:
                fn()
                torch.cuda.synchronize()
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
                ts = []
                for _ in range(15):
                    flush_buf.zero_()
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    fn()
                    e1.record()
                    e1.synchronize()
                    ts.append(e0.elapsed_time(e1) * 1e3)
                us = statistics.median(ts)
                tf = flops / (us * 1e-6) / 1e12
                print(f"  {c['name']:34s} (bm={bm},nw={nw},s={splits:4d}): {us:7.2f} us ({roof/us*100:5.1f}% roof, {tf:6.0f} TF)")
            except Exception as e:
                print(f"  {c['name']:34s}: ERR {type(e).__name__}: {str(e)[:100]}")
        del inp
        torch.cuda.empty_cache()

    print("\n=== DECODE V3 ISA SUMMARY ===")
    seen = set()
    for p in sorted(glob.glob(os.environ["TRITON_CACHE_DIR"] + "/**/*.amdgcn", recursive=True)):
        txt = open(p).read()
        vgpr = re.search(r"\.vgpr_count:\s*(\d+)", txt).group(1)
        vsp = re.search(r"\.vgpr_spill_count:\s*(\d+)", txt).group(1)
        ssp = re.search(r"\.sgpr_spill_count:\s*(\d+)", txt).group(1)
        w4 = len(re.findall(r"v_wmma_scale_f32_\w+", txt))
        k = (vgpr, vsp, ssp, w4)
        if k not in seen:
            seen.add(k)
            print(f"  VGPR={vgpr:>3s} spill={vsp}/{ssp} w4={w4:>2d}")


if __name__ == "__main__":
    main()
