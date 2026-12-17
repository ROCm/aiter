"""Probe existing prefill kernel knobs + ISA VGPR/spill check on representative shapes."""

import os
import statistics
import torch
import triton

from aiter.ops.triton._gluon_kernels.gfx1250.attention.fp8_mqa_logits import (
    _gluon_mqa_logits_rowsplit_kernel,
)
from bench_mxfp4_logits import make_prefill_inputs, roofline_us


def bench_cfg(inp, pl, rows, keys, cfg, flush_buf):
    q, q_s, kv, kv_s, w, starts, ends, out, mw = inp
    bm = cfg["BM"]
    nw = cfg["NUM_WARPS"]
    bkv = cfg["BLOCK_KV"]
    sub_n = cfg["SUB_N"]
    nb = cfg["NUM_BUFFERS"]
    mma = bool(cfg["HEADSUM_MMA"])
    kv_vec = cfg["KEY_VEC"]
    k_early = bool(cfg["K_EARLY"])
    k_wide = bool(cfg["K_WIDE"])
    wpe = cfg["waves_per_eu"]
    target_p = cfg["TARGET_PROGRAMS"]
    min_tps = cfg["MIN_TILES_PER_SPLIT"]

    rows_per_block = bm * nw
    n_blocks = triton.cdiv(rows, rows_per_block)
    kv_tiles = triton.cdiv(keys, bkv)
    splits = max(1, min(triton.cdiv(target_p, n_blocks), triton.cdiv(kv_tiles, min_tps)))

    def fn():
        _gluon_mqa_logits_rowsplit_kernel[(n_blocks, splits)](
            q, kv, kv_s.view(torch.int32).reshape(-1), w, starts, ends, out, None,
            seq_len=rows, seq_len_kv=keys,
            stride_q_s=q.stride(0), stride_q_h=q.stride(1),
            stride_kv_s=kv.stride(0),
            stride_w_s=w.stride(0), stride_w_h=w.stride(1),
            stride_logits_s=out.stride(0),
            num_kv_splits=splits, split_num=1, split_den=splits,
            BM=bm, NUM_WARPS=nw, BLOCK_KV=bkv, SUB_N=sub_n, NUM_BUFFERS=nb,
            HEADSUM_MMA=mma, USE_BUFFER_STORE=True, EXACT_ROWS=False,
            KEY_VEC=kv_vec, K_EARLY=k_early, K_WIDE=k_wide,
            q_scales_ptr=q_s, KV_FP4=True,
            KERNEL_NAME="_probe_mxfp4_pf",
            num_warps=nw, waves_per_eu=wpe,
        )

    # Staged bring-up: 1 synced call
    fn()
    torch.cuda.synchronize()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(10):
        flush_buf.zero_()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(times)


def main():
    flush_buf = torch.empty((128 * 1024 * 1024,), dtype=torch.int32, device="cuda")
    cases = [
        ("pf_1149_93k_c48sub", 1149, 93500, "subchunk_mid"),
        ("pf_3390_16k_c16sub", 3390, 16384, "causal"),
        ("pf_6892_93k_c48", 6892, 93500, "causal"),
    ]
    cfgs = [
        # baseline
        dict(name="base_bm2_nw4_bkv256_sn16_nb2_mma1_ke0_kv4_w4", BM=2, NUM_WARPS=4, BLOCK_KV=256, SUB_N=16, NUM_BUFFERS=2, HEADSUM_MMA=1, KEY_VEC=4, K_EARLY=0, K_WIDE=1, waves_per_eu=4, TARGET_PROGRAMS=4096, MIN_TILES_PER_SPLIT=8),
        # K_EARLY=1
        dict(name="bm2_nw4_bkv256_sn16_nb2_mma1_ke1_kv4_w4", BM=2, NUM_WARPS=4, BLOCK_KV=256, SUB_N=16, NUM_BUFFERS=2, HEADSUM_MMA=1, KEY_VEC=4, K_EARLY=1, K_WIDE=1, waves_per_eu=4, TARGET_PROGRAMS=4096, MIN_TILES_PER_SPLIT=8),
        # NB=3 + K_EARLY=1
        dict(name="bm2_nw4_bkv256_sn16_nb3_mma1_ke1_kv4_w4", BM=2, NUM_WARPS=4, BLOCK_KV=256, SUB_N=16, NUM_BUFFERS=3, HEADSUM_MMA=1, KEY_VEC=4, K_EARLY=1, K_WIDE=1, waves_per_eu=4, TARGET_PROGRAMS=4096, MIN_TILES_PER_SPLIT=8),
        # NB=3 + K_EARLY=0
        dict(name="bm2_nw4_bkv256_sn16_nb3_mma1_ke0_kv4_w4", BM=2, NUM_WARPS=4, BLOCK_KV=256, SUB_N=16, NUM_BUFFERS=3, HEADSUM_MMA=1, KEY_VEC=4, K_EARLY=0, K_WIDE=1, waves_per_eu=4, TARGET_PROGRAMS=4096, MIN_TILES_PER_SPLIT=8),
        # BM=4, NW=4 (16 rows/CTA -> 2x K reuse!)
        dict(name="bm4_nw4_bkv256_sn16_nb2_mma1_ke1_kv4_w0", BM=4, NUM_WARPS=4, BLOCK_KV=256, SUB_N=16, NUM_BUFFERS=2, HEADSUM_MMA=1, KEY_VEC=4, K_EARLY=1, K_WIDE=1, waves_per_eu=0, TARGET_PROGRAMS=4096, MIN_TILES_PER_SPLIT=8),
        dict(name="bm4_nw4_bkv256_sn16_nb3_mma1_ke1_kv4_w0", BM=4, NUM_WARPS=4, BLOCK_KV=256, SUB_N=16, NUM_BUFFERS=3, HEADSUM_MMA=1, KEY_VEC=4, K_EARLY=1, K_WIDE=1, waves_per_eu=0, TARGET_PROGRAMS=4096, MIN_TILES_PER_SPLIT=8),
        dict(name="bm4_nw4_bkv256_sn16_nb2_mma1_ke0_kv4_w0", BM=4, NUM_WARPS=4, BLOCK_KV=256, SUB_N=16, NUM_BUFFERS=2, HEADSUM_MMA=1, KEY_VEC=4, K_EARLY=0, K_WIDE=1, waves_per_eu=0, TARGET_PROGRAMS=4096, MIN_TILES_PER_SPLIT=8),
        # BM=4, NW=8 (32 rows/CTA -> 4x K reuse!)
        dict(name="bm4_nw8_bkv256_sn16_nb3_mma1_ke1_kv4_w0", BM=4, NUM_WARPS=8, BLOCK_KV=256, SUB_N=16, NUM_BUFFERS=3, HEADSUM_MMA=1, KEY_VEC=4, K_EARLY=1, K_WIDE=1, waves_per_eu=0, TARGET_PROGRAMS=4096, MIN_TILES_PER_SPLIT=8),
        # BM=2, NW=8 (16 rows/CTA -> 2x K reuse, lower VGPR!)
        dict(name="bm2_nw8_bkv256_sn16_nb3_mma1_ke1_kv4_w0", BM=2, NUM_WARPS=8, BLOCK_KV=256, SUB_N=16, NUM_BUFFERS=3, HEADSUM_MMA=1, KEY_VEC=4, K_EARLY=1, K_WIDE=1, waves_per_eu=0, TARGET_PROGRAMS=4096, MIN_TILES_PER_SPLIT=8),
        # SUB_N=32, KEY_VEC=4 (BLOCK_KV=256 -> only 8 steps/tile, 2 stores/tile!)
        dict(name="bm2_nw4_bkv256_sn32_nb3_mma1_ke1_kv4_w0", BM=2, NUM_WARPS=4, BLOCK_KV=256, SUB_N=32, NUM_BUFFERS=3, HEADSUM_MMA=1, KEY_VEC=4, K_EARLY=1, K_WIDE=1, waves_per_eu=0, TARGET_PROGRAMS=4096, MIN_TILES_PER_SPLIT=8),
        dict(name="bm2_nw4_bkv256_sn32_nb2_mma1_ke1_kv4_w0", BM=2, NUM_WARPS=4, BLOCK_KV=256, SUB_N=32, NUM_BUFFERS=2, HEADSUM_MMA=1, KEY_VEC=4, K_EARLY=1, K_WIDE=1, waves_per_eu=0, TARGET_PROGRAMS=4096, MIN_TILES_PER_SPLIT=8),
        # BLOCK_KV=512
        dict(name="bm2_nw4_bkv512_sn16_nb2_mma1_ke1_kv4_w0", BM=2, NUM_WARPS=4, BLOCK_KV=512, SUB_N=16, NUM_BUFFERS=2, HEADSUM_MMA=1, KEY_VEC=4, K_EARLY=1, K_WIDE=1, waves_per_eu=0, TARGET_PROGRAMS=4096, MIN_TILES_PER_SPLIT=4),
        # HEADSUM_MMA=0 (FP32 VALU) comparison
        dict(name="bm2_nw4_bkv256_sn16_nb3_mma0_ke0_kv4_w0", BM=2, NUM_WARPS=4, BLOCK_KV=256, SUB_N=16, NUM_BUFFERS=3, HEADSUM_MMA=0, KEY_VEC=4, K_EARLY=0, K_WIDE=1, waves_per_eu=0, TARGET_PROGRAMS=4096, MIN_TILES_PER_SPLIT=8),
        dict(name="bm2_nw4_bkv256_sn32_nb3_mma0_ke0_kv4_w0", BM=2, NUM_WARPS=4, BLOCK_KV=256, SUB_N=32, NUM_BUFFERS=3, HEADSUM_MMA=0, KEY_VEC=4, K_EARLY=0, K_WIDE=1, waves_per_eu=0, TARGET_PROGRAMS=4096, MIN_TILES_PER_SPLIT=8),
        # waves_per_eu=0 on baseline
        dict(name="bm2_nw4_bkv256_sn16_nb3_mma1_ke1_kv4_w0", BM=2, NUM_WARPS=4, BLOCK_KV=256, SUB_N=16, NUM_BUFFERS=3, HEADSUM_MMA=1, KEY_VEC=4, K_EARLY=1, K_WIDE=1, waves_per_eu=0, TARGET_PROGRAMS=4096, MIN_TILES_PER_SPLIT=8),
        # KEY_VEC=2 (to see if s_wait_xcnt changes)
        dict(name="bm2_nw4_bkv256_sn16_nb3_mma1_ke1_kv2_w0", BM=2, NUM_WARPS=4, BLOCK_KV=256, SUB_N=16, NUM_BUFFERS=3, HEADSUM_MMA=1, KEY_VEC=2, K_EARLY=1, K_WIDE=1, waves_per_eu=0, TARGET_PROGRAMS=4096, MIN_TILES_PER_SPLIT=8),
    ]

    for cname, rows, keys, mode in cases:
        inp, pl = make_prefill_inputs(rows, keys, mode)
        roof, _, _, _, flops, _ = roofline_us(rows, keys, pl)
        print(f"\n=== {cname} (M={rows}, KV={keys}, roof={roof:.2f} us) ===")
        for cfg in cfgs:
            try:
                us = bench_cfg(inp, pl, rows, keys, cfg, flush_buf)
                pct = roof / us * 100.0
                print(f"  {cfg['name']:48s}: {us:7.2f} us ({pct:5.1f}% roof)")
            except Exception as e:
                print(f"  {cfg['name']:48s}: ERR {type(e).__name__}: {e}")
        del inp
        torch.cuda.empty_cache()

    from bench_mxfp4_logits import inspect_cache_isa
    inspect_cache_isa(os.environ.get("TRITON_CACHE_DIR", ""))


if __name__ == "__main__":
    main()
