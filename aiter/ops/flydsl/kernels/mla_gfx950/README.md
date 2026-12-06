# PP8: 8-wave split-N ping-pong MLA kernel (gfx950)

`mla_pagesize1_fp8_fp8_pp8.py`: sparse / verify MLA forward with an FP8 KV cache
(page size 1), BF16 or FP8 q, 512 latent dims (+ 64 RoPE dims for D = 576).

## Design

The 8 waves of a workgroup are split among **KV tokens**, not among query tokens.
Two 4-wave groups, one wave of each group on each SIMD, ping-pong the PV and QK
GEMMs (MFMA, `s_setprio 1`) against the softmax (VALU, `s_setprio 0`). Each group
handles its own KV tiles of 64 tokens: group 0 the even tiles, group 1 the odd
tiles. One barrier per phase switches the two groups; a workgroup takes up to 32
query rows (heads x query tokens), and the two groups merge their partial outputs
once at the end of each work item.

![Figure 2](docs/pp8_fig2_two_groups.png)

![Figure 3](docs/pp8_fig3_pingpong_schedule.png)

(Figure 3 shows the gather in the softmax phase, as in the first version; the KV
refill now runs in the GEMM phase, see below.)

Per group and step:

- **GEMM phase**: PV of tile k from LDS (P written by the group in its softmax
  phase), then QK of the group's next tile. Behind the QK MFMAs each wave issues
  the refill DMAs of the KV slot its PV has just read (column-owned refill: wave
  `lw` owns column pair `lw`, the 128 V columns its PV reads, so it can refill
  them without a barrier, one step before QK needs them).
- **Softmax phase**: frozen-max softmax (arXiv:2611.09225, reference max with a
  rare rollback), masked keys from the raw page ids, P to LDS in FP8, and the
  preparation of the next GEMM phase (the refill ids of the next tile, the
  partial-tile test and PV's P scale), so the GEMM phase starts with the P reads.

Layout and addressing:

- KV tile in LDS: blocks of 8 tokens x 128 B (whole cache lines per gathered row
  chunk; 16 rows x 64 B halves the gather rate once the pool misses L2), 16 B
  chunks swizzled by row and block for conflict-free K reads and V^T
  (`ds_read_b64_tr_b8`) reads. The 64 B RoPE tail (D = 576) has its own blocks.
- Gathers: `buffer_load_dwordx4 ... lds` with the page id read straight from a
  4-slot index ring in LDS; `v_min_u32` + `v_mad_u32_u24` form the voffset
  (-1 / out-of-pool ids land past the buffer and load zeros).
- Hot LDS addresses are long-lived per-lane base VGPRs with immediate offsets
  (as in the mha_v4 kernels); the step loops have no scratch traffic.

Switches (env, read at build time): `PP8_L2_TOUCH=1` (L2 touch prefetch, off:
slower), `PP8_DRIP=1` (spread DMA issue, off: no gain).

## Performance (MI355X)

**SILOTIGER-1765** (32 heads, 512 latent dims, FP8 KV, no RoPE, top-k 2048 in an
8 MiB pool). PR 6743's method: 21 calls each after a 512 MiB flush, median device
time. Masked: every 7th id is -1, list tail padded with -1 to 2176. PP8 relative
L2 error 0.026-0.027 (limit 0.04). The Gluon / HK columns are from the Gluon PR's
tables (same method).

| Queries | PP8 valid (us) | Gluon fast path, main (us) | HK, PR 6743 (us) | PP8 masked (us) | Gluon + masks (us) | main, masked (generic) (us) | HK masked (us) |
|---|---|---|---|---|---|---|---|
| 1 | 32.8 | 23.0 | 57.3 | 31.5 | 25.7 | 26.7 | 56.2 |
| 512 | 71.0 | 72.8 | 99.7 | 71.1 | 75.8 | 175.5 | 102.1 |
| 2048 | 269.9 | 247.6 | 350.6 | 269.5 | 255.2 | 657.4 | 363.5 |
| 8192 | 994.2 | 901.1 | 1344.4 | 1015.5 | 955.7 | 2563.8 | 1395.5 |
| 16384 | 1954.5 | 1778.1 | 2572.9 | 2004.4 | 1867.9 | 4749.0 | 2680.7 |

**Kimi-K3 target verify** (PR 6961: 12 heads x 8 draft tokens = 96 rows per
request, BF16 q, FP8 KV with 576 B rows; PP8 runs a request as 3 workgroups of 32
rows on one XCD, plus the BF16 merge when split). PP8: CUDA-graph replay (warm);
HK: device time from the Gluon PR's table (rocprofv3, sum of kernel medians).

| Batch | Context | PP8 (us) | HK, PR 6961 (us) |
|---|---|---|---|
| 1 | 2k | 13.0 | 21.1 |
| 1 | 128k | 34.7 | 30.7 |
| 4 | 32k | 33.4 | 33.1 |
| 4 | 128k | 103.2 | 86.2 |
| 8 | 2k | 17.5 | 25.4 |
| 8 | 128k | 197.4 | 162.3 |
| 12 | 32k | 70.0 | 68.4 |
| 12 | 128k | 300.6 | 230.7 |

## Status

- Faster than HK on the measured 8 MiB ticket shapes from 1 to 16384 queries
  (0.56-0.77x of HK's time). Against the Gluon fast path (with masks for masked ids): ahead at
  512 queries, 6-10% behind from 2048 queries, behind at 1 query (fixed start
  cost per work item). Pools past 4 GiB (the 5 GiB ticket pool) are not
  supported yet: the gather offsets are 32-bit.
- K3 results use different timing methods for PP8 and HK. They do not establish
  a speedup over HK. Three workgroups per request read the same KV through L2.
- Remaining stalls (ATT): P latency after each phase barrier, the PV V^T waits,
  and the work-item prologue.
