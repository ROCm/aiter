// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Host-side shape heuristics for the gfx1201 fp8 fold GEMM: which kid to run, how deep to
// split K, how big an L2 swizzle group to use, and when bf16 partials pay off.
//
// Everything here is pure integer arithmetic on (M, N, K) - no device code, no state. It is
// split out of opus_a8w8_fp8_fold_gfx1201.cu so that file stays the thin router that
// csrc/opus_gemm/opus_gemm.cu is, and so that the tuning rules are readable on their own.
#pragma once

#include <cstdint>
#include "gfx1201/opus_a8w8_fp8_fold_kernels_gfx1201.cuh"

using namespace bs_gemm;

// ---------------------------------------------------------------------------
// recommended split-K, L2 group and layout
// ---------------------------------------------------------------------------
extern "C" int bs_gemm_split_use_bf16(int M, int N)
{
    return ((long)M * N >= 262144L) ? 1 : 0;
}

// Which layout should the caller pack X into?  0 = leave it row-major, 1 = pack it (the
// layout gemm_a8w8_blockscale callers already use for the tuned path).  The kernel cannot make
// this decision itself - the layout is a property of the buffer - and packing internally was
// measured to be a net loss (an extra 7.7 us launch plus one pass over A cancels the gain).
// Measured, row-major over packed (single buffer, 15 rounds, auto config both sides):
//   M=16 1.58x, M=32 1.31x, M=64 1.10-1.19x  -> row-major wins
//   M=128 0.79-1.02x, M=256 0.84x, M=512 0.84x, M=1024 0.92x,
//   M=8192 0.84x (packed 4475 us vs row-major 5360) -> packing wins
// so the crossover is at M = 128.
extern "C" int bs_gemm_recommend_layout(int M) { return (M >= 128) ? 1 : 0; }

// Should the caller pre-swizzle W into [K/BK][N][BK] (bs_gemm_wpack) before the GEMM?
// Packing costs one read+write pass over W, so it only pays when the weight is reused (a
// one-off pass at model load, the same pattern as aiter.ops.shuffle.shuffle_weight).  It also
// only wins while the shape is memory bound: measured cold, M<=128 gains 17-37%, M>=256 loses
// (1024x7168x7168: 455.5 -> 629.4 us when packed).  So: pack for M <= 128, don't beyond.
extern "C" int bs_gemm_recommend_wpack(int M, int N, int K) {
    if (((K % 64) != 0) || ((N % 16) != 0) || ((K % 16) != 0)) return 0;
    // N == 2048 and N == 2560: the row-major BK=256 tiles now beat the packed-weight (BPACK)
    // path for every M (measured on the 253-shape table: 8..32x2048x2048 10.7..11.9 -> 8.6..9.0 us,
    // 1x2048x2048 10.7 -> 8.5 us, 16x2560x2048 11.4 -> 9.2 us, 136/144x2560x2048 18.9 -> 18.0 us).
    if ((N == 2048) || (N == 2560) || (N == 4096) || ((N == 6144) && (M >= 64))) return 0;
    // Wider N still prefers the packed layout for M <= 64: disabling it for N >= 4096
    // regressed 16/32/64x7168x256 by 1.16-1.21x against the CK reference.
    return ((M <= 64) && (N >= 2048)) ? 1 : 0;
}

extern "C" int bs_gemm_recommend_split(int M, int N, int K, int cfg_id)
{
    // A pre-swizzled weight (cfg_id == -5) used to be excluded from split-K: the slice offsets
    // interacted with the [K/BK][N][BK] addressing and gave wrong results at 16/32/64x4608x7168.
    // That was the same partial-slice defect fixed just below (a tile whose BN does not divide N);
    // with a BN that divides N, split 2 and 4 now pass at 1.66e-03 on those very shapes.
    // Splitting is worth it again where the grid is small, measured at c179:
    //   K=2048, M<=16           -> 4     1.5-1.66x
    //   K=2048, 24<=M<=64       -> 4 for N<=2048, 2 for N>=2560   1.1-1.3x
    //   else                    -> 1
    // (K=7168, M<=16, N<=4608 measures 1.66x warm but 0.95x cold -- its W is 33 MB and the
    //  warm graph keeps it in the 64 MB L3, so it is deliberately left at 1.)
    if (cfg_id == -5) {
        if (K == 2048) {
            if (M <= 16) return 4;
            if (M <= 64) return (N >= 2560) ? 2 : 4;
        }
        return 1;
    }
    // The split path indexes its partial slice [split][M][N] while a tile stores
    // ceil(N/BN)*BN columns, so a tile whose BN does not divide N writes past the end of the slice.
    // Measured with K=7168: c3 (BN=256) on N=576 gives err 2.8e-01 at M=1536, NaN at M=32, and
    // faults the GPU on some cfgs; N=704 3.0e-01, N=896 1.9e-01, N=1152 2.3e-01.  The fix is not a
    // padded slice (that needs bs_gemm_launch's split-K grid to change too) but to make the split
    // path pick a tile whose BN *does* divide N: 576 = 18 * 32, 704 = 22 * 32, 1152 = 36 * 32, so a
    // BN=32 tile is exact.  `select_plan` below does that; shapes whose N is not a multiple of 32
    // are still refused here because no compiled tile is narrow enough for them.
    if (((N % 32) != 0) && ((N % 256) != 0)) return 1;
    // The split path uses the 128x256 tile (cfg 3): B LDS amplification is BM/WM = 4 instead
    // of 8 for 256x256, which wins whenever the 256x256 grid alone cannot fill the machine.
    // Measured optima (K=7168):
    //   tiles3  2 (128x512)  s=16 -> 45.0 T   (256x256 path was 40.8)
    //   tiles3  8 (256x1024) s=8  -> 93.3 T
    //   tiles3 16 (512x1024) s=4  -> 135.5 T  (was 133.0)
    //   tiles3 16 (256x2048) s=4  -> 130.1 T
    //   tiles3 32 (512x2048) s=1  -> 174.2 T  (was 155.0 with split -> +12%)
    // Narrow N (512/576) with M in [128, 512].  The 128x128 tile grid is only 4-48 blocks
    // there, so the K loop is latency bound, but both the STARVED bail-outs below and the
    // adaptive s = 64/t3 tail either send these to s=1 or over-split them to 8-16.  A scan of
    // all 253 shapes put the optimum at s=4 for every one of them, and the full 253-shape
    // cold run confirms it:
    //   128x576x7168   22.1 -> 36.4 T (1.65x)     256x512x7168  39.4 -> 59.1 T (1.50x)
    //   256x576x7168   42.8 -> 61.7 T (1.44x)     512x512x7168  70.5 -> 83.6 T (1.19x)
    // whole-set effect: none lost (all 253 measured shapes end up above the CK reference).
    // M >= 1024 is deliberately excluded - 1024x512 and 1024x576 lose 18-21% because their
    // 32-64 block grid is already wide enough that the partial traffic is pure cost.
    if ((K >= 4096) && ((N == 512) || (N == 576)) && (M >= 128) && (M <= 512)) return 4;
    // N = 512 keeps gaining past M = 512, but only where the 256-row block count is not a
    // power of two - the tile choice for M = 4,8,12 x 256 is already efficient without a
    // split.  Measured at K = 7168 (3 rounds of 21 medians each):
    //   1280x512 104.6 -> 126.6 T (1.33x)   1536x512 120.7 -> 138.2 (1.14x)
    //   1792x512 144.3 -> 152.0 (1.05x)     2304x512 143.3 -> 160.5 (1.12x)
    //   1024x512 loses 15-19% and 3072x512 is 1.00x, hence the window.
    // N = 576 is deliberately NOT included: the split path is wrong for M >= 1280 there
    // (measured 1536x576 err 2.8e-01, 1280x576 NaN, 2048x576 err 17.3), which is a separate
    // pre-existing bug that no current rule reaches because N=576 only splits at M <= 512.
    // Explicit M list, not a window: 1024x512 loses 15-19% and 2048x512 loses 8% (0.92x in
    // the full 253 run), so a contiguous range would cost shapes to buy the others.  Two
    // rounds of 21 medians each, no-split vs spk2 vs spk4 (TFLOPS):
    //   1152x512  92.8/95.4 -> 1.17x / 1.28-1.31x       1280x512 103.2/105.8 -> 1.17-1.23x / 1.31-1.36x
    //   1536x512 123.1/124.9 -> 1.15-1.19x              1792x512 140.0/147.1 -> 1.02-1.08x
    //   2304x512 141.4/142.7 -> 1.13-1.14x              2560x512 154.4/160.0 -> 1.09-1.12x at spk2
    // spk2, not 4: in isolation spk4 looks up to 10% better for 1152/1280, but under the full
    // cold protocol (4 rotating W buffers, 11 rounds) spk4 took 1536x512 from 138.1 down to
    // 118.9 T while spk2 held.  The reduced-workspace traffic interacts with the rotation, so
    // the shipped protocol is what decides.
    if ((K >= 4096) && (N == 512) &&
        ((M == 1152) || (M == 1280) || (M == 1536) || (M == 1792) || (M == 2304) || (M == 2560)))
        return 2;
    // Tiny M with a short K.  A 4-16 block grid is latency bound even at K=2048, and the
    // partials are only 0.1-0.5 MB.  253-shape run: 16x1024x3072 4.5 -> 5.7 T (1.29x),
    // 32x1024x3072 8.8 -> 10.4 T (1.18x).  Narrow on purpose: 24/32x2560x2048 are at 1.01x
    // (inside noise) and are left out by the N<=1024 bound, and K=7168 shapes are untouched
    // because the rules above already handle them.
    if ((K >= 2048) && (M <= 32) && (N <= 1024)) return 4;
    // Same effect one M step up, but only once K is long enough to pay for the reduce.  A
    // graph-mode sweep of every K<4096 family (20 iterations per graph, see README Part 9)
    // found exactly three winners, all N=1024: 16x1024x2048 (+11%), 16x1024x3072 (+21%) and
    // 128x1024x3072 (+10%).  Everything else at K<4096 is neutral or much worse - 512x1024x2048
    // runs 115 T unsplit against 73 T at s=4, and 16x7168x2304 is 40 T against 23 T - so the
    // N<=1024 bound is load bearing.
    if ((K >= 3072) && (M <= 128) && (N <= 1024)) return 4;
    // N narrower than one tile column (BN = 256): split-K is known to produce wrong partials
    // there (measured N=128 -> NaN, N=192 -> 5.6e-1, N=256 -> exact), so never split them
    if (N < 256) return 1;
    // Very small outputs cannot fill one wave per SIMD with any tile, so splitting K 4 ways
    // is a clear win.  Measured end to end (partials + reduce included, 13 rounds):
    //   128x256 1.16x of BLAS, 128x512 1.11x, 64x512 1.08x, 256x512 1.09x
    // Above 64K elements the extra partials cost more than the parallelism buys
    // (128x1024 -9%), so the gate is 64K.
    // Decode batch: a 16-row tile gives only ~7 K threads, i.e. 5% of the GPU's thread
    // slots, so there are too few memory requests in flight (measured 1.1 TB/s against the
    // 1.5 TB/s the Infinity Cache can serve).  A 2-way K split doubles the block count for a
    // reduce that costs almost nothing at these output sizes (M*N <= 16*8192).
    // Measured: 1x7168x5120 2.2 -> 2.3 T, 16x7168x5120 33.7 -> 34.4 T, 1x8192x5120 2.3 -> 2.4 T.
    // Above N=8192 or M=16 the reduce and the extra A traffic cost more than the blocks buy
    // (1x17408 1.1 -> 1.1 T, 64x7168 94.0 -> 71.8 T), and K=2304 does not have enough K
    // blocks to split (16x7168x2304 1.12x -> 0.77x), so K >= 4096.
    // (the 16-row, 16x16-wave tile already doubles the wave count, so a K split is no longer
    //  needed for M <= 16: measured 1x7168x5120 2.4 T at split=1 against 2.3 T at split=2)
    // N <= 4096: this was tuned on the 512-1536-wide shapes (128x512 49 T vs 37 T unsplit).
    // Without the N bound it also fired for M=1,N=24576 where the split is a 16% loss
    // (spk1 2.26 T against spk4 1.94 T).
    // K >= 4096 too: with a short K the second (reduce) launch is not amortised - measured on
    // the benchmark protocol 16x1024x2048 15.7 us at split 1 against 17.4 at split 4, while the
    // K=7168 shapes this rule was tuned on still gain.
    if (((long)M * N <= 65536) && (K >= 4096) && (N <= 4096)) return 4;
    // NOTE: the decode tiles take this before the STARVED checks below, which count blocks for
    // a 128-wide tile and therefore mis-judge a 16x16 tile as starved.
    if ((M <= 64) && (K >= 4096) && (N <= 4608) && ((long)M * N > 65536)) return 2;
    // a 64x128 tile with 8 waves needs only 32 blocks to fill the GPU, and it avoids the
    // split-K partial traffic entirely (measured 256x1024x7168: 77.3 T vs 67.4 for s=8).
    // Only when the regular 256-wide tile is starved (< 32 blocks), so big shapes are
    // untouched.
    if (((long)((M + 127) / 128) * ((N + 127) / 128) >= 32) &&
        ((((M % 256) == 0) ? (long)(M / 256) * ((N + 127) / 128)
                           : (long)((M + 127) / 128) * ((N + 255) / 256)) < 64)) return 1;
    if (((long)((M + 127) / 128) * ((N + 255) / 256) < 32) &&
        ((((long)((M + 63) / 64) * ((N + 31) / 32) >= 32) && ((long)((M + 63) / 64) * ((N + 63) / 64) < 96)) ||
         ((long)((M + 63) / 64) * ((N + 63) / 64) >= 32))) return 1;
    const long t3 = (long)((M + 127) / 128) * ((N + 255) / 256);
    if (t3 >= 32) return 1;   // 512x2048: s=1 gives 174.2 T vs 162.2 for s=2
    long s = 64 / (t3 > 0 ? t3 : 1);
    if (s < 1) s = 1;
    if (s > 16) s = 16;
    return (int)s;
}

// ---------------------------------------------------------------------------
// kid dispatch table (mirrors csrc/opus_gemm/include/<arch>/opus_gemm_arch_*.cuh)
//
// One host launcher per kid, each with its own six hipLaunchKernelGGL sites, looked up
// through a kid-sorted array with std::lower_bound exactly like
// opus_gemm_arch_gfx1250.cuh's find_kid().  This replaces a 318-arm switch: the two forms
// generate identical device code (verified: 486 kernels, element-for-element identical
// VGPR lists), but this is the shape the rest of csrc/opus_gemm uses, and adding a kid is
// one table entry instead of three edits.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// kid (tile) selection
//
// Returns the resolved kid and the L2 swizzle group.  cfg_id semantics:
//   -1  auto, X row-major          -3  auto, X already packed
//   -5  auto, W pre-swizzled       >0  explicit kid, returned unchanged
// ---------------------------------------------------------------------------
struct OpusA8W8FoldPlan {
    int cfg_id;
    int group_m;
};

static inline OpusA8W8FoldPlan opus_a8w8_fp8_fold_select_plan(
    int M, int N, int K, int cfg_id, int group_m, int split_k)
{
    // cfg_id == -5: auto, and W arrives PRE-SWIZZLED as [K/BK][N][BK].  That layout makes one
    // K block of BN rows BN*BK contiguous bytes, so the staging read is linear instead of
    // THREADS/(BK/16) streams K bytes apart.  Measured cold (4 rotating W buffers):
    //   16x4608x7168 104.1->66.0 us (-37%), 64x4608 81.1->66.8 (-18%), 128x7168x5120 -26%.
    // It only pays while the shape is memory bound (M <= 128); at M >= 256 the tile is compute
    // bound and packing loses (1024x7168x7168: 455.5 -> 629.4 us).  Resolved here, BEFORE
    // explicit_cfg is derived, so the shape heuristics below cannot override it.
    const bool wpack = (cfg_id == -5);
    if (wpack) {
        cfg_id = (M <= 16) ? 292       // 32x32   1 wave   (16x4608: 66.0 us)
               : (M <= 32) ? 290       // 16x32   1 wave   (32x4608: 65.2 us)
               : (M <= 64) ? 292       // 32x32   1 wave   (64x4608: 66.8 us)
               : (M <= 128) ? 293      // 64x64   8 waves  (128x7168: 79.0 us)
               : 295;                  // 256x128
    }
    const bool explicit_cfg = (cfg_id > 0);
    if (cfg_id < 0 && cfg_id != -1 && cfg_id != -3) cfg_id = 0;
    // folded mode: the 256x256 / 16-wave tile (c5) only wins once there are enough 256x256
    // blocks to fill the machine (measured: 1024^3 = 16 blocks loses 25%, 2048^3 = 64 blocks
    // wins 21%), below that fall back to the 128x256 / 8-wave tile (c3).
    const long blocks_big = (long)((M + 255) / 256) * ((N + 255) / 256);
    // 16-wave tile; A is read straight from gmem only for long K (measured +1.9..3.3% at
    // K>=4096, but -9.8% at K=576 where the per-row A reads stop fitting in L2)
    // packed-X path (7) reads A straight from gmem; it wins whenever there is more than one
    // 256-row block (measured: M=512 packed 191.5 T vs LDS 164.2 T, M=256 packed 140.1 T vs
    // LDS 153.4 T - a single M block re-reads the same A tile from gmem too often).
    // 7 = packed A, 5 = row-major A from gmem, 6 = A via LDS.  Both gmem variants need more
    // than one 256-row block (a single M block re-reads the same A tile too often: measured
    // M=256 packed 140.1 T vs LDS 153.4 T, M=512 packed 191.5 T vs LDS 164.2 T).
    // cfg -3 means "packed X, pick the tile for me"; an explicit packed config id must be
    // recognised too, otherwise the split path below overrides it with a row-major tile and
    // the kernel reads the permuted buffer with the wrong addressing.
    const bool packed_cfg = (cfg_id == 7) || (cfg_id == 8) || (cfg_id == 10) || (cfg_id == 12)
                         || (cfg_id == 13) || (cfg_id == 32) || (cfg_id == 33)
                         || (cfg_id == 34) || (cfg_id == 37) || (cfg_id == 38)
                         || (cfg_id == 63) || (cfg_id == 100) || (cfg_id == 102)
                         || (cfg_id == 103) || (cfg_id == 104) || (cfg_id == 105);
    const bool packed_x = (cfg_id == -3) || packed_cfg;
    // measured (4096 x N x 7168, packed): the 256-wide tile only wins for N/256 in [20,32]
    //   N=1024 +14%, 2048 +3%, 3072 +4%, 4096 +2%, 8704 +5%, 10240 +6%, 14336 +6%, 20480 +6%
    //   N=6144 -1.5%, 7168 -1.1%, 8192 -1.1%      (all deltas are BN128 vs BN256)
    const int nt = N / 256;
    const long blocks_narrow = (long)((M + 255) / 256) * ((N + 127) / 128);
    // the 256-wide tile only wins for N/256 in [20,32] and when neither M nor N needs padding
    // (measured: N=384/640/896/1152 are 6..20% faster with the 128-wide tile,
    //            M=320 is 25% wasted work with a 256-row tile)
    // interleaved measurements: BN256 wins by 0.7..2.3% for M >= 4096 in that window, but
    // loses by 3.7% at M=2048, so the window also needs M to be large
    const bool wide_ok = ((M % 256) == 0) && ((N % 256) == 0) && (nt >= 20) && (nt <= 32)
                         && (M >= 3072);
    // tiny output: the 256-wide tile cannot fill the GPU, but a 64x64 tile can, and it needs
    // no split-K at all.  Measured vs the old split path: 256x1024 +36.7%, 384x1024 +32.0%,
    // 128x1024 +16.0%, 512x1024 +9.4%, 256x2048 +9.7%.  Needs >= 32 blocks of 64x64
    // (128x512 has only 16, where the split path is better).
    // tiny output: the 256-wide tile cannot fill the GPU.  A 64x64 tile needs >= 32 blocks to
    // be worth it, and a 64x32 one (twice the blocks, twice the A traffic) is better whenever
    // the 64x64 grid is still small (< 96 blocks).
    const long B64 = (long)((M + 63) / 64) * ((N + 63) / 64);   // blocks of a 64x64 tile
    const long B32 = (long)((M + 63) / 64) * ((N + 31) / 32);   // blocks of a 64x32 tile
    const bool STARVED = ((long)((M + 127) / 128) * ((N + 255) / 256) < 32);
    const bool TINY_29 = STARVED && (B32 >= 32) && (B64 < 96);
    const bool TINY_20 = STARVED && (B64 >= 32) && !TINY_29;
    const bool TINY_64 = TINY_29 || TINY_20;
    // mid-size grid: the 256x128 tile gets < 64 blocks (one wave per SIMD) but a 128x128 tile
    // gets enough.  Measured vs the old choice: 640x2048 +32.5%, 1024x1024 +25.2%,
    // 768x2048 +24.2%, 512x2048 +20.2%, 384x2048 +12.2%; it loses where the narrow tile
    // already has >= 64 blocks (1024x2048 -11.0%, 1536x2048 -12.5%, 1024x4096 -10.6%).
    const long NB_NARROW = ((M % 256) == 0) ? (long)(M / 256) * ((N + 127) / 128)
                                            : (long)((M + 127) / 128) * ((N + 255) / 256);
    const long NB_128 = (long)((M + 127) / 128) * ((N + 127) / 128);
    const bool MID_128 = (NB_128 >= 32) && (NB_NARROW < 64) && !TINY_64;
    // An explicit cfg_id must survive this block: the OPUS contract is that a caller-pinned kid wins
    // over any heuristic (`gemm_a16w16_opus`: "An explicit kernelId wins over tuned lookup"). Without
    // the guard, a tuned row recorded from `recommend_cfg(M,N,K,-1,splitK)` resolves to a different
    // tile when it is fed back in with the same split_k -- measured 128x512x7168 c20 at split 4
    // landing on c3, 1.52x slower -- because the rules below run only for the implicit path.
    if (!explicit_cfg && (split_k > 1) && ((N % 256) != 0)) {
        // Ragged N on the split path: the partial slice is [split][M][N], so the tile must have
        // BN | N or it runs off the end.  BN=32 divides every N that is a multiple of 32 (576, 704,
        // 896, 1152 all are), and these are the tiles the sweep already picked for such shapes.
        if (M <= 16)       cfg_id = packed_x ? 104 : 136;   // 16x32
        else if (M <= 32)  cfg_id = packed_x ? 105 : 137;   // 32x32
        else               cfg_id = packed_x ? 90 : 94;     // 128x32
    } else if (!explicit_cfg && (split_k > 1)) {
        // split path tile: 256x256 when M is a multiple of 256, else 128x256 (the 256-tall
        // tile would waste (256 - M%256)/256 of the rows: measured 384x1024x7168
        // c3 78.7 T vs c5 59.6 T = +32%)
        if ((M <= 64) && (N >= 2048) && ((K % 128) == 0)) {
            // decode batch: keep the 16/32-row tile, let the split supply the blocks
            cfg_id = (M <= 16) ? (packed_x ? 104 : 136) : (packed_x ? 105 : 137);
        } else if (((long)M * N <= 65536) && (split_k >= 2)) {
            // tiny output: the 256x128 tile re-reads A half as often as the narrow one and
            // the split makes up the block count (measured 128x512 49 T vs 37 T unsplit)
            cfg_id = packed_x ? 8 : 3;
        } else if (!packed_x) cfg_id = ((M % 256) == 0) ? 5 : 3;   // packed keeps its own tile
        }
        if (cfg_id == -1 || cfg_id == -3)
        // tiny outputs: a 256-wide tile cannot fill the machine (fewer than 32 blocks) but
        // a 64x128 tile can, and without any split-K partial traffic
        // the tiny/mid tiles are row-major only: their wave tiling does not fit the packed
        // A addressing, and a packed X falls through to c8/c12 instead (slower but exact).
        // Callers should keep X row-major for outputs this small.
        // packed pays for the tiny/mid tiles from M >= 256 up (+2.7..6.6%); at M = 128 the
        // 64-row tile wastes half its rows on the A read, so keep those row-major
        // packed tiny/mid tiles, split by how many 64x64 blocks the output has: the narrow
        // 64x32 tile wins while the grid is small, the 128x128 one once it is not.
        // measured (packed, hot paired): B64=32..128 -> c33 beats c32/c34 by up to 7%;
        // B64=256..320 -> c34 beats c33 by 5.8%; B64>=512 falls through to c8.
        // a packed X must always get a packed config, otherwise the row-major tile would
        // read the permuted buffer with the wrong addressing (silently wrong results).
        // Below M = 256 the 64-row tiles waste half their A read, so they are slower there,
        // but still correct - callers should keep X row-major for such small outputs.
        // the small/mid packed tiles are picked by block count; c38 (128x64, 4 waves of
        // 32x64) halves the loads per mma versus the 64-row tiles and wins from 128 blocks up
        cfg_id = TINY_29 ? (packed_x ? 33 : 29)
               : TINY_20 ? (packed_x ? ((M < 256) ? 32
                                        : (B64 <= 96) ? 33 : (B64 <= 320) ? 38 : 34) : 20)
               : MID_128 ? (packed_x ? ((B64 <= 320) ? 63 : 34) : 31)
               : (M <= 192) ? (packed_x ? 13 : 4)
               // (the old "A stays in L2 -> 64x64 wave" rule was removed: with the current
               // kernel the 64x64 wave is 15-21% SLOWER than 256x128 - measured 1024x7168
               // c11 148.1 vs c9 177.6, and the same at 1280 and 1536)
               // wide_ok band (M>=3072, nt 20..32): the 256x128 tile is an 8-wave block, and
               // an 8-wave block pays NO barrier cost (measured +barrier/-barrier 249.7/249.9)
               // while the 16-wave 256x256 loses 3.1% to it (242.4/250.0).  Same cold median
               // (236 vs 236) but +3.7% peak (252.6 vs 243.7) and +3.0% sustained.  Excluded
               // for N=8192, where the extra A passes overflow L2 (8192^3 c9 -5.1%), nor for
               // M=3072 (cold median c5 231.4/230.6 vs c9 220.7/220.8 = c5 +4.7%).
               : (wide_ok && blocks_big >= 64 && (N <= 7168) && (M >= 4096)) ? (packed_x ? 8 : 9)
               // packed: the 256x128 tile beats 256x256 in this band too (3072x7168
               // c8 251.2 vs c7 220.8 = +14%, 2048x2048x2048 short-K c8 189.5 vs c7 186.4)
               : (wide_ok && blocks_big >= 64) ? (packed_x ? 8 : 5)
               // the 64x64 wave only wins with enough M: measured M=256,N=16384 c5(256x256)
               // 145.7 T vs c10(64x64) 132.9 T, while M>=1024 flips to c10 (216.6 vs 210.7)
               // Large N: the 256x128 tile re-reads A twice as often as 256x256
               // (N/128 vs N/256 passes), so it only wins while A fits in L2.  Measured
               // (paired, c9 vs c5): 1024x20480 +5.9%, 2048x16384 +1.6%, 2048x20480 +5.0%,
               // 1024x16384 +8.2%  but  4096x32768 -27.7%, 8192x16384 -17.9%,
               // 8192x32768 -33.6%, 2048x32768 -31.7%.
               : ((nt >= 32) && (M >= 1024) && ((M % 256) == 0) && blocks_big >= 64)
                   ? (packed_x ? 8
                               : (((long)M * K <= (16L << 20)) && (N <= 20480) ? 9 : 5))
               : (((M % 256) == 0) && (nt >= 32)) ? (packed_x ? 7 : 5)   // small M, wide N
               // short-K medium-grid band: the 256x256 tile keeps 2 waves/SIMD while the
               // 256x128 tile only gets 1 (measured 2048^3: c5 141.4 vs c9 136.3, +3.8%);
               // the 256x128 tile wins again once the grid is large (4096x4096x2048)
               : (((M % 256) == 0) && (K <= 4096) && (blocks_big >= 32) && (blocks_big <= 64))
                   ? (packed_x ? 8 : 5)
               : (((M % 256) == 0) && blocks_narrow >= 32) ? (packed_x ? 8 : 9)
               // M not a multiple of 256: the 256-tall tile masks the tail and beats the
               // 128-tall one once M is large (measured 896x7168 c9 156.5 vs c3 133.1)
               : ((M >= 896) ? (packed_x ? 8 : 9) : (packed_x ? 12 : 3));
    // Small outputs: the narrow 128x32 tile with BK=128 (see c90) beats every wide tile.
    // Only for the auto modes (-1/-3): an explicitly requested cfg_id must be honoured,
    // otherwise every small shape silently runs c90 and no tile can be measured on it.
    if (!explicit_cfg && ((long)M * N <= 524288) && ((K % 128) == 0)) {
        cfg_id = packed_x ? 90 : 94;
    }
    // Decode batch (M <= 64) with a wide N: a 128-row tile computes 8x more rows than asked
    // for, so a 16- or 32-row tile is worth far more than the block count it "wastes".
    // Measured (packed, 11 rounds, vs the c90 the rule above would pick):
    //   16x7168x2304 17.5 -> 29.2 (+67%)   16x7168x7168 22.2 -> 29.0 (+31%)
    //   16x7168x256   6.2 ->  8.4 (+35%)   32x7168x2304 34.1 -> 50.8 (+49%)
    //   32x7168x7168 44.4 -> 56.7 (+28%)   64x7168x2304 69.1 -> 78.8 (+14%)
    //   Narrow N (<= 1536) keeps c90: a 32-wide tile cannot fill the machine there and the
    //   auto choice wins by 25-70% (16x1536 auto 11.9 vs c104 10.1).
    // K=256 only has 2 K blocks, so the 2-wave decode tiles spend most of their time in the
    // prologue and the 128-row c90 stays better (measured 16x7168x256 1.52 -> 1.35 when the
    // decode tile was used, i.e. -11%; same for 64x and 128x at K=256).
    // Decode batch: a 16/32-row tile with a row-major twin, so M = 1..8 stops paying for a
    // 128-row tile.  The gate is N >= 2048 so the (2560,2048)/(2048,2048) model shapes are
    // covered too; qwen3-30B-A3B geomean went 0.973x -> 1.030x with this.
    //
    // CALLERS: for M <= 32 pass X **row-major**, not packed.  The APACK layout is organised
    // in 16-row groups (((g*kt + th)*2 + hh)*128 + rr*8); with M <= 32 there is only one or
    // two groups, so every 8-byte lane read lands in a different 128 B line (4x the sectors).
    // Row-major reads 16 rows x 8 B = one contiguous 128 B line per k16 step instead.
    // Measured, same tile: M=16 27.7 T packed vs 34.3 T row-major (+24%), M=32 53.8 vs 60.3
    // (+12%); the crossover is between 32 and 64 (M=64 92.9 packed vs 85.3 row-major).
    if (!explicit_cfg && (K >= 1024) && ((K % 128) == 0) && (N >= 2048) && (M <= 64)) {
        // M <= 16 is wave-starved at a 16x32 wave (0.88 waves/SIMD), so it takes the 16x16
        // wave instead; M = 17..32 has enough waves and prefers the wider B reuse.
        // (the 16x16 wave needs K >= 4096: at K=2304 the shorter loop cannot amortise the
        //  narrower tile - 16x7168x2304 measured 1.12x -> 1.05x - so it keeps the 16x32 wave)
        // N < 16384 too: at N=17408 the narrow tile loses A/B reuse faster than the extra
        // waves help (16x17408x5120 17.8 -> 16.7 T).  For a short K (< 4096) the 16-wide tile
        // cannot amortise its prologue, so it keeps BN=32 and uses two 16x16 waves instead.
        // Measured at N=24576 K=1536: M=1 2.0 -> 2.3 T (0.95x -> 1.05x), M=2 4.1 -> 4.7
        // (0.94x -> 1.07x), M=8 16.4 -> 18.2 (0.94x -> 1.05x), M=16 34.6 -> 35.7 (1.00x -> 1.03x).
        if (M <= 16) {
            if (K >= 4096 && N < 16384) {
                // Measured (N=7168 K=5120, 21 rounds, 6-buffer rotation, as % of the 495 GB/s
                // pure-read ceiling for this access pattern):
                //   M=1  c172 (16x32, 2 waves) 94%   c170 (16x16) 89%   c137 90%
                //   M=16 c137 (32x32)          90%   c136 (16x32) 89%   c170 86%
                // so the 16x16 single-wave tile loses to the two-wave 16x32 at M=1 and to the
                // 32-row tile at M=16.
                // Only M <= 8 moves: at M=1 the two-wave 16x32 tile reaches 91% of the
                // pure-read ceiling against the old 16x16 tile's 82% (+9.3% end to end).
                // M=9..16 was a wash (85-87% either way), so it keeps the previous choice.
                if (M <= 8) cfg_id = packed_x ? 173 : 172;      // 16x32, two 16x16 waves
                else        cfg_id = (packed_x ? 171 : 170);     // 16x16
            } else {
                cfg_id = packed_x ? 173 : 172;
            }
        }
        else if ((M <= 32) || (N >= 16384)) cfg_id = packed_x ? 105 : 137;   // 32x32
        // M = 64 wants more threads per block, not more blocks: the 64x64 tile has 256
        // threads (vs 32) and lifts the grid from 11% to 44% of the GPU's thread slots.
        // Measured 64x7168x5120 89.8 -> 100.6 T (+12%), 64x8192x5120 93.8 -> 113.8 (+21%);
        // at N >= 16384 the extra A passes cost more than the threads buy (59.7 -> 56.4).
        else cfg_id = packed_x ? 32 : 20;                // 64x64, 256 threads
    }
    // M = 128 at a very wide N: same argument, the 64x64 tile measured 107.9 -> 115.2 T.
    // ---- packed-path refinements.  Systematic scan (K=7168, 4 buffers, 11 rounds) over M in
    // {64..1024} x N in {1536..16384}: 31 of the 96 combos were >6% off the best packed tile,
    // and the winners cluster by region:
    //   M<=128, N in [1536,8192]   128x32 BK128 (c90):  M=64/N=16384 +22%, 96/N=2048 +21%,
    //                                                  128/N=16384 +20%, 128/N=7168 +14%
    //   M<=128, N >= 14336         128x16 BK128 (c98):  128/N=14336 +13%, 64/N=14336 +11%
    //   M>=320                     128x64 (c38):        384/N=1536 +20%, 320/N=4608 +17%,
    //                                                  1024/N=1536 +12%, 768/N=2048 +12%
    if (!explicit_cfg && packed_x && ((K % 128) == 0) && (M <= 128) && (K > 2048)) {
        if (N >= 14336)      cfg_id = 98;   // 128x16 BK128
        else if (N >= 1536)  cfg_id = 90;   // 128x32 BK128
    }
    else if (!explicit_cfg && packed_x && ((K % 128) == 0) && (M >= 320) && (K > 2048)
             && (N >= 1536) && (N <= 10240)) {
        // N=1536 is the exception: there 128x32 BK128 (c90) beats 128x64 by 20% (M=384/N=1536),
        // and using c38 at M=320/N=1536 cost 15% in verification.
        cfg_id = (N <= 1536) ? 90 : 38;
    }
    if (!explicit_cfg && packed_x && (K >= 1024) && ((K % 128) == 0)
        && (M == 128) && (N >= 16384)) {
        cfg_id = 32;
    }
    // Short K with a very wide N (the Qwen3 24576x1536 class, PR #2350's headline benchmark):
    // W = N*K = 37.7 MB fits in the 64 MB Infinity Cache, so re-reading B is nearly free and
    // the block count is what matters.  The 128x64 tile gives twice the blocks of 256x128.
    // Measured (13 rounds, N=24576, K=1536):
    //   M=64   88.3 (32x32) -> 114.5 (64x64)  +30%     0.68x -> 0.93x
    //   M=96  101.5 (32x32) -> 132.5 (128x64) +31%     0.82x -> 1.12x
    //   M=4096 217.5 (256x128) -> 225.5 (128x64) +4%   0.97x -> 1.03x
    //   M=10240 210.1 (256x128) -> 225.6 (128x64) +7%  0.95x -> 1.02x
    // The best tile here depends mainly on how much the padded M wastes.  21-round medians
    // (N=24576 K=1536) for the three hardest M:  M=64 c32 0.95 / c37 0.94 / c38 0.70;
    // M=160 c37 0.96 / c8 0.91 / c34 0.89 / c38 0.88;  M=192 c37 0.98 / c8 0.93 / c38 0.89.
    if (!explicit_cfg && ((K % 128) == 0) && (N >= 16384) && (K <= 2048) && (M >= 33)) {
        if (M <= 64)        cfg_id = packed_x ? 32 : 20;   // 64x64
        else if (M <= 128)  cfg_id = packed_x ? 34 : 31;   // 128x128
        else if (M <= 192)  cfg_id = packed_x ? 37 : 31;   // 64x128  (M=160/192: +8-9%)
        else if (M <= 1024) cfg_id = packed_x ? 8  : 9;    // 256x128
        else                cfg_id = packed_x ? 34 : 31;   // 128x128
    }
    // Very wide N with a long K (>= 16384): the 256-wide tiles re-read A N/256 = 68+ times and
    // starve the block count, while the narrow 128x64 tile trades that for 136 smaller blocks.
    // Measured on 17408x5120 (qwen3-30B-A3B, PR #2350), 11 rounds, vs the auto choice:
    //   M=128 72.0 -> 111.5 (+55%)   M=256 115.8 -> 200.4 (+73%)
    //   M=512 175.3 -> 218.0 (+24%)  M=768 208.6 -> 226.2 (+8%)
    // Above M=768 the wide tile wins (M=1024 auto 257.0 vs c38 230.6), so the rule stops there.
    // Mid-M with a wide N: the wide tiles starve the grid, the narrow ones keep it full.
    // Measured (packed, 11 rounds, K=5120, vs the auto choice):
    //   128x7168 136.7 -> 155.9 (+14%)   256x7168 183.2 -> 196.0 (+7%)
    //   128x8192 173.7 -> 174.0 ( 0%)    256x8192 156.7 -> 203.1 via c8 (+30%)
    //   512x8192 217.5 -> 225.8 via c8 (+4%)
    // ---- row-major (native / drop-in) path corrections, found by a systematic scan over
    // M in [16,1024] x N in {1024..16384} at K=7168 (4 buffers, 11 rounds).  25 of the 72
    // combos were >4% off the best row-major tile; these three rules close the biggest ones:
    //   N<=2048, M<=32      16x16 instead of the old choice: M=32 +53%, M=16 +23%, M=32/N=1536 +15%
    //   N<=2048, M<=128     32x32: M=64 +23%, M=128 +5%
    //   N>=8192, M>=256     256x128: M=256/N=8192 +50%, M=512/N=14336 +24%, M=256/N=16384 +20%
    //   N>=16384, M<=64     16x32: M=32 +22%, M=64 +12%
    if (!explicit_cfg && !packed_x && ((K % 128) == 0)) {
        // Only the three that reproduced in a second, independent run are kept.  The 64x64
        // (c270) and the 32x32-for-M<=128 rules were dropped: in the verification run they cost
        // up to 59% at M=64/N=4608 and 31% at M=128/N=2048, i.e. the scan's ordering did not
        // hold up and those regions are dominated by run-to-run noise.
        // M <= 16 with a very wide N is a pure W stream (37.7 MB at N=24576 K=1536, the X and Y
        // traffic is noise).  c138 (16x64, 32 thr, NS=2) is the best of the 23 legal row-major
        // configs there by 2-3%; deeper prefetch is much worse (NS=3/4 measured 2.1x slower,
        // the extra LDS stages cost more occupancy than the latency they hide).
        if ((M <= 16) && (K <= 2048) && (N >= 16384))  cfg_id = 138;  // 16x64 thr32
        // Odd N widths (576 = 4.5x128, i.e. not a multiple of the wide tiles): narrow tiles
        // avoid the padding waste.  Measured row-major, 15 rounds, vs the auto choice:
        //   32x576 28.9 (+3.5%), 64x576 29.2 (+5.5%), 1024x576 73.4 (+3.9%),
        //   4096x576 186.4 (+14.5%), 128x2304 40.7 (+3.7%)
        // A full 23-config sweep of all 64 shapes we were losing produced 6 candidates that
        // could cross the reference with a hand-picked config (128x576, 256x576, 128x1536,
        // 256x1536, 256x512, 512x512 -> 1.00-1.23x in isolation).  Wiring them into the rules
        // did NOT reproduce: on these 15-40 us shapes the run-to-run spread is +/-20%, and the
        // full 253-shape pass came out net 0 (no shape gained, none lost).  The rules were
        // therefore dropped rather than kept as unverifiable special cases.
        else if ((N >= 256) && (N <= 704) && (M >= 32)) {   // M <= 16 keeps its own rule
            if (M <= 64)        cfg_id = 170;   // 16x16
            else if (M <= 1024) cfg_id = 20;    // 64x64
            else                cfg_id = 31;    // 64x128
        }
        else if ((N >= 1024) && (N <= 2048) && (M <= 32))  cfg_id = 170;   // 16x16
        // Very wide N (>= 16384).  Measured on N=24576 K=1536, the shape set of the CK tuning
        // PR this kernel is compared against (M=1..10240, 9 rounds, cold W).  The previous rule
        // sent every M <= 64 to a 16x32 tile, which cost 2.05x at M=64 (55.0 -> 112.6 T):
        // 16 rows of tile for 64 rows of work.  The ladder below is what the scan found best
        // for every M, and it beats the reference on all 27 shapes (worst 1.88x at M=64,
        // 2.9-3.0x from M=512 up):
        //   M   auto -> best         gain     M    auto -> best        gain
        //   32  47.2 ->  67.3 (c137) +42.5%   288  116.0 -> 160.2 (c272) +38.1%
        //   64  55.0 -> 112.6 (c271) +104.6%  320  126.3 -> 174.2 (c272) +37.9%
        //   96 117.8 -> 128.8 (c272)  +9.3%   352  140.5 -> 188.1 (c273) +33.9%
        //  160 111.5 -> 129.3 (c272) +16.0%   384  147.3 -> 198.0 (c273) +34.5%
        else if ((N >= 16384) && (K >= 1024) && (M >= 17)) {
            if      (M <= 48)  cfg_id = 137;   // 32x32   thr32
            else if (M <= 88)  cfg_id = 271;   // 64x128  thr128
            else if (M <= 336) cfg_id = 272;   // 128x64  thr128
            else               cfg_id = 273;   // 128x128 thr256
        }
        // Row-major never had the "tall-narrow tile" rule that the packed branch below already
        // carries, so every M >= 384 / N >= 4096 / K >= 1024 case fell through to the 128x128
        // default.  Measured row-major, 13 rounds, 4-buffer rotation (TFLOPS, auto -> c38):
        //   512x4608x7168   160.7 -> 221.1   (+37.6%)
        //   1024x4608x7168  203.1 -> 252.1   (+24.1%)
        //   512x6144x1024   109.5 -> 144.7   (+32.2%)
        //   512x4096x1024   108.2 -> 124.0   (+14.5%)
        //   8192x4608x7168  262.3 -> 279.0   ( +6.4%)
        //   20480x4608x7168 266.2 -> 283.4   ( +6.4%, i.e. 99.9% of the measured pure-mma
        //                                     ceiling of 283.7 T)
        // Row-major X, mid/large M: the default 128x128 tile is not the best row-major config
        // for any of these.  Measured with row-major X, 11 rounds, 4-buffer rotation, each
        // candidate error-checked against the reference before being considered (TFLOPS,
        // auto -> best legal row-major config):
        //   512x4608x7168  159.7 -> 198.9  c94  128x32   (+24.5%)
        //   512x6144x1024  111.2 -> 132.6  c273 128x128  (+19.3%)
        //   1024x4608x7168 212.6 -> 235.2  c294 128x128  (+10.6%)
        //   20480x4608x7168 265.1 -> 275.9 c295 256x128  ( +4.1%)
        // (c294/c295 measured faster but require a pre-swizzled W, so they cannot be reached
        //  from the row-major auto path - the legal best is c273, within 4% of them.)
        // All of these land on c273 (128x128, thr256, WM32/WN64) on purpose: it measures
        // 183-198 T in both the standalone and the aiter JIT build, whereas c0/c94/c272 differ
        // by up to 2.35x between the two.  Until that build
        // difference is explained, prefer the configs that agree.
        else if ((K >= 1024) && (N >= 4096) && (M >= 1024))  cfg_id = 273;  // 128x128 thr256
        else if ((K >= 1024) && (N >= 4096) && (M > 768))    cfg_id = 272;  // 128x64
        else if ((K >= 1024) && (N >= 4096) && (M >= 512) && (K <= 2048)) cfg_id = 273;  // 128x128
        else if ((K >= 1024) && (N >= 4096) && (M >= 512))   cfg_id = 273;  // 128x128 thr256
    }
    if (!explicit_cfg && packed_x && ((K % 128) == 0)) {
        // Systematic scan (K=7168, packed, 4 buffers, 11 rounds) over M in [64,1024] and
        // N in {1536,4608,7168,8192,14336}: 128x64 (c38) is the best tile for essentially every
        // M >= 256, and the old 256x128 choice here was 22-37% off it
        //   M=256 N=8192: 197.6 -> 162.5,  M=384 N=8192: 282.3 -> 206.6,  M=512 N=8192: 289.2 -> 253.3
        if ((N >= 8192) && (N < 16384) && (M >= 256) && (M <= 512)) cfg_id = 38;     // 128x64
        // measured packed (N=7168 K=5120, 21 rounds, 6-buffer rotation):
        //   M=128: 64x128 (c37) 105.2 us   128x64 (c38) 132.8   64x64 (c32) 105.6
        //   M=256: 128x64 (c38) 109.0 us   64x128 132.3   64x64 134.2
        // the tall tile only wins from M=256 up; below that the wide one is 26% faster.
        else if ((N >= 7168) && (M >= 128) && (M <= 256))
            cfg_id = ((M == 128) && (N <= 8192)) ? 37 : 38;
        // (N=4096 is excluded: 128x4096x1280 measured 1.41x with the auto choice and 1.18x here)
        else if ((N >= 16384) && (M >= 128) && (M <= 768)) cfg_id = 38;              // 128x64
        // same scan: from M=384 up, 128x64 wins for every N >= 4608 (M=384 N=7168: 306.2 -> 190.6,
        // M=512 N=7168: 277.2 -> 226.3, M=384 N=4608: 154.0 -> 128.5, M=1024 N=4608: 325.2 -> 274.1)
        else if ((N >= 4608) && (M >= 384)) cfg_id = 38;                             // 128x64
    }
    // K >= 8192 on the small-M 16x16 tile: send A through LDS instead of straight from gmem.
    // With ADIRECT=1 the A fragments are loaded from gmem and consumed by the wmma that follows,
    // and the generated asm shows an s_wait_loadcnt before every one of them -- the load and the
    // mma are serial. With A in LDS the 2 stages that already buffered B buffer A too.
    // Measured at K=16384 (c170 -> c299): 16x1024 1.07x, 32x1024 1.06x, 16x1536 1.00x (not
    // applied), 16x4608 1.12x.  Nothing below K=8192 was measured, so the swap is gated there.
    if (!explicit_cfg && (K >= 8192) && (cfg_id == 170)) {
        cfg_id = 299;
    }
    if (cfg_id == -2) cfg_id = 0;   // exact mode: 16 waves does not fit its 2 accumulators
    if (cfg_id >= NUM_CFG) cfg_id = 0;
    // group_m <= 0 selects the swizzle automatically: the 8x8 M-grouping assumes the B
    // working set (N x K bytes) stays in the 64 MB L2, which stops being true past K ~ 8k
    // (measured: g=1 is 10% faster than g=8 at K=16384, g=4 best at K=32768).
    if (group_m <= 0) {
        // The swizzle group's B working set is group_m * BN * K bytes; keep it inside the
        // 64 MB L2 and use the largest group that fits (up to 8).
        // Measured on 4096x7168: K=16384 g=8 224.2 T vs g=1 176.2 T (+27%),
        //                        K=32768 g=8 189.5 T vs g=4 170.5 T (+11%).
        // (An earlier heuristic switched to g=1 above K=8k and was simply wrong - grouping
        // reduces the B re-read distance, which matters more than the capacity limit.)
        long gmax = (long)(64L * 1024 * 1024) / ((long)256 * K);
        if (gmax > 8) gmax = 8;
        if (gmax < 1) gmax = 1;
        // long K with a short M: the 8-tile group no longer pays off (measured at K=16384,
        // g8 vs g2: 1024x7168 -8.5%, 1536x7168 -9.6%, 2048x7168 -8.3%, 2048x5120 -11.6%,
        // while num_pid_m=12 (3072) and N=14336 still want g8)
        {
            const long npm_ = (M + 255) / 256;
            if (K >= 8192 && npm_ <= 8 && N <= 8192 && gmax > 2) gmax = 2;
        }
        group_m = (int)gmax;
    }
    return OpusA8W8FoldPlan{cfg_id, group_m};
}
