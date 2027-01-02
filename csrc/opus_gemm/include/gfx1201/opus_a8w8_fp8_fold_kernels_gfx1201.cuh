// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// FP8 (e4m3) blockwise GEMM for RDNA4 (gfx1201/gfx1200): tile traits, the wmma kernel
// template, the split-K reduce kernels and the 80 tile configurations with their explicit
// instantiations.
//
// This plays the role that include/gfx1250/opus_gemm_traits_a16w16_gfx1250.cuh +
// opus_gemm_pipeline_a16w16_4wave_compute_gfx1250.cuh play for gfx1250: the device-visible
// half.  The .cu beside it is only the host router.
#pragma once

// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// FP8 (e4m3) blockwise-scaled GEMM for RDNA4 (gfx1201 / gfx1200), written on OPUS.
//
//   Y[M, N] = X[M, K] @ W[N, K]^T
//
// with DeepSeek-style blockwise quantisation:
//   X       : fp8_e4m3, row-major [M, K]
//   x_scale : fp32 [M, K/128]        one scale per (token, 128-k block)
//   W       : fp8_e4m3, row-major [N, K]
//   w_scale : fp32 [N/128, K/128]    one scale per (128-n, 128-k block)
//
// Hardware notes (gfx1201, Navi 48):
//   * wave32, wmma-128b: v_wmma_f32_16x16x16_fp8_fp8 (K = 16 per instruction)
//   * 64 KB LDS per CU, no vmem-to-lds async copy -> global->LDS goes through VGPRs
//   * blockwise scaling needs a second (running total) accumulator per wave
//
// Two-pass convention: the device pass sees opus.hpp and defines the kernel, the host
// pass defines an empty stub with the same signature plus the extern "C" launcher, so
// the .so can be driven from Python through ctypes (no torch/pybind headers needed).

#include "opus/opus.hpp"
#include "opus/hip_minimal.hpp"
#include <algorithm>

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1200__))
#define BS_GEMM_GFX12 1
#else
#define BS_GEMM_GFX12 0
#endif

namespace bs_gemm {

using namespace opus;

using wmma_fp8 = wmma<fp8_t, fp8_t, fp32_t, 16, 16, 16>;

// ---------------------------------------------------------------------------
// Tile configuration: everything below collapses to compile-time constants.
// ---------------------------------------------------------------------------
template<int BM_, int BN_, int BK_, int THREADS_, int WM_, int WN_, int PF_ = 1, int NS_ = 2,
         int PAD_ = 8, int TAIL_ = 0, int ADIRECT_ = 0, int APACK_ = 0,
         int EPI_V_ = 0, int BPACK_ = 0>
struct cfg {
    static constexpr int PAD = PAD_;   // 8-byte pad per k8 slab: conflict-free stores, no XOR
    static constexpr int TAIL = TAIL_;
    // 1: the A fragments are read straight from gmem (lane l needs row base+(l&15), the two
    // half-waves split each 64 B row slice, so a cache line is fully used).  A then never
    // touches LDS: -16 KB of stores and -32 KB of reads per K block.  Measured +2.4..3.9%.
    // B must stay in LDS - it is shared by MW waves, and reading it from gmem 8x is 3x slower.
    static constexpr int ADIRECT = ADIRECT_;
    // 1: X arrives in the fragment-ordered layout [16-row group][k16 step][half][row][8B]
    //    (free to produce in the quantise/fold pass).  A 32-lane A read then touches 4
    //    sectors instead of 16: measured +0.8% at 4096x7168 and +4.4% at 8192^3.
    static constexpr int APACK = APACK_;
    // EPI_V: transpose each 16x16 fragment through LDS so a lane writes 16 contiguous bytes
    // instead of 8 scattered 2-byte values (the direct store costs 45-87% on mid shapes).
    static constexpr int EPI_V = EPI_V_;
    // 1: W arrives pre-swizzled as [K/BK][N][BK] (BK-major).  One K block of BN rows is then
    //    BN*BK CONTIGUOUS bytes, so the existing staging mapping (lane = row, 16 B per lane)
    //    turns the whole warp into one linear 512-byte run instead of THREADS/(BK/16) streams
    //    7168 B apart.  Measured on a 469 MB cold buffer: 58 GB/s -> 528 GB/s.  The pack is a
    //    one-off pass over W at load time (aiter's shuffle_weight pattern), never per call.
    static constexpr int BPACK = BPACK_;
    static constexpr int NSTAGE = NS_;   // LDS stages; >=3 lets the store retire before it is read
    static constexpr int PF = PF_;   // k16 steps whose fragments are preloaded together
    static constexpr int BM = BM_;
    static constexpr int BN = BN_;
    static constexpr int BK = BK_;
    static constexpr int THREADS = THREADS_;
    static constexpr int WM = WM_;
    static constexpr int WN = WN_;

    static constexpr int MW = BM / WM;  // waves along M
    static constexpr int NW = BN / WN;  // waves along N
    static_assert(MW * NW * 32 == THREADS, "wave tiling must cover the block tile");

    static constexpr int NM = WM / 16;   // 16x16 c-fragments per wave along M
    static constexpr int NN = WN / 16;   // ... and along N
    static constexpr int K16 = BK / 16;  // wmma steps per K block

    static constexpr int K8 = BK / 8;
    static constexpr int TILE_A = ADIRECT ? 0 : K8 * (BM * 8 + PAD);
    static constexpr int TILE_B = K8 * (BN * 8 + PAD);
    static constexpr int STAGE = TILE_A + TILE_B;
    static constexpr int LDS = NSTAGE * STAGE;
    static_assert(LDS <= 65536, "stages must fit in 64 KB LDS");

    // gmem -> VGPR staging
    static constexpr int CHUNK = 16;              // bytes per 16 B chunk = 16 fp8
    static constexpr int CHUNKS = BK / CHUNK;     // 16 B chunks per row
    static constexpr int RPR = THREADS / CHUNKS;    // rows covered per round
    static constexpr int ROUNDS_A = BM / RPR;       // rounds for a BM x BK tile
    static constexpr int ROUNDS_B = BN / RPR;       // rounds for a BN x BK tile
    static_assert(BM % RPR == 0 && BN % RPR == 0, "row split");

    // how many BK blocks make up one 128-wide scale block
    // The fold path bakes the scales into the fp8 data, so BK no longer has to divide the
    // 128-wide scale block; BK == 256 is allowed for it (two scale blocks per K block).
    static_assert(128 % BK == 0 || BK == 256, "BK must divide the 128 scale block");
};

// LDS layout of one operand tile: [k8][row][8 fp8], row XOR-swizzled by k8.
//   * a wmma A/B fragment is 8 contiguous K elements of one row -> one ds_read_b64
//   * the XOR keeps the 16-lane read phases and the store phases conflict free
// LDS layout: [k8][row][8 fp8] with an 8-byte pad per k8 slab.
//   * the pad makes the *store* pattern (8 lanes writing 8 consecutive rows at two k8
//     slabs each) bank-conflict free without any XOR - (516*kc + 2*row) mod 32 stays
//     spread, and it keeps the address affine in (k8, row);
//   * reads keep the 16-lane phase on 32 distinct banks as before.
// Affine addressing matters far more than it looks: on gfx1201 a VALU op next to a
// wmma costs ~22% of the wmma throughput (measured), while an LDS op costs ~0%.
template<int ROWS, int PAD>
OPUS_D constexpr int lds_stride() { return ROWS * 8 + PAD; }
template<int ROWS, int PAD>
OPUS_D constexpr int lds_off(int k8, int row) {
    return k8 * lds_stride<ROWS, PAD>() + row * 8;
}

// ---------------------------------------------------------------------------
template<typename TD, int BM_, int BN_, int BK_, int THREADS_, int WM_, int WN_, int PF_, int NS_, int PAD_, int TAIL_, int ADIRECT_, int APACK_, int EPI_V_, int BPACK_ = 0, int FIX_ = 0>
__global__ void __launch_bounds__(THREADS_, 1)
gemm_kernel(const fp8_t* __restrict__ X,
            const fp8_t* __restrict__ W,
            const fp32_t* __restrict__ XS,
            const fp32_t* __restrict__ WS,
            TD* __restrict__ Y,
            int M, int N, int K,
            int num_pid_m, int num_pid_n, int group_m, int kb_per, int out_mode,
            void* __restrict__ Yfinal)
{
#if BS_GEMM_GFX12
    using C = cfg<BM_, BN_, BK_, THREADS_, WM_, WN_, PF_, NS_, PAD_, TAIL_, ADIRECT_, APACK_, EPI_V_, BPACK_>;
    using v_a_t = vector_t<fp8_t, 8>;
    using v_c_t = vector_t<fp32_t, 8>;

    extern __shared__ char smem[];
    constexpr int EPI_NW = (BM_ / WM_) * (BN_ / WN_);
    __shared__ float epi_buf[EPI_V_ ? EPI_NW : 1][256];

    const int tid = thread_id_x();
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave % C::MW;
    const int wn = wave / C::MW;

    // ---- block index swizzle: group_m x group_m clusters for L2 reuse
    const int pid = block_id_x();
    int pid_m, pid_n;
    {
        const int num_in_group = group_m * num_pid_n;
        const int group_id = pid / num_in_group;
        const int first_m = group_id * group_m;
        int gsize = num_pid_m - first_m;
        if (gsize > group_m) gsize = group_m;
        const int rem = pid - group_id * num_in_group;
        pid_m = first_m + (rem % gsize);
        pid_n = rem / gsize;
    }
    const int m0 = pid_m * BM_;
    const int n0 = pid_n * BN_;
    const int ks_all = (K + C::BK - 1) / C::BK;
    const int ks = ks_all;                       // total K blocks (used for the scale index)
    // split-K: gridDim.y > 1 means each block handles one contiguous slice of the K blocks
    const int split = (int)__builtin_amdgcn_workgroup_id_y();  // split-K index
    const int kstart = (kb_per > 0) ? split * kb_per : 0;
    const int kend = (kb_per > 0) ? ((kstart + kb_per < ks) ? kstart + kb_per : ks) : ks;
    // w_scale block row: one scale per 128 columns, and WN_ == 128, so the N-wave index
    // (wn) picks which of them this wave needs.  Using n0 alone is only correct for BN==128.
    // clamp to the last valid w_scale block: with N < BN the upper N-wave would otherwise
    // index past the end of WS (out-of-bounds read -> garbage or a memory fault on
    // 128x128 / 256x128 with split-K)
    const int wblk_max = ((N + 127) >> 7) - 1;
    int w_blk = (n0 + wn * WN_) >> 7;
    if (w_blk > wblk_max) w_blk = wblk_max;

    auto gA = make_gmem(X);
    auto gB = make_gmem(W);

    // ---- gmem -> VGPR staging
    const int row_l = tid / C::CHUNKS;  // row within the round
    const int kc = tid % C::CHUNKS;     // 16 B chunk index within BK
    const int k0c = kc * C::CHUNK;

    i32x4_t rA[C::ROUNDS_A], rB[C::ROUNDS_B];

    // `partial` is true only for the final K block when K is not a multiple of BK: the
    // elements past K are zero-filled so the mma adds nothing for them.
    auto load_a = [&](int kb) {
        if constexpr (C::ADIRECT) return;
        #pragma unroll
        for (int r = 0; r < C::ROUNDS_A; r++) {
            int rr = m0 + r * C::RPR + row_l;
            if (rr > M - 1) rr = M - 1;  // padded rows re-read row M-1 (never stored)
            if constexpr (C::TAIL) {
                if (kb * C::BK + k0c + C::CHUNK > K) { rA[r] = i32x4_t{0, 0, 0, 0}; continue; }
            }
            rA[r] = __builtin_bit_cast(i32x4_t, gA.template load<16>((long)rr * K + kb * C::BK + k0c));
        }
    };
    auto load_b = [&](int kb) {
        #pragma unroll
        for (int r = 0; r < C::ROUNDS_B; r++) {
            int rr = n0 + r * C::RPR + row_l;
            if constexpr (C::TAIL) {
                if (rr > N - 1) rr = N - 1;   // masked in the epilogue
                if (kb * C::BK + k0c + C::CHUNK > K) { rB[r] = i32x4_t{0, 0, 0, 0}; continue; }
            }
            // BPACK: W is [K/BK][N][BK], so consecutive rows are BK apart and the warp's lane
            // mapping (lane = row, 16 B per lane) reads one contiguous run per K block.
            const long boff = C::BPACK ? (((long)kb * N + rr) * C::BK + k0c)
                                       : ((long)rr * K + kb * C::BK + k0c);
            rB[r] = __builtin_bit_cast(i32x4_t, gB.template load<16>(boff));
        }
    };
    auto store_ab = [&](int stage) {
        char* sA = smem + stage * C::STAGE;
        char* sB = sA + C::TILE_A;
        const int k8 = kc * (C::CHUNK / 8);
        constexpr int KPAIR_A = lds_stride<BM_, C::PAD>();  // k8 / k8+1 slabs are one stride apart
        constexpr int KPAIR_B = lds_stride<BN_, C::PAD>();
        if constexpr (!C::ADIRECT) {
            #pragma unroll
            for (int r = 0; r < C::ROUNDS_A; r++) {
                const int rr = r * C::RPR + row_l;
                char* pa = sA + lds_off<BM_, C::PAD>(k8, rr);
                *reinterpret_cast<i32x2_t*>(pa) = i32x2_t{rA[r][0], rA[r][1]};
                *reinterpret_cast<i32x2_t*>(pa + KPAIR_A) = i32x2_t{rA[r][2], rA[r][3]};
            }
        }
        #pragma unroll
        for (int r = 0; r < C::ROUNDS_B; r++) {
            const int rr = r * C::RPR + row_l;
            char* pb = sB + lds_off<BN_, C::PAD>(k8, rr);
            *reinterpret_cast<i32x2_t*>(pb) = i32x2_t{rB[r][0], rB[r][1]};
            *reinterpret_cast<i32x2_t*>(pb + KPAIR_B) = i32x2_t{rB[r][2], rB[r][3]};
        }
    };
    auto lds_read_a = [&](const char* base, int k8, int row) {
        return __builtin_bit_cast(v_a_t, *reinterpret_cast<const i32x2_t*>(base + lds_off<BM_, C::PAD>(k8, row)));
    };
    auto lds_read_b = [&](const char* base, int k8, int row) {
        return __builtin_bit_cast(v_a_t, *reinterpret_cast<const i32x2_t*>(base + lds_off<BN_, C::PAD>(k8, row)));
    };
    // With NSTAGE >= 3 the tile stored in this iteration is only read NSTAGE-1
    // iterations later, so the fence does not have to drain the stores that were
    // just issued - lgkmcnt(4) leaves one iteration's worth of stores in flight and
    // the next iteration's fence covers them.  This removes the store-latency stall
    // that costs ~39% with a fully draining fence.
    // WARNING (measured, not fixed): every NSTAGE >= 3 configuration returns 8.2e-02 relative
    // error except c63 (128x64, 128 threads, PF=2); c63 itself is verified correct on the
    // shapes MID_128 routes to it.  Isolated so far: it is not the lgkmcnt allowance (setting
    // it to 0 does not help), not the PF=2 + NSTAGE=3 combination (64x128 with both still
    // fails), and not store/load reordering (a memory clobber between them does not help).
    // Do not add NSTAGE > 2 configs without re-verifying numerics; the ring logic in the loop
    // reads correct on paper, so the cause is probably in the prologue's stage placement.
    constexpr int LGKM = (C::NSTAGE >= 3) ? 4 : 0;
    auto lds_fence = []() { asm volatile("s_waitcnt lgkmcnt(%0)" :: "n"(LGKM) : "memory"); };

    // ---- accumulators
    v_c_t c_acc[C::NM][C::NN];
    #pragma unroll
    for (int sm = 0; sm < C::NM; sm++) {
        #pragma unroll
        for (int ns = 0; ns < C::NN; ns++) c_acc[sm][ns] = v_c_t{};
    }

    const bool atomic_out = (out_mode == 3);
    const bool out_mode_is3 = (out_mode == 3);
    (void)out_mode_is3;
    const int k8_lane = lane >> 4;          // 0/1: half of the K=16 fragment
    const int lane_m = lane & 15;           // element index within a 16-wide tile
    const int c_row_grp = (lane >> 4) * 8;  // C rows owned by this lane in a 16-row tile
    // ADIRECT reads A straight from gmem; when M is not a multiple of BM the padded rows
    // would read past the end of A, so clamp once here (the epilogue never stores them)
    int row_direct[C::NM];
    #pragma unroll
    for (int sm = 0; sm < C::NM; sm++) {
        int r = m0 + wm * WM_ + sm * 16 + lane_m;
        row_direct[sm] = (r > M - 1) ? (M - 1) : r;
    }

    wmma_fp8 mma;

    #pragma unroll
    for (int t = 0; t < C::NSTAGE - 1; t++) {
        load_a(kstart + t);
        load_b(kstart + t);
        store_ab(t);
    }
    load_a(kstart + C::NSTAGE - 1);  // the next tile waits in registers
    load_b(kstart + C::NSTAGE - 1);
    lds_fence();
    sync_threads();

    // Byte offset of this wave's A fragment for K block `kstart`, step 0.  Each k16 step
    // advances the packed layout by one 16-element slot = 256 B, so the loop body needs no
    // multiply at all (it was (g*kt + th)*2*128 before, re-evaluated per load).
    long a_off[C::NM];
    if constexpr (C::APACK) {
        const long rg_max = (long)(M + 15) / 16 - 1;
        const long kt = (long)K / 16;
        const long th0 = (long)kstart * (C::BK / 16);
        long rg = (long)(m0 + wm * WM_ + 0 * 16) / 16;
        if (rg > rg_max) rg = rg_max;
        const int hh = lane >> 4;
        const int rr = lane_m;
        #pragma unroll
        for (int sm = 0; sm < C::NM; sm++) {
            long g = rg + sm;
            if (g > rg_max) g = rg_max;
            a_off[sm] = ((g * kt + th0) * 2 + hh) * 128 + rr * 8;
        }
    }

    const long KB_STEP = (long)(C::BK / 16) * 256;   // one K block = BK/16 slots of 256 B
    long kb_off = 0;
    if constexpr (C::ADIRECT && !C::APACK) {
        // base offset of this lane's A fragment; the k16 steps add a compile-time
        // constant on top, which the compiler folds into the load immediate offset.
        #pragma unroll
        for (int sm = 0; sm < C::NM; sm++)
            a_off[sm] = (long)row_direct[sm] * K + 8 * k8_lane + (long)kstart * C::BK;
    }

    int stage = 0;
    for (int kb = kstart; kb < kend; kb++) {
        const int nkb = kb + C::NSTAGE - 1;   // tile currently held in registers

        const char* sA = smem + stage * C::STAGE;
        const char* sB = sA + C::TILE_A;

        // PREFETCH_STEPS k16 steps are loaded into registers before their mma are issued,
        // which decouples the LDS reads from the (long latency) matrix pipe.
        constexpr int PS = C::PF;
        static_assert(C::K16 % PS == 0);
        #pragma unroll
        for (int t0 = 0; t0 < C::K16; t0 += PS) {
            v_a_t a[PS][C::NM];
            v_a_t b[PS][C::NN];
            #pragma unroll
            for (int p = 0; p < PS; p++) {
                const int k8 = (t0 + p) * 2 + k8_lane;
                const int sm0 = 0;
                if constexpr (C::APACK) {
                    // 32 lanes read one contiguous 256 B block: lanes 0-15 the low halves of
                    // the 16 rows, lanes 16-31 the high halves -> 4 sectors instead of 16.
                    // a_off[sm] was built once per block (see below): it already contains the
                    // group base, the K block and the lane's row/half, so a step is one add.
                    #pragma unroll
                    for (int sm = 0; sm < C::NM; sm++) {
                        const long off = a_off[sm] + kb_off + (long)(t0 + p) * 256;
                        a[p][sm] = __builtin_bit_cast(v_a_t, gA.template load<8>(off));
                    }
                } else if constexpr (C::ADIRECT) {
                    #pragma unroll
                    for (int sm = 0; sm < C::NM; sm++) {
                        const long off = a_off[sm] + (t0 + p) * 16;
                        a[p][sm] = __builtin_bit_cast(v_a_t, gA.template load<8>(off));
                    }
                } else {
                    #pragma unroll
                    for (int sm = 0; sm < C::NM; sm++) a[p][sm] = lds_read_a(sA, k8, wm * WM_ + sm * 16 + lane_m);
                }
                // express the B fragment pairs as "base + 0" and "base + 128" so the
                // AMDGPU DAG combine can fold them into one ds_load_2addr_stride64_b64
                if constexpr (C::NN >= 2) {
                    #pragma unroll
                    for (int np = 0; np < C::NN / 2; np++) {
                        const int off_b = lds_off<BN_, C::PAD>(k8, wn * WN_ + np * 32 + lane_m);
                        const char* pb = sB + off_b;
                        b[p][2 * np]     = __builtin_bit_cast(v_a_t, *reinterpret_cast<const i32x2_t*>(pb));
                        b[p][2 * np + 1] = __builtin_bit_cast(v_a_t, *reinterpret_cast<const i32x2_t*>(pb + 128));
                    }
                } else {
                    // NN == 1: a 16-wide wave tile has a single B fragment, nothing to pair
                    const int off_b = lds_off<BN_, C::PAD>(k8, wn * WN_ + lane_m);
                    b[p][0] = __builtin_bit_cast(v_a_t, *reinterpret_cast<const i32x2_t*>(sB + off_b));
                }
            }
            // ns outer, sm inner: each mma touches a(2) + b(2) + the 8-register
            // accumulator, so issuing all NN fragments that share one `b` back to back
            // keeps the operand reuse local.  Measured +0.6..0.9% over sm-outer.
            #pragma unroll
            for (int p = 0; p < PS; p++) {
                #pragma unroll
                for (int ns = 0; ns < C::NN; ns++) {
                    #pragma unroll
                    for (int sm = 0; sm < C::NM; sm++) {
                        c_acc[sm][ns] = mma(a[p][sm], b[p][ns], c_acc[sm][ns]);
                    }
                }
            }
        }

        // the buffer being consumed is `stage`, so the next tile goes to the other one.
        // (using kb % NSTAGE here breaks as soon as a split-K slice starts on an odd K block)
        // The tile in registers (nkb = kb + NSTAGE - 1) is consumed NSTAGE-1 iterations from
        // now, when `stage` will be (stage + NSTAGE - 1) % NSTAGE, so that slot is where it has
        // to land.  (stage + 1) % NSTAGE only coincides for NSTAGE == 2.
        if (nkb < ks) store_ab((stage + C::NSTAGE - 1) % C::NSTAGE);
        if (nkb + 1 < ks) {
            load_a(nkb + 1);
            load_b(nkb + 1);
        }
        lds_fence();
        sync_threads();
        stage = (stage + 1) % C::NSTAGE;
        kb_off += KB_STEP;
          if constexpr (C::ADIRECT && !C::APACK) {
              #pragma unroll
              for (int sm = 0; sm < C::NM; sm++) a_off[sm] += C::BK;
          }
    }

    // ---- epilogue
    // split-K writes one slice per split; the offset is applied once to the base pointer
    // (applying it per element costs ~3%; it is also needed for typed partial buffers,
    // which used to be overwritten by every split)
    const long slice_off = (kb_per > 0) ? (long)split * M * N : 0L;
    // NOT __restrict__: out_base and out_base_f alias the same buffer, and marking both
    // restrict is undefined behaviour (the compiler may reorder or drop stores)
    TD* out_base = Y + slice_off;
    float* out_base_f = (float*)Y + slice_off;
    // In-kernel split-K fixup (out_mode == 5): the last block of each output tile sums the
    // fp32 partials and writes the bf16 result, so no separate reduce kernel is launched.
    // Workspace Y: [nsplit][M][N] fp32 partials followed by one int counter per tile.
    // Only the float instantiation carries it: adding this code to the bf16/fp16 kernels
    // was measured to cost 8-18% on shapes that never use split-K.
    auto do_fixup = [&]() {
        // In-kernel split-K fixup (out_mode == 5): the last block of each output tile sums the
        // fp32 partials and writes the bf16 result, so no separate reduce kernel is launched.
        // Workspace Y: [nsplit][M][N] fp32 partials followed by one int counter per tile.
        if constexpr (std::is_same_v<TD, float> && FIX_) if (out_mode == 5) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            const int nsplit = (int)grid_size_y();
            int* cnt = (int*)((char*)Y + (long)nsplit * M * N * 4);
            int* last_s = (int*)smem;   // the K-loop's LDS is free by now; keep it off the
                                        // static shared area (4 extra bytes of static LDS was
                                        // measured to collapse occupancy by 4x)
            if (tid == 0)
                *last_s = (int)(__atomic_fetch_add(&cnt[pid], 1u, __ATOMIC_RELAXED) ==
                                (unsigned)(nsplit - 1));
            __builtin_amdgcn_s_barrier();
            if (*last_s) {
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                const float* part = (const float*)Y;
                bf16_t* yout = (bf16_t*)Yfinal;
                const long mn = (long)M * N;
                constexpr int VQ = 8;
                const int nq = BN_ / VQ;
                for (int idx = tid; idx < BM_ * nq; idx += THREADS_) {
                    const int r = idx / nq;
                    const int cq = idx - r * nq;
                    const int mrow = m0 + r;
                    const int n = n0 + cq * VQ;
                    if (mrow < M && n + VQ <= N) {
                        const long off = (long)mrow * N + n;
                        float s[VQ];
                        #pragma unroll
                        for (int i = 0; i < VQ; i++) s[i] = part[off + i];
                        for (int sp = 1; sp < nsplit; sp++) {
                            const long so = (long)sp * mn + off;
                            #pragma unroll
                            for (int i = 0; i < VQ; i++) s[i] += part[so + i];
                        }
                        bf16_t* d = yout + off;
                        #pragma unroll
                        for (int i = 0; i < VQ; i++) d[i] = cast<bf16_t>(s[i]);
                    }
                }
                __builtin_amdgcn_s_barrier();
                if (tid == 0) cnt[pid] = 0;
            }
        }
    };
    if constexpr (C::EPI_V && !C::TAIL) {
        float* st = epi_buf[wave];
        const int hr = lane >> 1;          // fragment row this lane writes
        const int hc = (lane & 1) * 8;     // which half of the 16 columns
        #pragma unroll
        for (int sm = 0; sm < C::NM; sm++) {
            #pragma unroll
            for (int ns = 0; ns < C::NN; ns++) {
                #pragma unroll
                for (int j = 0; j < 8; j++) st[(c_row_grp + j) * 16 + lane_m] = c_acc[sm][ns][j];
                sync_threads();
                const float* p = &st[hr * 16 + hc];
                const int m = m0 + wm * WM_ + sm * 16 + hr;
                const int n = n0 + wn * WN_ + ns * 16 + hc;
                if (m < M && n + 7 < N) {
                    const long off = (long)m * N + n;
                    if constexpr (std::is_same_v<TD, bf16_t> || std::is_same_v<TD, fp16_t>) {
                        i32x4_t o;
                        #pragma unroll
                        for (int e = 0; e < 4; e++) {
                            unsigned lo = (unsigned)__builtin_bit_cast(unsigned short, cast<TD>(p[2*e]));
                            unsigned hi = (unsigned)__builtin_bit_cast(unsigned short, cast<TD>(p[2*e+1]));
                            o[e] = (int)(lo | (hi << 16));
                        }
                        *reinterpret_cast<i32x4_t*>(out_base + off) = o;
                    } else {
                        i32x4_t a, b;
                        #pragma unroll
                        for (int e = 0; e < 4; e++) {
                            a[e] = __builtin_bit_cast(int, p[e]);
                            b[e] = __builtin_bit_cast(int, p[e + 4]);
                        }
                        *reinterpret_cast<i32x4_t*>(out_base + off) = a;
                        *reinterpret_cast<i32x4_t*>(out_base + off + 4) = b;
                    }
                }
                sync_threads();
            }
        }
        do_fixup();
        return;
    }
    #pragma unroll
    for (int sm = 0; sm < C::NM; sm++) {
        #pragma unroll
        for (int ns = 0; ns < C::NN; ns++) {
            const int n = n0 + wn * WN_ + ns * 16 + lane_m;
            // the 8 j values are consecutive rows of one column, so the address is a walking
            // pointer instead of 8 separate 64-bit multiply-adds
            const int mrow = m0 + wm * WM_ + sm * 16 + c_row_grp;
            long off = (long)mrow * N + n;
            const bool n_ok = (!C::TAIL) || (n < N);
            #pragma unroll
            for (int j = 0; j < 8; j++, off += N) {
                if ((mrow + j) < M && n_ok) {
                    const float v = c_acc[sm][ns][j];
                    if (atomic_out) {
                        out_base_f[off] = v;
                    } else if constexpr (std::is_same_v<TD, bf16_t>)
                        out_base[off] = cast<bf16_t>(v);
                    else if constexpr (std::is_same_v<TD, fp16_t>)
                        out_base[off] = cast<fp16_t>(v);
                    else
                        out_base[off] = v;
                }
            }
        }
    }
      do_fixup();
#endif
}

// ---------------------------------------------------------------- fold
// Bake a per-block fp32 scale into fp8 data, in one pass.
//
// The pure-torch version of this (mul in fp32 into a scratch buffer, then copy to fp8) moves
// about 9x the minimum traffic: it materialises an fp32 temporary of the whole tensor, reads
// it twice more, and the range check adds two full reductions.  Measured on 16384x7168:
// 10338 us with the check, 3708 us without, against a 373 us memory bound.
//
// This kernel is a single pass: read fp8, scale in registers, write fp8.  The range check is
// folded in as one amax over the block (v_cvt_pk_fp8_f32 saturates, so clipping would
// otherwise be silent).
//
//   t    : [rows, K] fp8
//   s    : [rows / blk_rows, K / blk] fp32   (blk_rows = 1 for activations, 128 for weights)
//   o    : [rows, K] fp8
//   amax : optional [gridDim.x] floats; each workgroup writes its own partial max
template<typename TD>
__global__ void __launch_bounds__(256) fold_kernel(const fp8_t* __restrict__ t,
                                                   const fp32_t* __restrict__ s,
                                                   TD* __restrict__ o, long nvec, int vpr,
                                                   int vk, int blk, int blk_rows, int nblk_k,
                                                   float* __restrict__ amax,
                                                   long grid_blocks, int threads)
{
#if BS_GEMM_GFX12
    // Grid geometry comes in as arguments: this module is built in RTC mode, where
    // __builtin_amdgcn_grid_size_x() does not report the launch geometry and the grid-stride
    // loop silently stopped after one iteration (16384x7168 folded only 5% of its elements).
    const long stride = (long)threads * grid_blocks;
    long i = (long)__builtin_amdgcn_workgroup_id_x() * (long)__builtin_amdgcn_workgroup_size_x()
             + (long)__builtin_amdgcn_workitem_id_x();
    float local_max = 0.0f;
    for (; i < nvec; i += stride) {
        const long row = i / vpr;
        const int kv = (int)(i - row * vpr);
        const int kb = (kv * vk) / blk;
        const float sc = s[(row / blk_rows) * nblk_k + kb];
        const fp8_t* src = t + i * vk;
        fp8_t* dst = o + i * vk;
        // Scalar per element on purpose: the packed cvt builtins take the 16-byte group with
        // a lane order that did not match this layout (elements 0..3 folded correctly, 4..15
        // did not).  The kernel is memory bound, so a scalar loop costs nothing measurable.
        #pragma unroll
        for (int e = 0; e < 16; e++) {
            const float f = cast<float>(src[e]) * sc;
            local_max = fmaxf(local_max, fabsf(f));
            dst[e] = cast<fp8_t>(f);
        }
    }
    if (amax) {
        // The module is built in RTC mode (no HIP runtime, so no atomicMax): each workgroup
        // writes one partial max and the caller reduces the small (<= 4096 float) buffer.
        __shared__ float sm[256];
        const int th = (int)__builtin_amdgcn_workitem_id_x();
        sm[th] = local_max;
        sync_threads();
        for (int w = 128; w > 0; w >>= 1) {
            if (th < w) sm[th] = fmaxf(sm[th], sm[th + w]);
            sync_threads();
        }
        if (th == 0) amax[(long)__builtin_amdgcn_workgroup_id_x()] = sm[0];
    }
#endif
}

// ---------------------------------------------------------------- instances
// 0: best found on gfx1201 for large M/N/K (16 waves, wave tile 16x64, BK=64)
// 1: BK=128, wave tile 32x32      (bigger K step, 64 KB LDS -> 1 block/CU)
// 2: BK=128, wave tile 16x64
// 3: BK=64, 8 waves, wave tile 32x64 (256 threads)
// ---- exact DeepSeek blockwise scaling (two fp32 accumulators) ----
// 0: 16x128 waves, 128x128 tile, BN=128   (exact semantics, default)
// 1: 16x64  waves, 128x128 tile, BN=128   (reference)
// ---- MXFP8 / E8M0 folded (scale baked into the fp8 data, one accumulator) ----
// 2: 32x128 waves, 128x128, BN=128
// 3: 32x128 waves, 128x256, BM=128        <- best for M >= 256
// 4: 32x128 waves,  64x256, BM=64         <- best for M <= 192 (serving / small batch)
using c0 = cfg<128, 128, 64, 256, 16, 128, 1, 2, 8>;
using c1 = cfg<128, 128, 64, 512, 16, 64, 1, 2, 8>;
using c2 = cfg<128, 128, 64, 128, 32, 128, 1, 2, 8>;
using c3 = cfg<128, 256, 64, 256, 32, 128, 1, 2, 8>;
using c4 = cfg<64, 256, 64, 128, 32, 128, 1, 2, 8>;
// 2 waves per SIMD: 512 threads = 16 waves over the 8 SIMDs of a DCU, 256x256 tile so the
// per-wave work (32x128) - and therefore the LDS bytes per wmma - is unchanged.  The second
// wave per SIMD is what hides the LDS latency; measured +6..+21% for every shape large enough
// to fill the machine with 256x256 tiles (>= 64 blocks), and a big loss below that.
using c5 = cfg<256, 256, 64, 512, 32, 128, 1, 2, 0, 0, 1>;   // 16 waves, A from gmem
using c6 = cfg<256, 256, 64, 512, 32, 128, 1, 2, 0, 0, 0>;
using c7 = cfg<256, 256, 64, 512, 32, 128, 1, 2, 0, 0, 1, 1>;   // packed X
// 128-wide N tile: half the B working set per block -> 4 blocks/CU.  Measured to beat the
// 256-wide tile everywhere except N/256 in [20,32] (see the launcher rule), and it also
// avoids the half-tile waste when N is a multiple of 128 but not 256.
using c8 = cfg<256, 128, 64, 256, 32, 128, 1, 2, 0, 0, 1, 1, 1>;   // packed X
using c9 = cfg<256, 128, 64, 256, 32, 128, 1, 2, 0, 0, 1, 0, 1>;   // row-major X
// 64x64 wave (NM=4, NN=4): half the B LDS traffic, double the A gmem traffic.  Wins when the
// A working set (M x K bytes) is small enough to stay in L2, so the gmem side is cheap.
using c10 = cfg<256, 256, 64, 512, 64, 64, 1, 2, 0, 0, 1, 1>;   // packed X
using c31 = cfg<128, 128, 64, 256, 32, 64, 1, 2, 0, 0, 1>;  // 128x128, 8 waves of 32x64
                                                              // (64 blocks where the narrow
                                                              // tile only gets 32)
using c37 = cfg<64, 128, 64, 128, 32, 64, 1, 2, 0, 0, 1, 1, 1>;  // 64x128 packed, 32x64 waves
using c38 = cfg<128, 64, 64, 128, 32, 64, 1, 2, 0, 0, 1, 1, 1>;  // 128x64 packed, 32x64 waves
// PF=2 + NS=3 variant of c38: two k16 steps are loaded into registers before their mma are
// issued and the LDS ring has three stages, which hides the A/B load latency.  Measured on the
// MID_128 bucket (21 rounds): 640x2048x7168 +4.2%, 768x2048x7168 +1.5%, 512x2048x7168 +0.5%,
// 1024x1024x7168 +0.5%.  NS=3 alone is not enough (it needs the deeper prefetch too).
using c63 = cfg<128, 64, 64, 128, 32, 64, 2, 3, 0, 0, 1, 1, 1>;
// Small outputs (<= 0.5M elements): aiter's gfx1201 tuning uses BLOCK_N=32 with BLOCK_K=128,
// and that is dramatically better here - 128x32 with 4 waves of 32x32 and 128 threads.
// Measured over 21 alternating rounds, winning 21/21: 128x512 +30%, 128x1024 +30%,
// 256x1024 +26%, 384x1024 +13%, 512x1024 +14%, 256x2048 +14%.
// Loses above that (512x2048 -8.6%, 1024x1024 -2.6%), hence the output-size gate.
using c90 = cfg<128, 32, 128, 128, 32, 32, 1, 2, 0, 0, 1, 1, 1>;  // packed, 128x32 BK128
using c94 = cfg<128, 32, 128, 128, 32, 32, 1, 2, 0, 0, 1>;     // row-major twin
using c95 = cfg<64, 32, 128, 64, 32, 32, 1, 2, 0, 0, 1, 1, 1>;    // 64x32 BK128
using c96 = cfg<256, 32, 128, 128, 64, 32, 1, 2, 0, 0, 1, 1, 1>;  // 256x32 BK128
using c97 = cfg<128, 32, 128, 64, 64, 32, 1, 2, 0, 0, 1, 1, 1>;   // 128x32 BK128, 2 waves
using c98 = cfg<128, 16, 128, 64, 64, 16, 1, 2, 0, 0, 1, 1, 1>;   // 128x16 BK128
using c99 = cfg<256, 32, 128, 256, 32, 32, 1, 2, 0, 0, 1, 1, 1>;  // 256x32 BK128, 8 waves

// ---- decode shapes (M = 16..128, aiter's tuning set) --------------------------
// With a 64-row tile and M=16 the mma computes 4x more rows than asked for, so useful
// throughput is capped at 25% however many blocks there are (measured 19 T =
// 0.25 * 18/32 * 135 T).  These tiles are 16 or 32 rows tall, so nothing is wasted.
using c100 = cfg<16, 64, 64, 64, 16, 32, 1, 2, 0, 0, 1, 1, 1>;  // 16x64,  2 waves
using c102 = cfg<32, 64, 64, 64, 32, 32, 1, 2, 0, 0, 1, 1, 1>;  // 32x64,  2 waves
using c103 = cfg<32, 128, 64, 128, 32, 32, 1, 2, 0, 0, 1, 1, 1>;  // 32x128, 4 waves
using c104 = cfg<16, 32, 64, 32, 16, 32, 1, 2, 0, 0, 1, 1, 1>;  // 16x32,  1 wave
using c105 = cfg<32, 32, 64, 32, 32, 32, 1, 2, 0, 0, 1, 1, 1>;  // 32x32,  1 wave
// Row-major twins of the decode tiles.  The packed ones need M % 16 == 0, so M = 1..8 was
// falling through to c94 - a 128-row tile that wastes 128x the mma.  Measured (11 rounds,
// vs c94): 1x7168x5120 1.3 -> 2.2 (+69%), 2x 2.7 -> 4.2, 4x 5.4 -> 8.8, 8x 10.7 -> 16.9
// (+58%); 1x2560x2048 0.7 -> 0.8 (+14%) and 8x2560x2048 5.1 -> 6.5 (+27%).
using c136 = cfg<16, 32, 64, 32, 16, 32, 1, 2, 0, 0, 1, 0, 1>;   // 16x32 row-major
// ---- W PRE-SWIZZLED (BPACK): W is [K/BK][N][BK] instead of [N][K] ----------------------------
// One-off pass over W at load time (same idea as aiter.ops.shuffle.shuffle_weight), never per
// call.  It turns the per-K-block read of BN rows from THREADS/(BK/16) strided streams into one
// contiguous run, so the existing staging mapping becomes linear with no LDS or occupancy cost
// (unlike the BK=THREADS*16 row-sequential attempt, which needed 48 KB of LDS).
//   unpacked [N][K]        : rows are K=7168 B apart
//   packed   [K/BK][N][BK] : rows are BK=64 B apart  -> warp reads 512 contiguous bytes
// Measured cold (probe pat6.cu): lane-split 58 GB/s -> row-sequential 528 GB/s.
using c290 = cfg<16, 32, 64, 32, 16, 32, 1, 2, 0, 0, 1, 0, 1, 1>;  // 16x32  BPACK
using c291 = cfg<16, 64, 64, 64, 16, 32, 1, 2, 0, 0, 1, 0, 1, 1>;  // 16x64  BPACK
using c292 = cfg<32, 32, 64, 32, 32, 32, 1, 2, 0, 0, 1, 0, 1, 1>;  // 32x32  BPACK
using c293 = cfg<64, 64, 64, 256, 16, 32, 1, 2, 0, 0, 1, 0, 1, 1>;  // 64x64  BPACK
using c294 = cfg<128, 128, 64, 256, 32, 64, 1, 2, 0, 0, 1, 0, 1, 1>;  // 128x128 BPACK
using c295 = cfg<256, 128, 64, 256, 64, 64, 1, 2, 0, 0, 1, 0, 1, 1>;  // 256x128 BPACK
using c137 = cfg<32, 32, 64, 32, 32, 32, 1, 2, 0, 0, 1, 0, 1>;   // 32x32 row-major
using c138 = cfg<16, 64, 64, 32, 16, 64, 1, 2, 0, 0, 1, 0, 1>;   // 16x64 row-major
using c139 = cfg<16, 64, 64, 64, 16, 32, 1, 2, 0, 0, 1, 0, 1>;   // 16x64 row-major, 2 waves
// Wave tile 16x16 instead of 16x32.  Total waves = M*N/(WM*WN), so halving the wave tile
// doubles the count.  The small-M shapes are wave-starved: 16x7168 with a 16x32 wave is
// 224 waves = 0.88 waves/SIMD against the 4 the machine wants (256x7168 has 14 and beats
// BLAS).  Measured: 1x7168x5120 1.7 -> 2.4 T, 16x7168x5120 27.6 -> 35.1 T (+27%),
// 16x8192x5120 28.5 -> 37.2 T (+31%).  Above M=32 it inverts (64x7168 104 -> 39 T), so the
// rule below keeps it to M <= 16.
using c170 = cfg<16, 16, 64, 32, 16, 16, 1, 2, 0, 0, 1, 0, 1>;   // 16x16 row,  1 wave
using c171 = cfg<16, 16, 64, 32, 16, 16, 1, 2, 0, 0, 1, 1, 1>;   // 16x16 pack, 1 wave
using c172 = cfg<16, 32, 64, 64, 16, 16, 1, 2, 0, 0, 1, 0, 1>;   // 16x32 row,  2 waves
using c173 = cfg<16, 32, 64, 64, 16, 16, 1, 2, 0, 0, 1, 1, 1>;
// K >= 8192 small-M: A via LDS instead of straight from gmem (see the rationale in
// opus_a8w8_fp8_fold_heuristics_gfx1201.h).  ADIRECT=0 normally costs 2.4..3.9%, but that was
// measured on shapes with enough CTAs to hide latency; at M=16 with 64 blocks it is latency
// that binds, and the asm shows the gmem A load and the wmma serialised by s_wait_loadcnt.
using c299 = cfg<16, 16, 64, 32, 16, 16, 1, 2, 8, 0, 0, 0, 1>;   // 16x16, A via LDS
   // 16x32 pack, 2 waves
// Row-major twins of the packed tiles.  The row-major (native, drop-in) path only had 16/32/256
// wide configs, so M=64 was forced onto a 32x32 tile while the packed path had 64x64 - and for
// row-major input the 64x64 tile is 24% faster there.
using c270 = cfg<64, 64, 64, 256, 16, 32, 1, 2, 0, 0, 1, 0, 1>;  // 64x64   row
using c271 = cfg<64, 128, 64, 128, 32, 64, 1, 2, 0, 0, 1, 0, 1>;  // 64x128  row
using c272 = cfg<128, 64, 64, 128, 32, 64, 1, 2, 0, 0, 1, 0, 1>;  // 128x64  row
using c273 = cfg<128, 128, 64, 256, 32, 64, 1, 2, 0, 0, 1, 0, 1>;  // 128x128 row
using c32 = cfg<64, 64, 64, 256, 16, 32, 1, 2, 0, 0, 1, 1, 1>;   // c20, packed X
using c33 = cfg<64, 32, 64, 128, 16, 32, 1, 2, 0, 0, 1, 1, 1>;   // c29, packed X
using c34 = cfg<128, 128, 64, 256, 32, 64, 1, 2, 0, 0, 1, 1, 1>; // c31, packed X
using c20 = cfg<64, 64, 64, 256, 16, 32, 1, 2, 0, 0, 1>;
using c29 = cfg<64, 32, 64, 128, 16, 32, 1, 2, 0, 0, 1>;   // 64x32: twice the blocks of c20
using c316 = cfg<64, 32, 128, 128, 16, 32, 1, 2, 0, 0, 1>;  // c29 with BK=128 (2x wmma per K block)
using c327 = cfg<64, 32, 256, 128, 16, 32, 1, 2, 8, 0, 1, 0, 1>;  // c326 with BK=256 (32 wmma/K block)
using c332 = cfg<64, 32, 256, 128, 16, 32, 8, 2, 8, 0, 1, 0, 1>;  // c327 with PF=8
using c333 = cfg<256, 128, 64, 256, 32, 128, 2, 2, 0, 0, 1, 0, 1, 0>;  // c9 with PF=2
using c334 = cfg<256, 128, 64, 256, 32, 128, 4, 2, 0, 0, 1, 0, 1, 0>;  // c9 with PF=4
using c343 = cfg<128, 32, 128, 128, 32, 32, 8, 2, 0, 0, 1, 0, 0, 0>;  // c94 with PF=8
using c352 = cfg<128, 128, 64, 256, 32, 64, 2, 2, 0, 0, 1, 0, 1, 0>;  // c273 with PF=2
using c353 = cfg<128, 128, 64, 256, 32, 64, 4, 2, 0, 0, 1, 0, 1, 0>;  // c273 with PF=4
using c354 = cfg<32, 32, 64, 32, 32, 32, 2, 2, 0, 0, 1, 0, 1, 1>;  // c292 with PF=2
using c360 = cfg<64, 32, 256, 128, 16, 32, 16, 2, 8, 0, 1, 0, 1>;  // c327 with PF=16
using c362 = cfg<128, 64, 256, 256, 32, 32, 16, 2, 8, 0, 1, 0, 1>;  // 128x64 BK=256 PF16
using c366 = cfg<128, 128, 128, 256, 32, 64, 8, 2, 8, 0, 1, 0, 1>;  // 128x128 BK=128 PF8 EPI_V PAD8
using c369 = cfg<256, 128, 64, 256, 32, 128, 1, 2, 8, 0, 1, 0, 1>;  // c9 + EPI_V + PAD8
using c370 = cfg<128, 128, 64, 256, 32, 64, 1, 2, 8, 0, 1, 0, 1>;  // c273 + EPI_V + PAD8
using c372 = cfg<64, 64, 64, 256, 16, 32, 1, 2, 8, 0, 1, 0, 1>;  // c20 + EPI_V + PAD8
using c373 = cfg<64, 32, 256, 128, 16, 32, 16, 3, 8, 0, 1, 0, 1>;  // c360 NS=3
using c374 = cfg<128, 64, 256, 256, 32, 32, 16, 3, 8, 0, 1, 0, 1>;  // c362 NS=3
using c375 = cfg<128, 64, 256, 256, 32, 32, 8, 2, 8, 0, 1, 0, 1>;  // 128x64 BK=256 PF8
using c376 = cfg<256, 64, 256, 512, 32, 32, 16, 2, 8, 0, 1, 0, 1>;  // 256x64 BK=256 PF16
using c378 = cfg<256, 128, 128, 512, 32, 64, 8, 2, 8, 0, 1, 0, 1>;  // 256x128 BK=128 PF8
using c379 = cfg<128, 32, 256, 128, 32, 32, 16, 2, 8, 0, 1, 0, 1>;  // 128x32 BK=256 PF16
using c385 = cfg<64, 16, 256, 128, 16, 16, 16, 2, 8, 0, 1, 0, 1>;  // 64x16 BK256 PF16
using c386 = cfg<32, 16, 256, 64, 16, 16, 16, 2, 8, 0, 1, 0, 1>;  // 32x16 BK256 PF16
using c388 = cfg<128, 32, 256, 128, 32, 32, 8, 2, 8, 0, 1, 0, 1>;  // 128x32 BK256 PF8
using c389 = cfg<128, 32, 256, 128, 32, 32, 16, 3, 8, 0, 1, 0, 1>;  // 128x32 BK256 NS3
using c391 = cfg<64, 64, 256, 256, 16, 32, 16, 3, 8, 0, 1, 0, 1>;  // 64x64 BK256 NS3
                                                              // (for outputs too small even
                                                              // for 64x64 to fill the GPU)   // 64x64 tile, 8 waves of
                                                             // 16x32 (16 accumulators, 8 KB of
                                                             // LDS): 64 blocks for 256x1024
                                                             // with no split-K at all
using c11 = cfg<256, 256, 64, 512, 64, 64, 1, 2, 0, 0, 1, 0>;   // row-major X
// packed-X fallbacks: every config reachable through cfg_id == -3 must read the packed
// layout, otherwise the wrong bytes are fed to the mma (found by the cross-path check at
// 512x1024x1024, where the block count is too small for the 256-tall tiles)
using c12 = cfg<128, 256, 64, 256, 32, 128, 1, 2, 8, 0, 1, 1, 1>;
using c13 = cfg<64, 256, 64, 128, 32, 128, 1, 2, 8, 0, 1, 1, 1>;   // 16 waves, A via LDS
                                                                // (better for short K)
// NOTE: the 16-wave tile keeps a single fp32 accumulator set, which is what lets 16 waves fit
// inside the 256-VGPR-per-thread limit.  Measured 160-244 T with it versus 53 T for the same tile
// when a second accumulator set is present.

constexpr int NUM_CFG = 400;   // must exceed the highest case below (max is 295)

// Generated kid registration: one macro per list, all derived from the `using cN =
// cfg<...>` lines above.  csrc/opus_gemm/gen_fold_instances.py writes this into the
// JIT blob directory at build time (blob_gen_cmd in optCompilerConfig.json).
#include "opus_fold_instances.h"

#if BS_GEMM_GFX12
#define INSTANTIATE(NAME)                                                          \
    template __global__ void gemm_kernel<fp32_t, NAME::BM, NAME::BN, NAME::BK,     \
                                         NAME::THREADS, NAME::WM, NAME::WN, NAME::PF, NAME::NSTAGE, NAME::PAD, 0, NAME::ADIRECT, NAME::APACK, NAME::EPI_V, NAME::BPACK>(\
        const fp8_t*, const fp8_t*, const fp32_t*, const fp32_t*, fp32_t*,          \
        int, int, int, int, int, int, int, int, void*);                                              \
    template __global__ void gemm_kernel<fp16_t, NAME::BM, NAME::BN, NAME::BK,     \
                                         NAME::THREADS, NAME::WM, NAME::WN, NAME::PF, NAME::NSTAGE, NAME::PAD, 0, NAME::ADIRECT, NAME::APACK, NAME::EPI_V, NAME::BPACK>(\
        const fp8_t*, const fp8_t*, const fp32_t*, const fp32_t*, fp16_t*,          \
        int, int, int, int, int, int, int, int, void*);                                              \
    template __global__ void gemm_kernel<bf16_t, NAME::BM, NAME::BN, NAME::BK,     \
                                         NAME::THREADS, NAME::WM, NAME::WN, NAME::PF, NAME::NSTAGE, NAME::PAD, 0, NAME::ADIRECT, NAME::APACK, NAME::EPI_V, NAME::BPACK>(\
        const fp8_t*, const fp8_t*, const fp32_t*, const fp32_t*, bf16_t*,          \
        int, int, int, int, int, int, int, int, void*);                                              \
    template __global__ void gemm_kernel<fp32_t, NAME::BM, NAME::BN, NAME::BK,     \
                                         NAME::THREADS, NAME::WM, NAME::WN, NAME::PF, NAME::NSTAGE, NAME::PAD, 0, NAME::ADIRECT, NAME::APACK, NAME::EPI_V, NAME::BPACK, 1>(\
        const fp8_t*, const fp8_t*, const fp32_t*, const fp32_t*, fp32_t*,          \
        int, int, int, int, int, int, int, int, void*);
#define INSTANTIATE_TAIL(NAME)     template __global__ void gemm_kernel<fp32_t, NAME::BM, NAME::BN, NAME::BK,     \
                                         NAME::THREADS, NAME::WM, NAME::WN, NAME::PF, NAME::NSTAGE, NAME::PAD, 1, NAME::ADIRECT, NAME::APACK, NAME::EPI_V, NAME::BPACK>(\
        const fp8_t*, const fp8_t*, const fp32_t*, const fp32_t*, fp32_t*,          \
        int, int, int, int, int, int, int, int, void*);                                              \
    template __global__ void gemm_kernel<fp16_t, NAME::BM, NAME::BN, NAME::BK,     \
                                         NAME::THREADS, NAME::WM, NAME::WN, NAME::PF, NAME::NSTAGE, NAME::PAD, 1, NAME::ADIRECT, NAME::APACK, NAME::EPI_V, NAME::BPACK>(\
        const fp8_t*, const fp8_t*, const fp32_t*, const fp32_t*, fp16_t*,          \
        int, int, int, int, int, int, int, int, void*);                                              \
    template __global__ void gemm_kernel<bf16_t, NAME::BM, NAME::BN, NAME::BK,     \
                                         NAME::THREADS, NAME::WM, NAME::WN, NAME::PF, NAME::NSTAGE, NAME::PAD, 1, NAME::ADIRECT, NAME::APACK, NAME::EPI_V, NAME::BPACK>(\
        const fp8_t*, const fp8_t*, const fp32_t*, const fp32_t*, bf16_t*,          \
        int, int, int, int, int, int, int, int, void*);                                              \
    template __global__ void gemm_kernel<fp32_t, NAME::BM, NAME::BN, NAME::BK,     \
                                         NAME::THREADS, NAME::WM, NAME::WN, NAME::PF, NAME::NSTAGE, NAME::PAD, 1, NAME::ADIRECT, NAME::APACK, NAME::EPI_V, NAME::BPACK, 1>(\
        const fp8_t*, const fp8_t*, const fp32_t*, const fp32_t*, fp32_t*,          \
        int, int, int, int, int, int, int, int, void*);
OPUS_FOLD_KID_INSTANTIATIONS
INSTANTIATE_TAIL(c0)
INSTANTIATE_TAIL(c1)
INSTANTIATE_TAIL(c2)
INSTANTIATE_TAIL(c3)
INSTANTIATE_TAIL(c4)
INSTANTIATE_TAIL(c5)
INSTANTIATE_TAIL(c6)
INSTANTIATE_TAIL(c7)
INSTANTIATE_TAIL(c8)
INSTANTIATE_TAIL(c9)
INSTANTIATE_TAIL(c10)
INSTANTIATE_TAIL(c11)
INSTANTIATE_TAIL(c12)
INSTANTIATE_TAIL(c13)
// Every config the launcher can select needs BOTH tail variants in the *device* image.
// Without the explicit INSTANTIATE_TAIL the host stub exists but the device code is never
// emitted, so any shape with N % 128 != 0 (or an M tail) fails at dispatch with
// "Cannot find Symbol".  Found via aiter's N=576 shapes.
INSTANTIATE_TAIL(c20)
INSTANTIATE_TAIL(c29)
INSTANTIATE_TAIL(c31)
INSTANTIATE_TAIL(c32)
INSTANTIATE_TAIL(c33)
INSTANTIATE_TAIL(c34)
INSTANTIATE_TAIL(c37)
INSTANTIATE_TAIL(c38)
INSTANTIATE_TAIL(c63)
INSTANTIATE_TAIL(c90)
INSTANTIATE_TAIL(c94)
INSTANTIATE_TAIL(c95)
INSTANTIATE_TAIL(c96)
INSTANTIATE_TAIL(c97)
INSTANTIATE_TAIL(c98)
INSTANTIATE_TAIL(c99)
INSTANTIATE_TAIL(c100)
INSTANTIATE_TAIL(c102)
INSTANTIATE_TAIL(c103)
INSTANTIATE_TAIL(c104)
INSTANTIATE_TAIL(c105)
INSTANTIATE_TAIL(c136)
INSTANTIATE_TAIL(c137)
INSTANTIATE_TAIL(c138)
INSTANTIATE_TAIL(c139)
INSTANTIATE_TAIL(c170)
INSTANTIATE_TAIL(c171)
INSTANTIATE_TAIL(c172)
INSTANTIATE_TAIL(c173)
INSTANTIATE_TAIL(c270)
INSTANTIATE_TAIL(c271)
INSTANTIATE_TAIL(c272)
INSTANTIATE_TAIL(c273)
INSTANTIATE_TAIL(c290)
INSTANTIATE_TAIL(c291)
INSTANTIATE_TAIL(c292)
INSTANTIATE_TAIL(c293)
INSTANTIATE_TAIL(c294)
INSTANTIATE_TAIL(c295)
#undef INSTANTIATE
#undef INSTANTIATE_TAIL
#endif

}  // namespace bs_gemm
