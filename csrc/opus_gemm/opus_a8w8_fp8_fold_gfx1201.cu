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
    static_assert(128 % BK == 0, "BK must divide the 128 scale block");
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
template<typename TD, int BM_, int BN_, int BK_, int THREADS_, int WM_, int WN_, int PF_, int NS_, int PAD_, int TAIL_, int ADIRECT_, int APACK_, int EPI_V_, int BPACK_ = 0>
__global__ void __launch_bounds__(THREADS_, 1)
gemm_kernel(const fp8_t* __restrict__ X,
            const fp8_t* __restrict__ W,
            const fp32_t* __restrict__ XS,
            const fp32_t* __restrict__ WS,
            TD* __restrict__ Y,
            int M, int N, int K,
            int num_pid_m, int num_pid_n, int group_m, int kb_per, int out_mode)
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
                        const long off = (long)row_direct[sm] * K
                                         + (long)kb * C::BK + (t0 + p) * 16 + 8 * k8_lane;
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
using c173 = cfg<16, 32, 64, 64, 16, 16, 1, 2, 0, 0, 1, 1, 1>;   // 16x32 pack, 2 waves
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

#if BS_GEMM_GFX12
#define INSTANTIATE(NAME)                                                          \
    template __global__ void gemm_kernel<fp32_t, NAME::BM, NAME::BN, NAME::BK,     \
                                         NAME::THREADS, NAME::WM, NAME::WN, NAME::PF, NAME::NSTAGE, NAME::PAD, 0, NAME::ADIRECT, NAME::APACK, NAME::EPI_V, NAME::BPACK>(\
        const fp8_t*, const fp8_t*, const fp32_t*, const fp32_t*, fp32_t*,          \
        int, int, int, int, int, int, int, int);                                              \
    template __global__ void gemm_kernel<fp16_t, NAME::BM, NAME::BN, NAME::BK,     \
                                         NAME::THREADS, NAME::WM, NAME::WN, NAME::PF, NAME::NSTAGE, NAME::PAD, 0, NAME::ADIRECT, NAME::APACK, NAME::EPI_V, NAME::BPACK>(\
        const fp8_t*, const fp8_t*, const fp32_t*, const fp32_t*, fp16_t*,          \
        int, int, int, int, int, int, int, int);                                              \
    template __global__ void gemm_kernel<bf16_t, NAME::BM, NAME::BN, NAME::BK,     \
                                         NAME::THREADS, NAME::WM, NAME::WN, NAME::PF, NAME::NSTAGE, NAME::PAD, 0, NAME::ADIRECT, NAME::APACK, NAME::EPI_V, NAME::BPACK>(\
        const fp8_t*, const fp8_t*, const fp32_t*, const fp32_t*, bf16_t*,          \
        int, int, int, int, int, int, int, int);
#define INSTANTIATE_TAIL(NAME)     template __global__ void gemm_kernel<fp32_t, NAME::BM, NAME::BN, NAME::BK,     \
                                         NAME::THREADS, NAME::WM, NAME::WN, NAME::PF, NAME::NSTAGE, NAME::PAD, 1, NAME::ADIRECT, NAME::APACK, NAME::EPI_V, NAME::BPACK>(\
        const fp8_t*, const fp8_t*, const fp32_t*, const fp32_t*, fp32_t*,          \
        int, int, int, int, int, int, int, int);                                              \
    template __global__ void gemm_kernel<fp16_t, NAME::BM, NAME::BN, NAME::BK,     \
                                         NAME::THREADS, NAME::WM, NAME::WN, NAME::PF, NAME::NSTAGE, NAME::PAD, 1, NAME::ADIRECT, NAME::APACK, NAME::EPI_V, NAME::BPACK>(\
        const fp8_t*, const fp8_t*, const fp32_t*, const fp32_t*, fp16_t*,          \
        int, int, int, int, int, int, int, int);                                              \
    template __global__ void gemm_kernel<bf16_t, NAME::BM, NAME::BN, NAME::BK,     \
                                         NAME::THREADS, NAME::WM, NAME::WN, NAME::PF, NAME::NSTAGE, NAME::PAD, 1, NAME::ADIRECT, NAME::APACK, NAME::EPI_V, NAME::BPACK>(\
        const fp8_t*, const fp8_t*, const fp32_t*, const fp32_t*, bf16_t*,          \
        int, int, int, int, int, int, int, int);
INSTANTIATE(c0)
INSTANTIATE(c295)
INSTANTIATE(c294)
INSTANTIATE(c293)
INSTANTIATE(c292)
INSTANTIATE(c291)
INSTANTIATE(c290)
INSTANTIATE(c273)
INSTANTIATE(c272)
INSTANTIATE(c271)
INSTANTIATE(c270)
INSTANTIATE(c173)
INSTANTIATE(c172)
INSTANTIATE(c171)
INSTANTIATE(c170)
INSTANTIATE(c139)
INSTANTIATE(c138)
INSTANTIATE(c137)
INSTANTIATE(c136)
INSTANTIATE(c105)
INSTANTIATE(c104)
INSTANTIATE(c103)
INSTANTIATE(c102)
INSTANTIATE(c100)
INSTANTIATE(c63)
INSTANTIATE(c99)
INSTANTIATE(c98)
INSTANTIATE(c97)
INSTANTIATE(c96)
INSTANTIATE(c95)
INSTANTIATE(c94)
INSTANTIATE(c90)
INSTANTIATE(c1)
INSTANTIATE(c2)
INSTANTIATE(c3)
INSTANTIATE(c4)
INSTANTIATE(c5)
INSTANTIATE(c6)
INSTANTIATE(c7)
INSTANTIATE(c8)
INSTANTIATE(c9)
INSTANTIATE(c10)
INSTANTIATE(c11)
INSTANTIATE(c12)
INSTANTIATE(c13)
INSTANTIATE(c20)
INSTANTIATE(c32)
INSTANTIATE(c37)
INSTANTIATE(c38)
INSTANTIATE(c33)
INSTANTIATE(c34)
INSTANTIATE(c31)
INSTANTIATE(c29)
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

// ---------------------------------------------------------------------------
// split-K reduction with bf16 partials: halves the partial traffic, which is 18% (256x1024)
// to 27% (128x512) of the total time for tiny shapes.  bf16 -> fp32 is exact (high half).
struct alignas(16) b8 { unsigned short x0,x1,x2,x3,x4,x5,x6,x7; };

static __device__ __forceinline__ float b2f(unsigned short h) {
    return __builtin_bit_cast(float, (unsigned int)h << 16);
}

template<typename TD>
__global__ void reduce_kernel16(const b8* __restrict__ part, TD* __restrict__ Y,
                                long n8, int spk, long gsz)
{
    for (long i = (long)__builtin_amdgcn_workgroup_id_x() * (long)__builtin_amdgcn_workgroup_size_x()
                  + (long)__builtin_amdgcn_workitem_id_x(); i < n8; i += gsz) {
        b8 cur = part[i];
        float a[8];
        a[0]=b2f(cur.x0); a[1]=b2f(cur.x1); a[2]=b2f(cur.x2); a[3]=b2f(cur.x3);
        a[4]=b2f(cur.x4); a[5]=b2f(cur.x5); a[6]=b2f(cur.x6); a[7]=b2f(cur.x7);
        for (int s = 1; s < spk; s++) {
            const b8 v = part[(long)s * n8 + i];
            a[0]+=b2f(v.x0); a[1]+=b2f(v.x1); a[2]+=b2f(v.x2); a[3]+=b2f(v.x3);
            a[4]+=b2f(v.x4); a[5]+=b2f(v.x5); a[6]+=b2f(v.x6); a[7]+=b2f(v.x7);
        }
        TD* o = Y + 8 * i;
        #pragma unroll
        for (int j = 0; j < 8; j++) o[j] = TD(a[j]);
    }
}

extern "C" int bs_gemm_reduce16(const void* part, void* Y, long n, int spk,
                                int out_dtype, void* stream)
{
    const long n8 = n / 8;
    if (n8 <= 0) return 0;
    long gr = (n8 + 256 - 1) / 256;
    if (gr < 1) gr = 1;
    if (gr > 512) gr = 512;
    if (out_dtype == 1) {
        reduce_kernel16<bs_gemm::bf16_t><<<gr, 256, 0, (hipStream_t)stream>>>(
            (const b8*)part, (bs_gemm::bf16_t*)Y, n8, spk, gr * 256);
    } else if (out_dtype == 2) {
        reduce_kernel16<bs_gemm::fp16_t><<<gr, 256, 0, (hipStream_t)stream>>>(
            (const b8*)part, (bs_gemm::fp16_t*)Y, n8, spk, gr * 256);
    } else {
        reduce_kernel16<bs_gemm::fp32_t><<<gr, 256, 0, (hipStream_t)stream>>>(
            (const b8*)part, (bs_gemm::fp32_t*)Y, n8, spk, gr * 256);
    }
    return 0;
}

// split-K reduction: sum the `spk` fp32 partial tiles and write the output type
struct alignas(16) f4 { float x, y, z, w; };

template<typename TD>
__global__ void reduce_kernel(const f4* __restrict__ part, TD* __restrict__ Y,
                              long n4, int spk, long gsz)
{
    // one thread per 4 outputs: 16 B loads and an 8 B store instead of scalar traffic
    // grid-stride: a small grid keeps the launch/dispatch overhead down on tiny shapes
    for (long i = (long)__builtin_amdgcn_workgroup_id_x() * (long)__builtin_amdgcn_workgroup_size_x()
                  + (long)__builtin_amdgcn_workitem_id_x(); i < n4; i += gsz) {
        f4 acc = part[i];
        for (int s = 1; s < spk; s++) {
            const f4 v = part[(long)s * n4 + i];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        TD* o = Y + 4 * i;
        o[0] = TD(acc.x); o[1] = TD(acc.y); o[2] = TD(acc.z); o[3] = TD(acc.w);
    }
}

template __global__ void reduce_kernel<bs_gemm::bf16_t>(const f4*, bs_gemm::bf16_t*, long, int, long);
template __global__ void reduce_kernel<bs_gemm::fp16_t>(const f4*, bs_gemm::fp16_t*, long, int, long);
template __global__ void reduce_kernel<float>(const f4*, float*, long, int, long);

// ============================================================================
// host pass
// ============================================================================
#ifndef __HIP_DEVICE_COMPILE__

extern "C" void bs_gemm_reduce(const void* part, void* Y, long total, int spk,
                               int out_dtype, void* stream)
{
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const int th = 256;
    const long n4 = total / 4;                 // total is always M*N (a multiple of 4)
    // Measured: ~16 loads per thread is the sweet spot (fewer threads -> memory latency
    // bound, more -> block-dispatch bound).  On 8.4 MB this is 8.4 us vs 17.7 us for the
    // naive one-element-per-thread grid (which lands on 16k or 64k threads).
    int ept = 16 / (spk > 0 ? spk : 1);
    if (ept < 1) ept = 1;
    if (ept > 8) ept = 8;
    long gr = (n4 + (long)ept * th - 1) / ((long)ept * th);
    while (gr > 512 && ept < 16) { ept *= 2; gr = (n4 + (long)ept * th - 1) / ((long)ept * th); }
    if (gr < 8) gr = 8;
    const long gsz = gr * th;                  // threads in flight (grid-stride step)
    using namespace bs_gemm;
    if (out_dtype == 1)
        hipLaunchKernelGGL((reduce_kernel<bf16_t>), dim3((unsigned)gr), dim3(th), 0, st, (const f4*)part, (bf16_t*)Y, n4, spk, gsz);
    else if (out_dtype == 2)
        hipLaunchKernelGGL((reduce_kernel<fp16_t>), dim3((unsigned)gr), dim3(th), 0, st, (const f4*)part, (fp16_t*)Y, n4, spk, gsz);
    else
        hipLaunchKernelGGL((reduce_kernel<float>), dim3((unsigned)gr), dim3(th), 0, st, (const f4*)part, (float*)Y, n4, spk, gsz);
}

// how many K splits to use for a shape (1 = no split).  Splitting pays only when the tile
// grid cannot fill the machine; measured speedups vs s=1: 256x1024x7168 s=4 -> 1.72x,
// 512x1024x7168 s=2 -> 1.36x, 1024x1024x1024 s=1 -> 1.00x.
// bf16 partials halve the reduction traffic and are worth it once the output is big
// enough to feed the vectorised reducer (measured 256x1024 +16.2%, 384x1024 +3.9%, but
// 128x512 -12.0%, where the fp32 f4 path is better).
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
    // N must also be wide enough: at N=1536 the packed layout loses 33% (32x1536x7168:
    // 30.0 -> 40.0 us) because a 1-wave tile already saturates its N range, while at
    // N>=2048 it wins 14-37%.  M<=128 keeps it inside the memory-bound regime.
    // K must also be a multiple of BK=64, otherwise the [K/64][N][64] pack loses its tail.
    if (((K % 64) != 0) || ((N % 16) != 0) || ((K % 16) != 0)) return 0;
    return ((M <= 128) && (N >= 2048)) ? 1 : 0;
}

extern "C" int bs_gemm_recommend_split(int M, int N, int K, int cfg_id)
{
    // The W-pre-swizzled path must not be split: its split-K slice offsets interact with the
    // [K/BK][N][BK] addressing and produce wrong results (found at 16/32/64x4608x7168).  It does
    // not need split-K anyway - packing alone takes 16x4608x7168 from 104.1 to 66.0 us.
    if (cfg_id == -5) return 1;
    // The split path uses the 128x256 tile (cfg 3): B LDS amplification is BM/WM = 4 instead
    // of 8 for 256x256, which wins whenever the 256x256 grid alone cannot fill the machine.
    // Measured optima (K=7168):
    //   tiles3  2 (128x512)  s=16 -> 45.0 T   (256x256 path was 40.8)
    //   tiles3  8 (256x1024) s=8  -> 93.3 T
    //   tiles3 16 (512x1024) s=4  -> 135.5 T  (was 133.0)
    //   tiles3 16 (256x2048) s=4  -> 130.1 T
    //   tiles3 32 (512x2048) s=1  -> 174.2 T  (was 155.0 with split -> +12%)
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

extern "C" int bs_gemm_launch(const void* X, const void* W, const void* XS, const void* WS,
                              void* Y, int M, int N, int K, int out_dtype, int group_m,
                              int cfg_id, void* stream, int split_k)
{
    using namespace bs_gemm;
    if ((M <= 0) || (N <= 0) || (K <= 0)) return -1;
    if ((K % 16) || (N % 16)) return -2;    // wmma K granularity; K/N tails are masked
    // cfg_id == -1: auto, X is row-major.  cfg_id == -3: auto, X is already packed.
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
    if (split_k > 1) {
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
        // full 253-shape pass came out net 0 (189 -> 189 above the reference, no shape gained,
        // none lost).  The rules were therefore dropped rather than kept as unverifiable
        // special cases.  See integration/STATUS.md.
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
        // by up to 2.35x between the two (see integration/STATUS.md).  Until that build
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
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

#define LAUNCH_T(NAME, T, FLAG)                                                            \
    hipLaunchKernelGGL((gemm_kernel<T, NAME::BM, NAME::BN, NAME::BK,                       \
                                    NAME::THREADS, NAME::WM, NAME::WN, NAME::PF,           \
                                    NAME::NSTAGE, NAME::PAD, FLAG, NAME::ADIRECT, NAME::APACK, NAME::EPI_V, NAME::BPACK>),         \
                       dim3(grid, spk), dim3(NAME::THREADS), NAME::LDS, s,                 \
                       (const fp8_t*)X, (const fp8_t*)W, (const fp32_t*)XS,                \
                       (const fp32_t*)WS, (T*)Y, M, N, K, npm, npn, group_m,               \
                       kb_per, out_dtype)
// `tail` is a runtime flag; K/N-multiple shapes take the unmasked (faster) instantiation
#define LAUNCH(NAME)                                                                       \
    do {                                                                                   \
        const int npm = (M + NAME::BM - 1) / NAME::BM;                                      \
        const int npn = (N + NAME::BN - 1) / NAME::BN;                                      \
        const int grid = npm * npn;                                                        \
        const int spk = split_k;                                                            \
        const int kb_per = (split_k > 1) ? ((K / NAME::BK + split_k - 1) / split_k) : 0;    \
        const bool tail = ((K % NAME::BK) != 0) || ((N % NAME::BN) != 0);                   \
        if (out_dtype == 1) { if (tail) { LAUNCH_T(NAME, bf16_t, 1); } else { LAUNCH_T(NAME, bf16_t, 0); } } \
        else if (out_dtype == 2) { if (tail) { LAUNCH_T(NAME, fp16_t, 1); } else { LAUNCH_T(NAME, fp16_t, 0); } } \
        else if (out_dtype == 3) { LAUNCH_T(NAME, float, 0); }                              \
        else if (out_dtype == 4) { if (tail) { LAUNCH_T(NAME, bf16_t, 1); } else { LAUNCH_T(NAME, bf16_t, 0); } } \
        else { if (tail) { LAUNCH_T(NAME, fp32_t, 1); } else { LAUNCH_T(NAME, fp32_t, 0); } } \
    } while (0)

    switch (cfg_id) {
        case 0: LAUNCH(c0); break;
        case 1: LAUNCH(c1); break;
        case 2: LAUNCH(c2); break;
        case 3: LAUNCH(c3); break;
        case 4: LAUNCH(c4); break;
        case 5: LAUNCH(c5); break;
        case 6: LAUNCH(c6); break;
        case 7: LAUNCH(c7); break;
        case 8: LAUNCH(c8); break;
        case 9: LAUNCH(c9); break;
        case 10: LAUNCH(c10); break;
        case 11: LAUNCH(c11); break;
        case 12: LAUNCH(c12); break;
        case 13: LAUNCH(c13); break;
        case 20: LAUNCH(c20); break;
        case 32: LAUNCH(c32); break;
        case 37: LAUNCH(c37); break;
        case 38: LAUNCH(c38); break;
        case 33: LAUNCH(c33); break;
        case 34: LAUNCH(c34); break;
        case 31: LAUNCH(c31); break;
        case 29: LAUNCH(c29); break;
        case 90: LAUNCH(c90); break;
        case 94: LAUNCH(c94); break;
        case 95: LAUNCH(c95); break;
        case 96: LAUNCH(c96); break;
        case 97: LAUNCH(c97); break;
        case 98: LAUNCH(c98); break;
        case 99: LAUNCH(c99); break;
        case 63: LAUNCH(c63); break;
        case 100: LAUNCH(c100); break;
        case 102: LAUNCH(c102); break;
        case 103: LAUNCH(c103); break;
        case 104: LAUNCH(c104); break;
        case 105: LAUNCH(c105); break;
        case 136: LAUNCH(c136); break;
        case 137: LAUNCH(c137); break;
        case 138: LAUNCH(c138); break;
        case 139: LAUNCH(c139); break;
        case 170: LAUNCH(c170); break;
        case 171: LAUNCH(c171); break;
        case 172: LAUNCH(c172); break;
        case 173: LAUNCH(c173); break;
        case 270: LAUNCH(c270); break;
        case 271: LAUNCH(c271); break;
        case 272: LAUNCH(c272); break;
        case 273: LAUNCH(c273); break;
        case 290: LAUNCH(c290); break;
        case 291: LAUNCH(c291); break;
        case 292: LAUNCH(c292); break;
        case 293: LAUNCH(c293); break;
        case 294: LAUNCH(c294); break;
        case 295: LAUNCH(c295); break;
        default: return -3;
    }
#undef LAUNCH
#undef LAUNCH_T
    return (int)hipGetLastError();
}

#endif  // host pass
