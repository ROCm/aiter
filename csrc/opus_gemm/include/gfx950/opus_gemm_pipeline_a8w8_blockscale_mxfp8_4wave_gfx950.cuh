// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <opus/hip_minimal.hpp>
#include <opus/opus.hpp>
#include "opus_gemm_traits_a8w8_blockscale_mxscale_bpreshuffle_4wave_pin_agpr_gfx950.cuh"
#include "opus_gemm_traits_a8w8_blockscale_mxfp8_4wave_gfx950.cuh"

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
namespace opus_gemm_mxfp8_detail {
using opus::operator""_I;

// sched_group_barrier masks (LLVM AMDGPU)
constexpr int SCHED_MFMA = 0x008;
constexpr int SCHED_VALU = 0x002;
constexpr int SCHED_DS_READ = 0x100;
constexpr int SCHED_LDS_DMA = 0x800;   // buffer_load ... lds

// Source reads target already-retired fragments. Group the independent
// MFMA, LDSDMA, DS and address instructions inside one issue window.
template<int Mfmas, int Copies, int Reads, int Valus = 0>
__device__ __forceinline__ void schedule_step() {
    __builtin_amdgcn_sched_group_barrier(SCHED_MFMA, Mfmas, 0);
    if constexpr (Valus > 0)
        __builtin_amdgcn_sched_group_barrier(SCHED_VALU, Valus, 0);
    if constexpr (Copies > 0)
        __builtin_amdgcn_sched_group_barrier(SCHED_LDS_DMA, Copies, 0);
    if constexpr (Reads > 0)
        __builtin_amdgcn_sched_group_barrier(SCHED_DS_READ, Reads, 0);
    // Compiler ordering only; no hardware stall is emitted.
    __builtin_amdgcn_sched_barrier(0);
}

// ============================================================================
// A [M, K] / B [N, K] (K-contiguous): the NT copy and LDS shuffle, plain ds_read_b128.
// The reader follows the copy's even / odd row interleaving. B calls these with N as M
// (HALF_B_N == HALF_B_M, E_N == E_M, ...), so its fragments map like A's. Slots are
// SMEM_SLOT_K apart and chunks XOR-swizzled by the kernel (see k_copy_lane_id).
// ============================================================================
// Create layout for loading A matrix from global memory.
template<class T>
__device__ inline auto make_layout_ga_k(int lane_id, int wave_id_m, int wave_id_n, int stride_a) {
    constexpr int threads_k = T::B_K / T::VEC_A;
    constexpr int threads_m_per_block = T::BLOCK_SIZE / threads_k;
    constexpr int threads_m_per_wave = T::WARP_SIZE / threads_k;

    constexpr auto ga_block_shape = opus::make_tuple(
        opus::number<T::HALF_B_M / threads_m_per_block>{},
        opus::number<T::T_N>{},
        opus::number<threads_m_per_wave>{},
        opus::number<T::T_M>{},
        opus::number<threads_k>{},
        opus::number<T::VEC_A>{});

    constexpr auto ga_block_dim = opus::make_tuple(
        opus::make_tuple(opus::y_dim{}, opus::p_dim{}, opus::p_dim{}, opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}, opus::y_dim{}));

    return opus::make_layout<T::VEC_A>(
        ga_block_shape,
        opus::unfold_x_stride(ga_block_dim, ga_block_shape, opus::tuple{stride_a, 1_I}),
        opus::unfold_p_coord(ga_block_dim, opus::tuple{wave_id_n, lane_id / threads_k, wave_id_m, lane_id % threads_k}));
}

// Create layout for storing A matrix to shared memory.
template<class T>
__device__ inline auto make_layout_sa_k(int wave_id_m, int wave_id_n) {
    constexpr auto sa_block_shape = opus::make_tuple(
        opus::number<T::smem_m_rep / T::NUM_WAVES>{},
        opus::number<T::T_N>{},
        opus::number<T::T_M>{},
        opus::number<T::VEC_A>{});

    constexpr auto sa_block_dim = opus::make_tuple(
        opus::make_tuple(opus::y_dim{}, opus::p_dim{}, opus::p_dim{}),
        opus::make_tuple(opus::y_dim{}));

    return opus::make_layout<T::VEC_A>(
        sa_block_shape,
        opus::unfold_x_stride(sa_block_dim, sa_block_shape, opus::tuple{opus::number<T::SMEM_SLOT_K>{}, 1_I}),
        opus::unfold_p_coord(sa_block_dim, opus::tuple{wave_id_n, wave_id_m}));
}

// Create layout for reading A matrix from shared memory to registers.
template<class T>
__device__ inline auto make_layout_ra_k(int lane_id, int wave_id_m) {
    constexpr auto ra_block_shape = opus::make_tuple(
        opus::number<T::E_M>{},
        opus::number<T::T_M>{},
        opus::number<T::T_M>{},
        opus::number<T::W_M / T::T_M>{},
        opus::number<T::E_K>{},
        opus::number<T::W_M * T::W_K / T::WARP_SIZE / T::VEC_A>{},
        opus::number<T::WARP_SIZE / T::W_M>{},
        opus::number<T::VEC_A>{});

    constexpr auto ra_block_dim = opus::make_tuple(
        opus::make_tuple(opus::y_dim{}, opus::p_dim{}, opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}, opus::y_dim{}, opus::y_dim{}, opus::p_dim{}, opus::y_dim{}));

    const int lane_id_m = lane_id % T::W_M;

    return opus::make_layout<T::VEC_A>(
        ra_block_shape,
        opus::unfold_x_stride(ra_block_dim, ra_block_shape, opus::tuple{opus::number<T::SMEM_SLOT_K>{}, 1_I}),
        opus::unfold_p_coord(ra_block_dim, opus::tuple{wave_id_m, lane_id_m % T::T_M, lane_id_m / T::T_M, lane_id / T::W_M}));
}

// ============================================================================
// A [K, M] / B [K, N] (A_T / B_T, M/N-contiguous): K8 x M128 LDS slots, ds_read_b64_tr_b8
// ============================================================================
// Create layout for loading A matrix from global memory.
template<class T>
__device__ inline auto make_layout_ga_mn(int lane_id, int wave_id_m, int wave_id_n, int stride_a) {
    constexpr int lanes_m = T::HALF_B_M / T::VEC_A;
    constexpr int lanes_k = T::WARP_SIZE / lanes_m;
    constexpr int k_repeats = T::B_K / (T::NUM_WAVES * lanes_k);

    constexpr auto ga_block_shape = opus::make_tuple(
        opus::number<k_repeats>{},
        opus::number<T::T_N>{},
        opus::number<T::T_M>{},
        opus::number<lanes_k>{},
        opus::number<lanes_m>{},
        opus::number<T::VEC_A>{});

    constexpr auto ga_block_dim = opus::make_tuple(
        opus::make_tuple(opus::y_dim{}, opus::p_dim{}, opus::p_dim{}, opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}, opus::y_dim{}));

    return opus::make_layout<T::VEC_A>(
        ga_block_shape,
        opus::unfold_x_stride(ga_block_dim, ga_block_shape, opus::tuple{stride_a, 1_I}),
        opus::unfold_p_coord(ga_block_dim, opus::tuple{wave_id_n, wave_id_m, lane_id / lanes_m, lane_id % lanes_m}));
}

// Create layout for storing A matrix to shared memory.
template<class T>
__device__ inline auto make_layout_sa_mn(int wave_id_m, int wave_id_n) {
    constexpr auto sa_block_shape = opus::make_tuple(
        opus::number<T::smem_m_rep / T::NUM_WAVES>{},
        opus::number<T::T_N>{},
        opus::number<T::T_M>{},
        opus::number<T::VEC_A>{});

    constexpr auto sa_block_dim = opus::make_tuple(
        opus::make_tuple(opus::y_dim{}, opus::p_dim{}, opus::p_dim{}),
        opus::make_tuple(opus::y_dim{}));

    // The LDS DMA adds lane * 16 itself: the layout selects only the wave slot.
    return opus::make_layout(
        sa_block_shape,
        opus::unfold_x_stride(sa_block_dim, sa_block_shape, opus::tuple{opus::number<T::smem_linear_wave + T::smem_padding>{}, 1_I}),
        opus::unfold_p_coord(sa_block_dim, opus::tuple{wave_id_n, wave_id_m}));
}

// Create layout for reading A matrix from shared memory to registers.
template<class T>
__device__ inline auto make_layout_ra_mn(int lane_id, int wave_id_m) {
    constexpr int P = T::smem_linear_wave + T::smem_padding;
    constexpr int VEC_TR = 8;  // ds_read_b64_tr_b8 bytes per lane
    constexpr int k_groups = T::WARP_SIZE / T::W_M;
    constexpr int k64_repeats = T::W_K / T::WARP_SIZE;
    constexpr int tr_reads_per_k16 = 16 / VEC_TR;
    static_assert(T::E_K == 1 && k_groups == 4);
    static_assert(k64_repeats == 2 && tr_reads_per_k16 == 2 && T::W_M == 2 * VEC_TR);
    // K8 x M128 slots: LDS(k, m) = (k / 8) * P + (k % 8) * 128 + m. Reads go in
    // repeat -> K64 -> TR8 order, the MMA register order.
    constexpr auto ra_block_shape = opus::make_tuple(
        opus::number<T::E_M>{},
        opus::number<T::T_M>{},
        opus::number<k64_repeats>{},
        opus::number<tr_reads_per_k16>{},
        opus::number<k_groups>{},
        opus::number<T::smem_sub>{},
        opus::number<16 / VEC_TR>{},
        opus::number<VEC_TR>{});

    constexpr auto ra_block_dim = opus::make_tuple(
        opus::make_tuple(opus::y_dim{}, opus::p_dim{}),
        opus::make_tuple(opus::y_dim{}),
        opus::make_tuple(opus::y_dim{}),
        opus::make_tuple(opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}, opus::y_dim{}));

    return opus::make_layout<VEC_TR>(
        ra_block_shape,
        opus::unfold_x_stride(ra_block_dim, ra_block_shape, opus::tuple{opus::number<T::W_M>{}, opus::number<8 * P>{}, opus::number<P>{}, opus::number<2 * P>{}, opus::number<T::HALF_B_M>{}, 1_I}),
        opus::unfold_p_coord(ra_block_dim, opus::tuple{wave_id_m, lane_id / T::W_M, (lane_id % T::W_M) / 2, lane_id % 2}));
}

// ============================================================================
// Scale factors for B 128x128, by B's storage
// ============================================================================
// Create layout for loading scale factors for B from global memory.
// scaleB [N/128, K/128]: waves 0 / 1 publish one N128 half each.
template<class T>
__device__ inline auto make_layout_gsfb_k(int lane_id, int wave_id, int stride_sfb) {
    constexpr auto gsfb_block_shape = opus::make_tuple(
        opus::number<T::SCALE_N_HALVES>{},
        opus::number<T::SCALE_PANEL_K_CAPACITY>{},
        opus::number<1>{});

    constexpr auto gsfb_block_dim = opus::make_tuple(
        opus::make_tuple(opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}, opus::y_dim{}));

    return opus::make_layout<1>(
        gsfb_block_shape,
        opus::unfold_x_stride(gsfb_block_dim, gsfb_block_shape, opus::tuple{stride_sfb, 1_I}),
        opus::unfold_p_coord(gsfb_block_dim, opus::tuple{wave_id, lane_id}));
}

// Create layout for loading scale factors for B from global memory.
// scaleB [K/128, N/128]: waves 0 / 1 publish one N128 half each.
template<class T>
__device__ inline auto make_layout_gsfb_mn(int lane_id, int wave_id, int stride_sfb) {
    constexpr auto gsfb_block_shape = opus::make_tuple(
        opus::number<T::SCALE_PANEL_K_CAPACITY>{},
        opus::number<T::SCALE_N_HALVES>{},
        opus::number<1>{});

    constexpr auto gsfb_block_dim = opus::make_tuple(
        opus::make_tuple(opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}, opus::y_dim{}));

    return opus::make_layout<1>(
        gsfb_block_shape,
        opus::unfold_x_stride(gsfb_block_dim, gsfb_block_shape, opus::tuple{stride_sfb, 1_I}),
        opus::unfold_p_coord(gsfb_block_dim, opus::tuple{lane_id, wave_id}));
}

// ============================================================================
// Scale factors: A 1x128 packed in an LDS panel of 64 K columns, B 128x128
// ============================================================================
// Create layout for loading scale factors for A from global memory.
template<class T>
__device__ inline auto make_layout_gsfa(int lane_id, int wave_id_m, int wave_id_n, int stride_sfa) {
    constexpr auto gsfa_block_shape = opus::make_tuple(
        opus::number<T::SFA_PASSES_PER_CACHE_PANEL>{},  // cache-fill passes
        opus::number<T::T_N>{},
        opus::number<T::T_M>{},
        opus::number<T::SFA_K_COLUMNS_PER_WAVE>{},
        opus::number<T::SFA_LANES_PER_K_COLUMN>{},      // lanes per K column
        opus::number<T::VEC_SCALE_A>{});                // contiguous M scales per lane

    constexpr auto gsfa_block_dim = opus::make_tuple(
        opus::make_tuple(opus::y_dim{}, opus::p_dim{}, opus::p_dim{}, opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}, opus::y_dim{}));

    // A 16-row M vector is row block hm * 8 + mi * T_M + wave_id_m. Lanes of a quad carry
    // mi = 0..3 so the quad transpose packs one dword per row: lane bits are
    // [hm][wave_id_m][mi], i.e. vectors 0,2,4,6,1,3,5,7,8,10,...
    const int lane_id_m = (lane_id & 8) | ((lane_id & 3) << 1) | ((lane_id & 4) >> 2);

    return opus::make_layout<T::VEC_SCALE_A>(
        gsfa_block_shape,
        opus::unfold_x_stride(gsfa_block_dim, gsfa_block_shape, opus::tuple{stride_sfa, 1_I}),
        opus::unfold_p_coord(gsfa_block_dim, opus::tuple{wave_id_n, wave_id_m, lane_id / T::SFA_LANES_PER_K_COLUMN, lane_id_m}));
}

// Create layout for storing scale factors for A to shared memory.
template<class T>
__device__ inline auto make_layout_ssfa(int lane_id, int wave_id_m, int wave_id_n) {
    constexpr auto ssfa_block_shape = opus::make_tuple(
        opus::number<T::SFA_PASSES_PER_CACHE_PANEL>{},  // cache-fill passes
        opus::number<T::T_N>{},
        opus::number<T::T_M>{},
        opus::number<T::SFA_K_COLUMNS_PER_WAVE>{},
        opus::number<T::B_M / T::VEC_SF>{},             // packed M dwords per K column
        opus::number<T::VEC_SF>{});                     // M-repeat scale bytes per dword

    constexpr auto ssfa_block_dim = opus::make_tuple(
        opus::make_tuple(opus::y_dim{}, opus::p_dim{}, opus::p_dim{}, opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}, opus::y_dim{}));

    // LDS byte of (wave_id_m, row l16, hm, mi) is wave_id_m * 16 * H_M * 4 + l16 * H_M * 4 + hm * 4 + mi.
    // Quad lane q holds row l16 = 4 * word + q after the transpose, so its first packed dword is
    // wave_id_m * 16 * H_M + q * H_M + hm and successive words are 4 * H_M dwords apart.
    const int lane_id_m = ((lane_id & 4) << 3) | ((lane_id & 3) << 1) | ((lane_id & 8) >> 3);

    return opus::make_layout<T::VEC_SF>(
        ssfa_block_shape,
        opus::unfold_x_stride(ssfa_block_dim, ssfa_block_shape, opus::tuple{opus::number<T::SFA_PANEL_PITCH>{}, 1_I}),
        opus::unfold_p_coord(ssfa_block_dim, opus::tuple{wave_id_n, wave_id_m, lane_id / T::SFA_LANES_PER_K_COLUMN, lane_id_m}));
}

// Create layout for reading scale factors for A from shared memory.
template<class T, int Vec = T::VEC_SCALE_SF>
__device__ inline auto make_layout_rsfa(int lane_id, int wave_id_m) {
    static_assert(Vec == T::VEC_SCALE_SF || Vec == T::SFA_READ_BYTES);

    constexpr auto rsfa_block_shape = opus::make_tuple(
        opus::number<T::T_M>{},
        opus::number<T::W_M>{},
        opus::number<Vec>{});

    constexpr auto rsfa_block_dim = opus::make_tuple(
        opus::make_tuple(opus::p_dim{}, opus::p_dim{}),
        opus::make_tuple(opus::y_dim{}));

    // One dword per M quadrant for each row: H_M * 4 bytes per (wave_id_m, row).
    return opus::make_layout<Vec>(
        rsfa_block_shape,
        opus::unfold_x_stride(rsfa_block_dim, rsfa_block_shape, opus::tuple{opus::number<T::SFA_READ_BYTES>{}, 1_I}),
        opus::unfold_p_coord(rsfa_block_dim, opus::tuple{wave_id_m, lane_id % T::W_M}));
}

// Create layout for storing scale factors for B to shared memory.
template<class T>
__device__ inline auto make_layout_ssfb(int lane_id, int wave_id) {
    constexpr auto ssfb_block_shape = opus::make_tuple(
        opus::number<T::SCALE_N_HALVES>{},          // N128 halves
        opus::number<T::SCALE_PANEL_K_CAPACITY>{},  // K128 slots
        opus::number<T::VEC_SF>{});                 // the low byte holds the N128 scale (op_sel_B 0)

    constexpr auto ssfb_block_dim = opus::make_tuple(
        opus::make_tuple(opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}),
        opus::make_tuple(opus::y_dim{}));

    return opus::make_layout<T::VEC_SF>(
        ssfb_block_shape,
        opus::unfold_x_stride(ssfb_block_dim, ssfb_block_shape, opus::tuple{opus::number<T::VEC_SF>{}, opus::number<T::SCALE_N_HALVES * T::VEC_SF>{}, 1_I}),
        opus::unfold_p_coord(ssfb_block_dim, opus::tuple{wave_id, lane_id}));
}

// Create layout for reading scale factors for B from shared memory.
template<class T, int Vec = T::VEC_SCALE_SF>
__device__ inline auto make_layout_rsfb() {
    static_assert(Vec == T::VEC_SCALE_SF || Vec == T::SFB_READ_BYTES);

    constexpr auto rsfb_block_shape = opus::make_tuple(opus::number<Vec>{});

    constexpr auto rsfb_block_dim = opus::make_tuple(
        opus::make_tuple(opus::y_dim{}));

    return opus::make_layout<Vec>(
        rsfb_block_shape,
        opus::unfold_x_stride(rsfb_block_dim, rsfb_block_shape, opus::tuple{1_I}),
        opus::unfold_p_coord(rsfb_block_dim, opus::tuple{}));
}

// ============================================================================
// A / B layouts: each operand takes the _k or _mn builder by its own storage; B passes
// the same wave ids to the copy and store (the slot filled does not depend on which
// wave copies it) and wave_id_n to the reader.
// ============================================================================
// Create layout for loading A matrix from global memory.
template<class T>
__device__ inline auto make_layout_ga(int lane_id, int wave_id_m, int wave_id_n, int stride_a) {
    if constexpr (T::A_T) return make_layout_ga_mn<T>(lane_id, wave_id_m, wave_id_n, stride_a);
    else return make_layout_ga_k<T>(lane_id, wave_id_m, wave_id_n, stride_a);
}

// Create layout for storing A matrix to shared memory.
template<class T>
__device__ inline auto make_layout_sa(int wave_id_m, int wave_id_n) {
    if constexpr (T::A_T) return make_layout_sa_mn<T>(wave_id_m, wave_id_n);
    else return make_layout_sa_k<T>(wave_id_m, wave_id_n);
}

// Create layout for reading A matrix from shared memory to registers.
template<class T>
__device__ inline auto make_layout_ra(int lane_id, int wave_id_m) {
    if constexpr (T::A_T) return make_layout_ra_mn<T>(lane_id, wave_id_m);
    else return make_layout_ra_k<T>(lane_id, wave_id_m);
}

// Create layout for loading B matrix from global memory.
template<class T>
__device__ inline auto make_layout_gb(int lane_id, int wave_id_m, int wave_id_n, int stride_b) {
    if constexpr (T::B_T) return make_layout_ga_mn<T>(lane_id, wave_id_m, wave_id_n, stride_b);
    else return make_layout_ga_k<T>(lane_id, wave_id_m, wave_id_n, stride_b);
}

// Create layout for storing B matrix to shared memory.
template<class T>
__device__ inline auto make_layout_sb(int wave_id_m, int wave_id_n) {
    if constexpr (T::B_T) return make_layout_sa_mn<T>(wave_id_m, wave_id_n);
    else return make_layout_sa_k<T>(wave_id_m, wave_id_n);
}

// Create layout for reading B matrix from shared memory to registers.
template<class T>
__device__ inline auto make_layout_rb(int lane_id, int wave_id_n) {
    if constexpr (T::B_T) return make_layout_ra_mn<T>(lane_id, wave_id_n);
    else return make_layout_ra_k<T>(lane_id, wave_id_n);
}

// Create layout for loading scale factors for B from global memory.
template<class T>
__device__ inline auto make_layout_gsfb(int lane_id, int wave_id, int stride_sfb) {
    if constexpr (T::B_T) return make_layout_gsfb_mn<T>(lane_id, wave_id, stride_sfb);
    else return make_layout_gsfb_k<T>(lane_id, wave_id, stride_sfb);
}

} // namespace opus_gemm_mxfp8_detail

// NT / NN / TT / TN. Each operand takes its own layouts by its storage (A_T / B_T); the
// schedule details that were tuned per direction are kept as such (see NN_SCHEDULE,
// A_FIRST below).
template<class Traits>
__device__ __forceinline__ void opus_gemm_mxfp8_4wave(
    opus_gemm_blockscale_mxscale_bpreshuffle_kargs_gfx950 kargs) {
    using namespace opus;
    using namespace opus_gemm_mxfp8_detail;

    using T = opus::remove_cvref_t<Traits>;
    using D_A = opus::fp8_t;
    using D_B = opus::fp8_t;
    using D_C = opus::bf16_t;
    using D_ACC = opus::fp32_t;
    using D_SF = opus::u8_t;        // E8M0
    using D_SF_PACK = opus::u32_t;  // 4 E8M0 scales

    // NN / NT (A plain) keep their own copy issue (per-pass layouts), C11 staging and
    // scale-read point; TT / NT (B plain) consume A0 first in the 2x2 schedule.
    constexpr bool NN_SCHEDULE = !T::A_T;
    constexpr bool A_FIRST = !T::B_T;
    static_assert(T::BLOCK_SIZE == 256 && T::B_K == 128);
    // 256x256 (2x2 quadrants) keeps its hand schedule; 256x128 (one B quadrant)
    // uses the row / diagonal quadrant schedule below.
    static_assert(T::H_M == 2, "MXFP8 direction tiles are 256x256 or 256x128");
    static_assert(T::T_M == 2 && T::T_N == 2 && T::T_K == 1 && T::E_M == 4 && T::E_N == 4);
    static_assert(T::VEC_A == 16 && T::VEC_B == 16);

    const int lane_id = thread_id_x() % T::WARP_SIZE;
    const int wave_id = __builtin_amdgcn_readfirstlane(thread_id_x() / T::WARP_SIZE);
    const int wave_id_m = wave_id % T::T_M;
    const int wave_id_n = wave_id / T::T_M;

    // Workgroup raster as NT. GROUPED_M: walk GROUPED_M M tiles down each N column
    // before the next column. Otherwise swap the low tile-index bits when both grid
    // dimensions are even (2x2 raster).
    int block_m = block_id_y();
    int block_n = block_id_x();
    if constexpr (T::GROUPED_M != 0) {
        const int gm = (kargs.m + T::B_M - 1) / T::B_M;
        const int gn = (kargs.n + T::B_N - 1) / T::B_N;
        const int linear = block_m * gn + block_n;
        const int first_m = (linear / (T::GROUPED_M * gn)) * T::GROUPED_M;
        const int group_rows = gm - first_m < T::GROUPED_M ? gm - first_m : T::GROUPED_M;
        const int local = linear % (T::GROUPED_M * gn);
        block_m = first_m + local % group_rows;
        block_n = local / group_rows;
    } else {
        // Grid dimensions (partial and overlapping tiles included).
        const bool even_grid = (((kargs.m + T::B_M - 1) / T::B_M) | ((kargs.n + T::B_N - 1) / T::B_N)) % 2 == 0;
        if (even_grid) {
            const int old_m = block_m;
            block_m = (block_m & ~1) | (block_n & 1);
            block_n = (block_n & ~1) | (old_m & 1);
        }
    }
    // M tiles overlap instead of being partial: the last one starts at M - B_M, and in a
    // single tile of 128 <= M < 256 rows the second 128-row half starts at M - 128. The
    // rows two tiles (halves) share are computed twice, with the same result. Only a
    // tile of M < 128 has partial halves (both halves are then the same rows).
    const int last_row = kargs.m > T::B_M ? kargs.m - T::B_M : 0;
    const int row = block_m * T::B_M < last_row ? block_m * T::B_M : last_row;
    const int row_step = kargs.m - row >= T::B_M ? T::HALF_B_M
        : kargs.m - row > T::HALF_B_M ? kargs.m - row - T::HALF_B_M : 0;   // half 1 - half 0, in rows
    const int half_rows = kargs.m < T::HALF_B_M ? kargs.m : T::HALF_B_M;   // valid rows of each half
    const int col = block_n * T::B_N;

    // Global views. M, N and K are any positive sizes: each half of the tile has half_rows
    // valid rows of A and C, the tile c_cols valid rows of B / columns of C, and the last
    // K tile k_tail K elements. Every view has a 64-bit base and a 32-bit range, so A, B
    // and C may each be 4 GiB or larger (GEMM batch is 1), and every access is either
    // inside its operand or rejected by the buffer bounds check: an access that does not
    // lie whole inside the range (VGPR offset + SOFFSET + its size) is rejected, a rejected
    // load returning zero and a rejected store being dropped. The half and, for a
    // K-contiguous operand, the K tile ride in SOFFSET.
    //   K-contiguous ([M, K] / [N, K]): one view per tile, ending with the K bytes of its
    //   last valid row. The rows past it are rejected; a load past K reads the next row
    //   or, in the last row, is rejected.
    //   A_T / B_T ([K, M] / [K, N]): rebased to each K tile, ending with the operand.
    //   Columns past M / N read the next K row (padded rows / columns of C, never stored)
    //   or are rejected, and so are the K rows past K.
    // A 16-byte load that is rejected may hold valid bytes: the chunk that holds K of a
    // K-contiguous operand's last row, and the 16-column group that holds the last column
    // in the last K row of an A_T / B_T one. Other loads of those chunks ran into the next
    // row. fix_exact reloads them exactly before the K tile is read (see needs_fix).
    // scaleB is [K128, N128] (B_T) or [N128, K128].
    // C: the range ends with the tile's last valid element. Rows past half_rows fall
    // outside it; columns past c_cols are masked by the epilogue.
    const int c_cols = kargs.n - col < T::B_N ? kargs.n - col : T::B_N;
    const int loops = (kargs.k + T::B_K - 1) / T::B_K;
    const int k_tail = kargs.k - (loops - 1) * T::B_K;
    const bool k_partial = k_tail != T::B_K;
    // The launcher keeps at or below VIEW_MAX: M, N and K (so the roundings to a tile
    // above stay in int), every view (a K-contiguous operand's spans a whole tile, so
    // B_M / B_N rows of pitch, and its offsets, SOFFSET included, stay below 2**31),
    // both scales, and the number of tiles.
    constexpr unsigned VIEW_MAX = 0x7fffff00u;
    constexpr int OOB = 0x7ffffff0;             // byte offset past every view
    // The main loop copies K tile i + 2. An A_T / B_T view of it is stepped by one K tile
    // per iteration (two scalar adds) instead of rebuilt from the tile index. Its range
    // is the bytes to the end of the operand, or 143 K rows when more follow: that is
    // inside the operand, covers every load of the K tile (127 rows and less than 271
    // bytes) and keeps the arithmetic in 32 bits (the launcher bounds B_K * pitch).
    const D_A* a_future = reinterpret_cast<const D_A*>(kargs.ptr_a) + (int64_t(2) * (T::B_K * kargs.stride_a) + row);
    const D_B* b_future = reinterpret_cast<const D_B*>(kargs.ptr_b) + (int64_t(2) * (T::B_K * kargs.stride_b) + col);
    auto t_bytes = [&](int tile_k, int stride, int left) __attribute__((always_inline)) {
        const unsigned k_rows = static_cast<unsigned>(kargs.k - 1 - tile_k * T::B_K);   // after the tile's first
        const unsigned bytes = (k_rows < 143u ? k_rows : 143u) * static_cast<unsigned>(stride) + static_cast<unsigned>(left);
        return bytes < VIEW_MAX ? bytes : VIEW_MAX;
    };
    auto a_copy_view = [&](int tile_k) __attribute__((always_inline)) {
        if constexpr (T::A_T) return make_gmem(a_future, t_bytes(tile_k, kargs.stride_a, kargs.m - row));
        else return make_gmem(reinterpret_cast<const D_A*>(kargs.ptr_a) + int64_t(row) * kargs.stride_a,
            static_cast<unsigned>(row_step + half_rows - 1) * kargs.stride_a + kargs.k);
    };
    auto b_copy_view = [&](int tile_k) __attribute__((always_inline)) {
        if constexpr (T::B_T) return make_gmem(b_future, t_bytes(tile_k, kargs.stride_b, kargs.n - col));
        else return make_gmem(reinterpret_cast<const D_B*>(kargs.ptr_b) + int64_t(col) * kargs.stride_b,
            static_cast<unsigned>(c_cols - 1) * kargs.stride_b + kargs.k);
    };
    auto a_copy_soffset = [&](int half, int tile_k) {
        return T::A_T ? half * row_step : half * row_step * kargs.stride_a + tile_k * T::B_K;
    };
    auto b_copy_soffset = [&](int half, int tile_k) {
        return T::B_T ? half * T::HALF_B_N : half * T::HALF_B_N * kargs.stride_b + tile_k * T::B_K;
    };
    // The scale and output views are built where they are used (the scale panel fill and
    // the epilogue), from the tile origin, rather than kept in SGPRs across the main loop.

    constexpr int smem_a_elem = T::SMEM_HALF_A_ELEMS;  // one 128 x B_K quadrant
    constexpr int smem_b_elem = T::SMEM_HALF_B_ELEMS;
    __shared__ __attribute__((aligned(16))) char smem_ab[T::SMEM_A_ELEMS + T::SMEM_B_ELEMS];
    __shared__ __attribute__((aligned(16))) char smem_sfa[T::SFA_PANEL_BYTES];
    __shared__ __attribute__((aligned(16))) char smem_sfb[T::SFB_PANEL_BYTES];
    auto s_a = make_smem(reinterpret_cast<D_A*>(smem_ab));
    auto s_b = make_smem(reinterpret_cast<D_B*>(smem_ab + T::SMEM_A_ELEMS));
    auto s_sfa = make_smem(reinterpret_cast<D_SF*>(smem_sfa));
    auto s_sfb = make_smem(reinterpret_cast<D_SF*>(smem_sfb));

    auto mma = make_tiled_mma<D_A, D_B, D_ACC>(
        seq<T::E_M, T::E_N, T::E_K>{},
        seq<T::T_M, T::T_N, T::T_K>{},
        seq<T::W_M, T::W_N, T::W_K>{},
        mfma_adaptor_swap_ab{});
    using MMA = typename decltype(mma)::MMA;
    using AFragment = typename MMA::vtype_a;
    using BFragment = typename MMA::vtype_b;
    constexpr int ELEM_C = MMA::elem_c;
    static_assert(sizeof(typename decltype(mma)::vtype_c) == T::E_M * T::E_N * ELEM_C * sizeof(D_ACC));
    constexpr int a_chunks = sizeof(AFragment) / T::VEC_LDS_A;   // LDS reads per operand fragment
    constexpr int b_chunks = sizeof(BFragment) / T::VEC_LDS_B;

    AFragment v_a[T::H_M][T::E_M];
    BFragment v_b[T::H_N][T::E_N];
    opus::array<typename MMA::vtype_c, T::E_M * T::E_N> v_c[T::H_M][T::H_N];

    // Global -> LDS: A / B copies (LDS DMA) into the two K slots.
    // XOR swizzles of the LDS slots, which hold 8 rows of 128 bytes each, so rows land on
    // the same banks. A_T / B_T (K rows of M / N, TR8 reads): rows k and k+2 are 256 bytes
    // apart and the 16 lanes that read one chunk from 8 rows conflict 4-way; store chunk c
    // of row k at c ^ (k / 2). K-contiguous (M / N rows of K, ds_read_b128): store chunk c
    // of row r at c ^ (r % 4) (see SMEM_SLOT_K). The LDS DMA writes lane l to row l / 8,
    // position l % 8, so that lane fetches source chunk (l % 8) ^ f(l / 8).
    const int tr_copy_lane_id = (lane_id & ~7) | ((lane_id & 7) ^ (lane_id >> 4));
    const int k_copy_lane_id = (lane_id & ~7) | ((lane_id & 7) ^ ((lane_id >> 3) & 3));
    auto u_ga = make_layout_ga<T>(T::A_T ? tr_copy_lane_id : k_copy_lane_id, wave_id_m, wave_id_n, kargs.stride_a);
    auto u_gb = make_layout_gb<T>(T::B_T ? tr_copy_lane_id : k_copy_lane_id, wave_id_m, wave_id_n, kargs.stride_b);
    auto u_sa = make_layout_sa<T>(wave_id_m, wave_id_n);
    auto u_sb = make_layout_sb<T>(wave_id_m, wave_id_n);
    auto sa_offset = [&](int stage, int half_tile_m) { return (stage * T::H_M + half_tile_m) * smem_a_elem; };
    auto sb_offset = [&](int stage, int half_tile_n) { return (stage * T::H_N + half_tile_n) * smem_b_elem; };
    const auto ga_copy_offsets = layout_to_offsets<T::VEC_A>(u_ga);
    const auto sa_copy_offsets = layout_to_offsets<T::VEC_A>(u_sa);

    // ---- Cold code: the prologue's copies of K tiles 0 and 1, and the fix-ups ----
    // What only cold code needs (the fix-ups, the scale panel fill, the epilogue) is
    // parked in LDS here and read back there, instead of being kept in SGPRs across the
    // main loop, which has none to spare. Every lane stores the same values, so a wave
    // reads back its own without a barrier.
    enum : int {
        P_ROW, P_COL, P_STEP, P_ROWS, P_COLS, P_FIX, P_M, P_N, P_K, P_STRIDE_A, P_STRIDE_B, P_STRIDE_C,
        P_STRIDE_SFB, P_SFA_BYTES, P_SFB_BYTES, P_A, P_A_HI, P_B, P_B_HI, P_C, P_C_HI, P_SFA, P_SFA_HI,
        P_SFB, P_SFB_HI, P_COUNT
    };
    // P_FIX bits: a K tile needs a fix-up of A (1) / B (2) when it is one of the last two,
    // of A (4) / B (8) when it is the last; scaleA has a partial 16-row group (16).
    const int fix_mask_live = (T::A_T ? (half_rows % 16 != 0 ? 1 : 0) : (k_partial ? 4 : 0))
        | (T::B_T ? (c_cols % 16 != 0 ? 2 : 0) : (k_partial ? 8 : 0)) | (half_rows % 16 != 0 ? 16 : 0);
    __shared__ __attribute__((aligned(16))) int smem_parked[32];
    static_assert(P_COUNT <= 32);
    {
        OPUS_LDS_ADDR int* park = reinterpret_cast<OPUS_LDS_ADDR int*>(reinterpret_cast<uintptr_t>(smem_parked));
        const auto lo = [](const void* ptr) { return static_cast<int>(reinterpret_cast<uintptr_t>(ptr)); };
        const auto hi = [](const void* ptr) { return static_cast<int>(reinterpret_cast<uintptr_t>(ptr) >> 32); };
        park[P_ROW] = row; park[P_COL] = col; park[P_STEP] = row_step; park[P_ROWS] = half_rows; park[P_COLS] = c_cols;
        park[P_FIX] = fix_mask_live;
        park[P_M] = kargs.m; park[P_N] = kargs.n; park[P_K] = kargs.k;
        park[P_STRIDE_A] = kargs.stride_a; park[P_STRIDE_B] = kargs.stride_b; park[P_STRIDE_C] = kargs.stride_c;
        park[P_STRIDE_SFB] = kargs.stride_sfb;
        park[P_SFA_BYTES] = kargs.stride_sfa_batch; park[P_SFB_BYTES] = kargs.stride_sfb_batch;
        park[P_A] = lo(kargs.ptr_a); park[P_A_HI] = hi(kargs.ptr_a);
        park[P_B] = lo(kargs.ptr_b); park[P_B_HI] = hi(kargs.ptr_b);
        park[P_C] = lo(kargs.ptr_c); park[P_C_HI] = hi(kargs.ptr_c);
        park[P_SFA] = lo(kargs.ptr_sfa); park[P_SFA_HI] = hi(kargs.ptr_sfa);
        park[P_SFB] = lo(kargs.ptr_sfb); park[P_SFB_HI] = hi(kargs.ptr_sfb);
    }
    // A parked value in every lane (a VGPR), as a scalar, and a parked pointer.
    auto parked_v = [&](int index) __attribute__((always_inline)) {
        volatile OPUS_LDS_ADDR int* park = reinterpret_cast<volatile OPUS_LDS_ADDR int*>(reinterpret_cast<uintptr_t>(smem_parked));
        return park[index];
    };
    auto parked = [&](int index) __attribute__((always_inline)) {
        return static_cast<int>(__builtin_amdgcn_readfirstlane(parked_v(index)));
    };
    auto parked_ptr = [&](int index) __attribute__((always_inline)) {
        const uint64_t bits = (static_cast<uint64_t>(static_cast<unsigned>(parked(index + 1))) << 32)
            | static_cast<unsigned>(parked(index));
        return reinterpret_cast<const char*>(bits);
    };
    // The same parameters from the live values, for the prologue (which runs before the
    // main loop and has them in registers): a parked read is an LDS round trip.
    auto live = [&](int index) __attribute__((always_inline)) -> int {
        switch (index) {
        case P_ROW: return row;
        case P_COL: return col;
        case P_STEP: return row_step;
        case P_ROWS: return half_rows;
        case P_COLS: return c_cols;
        case P_FIX: return fix_mask_live;
        case P_M: return kargs.m;
        case P_N: return kargs.n;
        case P_K: return kargs.k;
        case P_STRIDE_A: return kargs.stride_a;
        case P_STRIDE_B: return kargs.stride_b;
        case P_STRIDE_C: return kargs.stride_c;
        case P_STRIDE_SFB: return kargs.stride_sfb;
        case P_SFA_BYTES: return kargs.stride_sfa_batch;
        default: return kargs.stride_sfb_batch;
        }
    };
    auto live_ptr = [&](int index) __attribute__((always_inline)) -> const char* {
        const void* ptr = index == P_A ? kargs.ptr_a : index == P_B ? kargs.ptr_b : index == P_C ? kargs.ptr_c
            : index == P_SFA ? kargs.ptr_sfa : kargs.ptr_sfb;
        return static_cast<const char*>(ptr);
    };
    // Cold code takes `use_parked` (a number<bool>): get / get_ptr then read the parked
    // value or the live one.
    auto get = [&](auto use_parked, int index) __attribute__((always_inline)) {
        if constexpr (decltype(use_parked)::value) return parked(index);
        else return live(index);
    };
    auto get_ptr = [&](auto use_parked, int index) __attribute__((always_inline)) {
        if constexpr (decltype(use_parked)::value) return parked_ptr(index);
        else return live_ptr(index);
    };
    // The wave index for cold code, from the thread id again rather than from a scalar
    // kept across the main loop.
    auto cold_wave_id = [&]() __attribute__((always_inline)) { return static_cast<int>(thread_id_x()) / T::WARP_SIZE; };
    // Into a VGPR: per-lane arithmetic on a value every lane shares then stays in VGPRs.
    auto cold_v = [](int x) __attribute__((always_inline)) {
        asm volatile("" : "+v"(x));
        return x;
    };
    // Bytes [o, o + rem) of g as a 16-byte chunk, zero from rem on; a zero chunk where !ok.
    // rem (1..15) is the same for every lane, so the loads are of 8 / 4 / 2 / 1 bytes at
    // fixed places and none of them straddles the end of the view.
    auto load_head = [&](auto& g, int o, int rem, bool ok) __attribute__((always_inline)) {
        using u64x2_t = vector_t<unsigned long long, 2>;
        const int at4 = rem & 8, at2 = rem & 12, at1 = rem & 14;
        const auto q8 = __builtin_bit_cast(unsigned long long, load<8>(g, ok && (rem & 8) ? o : OOB));
        const auto q4 = static_cast<unsigned long long>(__builtin_bit_cast(unsigned, load<4>(g, ok && (rem & 4) ? o + at4 : OOB)));
        const auto q2 = static_cast<unsigned long long>(__builtin_bit_cast(unsigned short, load<2>(g, ok && (rem & 2) ? o + at2 : OOB)));
        const auto q1 = static_cast<unsigned long long>(__builtin_bit_cast(unsigned char, load<1>(g, ok && (rem & 1) ? o + at1 : OOB)));
        // The 4 / 2 / 1-byte pieces follow the 8-byte one when there is one.
        const unsigned long long rest = (q4 << ((at4 & 7) * 8)) | (q2 << ((at2 & 7) * 8)) | (q1 << ((at1 & 7) * 8));
        return __builtin_bit_cast(vector_t<D_A, 16>, (rem & 8) ? u64x2_t{q8, rest} : u64x2_t{rest, 0ull});
    };
    // One operand of K tile tile_k into LDS stage `slot`, through an exact view of each
    // half, followed (once the copies have landed) by the rewrite of the 16-byte chunks
    // that the copy could not load whole: every lane then stores its chunk again from a
    // register, the chunks with 1..15 valid bytes from exact partial loads.
    //   K-contiguous, rows [first, first + rows) of the half: the view ends with the K bytes
    //   of the last valid row. The last K tile's chunk that holds K is rewritten (its copy
    //   ran into the next row, or was rejected) and the chunks past K become zero.
    //   A_T / B_T, `left` columns from the half's first one to the end of the operand: the
    //   view ends with the operand. The 16-column group that holds the last column is
    //   rewritten where the copy was rejected.
    const int k_chunk_id = (lane_id & 7) ^ ((lane_id >> 3) & 3);   // K chunk as k_copy_lane_id
    const int tr_chunk_id = (lane_id & 7) ^ (lane_id >> 4);        // M / N chunk as tr_copy_lane_id
    // Cold code reads each parked value where it uses it, so that few are in SGPRs at once.
    auto exact_view = [&](auto transposed_i, auto src, const char* base, int first, int rows, int left, int stride, int tile_k) __attribute__((always_inline)) {
        const auto* ptr = reinterpret_cast<const D_A*>(base);
        if constexpr (decltype(transposed_i)::value) {
            const int64_t k_rows = int64_t(get(src, P_K)) - int64_t(tile_k) * T::B_K;
            const int64_t rest = (k_rows - 1) * stride + left;
            return make_gmem(ptr + (int64_t(tile_k) * T::B_K * stride + first),
                rest <= 0 ? 0u : rest > VIEW_MAX ? VIEW_MAX : static_cast<unsigned>(rest));
        } else {
            const int k_bytes = tile_k == loops - 1 ? k_tail : T::B_K;
            return make_gmem(ptr + (int64_t(first) * stride + tile_k * T::B_K),
                rows > 0 ? static_cast<unsigned>(rows - 1) * stride + k_bytes : 0u);
        }
    };
    // p_ptr / p_stride / p_total: the parked operand pointer, its row pitch and its rows
    // (columns). first(half) / rows(half): the half's first row (column) of the operand
    // and how many of its rows (columns) are valid.
    auto half_view = [&](auto transposed_i, auto src, int p_ptr, int p_stride, int p_total, auto&& first, auto&& rows, int half, int tile_k) __attribute__((always_inline)) {
        const int at = first(half);
        return exact_view(transposed_i, src, get_ptr(src, p_ptr), at, rows(half), get(src, p_total) - at, get(src, p_stride), tile_k);
    };
    auto copy_operand = [&](auto transposed_i, auto halves_i, auto src, int p_ptr, int p_stride, int p_total,
        auto&& first, auto&& rows, const auto& u_g, const auto& u_s, OPUS_LDS_ADDR char* slot, int slot_half_bytes, int tile_k) __attribute__((always_inline)) {
        static_for<decltype(halves_i)::value>([&](auto half_i) {
            constexpr int half = decltype(half_i)::value;
            auto g = half_view(transposed_i, src, p_ptr, p_stride, p_total, first, rows, half, tile_k);
            async_load<T::VEC_A>(g, slot, u_g, u_s + half * slot_half_bytes);
            __builtin_amdgcn_sched_barrier(0);
        });
    };
    auto fix_operand = [&](auto transposed_i, auto halves_i, auto src, int p_ptr, int p_stride, int p_total,
        auto&& first, auto&& rows, const auto& u_g, const auto& u_s, OPUS_LDS_ADDR char* slot, int slot_half_bytes, int tile_k) __attribute__((always_inline)) {
        constexpr bool transposed = decltype(transposed_i)::value;
        const auto g_offsets = layout_to_offsets<T::VEC_A>(u_g);
        const auto s_offsets = layout_to_offsets<T::VEC_A>(u_s);
        const int k_bytes = tile_k == loops - 1 ? k_tail : T::B_K;
        auto dst = s_a;
        dst.ptr = reinterpret_cast<decltype(dst.ptr)>(slot);
        static_for<decltype(halves_i)::value>([&](auto half_i) {
            constexpr int half = decltype(half_i)::value;
            if constexpr (transposed) {
                // Only the K rows within 16 bytes of the operand's end can have had the
                // group that holds the last column rejected: K rows from first_row on.
                const int64_t k_left = int64_t(get(src, P_K)) - int64_t(tile_k) * T::B_K;
                const int64_t first_row = k_left - 1 - 15 / get(src, p_stride);
                if (rows(half) % 16 == 0) return;
                auto g = half_view(transposed_i, src, p_ptr, p_stride, p_total, first, rows, half, tile_k);
                const int valid = cold_v(rows(half)), k_rows = cold_v(k_bytes);
                static_for<4>([&](auto pass_i) {
                    constexpr int pass = decltype(pass_i)::value;
                    // The pass holds K rows pass * 32 .. + 31 of the tile.
                    if (pass * (T::B_K / 4) + (T::B_K / 4) <= first_row || pass * (T::B_K / 4) >= k_bytes) return;
                    // The lane holds K row k_local, columns tr_chunk_id * 16.. of the half.
                    const int k_local = pass * (T::B_K / 4) + cold_wave_id() * 8 + lane_id / 8;
                    const int have = k_local < k_rows ? valid - tr_chunk_id * 16 : 0;
                    const auto whole = load<16>(g, g_offsets[pass]);
                    const auto head = load_head(g, g_offsets[pass], valid % 16, have > 0 && have < 16);
                    store<16>(dst, have < 16 ? head : whole, s_offsets[pass] + half * slot_half_bytes + lane_id * 16);
                    __builtin_amdgcn_sched_barrier(0);
                });
            } else if (get(src, P_K) >= 16) {
                // Every lane loads the 16 bytes that end at or before K of its own row,
                // tail_shift bytes before its chunk (never past the row), and shifts them
                // right by as many bytes, which zero-fills from K on. tail_shift is 0 for a
                // chunk below K, which is rewritten unchanged. The view starts at the rows'
                // first K byte, so the shifted load may begin in the previous K tile.
                const int stride = get(src, p_stride), valid = rows(half);
                auto g = make_gmem(reinterpret_cast<const D_A*>(get_ptr(src, p_ptr)) + int64_t(first(half)) * stride,
                    valid > 0 ? static_cast<unsigned>(valid - 1) * stride + get(src, P_K) : 0u);
                const int excess = k_chunk_id * 16 + 16 - cold_v(k_bytes);
                const int tail_shift = excess > 0 ? excess : 0;
                const int at = cold_v(tile_k * T::B_K) - tail_shift;
                static_for<4>([&](auto pass_i) {
                    constexpr int pass = decltype(pass_i)::value;
                    using u64x2_t = vector_t<unsigned long long, 2>;
                    const auto q = __builtin_bit_cast(u64x2_t, load<16>(g, g_offsets[pass] + at));
                    const unsigned bits = tail_shift >= 16 ? 128u : static_cast<unsigned>(tail_shift) * 8u;
                    const unsigned b = bits & 63u;
                    const unsigned long long carry = (q[1] << 1) << (63u - b);  // q[1] << (64 - b), 0 for b = 0
                    const unsigned long long lo = bits >= 128u ? 0ull : bits >= 64u ? q[1] >> b : (q[0] >> b) | carry;
                    const unsigned long long hi = bits >= 64u ? 0ull : q[1] >> b;
                    store<16>(dst, __builtin_bit_cast(vector_t<D_A, 16>, u64x2_t{lo, hi}),
                        s_offsets[pass] + half * slot_half_bytes + lane_id * 16);
                });
            } else {
                // K < 16: a row has no 16 bytes to shift from. Chunk 0 holds K bytes.
                auto g = half_view(transposed_i, src, p_ptr, p_stride, p_total, first, rows, half, tile_k);
                const int k_rows = cold_v(k_bytes);
                static_for<4>([&](auto pass_i) {
                    constexpr int pass = decltype(pass_i)::value;
                    const auto head = load_head(g, g_offsets[pass], k_rows, k_chunk_id == 0);
                    store<16>(dst, head, s_offsets[pass] + half * slot_half_bytes + lane_id * 16);
                    __builtin_amdgcn_sched_barrier(0);
                });
            }
        });
    };
    // K tile tile_k into LDS stage `stage`: copy_exact issues the copies, fix_exact (once
    // they have landed) rewrites the chunks they could not load whole.
    auto exact_operands = [&](auto&& op_a, auto&& op_b, auto src, int tile_k, int stage) __attribute__((always_inline)) {
        auto a_first = [&](int half) { return get(src, P_ROW) + half * get(src, P_STEP); };
        auto a_rows = [&](int half) { return get(src, P_ROWS); };
        auto b_first = [&](int half) { return get(src, P_COL) + half * T::HALF_B_N; };
        auto b_rows = [&](int half) {
            const int rows = get(src, P_COLS) - half * T::HALF_B_N;
            return rows < 0 ? 0 : rows > T::HALF_B_N ? T::HALF_B_N : rows;
        };
        op_a(number<T::A_T ? 1 : 0>{}, number<T::H_M>{}, src, P_A, P_STRIDE_A, P_M,
            a_first, a_rows, u_ga, u_sa, s_a.ptr + sa_offset(stage, 0), smem_a_elem, tile_k);
        op_b(number<T::B_T ? 1 : 0>{}, number<T::H_N>{}, src, P_B, P_STRIDE_B, P_N,
            b_first, b_rows, u_gb, u_sb, s_b.ptr + sb_offset(stage, 0), smem_b_elem, tile_k);
    };
    auto copy_exact = [&](auto src, int tile_k, int stage) __attribute__((always_inline)) {
        exact_operands(copy_operand, copy_operand, src, tile_k, stage);
    };
    // The rewrite is needed when some 16-byte chunk of the K tile has 1..15 valid bytes
    // and may have been rejected: within 16 bytes of the operand's end, i.e. in one of
    // the last two K tiles (A_T / B_T; in the last one unless the row pitch is below 16),
    // or the chunk that holds K (K-contiguous). fix_mask: the parked P_FIX.
    auto a_needs_fix = [&](int fix_mask, int tile_k) {
        return ((fix_mask & 1) && tile_k >= loops - 2) || ((fix_mask & 4) && tile_k == loops - 1);
    };
    auto b_needs_fix = [&](int fix_mask, int tile_k) {
        return ((fix_mask & 2) && tile_k >= loops - 2) || ((fix_mask & 8) && tile_k == loops - 1);
    };
    auto needs_fix = [&](int fix_mask, int tile_k) { return a_needs_fix(fix_mask, tile_k) || b_needs_fix(fix_mask, tile_k); };
    auto fix_exact = [&](auto src, int fix_mask, int tile_k, int stage) __attribute__((always_inline)) {
        auto skip = [](auto&&...) {};
        if (a_needs_fix(fix_mask, tile_k)) exact_operands(fix_operand, skip, src, tile_k, stage);
        if (b_needs_fix(fix_mask, tile_k)) exact_operands(skip, fix_operand, src, tile_k, stage);
    };

    // One B copy pass with its repeat coordinate fixed, leaving one contiguous vector for
    // async_load; the uniform half / K tile offset goes to SOFFSET, so each copy keeps a
    // loop-invariant VGPR address and B's buffer resource stays in SGPRs.
    auto copy_b_pass = [&](auto& g_b, OPUS_LDS_ADDR char* base, auto pass_i, int half, int soffset) {
        constexpr int pass = decltype(pass_i)::value;
        const auto u_gb_copy = make_layout<T::VEC_B>(u_gb.shape(), u_gb.stride(),
            merge_peepholed_tuple(u_gb.coord(), make_tuple(number<pass>{}, underscore{})));
        const auto u_sb_copy = make_layout<T::VEC_B>(u_sb.shape(), u_sb.stride(),
            merge_peepholed_tuple(u_sb.coord(), make_tuple(number<pass>{}, underscore{})));
        static_assert(layout_load_traits<decltype(u_gb_copy), T::VEC_B>::r_elem.value == 1);
        async_load<T::VEC_B>(g_b, base, u_gb_copy, u_sb_copy + sb_offset(0, half), soffset);
    };

    // LDS -> registers: A / B operand fragment reads.
    auto u_ra = make_layout_ra<T>(lane_id, wave_id_m);
    auto u_rb = make_layout_rb<T>(lane_id, wave_id_n);
    // Lane l reads row (l % 16) / 2 of its slot. A_T / B_T (TR8): chunk c = mi * T_M +
    // wave_id_m (ni * T_N + wave_id_n) moved to c ^ (row / 2). K-contiguous: the lane reads
    // K chunks l / 16 and l / 16 + 4, moved to c ^ (row % 4); the XOR (< 4) leaves the + 4
    // alone. Either way the shift is constant per lane and fragment.
    const int tr_read_xor = (lane_id % 16) / 4;
    const int k_chunk = lane_id / 16;
    const int k_shift = ((k_chunk ^ ((lane_id % 16) / 2 % 4)) - k_chunk) * 16;
    auto ra_shift = [&](int mi) {
        const int chunk = mi * T::T_M + wave_id_m;
        return T::A_T ? ((chunk ^ tr_read_xor) - chunk) * 16 : k_shift;
    };
    auto rb_shift = [&](int ni) {
        const int chunk = ni * T::T_N + wave_id_n;
        return T::B_T ? ((chunk ^ tr_read_xor) - chunk) * 16 : k_shift;
    };
    // LDS reads of operand fragment chunks [first, first + count). A_T / B_T read with
    // ds_read_tr8 through the builtin (opus' tr_load is inline asm), so the result can
    // go straight to its AGPRs and be scheduled among the MFMAs. Each read is addressed
    // as base + delta: the per-lane base is computed once and the read's compile-time
    // delta (layout_imm_offsets_v) stays the ds_read offset immediate.
    const int ra_base = layout_to_offsets<T::VEC_LDS_A>(u_ra)[0];
    const int rb_base = layout_to_offsets<T::VEC_LDS_B>(u_rb)[0];
    constexpr auto ra_deltas = layout_imm_offsets_v<decltype(u_ra), T::VEC_LDS_A>;
    constexpr auto rb_deltas = layout_imm_offsets_v<decltype(u_rb), T::VEC_LDS_B>;
    using i32x2_t = opus::vector_t<opus::i32_t, 2>;
    auto tr8 = [&](auto& sm_, int base, int delta) {
        return __builtin_amdgcn_ds_read_tr8_b64_v2i32(reinterpret_cast<OPUS_LDS_ADDR i32x2_t*>(sm_.ptr + base + delta));
    };
    auto read_a_chunks = [&](auto& sm_, auto mi_i, auto first_i, auto count_i, int ofs) {
        constexpr int mi = decltype(mi_i)::value, first = decltype(first_i)::value, count = decltype(count_i)::value;
        vector_t<D_A, count * T::VEC_LDS_A> raw;
        static_for<count>([&](auto c) {
            const int base = ra_base + ra_shift(mi) + ofs;
            constexpr int delta = ra_deltas[mi * a_chunks + first + c.value] - ra_deltas[0];
            if constexpr (T::A_T)
                set_slice(raw, __builtin_bit_cast(vector_t<D_A, T::VEC_LDS_A>, tr8(sm_, base, delta)),
                    number<c.value * T::VEC_LDS_A>{}, number<(c.value + 1) * T::VEC_LDS_A>{});
            else
                set_slice(raw, load<T::VEC_LDS_A>(sm_, base + delta),
                    number<c.value * T::VEC_LDS_A>{}, number<(c.value + 1) * T::VEC_LDS_A>{});
        });
        return raw;
    };
    auto read_b_chunks = [&](auto& sm_, auto ni_i, auto first_i, auto count_i, int ofs) {
        constexpr int ni = decltype(ni_i)::value, first = decltype(first_i)::value, count = decltype(count_i)::value;
        vector_t<D_B, count * T::VEC_LDS_B> raw;
        static_for<count>([&](auto c) {
            const int base = rb_base + rb_shift(ni) + ofs;
            constexpr int delta = rb_deltas[ni * b_chunks + first + c.value] - rb_deltas[0];
            if constexpr (T::B_T)
                set_slice(raw, __builtin_bit_cast(vector_t<D_B, T::VEC_LDS_B>, tr8(sm_, base, delta)),
                    number<c.value * T::VEC_LDS_B>{}, number<(c.value + 1) * T::VEC_LDS_B>{});
            else
                set_slice(raw, load<T::VEC_LDS_B>(sm_, base + delta),
                    number<c.value * T::VEC_LDS_B>{}, number<(c.value + 1) * T::VEC_LDS_B>{});
        });
        return raw;
    };
    auto read_a_fragment = [&](auto& sm_, auto mi_i, int ofs) {
        return __builtin_bit_cast(AFragment, read_a_chunks(sm_, mi_i, number<0>{}, number<a_chunks>{}, ofs));
    };
    auto read_b_fragment = [&](auto& sm_, auto ni_i, int ofs) {
        return __builtin_bit_cast(BFragment, read_b_chunks(sm_, ni_i, number<0>{}, number<b_chunks>{}, ofs));
    };

    // Scales: global -> LDS panel -> registers. Cache the same 64 K128 columns as NT.
    // SFA is packed in VGPRs before publication; consumers read both M/N halves in one
    // LDS pair.
    constexpr int scale_panel_mask = T::SCALE_PANEL_K_CAPACITY - 1;
    static_assert((T::SCALE_PANEL_K_CAPACITY & scale_panel_mask) == 0);
    const auto u_gsfa = make_layout_gsfa<T>(lane_id, wave_id_m, wave_id_n, kargs.stride_sfa);
    const auto u_ssfa = make_layout_ssfa<T>(lane_id, wave_id_m, wave_id_n);
    const auto u_rsfa = make_layout_rsfa<T, T::SFA_READ_BYTES>(lane_id, wave_id_m);
    const auto u_gsfb = make_layout_gsfb<T>(lane_id, wave_id, kargs.stride_sfb);
    const auto u_ssfb = make_layout_ssfb<T>(lane_id, wave_id);
    const auto u_rsfb = make_layout_rsfb<T, T::SFB_READ_BYTES>();
    const auto sfa_gmem_offsets = layout_to_offsets<T::VEC_SCALE_A>(u_gsfa);
    const auto sfa_smem_offsets = layout_to_offsets<T::VEC_SF>(u_ssfa);
    // The lanes of half 1 (lane bit 3) read scaleA row_step rows below half 0, not 128.
    const int sfa_half_offset = (lane_id & 8) ? row_step - T::HALF_B_M : 0;
    constexpr int sfa_lds_word_stride = T::VEC_SF * (T::B_M / T::HALF_B_M) * T::E_M;
    const int lane_in_quad = lane_id % 4;
    const unsigned pair_byte_select = (lane_in_quad % 2) ? 0x03070105u : 0x06020400u;
    const unsigned quad_byte_select = (lane_in_quad / 2) ? 0x03020706u : 0x05040100u;

    // src: the prologue fills the first panel from the live parameters, a refill inside
    // the main loop from the parked ones.
    auto fill_scale_panel = [&](auto src, int panel_begin) {
        const int row_ = get(src, P_ROW), col_ = get(src, P_COL);
        const int stride_sfa = get(src, P_M), stride_sfb = get(src, P_STRIDE_SFB);
        const int fix_mask = get(src, P_FIX), half_rows_ = get(src, P_ROWS);
        const int64_t sfb_offset = T::B_T ? int64_t(col_ / T::GROUP_N) : int64_t(col_ / T::GROUP_N) * stride_sfb;
        const unsigned sfa_bytes = static_cast<unsigned>(get(src, P_SFA_BYTES) - row_);
        auto g_sfa = make_gmem(reinterpret_cast<const D_SF*>(get_ptr(src, P_SFA)) + row_, sfa_bytes);
        auto g_sfb = make_gmem(reinterpret_cast<const D_SF*>(get_ptr(src, P_SFB)) + sfb_offset,
            static_cast<unsigned>(get(src, P_SFB_BYTES) - sfb_offset));
        vector_t<D_SF, T::VEC_SCALE_A> sfa_panel_raw[T::SFA_PASSES_PER_CACHE_PANEL];
        static_for<T::SFA_PASSES_PER_CACHE_PANEL>([&](auto pass_i) {
            constexpr int pass = decltype(pass_i)::value;
            const int first_k_group = panel_begin + pass * T::SFA_K_COLUMNS_PER_PASS
                + wave_id * T::SFA_K_COLUMNS_PER_WAVE;
            sfa_panel_raw[pass] = {};
            // The bounded resource returns zero for the final partial pass's
            // K columns past loops, without reading into the next batch.
            if (first_k_group < loops)
                sfa_panel_raw[pass] = load<T::VEC_SCALE_A>(g_sfa,
                    sfa_gmem_offsets[pass] + sfa_half_offset + panel_begin * stride_sfa);
        });
        // The last K group's last 16 rows end with scaleA when M is not a multiple of 16:
        // that load is rejected, so its valid rows are reloaded exactly.
        if (fix_mask & 16) {
            const int rows = cold_v(half_rows_), bytes = cold_v(static_cast<int>(sfa_bytes)), panel = cold_v(panel_begin);
            const int groups = cold_v(loops);
            static_for<T::SFA_PASSES_PER_CACHE_PANEL>([&](auto pass_i) {
                constexpr int pass = decltype(pass_i)::value;
                const int o = sfa_gmem_offsets[pass] + sfa_half_offset + panel * stride_sfa;
                const int k_group = panel + pass * T::SFA_K_COLUMNS_PER_PASS
                    + cold_wave_id() * T::SFA_K_COLUMNS_PER_WAVE + lane_id / T::SFA_LANES_PER_K_COLUMN;
                const int first_row = (((lane_id & 3) << 1) | ((lane_id & 4) >> 2)) * T::VEC_SCALE_A;   // in its half
                const int have = k_group < groups ? rows - first_row : 0;
                const bool denied = static_cast<unsigned>(o) + T::VEC_SCALE_A > static_cast<unsigned>(bytes);
                const bool reload = denied && have > 0 && have < T::VEC_SCALE_A;
                const auto head = __builtin_bit_cast(vector_t<D_SF, T::VEC_SCALE_A>,
                    load_head(g_sfa, o, rows % 16, reload));
                if (reload) sfa_panel_raw[pass] = head;
            });
        }
        D_SF_PACK raw_b = 0;
        if (wave_id < T::SCALE_N_HALVES && panel_begin + lane_id < loops)
            raw_b = static_cast<D_SF_PACK>(load<1>(g_sfb,
                u_gsfb + (T::B_T ? panel_begin * stride_sfb : panel_begin))[0]);

        // Global reads must finish before DPP/byte permutation and LDS stores.
        s_waitcnt_vmcnt(number<0>{});
        static_for<T::SFA_PASSES_PER_CACHE_PANEL>([&](auto pass_i) {
            constexpr int pass = decltype(pass_i)::value;
            const int first_k_group = panel_begin + pass * T::SFA_K_COLUMNS_PER_PASS
                + wave_id * T::SFA_K_COLUMNS_PER_WAVE;
            if (first_k_group < loops) {
                const auto raw_words = __builtin_bit_cast(vector_t<D_SF_PACK, 4>, sfa_panel_raw[pass]);
                static_for<4>([&](auto word_i) {
                    constexpr int word = decltype(word_i)::value;
                    const D_SF_PACK adjacent = mov_dpp(raw_words[word], number<0xb1>{});
                    const D_SF_PACK paired = __builtin_amdgcn_perm(adjacent, raw_words[word], pair_byte_select);
                    const D_SF_PACK opposite = mov_dpp(paired, number<0x4e>{});
                    const D_SF_PACK packed = __builtin_amdgcn_perm(opposite, paired, quad_byte_select);
                    store<T::VEC_SF>(s_sfa,
                        __builtin_bit_cast(vector_t<D_SF, T::VEC_SF>, packed),
                        sfa_smem_offsets[pass] + word * sfa_lds_word_stride);
                });
            }
        });
        if (wave_id < T::SCALE_N_HALVES)
            store<T::VEC_SF>(s_sfb,
                __builtin_bit_cast(vector_t<D_SF, T::VEC_SF>, raw_b), u_ssfb);
        s_waitcnt_lgkmcnt(number<0>{});
        sync_threads();
    };

    vector_t<D_SF_PACK, T::H_M> v_sfa;
    vector_t<D_SF_PACK, T::H_N> v_sfb;
    auto load_scales = [&](int tile) {
        v_sfa = __builtin_bit_cast(vector_t<D_SF_PACK, T::H_M>,
            load<T::SFA_READ_BYTES>(s_sfa,
                u_rsfa + (tile & scale_panel_mask) * T::SFA_PANEL_PITCH));
        v_sfb = __builtin_bit_cast(vector_t<D_SF_PACK, T::H_N>,
            load<T::SFB_READ_BYTES>(s_sfb,
                u_rsfb + (tile & scale_panel_mask) * T::SCALE_N_HALVES * T::VEC_SF));
    };

    // Prologue
    // Ki computes entirely from registers, Ki+1 is read from one LDS slot,
    // and Ki+2 is copied into the other. Prime both slots before computing.
    // K tiles 0 and 1 go to stages 0 and 1 (exact copies: this is outside the MFMA
    // schedule anyway). fill_scale_panel's barrier publishes them.
#pragma clang loop unroll(disable)
    for (int t = 0; t < 2 && t < loops; ++t)
        copy_exact(number<false>{}, t, t);
    if (needs_fix(fix_mask_live, 0) || (loops > 1 && needs_fix(fix_mask_live, 1))) {
        s_waitcnt_vmcnt(number<0>{});
#pragma clang loop unroll(disable)
        for (int t = 0; t < 2 && t < loops; ++t)
            fix_exact(number<false>{}, fix_mask_live, t, t);
        s_waitcnt_lgkmcnt(number<0>{});
    }
    fill_scale_panel(number<false>{}, 0);

    static_for<2>([&](auto half_i) {
        constexpr int half = decltype(half_i)::value;
        if constexpr (half < T::H_M)
        static_for<T::E_M>([&](auto mi_i) {
            constexpr int mi = decltype(mi_i)::value;
            v_a[half][mi] = read_a_fragment(s_a, mi_i, sa_offset(0, half));
        });
        if constexpr (half < T::H_N)
        static_for<T::E_N>([&](auto ni_i) {
            constexpr int ni = decltype(ni_i)::value;
            v_b[half][ni] = read_b_fragment(s_b, ni_i, sb_offset(0, half));
        });
    });
    load_scales(0);
    // Every wave must finish reading K0 before its LDS slot can hold K2.
    s_waitcnt_lgkmcnt(number<0>{});
    sync_threads();
    int stage = 0;

    // Main loop
    // One K128 iteration: MFMA K_i, read K_i+1, and prefetch K_i+2.
    auto main_loop_iteration = [&](int tile, auto first_tile, auto next_tile, auto later_tile,
        OPUS_LDS_ADDR char* __restrict__ read_a,
        OPUS_LDS_ADDR char* __restrict__ read_b,
        OPUS_LDS_ADDR char* __restrict__ write_a,
        OPUS_LDS_ADDR char* __restrict__ write_b) {
        constexpr bool first_k = decltype(first_tile)::value;
        auto next_s_a = s_a;
        auto next_s_b = s_b;
        next_s_a.ptr = read_a;
        next_s_b.ptr = read_b;
        const int future_tile = tile + 2;
        auto prefetch = [&](auto part_i, auto pass_i) {
            if constexpr (first_k) {
                if (loops < 3) return;
            }
            constexpr int part = decltype(part_i)::value;
            constexpr int pass = decltype(pass_i)::value;
            constexpr int half = part < T::H_M ? part : part - T::H_M;
            auto g_a = a_copy_view(future_tile);
            auto g_b = b_copy_view(future_tile);
            if constexpr (NN_SCHEDULE) {
                // NN: fix the repeat coordinates, leaving one contiguous vector for
                // async_load; the uniform tile offset goes to SOFFSET (as NT), so each
                // copy keeps a loop-invariant VGPR address.
                if constexpr (part < T::H_M) {
                    const auto u_ga_copy = make_layout<T::VEC_A>(u_ga.shape(), u_ga.stride(),
                        merge_peepholed_tuple(u_ga.coord(), make_tuple(number<pass>{}, underscore{})));
                    const auto u_sa_copy = make_layout<T::VEC_A>(u_sa.shape(), u_sa.stride(),
                        merge_peepholed_tuple(u_sa.coord(), make_tuple(number<pass>{}, underscore{})));
                    static_assert(layout_load_traits<decltype(u_ga_copy), T::VEC_A>::r_elem.value == 1);
                    async_load<T::VEC_A>(g_a, s_a.ptr,
                        u_ga_copy, u_sa_copy + sa_offset(stage, half), a_copy_soffset(half, future_tile));
                } else {
                    const auto u_gb_copy = make_layout<T::VEC_B>(u_gb.shape(), u_gb.stride(),
                        merge_peepholed_tuple(u_gb.coord(), make_tuple(number<pass>{}, underscore{})));
                    const auto u_sb_copy = make_layout<T::VEC_B>(u_sb.shape(), u_sb.stride(),
                        merge_peepholed_tuple(u_sb.coord(), make_tuple(number<pass>{}, underscore{})));
                    static_assert(layout_load_traits<decltype(u_gb_copy), T::VEC_B>::r_elem.value == 1);
                    async_load<T::VEC_B>(g_b, s_b.ptr,
                        u_gb_copy, u_sb_copy + sb_offset(stage, half), b_copy_soffset(half, future_tile));
                }
            } else if constexpr (part < T::H_M)
                async_load<T::VEC_A>(g_a,
                    reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(write_a)
                        + sa_copy_offsets[pass] + sa_offset(0, half)),
                    ga_copy_offsets[pass], a_copy_soffset(half, future_tile));
            else
                copy_b_pass(g_b, write_b, pass_i, half, b_copy_soffset(half, future_tile));
        };
        constexpr bool has_next = decltype(next_tile)::value;
        constexpr bool has_later = decltype(later_tile)::value;
        // The preceding tile-end publication barrier completed all old
        // scale-panel readers before its LDS cache is refilled at K64. The
        // refill's LGKM wait also completes any carried matrix reads.
        if (tile != 0 && (tile & scale_panel_mask) == 0) {
            fill_scale_panel(number<true>{}, tile);
            load_scales(tile);
            s_waitcnt_lgkmcnt(number<0>{});
            __builtin_amdgcn_sched_barrier(0);
        }
        D_SF_PACK sfa[T::H_M], sfb[T::H_N];
        static_for<T::H_M>([&](auto i) { sfa[decltype(i)::value] = v_sfa[decltype(i)::value]; });
        static_for<T::H_N>([&](auto i) { sfb[decltype(i)::value] = v_sfb[decltype(i)::value]; });
        __builtin_amdgcn_sched_barrier(0);

        // As in NT: pin C01 to a[148:211] and the C11 tail (indices 11-15) to a[128:147].
        auto mfma = [&](auto hm, auto hn, auto mi, auto ni) {
            constexpr int index = decltype(mi)::value * T::E_N + decltype(ni)::value;
            constexpr int c_dwords = sizeof(typename MMA::vtype_c) / sizeof(opus::u32_t);
            constexpr int c01_agpr_base = 148, c11_tail_agpr_base = 128, c11_tail_begin = 11;
            constexpr bool c01 = decltype(hm)::value == 0 && decltype(hn)::value == 1;
            constexpr bool c11_tail = decltype(hm)::value == 1 && decltype(hn)::value == 1 &&
                index >= c11_tail_begin;
            constexpr int pin = c01 ? c01_agpr_base + index * c_dwords
                : c11_tail ? c11_tail_agpr_base + (index - c11_tail_begin) * c_dwords : -1;
            // Bind A / B to AGPRs at the MFMA and keep them there for later MFMAs.
            // [[clang::amdgpu_pin_agpr]] is only a hint on the producing instruction, and
            // the staged A1[3] / B[3] reach their MFMAs through a copy, which has none.
            static_assert(sizeof(AFragment) == 32 && sizeof(BFragment) == 32);
            auto a = __builtin_bit_cast(i32x8_t, v_a[hm][mi]);
            auto b = __builtin_bit_cast(i32x8_t, v_b[hn][ni]);
            asm volatile("" : "+a"(a), "+a"(b));
            v_a[hm][mi] = __builtin_bit_cast(AFragment, a);
            v_b[hn][ni] = __builtin_bit_cast(BFragment, b);
            const int sa = static_cast<int>(sfa[hm]), sb = static_cast<int>(sfb[hn]);
            if constexpr (first_k && pin >= 0) {
                [[clang::amdgpu_pin_agpr(pin)]] v_c[hm][hn][index] = MMA{}(a, b, sa, sb, mi, number<0>{});
            } else if constexpr (first_k) {
                v_c[hm][hn][index] = MMA{}(a, b, sa, sb, mi, number<0>{});
            } else if constexpr (pin >= 0) {
                [[clang::amdgpu_pin_agpr(pin)]] v_c[hm][hn][index] = MMA{}(a, b, v_c[hm][hn][index], sa, sb, mi, number<0>{});
            } else {
                v_c[hm][hn][index] = MMA{}(a, b, v_c[hm][hn][index], sa, sb, mi, number<0>{});
            }
        };
        auto load_a = [&](auto half_i, auto repeat_i, auto begin_i, auto count_i) {
            if constexpr (first_k) {
                if (loops < 2) return;
            }
            constexpr int half = decltype(half_i)::value, repeat = decltype(repeat_i)::value;
            constexpr int begin = decltype(begin_i)::value, count = decltype(count_i)::value;
            // Ki+1 scales are read here (TT / TN) while MFMA still uses the Ki snapshot.
            if constexpr (!NN_SCHEDULE && T::H_N == 2 && half == 0 && repeat == 3 && begin == 0) {
                if (((tile + 1) & scale_panel_mask) != 0) load_scales(tile + 1);
            }
            set_slice(v_a[half][repeat], read_a_chunks(next_s_a, repeat_i, begin_i, count_i, sa_offset(0, half)),
                number<begin * T::VEC_LDS_A>{}, number<(begin + count) * T::VEC_LDS_A>{});
        };
        auto load_b = [&](auto half_i, auto repeat_i, auto begin_i, auto count_i) {
            if constexpr (first_k) {
                if (loops < 2) return;
            }
            constexpr int half = decltype(half_i)::value, repeat = decltype(repeat_i)::value;
            constexpr int begin = decltype(begin_i)::value, count = decltype(count_i)::value;
            // NN reads the Ki+1 scales here instead (2x2 schedule).
            if constexpr (NN_SCHEDULE && T::H_N == 2 && half == 0 && repeat == 3 && begin == 0) {
                if (((tile + 1) & scale_panel_mask) != 0) load_scales(tile + 1);
            }
            set_slice(v_b[half][repeat], read_b_chunks(next_s_b, repeat_i, begin_i, count_i, sb_offset(0, half)),
                number<begin * T::VEC_LDS_B>{}, number<(begin + count) * T::VEC_LDS_B>{});
        };
        if constexpr (T::H_N == 2) {
            if constexpr (A_FIRST) {
                // TT / NT: C[0][0] and C[0][1] consume A0 across both opposite halves.
                // Each retired fragment is reloaded over the four MFMA pairs of the next row.
                static_for<4>([&](auto mi) {
                    static_for<4>([&](auto ni) {
                        constexpr int m = decltype(mi)::value, n = decltype(ni)::value;
                        constexpr int begin = n * a_chunks / 4;
                        constexpr int end = (n + 1) * a_chunks / 4;
                        mfma(number<0>{}, number<0>{}, mi, ni);
                        if constexpr (has_next && m > 0 && end > begin)
                            load_a(number<0>{}, number<m - 1>{},
                                number<begin>{}, number<end - begin>{});
                        schedule_step<1, 0, (has_next && m > 0 ? end - begin : 0),
                            has_next && m == 1 && n == 0 ? 1 : 0>();
                        mfma(number<0>{}, number<1>{}, mi, ni);
                        if constexpr (has_later) prefetch(mi, ni);
                        schedule_step<1, has_later ? 1 : 0, 0>();
                    });
                });

                // C[1][0]: finish A0 reloads, then reload retired B0 fragments.
                static_for<4>([&](auto ni) {
                    static_for<4>([&](auto mi) {
                        constexpr int m = decltype(mi)::value, n = decltype(ni)::value;
                        constexpr int begin = m * b_chunks / 4;
                        constexpr int end = (m + 1) * b_chunks / 4;
                        constexpr int a_begin = m * a_chunks / 4;
                        constexpr int a_end = (m + 1) * a_chunks / 4;
                        mfma(number<1>{}, number<0>{}, mi, ni);
                        if constexpr (has_next && n == 0 && a_end > a_begin)
                            load_a(number<0>{}, number<3>{},
                                number<a_begin>{}, number<a_end - a_begin>{});
                        if constexpr (has_next && n > 0 && end > begin)
                            load_b(number<0>{}, number<n - 1>{},
                                number<begin>{}, number<end - begin>{});
                        schedule_step<1, 0, has_next ? (n == 0 ?
                            (m == 0 ? a_end - a_begin + 2 : a_end - a_begin) : end - begin) : 0>();
                    });
                });
            } else {
                // C[0][0] and C[1][0]: consume B0 across both opposite halves.
                // Each retired fragment is reloaded one DS chunk per MFMA pair.
                static_for<4>([&](auto ni) {
                    static_for<4>([&](auto mi) {
                        constexpr int m = decltype(mi)::value, n = decltype(ni)::value;
                        mfma(number<0>{}, number<0>{}, mi, ni);
                        if constexpr (has_next && n > 0)
                            load_b(number<0>{}, number<n - 1>{},
                                mi, number<1>{});
                        schedule_step<1, 0, (has_next && n > 0 ? 1 : 0),
                            has_next && n == 1 && m == 0 ? 1 : 0>();
                        mfma(number<1>{}, number<0>{}, mi, ni);
                        if constexpr (has_later) prefetch(ni, mi);
                        schedule_step<1, has_later ? 1 : 0, 0>();
                    });
                });

                // C[0][1]: finish B0 reloads, then reload retired A0 fragments.
                static_for<4>([&](auto mi) {
                    static_for<4>([&](auto ni) {
                        constexpr int m = decltype(mi)::value, n = decltype(ni)::value;
                        constexpr int begin = n * a_chunks / 4;
                        constexpr int end = (n + 1) * a_chunks / 4;
                        mfma(number<0>{}, number<1>{}, mi, ni);
                        if constexpr (has_next && m == 0)
                            load_b(number<0>{}, number<3>{},
                                ni, number<1>{});
                        if constexpr (has_next && m > 0 && end > begin)
                            load_a(number<0>{}, number<m - 1>{},
                                number<begin>{}, number<end - begin>{});
                        schedule_step<1, 0,
                            has_next ? (m == 0 ? (n == 0 ? 3 : 1) : end - begin) : 0>();
                    });
                });
            }

            // C[1][1]: retire one row/column pair at a time and load its next fragments.
            // A1[3] and B1[3] retire with the last MFMA, so (as in NT) their next values
            // are staged early in spare registers and moved in after it; the tile-end
            // LGKM wait then finds every Ki+1 read long complete.
            AFragment a1_m3_next;
            BFragment b1_n3_next;
            static_for<4>([&](auto diagonal_i) {
                constexpr int diagonal = decltype(diagonal_i)::value;
                constexpr int rows = 4 - diagonal, columns = 3 - diagonal;
                static_for<rows>([&](auto step_i) {
                    constexpr int step = decltype(step_i)::value;
                    constexpr int begin = step * b_chunks / rows;
                    constexpr int end = (step + 1) * b_chunks / rows;
                    if constexpr (has_next && diagonal == 3) {
                        // B1[2] has retired; its read can precede the last MFMA.
                        load_b(number<1>{}, number<2>{},
                            number<0>{}, number<b_chunks>{});
                        __builtin_amdgcn_sched_group_barrier(SCHED_DS_READ, b_chunks, 0);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    mfma(number<1>{}, number<1>{}, number<diagonal>{},
                        number<diagonal + step>{});
                    if constexpr (has_next && diagonal > 0 && diagonal < 3 && end > begin)
                        load_b(number<1>{}, number<diagonal - 1>{},
                            number<begin>{}, number<end - begin>{});
                    // The other operand's last half-0 fragment retired in C[0][1] / C[1][0].
                    constexpr int last0_chunks = A_FIRST ? b_chunks : a_chunks;
                    if constexpr (has_next && diagonal == 0 && step < last0_chunks) {
                        if constexpr (A_FIRST)
                            load_b(number<0>{}, number<3>{}, number<step>{}, number<1>{});
                        else
                            load_a(number<0>{}, number<3>{}, number<step>{}, number<1>{});
                    }
                    // A1[3] / B1[3] staging: NN early in diagonal 0, TT / TN in diagonals 1 / 2.
                    constexpr bool stage_a = NN_SCHEDULE ? diagonal == 0 && step == 2 : diagonal == 1 && step == 0;
                    constexpr bool stage_b = NN_SCHEDULE ? diagonal == 0 && step == 3 : diagonal == 2 && step == 0;
                    if constexpr (has_next && stage_a)
                        a1_m3_next = read_a_fragment(next_s_a, number<3>{}, sa_offset(0, 1));
                    if constexpr (has_next && stage_b)
                        b1_n3_next = read_b_fragment(next_s_b, number<3>{}, sb_offset(0, 1));
                    if constexpr (NN_SCHEDULE) {
                        schedule_step<1, 0, has_next ? (diagonal > 0 ?
                            (diagonal == 3 ? 0 : end - begin) : (step < a_chunks ? 1 :
                            step == 2 ? a_chunks : step == 3 ? b_chunks : 0)) : 0>();
                    } else {
                        constexpr int staged_reads = stage_a ? a_chunks : stage_b ? b_chunks : 0;
                        schedule_step<1, 0, has_next ? staged_reads + (diagonal > 0 ?
                            (diagonal == 3 ? 0 : end - begin) : (step < last0_chunks ? 1 : 0)) : 0>();
                    }
                });
                static_for<columns>([&](auto step_i) {
                    constexpr int step = decltype(step_i)::value;
                    constexpr int begin = step * a_chunks / columns;
                    constexpr int end = (step + 1) * a_chunks / columns;
                    mfma(number<1>{}, number<1>{}, number<diagonal + 1 + step>{},
                        number<diagonal>{});
                    if constexpr (has_next && end > begin)
                        load_a(number<1>{}, number<diagonal>{},
                            number<begin>{}, number<end - begin>{});
                    schedule_step<1, 0, has_next ? end - begin : 0>();
                });
                if constexpr (has_next && diagonal == 3) {
                    v_a[1][3] = a1_m3_next;
                    v_b[1][3] = b1_n3_next;
                }
            });
        } else {
            // One B quadrant (256x128): B0 feeds every MFMA, so it retires
            // only in the last quadrant. 256x128 runs C00 row by row (A0[m] retires
            // with its row and is reloaded during the next one), then C10 along
            // diagonals. In the diagonal quadrant
            // row d retires A1[d] (reloaded during column d) and column d retires
            // B0[d] (reloaded during diagonal d + 1); A1[3] and B0[3] retire with
            // the last MFMA, so their next values are staged early and moved in after.
            // The K_i+2 copies go one per MFMA from the first MFMA of the tile.
            constexpr int copies = (T::H_M + T::H_N) * 4;
            constexpr int g0 = T::E_M * T::E_N;
            auto copy_at = [&](auto g_i) {
                constexpr int g = decltype(g_i)::value;
                if constexpr (has_later && g < copies)
                    prefetch(number<g / 4>{}, number<g % 4>{});
            };
            static_for<4>([&](auto mi) {
                static_for<4>([&](auto ni) {
                    constexpr int m = decltype(mi)::value, n = decltype(ni)::value;
                    constexpr int begin = n * a_chunks / 4;
                    constexpr int end = (n + 1) * a_chunks / 4;
                    constexpr int g = m * 4 + n;
                    mfma(number<0>{}, number<0>{}, mi, ni);
                    if constexpr (has_next && m > 0 && end > begin)
                        load_a(number<0>{}, number<m - 1>{},
                            number<begin>{}, number<end - begin>{});
                    copy_at(number<g>{});
                    schedule_step<1, (has_later && g < copies) ? 1 : 0,
                        (has_next && m > 0) ? end - begin : 0>();
                });
            });
            // Ki+1 scales; MFMAs keep using the Ki snapshot in sfa / sfb.
            if constexpr (has_next) {
                if (!first_k || loops > 1)
                    if (((tile + 1) & scale_panel_mask) != 0) load_scales(tile + 1);
            }
            AFragment a_last_next;
            BFragment b_last_next;
            static_for<4>([&](auto diagonal_i) {
                constexpr int diagonal = decltype(diagonal_i)::value;
                constexpr int rows = 4 - diagonal, columns = 3 - diagonal;
                // MFMAs before this diagonal: sum over d < diagonal of (7 - 2d).
                constexpr int gd = g0 + 7 * diagonal - diagonal * (diagonal - 1);
                static_for<rows>([&](auto step_i) {
                    constexpr int step = decltype(step_i)::value;
                    constexpr int begin = step * b_chunks / rows;
                    constexpr int end = (step + 1) * b_chunks / rows;
                    constexpr int g = gd + step;
                    if constexpr (has_next && diagonal == 3) {
                        // B0[2] has retired; its read can precede the last MFMA.
                        load_b(number<0>{}, number<2>{}, number<0>{}, number<b_chunks>{});
                        __builtin_amdgcn_sched_group_barrier(SCHED_DS_READ, b_chunks, 0);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    mfma(number<1>{}, number<0>{}, number<diagonal>{}, number<diagonal + step>{});
                    if constexpr (has_next && diagonal > 0 && diagonal < 3 && end > begin)
                        load_b(number<0>{}, number<diagonal - 1>{},
                            number<begin>{}, number<end - begin>{});
                    if constexpr (has_next && diagonal == 0 && step < a_chunks)
                        load_a(number<0>{}, number<3>{}, number<step>{}, number<1>{});
                    if constexpr (has_next && diagonal == 0 && step == 2)
                        a_last_next = read_a_fragment(next_s_a, number<3>{}, sa_offset(0, 1));
                    if constexpr (has_next && diagonal == 0 && step == 3)
                        b_last_next = read_b_fragment(next_s_b, number<3>{}, sb_offset(0, 0));
                    copy_at(number<g>{});
                    constexpr int reads = !has_next ? 0
                        : (diagonal > 0 && diagonal < 3 ? end - begin : 0)
                        + (diagonal == 0 && step < a_chunks ? 1 : 0)
                        + (diagonal == 0 && step == 2 ? a_chunks : 0)
                        + (diagonal == 0 && step == 3 ? b_chunks : 0)
                        + (diagonal == 0 && step == 0 ? 2 : 0);
                    schedule_step<1, (has_later && g < copies) ? 1 : 0, reads>();
                });
                static_for<columns>([&](auto step_i) {
                    constexpr int step = decltype(step_i)::value;
                    constexpr int begin = step * a_chunks / columns;
                    constexpr int end = (step + 1) * a_chunks / columns;
                    constexpr int g = gd + rows + step;
                    mfma(number<1>{}, number<0>{}, number<diagonal + 1 + step>{}, number<diagonal>{});
                    if constexpr (has_next && end > begin)
                        load_a(number<1>{}, number<diagonal>{},
                            number<begin>{}, number<end - begin>{});
                    copy_at(number<g>{});
                    schedule_step<1, (has_later && g < copies) ? 1 : 0,
                        has_next ? end - begin : 0>();
                });
                if constexpr (has_next && diagonal == 3) {
                    v_a[1][3] = a_last_next;
                    v_b[0][3] = b_last_next;
                }
            });
        }

        if constexpr (has_next) {
            // Finish every wave's Ki+1 reads before its slot holds Ki+3.
            // Publish Ki+2 here while preserving the original copy lead time.
            if (!first_k || loops > 1) {
                s_waitcnt_lgkmcnt(number<0>{});
                if constexpr (has_later) {
                    if (!first_k || loops > 2) s_waitcnt_vmcnt(number<0>{});
                }
                sync_threads();
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        stage ^= 1;
        if constexpr (T::A_T) a_future += T::B_K * kargs.stride_a;
        if constexpr (T::B_T) b_future += T::B_K * kargs.stride_b;
    };

    // Steady tiles read Ki+1 and copy Ki+2. Drain the final two without issuing
    // out-of-range copies; K=128 and K=256 use only these tails.
    // Initialize every C fragment with its first MFMA's literal C=0.
    // The iterations that read the last two K tiles run after the steady loop, each after
    // that K tile's fix-up (K tile t is in stage t & 1; K tiles 0 and 1 were fixed by the
    // prologue), so the steady loop has no partial-tile work.
    auto fix_before_read = [&](int fix_mask, int tile_k) __attribute__((always_inline)) {
        if (tile_k >= 2 && needs_fix(fix_mask, tile_k)) {
            fix_exact(number<true>{}, fix_mask, tile_k, tile_k & 1);
            s_waitcnt_lgkmcnt(number<0>{});
            sync_threads();
            __builtin_amdgcn_sched_barrier(0);
        }
    };
    main_loop_iteration(0, number<true>{}, number<true>{}, number<true>{},
        s_a.ptr + sa_offset(1, 0), s_b.ptr + sb_offset(1, 0),
        s_a.ptr + sa_offset(0, 0), s_b.ptr + sb_offset(0, 0));
    int tile = 1;
#pragma clang loop unroll_count(2)
    for (; tile + 3 < loops; ++tile)
        main_loop_iteration(tile, number<false>{}, number<true>{}, number<true>{},
            s_a.ptr + sa_offset(stage ^ 1, 0), s_b.ptr + sb_offset(stage ^ 1, 0),
            s_a.ptr + sa_offset(stage, 0), s_b.ptr + sb_offset(stage, 0));
    // Read back once, here: a parked read is an LDS round trip.
    const int tail_fix_mask = parked(P_FIX);
    if (tile + 2 < loops) {
        fix_before_read(tail_fix_mask, tile + 1);
        main_loop_iteration(tile, number<false>{}, number<true>{}, number<true>{},
            s_a.ptr + sa_offset(stage ^ 1, 0), s_b.ptr + sb_offset(stage ^ 1, 0),
            s_a.ptr + sa_offset(stage, 0), s_b.ptr + sb_offset(stage, 0));
        ++tile;
    }
    if (tile + 1 < loops) {
        fix_before_read(tail_fix_mask, tile + 1);
        main_loop_iteration(tile, number<false>{}, number<true>{}, number<false>{},
            s_a.ptr + sa_offset(stage ^ 1, 0), s_b.ptr + sb_offset(stage ^ 1, 0),
            s_a.ptr + sa_offset(stage, 0), s_b.ptr + sb_offset(stage, 0));
        ++tile;
    }
    if (tile < loops)
        main_loop_iteration(tile, number<false>{}, number<false>{}, number<false>{},
            s_a.ptr + sa_offset(stage ^ 1, 0), s_b.ptr + sb_offset(stage ^ 1, 0),
            s_a.ptr + sa_offset(stage, 0), s_b.ptr + sb_offset(stage, 0));

    // Preserve the validated accumulator-to-epilogue scheduling gap.
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_nop 7" : : : "memory");
    __builtin_amdgcn_sched_barrier(0);

    // Epilogue
    // Stage each 128x128 BF16 quadrant in the idle matrix LDS, then copy it
    // out in full 256-byte row segments, as NT's pin_output::lds does. A wave
    // owns only 32 contiguous bytes of each C row (the other wave_id_n holds the
    // neighbouring 32 bytes), so direct fragment stores leave every 128-byte
    // line partially written and cannot overlap the next workgroup.
    // Rows are padded to B_N + 8 elements: the 16 rows of a fragment then step
    // by 16 bytes across the banks and the staging writes are conflict-free.
    constexpr int c_lds_stride = T::B_N + 8;
    static_assert(T::B_M * c_lds_stride * sizeof(D_C) <= T::SMEM_A_ELEMS + T::SMEM_B_ELEMS);
    constexpr int VEC_OUT = 8;  // 16 bytes per lane
    constexpr int C_OOB = OOB / static_cast<int>(sizeof(D_C));  // element offset past g_c
    auto s_c = make_smem(reinterpret_cast<D_C*>(smem_ab));
    // One LDS round trip for the parked parameters: read them all, then take the scalars.
    const int v_step = parked_v(P_STEP), v_cols = parked_v(P_COLS), v_stride = parked_v(P_STRIDE_C), v_row = parked_v(P_ROW),
        v_col = parked_v(P_COL), v_rows = parked_v(P_ROWS), v_c_lo = parked_v(P_C), v_c_hi = parked_v(P_C_HI);
    const auto scalar = [](int v) { return static_cast<int>(__builtin_amdgcn_readfirstlane(v)); };
    const int out_step = scalar(v_step), out_cols = scalar(v_cols), stride_c = scalar(v_stride);
    D_C* const out_base = reinterpret_cast<D_C*>(
        (static_cast<uint64_t>(static_cast<unsigned>(scalar(v_c_hi))) << 32) | static_cast<unsigned>(scalar(v_c_lo)));
    auto g_c = make_gmem(out_base + (int64_t(scalar(v_row)) * stride_c + scalar(v_col)),
        static_cast<unsigned>((int64_t(out_step + scalar(v_rows) - 1) * stride_c + out_cols) * sizeof(D_C)));
    const int output_lane_id = opus::lane_id();
    const int output_wave_id = cold_wave_id();
    const int output_wave_m = output_wave_id % T::T_M, output_wave_n = output_wave_id / T::T_M;
    const int output_thread_id = output_wave_id * T::WARP_SIZE + output_lane_id;
    // All waves have finished their last matrix LDS reads.
    s_waitcnt_lgkmcnt(number<0>{});
    sync_threads();
    __builtin_amdgcn_sched_barrier(0);
    // MFMA C fragment: lane l holds row l%16 and columns 4*(l/16)..+3.
    auto stage_quadrant = [&](const auto& accumulators, int half_tile_m, int half_tile_n) {
        static_for<T::E_M * T::E_N>([&](auto fi) {
            constexpr int f = decltype(fi)::value;
            const int r = half_tile_m * T::HALF_B_M + ((f / T::E_N) * T::T_M + output_wave_m) * T::W_M + output_lane_id % T::W_M;
            const int c = half_tile_n * T::HALF_B_N + ((f % T::E_N) * T::T_N + output_wave_n) * T::W_N + (output_lane_id / T::W_M) * T::VEC_C;
            store<T::VEC_C>(s_c, cast<D_C>(accumulators[f]), r * c_lds_stride + c);
        });
    };
    // Each wave store covers four complete 256-byte quadrant rows.
    auto copy_quadrant = [&](int half_tile_m, int half_tile_n) {
        __builtin_amdgcn_sched_barrier(0);
        s_waitcnt_lgkmcnt(number<0>{});
        sync_threads();
        __builtin_amdgcn_sched_barrier(0);
        static_for<T::HALF_B_M * T::HALF_B_N / (T::BLOCK_SIZE * VEC_OUT)>([&](auto i) {
            const int linear = output_thread_id * VEC_OUT + decltype(i)::value * T::BLOCK_SIZE * VEC_OUT;
            const int r = linear / T::HALF_B_N + half_tile_m * T::HALF_B_M;
            const int c = linear % T::HALF_B_N + half_tile_n * T::HALF_B_N;
            const auto value = load<VEC_OUT>(s_c, r * c_lds_stride + c);
            // Half 1's rows start row_step rows below half 0's.
            const int at = (linear / T::HALF_B_N + half_tile_m * out_step) * stride_c + c;
            if (out_cols == T::B_N) {
                store<VEC_OUT>(g_c, value, at, 0, number<2>{});
            } else {
                // A ragged N tile: the lane's 8 columns are stored whole, in part (the
                // group that holds N: 4 / 2 / 1 columns, the same split for every lane) or
                // not at all.
                const int cols = cold_v(out_cols);
                const int have = cols - c, rem = cols % VEC_OUT;
                const bool part = have > 0 && have < VEC_OUT;
                const int at2 = rem & 4, at1 = rem & 6;
                store<VEC_OUT>(g_c, value, have >= VEC_OUT ? at : C_OOB, 0, number<2>{});
                store<4>(g_c, slice(value, number<0>{}, number<4>{}), part && (rem & 4) ? at : C_OOB, 0, number<2>{});
                const vector_t<D_C, 2> pair = at2 ? slice(value, number<4>{}, number<6>{}) : slice(value, number<0>{}, number<2>{});
                store<2>(g_c, pair, part && (rem & 2) ? at + at2 : C_OOB, 0, number<2>{});
                const D_C one = at1 == 0 ? value[0] : at1 == 2 ? value[2] : at1 == 4 ? value[4] : value[6];
                store<1>(g_c, vector_t<D_C, 1>{one}, part && (rem & 1) ? at + at1 : C_OOB, 0, number<2>{});
            }
        });
    };
    // Quadrant order C00, C10, C01, C11 (those present in the tile).
    stage_quadrant(v_c[0][0], 0, 0);
    copy_quadrant(0, 0);
    stage_quadrant(v_c[1][0], 1, 0);
    copy_quadrant(1, 0);
    if constexpr (T::H_N == 2) {
        stage_quadrant(v_c[0][T::H_N - 1], 0, 1);
        copy_quadrant(0, 1);
        stage_quadrant(v_c[1][T::H_N - 1], 1, 1);
        copy_quadrant(1, 1);
    }
}
#endif // gfx950 device
