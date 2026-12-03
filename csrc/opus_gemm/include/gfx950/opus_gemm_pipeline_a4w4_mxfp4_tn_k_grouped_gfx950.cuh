// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once
// gfx950 MXFP4 K-grouped GEMM (weight gradient, TN): C[g] = (src[g] +) A_g^T B_g, A [R, M] / B [R, N] fp4x2 stored
// by rows, E8M0 scales 32x1 along the rows, fp32 C.
//
// The tile is the MXFP4 NT 2x2 4-wave pipeline (opus_gemm_pipeline_a4w4_mxfp4_nt_gfx950.cuh): K tiles of 256,
// two MFMA 16x16x128 per fragment pair, two LDS stages, scale panels of 2 K tiles in LDS, the same prologue /
// main loop / epilogues and quadrant order, the same register pin requests.  What TN changes:
//   - the layouts: both operands are contracted along their rows, so an MFMA operand (32 rows of one column) is
//     gathered with two ds_read_b64_tr_b4 (lane l of a 16-lane group reads 8 bytes = 16 columns of row l and
//     receives column l of the 16 rows, row i in nibble i), and a lane loads the scales of 16 columns of one K
//     group instead of 16 K groups of one row;
//   - the copies: an issue is 8 rows of the tile's whole 128 bytes (8 neighbouring lanes on 128 contiguous bytes
//     of global memory, as an NT issue), so a K tile is copied in its two K halves where NT copies the two M / N
//     halves.  Issues of 16 rows x 64 bytes (one M half) cost 0.4 - 0.9 us more per K tile (measured);
//   - the schedule: a quadrant's region starts with an anchor (see `anchor`), without which the quadrant of the
//     next K tile is emitted ahead of its sched_barrier and its LDS reads are issued together behind it;
//   - the shell: one tile of one work item per block (a plan kernel writes the work-item table from
//     grouped_layout; the segments of a group add in turn order, see `Grouped tile mapping`) instead of the persistent
//     output-tile loop; the write-back is NT's in fp32, plus the source add (see `Write back C`).

#include <opus/hip_minimal.hpp>
#include <opus/opus.hpp>

#include "opus_gemm_traits_a4w4_mxfp4_tn_k_grouped_gfx950.cuh"

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)

// Everything below lives in its own namespace (opus_mxfp4_tn).
namespace opus_mxfp4_tn {
using opus::operator""_I;

// ============================================================================
// Grouped tile mapping
// ============================================================================

// The tile of a block (row < 0: none): C rows from `row` of group `group`, A / B rows [k_row0, k_row0 + k_rows),
// segment seg of nseg.
struct tile_t {
    int row, group;
    int k_row0 = 0, k_rows = 0, seg = 0, nseg = 1;
};

// Tile of slot = item * tiles_m + m tile, item = plan table entry {group, row0, rows, seg | nseg << 16}.
template<class T, class K>
__device__ inline tile_t k_grouped_tile(const K& kargs, int slot) {
    const int tiles_m = ceil_div(kargs.m, T::B_M);
    const int* const e = kargs.table + 4 * (slot / tiles_m);
    const int group = e[0], rows = e[2];
    if (group < 0 || (rows == 0 && !kargs.write_empty)) return {-1, 0};   // empty: C_g = src_g (or 0)
    return {(slot % tiles_m) * T::B_M, group, e[1], rows, e[3] & 0xffff, e[3] >> 16};
}

// Plan (one workgroup): table = full seg_len segments [0, full_items), then the remainder of each group
// (full_items + g), so segment s launches before s + 1; zeroes the turn counters.
__device__ inline void k_grouped_plan_body(const opus_gemm_a4w4_k_grouped_plan_kargs_gfx950& k) {
    constexpr int NT = OPUS_A4W4_K_GROUPED_PLAN_THREADS;
    constexpr int ALIGN = OPUS_A4W4_K_GROUPED_ALIGN;
    __shared__ int s_rows[NT], s_full[NT];
    const int tid = opus::thread_id_x();
    auto entry = [&](int i, int group, int row0, int rows, int seg, int nseg) {
        const int in = row0 < k.rows ? k.rows - row0 : 0;   // never past row R
        int* const e = k.table + 4 * i;
        e[0] = group;
        e[1] = row0;
        e[2] = rows < in ? rows : in;
        if (e[2] > k.max_rows) __builtin_trap();   // a segment past the 32-bit offsets: fail loudly
        e[3] = seg | (nseg << 16);
    };
    int off = 0, full = 0;   // rows / full segments of the previous chunks of NT groups
    for (int base = 0; base < k.groups; base += NT) {
        const int g = base + tid;
        const int size = g < k.groups ? k.grouped_layout[g] : 0;
        const int rows = size < 0 ? 0 : size < k.rows ? size : k.rows;
        const int f = rows / k.seg_len, padded = (rows + ALIGN - 1) / ALIGN * ALIGN;
        int sum_rows = padded, sum_full = f;   // inclusive prefix sums over the chunk
        for (int d = 1; d < NT; d <<= 1) {
            s_rows[tid] = sum_rows;
            s_full[tid] = sum_full;
            opus::sync_threads();
            if (tid >= d) {
                sum_rows += s_rows[tid - d];
                sum_full += s_full[tid - d];
            }
            opus::sync_threads();
        }
        if (g < k.groups) {
            const int off_g = off + sum_rows - padded, full_g = full + sum_full - f;
            const int rem = rows - f * k.seg_len;
            const int nseg = f + (rem > 0 || rows == 0 ? 1 : 0);
            for (int s = 0; s < f && full_g + s < k.full_items; ++s)
                entry(full_g + s, g, off_g + s * k.seg_len, k.seg_len, s, nseg);
            entry(k.full_items + g, rem > 0 || rows == 0 ? g : -1, off_g + f * k.seg_len, rem, f, nseg);
        }
        if (tid == NT - 1) {
            s_rows[0] = sum_rows;
            s_full[0] = sum_full;
        }
        opus::sync_threads();
        off += s_rows[0];
        full += s_full[0];
        opus::sync_threads();
    }
    for (int i = full + tid; i < k.full_items; i += NT)
        k.table[4 * i] = -1;
    for (int i = tid; i < k.turn_count; i += NT)
        k.turn[i] = 0;
}

// Block -> (M tile, N tile): bands of BAND M tiles, M fastest, so consecutive blocks share a B tile.
constexpr int BAND = 4;

__device__ inline void band_order(int wgid, int tiles, int tiles_n, int& tile, int& n) {
    const int per_band = BAND * tiles_n;
    const int first = wgid / per_band * BAND, i = wgid % per_band;
    const int size = tiles - first < BAND ? tiles - first : BAND;
    tile = first + i % size;
    n = i / size;
}

// The views of one B_M x B_N tile: each starts at the tile, its range (bytes) ends where its data ends.
struct tile_view_t {
    const void* a;
    const void* b;
    const void* sfa;
    const void* sfb;
    void* c;
    unsigned a_range, b_range, sfa_range, sfb_range, c_range;
    int stride_a, stride_b, stride_sfa, stride_sfb, stride_c;
    int loops;   // K tiles (B_K deep)
    // C = src + the tile's sum; segment seg of nseg waits for *turn == seg, then sets seg + 1.
    const void* src;
    unsigned src_range;
    int* turn;
    int seg, nseg;
};

// Create layout for loading A matrix from global memory (LDS-DMA): issue i of wave (n, m) is chunk (2 n + m) * NI + i
// of a K half = 8 rows of the tile; lane l copies row l / 8 of the chunk, the 8 lanes of a row its 8 pieces (128
// contiguous bytes), piece (l % 8) ^ (l / 16): piece c of row r is stored at position c ^ (r / 2).
template<class T>
__device__ inline auto make_layout_ga(int lane_id, int wave_id_m, int wave_id_n, int stride_a) {
    constexpr auto ga_block_shape = opus::make_tuple(
        opus::number<T::T_N>{},
        opus::number<T::T_M>{},
        opus::number<T::a_buffer_load_insts>{},
        opus::number<T::smem_sub_a>{},
        opus::number<T::A_PIECES>{},
        opus::number<T::VEC_A>{});

    constexpr auto ga_block_dim = opus::make_tuple(
        opus::make_tuple(opus::p_dim{}, opus::p_dim{}, opus::y_dim{}, opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}, opus::y_dim{}));

    return opus::make_layout<T::VEC_A>(
        ga_block_shape,
        opus::unfold_x_stride(ga_block_dim, ga_block_shape, opus::tuple{stride_a, 1_I}),
        opus::unfold_p_coord(ga_block_dim, opus::tuple{wave_id_n, wave_id_m, lane_id / T::A_PIECES, (lane_id % T::A_PIECES) ^ (lane_id / (2 * T::A_PIECES))}));
}

// Create layout for storing A matrix to shared memory.
template<class T>
__device__ inline auto make_layout_sa(int wave_id_m, int wave_id_n) {
    constexpr auto sa_block_shape = opus::make_tuple(
        opus::number<T::T_N>{},
        opus::number<T::T_M>{},
        opus::number<T::a_buffer_load_insts>{},
        opus::number<T::VEC_A>{});

    constexpr auto sa_block_dim = opus::make_tuple(
        opus::make_tuple(opus::p_dim{}, opus::p_dim{}, opus::y_dim{}),
        opus::make_tuple(opus::y_dim{}));

    return opus::make_layout(
        sa_block_shape,
        opus::unfold_x_stride(sa_block_dim, sa_block_shape, opus::tuple{opus::number<T::smem_linear_wave_a + T::smem_padding>{}, 1_I}),
        opus::unfold_p_coord(sa_block_dim, opus::tuple{wave_id_n, wave_id_m}));
}

// Create layout for reading A matrix from shared memory to registers: the 8-byte transposing reads [kk][t] of piece
// 0.  Fragment e of half h of wave w is half w of piece c = h * 4 + e; lane (K group g, row r) reads row kk * 128 +
// g * 32 + t * 16 + r: chunk kk * 16 + g * 4 + t * 2 + r / 8, row r % 8 of the chunk, where piece c sits at position
// c ^ q, q = (r % 8) / 2: h * 4 + (e ^ q).  The layout is piece 0 of half 0 (position q); the read adds
// h * 64 + ((e ^ q) - q) * 16.
template<class T>
__device__ inline auto make_layout_ra(int lane_id, int wave_id_m) {
    constexpr auto ra_block_shape = opus::make_tuple(
        opus::number<T::E_K>{},
        opus::number<T::WARP_SIZE / T::W_M>{},
        opus::number<T::TR_READS>{},
        opus::number<T::TR_ROWS / T::smem_sub_a>{},
        opus::number<T::smem_sub_a>{},
        opus::number<T::E_M>{},
        opus::number<T::T_M>{},
        opus::number<T::VEC_LDS>{});

    constexpr auto ra_block_dim = opus::make_tuple(
        opus::make_tuple(opus::y_dim{}, opus::p_dim{}, opus::y_dim{}, opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}, opus::y_dim{}));

    const int row = lane_id % T::W_M;   // row of the 16 of a transposing read

    return opus::make_layout<T::VEC_LDS>(
        ra_block_shape,
        opus::unfold_x_stride(ra_block_dim, ra_block_shape,
            opus::tuple{opus::number<T::smem_linear_wave_a + T::smem_padding>{}, opus::number<T::ROW_A_BYTES>{}, opus::number<T::VEC_A>{}, 1_I}),
        opus::unfold_p_coord(ra_block_dim, opus::tuple{lane_id / T::W_M, row / T::smem_sub_a, row % T::smem_sub_a, row % T::smem_sub_a / 2, wave_id_m}));
}

// Create layout for loading B matrix (as A with wave_m / wave_n swapped) from global memory.
template<class T>
__device__ inline auto make_layout_gb(int lane_id, int wave_id_m, int wave_id_n, int stride_b) {
    constexpr auto gb_block_shape = opus::make_tuple(
        opus::number<T::T_M>{},
        opus::number<T::T_N>{},
        opus::number<T::b_buffer_load_insts>{},
        opus::number<T::smem_sub_b>{},
        opus::number<T::B_PIECES>{},
        opus::number<T::VEC_B>{});

    constexpr auto gb_block_dim = opus::make_tuple(
        opus::make_tuple(opus::p_dim{}, opus::p_dim{}, opus::y_dim{}, opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}, opus::y_dim{}));

    return opus::make_layout<T::VEC_B>(
        gb_block_shape,
        opus::unfold_x_stride(gb_block_dim, gb_block_shape, opus::tuple{stride_b, 1_I}),
        opus::unfold_p_coord(gb_block_dim, opus::tuple{wave_id_m, wave_id_n, lane_id / T::B_PIECES, (lane_id % T::B_PIECES) ^ (lane_id / (2 * T::B_PIECES))}));
}

// Create layout for storing B matrix to shared memory.
template<class T>
__device__ inline auto make_layout_sb(int wave_id_m, int wave_id_n) {
    constexpr auto sb_block_shape = opus::make_tuple(
        opus::number<T::T_M>{},
        opus::number<T::T_N>{},
        opus::number<T::b_buffer_load_insts>{},
        opus::number<T::VEC_B>{});

    constexpr auto sb_block_dim = opus::make_tuple(
        opus::make_tuple(opus::p_dim{}, opus::p_dim{}, opus::y_dim{}),
        opus::make_tuple(opus::y_dim{}));

    return opus::make_layout(
        sb_block_shape,
        opus::unfold_x_stride(sb_block_dim, sb_block_shape, opus::tuple{opus::number<T::smem_linear_wave_b + T::smem_padding>{}, 1_I}),
        opus::unfold_p_coord(sb_block_dim, opus::tuple{wave_id_m, wave_id_n}));
}

// Create layout for reading B matrix from shared memory to registers (as A, by wave_n).
template<class T>
__device__ inline auto make_layout_rb(int lane_id, int wave_id_n) {
    constexpr auto rb_block_shape = opus::make_tuple(
        opus::number<T::E_K>{},
        opus::number<T::WARP_SIZE / T::W_N>{},
        opus::number<T::TR_READS>{},
        opus::number<T::TR_ROWS / T::smem_sub_b>{},
        opus::number<T::smem_sub_b>{},
        opus::number<T::E_N>{},
        opus::number<T::T_N>{},
        opus::number<T::VEC_LDS>{});

    constexpr auto rb_block_dim = opus::make_tuple(
        opus::make_tuple(opus::y_dim{}, opus::p_dim{}, opus::y_dim{}, opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}, opus::y_dim{}));

    const int row = lane_id % T::W_N;   // row of the 16 of a transposing read

    return opus::make_layout<T::VEC_LDS>(
        rb_block_shape,
        opus::unfold_x_stride(rb_block_dim, rb_block_shape,
            opus::tuple{opus::number<T::smem_linear_wave_b + T::smem_padding>{}, opus::number<T::ROW_B_BYTES>{}, opus::number<T::VEC_B>{}, 1_I}),
        opus::unfold_p_coord(rb_block_dim, opus::tuple{lane_id / T::W_N, row / T::smem_sub_b, row % T::smem_sub_b, row % T::smem_sub_b / 2, wave_id_n}));
}

// Scales ([R/32, columns]): global -> VGPR -> 4x4 byte transpose -> LDS -> VGPR.  Writer wave (h, w): for A
// h = wave_n, w = wave_m (B: h = wave_m, w = wave_n); its lane 4 q + e loads 16 B: K group q of the panel (16 K
// groups = 2 K tiles), the 16 columns h * HALF_B + e * 32 + w * 16 .. of fragment e.
// Create layout for loading scale factors from global memory (the panel goes into the offset at the load).
template<class T, int T_H, int T_W>
__device__ inline auto make_layout_gsf(int lane_id, int wave_id_h, int wave_id_w, int stride_sf) {
    constexpr auto gsf_block_shape = opus::make_tuple(
        opus::number<T::SCALE_PANEL_GROUPS>{},
        opus::number<T_H>{},
        opus::number<T::WARP_SIZE / T::W_M>{},
        opus::number<T_W>{},
        opus::number<T::VEC_GLOBAL_SCALE>{});

    constexpr auto gsf_block_dim = opus::make_tuple(
        opus::make_tuple(opus::p_dim{}),
        opus::make_tuple(opus::p_dim{}, opus::p_dim{}, opus::p_dim{}, opus::y_dim{}));

    constexpr int quad = T::WARP_SIZE / T::W_M;   // 4

    return opus::make_layout<T::VEC_GLOBAL_SCALE>(
        gsf_block_shape,
        opus::unfold_x_stride(gsf_block_dim, gsf_block_shape, opus::tuple{stride_sf, 1_I}),
        opus::unfold_p_coord(gsf_block_dim, opus::tuple{lane_id / quad, wave_id_h, lane_id % quad, wave_id_w}));
}
template<class T> __device__ inline auto make_layout_gsfa(int lane_id, int wave_id_m, int wave_id_n, int stride_sfa) { return make_layout_gsf<T, T::T_N, T::T_M>(lane_id, wave_id_n, wave_id_m, stride_sfa); }
template<class T> __device__ inline auto make_layout_gsfb(int lane_id, int wave_id_m, int wave_id_n, int stride_sfb) { return make_layout_gsf<T, T::T_M, T::T_N>(lane_id, wave_id_m, wave_id_n, stride_sfb); }

// Create layout for storing the transposed scales to shared memory: panel image [K tile][h][w][slot][8 B], slot =
// the reader lane g * 16 + r, its 8 B = the dwords of kk = 0, 1.  After the transpose lane 4 q + i holds, in dword d,
// the scale dword of row r = 4 d + i for K group q (K tile q / 8, kk = (q % 8) / 4, g = q % 4): offsets[d].
template<class T, int T_H, int T_W>
__device__ inline auto make_layout_ssf(int lane_id, int wave_id_h, int wave_id_w) {
    constexpr int quad = T::WARP_SIZE / T::W_M;   // 4
    constexpr auto ssf_block_shape = opus::make_tuple(
        opus::number<T::SCALE_PANEL_TILES>{},
        opus::number<T_H>{},
        opus::number<T_W>{},
        opus::number<quad>{},
        opus::number<T::W_M / quad>{},
        opus::number<quad>{},
        opus::number<T::E_K>{},
        opus::number<4>{});

    constexpr auto ssf_block_dim = opus::make_tuple(
        opus::make_tuple(opus::p_dim{}, opus::p_dim{}, opus::p_dim{}, opus::p_dim{}, opus::y_dim{}, opus::p_dim{}, opus::p_dim{}, opus::y_dim{}));

    const int q = lane_id / quad;   // K group of the panel

    return opus::make_layout<4>(
        ssf_block_shape,
        opus::unfold_x_stride(ssf_block_dim, ssf_block_shape, opus::tuple{1_I}),
        opus::unfold_p_coord(ssf_block_dim, opus::tuple{q / T::NUM_KGROUPS, wave_id_h, wave_id_w, q % quad, lane_id % quad, q % T::NUM_KGROUPS / quad}));
}
template<class T> __device__ inline auto make_layout_ssfa(int lane_id, int wave_id_m, int wave_id_n) { return make_layout_ssf<T, T::T_N, T::T_M>(lane_id, wave_id_n, wave_id_m); }
template<class T> __device__ inline auto make_layout_ssfb(int lane_id, int wave_id_m, int wave_id_n) { return make_layout_ssf<T, T::T_M, T::T_N>(lane_id, wave_id_m, wave_id_n); }

// Create layout for reading scales from shared memory to registers: lane reads the 2 dwords (kk = 0, 1) of half h at
// slot (h * T_W + w) * 64 + lane; offsets[h].  The K tile of the panel is added at the read.
template<class T, int T_W>
__device__ inline auto make_layout_rsf(int lane_id, int wave_id_w) {
    constexpr auto rsf_block_shape = opus::make_tuple(
        opus::number<T::HALVES>{},
        opus::number<T_W>{},
        opus::number<T::WARP_SIZE>{},
        opus::number<T::VEC_LDS_SCALE>{});

    constexpr auto rsf_block_dim = opus::make_tuple(
        opus::make_tuple(opus::y_dim{}, opus::p_dim{}, opus::p_dim{}, opus::y_dim{}));

    return opus::make_layout<T::VEC_LDS_SCALE>(
        rsf_block_shape,
        opus::unfold_x_stride(rsf_block_dim, rsf_block_shape, opus::tuple{1_I}),
        opus::unfold_p_coord(rsf_block_dim, opus::tuple{wave_id_w, lane_id}));
}
template<class T> __device__ inline auto make_layout_rsfa(int lane_id, int wave_id_m) { return make_layout_rsf<T, T::T_M>(lane_id, wave_id_m); }
template<class T> __device__ inline auto make_layout_rsfb(int lane_id, int wave_id_n) { return make_layout_rsf<T, T::T_N>(lane_id, wave_id_n); }

// As the NT pipeline's async_load_imm (the per-issue LDS offsets go into the MUBUF immediate, one LDS base in m0),
// with the whole global offset in the bounds-checked vector offset: the rows past a segment must read 0.
template<int VEC, class G, class LG, class LS>
__device__ inline void async_load_imm(G& g, void* smem_base, const LG& u_g, const LS& u_s, int v_os) {
    const auto gofs = opus::layout_to_offsets<VEC>(u_g);
    const auto sofs = opus::layout_to_offsets<VEC>(u_s);
    constexpr auto imm = opus::layout_imm_offsets_v<opus::remove_cvref_t<LS>, VEC>;
    constexpr int n = static_cast<int>(sizeof(imm) / sizeof(imm[0]));
    char* const base = reinterpret_cast<char*>(smem_base) + sofs[0];
    opus::static_for<n>([&](auto i) {
        constexpr int io = imm[decltype(i)::value] - imm[0];
        static_assert(io >= 0 && io <= 4095, "LDS issue stride must fit the 12-bit MUBUF offset");
        g.template async_load<VEC>(base, gofs[decltype(i)::value] - io + v_os, 0, opus::number<io>{});
    });
}

// sched_group_barrier masks (LLVM AMDGPU)
constexpr int SCHED_VALU = 0x002;
constexpr int SCHED_MFMA = 0x008;
constexpr int SCHED_VMEM_READ = 0x820;   // 0x020 VMEM read | 0x800 LDS DMA (newer LLVM classifies buffer_load ... lds as LDS DMA)
constexpr int SCHED_VMEM_WRITE = 0x040;
constexpr int SCHED_DS_READ = 0x100;

template<int MASK, int CNT = 1>
__device__ inline void sched_group() {
    if constexpr (CNT > 0) __builtin_amdgcn_sched_group_barrier(MASK, CNT, 0);
}

// Quadrant schedule (the NT pipeline's): the Q = 2 * E_M * E_N MFMAs of a quadrant with its DS reads / VMEM reads /
// VALU / VMEM writes spread evenly between them.
template<class T, int DS, int VMEM, int VALU, int STORE = 0>
__device__ inline void sched_quadrant() {
    constexpr int Q = 2 * T::E_M * T::E_N;
    opus::static_for<Q>([&](auto i_) {
        constexpr int i = decltype(i_)::value;
        sched_group<SCHED_MFMA>();
        sched_group<SCHED_DS_READ, DS * (i + 1) / Q - DS * i / Q>();
        sched_group<SCHED_VMEM_READ, VMEM * (i + 1) / Q - VMEM * i / Q>();
        sched_group<SCHED_VALU, VALU * (i + 1) / Q - VALU * i / Q>();
        sched_group<SCHED_VMEM_WRITE, STORE * (i + 1) / Q - STORE * i / Q>();
    });
}

// One fp4 MFMA operand per lane: 32 fp4 = 16 bytes = 4 registers, held as 4 x i32.
using fp4x32_t = opus::vector_t<opus::i32_t, 4>;

// One scaled fp4 MFMA into the C fragment pinned at C_REG (>= 0: AGPR, <= -2: VGPR -C_REG - 2, -1: not pinned); ZC
// starts from C = 0.  The 16 B operands are widened to the 32 B builtin operand (the upper half is not read).
template<int OPSEL_A, int OPSEL_B, int C_REG, bool ZC = false, class MMA, class CF>
__device__ inline void mma_scale_one(MMA&, const fp4x32_t& a, const fp4x32_t& b, CF& c, unsigned int v_sfa, unsigned int v_sfb) {
    using base_mma = typename opus::remove_cvref_t<MMA>::MMA;
    using i32x8_t = opus::vector_t<opus::i32_t, 8>;
    const i32x8_t a8 = __builtin_shufflevector(a, a, 0, 1, 2, 3, -1, -1, -1, -1);
    const i32x8_t b8 = __builtin_shufflevector(b, b, 0, 1, 2, 3, -1, -1, -1, -1);
    if constexpr (C_REG >= 0) {
        [[clang::amdgpu_pin_agpr(C_REG)]] c = base_mma{}(a8, b8, ZC ? CF{} : c, static_cast<int>(v_sfa), static_cast<int>(v_sfb), opus::number<OPSEL_A>{}, opus::number<OPSEL_B>{});
    } else if constexpr (C_REG <= -2) {
        [[clang::amdgpu_pin_vgpr(-C_REG - 2)]] c = base_mma{}(a8, b8, ZC ? CF{} : c, static_cast<int>(v_sfa), static_cast<int>(v_sfb), opus::number<OPSEL_A>{}, opus::number<OPSEL_B>{});
    } else {
        c = base_mma{}(a8, b8, ZC ? CF{} : c, static_cast<int>(v_sfa), static_cast<int>(v_sfb), opus::number<OPSEL_A>{}, opus::number<OPSEL_B>{});
    }
}

// Pinned register of C fragment (m, n) of quadrant (HM, HN): HN = 0 in AGPR 128.., HN = 1 in VGPR 128...
template<class T, int HM, int HN, int M, int N>
constexpr int c_reg() {
    constexpr int frag = (M * T::E_N + N) * 4;
    if constexpr (HN == 0) return 128 + HM * 64 + frag;
    else return -(128 + HM * 64 + frag) - 2;
}

// Quadrant (HM, HN) of C: E_M x E_N fragments x 2 MFMAs (kk = 0, 1) of A half HM and B half HN; ZC: the kk = 0 MFMA
// starts from C = 0.  Scale dword kk of half h holds repeat e in byte e (opsel).
template<class T, int HM, int HN, bool ZC = false, class MMA, class CF>
__device__ __forceinline__ void mma_quadrant(MMA& mma, const fp4x32_t (&v_a)[2][T::E_K][T::E_M], const fp4x32_t (&v_b)[2][T::E_K][T::E_N],
                                             CF (&v_c)[2][2][T::E_M * T::E_N], const opus::u32_t (&v_sfa)[2][T::E_K], const opus::u32_t (&v_sfb)[2][T::E_K]) {
    opus::static_for<T::E_M * T::E_N>([&](auto i) {
        constexpr int m = decltype(i)::value / T::E_N, n = decltype(i)::value % T::E_N;
        mma_scale_one<m, n, c_reg<T, HM, HN, m, n>(), ZC>(mma, v_a[HM][0][m], v_b[HN][0][n], v_c[HM][HN][i.value], v_sfa[HM][0], v_sfb[HN][0]);
        mma_scale_one<m, n, c_reg<T, HM, HN, m, n>()>(mma, v_a[HM][1][m], v_b[HN][1][n], v_c[HM][HN][i.value], v_sfa[HM][1], v_sfb[HN][1]);
    });
}

// ===========================================================================
// One tile of C
// ===========================================================================
// Cache policy of the C stores: nt (non-temporal), as the NT pipeline.
constexpr int C_AUX = 2;

// One tile of C from the views of tile_view_t (a / b in bytes, ranges ending at the segment's last row: the
// rows past it read 0).  smem_ab: the A / B stages (the epilogue stages C there); smem_sfa / smem_sfb: scale panels.
template<class Traits>
__device__ __forceinline__ void gemm_a4w4_mxfp4_tn_k_grouped_tile(const tile_view_t& v, char* smem_ab, char* smem_sfa, char* smem_sfb) {
    using namespace opus;

    using T = opus::remove_cvref_t<Traits>;
    using D_A = opus::fp4_t;
    using D_B = opus::fp4_t;
    using D_ACC = opus::fp32_t;
    using D_C = typename T::D_C;
    using D_AB = opus::u8_t;     // fp4x2 bytes
    using D_SF = opus::e8m0_t;
    using i32x2_t = opus::vector_t<opus::i32_t, 2>;

    const int wave_id = __builtin_amdgcn_readfirstlane(thread_id_x() / T::WARP_SIZE);
    fp4x32_t v_a[2][T::E_K][T::E_M];   // [half][kk][repeat]
    fp4x32_t v_b[2][T::E_K][T::E_N];
    const int loops = v.loops;
    // Lane id from mbcnt over an opaque all-ones mask (as the NT pipeline: the lane-dependent offsets are not hoisted).
    unsigned int lane_mask = ~0u;
    asm volatile("" : "+s"(lane_mask));
    const int lane_id = static_cast<int>(__builtin_amdgcn_mbcnt_hi(lane_mask, __builtin_amdgcn_mbcnt_lo(lane_mask, 0u)));
    const int wave_id_m = wave_id % T::T_M;
    const int wave_id_n = wave_id / T::T_M;

    auto g_a = make_gmem(reinterpret_cast<const D_AB*>(v.a), v.a_range);
    auto g_b = make_gmem(reinterpret_cast<const D_AB*>(v.b), v.b_range);
    auto g_c = make_gmem(reinterpret_cast<D_C*>(v.c), v.c_range);
    auto g_sfa = make_gmem(reinterpret_cast<const D_SF*>(v.sfa), v.sfa_range);
    auto g_sfb = make_gmem(reinterpret_cast<const D_SF*>(v.sfb), v.sfb_range);

    const auto u_ga = make_layout_ga<T>(lane_id, wave_id_m, wave_id_n, v.stride_a);
    const auto u_gb = make_layout_gb<T>(lane_id, wave_id_m, wave_id_n, v.stride_b);
    const auto u_sa = make_layout_sa<T>(wave_id_m, wave_id_n);
    const auto u_sb = make_layout_sb<T>(wave_id_m, wave_id_n);
    const auto u_ra = make_layout_ra<T>(lane_id, wave_id_m);
    const auto u_rb = make_layout_rb<T>(lane_id, wave_id_n);
    const auto u_gsfa = make_layout_gsfa<T>(lane_id, wave_id_m, wave_id_n, v.stride_sfa);
    const auto u_gsfb = make_layout_gsfb<T>(lane_id, wave_id_m, wave_id_n, v.stride_sfb);
    const auto u_ssfa = make_layout_ssfa<T>(lane_id, wave_id_m, wave_id_n);
    const auto u_ssfb = make_layout_ssfb<T>(lane_id, wave_id_m, wave_id_n);
    const auto u_rsfa = make_layout_rsfa<T>(lane_id, wave_id_m);
    const auto u_rsfb = make_layout_rsfb<T>(lane_id, wave_id_n);

    // LDS: [A stage 0][B stage 0][A stage 1][B stage 1]; the write-back stages C over all of it.
    constexpr int smem_a_elem = T::smem_m_rep * (T::smem_linear_wave_a + T::smem_padding);
    constexpr int smem_b_elem = T::smem_n_rep * (T::smem_linear_wave_b + T::smem_padding);
    constexpr int smem_a_bytes = T::SMEM_A_BYTES;
    char* const smem_a = smem_ab;
    char* const smem_b = smem_ab + smem_a_bytes / 2;
    auto s_a = make_smem(reinterpret_cast<D_AB*>(smem_a));
    auto s_b = make_smem(reinterpret_cast<D_AB*>(smem_b));
    auto s_sfa = make_smem(reinterpret_cast<D_SF*>(smem_sfa));
    auto s_sfb = make_smem(reinterpret_cast<D_SF*>(smem_sfb));

    auto mma = make_tiled_mma<D_A, D_B, D_ACC>(
        seq<T::E_M, T::E_N, 1>{},          // E_K = 2 steps are v_a[.][kk]
        seq<T::T_M, T::T_N, T::T_K>{},
        seq<T::W_M, T::W_N, T::W_K>{},
        mfma_adaptor_swap_ab{});
    using MMA = decltype(mma);
    using CFrag = opus::vector_t<D_ACC, MMA::mma_c_len>;   // one 16x16 C fragment
    CFrag v_c[2][2][T::E_M * T::E_N];                      // [half m][half n][fragment]
    opus::static_for<T::E_M * T::E_N>([&](auto f) { clear(v_c[0][0][f.value]); });

    // Per-half scale dwords of the MFMAs: dword kk holds repeat e in byte e (opsel e).
    using D_SF_PACK = opus::u32_t;
    D_SF_PACK v_sfa[2][T::E_K];
    D_SF_PACK v_sfb[2][T::E_K];

    // K tile tile_k starts tile_k * B_K rows down, its K half kk another kk * W_K rows.  (The copies are split by K
    // half where the NT pipeline splits them by M / N half: the "half" of prefetch_* and of the copy offsets is kk.)
    auto ga_offset = [&](int kk, int tile_k) { return (tile_k * T::B_K + kk * T::W_K) * v.stride_a; };
    auto gb_offset = [&](int kk, int tile_k) { return (tile_k * T::B_K + kk * T::W_K) * v.stride_b; };
    constexpr int stage_elems = 2 * smem_a_elem + 2 * smem_b_elem;
    auto sa_offset = [&](int stage, int half_tile_m) { return stage * stage_elems + half_tile_m * smem_a_elem; };
    auto sb_offset = [&](int stage, int half_tile_n) { return stage * stage_elems + half_tile_n * smem_b_elem; };

    // Global -> LDS.  A chunk is 8 rows x 128 B (8 lanes x 16 B per row), the pieces of a row XOR-swizzled.
    // The copies of a part go through a view that starts at the part's first row: the vector offsets are the lane's
    // alone (no add per issue), and the view's range still ends at the segment's last row (the rows past it read 0).
    auto prefetch_a = [&](auto&, int stage, int tile, int kk) {
        const unsigned ofs = static_cast<unsigned>(ga_offset(kk, tile));
        auto g = make_gmem(reinterpret_cast<const D_AB*>(v.a) + ofs, v.a_range > ofs ? v.a_range - ofs : 0u);
        async_load_imm<T::VEC_A>(g, s_a.ptr, u_ga, u_sa + sa_offset(stage, kk), 0);
    };
    auto prefetch_b = [&](auto&, int stage, int tile, int kk) {
        const unsigned ofs = static_cast<unsigned>(gb_offset(kk, tile));
        auto g = make_gmem(reinterpret_cast<const D_AB*>(v.b) + ofs, v.b_range > ofs ? v.b_range - ofs : 0u);
        async_load_imm<T::VEC_B>(g, s_b.ptr, u_gb, u_sb + sb_offset(stage, kk), 0);
    };
    // Scales: global -> VGPR -> quad transpose -> LDS (MFMA layout).  A panel (2 K tiles) is loaded in tile t, stored in t + 1.
    using SF_PANEL = opus::vector_t<D_SF, T::VEC_GLOBAL_SCALE>;
    using SF_DW4 = opus::vector_t<opus::u32_t, 4>;
    SF_PANEL v_sf_pend;
    auto fetch_sfa = [&](int panel_k_begin) { return load<T::VEC_GLOBAL_SCALE>(g_sfa, u_gsfa.offsets[0] + panel_k_begin * T::NUM_KGROUPS * v.stride_sfa); };
    auto fetch_sfb = [&](int panel_k_begin) { return load<T::VEC_GLOBAL_SCALE>(g_sfb, u_gsfb.offsets[0] + panel_k_begin * T::NUM_KGROUPS * v.stride_sfb); };
    // 4x4 byte transpose in each lane quad (lane 4 q + e: [row r of fragment e] -> [repeat e]): swap with e ^ 1, then e ^ 2.
    const unsigned int sf_q = static_cast<unsigned int>(lane_id % 4);
    const unsigned int sf_sel1 = (sf_q & 1) ? 0x03070105u : 0x06020400u;
    const unsigned int sf_sel2 = (sf_q & 2) ? 0x03020706u : 0x05040100u;
    auto quad_transpose = [&](unsigned int x) {
        const unsigned int y = mov_dpp(x, opus::number<0xB1>{}, opus::number<0xF>{}, opus::number<0xF>{}, opus::bool_constant<true>{});   // quad_perm [1,0,3,2]
        const unsigned int t = __builtin_amdgcn_perm(y, x, sf_sel1);
        const unsigned int z = mov_dpp(t, opus::number<0x4E>{}, opus::number<0xF>{}, opus::number<0xF>{}, opus::bool_constant<true>{});   // quad_perm [2,3,0,1]
        return __builtin_amdgcn_perm(z, t, sf_sel2);
    };
    // Dword d = rows 4 d .. 4 d + 3 of the fragment; after the transpose it is the scale dword of row 4 d + lane % 4.
    auto put_sf = [&](auto& s_sf_, const auto& u_ssf, const SF_PANEL& raw, int buf) {
        const auto dw = __builtin_bit_cast(SF_DW4, raw);
        using SF_B4 = opus::vector_t<D_SF, 4>;
        const int o = buf * T::SFA_PANEL_BYTES;
        opus::static_for<4>([&](auto d) {
            store<4>(s_sf_, __builtin_bit_cast(SF_B4, quad_transpose(dw[d.value])), o + u_ssf.offsets[d.value]);
        });
    };

    // LDS -> VGPR, two transposing reads per operand.  The operands are pinned as in the NT pipeline (A in AGPR
    // 0..63, B in AGPR 64..127; each read and their concatenation carry the request).  The pins are hints; in the
    // committed image they hold: the transposing reads write AGPR 0..127, every MFMA takes its operands there, and
    // no register is spilled.  The results do not depend on them.
    // (per lane: the address of piece e of half 0, 4 values for A and 4 for B; the reads add constants for kk, t and
    // the half)
    const int ra_base = opus::layout_to_offsets<T::VEC_LDS>(u_ra)[0];
    const int rb_base = opus::layout_to_offsets<T::VEC_LDS>(u_rb)[0];
    const int piece_q = lane_id % T::smem_sub_a / 2;   // piece c of the lane's row is at position c ^ piece_q
    int ra_piece[T::E_M], rb_piece[T::E_N];
    opus::static_for<T::E_M>([&](auto e) { ra_piece[e.value] = ra_base + ((e.value ^ piece_q) - piece_q) * T::VEC_A; });
    opus::static_for<T::E_N>([&](auto e) { rb_piece[e.value] = rb_base + ((e.value ^ piece_q) - piece_q) * T::VEC_B; });
    constexpr auto ra_imm = opus::layout_imm_offsets_v<opus::remove_cvref_t<decltype(u_ra)>, T::VEC_LDS>;
    constexpr auto rb_imm = opus::layout_imm_offsets_v<opus::remove_cvref_t<decltype(u_rb)>, T::VEC_LDS>;
    auto tr4 = [&](auto& sm_, int ofs) {
        return __builtin_amdgcn_ds_read_tr4_b64_v2i32(reinterpret_cast<OPUS_LDS_ADDR i32x2_t*>(sm_.ptr + ofs));
    };
    auto load_a = [&](auto& sa_, auto half_) {
        constexpr int half = decltype(half_)::value;
        opus::static_for<T::E_K>([&](auto kk) { opus::static_for<T::E_M>([&](auto e) {
            constexpr int agpr = 0 + half * 32 + (kk.value * T::E_M + e.value) * 4;
            constexpr int i0 = kk.value * T::TR_READS + 0, i1 = kk.value * T::TR_READS + 1;
            i32x2_t lo, hi;
            [[clang::amdgpu_pin_agpr(agpr)]] lo = tr4(sa_, ra_piece[e.value] + (ra_imm[i0] - ra_imm[0]) + half * T::HALF_A_BYTES);
            [[clang::amdgpu_pin_agpr(agpr + 2)]] hi = tr4(sa_, ra_piece[e.value] + (ra_imm[i1] - ra_imm[0]) + half * T::HALF_A_BYTES);
            [[clang::amdgpu_pin_agpr(agpr)]] v_a[half][kk.value][e.value] = __builtin_shufflevector(lo, hi, 0, 1, 2, 3);
        }); });
    };
    auto load_b = [&](auto& sb_, auto half_) {
        constexpr int half = decltype(half_)::value;
        opus::static_for<T::E_K>([&](auto kk) { opus::static_for<T::E_N>([&](auto e) {
            constexpr int agpr = 64 + half * 32 + (kk.value * T::E_N + e.value) * 4;
            constexpr int i0 = kk.value * T::TR_READS + 0, i1 = kk.value * T::TR_READS + 1;
            i32x2_t lo, hi;
            [[clang::amdgpu_pin_agpr(agpr)]] lo = tr4(sb_, rb_piece[e.value] + (rb_imm[i0] - rb_imm[0]) + half * T::HALF_B_BYTES);
            [[clang::amdgpu_pin_agpr(agpr + 2)]] hi = tr4(sb_, rb_piece[e.value] + (rb_imm[i1] - rb_imm[0]) + half * T::HALF_B_BYTES);
            [[clang::amdgpu_pin_agpr(agpr)]] v_b[half][kk.value][e.value] = __builtin_shufflevector(lo, hi, 0, 1, 2, 3);
        }); });
    };
    // Scales LDS -> VGPR, issued early (C01) into v_sf*_next; read_sf moves half h into v_sfa / v_sfb once the current
    // tile's MFMAs no longer read it.
    using SF_KK = opus::vector_t<D_SF_PACK, T::E_K>;
    SF_KK v_sfa_next[2], v_sfb_next[2];
    auto load_sfa = [&](auto& rd_sfa_, int buf, int tile_in_panel) {
        const int off = buf * T::SFA_PANEL_BYTES + tile_in_panel * (T::SFA_PANEL_BYTES / 2);
        opus::static_for<2>([&](auto h) { v_sfa_next[h.value] = __builtin_bit_cast(SF_KK, load<T::VEC_LDS_SCALE>(rd_sfa_, u_rsfa.offsets[h.value] + off)); });
    };
    auto load_sfb = [&](auto& rd_sfb_, int buf, int tile_in_panel) {
        const int off = buf * T::SFB_PANEL_BYTES + tile_in_panel * (T::SFB_PANEL_BYTES / 2);
        opus::static_for<2>([&](auto h) { v_sfb_next[h.value] = __builtin_bit_cast(SF_KK, load<T::VEC_LDS_SCALE>(rd_sfb_, u_rsfb.offsets[h.value] + off)); });
    };
    auto read_sf = [&](auto h_) {
        constexpr int h = decltype(h_)::value;
        opus::static_for<T::E_K>([&](auto kk) { v_sfa[h][kk.value] = v_sfa_next[h][kk.value]; v_sfb[h][kk.value] = v_sfb_next[h][kk.value]; });
    };

    // LDS reads go through __restrict__ copies of the views, passed as function parameters (clang ignores __restrict__
    // on locals): without them the compiler cannot tell the reads from the in-flight LDS-DMA copies and puts a vmcnt(0)
    // before the reads.
    auto views = [&](OPUS_LDS_ADDR char* __restrict__ read_a, OPUS_LDS_ADDR char* __restrict__ read_b,
                     OPUS_LDS_ADDR char* __restrict__ read_sfa, OPUS_LDS_ADDR char* __restrict__ read_sfb, auto&& body) {
        auto rd_a = s_a;     rd_a.ptr = read_a;
        auto rd_b = s_b;     rd_b.ptr = read_b;
        auto rd_sfa = s_sfa; rd_sfa.ptr = read_sfa;
        auto rd_sfb = s_sfb; rd_sfb.ptr = read_sfb;
        body(rd_a, rd_b, rd_sfa, rd_sfb);
    };

    // Anchor of a schedule region, placed at its start for the quadrant (HM, HN) it computes.  An MFMA has no side
    // effect, so instruction selection may emit it ahead of the sched_barrier that precedes it in the source: the
    // quadrant then lands in the previous region, and the LDS reads meant to be spread between its MFMAs are issued
    // together after it, right before the next barrier.  The empty asm on the quadrant's scale dwords (inputs of every
    // one of its MFMAs) keeps the MFMAs behind it; it emits no instruction.
    auto anchor = [&](auto hm_, auto hn_) {
        constexpr int HM = decltype(hm_)::value, HN = decltype(hn_)::value;
        D_SF_PACK a0 = v_sfa[HM][0], a1 = v_sfa[HM][1], b0 = v_sfb[HN][0], b1 = v_sfb[HN][1];
        asm volatile("" : "+v"(a0), "+v"(a1), "+v"(b0), "+v"(b1));
        v_sfa[HM][0] = a0, v_sfa[HM][1] = a1, v_sfb[HN][0] = b0, v_sfb[HN][1] = b1;
    };

    // Per-wave instruction counts for sched_quadrant.
    constexpr int BUFFER_A = T::a_buffer_load_insts, BUFFER_B = T::b_buffer_load_insts;      // buffer_load ... lds per half tile
    constexpr int DS_A = T::E_K * T::E_M * T::TR_READS, DS_B = T::E_K * T::E_N * T::TR_READS;   // ds_read_b64_tr_b4 per half tile
    constexpr int DS_SF = T::HALVES * 2;                                                     // scale ds_read_b64 per K tile (A, B)
    constexpr int VALU_READ_SF = 0;                                                          // read_sf: register moves only
    constexpr int VALU_PUT_SF = T::VEC_GLOBAL_SCALE / 4 * (2 + 2);                           // put_sf: per dword 2 DPP + 2 v_perm
    constexpr int VMCNT_AB0 = BUFFER_A + BUFFER_B;                                           // C10's A0 / B0 copies left in flight
    // Prologue: load K tiles 0-1 and scale panels 0-1, store panel 0 to LDS, compute C00 of tile 0 (sfa of panel 1 stays in v_sf_pend).
    prefetch_a(g_a, 0, 0, 0);
    prefetch_b(g_b, 0, 0, 0);
    prefetch_a(g_a, 0, 0, 1);
    prefetch_b(g_b, 0, 0, 1);
    SF_PANEL v_nsfa0 = fetch_sfa(0);
    SF_PANEL v_nsfb0 = fetch_sfb(0);
    SF_PANEL v_sfb1;
    if (loops > T::SCALE_PANEL_TILES) {
        v_sfb1 = fetch_sfb(T::SCALE_PANEL_TILES);
        v_sf_pend = fetch_sfa(T::SCALE_PANEL_TILES);
    }
    if (loops > 1) {
        prefetch_a(g_a, 1, 1, 0);
        prefetch_b(g_b, 1, 1, 0);
        prefetch_a(g_a, 1, 1, 1);
        prefetch_b(g_b, 1, 1, 1);
        s_waitcnt_vmcnt(number<2 * (BUFFER_A + BUFFER_B) + 1>{});   // tile 1 + pending sfa may fly
    } else {
        s_waitcnt_vmcnt(0_I);
    }
    views(s_a.ptr, s_b.ptr, s_sfa.ptr, s_sfb.ptr, [&](auto& rd_a, auto& rd_b, auto& rd_sfa, auto& rd_sfb) {
        // A0 / B0 reads first; the scale transposes cover their latency.
        sync_threads();
        __builtin_amdgcn_sched_barrier(0);
        load_a(rd_a, number<0>{});
        load_b(rd_b, number<0>{});
        put_sf(rd_sfa, u_ssfa, v_nsfa0, 0);
        put_sf(rd_sfb, u_ssfb, v_nsfb0, 0);
        if (loops > T::SCALE_PANEL_TILES) put_sf(rd_sfb, u_ssfb, v_sfb1, 1);
        sched_group<SCHED_DS_READ, DS_A + DS_B>();   // A0, B0 first
        __builtin_amdgcn_sched_barrier(0);
        s_waitcnt_lgkmcnt(0_I);
        sync_threads();
        __builtin_amdgcn_sched_barrier(0);
        load_sfa(rd_sfa, 0, 0);
        load_sfb(rd_sfb, 0, 0);
        read_sf(number<0>{});
        read_sf(number<1>{});
        __builtin_amdgcn_sched_barrier(0);
        // C00(0) + read A1 / B1.
        anchor(number<0>{}, number<0>{});
        load_a(rd_a, number<1>{});
        load_b(rd_b, opus::number<1>{});
        mma_quadrant<T, 0, 0>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
        sched_quadrant<T, DS_A + DS_B, 0, 0>();
        __builtin_amdgcn_sched_barrier(0);
    });

    // Main loop: K tile t = C10, C01, C11 of t and C00 of t+1, reading t+1 and copying t+2.  Two K tiles per trip
    // (compile-time stage / panel parity); the first trip zeroes C (zc).  Scale buffers: read sf_rd, write sf_wr.
    int tile = 0;
    int sf_rd = 0;
    auto main_trip = [&](auto first_) {
        constexpr auto zc = opus::bool_constant<decltype(first_)::value>{};
        {   // even tile
            constexpr int stage = 0, next_stage = 1;
            const int sf_wr = sf_rd == T::SCALE_PANEL_BUFFERS - 1 ? 0 : sf_rd + 1;
            views(s_a.ptr + sa_offset(next_stage, 0), s_b.ptr + sb_offset(next_stage, 0), s_sfa.ptr, s_sfb.ptr,
                  [&](auto& rd_a, auto& rd_b, auto& rd_sfa, auto& rd_sfb) {
                // stage(t) is free for tile t+2.
                s_waitcnt_lgkmcnt(0_I);
                sync_threads();
                __builtin_amdgcn_sched_barrier(0);

                // C10 + copy A0 / B0 of t+2.
                anchor(number<1>{}, number<0>{});
                prefetch_a(g_a, stage, tile + 2, 0);
                prefetch_b(g_b, stage, tile + 2, 0);
                mma_quadrant<T, 1, 0, decltype(zc)::value>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
                sched_quadrant<T, 0, BUFFER_A + BUFFER_B, 0>();
                __builtin_amdgcn_sched_barrier(0);
                // tile t+1 landed (the copies above may still fly).
                s_waitcnt_vmcnt(number<VMCNT_AB0>{});
                sync_threads();
                __builtin_amdgcn_sched_barrier(0);

                // C01 + read scales / B0 of t+1, copy A1 / B1 of t+2.
                anchor(number<0>{}, number<1>{});
                load_sfa(rd_sfa, sf_rd, 1);
                load_sfb(rd_sfb, sf_rd, 1);
                load_b(rd_b, opus::number<0>{});
                prefetch_a(g_a, stage, tile + 2, 1);
                prefetch_b(g_b, stage, tile + 2, 1);
                mma_quadrant<T, 0, 1, decltype(zc)::value>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
                sched_quadrant<T, DS_B + DS_SF, BUFFER_A + BUFFER_B, 0>();
                __builtin_amdgcn_sched_barrier(0);

                __builtin_amdgcn_sched_barrier(0);   // empty region: keeps the schedule

                // C11 + read A0 of t+1, scales of half 0.
                anchor(number<1>{}, number<1>{});
                load_a(rd_a, number<0>{});
                read_sf(number<0>{});
                put_sf(rd_sfa, u_ssfa, v_sf_pend, sf_wr);   // panel step: sfa of t+2
                v_sf_pend = fetch_sfb(tile + 4);                 // and sfb of t+4
                mma_quadrant<T, 1, 1, decltype(zc)::value>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
                sched_quadrant<T, DS_A, 1, VALU_PUT_SF>();
                __builtin_amdgcn_sched_barrier(0);

                // C00 of t+1 + read A1 / B1 of t+1, scales of half 1.
                anchor(number<0>{}, number<0>{});
                load_a(rd_a, number<1>{});
                load_b(rd_b, opus::number<1>{});
                read_sf(number<1>{});
                mma_quadrant<T, 0, 0>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
                sched_quadrant<T, DS_A + DS_B, 0, VALU_READ_SF>();
                __builtin_amdgcn_sched_barrier(0);
            });
            sf_rd = sf_wr;                                     // after an even tile
        }
        {   // odd tile
            const int tile_odd = tile + 1;
            const int tile = tile_odd;
            constexpr int stage = 1, next_stage = 0;
            const int sf_wr = sf_rd == T::SCALE_PANEL_BUFFERS - 1 ? 0 : sf_rd + 1;
            views(s_a.ptr + sa_offset(next_stage, 0), s_b.ptr + sb_offset(next_stage, 0), s_sfa.ptr, s_sfb.ptr,
                  [&](auto& rd_a, auto& rd_b, auto& rd_sfa, auto& rd_sfb) {
                // stage(t) is free for tile t+2.
                s_waitcnt_lgkmcnt(0_I);
                sync_threads();
                __builtin_amdgcn_sched_barrier(0);

                // C10 + copy A0 / B0 of t+2.
                anchor(number<1>{}, number<0>{});
                prefetch_a(g_a, stage, tile + 2, 0);
                prefetch_b(g_b, stage, tile + 2, 0);
                mma_quadrant<T, 1, 0>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
                sched_quadrant<T, 0, BUFFER_A + BUFFER_B, 0>();
                __builtin_amdgcn_sched_barrier(0);
                // tile t+1 landed (the copies above may still fly).
                s_waitcnt_vmcnt(number<VMCNT_AB0>{});
                sync_threads();
                __builtin_amdgcn_sched_barrier(0);

                // C01 + read scales / B0 of t+1, copy A1 / B1 of t+2.
                anchor(number<0>{}, number<1>{});
                load_sfa(rd_sfa, sf_rd, 0);
                load_sfb(rd_sfb, sf_rd, 0);
                load_b(rd_b, opus::number<0>{});
                prefetch_a(g_a, stage, tile + 2, 1);
                prefetch_b(g_b, stage, tile + 2, 1);
                mma_quadrant<T, 0, 1>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
                sched_quadrant<T, DS_B + DS_SF, BUFFER_A + BUFFER_B, 0>();
                __builtin_amdgcn_sched_barrier(0);

                __builtin_amdgcn_sched_barrier(0);   // empty region: keeps the schedule

                // C11 + read A0 of t+1, scales of half 0.
                anchor(number<1>{}, number<1>{});
                load_a(rd_a, number<0>{});
                read_sf(number<0>{});
                put_sf(rd_sfb, u_ssfb, v_sf_pend, sf_wr);   // panel step: sfb of t+3
                v_sf_pend = fetch_sfa(tile + 3);                 // and sfa of t+3
                mma_quadrant<T, 1, 1>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
                sched_quadrant<T, DS_A, 1, VALU_PUT_SF>();
                __builtin_amdgcn_sched_barrier(0);

                // C00 of t+1 + read A1 / B1 of t+1, scales of half 1.
                anchor(number<0>{}, number<0>{});
                load_a(rd_a, number<1>{});
                load_b(rd_b, opus::number<1>{});
                read_sf(number<1>{});
                mma_quadrant<T, 0, 0>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
                sched_quadrant<T, DS_A + DS_B, 0, VALU_READ_SF>();
                __builtin_amdgcn_sched_barrier(0);
            });
        }
        };
    if (tile + 3 < loops) { main_trip(opus::bool_constant<true>{}); tile += 2; }
    else {
        opus::static_for<2>([&](auto hm) { opus::static_for<2>([&](auto hn) { opus::static_for<T::E_M * T::E_N>([&](auto f) {
            if constexpr (hm.value + hn.value > 0) clear(v_c[hm.value][hn.value][f.value]);
        }); }); });
    }
#pragma clang loop unroll(disable)
    for (; tile + 3 < loops; tile += 2) main_trip(opus::bool_constant<false>{});
    // Odd K tile count: one more even step.
    if (tile + 2 < loops) {
        constexpr int stage = 0, next_stage = 1;
        const int sf_wr = sf_rd == T::SCALE_PANEL_BUFFERS - 1 ? 0 : sf_rd + 1;
        views(s_a.ptr + sa_offset(next_stage, 0), s_b.ptr + sb_offset(next_stage, 0), s_sfa.ptr, s_sfb.ptr,
              [&](auto& rd_a, auto& rd_b, auto& rd_sfa, auto& rd_sfb) {
            // stage(t) is free for tile t+2.
            s_waitcnt_lgkmcnt(0_I);
            sync_threads();
            __builtin_amdgcn_sched_barrier(0);

            // C10 + copy A0 / B0 of t+2.
            anchor(number<1>{}, number<0>{});
            prefetch_a(g_a, stage, tile + 2, 0);
            prefetch_b(g_b, stage, tile + 2, 0);
            mma_quadrant<T, 1, 0>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
            sched_quadrant<T, 0, BUFFER_A + BUFFER_B, 0>();
            __builtin_amdgcn_sched_barrier(0);
            // tile t+1 landed (the copies above may still fly).
            s_waitcnt_vmcnt(number<VMCNT_AB0>{});
            sync_threads();
            __builtin_amdgcn_sched_barrier(0);

            // C01 + read scales / B0 of t+1, copy A1 / B1 of t+2.
            anchor(number<0>{}, number<1>{});
            load_sfa(rd_sfa, sf_rd, 1);
            load_sfb(rd_sfb, sf_rd, 1);
            load_b(rd_b, opus::number<0>{});
            prefetch_a(g_a, stage, tile + 2, 1);
            prefetch_b(g_b, stage, tile + 2, 1);
            mma_quadrant<T, 0, 1>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
            sched_quadrant<T, DS_B + DS_SF, BUFFER_A + BUFFER_B, 0>();
            __builtin_amdgcn_sched_barrier(0);

            // panel step: sfa of t+2 and sfb of t+4.
            put_sf(rd_sfa, u_ssfa, v_sf_pend, sf_wr);
            v_sf_pend = fetch_sfb(tile + 4);
            __builtin_amdgcn_sched_barrier(0);

            // C11 + read A0 of t+1, scales of half 0.
            anchor(number<1>{}, number<1>{});
            load_a(rd_a, number<0>{});
            read_sf(number<0>{});
            mma_quadrant<T, 1, 1>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
            sched_quadrant<T, DS_A, 1, VALU_READ_SF>();
            __builtin_amdgcn_sched_barrier(0);

            // C00 of t+1 + read A1 / B1 of t+1, scales of half 1.
            anchor(number<0>{}, number<0>{});
            load_a(rd_a, number<1>{});
            load_b(rd_b, opus::number<1>{});
            read_sf(number<1>{});
            mma_quadrant<T, 0, 0>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
            sched_quadrant<T, DS_A + DS_B, 0, VALU_READ_SF>();
            __builtin_amdgcn_sched_barrier(0);
        });
        sf_rd = sf_wr;
        ++tile;
    }

    // Epilogue 1: second-to-last K tile, no more copies.
    if (tile + 1 < loops) {
        const int next_stage = (tile & 1) ^ 1;
        views(s_a.ptr + sa_offset(next_stage, 0), s_b.ptr + sb_offset(next_stage, 0), s_sfa.ptr, s_sfb.ptr,
              [&](auto& rd_a, auto& rd_b, auto& rd_sfa, auto& rd_sfb) {
            mma_quadrant<T, 1, 0>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
            sched_quadrant<T, 0, 0, 0>();
            __builtin_amdgcn_sched_barrier(0);
            // tile t+1 landed.
            s_waitcnt_vmcnt(0_I);
            sync_threads();
            __builtin_amdgcn_sched_barrier(0);

            // C01 + read scales / B0 of t+1.
            anchor(number<0>{}, number<1>{});
            load_sfa(rd_sfa, sf_rd, (tile + 1) & 1);
            load_sfb(rd_sfb, sf_rd, (tile + 1) & 1);
            load_b(rd_b, opus::number<0>{});
            mma_quadrant<T, 0, 1>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
            sched_quadrant<T, DS_B + DS_SF, 0, 0>();
            __builtin_amdgcn_sched_barrier(0);

            // C11 + read A0 of t+1, scales of half 0.
            anchor(number<1>{}, number<1>{});
            load_a(rd_a, number<0>{});
            read_sf(number<0>{});
            mma_quadrant<T, 1, 1>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
            sched_quadrant<T, DS_A, 1, VALU_READ_SF>();
            __builtin_amdgcn_sched_barrier(0);

            // C00 of t+1 + read A1 / B1 of t+1, scales of half 1.
            anchor(number<0>{}, number<0>{});
            load_a(rd_a, number<1>{});
            load_b(rd_b, opus::number<1>{});
            read_sf(number<1>{});
            mma_quadrant<T, 0, 0>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
            sched_quadrant<T, DS_A + DS_B, 0, VALU_READ_SF>();
            __builtin_amdgcn_sched_barrier(0);
        });
        ++tile;
    }

    // Epilogue 2: last K tile (one tile per block: nothing of a next output tile is copied).
    {
        s_waitcnt_lgkmcnt(0_I);
        sync_threads();
        __builtin_amdgcn_sched_barrier(0);

        mma_quadrant<T, 1, 0>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
        sched_quadrant<T, 0, 0, 0>();
        __builtin_amdgcn_sched_barrier(0);

        mma_quadrant<T, 0, 1>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
        sched_quadrant<T, 0, 0, 0>();
        __builtin_amdgcn_sched_barrier(0);

        mma_quadrant<T, 1, 1>(mma, v_a, v_b, v_c, v_sfa, v_sfb);
        sched_quadrant<T, 0, 0, 0>();
        __builtin_amdgcn_sched_barrier(0);
    }

    // Write back C: the MXFP4 NT pipeline's, in fp32.  C goes through LDS half a tile at a time (rows padded to
    // B_N + 8) so that a store fills whole 128 B lines (the fragments straight to global memory are half lines of 16
    // rows: 6 - 20% slower on 8192^3, measured); with a source (src, or C itself for a later segment) the half is
    // read, added and stored (full-row read-modify-write).  Segment s of a tile waits for turn == s, then acquires C.
    constexpr int c_lds_stride = T::C_LDS_STRIDE;
    constexpr int VEC_OUT = 16 / sizeof(D_C);  // 16 bytes per lane
    constexpr int OUT_ITERS = T::HALF_B_M * T::B_N / (T::BLOCK_SIZE * VEC_OUT);
    auto s_c = make_smem(reinterpret_cast<D_C*>(smem_ab));
    auto g_src = make_gmem(reinterpret_cast<const D_C*>(v.src), v.src_range);
    const bool has_src = v.src_range != 0u;
    // Opaque lane id: the write-back offsets are recomputed here, not kept live from the prologue.
    unsigned int lane_mask_e = ~0u;
    asm volatile("" : "+s"(lane_mask_e));
    const int lane_e = static_cast<int>(__builtin_amdgcn_mbcnt_hi(lane_mask_e, __builtin_amdgcn_mbcnt_lo(lane_mask_e, 0u)));
    const int output_thread_id = wave_id * T::WARP_SIZE + lane_e;
    // The wait and the hand-over are uniform per wave (every wave polls turn, wave 0 stores it): the same under
    // `thread_id_x() == 0` is divergent control flow across the pinned registers and costs 45 VGPR spills, about
    // 3.5 us per tile (measured).
    const int seg_u = __builtin_amdgcn_readfirstlane(v.seg), nseg_u = __builtin_amdgcn_readfirstlane(v.nseg);
    if (seg_u > 0) {
        while (__builtin_amdgcn_readfirstlane(__hip_atomic_load(v.turn, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) != seg_u)
            __builtin_amdgcn_s_sleep(2);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    // all waves have finished their last LDS reads
    s_waitcnt_vmcnt(0_I);
    s_waitcnt_lgkmcnt(0_I);
    sync_threads();
    __builtin_amdgcn_sched_barrier(0);
    auto p_coord_c = opus::make_tuple(wave_id_m, lane_e % mma.grpn_c, wave_id_n, lane_e / mma.grpn_c);
    auto u_sc = partition_layout_c<T::VEC_C>(mma, opus::make_tuple(opus::number<c_lds_stride>{}, 1_I), p_coord_c);
    // fp32 quadrant -> LDS (columns half_tile_n * HALF_B_N of the staged half).
    auto stage_quadrant = [&](const auto& acc, int half_tile_n) {
        typename MMA::vtype_c quad;
        opus::static_for<T::E_M * T::E_N>([&](auto f) {
            opus::set_slice(quad, acc[f.value], opus::number<f.value * MMA::mma_c_len>{}, opus::number<(f.value + 1) * MMA::mma_c_len>{});
        });
        store<T::VEC_C>(s_c, quad, u_sc + half_tile_n * T::HALF_B_N);
    };
    auto sync_lds = [&]() {
        s_waitcnt_lgkmcnt(0_I);
        sync_threads();
        __builtin_amdgcn_sched_barrier(0);
    };
    using out_vec_t = opus::vector_t<D_C, VEC_OUT>;
    // Half tile LDS -> global.  No source: all reads before the stores.  Source: SRC_CHUNKS chunks of read, add,
    // store (the whole half read first keeps 2 x OUT_ITERS vectors live and spills).
    constexpr int SRC_CHUNKS = 4;
    constexpr int CHUNK_ITERS = OUT_ITERS / SRC_CHUNKS;
    static_assert(OUT_ITERS % SRC_CHUNKS == 0);
    auto copy_output_half = [&](int half_tile_m) {
        if (!has_src) {
            out_vec_t value[OUT_ITERS];
            opus::static_for<OUT_ITERS>([&](auto i) {
                const int linear = output_thread_id * VEC_OUT + decltype(i)::value * T::BLOCK_SIZE * VEC_OUT;
                value[i.value] = load<VEC_OUT>(s_c, (linear / T::B_N) * c_lds_stride + linear % T::B_N);
            });
            opus::static_for<OUT_ITERS>([&](auto i) {
                const int linear = output_thread_id * VEC_OUT + decltype(i)::value * T::BLOCK_SIZE * VEC_OUT;
                const int r = linear / T::B_N + half_tile_m * T::HALF_B_M, c = linear % T::B_N;
                store<VEC_OUT>(g_c, value[i.value], r * v.stride_c + c, 0, opus::number<C_AUX>{});
            });
        } else {
            opus::static_for<SRC_CHUNKS>([&](auto ch) {
                out_vec_t src[CHUNK_ITERS];
                opus::static_for<CHUNK_ITERS>([&](auto i) {
                    const int linear = output_thread_id * VEC_OUT + (ch.value * CHUNK_ITERS + i.value) * T::BLOCK_SIZE * VEC_OUT;
                    const int r = linear / T::B_N + half_tile_m * T::HALF_B_M, c = linear % T::B_N;
                    src[i.value] = load<VEC_OUT>(g_src, r * v.stride_c + c);
                });
                opus::static_for<CHUNK_ITERS>([&](auto i) {
                    const int linear = output_thread_id * VEC_OUT + (ch.value * CHUNK_ITERS + i.value) * T::BLOCK_SIZE * VEC_OUT;
                    const int r = linear / T::B_N + half_tile_m * T::HALF_B_M, c = linear % T::B_N;
                    const auto value = load<VEC_OUT>(s_c, (linear / T::B_N) * c_lds_stride + c);
                    store<VEC_OUT>(g_c, value + src[i.value], r * v.stride_c + c, 0, opus::number<C_AUX>{});
                });
            });
        }
    };
    stage_quadrant(v_c[0][0], 0);
    stage_quadrant(v_c[0][1], 1);
    sync_lds();
    copy_output_half(0);
    sync_lds();
    stage_quadrant(v_c[1][0], 0);
    stage_quadrant(v_c[1][1], 1);
    sync_lds();
    copy_output_half(1);
    // hand the tile to the next segment once every wave's C stores are visible (release)
    if (seg_u + 1 < nseg_u) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        sync_threads();
        if (wave_id == 0)
            __hip_atomic_store(v.turn, seg_u + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

}   // namespace opus_mxfp4_tn

// K-grouped kernel (wgrad TN): block -> (work item, M tile, N tile), the item's tiles in band_order.
template<typename Traits>
__device__ __forceinline__ void
gemm_a4w4_mxfp4_tn_k_grouped_body(const opus_gemm_a4w4_k_grouped_kargs_gfx950& kargs) {
    using namespace opus_mxfp4_tn;
    using T = opus::remove_cvref_t<Traits>;
    using D_C = typename T::D_C;
    const int wgid = opus::block_id_x();
    const int num_tiles_n = kargs.n / T::B_N;
    const int tiles_m = ceil_div(kargs.m, T::B_M);
    const int item = wgid / (tiles_m * num_tiles_n);
    int m_tile, n_tile;
    band_order(wgid % (tiles_m * num_tiles_n), tiles_m, num_tiles_n, m_tile, n_tile);
    const tile_t c_tile = k_grouped_tile<T>(kargs, item * tiles_m + m_tile);
    if (c_tile.row < 0) return;
    const int row = c_tile.row, col = n_tile * T::B_N;
    // the segment's K tiles; an empty group computes C_g = src_g (or 0) from one tile of zeros
    const int loops = c_tile.k_rows > 0 ? ceil_div(c_tile.k_rows, T::B_K) : 1;

    // Views from the segment's first row, ranges ending at its last row (bytes); the tile's columns start at
    // byte row / 2 (col / 2) of a row.
    tile_view_t v;
    const long long r0 = c_tile.k_row0;
    v.a = reinterpret_cast<const char*>(kargs.ptr_a) + r0 * kargs.stride_a + row / 2;
    v.a_range = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(max(c_tile.k_rows * kargs.stride_a - row / 2, 0)));
    v.b = reinterpret_cast<const char*>(kargs.ptr_b) + r0 * kargs.stride_b + col / 2;
    v.b_range = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(max(c_tile.k_rows * kargs.stride_b - col / 2, 0)));
    const int k_groups = ceil_div(c_tile.k_rows, T::GROUP_K);
    v.sfa = reinterpret_cast<const char*>(kargs.ptr_sfa) + r0 / T::GROUP_K * kargs.stride_sfa + row;
    v.sfa_range = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(max(k_groups * kargs.stride_sfa - row, 0)));
    v.sfb = reinterpret_cast<const char*>(kargs.ptr_sfb) + r0 / T::GROUP_K * kargs.stride_sfb + col;
    v.sfb_range = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(max(k_groups * kargs.stride_sfb - col, 0)));
    const long long c_ofs = c_tile.group * kargs.stride_c_group + static_cast<long long>(row) * kargs.stride_c + col;
    D_C* const c = reinterpret_cast<D_C*>(kargs.ptr_c) + c_ofs;
    v.c = c;
    v.c_range = __builtin_amdgcn_readfirstlane(
        static_cast<unsigned>(((T::B_M - 1) * kargs.stride_c + T::B_N) * sizeof(D_C)));
    v.stride_a = kargs.stride_a;
    v.stride_b = kargs.stride_b;
    v.stride_sfa = kargs.stride_sfa;
    v.stride_sfb = kargs.stride_sfb;
    v.stride_c = kargs.stride_c;
    v.loops = loops;
    // segment 0 adds src (none: 0), later ones C itself
    const void* const src = c_tile.seg > 0 ? static_cast<const void*>(c)
        : kargs.ptr_src != nullptr ? static_cast<const void*>(reinterpret_cast<const D_C*>(kargs.ptr_src) + c_ofs)
                                   : nullptr;
    v.src = src != nullptr ? src : c;
    v.src_range = src != nullptr ? v.c_range : 0u;
    v.turn = kargs.turn + (c_tile.group * tiles_m + row / T::B_M) * num_tiles_n + col / T::B_N;
    v.seg = c_tile.seg;
    v.nseg = c_tile.nseg;
    __shared__ __attribute__((aligned(16))) char smem_ab[T::SMEM_A_BYTES + T::SMEM_B_BYTES];
    __shared__ char smem_sfa[T::SCALE_PANEL_BUFFERS * T::SFA_PANEL_BYTES];
    __shared__ char smem_sfb[T::SCALE_PANEL_BUFFERS * T::SFB_PANEL_BYTES];
    opus_mxfp4_tn::gemm_a4w4_mxfp4_tn_k_grouped_tile<T>(v, smem_ab, smem_sfa, smem_sfb);
}
#endif // gfx950 device
