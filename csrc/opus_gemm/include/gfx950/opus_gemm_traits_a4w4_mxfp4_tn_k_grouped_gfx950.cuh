// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Traits of the gfx950 MXFP4 K-grouped GEMM (weight gradient, TN) on the a4w4_mxfp4_nt pipeline: the K tile,
// stages, scale panels and MFMA order of the MXFP4 NT GEMM (opus_gemm_traits_a4w4_mxfp4_nt_gfx950.cuh), with both
// operands stored along the other axis:
//   A   [R, ceil(M/2)]   fp4x2 (e2m1), row-major: byte m / 2 of row r holds columns m (low nibble, m even) and m + 1
//   B   [R, ceil(N/2)]   fp4x2, the same
//   SFA [R/32, M]  E8M0, 32x1 along the rows (the contraction): one scale per 32 rows of a column
//   SFB [R/32, N]  E8M0, the same
//   C   [G, M, N]  fp32
// A plan kernel turns grouped_layout into the work-item table the kernel's blocks read (both below); stride_a /
// stride_b are the row pitches in bytes.
#pragma once

#include <cstdint>
#include <opus/opus.hpp>
#include "../opus_gemm_utils.cuh"

// Every group starts at a multiple of this many rows; one E8M0 scale covers this many rows of a column.
constexpr int OPUS_A4W4_K_GROUPED_ALIGN = 128;
constexpr int OPUS_A4W4_K_GROUPED_SCALE_ROWS = 32;

// Kernel arguments: C[g] = (src[g] +) A_g^T B_g, group g in rows of A [R][ceil(M/2)] / B [R][ceil(N/2)]; the segments of a
// tile add in order through turn (bit-reproducible); table from the plan kernel. Scales 32x1 along the rows:
// [R/32][M / N].
struct opus_gemm_a4w4_k_grouped_kargs_gfx950 {
    const void* __restrict__ ptr_a;
    const void* __restrict__ ptr_b;
    void* __restrict__ ptr_c;
    const void* __restrict__ ptr_src;
    const int* __restrict__ table;      // [items][4]
    int* __restrict__ turn;             // [G][tiles]
    const void* __restrict__ ptr_sfa;
    const void* __restrict__ ptr_sfb;
    long long stride_c_group;
    int m;
    int n;
    int stride_a;
    int stride_b;
    int stride_c;
    int stride_sfa;
    int stride_sfb;
    int write_empty;
};
static_assert(sizeof(opus_gemm_a4w4_k_grouped_kargs_gfx950) == 104);

// Plan kernel arguments: grouped_layout [groups] -> table, zeroed turn.
struct opus_gemm_a4w4_k_grouped_plan_kargs_gfx950 {
    const int* __restrict__ grouped_layout;   // [G] rows per group
    int* __restrict__ table;            // [full_items + G][4]
    int* __restrict__ turn;             // [turn_count], zeroed
    int groups;                         // G
    int seg_len;                        // rows per full segment (multiple of OPUS_A4W4_K_GROUPED_ALIGN)
    int rows;                           // R
    int full_items;                     // full-segment slots (>= the number of full segments)
    int turn_count;
    int max_rows;                       // the most rows a segment may have (32-bit offsets); more: trap
};
static_assert(sizeof(opus_gemm_a4w4_k_grouped_plan_kargs_gfx950) == 48);
constexpr int OPUS_A4W4_K_GROUPED_PLAN_THREADS = 1024;

template<int BM = 256, int BN = 256>
struct opus_gemm_a4w4_mxfp4_tn_k_grouped_traits_gfx950 {
    static_assert(BM == 256 && BN == 256, "MXFP4 K-grouped tiles are 256x256");
    using D_C = opus::fp32_t;

    static constexpr int BLOCK_SIZE = 256;
    static constexpr int WARP_SIZE = 64;
    static constexpr int NUM_WAVES = BLOCK_SIZE / WARP_SIZE;   // 4

    static constexpr int B_M = BM;
    static constexpr int B_N = BN;
    static constexpr int B_K = 256;                            // rows of A / B per K tile (fp4 elements of a column)
    static constexpr int ELEMS_PER_BYTE = 2;

    static constexpr int T_M = 2;
    static constexpr int T_N = 2;
    static constexpr int T_K = 1;
    static_assert(NUM_WAVES == T_M * T_N * T_K);

    static constexpr int W_M = 16;
    static constexpr int W_N = 16;
    static constexpr int W_K = 128;                            // rows per MFMA

    static constexpr int HALVES = 2;                           // the block tile is 2 x 2 half tiles
    static constexpr int HALF_B_M = B_M / HALVES;
    static constexpr int HALF_B_N = B_N / HALVES;
    static constexpr int H_M = HALVES, H_N = HALVES;
    static constexpr int E_M = HALF_B_M / (W_M * T_M);         // 4
    static constexpr int E_N = HALF_B_N / (W_N * T_N);
    static constexpr int E_K = B_K / (W_K * T_K);              // 2
    static_assert(E_K == 2 && E_M == 4 && E_N == 4);

    static constexpr int VEC_A = 16;                           // bytes per lane of a copy
    static constexpr int VEC_B = 16;
    static constexpr int VEC_C = 4;
    // Bytes of the tile in one row of A / B (B_M fp4), its 16-byte pieces, and the bytes of a half tile.
    static constexpr int ROW_A_BYTES = B_M / ELEMS_PER_BYTE;                // 128
    static constexpr int ROW_B_BYTES = B_N / ELEMS_PER_BYTE;
    static constexpr int A_PIECES = ROW_A_BYTES / VEC_A;                    // 8
    static constexpr int B_PIECES = ROW_B_BYTES / VEC_B;
    static constexpr int HALF_A_BYTES = HALF_B_M / ELEMS_PER_BYTE;          // 64
    static constexpr int HALF_B_BYTES = HALF_B_N / ELEMS_PER_BYTE;
    // LDS reads: a transposing read (ds_read_b64_tr_b4) takes 8 bytes (16 columns) of 16 consecutive rows; an
    // MFMA operand of a lane (32 rows of one column) is two of them.
    static constexpr int VEC_LDS = 8;
    static constexpr int TR_ROWS = 16;
    static constexpr int GROUP_K = 32;
    static constexpr int TR_READS = GROUP_K / TR_ROWS;                      // 2

    // LDS (A and B identical): one wave issue = 64 lanes x 16 B = 1 KB = 8 rows of the tile's 128 B (8 neighbouring
    // lanes copy 128 contiguous bytes of global memory, as the NT pipeline's issues); chunk stride 1088 B (64 B pad).
    // The pieces of row r of a chunk are XOR-swizzled: piece c at position c ^ (r / 2).  The 16 lanes of a transposing
    // read (one piece of 16 rows = 2 chunks) then take 16 different 16-byte positions of a 256-byte window.
    // A K tile is copied in two parts, its K halves (rows 0 .. 127 and 128 .. 255, i.e. kk = 0 and 1).
    static constexpr int smem_padding = 64;
    static constexpr int smem_linear_wave_a = WARP_SIZE * VEC_A;            // 1024
    static constexpr int smem_linear_wave_b = WARP_SIZE * VEC_B;
    static constexpr int smem_sub_a = smem_linear_wave_a / ROW_A_BYTES;     // 8 rows per chunk
    static constexpr int smem_sub_b = smem_linear_wave_b / ROW_B_BYTES;
    static_assert(2 * smem_sub_a == TR_ROWS && 2 * smem_sub_b == TR_ROWS);
    static constexpr int smem_m_rep = W_K / smem_sub_a;                     // 16 chunks per K half
    static constexpr int smem_n_rep = W_K / smem_sub_b;
    // buffer_load ... lds (b128) per wave per K half per K tile.
    static constexpr int a_buffer_load_insts = ROW_A_BYTES * W_K / (BLOCK_SIZE * VEC_A);    // 4
    static constexpr int b_buffer_load_insts = ROW_B_BYTES * W_K / (BLOCK_SIZE * VEC_B);

    // Scales: [R/32, M] UE8M0, 8 K groups (rows of the scales) per K tile.  Global -> VGPR: writer wave (half h, w),
    // lane 4 q + e reads 16 B = the scales of K group q of the panel (16 K groups = 2 K tiles) for the 16 columns of
    // fragment e; a 4x4 byte transpose inside each lane quad makes byte e = repeat e of 4 of those columns; written to
    // LDS as [K tile][half][w][slot 64][8 B]: 4 waves x 64 slots x 8 B = 2 KB per K tile.
    static constexpr int NUM_KGROUPS = B_K / GROUP_K;                       // 8
    static constexpr int VEC_GLOBAL_SCALE = 16;
    static constexpr int SCALE_PANEL_GROUPS = VEC_GLOBAL_SCALE;                 // 16
    static constexpr int SCALE_PANEL_TILES = SCALE_PANEL_GROUPS / NUM_KGROUPS;  // 2
    static constexpr int VEC_LDS_SCALE = NUM_KGROUPS;                           // 8 bytes per (slot, K tile)
    static constexpr int SFA_PANEL_BYTES = SCALE_PANEL_TILES * NUM_WAVES * WARP_SIZE * VEC_LDS_SCALE;   // 4096
    static constexpr int SFB_PANEL_BYTES = SFA_PANEL_BYTES;
    static constexpr int SCALE_PANEL_BUFFERS = 3;

    static constexpr int SMEM_A_BYTES = smem_m_rep * (smem_linear_wave_a + smem_padding) * 4;
    static constexpr int SMEM_B_BYTES = smem_n_rep * (smem_linear_wave_b + smem_padding) * 4;
    // Epilogue: C is staged in the A / B stages half a tile (HALF_B_M rows of B_N + 8 fp32) at a time.
    static constexpr int C_LDS_STRIDE = B_N + 8;
    static_assert(HALF_B_M * C_LDS_STRIDE * static_cast<int>(sizeof(D_C)) <= SMEM_A_BYTES + SMEM_B_BYTES);
    static constexpr int LDS_BYTES = SMEM_A_BYTES + SMEM_B_BYTES + SCALE_PANEL_BUFFERS * (SFA_PANEL_BYTES + SFB_PANEL_BYTES);
    static_assert(LDS_BYTES <= 163840);
};
