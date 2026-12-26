// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

// gfx950 MoE token permute / unpermute: the entries (opus_moe_token_reorder.cu) and the kernel arguments (host launcher
// and device code). aiter_tensor_t keeps this header torch-free. Shapes and numeric rules:
// aiter/ops/opus/moe_token_reorder.py.
#include "aiter_tensor.h"

#include <optional>

// Rows every expert's group is padded to (the grouped GEMMs' OPUS_A16W16_GROUP_ALIGN).
#define OPUS_MOE_TOKEN_REORDER_GROUP_ALIGN 128

// Threads of a workgroup. One workgroup moves one row; thread i moves its 16-byte chunks i, i + 256, ...
#define OPUS_MOE_TOKEN_REORDER_THREADS 256
// bf16 elements of a chunk (one 16-byte load per lane).
#define OPUS_MOE_TOKEN_REORDER_VEC 8

// Last-level cache of gfx950 (bytes). A gather source that is read once per call and is larger than this is
// loaded non-temporal (measured: faster above, slower below, where repeated calls find the rows cached).
#define OPUS_MOE_TOKEN_REORDER_LLC_BYTES (256ll << 20)

// The sort kernels: one workgroup takes a block of OPUS_MOE_SORT_TOKENS tokens (one thread per token) and
// has one thread per expert: up to OPUS_MOE_SORT_EXPERTS experts.
#define OPUS_MOE_SORT_TOKENS 256
#define OPUS_MOE_SORT_EXPERTS 256
// The counts workspace of the sort holds the token blocks rounded up to this, for every expert (the blocks whose
// counts an expert's thread loads together).
#define OPUS_MOE_SORT_COUNT_BATCH 64
// Experts whose padding rows one fill workgroup of the sort writes (32 threads per expert).
#define OPUS_MOE_SORT_FILL_EXPERTS 8

// ---- kernel arguments -----------------------------------------------------------

// The sort: expert_ids -> the row of every token.
struct opus_moe_sort_kargs {
    const int* expert_ids;   // [N]
    int* counts;             // [E, blocks rounded up]  workspace: tokens of each expert in each token block
    int* reverse_sorted;     // [N]  row of token i, -1: its id is not an expert
    int* sorted_token_ids;   // [R]  token of the row, -1: padding
    int* grouped_layout;     // [R]  expert of the row, -1: padding
    int* group_rows;         // [E]  rows of each expert, without padding
    int* group_starts;       // [E]  first row of each expert
    int* padded_rows;        // [1]  allocation length, only during padded preparation
    int tokens, experts, rows;
    int blocks;              // token blocks: ceil(N / tokens of a block)
};

struct opus_moe_mask_kargs {
    const int* sorted_token_ids;
    const int* group_rows;
    int* masked_token_ids;
    int* reverse_sorted;
    int rows, tokens, experts, max_m;
};

// The row movers (K2 / K3 / K4): one workgroup per row of dst. dst[b] = src[index[b]], times weights[b] if given;
// index[b] < 0: the row is zero.
struct opus_moe_permute_rows_kargs {
    const char* src;        // [rows of src, H]
    char* dst;              // [rows of dst, H]
    const int* index;       // [rows of dst]  K2: sorted_token_ids, K3 / K4: reverse_sorted
    const float* weights;   // [rows of dst]  K4, else nullptr
    int chunks;             // H / OPUS_MOE_TOKEN_REORDER_VEC
    int stream;             // non-temporal loads of src
};

// K5: one workgroup per row of d_perm.
struct opus_moe_unpermute_bwd_kargs {
    const char* d_out;             // [N, H]
    const char* y_perm;            // [R, H]
    const float* weights;          // [N]
    const int* sorted_token_ids;   // [R]  token of the row, -1: padding (the row of d_perm is zero)
    char* d_perm;                  // [R, H]
    float* d_weights;              // [N]
    int chunks;
    int stream;                    // non-temporal loads of d_out / y_perm
};

// ---- entries --------------------------------------------------------------------

// Count the tokens and compute group starts. A padded sort also writes the exact allocation length.
void opus_moe_sort_prepare(aiter_tensor_t& expert_ids,
                          aiter_tensor_t& counts,
                          aiter_tensor_t& group_rows,
                          aiter_tensor_t& group_starts,
                          std::optional<aiter_tensor_t> padded_rows);

// Write the two row maps and the per-row expert IDs from the prepared counts and starts.
void opus_moe_sort_rows(aiter_tensor_t& expert_ids,
                       aiter_tensor_t& counts,
                       aiter_tensor_t& group_rows,
                       aiter_tensor_t& group_starts,
                       aiter_tensor_t& reverse_sorted,
                       aiter_tensor_t& sorted_token_ids,
                       aiter_tensor_t& grouped_layout,
                       bool pad);

// Place the sorted tokens into fixed slots. reverse_sorted is initialized to -1 by the caller.
void opus_moe_mask_rows(aiter_tensor_t& sorted_token_ids,
                       aiter_tensor_t& group_rows,
                       aiter_tensor_t& masked_token_ids,
                       aiter_tensor_t& reverse_sorted,
                       int max_m);

// Scatter copy (K2): x_perm[r] = x[sorted_token_ids[r]], the rows with -1 (padding) 0. x [N, H], x_perm [R, H].
void opus_moe_permute_fwd(aiter_tensor_t& x, aiter_tensor_t& sorted_token_ids, aiter_tensor_t& x_perm);

// Gather copy (K3): dx[i] = d_perm[reverse_sorted[i]] (a token without a row: 0). d_perm [R, H], dx [N, H].
void opus_moe_permute_bwd(aiter_tensor_t& d_perm, aiter_tensor_t& reverse_sorted, aiter_tensor_t& dx);

// K4: out[i] = weights[i] * y_perm[reverse_sorted[i]], one rounding to bf16. weights fp32 [N] (or [N, 1]).
void opus_moe_unpermute_fwd(aiter_tensor_t& y_perm,
                            aiter_tensor_t& reverse_sorted,
                            aiter_tensor_t& weights,
                            aiter_tensor_t& out);

// K5: with i = sorted_token_ids[r]: d_perm[r] = weights[i] * d_out[i] (padding rows 0),
// d_weights[i] = dot(d_out[i], y_perm[r]). weights / d_weights fp32 [N] (or [N, 1]).
void opus_moe_unpermute_bwd(aiter_tensor_t& d_out,
                            aiter_tensor_t& y_perm,
                            aiter_tensor_t& weights,
                            aiter_tensor_t& sorted_token_ids,
                            aiter_tensor_t& d_perm,
                            aiter_tensor_t& d_weights);
