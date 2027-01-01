// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Kernel argument ABI of the opus MLA sparse prefill kernels. The prebuilt code objects are compiled
// against it, so a layout change requires rebuilding them.

#pragma once

#include <cstddef>

#include "mla_prefill_split.h"

struct opus_mla_v4_prefill_kargs
{
    const void* __restrict__ q_ptr;          // [N, H, D]
    const void* __restrict__ unified_kv_ptr; // [total_pages, D], prefix source
    const void* __restrict__ kv_ptr;         // [total_tokens, D], extend source
    const void* __restrict__ attn_sink_ptr;  // [H], softmax denominator sink, may be nullptr
    void* __restrict__ out_ptr;              // [N, H, D]
    const int* __restrict__ kv_indptr_prefix;  // [N+1]
    const int* __restrict__ kv_indices_prefix; // [nnz_prefix]
    const int* __restrict__ kv_indptr_extend;  // [N+1]
    const int* __restrict__ kv_indices_extend; // [nnz_extend]
    int N;
    int H;
    int D;
    int total_pages;
    int total_tokens;
    int stride_qo_n;
    int stride_qo_h;
    int stride_kv_page;
    float softmax_scale;
};

// NoPE fp8, RoPE bf16.
struct opus_mla_v4_prefill_fp8_kargs
{
    const void* __restrict__ q_nope_ptr;          // [N, H, D_NOPE_PADDED] fp8
    const void* __restrict__ q_rope_ptr;          // [N, H, D_ROPE]        bf16
    const void* __restrict__ unified_kv_nope_ptr; // [total_pages, D_NOPE_PADDED] fp8
    const void* __restrict__ unified_kv_rope_ptr; // [total_pages, D_ROPE]        bf16
    const void* __restrict__ kv_nope_ptr;         // [total_tokens, D_NOPE_PADDED] fp8
    const void* __restrict__ kv_rope_ptr;         // [total_tokens, D_ROPE]        bf16
    const void* __restrict__ attn_sink_ptr;       // [H], may be nullptr
    void* __restrict__ out_ptr;                   // [N, H, D_HEAD] bf16
    const int* __restrict__ kv_indptr_prefix;     // [N+1]
    const int* __restrict__ kv_indices_prefix;    // [nnz_prefix]
    const int* __restrict__ kv_indptr_extend;     // [N+1]
    const int* __restrict__ kv_indices_extend;    // [nnz_extend]
    int N;
    int H;
    int total_pages;
    int total_tokens;
    int stride_q_nope_n;
    int stride_q_nope_h;
    int stride_q_rope_n;
    int stride_q_rope_h;
    int stride_o_n;
    int stride_o_h;
    int stride_kv_nope_page;
    int stride_kv_rope_page;
    float softmax_scale;
};

struct opus_mla_v41_prefill_kargs
{
    const void* __restrict__ q_ptr;                // [N, H, D] e4m3
    const void* __restrict__ q_scale_ptr;          // [N, H, D / 32] e8m0
    const void* __restrict__ unified_kv_ptr;       // [total_pages, D] e4m3, or [total_pages, D / 2] e2m1 pairs (a8w4)
    const void* __restrict__ unified_kv_scale_ptr; // [total_pages, D / 32] e8m0, or [total_pages, D / 16] e4m3 (a8w4)
    const void* __restrict__ kv_ptr;               // [total_tokens, D], extend source
    const void* __restrict__ kv_scale_ptr;         // [total_tokens, D / 32]
    const void* __restrict__ attn_sink_ptr;        // [H] fp32, may be nullptr
    void* __restrict__ out_ptr;                    // [N, H, D] bf16
    const int* __restrict__ kv_indptr_prefix;      // [N + 1]
    const int* __restrict__ kv_indices_prefix;     // [nnz_prefix]
    const int* __restrict__ kv_indptr_extend;      // [N + 1]
    const int* __restrict__ kv_indices_extend;     // [nnz_extend]
    int N;
    int H;
    int total_pages;
    int total_tokens;
    int stride_q_n;
    int stride_q_h;
    int stride_q_scale_n;
    int stride_q_scale_h;
    int stride_o_n;
    int stride_o_h;
    int stride_unified_kv_page;       // bytes
    int stride_unified_kv_scale_page; // bytes
    int stride_kv_page;               // bytes
    int stride_kv_scale_page;         // bytes
    float softmax_scale;
};

// Direct vLLM 584 B/token `fp8_ds_mla` paged KV cache + single bf16 Q (Arm I bf16xbf16 and Arm II fp8xfp8).
// A cache is [num_blocks, block_size, 584] uint8 whose blocks are laid out as
//   [block_size * 576 B token data (448 B e4m3 NoPE + 128 B bf16 RoPE) | block_size * 8 B scale trailer
//    (7 x UE8M0 per 64 NoPE elements + 1 ignored pad byte)], block stride `*_block_stride_bytes` >= block_size * 584.
// Indices are global slots `phys_block * block_size + pos`.
struct opus_mla_v4_prefill_vllm_kargs
{
    const void* __restrict__ q_ptr;              // [N, H, 512] bf16 (NoPE || RoPE)
    const void* __restrict__ unified_kv_ptr;     // prefix (compressed) cache, 584 B/token fp8_ds_mla
    const void* __restrict__ kv_ptr;             // extend (SWA) cache, 584 B/token fp8_ds_mla
    const void* __restrict__ attn_sink_ptr;      // [H] fp32, may be nullptr
    void* __restrict__ out_ptr;                  // [N, H, 512] bf16
    const int* __restrict__ kv_indptr_prefix;    // [N + 1]
    const int* __restrict__ kv_indices_prefix;   // [nnz_prefix] global slots
    const int* __restrict__ kv_indptr_extend;    // [N + 1]
    const int* __restrict__ kv_indices_extend;   // [nnz_extend] global slots
    int N;
    int H;
    int stride_q_n;                // bf16 elements
    int stride_q_h;                // bf16 elements (>= 512)
    int stride_o_n;                // bf16 elements
    int stride_o_h;                // bf16 elements (>= 512)
    int prefix_block_size;         // power of 2
    int prefix_block_shift;        // log2(prefix_block_size)
    int prefix_block_stride_bytes; // stride(0) of the prefix cache
    int extend_block_size;         // power of 2
    int extend_block_shift;        // log2(extend_block_size)
    int extend_block_stride_bytes; // stride(0) of the extend cache
    float softmax_scale;
};

static_assert(sizeof(opus_mla_v4_prefill_kargs) == 112);
static_assert(offsetof(opus_mla_v4_prefill_kargs, q_ptr) == 0);
static_assert(offsetof(opus_mla_v4_prefill_kargs, unified_kv_ptr) == 8);
static_assert(offsetof(opus_mla_v4_prefill_kargs, kv_ptr) == 16);
static_assert(offsetof(opus_mla_v4_prefill_kargs, attn_sink_ptr) == 24);
static_assert(offsetof(opus_mla_v4_prefill_kargs, out_ptr) == 32);
static_assert(offsetof(opus_mla_v4_prefill_kargs, kv_indptr_prefix) == 40);
static_assert(offsetof(opus_mla_v4_prefill_kargs, kv_indices_prefix) == 48);
static_assert(offsetof(opus_mla_v4_prefill_kargs, kv_indptr_extend) == 56);
static_assert(offsetof(opus_mla_v4_prefill_kargs, kv_indices_extend) == 64);
static_assert(offsetof(opus_mla_v4_prefill_kargs, N) == 72);
static_assert(offsetof(opus_mla_v4_prefill_kargs, H) == 76);
static_assert(offsetof(opus_mla_v4_prefill_kargs, D) == 80);
static_assert(offsetof(opus_mla_v4_prefill_kargs, total_pages) == 84);
static_assert(offsetof(opus_mla_v4_prefill_kargs, total_tokens) == 88);
static_assert(offsetof(opus_mla_v4_prefill_kargs, stride_qo_n) == 92);
static_assert(offsetof(opus_mla_v4_prefill_kargs, stride_qo_h) == 96);
static_assert(offsetof(opus_mla_v4_prefill_kargs, stride_kv_page) == 100);
static_assert(offsetof(opus_mla_v4_prefill_kargs, softmax_scale) == 104);

static_assert(sizeof(opus_mla_v4_prefill_fp8_kargs) == 152);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, q_nope_ptr) == 0);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, q_rope_ptr) == 8);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, unified_kv_nope_ptr) == 16);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, unified_kv_rope_ptr) == 24);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, kv_nope_ptr) == 32);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, kv_rope_ptr) == 40);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, attn_sink_ptr) == 48);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, out_ptr) == 56);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, kv_indptr_prefix) == 64);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, kv_indices_prefix) == 72);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, kv_indptr_extend) == 80);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, kv_indices_extend) == 88);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, N) == 96);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, H) == 100);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, total_pages) == 104);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, total_tokens) == 108);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, stride_q_nope_n) == 112);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, stride_q_nope_h) == 116);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, stride_q_rope_n) == 120);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, stride_q_rope_h) == 124);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, stride_o_n) == 128);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, stride_o_h) == 132);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, stride_kv_nope_page) == 136);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, stride_kv_rope_page) == 140);
static_assert(offsetof(opus_mla_v4_prefill_fp8_kargs, softmax_scale) == 144);

static_assert(sizeof(opus_mla_v41_prefill_kargs) == 160);
static_assert(offsetof(opus_mla_v41_prefill_kargs, kv_indices_extend) == 88);
static_assert(offsetof(opus_mla_v41_prefill_kargs, N) == 96);
static_assert(offsetof(opus_mla_v41_prefill_kargs, stride_unified_kv_page) == 136);
static_assert(offsetof(opus_mla_v41_prefill_kargs, stride_kv_page) == 144);
static_assert(offsetof(opus_mla_v41_prefill_kargs, softmax_scale) == 152);

static_assert(sizeof(opus_mla_prefill_split_args) == 32);
static_assert(offsetof(opus_mla_prefill_split_args, partial_o) == 0);
static_assert(offsetof(opus_mla_prefill_split_args, partial_max) == 8);
static_assert(offsetof(opus_mla_prefill_split_args, partial_sum) == 16);
static_assert(offsetof(opus_mla_prefill_split_args, num_splits) == 24);
static_assert(sizeof(opus_mla_prefill_split_kargs<opus_mla_v4_prefill_kargs>) == 144);
static_assert(offsetof(opus_mla_prefill_split_kargs<opus_mla_v4_prefill_kargs>, split) == 112);
static_assert(sizeof(opus_mla_prefill_split_kargs<opus_mla_v4_prefill_fp8_kargs>) == 184);
static_assert(offsetof(opus_mla_prefill_split_kargs<opus_mla_v4_prefill_fp8_kargs>, split) == 152);
static_assert(sizeof(opus_mla_prefill_split_kargs<opus_mla_v41_prefill_kargs>) == 192);

static_assert(sizeof(opus_mla_v4_prefill_vllm_kargs) == 128);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, q_ptr) == 0);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, unified_kv_ptr) == 8);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, kv_ptr) == 16);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, attn_sink_ptr) == 24);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, out_ptr) == 32);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, kv_indptr_prefix) == 40);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, kv_indices_prefix) == 48);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, kv_indptr_extend) == 56);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, kv_indices_extend) == 64);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, N) == 72);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, H) == 76);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, stride_q_n) == 80);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, stride_q_h) == 84);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, stride_o_n) == 88);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, stride_o_h) == 92);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, prefix_block_size) == 96);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, prefix_block_shift) == 100);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, prefix_block_stride_bytes) == 104);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, extend_block_size) == 108);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, extend_block_shift) == 112);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, extend_block_stride_bytes) == 116);
static_assert(offsetof(opus_mla_v4_prefill_vllm_kargs, softmax_scale) == 120);
static_assert(sizeof(opus_mla_prefill_split_kargs<opus_mla_v4_prefill_vllm_kargs>) == 160);
static_assert(offsetof(opus_mla_prefill_split_kargs<opus_mla_v4_prefill_vllm_kargs>, split) == 128);

// Optional fused inverse-RoPE + per-32 UE8M0 MXFP8 output of the vLLM direct-paged kernels (unsplit only).
// Replaces the bf16 [N, H, 512] store: out_data is [N, H * 512] e4m3 and out_scale [N, H * 16] UE8M0 bytes, each
// row `stride_*_n` bytes apart. A null pos_ptr / cs_ptr quantizes without rotating; otherwise the trailing 64
// columns of every head get the inverse GPT-J rotation by cs_ptr[pos[token]] = [cos(32) | sin(32)].
struct opus_mla_prefill_mxfp8_args
{
    void* __restrict__ out_data_ptr;
    void* __restrict__ out_scale_ptr;
    const void* __restrict__ pos_ptr;  // [N] int64 or int32, may be nullptr
    const float* __restrict__ cs_ptr;  // [P, 64] fp32, may be nullptr
    int stride_data_n;                 // bytes
    int stride_scale_n;                // bytes
    int stride_cs_pos;                 // fp32 elements
    int pos_is_i64;                    // 1: int64 positions, 0: int32
};

template <class Kargs>
struct opus_mla_prefill_mxfp8_kargs
{
    Kargs base;
    opus_mla_prefill_mxfp8_args mxfp8;
};

template <class Kargs>
__host__ __device__ inline const Kargs&
opus_mla_prefill_base(const opus_mla_prefill_mxfp8_kargs<Kargs>& kargs)
{ return kargs.base; }

static_assert(sizeof(opus_mla_prefill_mxfp8_args) == 48);
static_assert(sizeof(opus_mla_prefill_mxfp8_kargs<opus_mla_v4_prefill_vllm_kargs>) == 176);
static_assert(offsetof(opus_mla_prefill_mxfp8_kargs<opus_mla_v4_prefill_vllm_kargs>, mxfp8) == 128);
