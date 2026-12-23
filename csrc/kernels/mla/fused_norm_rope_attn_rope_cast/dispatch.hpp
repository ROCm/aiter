// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <opus/opus.hpp>

// KV storage layouts, independent of query/head performance policy and tile size.
namespace fused_kv_layout {
constexpr int strided_fp8_rows     = -3;
constexpr int contiguous_bf16_rows = -2;
} // namespace fused_kv_layout

// FP8 uses independent data/scale row views with int32 row indices.
// Contiguous BF16 values are loaded directly by the cache-source helpers.
struct Fp8CacheLayout
{
    const uint8_t* scales   = nullptr;
    int64_t data_row_stride = 0, scale_row_stride = 0;
    int layout = fused_kv_layout::strided_fp8_rows, num_rows = 0;

    __device__ __forceinline__ bool valid(int64_t r) const { return r >= 0 && r < num_rows; }
    template <int KvLayout>
    __device__ __forceinline__ const uint8_t* data(const void* base, int64_t r) const
    {
        static_assert(KvLayout == fused_kv_layout::strided_fp8_rows);
        return static_cast<const uint8_t*>(base) + r * data_row_stride;
    }
    __device__ __forceinline__ const uint8_t* scale(int64_t r) const
    {
        return scales + r * scale_row_stride;
    }
};

using B = opus::dtypes::bf16;
struct FusedNormRopeAttnRopeCastArgs
{
    const B* q;
    const uint8_t* pool;
    const int* prefix;
    const int* prefix_indptr;
    const B* extend_kv;
    const int *extend, *extend_indptr;
    const void* positions;
    const B *cos, *sin;
    const float* sink;
    uint8_t *out, *scales;
    float *lse, *max_logits, *debug_out;
    int tokens, heads, extend_rows, prefix_capacity, extend_capacity, positions64;
    float softmax_scale;
    bool q_norm;
    float norm_eps;
    Fp8CacheLayout cache;
    Fp8CacheLayout extend_cache;
    int num_splits;
    float* partial;
    uint32_t* split_flags; // see FusedNormRopeAttnRopeCastParams::split_flags
    __device__ __forceinline__ const int* prefix_at(int begin) const { return prefix + begin; }
};
enum class H64Path { unsupported, direct, short_tail, worklist, staged, ordered };
struct H64PlanRoute
{
    int last, parts, base;
    H64Path path;
};
inline constexpr int64_t max_narrow_fp8_rows = UINT32_MAX / 512;
inline constexpr int wide_decode_min_rows(int64_t pv, int64_t ps, int64_t ev, int64_t es)
{
    return pv == 512 && ps == 16 && ev == 512 && es == 16 ? max_narrow_fp8_rows + 1 : 0;
}
inline constexpr bool wide_decode_geometry(int64_t tokens,
                                           int64_t prefix, int64_t extend, int64_t rows,
                                           int64_t pv, int64_t ps, int64_t ev, int64_t es)
{
    const int min_rows = wide_decode_min_rows(pv, ps, ev, es);
    return min_rows && rows >= min_rows && tokens > 0 && tokens <= INT32_MAX &&
           prefix == tokens * 512 && extend == tokens * 128;
}
inline constexpr bool supports_raw_wide_decode(const FusedNormRopeAttnRopeCastArgs& a, bool apply_q_rope)
{
    return apply_q_rope &&
           !a.q_norm && a.sink && !a.lse && !a.max_logits && !a.debug_out && a.prefix && a.extend &&
           a.extend_indptr &&
           wide_decode_geometry(a.tokens, a.prefix_capacity, a.extend_capacity, a.cache.num_rows,
                                a.cache.data_row_stride, a.cache.scale_row_stride,
                                a.extend_cache.data_row_stride, a.extend_cache.scale_row_stride);
}

inline constexpr int h64_staged_workers = 512;
inline constexpr int h64_worklist_tail_capacity = 128;
// Inclusive upper bound of each captured-T interval. The plan is chosen at
// capture; only the CSR and its derived work records change during replay.
// The worklist and staged routes share a two-stage forward. The staged route
// uses a grouped-wave reducer and requires a plan for compact tail splitting.
inline constexpr H64PlanRoute h64_plan_routes[] = {
    {256, 1,   0, H64Path::direct},     // 144..256
    {264, 4, 256, H64Path::short_tail}, // 257..264
    {512, 1,   0, H64Path::direct},     // 265..512
    {520, 8, 512, H64Path::short_tail}, // 513..520
    {560, 4, 512, H64Path::worklist},   // 521..560
    {600, 2, 512, H64Path::worklist},   // 561..600
    {640, 2, 512, H64Path::staged},     // 601..640
    {768, 1,   0, H64Path::ordered},    // 641..768
};
// The worklist places one unsplit record per prefix query before any tail records.
static_assert([] {
    int first = 144;
    for(auto route : h64_plan_routes)
    {
        if(route.path == H64Path::worklist || route.path == H64Path::staged)
        {
            const int tail = route.last - route.base;
            if(route.base != h64_staged_workers || first <= route.base || tail <= 0 ||
               (route.parts != 2 && route.parts != 4) || tail > h64_worklist_tail_capacity ||
               tail > h64_staged_workers / route.parts)
                return false;
        }
        first = route.last + 1;
    }
    return true;
}(), "H64 staged forward requires one unsplit query per worker and at most one tail job per worker");
inline constexpr H64PlanRoute fixed_route(int t)
{
    if(t >= 144)
        for(auto route : h64_plan_routes)
            if(t <= route.last)
                return route;
    return {0, 0, 0, H64Path::unsupported};
}
inline constexpr int fixed_parts(int t) { return fixed_route(t).parts; }
inline constexpr bool staged_tail(int t) { return fixed_route(t).path == H64Path::staged; }
inline constexpr bool has_identity_plan(int t) { return fixed_route(t).path == H64Path::direct; }
inline constexpr int planned_tail_base(int t, int splits)
{
    const auto route = fixed_route(t);
    return route.parts == splits ? route.base : 0;
}
inline constexpr int h64_compact_tail_base(int t, int splits)
{
    return staged_tail(t) ? 0 : planned_tail_base(t, splits);
}
// Worklist metadata precedes the aligned int4 CSR ranges.
__host__ __device__ inline constexpr int worklist_range_offset(int tokens, int tail, int parts)
{
    return (1 + tokens + tail * parts + 3) & ~3;
}
inline int fixed_words(int t)
{
    if(t <= 264)
        return t - 256;
    if(fixed_route(t).path == H64Path::ordered)
        return 5 * t + 5;
    const int parts = fixed_parts(t), base = planned_tail_base(t, parts);
    return worklist_range_offset(t, t - base, parts) + 4 * t;
}
// An explicitly compact H32 workspace describes only the queries beyond the
// last complete 256-CTA wave on MI355X. Full-size scratch retains ordinary split-KV.
inline constexpr int h32_compact_tail_base(int tokens, int splits)
{
    return splits == 4 && tokens % 256 != 0 ? tokens - tokens % 256 : 0;
}
hipError_t launch_workers32(const FusedNormRopeAttnRopeCastArgs&, const int*, hipStream_t);
struct FusedNormRopeAttnRopeCastParams;
hipError_t launch_h32_wide(const FusedNormRopeAttnRopeCastParams&, hipStream_t);
hipError_t launch_h32_compact_tail(const FusedNormRopeAttnRopeCastParams&, int bulk, hipStream_t);
hipError_t reduce_h32_compact_tail(const FusedNormRopeAttnRopeCastParams&, hipStream_t);
hipError_t launch_workers64(const FusedNormRopeAttnRopeCastParams&, hipStream_t);
hipError_t prepare_fixed_plan(const int*, const int*, int*, int, hipStream_t);
hipError_t launch_h64_split_tail(const FusedNormRopeAttnRopeCastArgs& args, hipStream_t stream);
hipError_t reduce_h64_planned_tail(const FusedNormRopeAttnRopeCastArgs&, const int*, hipStream_t);
hipError_t reduce_h64_split_tail(const FusedNormRopeAttnRopeCastArgs& args, hipStream_t stream);
hipError_t launch_h64_separate_kv32(const FusedNormRopeAttnRopeCastArgs& args, hipStream_t stream);

hipError_t
launch_fused_norm_rope_attn_rope_cast(const FusedNormRopeAttnRopeCastArgs*, int, hipStream_t);

// Parameters for the 64-row and split-KV kernels. Keep this shared interface
// free of device pipeline definitions so the ctypes entry stays lightweight.
struct FusedNormRopeAttnRopeCastParams
{
    const void* __restrict__ unified_kv_ptr;       // [prefix_rows, D], prefix source
    const void* __restrict__ unified_kv_scale_ptr; // [prefix_rows, D / 32]
    const void* __restrict__ kv_ptr;               // [extend_rows, D], extend source
    const void* __restrict__ kv_scale_ptr;         // [extend_rows, D / 32]
    const void* __restrict__ attn_sink_ptr;        // [H] fp32, may be nullptr
    void* __restrict__ out_ptr;                    // [N, H, D] bf16
    void* __restrict__ lse_ptr;                    // [N, H] fp32, may be nullptr
    const int* __restrict__ kv_indptr_prefix;      // [N + 1]
    const int* __restrict__ kv_indices_prefix;     // [nnz_prefix]
    const int* __restrict__ kv_indptr_extend;      // [N + 1]
    const int* __restrict__ kv_indices_extend;     // [nnz_extend]
    int N;
    int H;
    int prefix_rows;
    int extend_rows;
    int stride_o_n;
    int stride_o_h;
    int stride_lse_n;
    int stride_kv_prefix;       // prefix data row stride in bytes
    int stride_kv_scale_prefix; // prefix scale row stride in bytes
    float softmax_scale;

    float* max_ptr;
    unsigned char* output_q_ptr;
    unsigned char* output_s_ptr;
    const void* cos_ptr;
    const void* sin_ptr;
    const void* positions_ptr;
    const void* raw_q_ptr;
    float* debug_ptr;
    int positions64;
    int q_is_rotated;
    int prefix_capacity;
    bool q_norm;
    float norm_eps;
    int extend_capacity;
    int stride_kv_extend;       // independent extend data row stride in bytes
    int stride_kv_scale_extend; // independent extend scale row stride in bytes
    float* partial_ptr;
    int num_splits;
    // Optional zeroed flags, 32 words per token, for an H64 two-way split that
    // reduces in-kernel; the kernel leaves them zero. Not shared by launches
    // that may run concurrently. nullptr keeps the separate reduction.
    uint32_t* split_flags;
};

static_assert(sizeof(FusedNormRopeAttnRopeCastParams) == 248);
static_assert(offsetof(FusedNormRopeAttnRopeCastParams, lse_ptr) == 48);
static_assert(offsetof(FusedNormRopeAttnRopeCastParams, kv_indices_extend) == 80);
static_assert(offsetof(FusedNormRopeAttnRopeCastParams, N) == 88);
static_assert(offsetof(FusedNormRopeAttnRopeCastParams, stride_kv_prefix) == 116);
static_assert(offsetof(FusedNormRopeAttnRopeCastParams, softmax_scale) == 124);

hipError_t run_fused_norm_rope_attn_rope_cast_fwd(const FusedNormRopeAttnRopeCastParams& args,
                                                  hipStream_t stream);

bool use_fused_split_reduce(const FusedNormRopeAttnRopeCastParams& args);
hipError_t launch_fused_split_reduce(const FusedNormRopeAttnRopeCastParams& args,
                                     hipStream_t stream);

hipError_t
run_fused_norm_rope_attn_rope_cast_fwd_small_heads(const FusedNormRopeAttnRopeCastParams& args,
                                                   hipStream_t stream);

hipError_t launch_small_head_output_reduce(const FusedNormRopeAttnRopeCastParams& args,
                                           hipStream_t stream);

// These launchers preserve the partial-buffer layout selected by attention.
hipError_t launch_small_head_full_reduce(const FusedNormRopeAttnRopeCastParams& args,
                                         hipStream_t stream);
hipError_t launch_h16_tiled_split_reduce(const FusedNormRopeAttnRopeCastParams& args,
                                         hipStream_t stream);
hipError_t launch_decode_reduce(const FusedNormRopeAttnRopeCastParams& args, hipStream_t stream);
hipError_t launch_h64_head_tile32_reduce(const FusedNormRopeAttnRopeCastParams& args,
                                         hipStream_t stream);

// Performance heuristics calibrated on MI355X/gfx950. These functions deliberately
// depend on workload shape; they are not correctness or cache-layout requirements.
// Capacity estimates allocated indices/query without reading device CSR contents.
namespace fused_norm_rope_attn_rope_cast_policy {
// Measured for the 144-query grid only; other grids keep the general tile loop.
__host__ __device__ inline constexpr bool use_single_tile_h64(int tokens) { return tokens == 144; }
inline constexpr bool h32_whole_tile_size(int tokens) { return tokens >= 65 && tokens <= 128; }

constexpr bool has_capacity(int tokens, int64_t capacity, int rows_per_query)
{
    return capacity >= int64_t(tokens) * rows_per_query;
}

constexpr bool prefer_h64_64row(int tokens, int64_t capacity, bool two_sources)
{
    return (tokens <= 256 && has_capacity(tokens, capacity, 512)) ||
           (tokens <= 1024 && has_capacity(tokens, capacity, 1536)) ||
           (two_sources &&
            ((tokens >= 128 && tokens <= 768 && has_capacity(tokens, capacity, 512)) ||
             (tokens <= 768 && has_capacity(tokens, capacity, 768)) ||
             (tokens <= 1024 && has_capacity(tokens, capacity, 896)) ||
             (tokens > 1024 && has_capacity(tokens, capacity, 1024))));
}

constexpr bool prefer_h128_64row(int tokens, int64_t capacity)
{
    return (tokens <= 320 && has_capacity(tokens, capacity, 1024)) ||
           (tokens > 64 && tokens <= 1024 && has_capacity(tokens, capacity, 512));
}

// A short list amortizes less of the second source's pipeline startup.
constexpr bool prefer_h32_continuous_sources(int tokens, int64_t capacity)
{
    return capacity <= int64_t(tokens) * 1024;
}

constexpr bool prefer_h32_split_head_tile16(int tokens, int splits)
{
    return splits > 1 && int64_t(tokens) * splits * 2 <= 256;
}

constexpr bool prefer_32head_tile(int tokens, int heads, int64_t capacity)
{
    const int64_t blocks = int64_t(tokens) * (heads / 64);
    return blocks >= 96 && blocks <= 128 && !has_capacity(tokens, capacity, 768);
}

constexpr bool prefer_h128_shared_kv(const FusedNormRopeAttnRopeCastArgs& a, bool apply_q_rope)
{
    if(a.heads != 128 || !apply_q_rope)
        return false;
    const int tokens = a.tokens;
    // With Q normalization, one workgroup per query wins on these two full-CU
    // grids with 512 compressed and 128 window slots per query.
    if(a.q_norm)
        return (tokens == 256 || tokens == 512) && a.prefix_capacity == tokens * 512 &&
               a.extend_capacity == tokens * 128;

    // Wide, output-only decode amortizes the shared loads even in the first
    // half of the third 256-query band. Keep the 64-head tile on smaller pools.
    if(tokens > 512 && tokens <= 640 && supports_raw_wide_decode(a, apply_q_rope))
        return true;

    const int64_t capacity = int64_t(a.prefix_capacity) + a.extend_capacity;
    // The latter half of each 256-token band amortizes the 8-wave CTA tail.
    // Larger grids amortize the shared-KV pipeline for raw BF16 Q.
    const bool token_band =
        (tokens > 128 && tokens <= 1024 && (tokens - 1) % 256 >= 128) || tokens > 1024;
    return token_band && has_capacity(tokens, capacity, tokens <= 1024 ? 512 : 1024);
}

// The in-kernel pair reduction of a two-way H64 split replaces the separate
// reduction launch (4 * tokens CTAs); below this grid that launch is cheaper.
constexpr bool prefer_h64_pair_split(int tokens) { return tokens > 48; }

// Semantic layout and address-range guards remain in the caller.
constexpr bool prefer_bounded_prefill(int tokens, int heads)
{
    return heads == 64 ? tokens >= 128 : tokens > 64 && tokens <= 1024;
}
constexpr bool prefer_h128_late_bf16_load(int tokens) { return tokens >= 2048; }

} // namespace fused_norm_rope_attn_rope_cast_policy
