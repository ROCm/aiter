// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once
#include "attention_64rows.cuh"

namespace {

template <int Heads>
using WideQuery = FusedNormRopeAttnRopeCastConfig<true, 0, Heads, Heads, true, false, true>;

template <int Heads>
inline constexpr int wide_index_offset = WideQuery<Heads>::smem_bytes() + 2 * 68 * sizeof(int);

template <int Heads>
inline constexpr int wide_smem_bytes = wide_index_offset<Heads> + (512 + 128) * sizeof(int);

template <int Heads>
struct CachedWide : WideQuery<Heads>
{
    static constexpr bool CACHE_INDICES = true;
};

// Each CTA owns both compact index lists for the duration of the tile loop.
__device__ __forceinline__ bool cache_valid_rows(int* dst, const int* src, int count, int rows)
{
    bool valid = true;
    if((reinterpret_cast<uintptr_t>(src) & 15) == 0 && count % 4 == 0)
    {
        using Ids = opus::vector_t<int, 4>;
        for(int i = threadIdx.x; i < count / 4; i += 256)
        {
            const Ids ids                  = reinterpret_cast<const Ids*>(src)[i];
            reinterpret_cast<Ids*>(dst)[i] = ids;
            opus::static_for<4>([&](auto j) { valid &= uint32_t(ids[j.value]) < uint32_t(rows); });
        }
    }
    else
    {
        for(int i = threadIdx.x; i < count; i += 256)
        {
            const int id = src[i];
            dst[i]       = id;
            valid &= uint32_t(id) < uint32_t(rows);
        }
    }
    return valid;
}

template <int Heads>
struct FullWindow : CachedWide<Heads>
{
    static constexpr bool FULL_WINDOW = true;
};
struct SingleTileH64 : CachedWide<64>
{
    static constexpr bool COMBINE_ROWS = true;
};

// Host dispatch has checked supports_raw_wide_decode for both call sites.
template <int Heads>
__device__ __forceinline__ void apply_wide_query_contract(FusedNormRopeAttnRopeCastParams& args)
{
    static_assert(Heads == 32 || Heads == 64);
    fused_norm_rope_attn_rope_cast_fwd::specialize_heads<Heads>(args);
    args.stride_kv_prefix = args.stride_kv_extend = 512;
    args.stride_kv_scale_prefix = args.stride_kv_scale_extend = 16;
    args.q_norm                = false;
    args.q_is_rotated          = false;
    args.out_ptr               = nullptr;
    args.lse_ptr               = nullptr;
    args.max_ptr               = nullptr;
    args.debug_ptr             = nullptr;
}

template <int Heads>
__device__ __forceinline__ void
run_cached_work_item(FusedNormRopeAttnRopeCastParams args, char* smem, int token)
{
    namespace fwd = fused_norm_rope_attn_rope_cast_fwd;
    apply_wide_query_contract<Heads>(args);
    using Wide = WideQuery<Heads>;
    // Group the independent CSR loads so each replay can read both ranges before clamping.
    fwd::CsrRange p, e;
    const int* prefix = args.kv_indptr_prefix;
    const int* extend = args.kv_indptr_extend;
    if(prefix && extend)
    {
        const int p0 = prefix[token], p1 = prefix[token + 1];
        const int e0 = extend[token], e1 = extend[token + 1];
        p.begin = min(args.prefix_capacity, max(0, p0));
        p.end   = max(p.begin, min(args.prefix_capacity, p1));
        e.begin = min(args.extend_capacity, max(0, e0));
        e.end   = max(e.begin, min(args.extend_capacity, e1));
    }
    else
    {
        p = fwd::csr_range<Wide, false>(args, false, token);
        e = fwd::csr_range<Wide, false>(args, true, token);
    }
    // Capacities describe the whole graph. Each replay can change the two live CSR ranges.
    if(p.end - p.begin <= 512 && e.end - e.begin <= 128)
    {
        __shared__ int invalid_wave[4];
        int* cache = reinterpret_cast<int*>(smem + wide_index_offset<Heads>);
        bool valid = cache_valid_rows(
            cache, args.kv_indices_prefix + p.begin, p.end - p.begin, args.prefix_rows);
        valid &= cache_valid_rows(
            cache + 512, args.kv_indices_extend + e.begin, e.end - e.begin, args.extend_rows);
        const bool bad = __builtin_amdgcn_ballot_w64(!valid) != 0;
        if(threadIdx.x % 64 == 0)
            invalid_wave[threadIdx.x / 64] = bad;
        // All four waves consume the shared validity flags and cached indices.
        mla_block_sync_lds();
        if(!(invalid_wave[0] | invalid_wave[1] | invalid_wave[2] | invalid_wave[3]))
        {
            if(e.end - e.begin == 128)
                fused_norm_rope_attn_rope_cast_fwd_impl<FullWindow<Heads>, false, true>(
                    args, smem, token);
            // The combined-row specialization was tuned for the 144-query grid.
            else if(Heads == 64 && fused_norm_rope_attn_rope_cast_policy::use_single_tile_h64(args.N) &&
                    (p.end - p.begin) + (e.end - e.begin) <= 64)
                fused_norm_rope_attn_rope_cast_fwd_impl<SingleTileH64, false, true>(
                    args, smem, token);
            else
                fused_norm_rope_attn_rope_cast_fwd_impl<CachedWide<Heads>, false, true>(
                    args, smem, token);
        }
        else
            fused_norm_rope_attn_rope_cast_fwd_impl<Wide, true>(args, smem, token);
    }
    else if(indices_valid<Wide>(args, token))
        fused_norm_rope_attn_rope_cast_fwd_impl<Wide, false, true>(args, smem, token);
    else
        fused_norm_rope_attn_rope_cast_fwd_impl<Wide, true>(args, smem, token);
}

template <int Heads>
__global__ __launch_bounds__(256, 1) void
fused_wide_query_forward(FusedNormRopeAttnRopeCastParams args)
{
#if defined(__gfx950__)
    __shared__ __align__(16) char smem[wide_smem_bytes<Heads>];
    run_cached_work_item<Heads>(args, smem, blockIdx.x);
#endif
}

} // namespace
