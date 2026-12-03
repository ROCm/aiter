// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// H64 instantiation and dispatch. H128 is compiled separately to shorten cold builds.
#include "attention_64rows.cuh"

extern template hipError_t
run_fused_norm_rope_attn_rope_cast_heads<128>(const FusedNormRopeAttnRopeCastParams& args,
                                              hipStream_t stream);

namespace {

using WideH64 = FusedNormRopeAttnRopeCastConfig<true, 0, 64, 64, true, false, true>;

struct CachedWideH64 : WideH64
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

__global__ __launch_bounds__(256,
                             1) void h64_cached_indices_fwd(FusedNormRopeAttnRopeCastParams args)
{
#if defined(__gfx950__)
    namespace fwd = fused_norm_rope_attn_rope_cast_fwd;
    fwd::specialize_heads<64>(args);
    args.q_norm                = false;
    args.q_is_rotated          = false;
    args.out_ptr               = nullptr;
    args.lse_ptr               = nullptr;
    args.max_ptr               = nullptr;
    args.debug_ptr             = nullptr;
    constexpr int index_offset = WideH64::smem_bytes() + 2 * 68 * sizeof(int);
    __shared__ __align__(16) char smem[index_offset + (512 + 128) * sizeof(int)];
    const int token = blockIdx.x;
    const auto p    = fwd::csr_range<WideH64, false>(args, false, token);
    const auto e    = fwd::csr_range<WideH64, false>(args, true, token);
    // Capacities describe the whole graph. Each replay can change the two live CSR ranges.
    if(p.end - p.begin <= 512 && e.end - e.begin <= 128)
    {
        __shared__ int invalid_wave[4];
        int* cache = reinterpret_cast<int*>(smem + index_offset);
        bool valid = cache_valid_rows(
            cache, args.kv_indices_prefix + p.begin, p.end - p.begin, args.prefix_rows);
        valid &= cache_valid_rows(
            cache + 512, args.kv_indices_extend + e.begin, e.end - e.begin, args.extend_rows);
        const bool bad = __builtin_amdgcn_ballot_w64(!valid) != 0;
        if(threadIdx.x % 64 == 0)
            invalid_wave[threadIdx.x / 64] = bad;
        __builtin_amdgcn_s_barrier();
        if(!(invalid_wave[0] | invalid_wave[1] | invalid_wave[2] | invalid_wave[3]))
            fused_norm_rope_attn_rope_cast_fwd_impl<CachedWideH64, false, true>(args, smem);
        else
            fused_norm_rope_attn_rope_cast_fwd_impl<WideH64, true>(args, smem);
    }
    else if(indices_valid<WideH64>(args))
        fused_norm_rope_attn_rope_cast_fwd_impl<WideH64, false, true>(args, smem);
    else
        fused_norm_rope_attn_rope_cast_fwd_impl<WideH64, true>(args, smem);
#endif
}

struct FullWindowH64 : CachedWideH64
{
    static constexpr bool FULL_WINDOW = true;
};
struct SingleTileH64 : CachedWideH64
{
    static constexpr bool COMBINE_ROWS = true;
};

template <bool FixedQuery = false>
__device__ __forceinline__ void
run_cached_work_item(FusedNormRopeAttnRopeCastParams args, char* smem, int token)
{
    namespace fwd = fused_norm_rope_attn_rope_cast_fwd;
    fwd::specialize_heads<64>(args);
    if constexpr(FixedQuery)
    {
        args.stride_kv_prefix = args.stride_kv_extend = 512;
        args.stride_kv_scale_prefix = args.stride_kv_scale_extend = 16;
    }
    args.q_norm                = false;
    args.q_is_rotated          = false;
    args.out_ptr               = nullptr;
    args.lse_ptr               = nullptr;
    args.max_ptr               = nullptr;
    args.debug_ptr             = nullptr;
    constexpr int index_offset = WideH64::smem_bytes() + 2 * 68 * sizeof(int);
    const auto p               = fwd::csr_range<WideH64, false>(args, false, token);
    const auto e               = fwd::csr_range<WideH64, false>(args, true, token);
    // Capacities describe the whole graph. Each replay can change the two live CSR ranges.
    if(p.end - p.begin <= 512 && e.end - e.begin <= 128)
    {
        __shared__ int invalid_wave[4];
        int* cache = reinterpret_cast<int*>(smem + index_offset);
        bool valid = cache_valid_rows(
            cache, args.kv_indices_prefix + p.begin, p.end - p.begin, args.prefix_rows);
        valid &= cache_valid_rows(
            cache + 512, args.kv_indices_extend + e.begin, e.end - e.begin, args.extend_rows);
        const bool bad = __builtin_amdgcn_ballot_w64(!valid) != 0;
        if(threadIdx.x % 64 == 0)
            invalid_wave[threadIdx.x / 64] = bad;
        __builtin_amdgcn_s_barrier();
        if(!(invalid_wave[0] | invalid_wave[1] | invalid_wave[2] | invalid_wave[3]))
        {
            if(FixedQuery && e.end - e.begin == 128)
                fused_norm_rope_attn_rope_cast_fwd_impl<FullWindowH64, false, true>(
                    args, smem, token);
            else if(FixedQuery && (p.end - p.begin) + (e.end - e.begin) <= 64)
                fused_norm_rope_attn_rope_cast_fwd_impl<SingleTileH64, false, true>(
                    args, smem, token);
            else
                fused_norm_rope_attn_rope_cast_fwd_impl<CachedWideH64, false, true>(
                    args, smem, token);
        }
        else
            fused_norm_rope_attn_rope_cast_fwd_impl<WideH64, true>(args, smem, token);
    }
    else if(indices_valid<WideH64>(args, token))
        fused_norm_rope_attn_rope_cast_fwd_impl<WideH64, false, true>(args, smem, token);
    else
        fused_norm_rope_attn_rope_cast_fwd_impl<WideH64, true>(args, smem, token);
}
template <bool FixedQuery = false>
__global__ __launch_bounds__(256,
                             1) void persistent_kv64_forward(FusedNormRopeAttnRopeCastParams args,
                                                             const int* plan)
{
#if defined(__gfx950__)
    constexpr int index_offset = WideH64::smem_bytes() + 2 * 68 * sizeof(int);
    __shared__ __align__(16) char smem[index_offset + (512 + 128) * sizeof(int)];
    if constexpr(FixedQuery)
    {
        run_cached_work_item<true>(args, smem, blockIdx.x);
        return;
    }
    const auto* jobs = reinterpret_cast<const int2*>(plan + 2);
    int2 task        = jobs[blockIdx.x];
    if(task.x < 0)
        return;
    while(task.y >= 0)
    {
        run_cached_work_item(args, smem, task.x);
        __syncthreads();
        task = jobs[task.y];
    }
    run_cached_work_item(args, smem, task.x);

#endif
}
template <int Splits>
hipError_t launch_h64_split_head_tile32(const FusedNormRopeAttnRopeCastParams& args,
                                        hipStream_t stream)
{
    fused_norm_rope_attn_rope_cast_decode_kernel<64, true, Splits, 32>
        <<<dim3(args.N, 2, Splits), 256, 0, stream>>>(args);
    const auto status = hipGetLastError();
    if(status != hipSuccess)
        return status;
    return launch_h64_head_tile32_reduce(args, stream);
}

} // namespace

hipError_t run_fused_norm_rope_attn_rope_cast_fwd(const FusedNormRopeAttnRopeCastParams& args,
                                                  hipStream_t stream)
{
    if(args.H == 16 || args.H == 32)
        return run_fused_norm_rope_attn_rope_cast_fwd_small_heads(args, stream);
    if(args.H == 64)
    {
        if(args.N >= 144 && args.N <= 256 && args.num_splits == 1 && !args.q_norm &&
           !args.q_is_rotated && !args.out_ptr && !args.lse_ptr && !args.max_ptr &&
           !args.debug_ptr && args.kv_indptr_prefix && args.kv_indptr_extend &&
           args.prefix_capacity == args.N * 512 && args.extend_capacity == args.N * 128 &&
           args.stride_kv_prefix == 512 && args.stride_kv_extend == 512 &&
           args.stride_kv_scale_prefix == 16 && args.stride_kv_scale_extend == 16 &&
           !fused_norm_rope_attn_rope_cast_fwd::kv_offsets_fit_u32(args))
        {
            h64_cached_indices_fwd<<<args.N, 256, 0, stream>>>(args);
            return hipGetLastError();
        }
        const int64_t capacity = int64_t(args.prefix_capacity) + args.extend_capacity;
        const int64_t blocks   = int64_t(args.N) * 2 * args.num_splits;
        // Short lists benefit from smaller accumulator tiles while the split grid
        // fits one CTA per CU. Keep the existing path for larger grids/lists.
        if(!args.debug_ptr && !args.max_ptr && !args.out_ptr && capacity >= int64_t(args.N) * 512 &&
           capacity < int64_t(args.N) * 768 && blocks >= 128 && blocks <= 256)
        {
            if(args.num_splits == 4)
                return launch_h64_split_head_tile32<4>(args, stream);
            if(args.num_splits == 5)
                return launch_h64_split_head_tile32<5>(args, stream);
        }
        return run_fused_norm_rope_attn_rope_cast_heads<64>(args, stream);
    }
    if(args.H == 128)
        return run_fused_norm_rope_attn_rope_cast_heads<128>(args, stream);
    return hipErrorInvalidValue;
}

hipError_t launch_workers64(const FusedNormRopeAttnRopeCastParams& a,
                            const int* plan,
                            int limit,
                            hipStream_t stream)
{
    int blocks = a.N < limit ? a.N : limit;
    if(a.N == 144)
        persistent_kv64_forward<true><<<blocks, 256, 0, stream>>>(a, plan);
    else
        persistent_kv64_forward<false><<<blocks, 256, 0, stream>>>(a, plan);
    return hipGetLastError();
}
