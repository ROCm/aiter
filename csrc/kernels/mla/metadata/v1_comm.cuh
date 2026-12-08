// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include "aiter_hip_common.h"
#include "aiter_stream.h"
#include "aiter_tensor.h"
#include "custom_all_reduce.cuh"
#include "mla.h"
#include "opus/opus.hpp"
#include "pa.h"
#include <hip/hip_runtime.h>

// Integer utility helpers (replacing ck_tile equivalents)
template <typename T>
__host__ __device__ constexpr T integer_divide_ceil(T x, T y)
{
    return (x + y - 1) / y;
}

template <typename T>
__host__ __device__ constexpr T integer_least_multiple(T x, T y)
{
    return integer_divide_ceil(x, y) * y;
}

template <typename T>
__host__ __device__ constexpr T next_power_of_two(T x)
{
    if(x <= 1)
        return 1;
    --x;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    return x + 1;
}

__host__ __device__ int32_t cal_cost(const int32_t qo_len, const int32_t kv_len)
{
    return 2 * qo_len + kv_len;
}

__host__ __device__ int32_t cal_kv_len(const int32_t cost, const int32_t qo_len)
{
    return cost - 2 * qo_len;
}

struct BatchInfo
{
    int32_t batch_idx;
    int32_t qo_len;
    int32_t kv_len;

    int32_t get_cost() const { return cal_cost(qo_len, kv_len); }

    bool operator>(const BatchInfo& rhs) const { return get_cost() > rhs.get_cost(); }
};

struct MlaMetadataV1KernelParameter
{
    // Outputs
    uint64_t* p_work_metadata_ptrs;
    int32_t* p_work_indptr;
    int32_t* p_work_info_set_raw;
    int32_t* p_reduce_indptr;
    int32_t* p_reduce_final_map;
    int32_t* p_reduce_partial_map;

    // Inputs
    const int32_t* p_seqlens_qo_indptr;
    const int32_t* p_seqlens_kv_indptr;
    const int32_t* p_kv_last_page_lens;
    int32_t num_batches;
    int32_t fixed_num_batches;
    int32_t num_heads;
    int32_t num_cu;
    int32_t reduce_indptr_size;
    int32_t page_size;
    int32_t kv_granularity;
    int32_t kv_granularity_log2;
    int32_t uni_seqlen_qo;
    int32_t ori_seqlen_qo;
    int32_t topk;
    int32_t qk_batch_ratio;
    int32_t num_splits;
    // Batches the parallel planner scans per pass, chosen by the dispatch as the
    // most whose LDS scratch fits this card. Read only by that planner; the
    // serial and xcd paths ignore it.
    int32_t batch_chunk = 0;
    // auto_split (caller passed max_split_per_batch < 0): device derives the
    // split count from workload; num_splits is only the upper bound.
    // See mla_v12_effective_splits.
    bool auto_split;
    bool is_causal;
    // round-robin context-parallel: when true, skip the per-qo-tile local-causal
    // KV trim (batch_tail) so each work spans the full local kv; the kernel masks
    // on GLOBAL positions instead.
    bool is_cp_round_robin;
    // XCDs the part exposes; 1 disables the XCD grouping below. Workgroup -> XCD is round-robin.
    int32_t num_xcd;
    bool xcd_lane_works;
    int32_t fixed_over_head_num_blocks;
    int32_t tail_done_threshold;
    // Query-head rows covered by one packed KV pass; 0 disables row packing.
    int32_t qo_pass_rows;
    // Query rows per packed qo tile (mla_v12_qo_tile_size); read only when qo_pass_rows > 0.
    int32_t qo_pack_tile_rows;
    // A split packed tile goes to the reduce as one reduce tile per row.
    bool reduce_packed_rows;
    // Maximum KV passes per work item.
    int32_t max_tile_passes;
    // Apply the row-packing profitability heuristic.
    bool pack_rows_auto;
};

struct PaMetadataV1KernelParameter : MlaMetadataV1KernelParameter
{
    // Inputs
    const int32_t* p_pages_kv_indptr;
    const int32_t* p_context_lens;
    int32_t block_size;
    int32_t blocks_per_unit;
    int32_t num_heads_k;
    int32_t gqa_ratio;
    int32_t qhead_granularity;
    int32_t qlen_granularity;
};

template <typename T>
__device__ T warp_sum(const T* p_data, const int32_t size)
{
    T sum = T(0);

    for(int32_t idx = opus::lane_id(); idx < size; idx += opus::get_warp_size())
    {
        sum += p_data[idx];
    }

    sum = aiter::warpReduce<aiter::AddFunctor, T, opus::get_warp_size()>(sum);

    return sum;
}

template <typename T>
__device__ T warp_prefix_sum(T value, const int32_t size)
{
// Always assume that size is power of 2
#pragma unroll
    for(int32_t offset = 1; offset <= (opus::get_warp_size() >> 1); offset *= 2)
    {
        const T remote = opus::shfl(value, opus::lane_id() - offset);
        value += (opus::lane_id() >= offset) ? remote : 0;
    }
    return value;
}

// Warp level customized bitonic sort for sorting batch idx based on cost. High cost first.
__device__ void warp_sort(int32_t* p_batch_idx,
                          int32_t* p_workspace,
                          const int32_t* p_qo_lens,
                          const int32_t* p_kv_lens,
                          const int32_t num_batches)
{
    const int32_t lane_idx = opus::lane_id();

    const int32_t num_batches_padded =
        integer_least_multiple(next_power_of_two(num_batches), opus::get_warp_size());
    const int32_t warp_loops = num_batches_padded / opus::get_warp_size();
    int32_t* p_costs         = p_workspace;
    int32_t* p_indices       = p_costs + num_batches_padded;

    auto check_and_swap = [&](const int32_t idx0, const int32_t idx1, const bool dir) {
        const int32_t cost0 = p_costs[idx0];
        const int32_t cost1 = p_costs[idx1];
        if((cost0 > cost1) == dir)
        {
            int32_t temp_idx = p_indices[idx0];
            p_indices[idx0]  = p_indices[idx1];
            p_indices[idx1]  = temp_idx;
            p_costs[idx1]    = cost0;
            p_costs[idx0]    = cost1;
        }
    };

    // Initialize smem
    // Pre-calculate cost for each batch
    for(int32_t bid = lane_idx; bid < num_batches; bid += opus::get_warp_size())
    {
        p_costs[bid]   = cal_cost(p_qo_lens[bid], p_kv_lens[bid]);
        p_indices[bid] = bid;
    }
    for(int32_t bid = lane_idx + num_batches; bid < num_batches_padded;
        bid += opus::get_warp_size())
    {
        p_costs[bid]   = 0;
        p_indices[bid] = bid;
    }

    for(int32_t size = 2; size < num_batches_padded; size <<= 1)
    {
        const int32_t max_stride = size >> 1;
        for(int32_t loop_idx = 0; loop_idx < warp_loops; ++loop_idx)
        {
            const int32_t thr_idx = lane_idx + loop_idx * opus::get_warp_size();
            if(thr_idx * 2 < num_batches_padded)
            {
                const bool dir = ((thr_idx & max_stride) == 0);
                for(int32_t stride = max_stride; stride > 0; stride >>= 1)
                {
                    const int32_t stride_m1 = stride - 1;
                    const int32_t idx       = 2 * thr_idx - (thr_idx & stride_m1);
                    check_and_swap(idx, idx + stride, dir);
                }
            }
        }
    }

    for(int32_t stride = num_batches_padded >> 1; stride > 0; stride >>= 1)
    {
        const int32_t stride_m1 = stride - 1;
        for(int32_t loop_idx = 0; loop_idx < warp_loops; ++loop_idx)
        {
            const int32_t thr_idx = lane_idx + loop_idx * opus::get_warp_size();
            if(thr_idx * 2 < num_batches_padded)
            {
                const int32_t idx = 2 * thr_idx - (thr_idx & stride_m1);
                check_and_swap(idx, idx + stride, false);
            }
        }
    }

    // Output results
    for(int32_t bid = lane_idx; bid < num_batches; bid += opus::get_warp_size())
    {
        p_batch_idx[bid] = p_indices[bid];
    }
}

template <typename T>
__device__ T integer_divide_ceil_power2(T x, T y, T y_log2)
{
    return (x + y - 1) >> y_log2;
}

template <typename T>
std::vector<T> flatten(const std::vector<std::vector<T>>& vec, const int size_after_flatten)
{
    std::vector<T> result;
    result.reserve(size_after_flatten);

    for(const auto& inner_vec : vec)
    {
        result.insert(result.end(), inner_vec.begin(), inner_vec.end());
    }

    return result;
}

__host__ __device__ int32_t cal_packed_causal_kv_len(const int32_t qo_len,
                                                     const int32_t kv_len,
                                                     const int32_t qo_tile_idx,
                                                     const int32_t packed_qo_tile_len,
                                                     const int32_t num_qo_tiles,
                                                     const int32_t num_heads,
                                                     const bool is_causal)
{
    int result = kv_len;

    if(is_causal && (qo_tile_idx < num_qo_tiles))
    {
        const int kv_len_init = kv_len - qo_len;
        const int kv_len_slop =
            integer_divide_ceil((qo_tile_idx + 1) * packed_qo_tile_len, num_heads);
        const int sum = kv_len_init + kv_len_slop;
        result        = (sum < kv_len) ? sum : kv_len;
    }

    return result;
}

template <typename Traits>
class QoState
{
    public:
    __device__ explicit QoState(const int32_t uni_seqlen_qo,
                                const int32_t ori_seqlen_qo,
                                const int32_t qk_batch_ratio,
                                const int32_t* p_lds_seqlens_qo,
                                const int32_t* p_seqlens_qo_indptr)
        : uni_seqlen_qo_(uni_seqlen_qo),
          ori_seqlen_qo_(ori_seqlen_qo),
          qk_batch_ratio_(qk_batch_ratio),
          p_lds_seqlens_qo_(p_lds_seqlens_qo),
          p_seqlens_qo_indptr_(p_seqlens_qo_indptr)
    {
    }

    __host__ __device__ static constexpr bool is_unique() { return Traits::kUniSeqlenQo >= 0; }

    __device__ int32_t get_seqlen(const int32_t batch_idx)
    {
        if constexpr(Traits::kUniSeqlenQo == 0)
        {
            return uni_seqlen_qo_;
        }
        else if constexpr(Traits::kUniSeqlenQo <= -1)
        {
            const int32_t bid = Traits::kIsSparse ? (batch_idx / ori_seqlen_qo_) : batch_idx;
            return p_lds_seqlens_qo_[bid];
        }
        else
        {
            return Traits::kUniSeqlenQo;
        }
    }

    __device__ int32_t get_begin(const int32_t batch_idx)
    {
        if constexpr(Traits::kUniSeqlenQo == 0)
        {
            return uni_seqlen_qo_ * batch_idx;
        }
        else if constexpr(Traits::kUniSeqlenQo <= -1)
        {
            if constexpr(Traits::kIsSparse)
            {
                return p_seqlens_qo_indptr_[batch_idx / ori_seqlen_qo_];
            }
            int32_t folded_begin, folded_end;
            dense_folded_range(batch_idx, folded_begin, folded_end);
            return folded_begin;
        }
        else
        {
            return Traits::kUniSeqlenQo * batch_idx;
        }
    }

    __device__ int32_t get_end(const int32_t batch_idx)
    {
        if constexpr(Traits::kUniSeqlenQo == 0)
        {
            return uni_seqlen_qo_ * (batch_idx + 1);
        }
        else if constexpr(Traits::kUniSeqlenQo <= -1)
        {
            if constexpr(Traits::kIsSparse)
            {
                return p_seqlens_qo_indptr_[batch_idx / ori_seqlen_qo_ + 1];
            }
            int32_t folded_begin, folded_end;
            dense_folded_range(batch_idx, folded_begin, folded_end);
            return folded_end;
        }
        else
        {
            return Traits::kUniSeqlenQo * (batch_idx + 1);
        }
    }

    __device__ int32_t get_q_head_range(const int32_t q_head_start, const int32_t q_head_end)
    {
        int32_t q_head_range = (q_head_end << 16) | (q_head_start & 0xFFFF);
        return q_head_range;
    }

    private:
    // seqlens_qo_indptr has one entry per original request. Head folding
    // (qk_batch_ratio > 1) addresses pseudo-batches, so a direct index walks
    // off that table. Rebuild the row range in the folded Q layout instead.
    // ratio == 1 keeps the original absolute indptr values.
    __device__ void dense_folded_range(const int32_t batch_idx,
                                       int32_t& folded_begin,
                                       int32_t& folded_end) const
    {
        const int32_t ratio = qk_batch_ratio_;
        if(ratio <= 1)
        {
            folded_begin = p_seqlens_qo_indptr_[batch_idx];
            folded_end   = p_seqlens_qo_indptr_[batch_idx + 1];
            return;
        }

        const int32_t bid      = batch_idx / ratio;
        const int32_t subgroup = batch_idx - bid * ratio;
        const int32_t begin    = p_seqlens_qo_indptr_[bid];
        const int32_t seqlen   = p_seqlens_qo_indptr_[bid + 1] - begin;
        const int32_t base     = p_seqlens_qo_indptr_[0];
        folded_begin           = (begin - base) * ratio + subgroup * seqlen;
        folded_end             = folded_begin + seqlen;
    }

    const int32_t uni_seqlen_qo_;
    const int32_t ori_seqlen_qo_;
    const int32_t qk_batch_ratio_;
    const int32_t* const p_lds_seqlens_qo_;
    const int32_t* const p_seqlens_qo_indptr_;
};

#define MLA_UNI_SEQLEN_QO_CASE(C_UNI_SEQLEN_QO, ...)      \
    case C_UNI_SEQLEN_QO: {                               \
        constexpr int32_t kUniSeqlenQo = C_UNI_SEQLEN_QO; \
        __VA_ARGS__;                                      \
        break;                                            \
    }

#define MLA_UNI_SEQLEN_DISPATCHER(UNI_SEQLEN_QO, ...) \
    switch(UNI_SEQLEN_QO)                             \
    {                                                 \
        MLA_UNI_SEQLEN_QO_CASE(1, __VA_ARGS__);       \
        MLA_UNI_SEQLEN_QO_CASE(2, __VA_ARGS__);       \
        MLA_UNI_SEQLEN_QO_CASE(3, __VA_ARGS__);       \
        MLA_UNI_SEQLEN_QO_CASE(4, __VA_ARGS__);       \
    default: {                                        \
        if((UNI_SEQLEN_QO) > 0)                       \
        {                                             \
            constexpr int32_t kUniSeqlenQo = 0;       \
            __VA_ARGS__;                              \
        }                                             \
        else                                          \
        {                                             \
            constexpr int32_t kUniSeqlenQo = -1;      \
            __VA_ARGS__;                              \
        }                                             \
        break;                                        \
    }                                                 \
    }

#define MLA_PACKED_QO_LEN_PER_WG_CASE(C_PACKED_QO_LEN_PER_WG, ...)    \
    case C_PACKED_QO_LEN_PER_WG: {                                    \
        constexpr int32_t kPackedQoLenPerWg = C_PACKED_QO_LEN_PER_WG; \
        __VA_ARGS__;                                                  \
        break;                                                        \
    }

#define MLA_PACKED_QO_LEN_PER_WG_DISPATCHER(PACKED_QO_LEN_PER_WG, ...) \
    switch(PACKED_QO_LEN_PER_WG)                                       \
    {                                                                  \
        MLA_PACKED_QO_LEN_PER_WG_CASE(128, __VA_ARGS__);               \
        MLA_PACKED_QO_LEN_PER_WG_CASE(64, __VA_ARGS__);                \
        MLA_PACKED_QO_LEN_PER_WG_CASE(32, __VA_ARGS__);                \
        MLA_PACKED_QO_LEN_PER_WG_CASE(16, __VA_ARGS__);                \
    default: {                                                         \
        constexpr int32_t kPackedQoLenPerWg = 128;                     \
        __VA_ARGS__;                                                   \
        break;                                                         \
    }                                                                  \
    }

#define MLA_METADATA_DISPATCHER(                                                            \
    MAX_PACKED_SEQLEN_QO, PACKED_QO_LEN_PER_WG, UNI_SEQLEN_QO, TOPK, ...)                   \
    MLA_PACKED_QO_LEN_PER_WG_DISPATCHER(                                                    \
        PACKED_QO_LEN_PER_WG,                                                               \
        if(((MAX_PACKED_SEQLEN_QO) > 0) && ((MAX_PACKED_SEQLEN_QO) <= kPackedQoLenPerWg)) { \
            constexpr bool kQoSplits = false;                                               \
            if((TOPK) < 0)                                                                  \
            {                                                                               \
                constexpr bool kIsSparse = false;                                           \
                MLA_UNI_SEQLEN_DISPATCHER((UNI_SEQLEN_QO), __VA_ARGS__);                    \
            }                                                                               \
            else                                                                            \
            {                                                                               \
                constexpr bool kIsSparse = true;                                            \
                MLA_UNI_SEQLEN_DISPATCHER((UNI_SEQLEN_QO), __VA_ARGS__);                    \
            }                                                                               \
        } else {                                                                            \
            constexpr bool kQoSplits = true;                                                \
            if((TOPK) < 0)                                                                  \
            {                                                                               \
                constexpr bool kIsSparse = false;                                           \
                MLA_UNI_SEQLEN_DISPATCHER((UNI_SEQLEN_QO), __VA_ARGS__);                    \
            }                                                                               \
            else                                                                            \
            {                                                                               \
                constexpr bool kIsSparse = true;                                            \
                MLA_UNI_SEQLEN_DISPATCHER((UNI_SEQLEN_QO), __VA_ARGS__);                    \
            }                                                                               \
        })
