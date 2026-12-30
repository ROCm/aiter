// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include "mla_decode_shape.h"
#include "v1_comm.cuh"

__device__ int32_t get_local_splits(int32_t seqlen_kv,
                                    int32_t num_splits,
                                    int32_t num_splits_per_cu)
{
#if defined(__gfx942__)
    return 16;
#else
    int32_t ex_splits =
        seqlen_kv /
        196; // magic num 196. Experiments shows 196 per splits can get better performance.
    return opus::min(opus::min(ex_splits, num_splits_per_cu), num_splits);
#endif
}

template <bool DP_MODE = false>
__launch_bounds__(opus::get_warp_size(), 1) __global__
    void kn_get_mla_metadata_v1_0(MlaMetadataV1KernelParameter params)
{
    const int32_t lane_idx = opus::lane_id();

    MlaWorkInfo* p_work_info_set = reinterpret_cast<MlaWorkInfo*>(params.p_work_info_set_raw);

    if(lane_idx == 0)
    {
        params.p_reduce_indptr[0] = 0;
        params.p_work_indptr[0]   = 0;
        params.p_work_metadata_ptrs[0] =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(params.p_work_indptr));
        params.p_work_metadata_ptrs[1] =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p_work_info_set));
    }
    extern __shared__ uint8_t p_smem[];
    int32_t* p_lds_shift     = reinterpret_cast<int32_t*>(p_smem);
    int32_t* p_lds_split     = p_lds_shift + params.num_batches;
    int32_t* p_lds_payload   = p_lds_split + params.num_batches;
    int32_t* p_lds_kv_seqlen = p_lds_payload + params.num_batches;

    int32_t num_splits_per_cu = (params.num_cu + params.num_batches - 1) / params.num_batches;

    for(int32_t bid = lane_idx; bid < params.num_batches; bid += opus::get_warp_size())
    {
        const int32_t bid_ori = bid / params.qk_batch_ratio;

        const int32_t kv_begin = params.p_seqlens_kv_indptr[bid_ori];
        int32_t kv_tail        = [&]() {
            if constexpr(DP_MODE)
            {
                return bid % params.ori_seqlen_qo - params.ori_seqlen_qo + 1;
            }
            else
            {
                return 0;
            }
        }();
        const int32_t kv_end = max(params.p_seqlens_kv_indptr[bid_ori + 1] + kv_tail, kv_begin + 1);

        const int32_t seqlen_kv = kv_end - kv_begin;

        const int32_t num_blocks = integer_divide_ceil_power2(
            seqlen_kv, params.kv_granularity, params.kv_granularity_log2);
        const int32_t num_splits =
            get_local_splits(seqlen_kv, params.num_splits, num_splits_per_cu);
        const int32_t payload = integer_divide_ceil(num_blocks, num_splits);
        int32_t split_local   = integer_divide_ceil(num_blocks, payload);
        int32_t tail          = seqlen_kv % (payload * params.kv_granularity);
        if(tail <= 4 && tail != 0 && split_local > 1)
        {
            split_local--;
        }
        p_lds_split[bid]             = split_local;
        p_lds_payload[bid]           = payload;
        p_lds_kv_seqlen[bid_ori + 1] = kv_end;
    }

    __syncthreads();
    if(lane_idx == 0)
    {
        p_lds_shift[0]     = 0;
        p_lds_kv_seqlen[0] = 0;
        for(int32_t bid = 1; bid < params.num_batches; bid++)
        {
            p_lds_shift[bid] = p_lds_shift[bid - 1] + p_lds_split[bid - 1];
        }
    }
    __syncthreads();

    int32_t work_end    = p_lds_shift[params.num_batches - 1] + p_lds_split[params.num_batches - 1];
    int32_t work_per_cu = work_end / params.num_cu;
    int32_t work_res    = work_end % params.num_cu;

    for(int32_t bid = lane_idx; bid < params.num_batches; bid += opus::get_warp_size())
    {
        const int32_t bid_ori = bid / params.qk_batch_ratio;

        const int32_t kv_begin = p_lds_kv_seqlen[bid_ori];
        int32_t kv_tail        = [&]() {
            if constexpr(DP_MODE)
            {
                return bid % params.ori_seqlen_qo - params.ori_seqlen_qo + 1;
            }
            else
            {
                return 0;
            }
        }();
        const int32_t kv_end = max(p_lds_kv_seqlen[bid_ori + 1] + kv_tail, kv_begin + 1);
        MlaWorkInfo work_info{};
        const int32_t split_start = p_lds_shift[bid];
        const int32_t split_local = p_lds_split[bid];
        const int32_t payload     = p_lds_payload[bid];

        for(int32_t sid = 0; sid < split_local; sid++)
        {
            const int32_t work_index = split_start + sid;

            // Above page size 1 the kernels look per-request arrays up by batch_idx.
            work_info.batch_idx      = (params.page_size == 1) ? bid : bid_ori;
            work_info.partial_qo_loc = split_local == 1 ? -1 : work_index * params.uni_seqlen_qo;
            work_info.qo_start       = bid * params.uni_seqlen_qo;
            work_info.qo_end         = work_info.qo_start + params.uni_seqlen_qo;
            work_info.kv_start       = kv_begin + (sid * payload * params.kv_granularity);
            work_info.kv_end =
                opus::min(work_info.kv_start + payload * params.kv_granularity, kv_end);
            work_info.kv_offset = kv_end - work_info.kv_end;
            if(work_info.kv_offset <= 4)
            {
                work_info.kv_end    = kv_end;
                work_info.kv_offset = 0;
            }
            p_work_info_set[work_index]             = work_info;
            params.p_reduce_partial_map[work_index] = work_info.partial_qo_loc;
        }

        params.p_reduce_indptr[bid + 1]        = split_start + split_local;
        params.p_reduce_final_map[bid * 2]     = work_info.qo_start;
        params.p_reduce_final_map[bid * 2 + 1] = work_info.qo_end;
    }

    int32_t reduce_end = params.p_reduce_indptr[params.num_batches];
    for(int32_t work_id = lane_idx + 1; work_id < work_res; work_id += opus::get_warp_size())
    {
        params.p_work_indptr[work_id] = min(work_id * (work_per_cu + 1), work_end);
    }

    int32_t stage = work_res * (work_per_cu + 1);

    for(int32_t work_id = work_res + lane_idx; work_id < params.num_cu + 1;
        work_id += opus::get_warp_size())
    {
        params.p_work_indptr[work_id] = stage + (work_id - work_res) * work_per_cu;
    }

    for(int32_t reduce_id = params.num_batches + lane_idx; reduce_id <= params.fixed_num_batches;
        reduce_id += opus::get_warp_size())
    {
        params.p_reduce_indptr[reduce_id] = reduce_end;
    }
}

void get_mla_metadata_v1_0_device(const aiter_tensor_t& seqlens_qo_indptr, // [batch size + 1]
                                  const aiter_tensor_t& seqlens_kv_indptr, // [batch size + 1]
                                  const int32_t num_heads_per_head_k,
                                  const int32_t num_heads_k,
                                  const bool is_causal,
                                  const int32_t page_size,
                                  const int32_t kv_granularity,
                                  const int32_t max_seqlen_qo,
                                  const int32_t ori_uni_seqlen_qo,
                                  const int32_t num_splits,
                                  const AiterDtype q_dtype,
                                  aiter_tensor_t& work_metadata_ptrs,
                                  aiter_tensor_t& work_info_set,
                                  aiter_tensor_t& work_indptr,
                                  aiter_tensor_t& reduce_indptr,
                                  aiter_tensor_t& reduce_final_map,
                                  aiter_tensor_t& reduce_partial_map)
{
    constexpr int32_t kPackedQoLenPerWg = kMlaMetadataV10V11PackedQoLenPerWg;

    const hipStream_t stream = aiter::getCurrentHIPStream();

    hipDevice_t dev;
    hipDeviceProp_t dev_prop;
    hipGetDevice(&dev);
    hipGetDeviceProperties(&dev_prop, dev);

    const int32_t num_clusters = dev_prop.multiProcessorCount / num_heads_k;

    int32_t num_batches    = seqlens_kv_indptr.size(0) - 1;
    int32_t num_heads      = num_heads_k * num_heads_per_head_k;
    int32_t qk_batch_ratio = 1;
    int32_t uni_seqlen_qo  = ori_uni_seqlen_qo;

    int32_t fixed_num_batches         = reduce_indptr.size(0) - 1;
    const MlaDecodeHeadPlan head_plan = mla_decode_head_plan_v1_0(num_heads, uni_seqlen_qo);

    qk_batch_ratio = head_plan.qk_batch_ratio;
    num_heads      = head_plan.kernel_num_heads;
    num_batches *= qk_batch_ratio;

    if(num_heads == 128)
    {
        qk_batch_ratio = head_plan.seqlen_fold;
        uni_seqlen_qo  = 1;
        num_batches *= qk_batch_ratio;
    }

    AITER_CHECK(head_plan.plan != MlaHeadPlan::Unsupported,
                __func__,
                ": only supports #heads in [16, 128], or (#head, uni_seqlen_qo) = (16*N, 1) where "
                "N is in [2, 8).");

    MlaMetadataV1KernelParameter params = {};
    params.p_work_metadata_ptrs         = static_cast<uint64_t*>(work_metadata_ptrs.data_ptr());
    params.p_work_indptr                = static_cast<int32_t*>(work_indptr.data_ptr());
    params.p_work_info_set_raw          = static_cast<int32_t*>(work_info_set.data_ptr());
    params.p_reduce_indptr              = static_cast<int32_t*>(reduce_indptr.data_ptr());
    params.p_reduce_final_map           = static_cast<int32_t*>(reduce_final_map.data_ptr());
    params.p_reduce_partial_map         = static_cast<int32_t*>(reduce_partial_map.data_ptr());
    params.p_seqlens_qo_indptr          = static_cast<int32_t*>(seqlens_qo_indptr.data_ptr());
    params.p_seqlens_kv_indptr          = static_cast<int32_t*>(seqlens_kv_indptr.data_ptr());
    params.num_batches                  = num_batches;
    params.num_heads                    = num_heads_k * num_heads_per_head_k;
    params.num_cu                       = num_clusters;
    params.num_splits                   = num_splits;
    params.fixed_num_batches            = fixed_num_batches;
    params.reduce_indptr_size           = reduce_indptr.size(0);
    params.page_size                    = page_size;
    params.kv_granularity               = kv_granularity;
    params.kv_granularity_log2          = __builtin_ctz(kv_granularity);
    params.uni_seqlen_qo                = uni_seqlen_qo;
    params.ori_seqlen_qo                = ori_uni_seqlen_qo;
    params.is_causal                    = is_causal;
    params.qk_batch_ratio               = qk_batch_ratio;

    // launch kernel
    const dim3 grid = dim3(1, 1, 1);
    if(num_heads == 128 && q_dtype != AITER_DTYPE_bf16)
    {
        kn_get_mla_metadata_v1_0<true>
            <<<grid, dev_prop.warpSize, dev_prop.maxSharedMemoryPerMultiProcessor, stream>>>(
                params);
    }
    else
    {
        kn_get_mla_metadata_v1_0<false>
            <<<grid, dev_prop.warpSize, dev_prop.maxSharedMemoryPerMultiProcessor, stream>>>(
                params);
    }
}
