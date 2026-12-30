// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include "aiter_hip_common.h"
#include "mla_decode_shape.h"
#include "v1_comm.cuh"

#define PRINT_DBG 0

__device__ auto get_cost_top(const int32_t* p_cost_heap, const int32_t num_clusters)
{
    int32_t cid_min  = -1;
    int32_t cost_min = 0x7fffffff;

    // Get local top
    for(int32_t cid = opus::lane_id(); cid < num_clusters; cid += opus::get_warp_size())
    {
        const int32_t cost = p_cost_heap[cid];
        if(cost < cost_min)
        {
            cost_min = cost;
            cid_min  = cid;
        }
    }

// Get global top
#pragma unroll
    for(int32_t offset = (opus::get_warp_size() >> 1); offset > 0; offset >>= 1)
    {
        const int32_t srd_lane    = (offset ^ opus::get_warp_size()) ^ opus::lane_id();
        const int32_t cid_remote  = opus::shfl(cid_min, srd_lane);
        const int32_t cost_remote = opus::shfl(cost_min, srd_lane);
        if((cost_remote < cost_min) || ((cost_remote == cost_min) && (cid_remote < cid_min)))
        {
            cost_min = cost_remote;
            cid_min  = cid_remote;
        }
    }

    return std::make_tuple(cid_min, cost_min);
}

template <int32_t kPackedQoLenPerWg_,
          int32_t kMaxClusterSize_,
          bool kQoSplits_       = false,
          int32_t kUniSeqlenQo_ = -1,
          bool kIsSparse_       = false>
struct MlaMetadataV11Traits
{
    static constexpr int32_t kPackedQoLenPerWg      = kPackedQoLenPerWg_;
    static constexpr int32_t kPackedQoLenPerWg_log2 = __builtin_ctz(kPackedQoLenPerWg);
    static constexpr int32_t kMaxClusterSize        = kMaxClusterSize_;
    static constexpr int32_t kSplitTolerance        = 16;
    static constexpr bool kQoSplits                 = kQoSplits_;
    // <= -1: read from seqlens_qo_indptr
    // ==  0: read from MlaMetadataV1KernelParameter::uni_seqlen_QO
    // >=  1: read from MlaMetadataV11Traits::kUniSeqlenQo
    static constexpr int32_t kUniSeqlenQo = kUniSeqlenQo_;
    static constexpr int32_t kIsSparse    = kIsSparse_;

    static constexpr bool kSortBatch = true;
};

struct MlaMetadataV11Coefficients
{
    float workload_limit_global_0;
    float workload_limit_global_1;
    float workload_limit_global_2;
};

// This version just follows Flashinfer
__host__ __device__ int32_t cal_workload_limit_global_v0(const int32_t cum_workload,
                                                         const int32_t num_clusters,
                                                         const int32_t kv_granularity)
{
    int32_t limit;

    const int32_t avg_workload_raw = integer_divide_ceil(cum_workload, num_clusters);
    const int32_t avg_workload = (avg_workload_raw > 1) ? avg_workload_raw : 1;
    if(avg_workload <= 8)
        limit = 32;
    else if(avg_workload <= 16)
        limit = 64;
    else if(avg_workload <= 32)
        limit = 128;
    else if(avg_workload <= 64)
        limit = 192;
    else
        limit = avg_workload;

    return integer_least_multiple(limit, kv_granularity);
}

__host__ __device__ int32_t cal_workload_limit_global_v1(const MlaMetadataV11Coefficients& coefs,
                                                         const int32_t num_batches,
                                                         const int32_t cum_workload,
                                                         const int32_t num_clusters,
                                                         const int32_t packed_seqlen_qo,
                                                         const int32_t kv_granularity)
{
    const int32_t split_overhead =
        2 * cal_cost(packed_seqlen_qo, 1) - cal_cost(packed_seqlen_qo, 2);
    const int32_t fixed_split_overhead = split_overhead * num_batches;

    int32_t limit;

    const int32_t avg_workload_raw =
        integer_divide_ceil(cum_workload - fixed_split_overhead, num_clusters);
    const int32_t avg_workload = (avg_workload_raw > 1) ? avg_workload_raw : 1;
    if(avg_workload <= 8)
        limit = 32;
    else if(avg_workload <= 16)
        limit = 64;
    else if(avg_workload <= 32)
        limit = 128;
    else if(avg_workload <= 64)
        limit = 192;
    else
        limit = avg_workload;

    const float split_amplifier = num_batches * coefs.workload_limit_global_0 +
                                  avg_workload * coefs.workload_limit_global_1 +
                                  coefs.workload_limit_global_2;
    return integer_least_multiple(
        int32_t(cal_cost(packed_seqlen_qo, limit) + split_overhead * split_amplifier),
        kv_granularity);
}

template <typename Traits, bool kOnlyGatherWorkCount>
__device__ void generate_work(const int32_t batch_idx,
                                  const int32_t work_batch_idx, // stored in the work info
                                  const int32_t tile_idx,
                                  const int32_t qo_len,
                                  const int32_t kv_len,
                                  const int32_t qo_tile_len,
                                  const int32_t packed_qo_tile_len,
                                  const int32_t qo_batch_start,
                                  const int32_t kv_batch_start,
                                  const int32_t kv_batch_end,
                                  const int32_t workload_limit_global,
                                  const int32_t num_clusters,
                                  const int32_t kv_granularity,
                                  const int32_t* p_work_indptr,
                                  const int32_t* p_lds_num_qo_clusters_indptr,
                                  int32_t* p_loc_partial_outputs,
                                  int32_t* p_num_partial_outputs,
                                  MlaWorkInfo* p_work_info_set,
                                  MlaPartialTileInfo* p_reduce_final_map,
                                  MlaPartialTileInfo* p_reduce_partial_map,
                                  int32_t* p_cost_heap,
                                  int32_t* p_cluster_work_counter)
{
    int32_t remaining_kv_len = kv_len;
    int32_t kv_start_local   = 0;

    const int32_t kv_len_limit_floor = integer_least_multiple(
        integer_divide_ceil(kv_len, num_clusters), kv_granularity);
    const auto [cid_top, accum_cost_top]   = get_cost_top(p_cost_heap, num_clusters);
    const int32_t remaining_capability_top = opus::max(
        cal_kv_len(workload_limit_global - accum_cost_top, packed_qo_tile_len), kv_len_limit_floor);
    const int32_t num_splits_estimated =
        integer_divide_ceil(remaining_kv_len, remaining_capability_top);
    // For the case of #splits==2, make sure that the tailing tile is smaller than
    // Traits::kSplitTolerance.
    const bool split_kv =
        (num_splits_estimated == 2)
            ? ((remaining_kv_len - remaining_capability_top) > Traits::kSplitTolerance)
            : (num_splits_estimated > 1);

    do
    {
        // Check and update cost_heap
        auto [cid, accum_cost] = get_cost_top(p_cost_heap, num_clusters);
        const int32_t remaining_capability =
            cal_kv_len(workload_limit_global - accum_cost, packed_qo_tile_len);
        const int32_t kv_len_limit_local = [&]() {
            const int32_t limit_ori = opus::max(remaining_capability, kv_len_limit_floor);
            const int32_t tail_size =
                (remaining_kv_len > limit_ori) ? (remaining_kv_len - limit_ori) : 0x7fffffff;
            const int32_t limit_fin =
                (tail_size <= Traits::kSplitTolerance) ? remaining_kv_len : limit_ori;
            return limit_fin;
        }();
        const int32_t kv_len_consuming = opus::min(remaining_kv_len, kv_len_limit_local);

        if(opus::lane_id() == 0)
        {
            const int32_t cost     = cal_cost(packed_qo_tile_len, kv_len_consuming);
            const int32_t new_cost = accum_cost + cost;
            p_cost_heap[cid]       = new_cost;

            if constexpr(kOnlyGatherWorkCount == false)
            {
                // Record work
                MlaWorkInfo work_info{};
                work_info.batch_idx = work_batch_idx;
                work_info.qo_start  = tile_idx * qo_tile_len + qo_batch_start;
                work_info.qo_end =
                    opus::min(work_info.qo_start + qo_tile_len, qo_batch_start + qo_len);
                work_info.kv_start  = kv_start_local + kv_batch_start;
                work_info.kv_end    = work_info.kv_start + kv_len_consuming;
                work_info.kv_offset = kv_batch_end - work_info.kv_end;
                if(split_kv)
                {
                    const int32_t global_cluster_q_idx =
                        p_lds_num_qo_clusters_indptr[batch_idx] + tile_idx;
                    work_info.partial_qo_loc = *p_loc_partial_outputs;
                    if(p_reduce_partial_map[global_cluster_q_idx].q_start == -1)
                    {
                        p_reduce_partial_map[global_cluster_q_idx].q_start = *p_loc_partial_outputs;
                        p_reduce_final_map[global_cluster_q_idx]           = {
                                      {work_info.qo_start, work_info.qo_end}};
                    }
                    ++(*p_num_partial_outputs);
                    *p_loc_partial_outputs += (work_info.qo_end - work_info.qo_start);
                    p_reduce_partial_map[global_cluster_q_idx].q_end = *p_loc_partial_outputs;
                }
                else
                {
                    work_info.partial_qo_loc = -1;
                }

                const int32_t work_info_set_idx = p_work_indptr[cid] + p_cluster_work_counter[cid];
                p_work_info_set[work_info_set_idx] = work_info;

#if PRINT_DBG
                printf("[metadata] - cost heap updated: work_loc=%d, cid=%d, pre_cost=%d, "
                       "new_cost=%d, tot_cost=%d, kv_len_cons=%d\n",
                       work_info_set_idx,
                       cid,
                       accum_cost,
                       cost,
                       accum_cost + cost,
                       kv_len_consuming);
#endif
            }

            ++p_cluster_work_counter[cid];
        }

        // Update state
        remaining_kv_len -= kv_len_consuming;
        kv_start_local += kv_len_consuming;
    } while(remaining_kv_len > 0);
}

template <typename Traits>
__launch_bounds__(opus::get_warp_size(), 1) __global__
    void kn_get_mla_metadata_v1_1(const MlaMetadataV1KernelParameter params,
                                  const MlaMetadataV11Coefficients coefs)
{
    extern __shared__ uint8_t p_smem[];

    const int32_t lane_idx = opus::lane_id();

    // Step.0. Get sequence lengths of query/output and key/value for each batch.
    int32_t* p_lds_batch_idx = reinterpret_cast<int32_t*>(p_smem);
    int32_t* p_lds_qo_lens =
        Traits::kSortBatch ? (p_lds_batch_idx + params.num_batches) : p_lds_batch_idx;
    int32_t* p_lds_kv_lens = p_lds_qo_lens + params.num_batches;
    for(int32_t bid = lane_idx; bid < params.num_batches; bid += opus::get_warp_size())
    {
        const int32_t bid_ori = Traits::kIsSparse
                                    ? (bid / params.ori_seqlen_qo / params.qk_batch_ratio)
                                    : (bid / params.qk_batch_ratio);
        if constexpr(Traits::kSortBatch)
        {
            p_lds_batch_idx[bid] = bid;
        }
        const int32_t raw_seqlen_kv =
            params.p_seqlens_kv_indptr[bid_ori + 1] - params.p_seqlens_kv_indptr[bid_ori];
        p_lds_kv_lens[bid] =
            Traits::kIsSparse ? opus::min(raw_seqlen_kv, params.topk) : raw_seqlen_kv;
        p_lds_qo_lens[bid] =
            params.p_seqlens_qo_indptr[bid_ori + 1] - params.p_seqlens_qo_indptr[bid_ori];
    }
    QoState<Traits> qo_state(
        params.uni_seqlen_qo,
        params.ori_seqlen_qo,
        params.qk_batch_ratio,
        p_lds_qo_lens,
        params.p_seqlens_qo_indptr);

    // Step.1. Calculate the size of cluster and some related information. The size is the number of
    // workgroups
    //         composing each cluster. The size is determined by average packed qo length.
    const int32_t sum_qo_len   = warp_sum(p_lds_qo_lens, params.num_batches);
    const int32_t cluster_size = [&]() {
        const int32_t avg_qo_len = sum_qo_len / params.num_batches;
        const int32_t cluster_size =
            integer_divide_ceil(avg_qo_len, Traits::kPackedQoLenPerWg);
        return opus::min(cluster_size, Traits::kMaxClusterSize);
    }();
    // assert((params.num_cu % cluster_size) == 0);
    const int32_t num_clusters  = params.num_cu / cluster_size;
    const int32_t cluster_len_q = cluster_size * Traits::kPackedQoLenPerWg;

    // Step.2.
    //   a. Get total valid (after causal masking) kv lengths and the maximun workload handled by
    //   each cluster b. Get a indptr array about #cluster for each batch in direction of qo.
    int32_t* p_lds_num_qo_clusters_indptr = p_lds_kv_lens + params.num_batches;
    if(lane_idx == 0)
    {
        p_lds_num_qo_clusters_indptr[0] = 0;
    }

    int32_t scan_base            = 0;
    int32_t workload_sum         = 0;
    const int32_t num_loop_batch = integer_divide_ceil_power2(
        params.num_batches, opus::get_warp_size(), __builtin_ctz(opus::get_warp_size()));
    // lds pointed by p_lds_qo_tiles will be reused by p_lds_sort_workspace later
    int32_t* p_lds_qo_tiles = p_lds_num_qo_clusters_indptr + params.num_batches + 1;
    for(int32_t loop_idx = 0; loop_idx < num_loop_batch; ++loop_idx)
    {
        const int32_t bid    = lane_idx + loop_idx * opus::get_warp_size();
        int32_t num_qo_tiles = 0;
        int32_t workload     = 0;

        if(bid < params.num_batches)
        {
            const int32_t kv_len        = p_lds_kv_lens[bid];
            const int32_t qo_len        = qo_state.get_seqlen(bid);
            const int32_t packed_qo_len = qo_len * params.num_heads;
            num_qo_tiles        = integer_divide_ceil(packed_qo_len, cluster_len_q);
            p_lds_qo_tiles[bid] = num_qo_tiles;
            const int32_t packed_qo_tile_len = opus::min(packed_qo_len, cluster_len_q);

            for(int32_t tid = 0; tid < num_qo_tiles; ++tid)
            {
                const int32_t kv_len_valid = cal_packed_causal_kv_len(qo_len,
                                                                      kv_len,
                                                                      tid,
                                                                      packed_qo_tile_len,
                                                                      num_qo_tiles,
                                                                      params.num_heads,
                                                                      params.is_causal);
                workload += cal_cost(packed_qo_tile_len, kv_len_valid);
            }
        }

        const int32_t prefix_sum_qo_tiles = warp_prefix_sum(num_qo_tiles, opus::get_warp_size());
        const int32_t global_sum_qo_tiles = prefix_sum_qo_tiles + scan_base;
        if(bid < params.num_batches)
        {
            p_lds_num_qo_clusters_indptr[bid + 1] = global_sum_qo_tiles;
        }
        scan_base = opus::shfl(global_sum_qo_tiles, opus::get_warp_size() - 1);

        workload_sum +=
            aiter::warpReduce<aiter::AddFunctor, decltype(workload), opus::get_warp_size()>(
                workload);
    }
    const int32_t num_qo_tiles = scan_base;
    const int32_t tot_qo_tiles = warp_sum(p_lds_qo_tiles, params.num_batches);

    const int32_t workload_limit_global =
        cal_workload_limit_global_v1(coefs,
                                     params.num_batches,
                                     workload_sum,
                                     num_clusters,
                                     qo_state.is_unique() ? qo_state.get_seqlen(0) : cluster_len_q,
                                     params.kv_granularity);
#if PRINT_DBG
    if(lane_idx == 0)
    {
        printf("[metadata] workload_limit_global=%d\n", workload_limit_global);
    }
#endif

    // Step.3. Sort batch idx based on cost. High cost batch first.
    if constexpr(Traits::kSortBatch)
    {
        int32_t* p_lds_sort_workspace =
            p_lds_num_qo_clusters_indptr + params.num_batches + 1; // will be reused later.
        warp_sort(p_lds_batch_idx,
                  p_lds_sort_workspace,
                  p_lds_qo_lens,
                  p_lds_kv_lens,
                  params.num_batches);
    }

    // Step.4.1. Initialize lds
    int32_t* p_cost_heap            = p_lds_qo_tiles;
    int32_t* p_cluster_work_counter = p_cost_heap + num_clusters + 1;
    for(int32_t cid = lane_idx; cid < num_clusters; cid += opus::get_warp_size())
    {
        p_cost_heap[cid]            = 0;
        p_cluster_work_counter[cid] = 0;
    }

    // Step.5. Fill the output buffers except indptrs
    auto get_kv_batch_start = [&](const int32_t bid) {
        const int32_t bid_ori = bid / params.qk_batch_ratio;
        if constexpr(Traits::kIsSparse)
        {
            return bid_ori * params.topk;
        }
        else
        {
            return params.p_seqlens_kv_indptr[bid_ori];
        }
    };

    // Step.5.1. Get total work for each cluster
    for(int32_t idx = 0; idx < params.num_batches; ++idx)
    {
        const int32_t bid            = Traits::kSortBatch ? p_lds_batch_idx[idx] : idx;
        const int32_t bid_ori        = bid / params.qk_batch_ratio;
        const int32_t qo_len         = qo_state.get_seqlen(bid);
        const int32_t qo_batch_start = qo_state.get_begin(bid);
        const int32_t kv_len         = p_lds_kv_lens[bid];
        const int32_t kv_batch_start =
            Traits::kIsSparse ? bid_ori * params.topk : params.p_seqlens_kv_indptr[bid_ori];
        const int32_t kv_batch_end  = kv_batch_start + kv_len;
        const int32_t packed_qo_len = qo_len * params.num_heads;
        const int32_t num_qo_tiles  = integer_divide_ceil(packed_qo_len, cluster_len_q);
        const int32_t packed_qo_tile_len = opus::min(packed_qo_len, cluster_len_q);
        const int32_t qo_tile_len =
            integer_divide_ceil(packed_qo_tile_len, params.num_heads);

        for(int32_t tid = 0; tid < num_qo_tiles; ++tid)
        {
            const int32_t tile_kv_len = cal_packed_causal_kv_len(qo_len,
                                                                 kv_len,
                                                                 tid,
                                                                 packed_qo_tile_len,
                                                                 num_qo_tiles,
                                                                 params.num_heads,
                                                                 params.is_causal);

            generate_work<Traits, true>(bid,
                                        bid,
                                        tid,
                                        qo_len,
                                        tile_kv_len,
                                        qo_tile_len,
                                        packed_qo_tile_len,
                                        qo_batch_start,
                                        kv_batch_start,
                                        kv_batch_end,
                                        workload_limit_global,
                                        num_clusters,
                                        params.kv_granularity,
                                        nullptr,
                                        p_lds_num_qo_clusters_indptr,
                                        nullptr,
                                        nullptr,
                                        nullptr,
                                        nullptr,
                                        nullptr,
                                        p_cost_heap,
                                        p_cluster_work_counter);
        }
    }

    // Step.5.2. Re-init cost heap and cumulative sum cluster_work_tot
    scan_base                       = 0;
    const int32_t num_loop_clusters = integer_divide_ceil_power2(
        num_clusters, opus::get_warp_size(), __builtin_ctz(opus::get_warp_size()));
    for(int32_t loop_idx = 0; loop_idx < num_loop_clusters; ++loop_idx)
    {
        const int32_t cid = lane_idx + loop_idx * opus::get_warp_size();

        const int32_t cluster_work = (cid < num_clusters) ? p_cluster_work_counter[cid] : 0;
        const int32_t cum_cluster_work =
            warp_prefix_sum(cluster_work, opus::get_warp_size()) + scan_base;
        scan_base = opus::shfl(cum_cluster_work, opus::get_warp_size() - 1);

        if(cid < num_clusters)
        {
            params.p_work_indptr[cid + 1] = cum_cluster_work;
            p_cost_heap[cid]              = 0;
            p_cluster_work_counter[cid]   = 0;
        }
    }
    if(lane_idx == 0)
    {
        params.p_work_indptr[0] = 0;
    }

    MlaPartialTileInfo* p_reduce_partial_map =
        reinterpret_cast<MlaPartialTileInfo*>(p_cluster_work_counter + num_clusters);
    MlaPartialTileInfo* p_reduce_final_map = p_reduce_partial_map + tot_qo_tiles;
    for(int32_t cluster_q_idx = threadIdx.x; cluster_q_idx < tot_qo_tiles;
        cluster_q_idx += opus::get_warp_size())
    {
        p_reduce_partial_map[cluster_q_idx] = MlaPartialTileInfo{{-1, -2}};
        p_reduce_final_map[cluster_q_idx]   = MlaPartialTileInfo{{-1, -2}};
    }

    // Step.5.3. Output work info
    int32_t num_partial_outputs  = 0;
    int32_t loc_partial_outputs  = 0;
    MlaWorkInfo* p_work_info_set = reinterpret_cast<MlaWorkInfo*>(params.p_work_info_set_raw);
    for(int32_t idx = 0; idx < params.num_batches; ++idx)
    {
        const int32_t bid            = Traits::kSortBatch ? p_lds_batch_idx[idx] : idx;
        const int32_t bid_ori        = bid / params.qk_batch_ratio;
        const int32_t qo_len         = qo_state.get_seqlen(bid);
        const int32_t qo_batch_start = qo_state.get_begin(bid);
        const int32_t kv_len         = p_lds_kv_lens[bid];
        const int32_t kv_batch_start =
            Traits::kIsSparse ? bid_ori * params.topk : params.p_seqlens_kv_indptr[bid_ori];
        const int32_t kv_batch_end  = kv_batch_start + kv_len;
        const int32_t packed_qo_len = qo_len * params.num_heads;
        const int32_t num_qo_tiles  = integer_divide_ceil(packed_qo_len, cluster_len_q);
        const int32_t packed_qo_tile_len = opus::min(packed_qo_len, cluster_len_q);
        const int32_t qo_tile_len =
            integer_divide_ceil(packed_qo_tile_len, params.num_heads);
        // Above page size 1 the kernels look per-request arrays up by batch_idx.
        const int32_t work_batch_idx = (Traits::kIsSparse || params.page_size == 1) ? bid : bid_ori;

#if PRINT_DBG
        if(lane_idx == 0)
        {
            printf("[metadata] Dividing batch=%d, qo_len=%d, kv_len=%d\n", bid, qo_len, kv_len);
        }
#endif

        for(int32_t tid = 0; tid < num_qo_tiles; ++tid)
        {
            const int32_t tile_kv_len = cal_packed_causal_kv_len(qo_len,
                                                                 kv_len,
                                                                 tid,
                                                                 packed_qo_tile_len,
                                                                 num_qo_tiles,
                                                                 params.num_heads,
                                                                 params.is_causal);

            generate_work<Traits, false>(bid,
                                         work_batch_idx,
                                         tid,
                                         qo_len,
                                         tile_kv_len,
                                         qo_tile_len,
                                         packed_qo_tile_len,
                                         qo_batch_start,
                                         kv_batch_start,
                                         kv_batch_end,
                                         workload_limit_global,
                                         num_clusters,
                                         params.kv_granularity,
                                         params.p_work_indptr,
                                         p_lds_num_qo_clusters_indptr,
                                         &loc_partial_outputs,
                                         &num_partial_outputs,
                                         p_work_info_set,
                                         p_reduce_final_map,
                                         p_reduce_partial_map,
                                         p_cost_heap,
                                         p_cluster_work_counter);
        }
    }

    // Step.6. Output metadata for reduce kernel
    scan_base                     = 0;
    const int32_t num_loop_reduce = integer_divide_ceil_power2(
        tot_qo_tiles, opus::get_warp_size(), __builtin_ctz(opus::get_warp_size()));
    for(int32_t loop_idx = 0; loop_idx < num_loop_reduce; ++loop_idx)
    {
        const int32_t global_cluster_q_idx = lane_idx + loop_idx * opus::get_warp_size();

        MlaPartialTileInfo final_info;
        MlaPartialTileInfo partial_range;
        int32_t reduce_tile_size;
        int32_t num_reduce_tiles = 0;

        if(global_cluster_q_idx < tot_qo_tiles)
        {
            final_info    = p_reduce_final_map[global_cluster_q_idx];
            partial_range = p_reduce_partial_map[global_cluster_q_idx];
            reduce_tile_size =
                (final_info.q_start == -1) ? 0 : (final_info.q_end - final_info.q_start);
            num_reduce_tiles =
                (reduce_tile_size == 0)
                    ? 0
                    : ((partial_range.q_end - partial_range.q_start) / reduce_tile_size);
        }

        const int32_t curr_cum_reduce_tiles =
            warp_prefix_sum(num_reduce_tiles, opus::get_warp_size()) + scan_base;
        const int32_t prev_cum_reduce_tiles = curr_cum_reduce_tiles - num_reduce_tiles;
        scan_base = opus::shfl(curr_cum_reduce_tiles, opus::get_warp_size() - 1);

        if(global_cluster_q_idx < tot_qo_tiles)
        {
            for(int32_t tid = prev_cum_reduce_tiles; tid < curr_cum_reduce_tiles; ++tid)
            {
                const int32_t local_tid = tid - prev_cum_reduce_tiles;
                params.p_reduce_partial_map[tid] =
                    partial_range.q_start + local_tid * reduce_tile_size;
            }

            params.p_reduce_indptr[global_cluster_q_idx + 1]        = curr_cum_reduce_tiles;
            params.p_reduce_final_map[2 * global_cluster_q_idx]     = final_info.q_start;
            params.p_reduce_final_map[2 * global_cluster_q_idx + 1] = final_info.q_end;
        }
    }

    // reduce_indptr may be larger than #clusters.
    const int32_t num_reduce_tiles = scan_base;
    for(int32_t idx = tot_qo_tiles + 1 + lane_idx; idx < params.reduce_indptr_size;
        idx += opus::get_warp_size())
    {
        params.p_reduce_indptr[idx] = num_reduce_tiles;
    }

    // Step.7. Fill metadata pointers for MLA kernel and the 1st element of reduce_indptr.
    if(lane_idx == 0)
    {
        params.p_reduce_indptr[0] = 0;
        params.p_work_metadata_ptrs[0] =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(params.p_work_indptr));
        params.p_work_metadata_ptrs[1] =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(params.p_work_info_set_raw));
    }

#if PRINT_DBG
    if(lane_idx == 0)
    {
        printf("[metadata] Final Cost Heap Status:\n");
        for(int32_t cid = 0; cid < num_clusters; ++cid)
        {
            printf("[metadata] - cid=%d, cost=%d\n", cid, p_cost_heap[cid]);
        }
    }
#endif
}

template <int32_t kPackedQoLenPerWg,
          int32_t kMaxClusterSize,
          bool kQoSplits,
          int32_t kUniSeqlenQo,
          bool kIsSparse>
void dispatch_mla_metadata_v1_1_device(const MlaMetadataV1KernelParameter& params,
                                       const MlaMetadataV11Coefficients& coefs,
                                       const hipStream_t stream,
                                       const int32_t warp_size,
                                       const int32_t lds_size)
{
    using Traits    = MlaMetadataV11Traits<kPackedQoLenPerWg,
                                        kMaxClusterSize,
                                        kQoSplits,
                                        kUniSeqlenQo,
                                        kIsSparse>;
    const dim3 grid = dim3(1, 1, 1);
    kn_get_mla_metadata_v1_1<Traits><<<grid, warp_size, lds_size, stream>>>(params, coefs);
}

void get_mla_metadata_v1_1_device(const aiter_tensor_t& seqlens_qo_indptr, // [batch size + 1]
                                  const aiter_tensor_t& seqlens_kv_indptr, // [batch size + 1]
                                  const int32_t num_heads_per_head_k,
                                  const int32_t num_heads_k,
                                  const bool is_causal,
                                  const bool no_redundant,
                                  const int32_t page_size,
                                  const int32_t kv_granularity,
                                  const int32_t max_seqlen_qo,
                                  const int32_t ori_uni_seqlen_qo,
                                  const int32_t topk,
                                  aiter_tensor_t& work_metadata_ptrs,
                                  aiter_tensor_t& work_info_set,
                                  aiter_tensor_t& work_indptr,
                                  aiter_tensor_t& reduce_indptr,
                                  aiter_tensor_t& reduce_final_map,
                                  aiter_tensor_t& reduce_partial_map)
{
    // This default settings is for our ASM MLA decode kernel. This kernel supports num_heads=16 and
    // qo size from 1 to 4 without support to split qo for each workgroup. This means that
    // kPackedQoLenPerWg should be 4*16=64 to prevent spliting in any case supported by it.
    constexpr int32_t kPackedQoLenPerWg = kMlaMetadataV10V11PackedQoLenPerWg;
    constexpr int32_t kMaxClusterSize   = 1;

    const hipStream_t stream = aiter::getCurrentHIPStream();

    hipDevice_t dev;
    hipDeviceProp_t dev_prop;
    HIP_CALL(hipGetDevice(&dev));
    HIP_CALL(hipGetDeviceProperties(&dev_prop, dev));

    const int32_t num_cu = dev_prop.multiProcessorCount;
    const bool is_sparse = (topk >= 0);

    int32_t num_batches    = seqlens_qo_indptr.size(0) - 1;
    int32_t num_heads      = num_heads_k * num_heads_per_head_k;
    int32_t qk_batch_ratio = 1;
    int32_t uni_seqlen_qo  = ori_uni_seqlen_qo;

    const MlaDecodeHeadPlan head_plan = mla_decode_head_plan_v1_1(num_heads);

    qk_batch_ratio = head_plan.qk_batch_ratio;
    num_heads      = head_plan.kernel_num_heads;
    num_batches *= qk_batch_ratio;

    if(is_sparse)
    {
        num_batches *= uni_seqlen_qo;
        uni_seqlen_qo = 1;
    }

    AITER_CHECK(head_plan.plan != MlaHeadPlan::Unsupported,
                __func__,
                ": only supports #heads in [16, 128], or (#head, uni_seqlen_qo) = (16*N, 1) where "
                "N is in [2, 8).");

    const int32_t warp_size = dev_prop.warpSize;
    const int32_t lds_size_in_bytes = [&]() {
        const int32_t max_sq = (max_seqlen_qo > 1) ? max_seqlen_qo : 1;
        const int32_t qo_tile_per_batch = integer_divide_ceil(
            max_sq * num_heads, kPackedQoLenPerWg);
        const int32_t tot_qo_tiles = num_batches * qo_tile_per_batch;
        // this is maximun #clusters
        const int32_t num_clusters = dev_prop.multiProcessorCount;

        int32_t lds_size = 0;

        // Stores batch_id, qo_len and kv_len
        lds_size += 3 * num_batches * sizeof(int32_t);
        // Memory for indptr about #cluster for each batch in direction of qo
        lds_size += (num_batches + 1) * sizeof(int32_t);
        // LDS for sorting
        const int32_t power_2_num_batches =
            (num_batches <= 1) ? num_batches : next_power_of_two(num_batches);
        const int32_t lds_sort_size =
            lds_size +
            integer_least_multiple(power_2_num_batches, warp_size) * 2 *
                sizeof(int32_t);
        // Memory for cost. Its size should be the same as #clusters
        lds_size += num_clusters * sizeof(int32_t);
        // Memory for counter of #works for each cluster.
        lds_size += num_clusters * sizeof(int32_t);
        // Memory for range of partial memory
        lds_size += tot_qo_tiles * sizeof(MlaPartialTileInfo);
        // Memory for range of output of partial memory
        lds_size += tot_qo_tiles * sizeof(MlaPartialTileInfo);

        return (lds_size > lds_sort_size) ? lds_size : lds_sort_size;
    }();

    AITER_CHECK(lds_size_in_bytes <= dev_prop.maxSharedMemoryPerMultiProcessor,
                __func__,
                ": There is no enough LDS.");

    // The output buffers below are allocated Python-side (aiter equivalents of):
    //   work_ptrs          : [2]                                  u64
    //   work_indptr        : [num_cu + 1]                         i32
    //   work_info_set      : [max_works, kSizeMlaWorkInfoInDw]    i32
    //   reduce_indptr      : [max_qo_tiles + 1]                   i32
    //   reduce_final_map   : [max_qo_tiles, kSizeMlaPartialTileInfoInDw] i32
    //   reduce_partial_map : [max_works]                          i32

    // kernel input parameters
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
    params.num_heads                    = num_heads;
    params.num_cu                       = num_cu;
    params.reduce_indptr_size           = reduce_indptr.size(0);
    params.page_size                    = page_size;
    params.kv_granularity               = kv_granularity;
    params.kv_granularity_log2          = __builtin_ctz(kv_granularity);
    params.uni_seqlen_qo                = uni_seqlen_qo;
    params.ori_seqlen_qo                = ori_uni_seqlen_qo;
    params.topk                         = topk;
    params.is_causal                    = is_causal;
    params.qk_batch_ratio               = qk_batch_ratio;

    MlaMetadataV11Coefficients coefs = {};
    coefs.workload_limit_global_0    = 0.01f;
    coefs.workload_limit_global_1    = 0.01f;
    coefs.workload_limit_global_2    = 10.0f;

    // launch kernel
    MLA_METADATA_DISPATCHER(
        max_seqlen_qo * num_heads_per_head_k,
        kPackedQoLenPerWg,
        params.uni_seqlen_qo,
        topk,
        dispatch_mla_metadata_v1_1_device<kPackedQoLenPerWg,
                                          kMaxClusterSize,
                                          kQoSplits,
                                          kUniSeqlenQo,
                                          kIsSparse>(
            params, coefs, stream, dev_prop.warpSize, dev_prop.maxSharedMemoryPerMultiProcessor));
}
